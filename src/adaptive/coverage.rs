//! E13 schedules for an equal derived monitoring budget. Bank histories are
//! indexed by physical bank so comparisons never mix rotated groups.
use super::lifetime::{Forecast, Forecaster, Gate};
use super::switching::Decision;
use super::*;

const QUARTER: u64 = 0x1111_1111_1111_1111;
const ALL: u64 = u64::MAX;
const SAMPLES: usize = 16;
const DELIVERY_GAP: usize = 5;
const MAX_LEAD: usize = 7;
const MAX_RENEWAL: usize = 2;
const MIN_PERSISTENCE: f64 = 0.75;
const MIN_EVIDENCE_SURVIVAL: f64 = 0.1;
const MIN_PROBE_DELAY: usize = MAX_LEAD - 2;
const PROBE_BANKS: usize = 8;
const PROBE_ROWS: usize = 8;
pub(super) type Packet<'a> = (usize, &'a [Reading], &'a [Reading]);

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum Expiry {
    #[default]
    None,
    Deadline,
    Adverse,
    Both,
}

impl Expiry {
    fn deadline(self) -> bool {
        matches!(self, Self::Deadline | Self::Both)
    }

    fn adverse(self) -> bool {
        matches!(self, Self::Adverse | Self::Both)
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum PartialCheck {
    #[default]
    Off,
    Suspicious,
    EvidenceOnly,
    AfterGap,
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum ProbeTiming {
    #[default]
    LegacyNext,
    SameDelivery,
    NextDelivery,
    NextRenewal,
    NextPersistent,
    NextSelective,
}

impl ProbeTiming {
    fn renews(self) -> bool {
        matches!(
            self,
            Self::NextRenewal | Self::NextPersistent | Self::NextSelective
        )
    }

    fn needs_persistence(self) -> bool {
        matches!(self, Self::NextPersistent | Self::NextSelective)
    }
}

#[derive(Clone, Copy)]
struct PendingProbe {
    banks: [usize; PROBE_BANKS],
    paid: bool,
}

#[derive(Clone, Copy)]
struct Renewal {
    evidence: usize,
    until: usize,
}

fn persists(last: &Forecast, evidence: usize, output: usize) -> bool {
    let survival = |t: usize| {
        t.checked_sub(last.source).and_then(|age| match age {
            0 => Some(1.),
            _ => last.environment.get(age - 1).copied(),
        })
    };
    evidence < output
        && survival(evidence)
            .zip(survival(output))
            .is_some_and(|(from, to)| from >= MIN_EVIDENCE_SURVIVAL && to >= MIN_PERSISTENCE * from)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Controls {
    pub expiry: Expiry,
    pub persistence: bool,
    pub validation: bool,
    pub partial: PartialCheck,
    pub probe_timing: ProbeTiming,
    pub resume: Resume,
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum Resume {
    #[default]
    Normal,
    Regress,
    Verify,
    Source,
    Reserve,
}

#[derive(Clone, Copy)]
pub(super) enum BatchPriority {
    Oldest,
    Newest,
    Deadline,
    AgeGap,
    Disagreement,
    Conditional,
    CommonRates,
    Common,
    Retain,
    Guard,
    Horizon,
}

pub(super) const MAX_BATCH: usize = 3;
const MATCHED_BANKS: usize = 8;
const SHORT_DEADLINE: u8 = 1;
const AGE_GAP: u8 = 2;
const DISAGREEMENT: u8 = 4;

#[derive(Clone, Copy, Default)]
struct Retention {
    candidate_next: bool,
    older_after_next: bool,
    extends_horizon: bool,
}

impl BatchPriority {
    fn prefers_newest(self, signals: u8, retention: Retention) -> bool {
        let supported = signals.count_ones() >= 2;
        let change = signals & DISAGREEMENT != 0;
        match self {
            Self::Oldest => false,
            Self::Newest => true,
            Self::Deadline => signals & SHORT_DEADLINE != 0,
            Self::AgeGap => signals & AGE_GAP != 0,
            Self::Disagreement => signals & DISAGREEMENT != 0,
            Self::Conditional | Self::CommonRates | Self::Common => supported,
            Self::Retain => supported && (change || !retention.candidate_next),
            Self::Guard => {
                supported && (change || !(retention.candidate_next || retention.older_after_next))
            }
            Self::Horizon => (supported && change) || retention.extends_horizon,
        }
    }

    fn uses_common_banks(self) -> bool {
        self.uses_matched_change() || matches!(self, Self::CommonRates)
    }

    fn uses_matched_change(self) -> bool {
        matches!(
            self,
            Self::Common | Self::Retain | Self::Guard | Self::Horizon
        )
    }
}

#[derive(Clone, Copy, Default)]
struct MonitorSummary {
    compared: u32,
    changed: u32,
    adverse: bool,
}

impl From<&Observation> for MonitorSummary {
    fn from(observation: &Observation) -> Self {
        Self {
            compared: observation.compared.count_ones(),
            changed: observation.detected.count_ones(),
            adverse: observation.adverse,
        }
    }
}

fn ranking_signals(
    now: usize,
    older: (usize, MonitorSummary),
    newer: (usize, MonitorSummary),
) -> u8 {
    let (old_source, old) = older;
    let (new_source, new) = newer;
    let short = MAX_LEAD - (now + 1 - old_source) <= 1;
    let age_gap = new_source - old_source >= 2;
    // Rotation may compare disjoint banks. Compare rates across each
    // packet's valid comparisons, not the physical bank masks.
    let rates_differ = (old.changed * new.compared).abs_diff(new.changed * old.compared) * 4
        >= old.compared * new.compared;
    let disagree =
        old.compared.min(new.compared) >= 8 && (rates_differ || old.adverse != new.adverse);
    (u8::from(short) * SHORT_DEADLINE)
        | (u8::from(age_gap) * AGE_GAP)
        | (u8::from(disagree) * DISAGREEMENT)
}

#[derive(Default)]
pub(super) struct BatchTick {
    pub trained_source: Option<usize>,
    pub scanned: usize,
    pub decision: Decision,
    pub deployment_blocks: u8,
    pub choice: bool,
    pub signals: u8,
    pub oldest_eligible: Option<usize>,
    pub shared_scans: usize,
    pub candidate_next: bool,
    pub older_after_next: bool,
}

/// Evaluation-only snapshot after all monitoring and before the training slot.
pub(super) struct BatchFork<'a> {
    before: Learner,
    candidates: [Packet<'a>; 2],
    after_gap: bool,
}

struct ForkCapture<'a> {
    onset: Option<usize>,
    snapshot: Option<BatchFork<'a>>,
}

type Replayed = (Learner, BatchTick);

impl BatchFork<'_> {
    pub fn sources(&self) -> [usize; 2] {
        self.candidates.map(|packet| packet.0)
    }

    pub fn branches(self, now: usize, chosen: usize, backend: &mut Backend) -> (Learner, Learner) {
        let (alternative, (hold, _)) = self.replay(now, chosen, backend, false);
        (alternative.unwrap().0, hold)
    }

    // Reserve the same first slot in all three paths. Its four credits cannot
    // be carried forward by the path that chooses to leave it unused.
    pub fn replay_reserved(
        self,
        now: usize,
        chosen: usize,
        backend: &mut Backend,
    ) -> (Option<Replayed>, Replayed) {
        self.replay(now, chosen, backend, true)
    }

    fn replay(
        self,
        now: usize,
        chosen: usize,
        backend: &mut Backend,
        reserve: bool,
    ) -> (Option<Replayed>, Replayed) {
        let [old, new] = self.candidates;
        assert!(chosen == old.0 || chosen == new.0);
        let mut hold = self.before;
        let alternative = if old.0 == new.0 {
            None
        } else {
            let mut learner = hold.clone();
            let packet = if chosen == old.0 { new } else { old };
            let decision = learner.train_batch(now, packet, self.after_gap, backend);
            let mut tick = Tick::default();
            learner.expire(now, &mut tick);
            Some((
                learner,
                BatchTick {
                    trained_source: Some(packet.0),
                    decision,
                    deployment_blocks: tick.deployment_blocks,
                    ..BatchTick::default()
                },
            ))
        };
        if reserve {
            hold.credit -= 4;
        }
        hold.forecast.advance(now, None, backend);
        let mut tick = Tick::default();
        hold.expire(now, &mut tick);
        let abstained = BatchTick {
            deployment_blocks: tick.deployment_blocks,
            ..BatchTick::default()
        };
        (alternative, (hold, abstained))
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Validation {
    #[default]
    Clear,
    Prepare,
    Verify,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Schedule {
    Fixed,
    Rotate,
    Full4,
    Hybrid8,
    RotateEnergy,
}

impl Schedule {
    fn banks(self, packet: usize) -> u64 {
        match self {
            Self::Fixed => QUARTER,
            Self::Rotate | Self::RotateEnergy => QUARTER << (packet % 4),
            Self::Full4 if packet % 4 == 3 => ALL,
            Self::Hybrid8 if packet % 8 == 7 => ALL,
            Self::Hybrid8 if packet & 1 == 0 => QUARTER << ((packet / 2) % 4),
            _ => 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Snapshot {
    slope: Matrix,
    present: u8,
    source: usize,
}

#[derive(Clone, Copy, Default)]
struct BatchEvidence {
    summary: MonitorSummary,
    common: [Option<Snapshot>; MATCHED_BANKS],
}

fn matched_change(earlier: &BatchEvidence, later: &BatchEvidence) -> bool {
    let mut compared = 0;
    let mut changed = 0;
    for (older, newer) in earlier.common.iter().zip(&later.common) {
        if let Some((old, new)) = (*older).zip(*newer) {
            let common_states = old.present & new.present;
            if common_states.count_ones() >= 2 {
                compared += 1;
                let (energy, centered, _) = difference(&new.slope, &old, common_states);
                changed += usize::from(energy > 0.015 && centered > 0.009);
            }
        }
    }
    compared >= 4 && changed >= 2
}

fn take_banks(mut mask: u64, count: usize) -> u64 {
    let mut result = 0;
    for _ in 0..count {
        let bit = 1u64.checked_shl(mask.trailing_zeros()).unwrap_or(0);
        result |= bit;
        mask ^= bit;
    }
    result
}

#[derive(Clone, Copy)]
struct CommonChange {
    before: Snapshot,
    onset: Snapshot,
}

#[derive(Clone)]
struct Monitor {
    previous: [Option<Snapshot>; BANKS],
    packets: usize,
    quiet: usize,
    changed: bool,
    common: [Option<CommonChange>; BANKS],
}

impl Default for Monitor {
    fn default() -> Self {
        Self {
            previous: [None; BANKS],
            packets: 0,
            quiet: 0,
            changed: false,
            common: [None; BANKS],
        }
    }
}

#[derive(Default)]
pub(super) struct Observation {
    pub scanned: u64,
    pub compared: u64,
    pub detected: u64,
    pub confirmed: u64,
    pub(super) adverse: bool,
}

fn difference(current: &Matrix, old: &Snapshot, common: u8) -> (f64, f64, Vector) {
    let n = f64::from(common.count_ones());
    let mut sum = [0.; 4];
    let mut square = 0.;
    for (s, (row, past)) in current.iter().zip(old.slope).enumerate() {
        if common & (1 << s) != 0 {
            for ((total, a), b) in sum.iter_mut().zip(row).zip(past) {
                let d = a - b;
                *total += d;
                square += d * d;
            }
        }
    }
    let energy = square / (4. * n);
    let centered = energy - dot(sum, sum) / (4. * n * n);
    (energy, centered, sum.map(|v| v / n))
}

impl CommonChange {
    fn confirmed(self, latest: Snapshot) -> bool {
        let states = self.before.present & self.onset.present & latest.present;
        if latest.source - self.onset.source > 12 || states.count_ones() < 2 {
            return false;
        }
        let (_, _, first) = difference(&self.onset.slope, &self.before, states);
        let (energy, _, second) = difference(&latest.slope, &self.before, states);
        let overlap = dot(first, second);
        energy > 0.015 && overlap > 0.5 * dot(first, first) && overlap > 0.5 * dot(second, second)
    }
}

impl Monitor {
    fn observe(
        &mut self,
        schedule: Schedule,
        anchor: &Model,
        source: usize,
        edit: &[Reading],
        options: Option<(&Model, Controls)>,
    ) -> Observation {
        let scanned = schedule.banks(self.packets);
        self.observe_on(schedule, scanned, anchor, source, edit, options)
    }

    fn observe_on(
        &mut self,
        schedule: Schedule,
        scanned: u64,
        anchor: &Model,
        source: usize,
        edit: &[Reading],
        options: Option<(&Model, Controls)>,
    ) -> Observation {
        self.packets += 1;
        if scanned == 0 {
            return Observation::default();
        }
        let banks: Vec<_> = (0..BANKS).filter(|&b| scanned & (1 << b) != 0).collect();
        let mut slopes = vec![[[0.; 4]; 4]; banks.len()];
        let mut counts = [0usize; 4];
        for row in edit.iter().take(SAMPLES) {
            let s = state(anchor.gate, &row.input);
            counts[s] += 1;
            for (&b, slope) in banks.iter().zip(&mut slopes) {
                let y = row.aligned(b);
                for (j, x) in slope[s].iter_mut().enumerate() {
                    *x += row.input.x * (y[j] - anchor.banks[b].offset[s][j]);
                }
            }
        }
        let present = counts
            .iter()
            .enumerate()
            .fold(0u8, |mask, (s, &n)| mask | (u8::from(n > 0) << s));
        let mut result = Observation {
            scanned,
            ..Observation::default()
        };
        for (b, mut slope) in banks.into_iter().zip(slopes) {
            for (row, n) in slope.iter_mut().zip(counts) {
                if n > 0 {
                    *row = row.map(|v| v / n as f64);
                }
            }
            let latest = Snapshot {
                slope,
                present,
                source,
            };
            if let Some(old) = &self.previous[b] {
                let common = present & old.present;
                if source - old.source <= 12 && common.count_ones() >= 2 {
                    result.compared |= 1 << b;
                    let (energy, centered, _) = difference(&latest.slope, old, common);
                    let mut changed = energy > 0.015
                        && (matches!(schedule, Schedule::RotateEnergy) || centered > 0.009);
                    if options.is_some_and(|(_, c)| c.persistence) {
                        if let Some(pending) = self.common[b].take() {
                            // A return to the pre-change reference cancels a transient,
                            // even if the newest step back looked like another shift.
                            if pending.confirmed(latest) {
                                changed = true;
                                result.confirmed |= 1 << b;
                            } else {
                                let reference_states = present & pending.before.present;
                                changed = reference_states.count_ones() >= 2 && {
                                    let (energy, centered, _) = difference(
                                        &latest.slope,
                                        &pending.before,
                                        reference_states,
                                    );
                                    energy > 0.015 && centered > 0.009
                                };
                            }
                        } else if energy > 0.015 && !changed {
                            self.common[b] = Some(CommonChange {
                                before: *old,
                                onset: latest,
                            });
                        }
                    }
                    if changed {
                        result.detected |= 1 << b;
                        if let Some((candidate, _)) = options.filter(|(_, c)| c.expiry.adverse()) {
                            let excess = (0..4)
                                .filter(|&s| present & (1 << s) != 0)
                                .map(|s| {
                                    distance(latest.slope[s], candidate.banks[b].slope[s])
                                        - distance(latest.slope[s], anchor.banks[b].slope[s])
                                })
                                .sum::<f64>()
                                / f64::from(present.count_ones());
                            result.adverse |= excess > 0.025;
                        }
                    }
                } else {
                    self.common[b] = None;
                }
            }
            self.previous[b] = Some(latest);
        }
        if result.detected != 0 {
            self.changed = true;
            // A common shift already seen on two visits is a reason to test
            // a candidate. An independent structured jump still resets quiet.
            self.quiet = if result.detected == result.confirmed {
                32
            } else {
                0
            };
        } else if result.compared != 0 {
            self.quiet = (self.quiet + result.compared.count_ones() as usize).min(BANKS);
        } else {
            self.quiet = 0;
        }
        result
    }
}

#[derive(Default)]
pub(super) struct Tick {
    pub decision: Decision,
    pub observation: Observation,
    pub train: bool,
    pub validation: u8, // 1 = attempted and rejected, 2 = passed
    pub expired: bool,
    pub expire_deadline: bool,
    pub expire_adverse: bool,
    // Low bits, in order: absent, deadline, adverse, no current gain,
    // below forecast threshold, and pending validation.
    pub deployment_blocks: u8,
    pub partial: u8, // 1 = attempted and rejected, 2 = passed
    pub probe_reserved: bool,
    pub probe_charged: bool,
    pub same_delivery: bool,
    pub renewal_granted: bool,
    pub renewal_used: bool,
    pub resume_train: bool,
    pub resume_compare: bool,
    pub resume_promoted: bool,
    pub resume_deferred: bool,
}

#[derive(Clone)]
pub(super) struct Learner {
    pub forecast: Forecaster,
    schedule: Schedule,
    monitor: Monitor,
    last_training: Option<usize>,
    reset_on_resume: bool,
    credit: usize,
    controls: Controls,
    validation: Validation,
    last_delivery: Option<usize>,
    last_source: Option<usize>,
    adverse_at: Option<usize>,
    gap_unchecked: bool,
    probe: Option<PendingProbe>,
    renewal: Option<Renewal>,
    resume_followup: bool,
}

impl Learner {
    pub fn new(model: &Model, schedule: Schedule) -> Self {
        Self::with_controls(model, schedule, Controls::default())
    }

    pub fn with_controls(model: &Model, schedule: Schedule, controls: Controls) -> Self {
        Self {
            forecast: Forecaster::new(model),
            schedule,
            monitor: Monitor::default(),
            last_training: None,
            reset_on_resume: false,
            credit: 0,
            controls,
            validation: Validation::Clear,
            last_delivery: None,
            last_source: None,
            adverse_at: None,
            gap_unchecked: false,
            probe: None,
            renewal: None,
            resume_followup: false,
        }
    }

    pub fn advance(
        &mut self,
        anchor: &Model,
        now: usize,
        packet: Option<Packet<'_>>,
        backend: &mut Backend,
    ) -> Tick {
        self.advance_with_holdout(anchor, now, packet, &[], backend)
    }

    pub fn advance_with_holdout(
        &mut self,
        anchor: &Model,
        now: usize,
        packet: Option<Packet<'_>>,
        holdout: &[Reading],
        backend: &mut Backend,
    ) -> Tick {
        self.advance_sample(anchor, now, packet, holdout, backend, None)
    }

    fn advance_sample<'a>(
        &mut self,
        anchor: &Model,
        now: usize,
        packet: Option<Packet<'a>>,
        holdout: &[Reading],
        backend: &mut Backend,
        capture: Option<&mut ForkCapture<'a>>,
    ) -> Tick {
        let since_delivery = self.last_delivery.map(|t| now - t);
        if since_delivery == Some(DELIVERY_GAP) {
            if self.controls.validation {
                self.validation = Validation::Prepare;
                self.forecast.serving.enabled = false;
            }
            if self.controls.partial != PartialCheck::Off {
                self.gap_unchecked = true;
                self.probe = None;
                self.renewal = None;
            }
        }
        let Some((source, edit, guard)) = packet else {
            self.forecast.advance(now, None, backend);
            let mut tick = Tick::default();
            self.expire(now, &mut tick);
            return tick;
        };
        self.last_delivery = Some(now);
        let (observation, source_gap) = self.observe_packet(anchor, source, edit, None);
        let ready = self.ready(now, source);
        // Reserve room for a possible check before training the first
        // candidate after a gap, if packets are stale enough for that policy.
        let selective = self.controls.probe_timing == ProbeTiming::NextSelective;
        let can_probe = !selective || now - source >= MIN_PROBE_DELAY;
        let reserve = self.gap_unchecked
            && can_probe
            && self.controls.probe_timing != ProbeTiming::LegacyNext;
        let available = self.credit >= 4 + usize::from(reserve);
        let first = match self.controls.resume {
            Resume::Source | Resume::Reserve => source_gap,
            _ => since_delivery.is_some_and(|n| n >= DELIVERY_GAP),
        };
        let followup = std::mem::take(&mut self.resume_followup) && since_delivery == Some(1);
        let resume = self.controls.resume != Resume::Normal
            && (first || followup)
            && available
            && now + 1 - source <= MAX_LEAD;
        let compare = resume && self.can_verify(now, source);
        let priority = resume && (first || compare);
        // Leave enough credit for a full training step after a discretionary
        // update. The regular admission rule uses the same budget as before.
        let defer =
            priority && !ready && self.controls.resume == Resume::Reserve && self.credit < 8;
        let early_train = priority && !defer;
        let mut tick = Tick {
            observation,
            resume_deferred: defer,
            ..Tick::default()
        };
        if let Some(probe) = self.probe.take() {
            if !probe.paid {
                // Every arrival supplies at least one verification credit.
                self.credit -= 1;
                tick.probe_charged = true;
            }
            let rows = if self.controls.probe_timing == ProbeTiming::LegacyNext {
                guard
            } else {
                holdout
            };
            self.check_probe(anchor, rows, &probe.banks, &mut tick);
            if tick.partial == 2 && self.controls.probe_timing.renews() {
                tick.renewal_granted = self.renew(now, source);
            }
            self.forecast.advance(now, None, backend);
        } else if compare && self.controls.resume == Resume::Verify {
            let (banks, _) = self.probe_banks(anchor, now, source);
            self.credit -= 1;
            tick.probe_charged = true;
            tick.same_delivery = true;
            tick.resume_compare = true;
            self.check_probe(anchor, holdout, &banks, &mut tick);
            self.forecast.advance(now, None, backend);
        } else if available && self.validation == Validation::Verify {
            self.credit -= 4;
            let passed = guard_supports(&self.forecast.staging.active, anchor, guard);
            tick.validation = if passed { 2 } else { 1 };
            self.validation = Validation::Clear;
            if !passed {
                self.forecast.last = None;
            }
            self.forecast.advance(now, None, backend);
        } else if available && (ready || early_train) {
            if let Some(capture) = capture.filter(|c| c.onset.is_some_and(|s| source >= s)) {
                let packet = (source, edit, guard);
                capture.snapshot = Some(BatchFork {
                    before: self.clone(),
                    candidates: [packet; 2],
                    after_gap: first,
                });
            }
            tick.decision = self.train(now, (source, edit, guard), backend);
            tick.train = true;
            tick.resume_train = early_train;
            tick.resume_compare = compare;
            tick.resume_promoted = early_train && !ready;
            self.resume_followup = early_train && first && !compare;
            if self.validation == Validation::Prepare && self.forecast.serving.enabled {
                self.validation = Validation::Verify;
            }
        } else {
            // A skipped training slot need not break a stable run.
            self.reset_on_resume |= !ready || tick.observation.detected != 0;
            self.forecast.advance(now, None, backend);
        }
        self.expire(now, &mut tick);
        if self.gap_unchecked && self.forecast.serving.enabled {
            self.gap_unchecked = false;
            // Screen the earliest possible next arrival. When the check runs,
            // use its actual observation and arrival times.
            if can_probe && (!selective || self.renewal_window(now + 1, source + 1).is_some()) {
                let (banks, suspicious) = self.probe_banks(anchor, now, source);
                if suspicious {
                    self.schedule_probe(anchor, holdout, banks, &mut tick);
                }
            }
        }
        tick
    }

    pub fn advance_batch(
        &mut self,
        anchor: &Model,
        now: usize,
        packets: &[Packet<'_>],
        order: BatchPriority,
        backend: &mut Backend,
    ) -> BatchTick {
        self.advance_batch_inner(anchor, now, packets, order, backend, None)
    }

    pub fn advance_batch_audited<'a>(
        &mut self,
        anchor: &Model,
        now: usize,
        packets: &[Packet<'a>],
        order: BatchPriority,
        backend: &mut Backend,
    ) -> (BatchTick, Option<BatchFork<'a>>) {
        self.capture_batch(anchor, now, packets, order, backend, None)
    }

    pub fn capture_batch<'a>(
        &mut self,
        anchor: &Model,
        now: usize,
        packets: &[Packet<'a>],
        order: BatchPriority,
        backend: &mut Backend,
        onset: Option<usize>,
    ) -> (BatchTick, Option<BatchFork<'a>>) {
        let mut capture = ForkCapture {
            onset,
            snapshot: None,
        };
        let tick =
            self.advance_batch_inner(anchor, now, packets, order, backend, Some(&mut capture));
        (tick, capture.snapshot)
    }

    fn advance_batch_inner<'a>(
        &mut self,
        anchor: &Model,
        now: usize,
        packets: &[Packet<'a>],
        order: BatchPriority,
        backend: &mut Backend,
        capture: Option<&mut ForkCapture<'a>>,
    ) -> BatchTick {
        if packets.len() <= 1 {
            let packet = packets.first().copied();
            let tick = self.advance_sample(anchor, now, packet, &[], backend, capture);
            return BatchTick {
                trained_source: packet.filter(|_| tick.train).map(|p| p.0),
                scanned: tick.observation.scanned.count_ones() as usize,
                decision: tick.decision,
                deployment_blocks: tick.deployment_blocks,
                choice: false,
                signals: 0,
                oldest_eligible: None,
                shared_scans: 0,
                candidate_next: false,
                older_after_next: false,
            };
        }
        assert!(packets.len() <= MAX_BATCH);
        assert!(self.controls.resume == Resume::Source);
        assert!(self.controls.partial == PartialCheck::Off && !self.controls.validation);
        let previous_delivery = self.last_delivery.replace(now);
        let followup = std::mem::take(&mut self.resume_followup)
            && previous_delivery.is_some_and(|t| now - t == 1);
        let mut first_after_gap = None;
        let mut detected = false;
        let mut scanned = 0;
        let common = if order.uses_common_banks() {
            let first = self.schedule.banks(self.monitor.packets);
            let half = if (self.monitor.packets / 4).is_multiple_of(2) {
                0xffff_ffff
            } else {
                0xffff_ffff_0000_0000
            };
            take_banks(first & half, MATCHED_BANKS)
        } else {
            0
        };
        let mut evidence = [BatchEvidence::default(); MAX_BATCH];
        for (&(source, edit, _), evidence) in packets.iter().zip(&mut evidence) {
            let mask = (common != 0).then(|| {
                let rotating = self.schedule.banks(self.monitor.packets);
                common | take_banks(rotating & !common, MATCHED_BANKS)
            });
            let (observation, source_gap) = self.observe_packet(anchor, source, edit, mask);
            evidence.summary = (&observation).into();
            if mask.is_some() {
                for (bank, snapshot) in (0..BANKS)
                    .filter(|&bank| common & (1 << bank) != 0)
                    .zip(&mut evidence.common)
                {
                    *snapshot = self.monitor.previous[bank];
                }
            }
            if source_gap {
                first_after_gap = Some(source);
            }
            scanned += observation.scanned.count_ones() as usize;
            detected |= observation.detected != 0;
        }
        // Monitor every packet in order before either policy spends its one
        // training slot. A batch spanning a gap trains only after the gap.
        let eligible = |source| {
            now + 1 - source <= MAX_LEAD
                && first_after_gap.is_none_or(|first| source >= first)
                && (self.ready(now, source)
                    || first_after_gap.is_some()
                    || (followup && self.can_verify(now, source)))
        };
        let mut eligible_packets = packets
            .iter()
            .copied()
            .zip(evidence)
            .filter(|(p, _)| eligible(p.0));
        let oldest = eligible_packets.next();
        let newest = eligible_packets.next_back();
        let alternatives = oldest.zip(newest);
        let signals = alternatives.map_or(0, |((older, old), (newer, new))| {
            let signals = ranking_signals(now, (older.0, old.summary), (newer.0, new.summary));
            if order.uses_matched_change() {
                (signals & !DISAGREEMENT) | (u8::from(matched_change(&old, &new)) * DISAGREEMENT)
            } else {
                signals
            }
        });
        // Check the staged candidate with all observed adverse evidence and
        // without assuming that this window's training will succeed.
        let retention =
            alternatives.map_or_else(Retention::default, |((older, _), (newer, _))| Retention {
                candidate_next: self
                    .forecast
                    .last
                    .as_ref()
                    .is_some_and(|last| self.candidate_usable_next(now, last)),
                older_after_next: now + 2 - older.0 <= MAX_LEAD,
                extends_horizon: now + 4 - older.0 > MAX_LEAD && now + 4 - newer.0 <= MAX_LEAD,
            });
        let selected = if order.prefers_newest(signals, retention) {
            newest.or(oldest)
        } else {
            oldest
        };
        let after_gap = first_after_gap.is_some();
        let (trained_source, decision) =
            if let Some((packet, _)) = selected.filter(|_| self.credit >= 4) {
                if let Some((target, ((older, _), (newer, _)))) =
                    capture
                        .zip(alternatives)
                        .filter(|(target, ((old, _), (new, _)))| {
                            target
                                .onset
                                .is_none_or(|onset| old.0 < onset && onset <= new.0)
                        })
                {
                    target.snapshot = Some(BatchFork {
                        before: self.clone(),
                        candidates: [older, newer],
                        after_gap,
                    });
                }
                (
                    Some(packet.0),
                    self.train_batch(now, packet, after_gap, backend),
                )
            } else {
                self.reset_on_resume |= selected.is_none() || detected;
                (None, self.forecast.advance(now, None, backend))
            };
        let mut tick = Tick::default();
        self.expire(now, &mut tick);
        let oldest_eligible = alternatives
            .filter(|_| trained_source.is_some())
            .map(|((older, _), _)| older.0);
        BatchTick {
            trained_source,
            scanned,
            decision,
            deployment_blocks: tick.deployment_blocks,
            choice: oldest_eligible.is_some(),
            signals,
            oldest_eligible,
            shared_scans: common.count_ones() as usize * packets.len(),
            candidate_next: retention.candidate_next && oldest_eligible.is_some(),
            older_after_next: retention.older_after_next && oldest_eligible.is_some(),
        }
    }

    pub fn credit(&self) -> usize {
        self.credit
    }

    fn train_batch(
        &mut self,
        now: usize,
        packet: Packet<'_>,
        after_gap: bool,
        backend: &mut Backend,
    ) -> Decision {
        self.resume_followup = after_gap && !self.can_verify(now, packet.0);
        self.train(now, packet, backend)
    }

    fn observe_packet(
        &mut self,
        anchor: &Model,
        source: usize,
        edit: &[Reading],
        scanned: Option<u64>,
    ) -> (Observation, bool) {
        let previous = self.last_source.replace(source);
        let options = Some((&self.forecast.staging.active, self.controls));
        let observation = if let Some(scanned) = scanned {
            self.monitor
                .observe_on(self.schedule, scanned, anchor, source, edit, options)
        } else {
            self.monitor
                .observe(self.schedule, anchor, source, edit, options)
        };
        if observation.adverse {
            self.adverse_at = Some(source);
        }
        self.credit = (self.credit + 3).min(8);
        (
            observation,
            previous.is_some_and(|s| source - s >= DELIVERY_GAP),
        )
    }

    fn training_gap(&self, source: usize) -> usize {
        self.last_training.map_or(source + 1, |last| source - last)
    }

    fn ready(&self, now: usize, source: usize) -> bool {
        self.forecast.serving.enabled
            || now - source <= 1
            || self.monitor.quiet >= 32
            || self.training_gap(source) >= 16
    }

    fn train(&mut self, now: usize, packet: Packet<'_>, backend: &mut Backend) -> Decision {
        self.credit -= 4;
        if self.reset_on_resume || self.training_gap(packet.0) > 12 {
            self.forecast.resume_training(self.monitor.changed);
        }
        self.reset_on_resume = false;
        self.last_training = Some(packet.0);
        self.monitor.changed = false;
        // New candidate forecasts need evidence specific to that candidate.
        self.renewal = None;
        self.forecast.advance(now, Some(packet), backend)
    }

    fn can_verify(&self, now: usize, source: usize) -> bool {
        self.forecast
            .last
            .as_ref()
            .is_some_and(|last| source > last.source && self.candidate_usable_next(now, last))
    }

    fn candidate_usable_next(&self, now: usize, last: &Forecast) -> bool {
        now + 1 - last.source <= MAX_LEAD
            && self.adverse_at.is_none_or(|stamp| stamp < last.source)
            && self.forecast.serving.supports(Gate::Predict, now, last)
    }

    fn schedule_probe(
        &mut self,
        anchor: &Model,
        holdout: &[Reading],
        banks: [usize; PROBE_BANKS],
        tick: &mut Tick,
    ) {
        let paid = self.controls.probe_timing != ProbeTiming::LegacyNext && self.credit > 0;
        if paid {
            self.credit -= 1;
            tick.probe_charged = true;
        }
        if paid && self.controls.probe_timing == ProbeTiming::SameDelivery {
            self.check_probe(anchor, holdout, &banks, tick);
            tick.same_delivery = true;
        } else {
            self.probe = Some(PendingProbe { banks, paid });
            self.forecast.serving.enabled = false;
            tick.probe_reserved = true;
        }
    }

    fn check_probe(
        &mut self,
        anchor: &Model,
        rows: &[Reading],
        banks: &[usize; PROBE_BANKS],
        tick: &mut Tick,
    ) {
        let passed = supports_candidate(
            &self.forecast.staging.active,
            anchor,
            rows,
            banks,
            PROBE_ROWS,
        );
        tick.partial = if passed { 2 } else { 1 };
        if !passed {
            self.forecast.last = None;
            self.renewal = None;
            self.forecast.serving.enabled = false;
        }
    }

    fn probe_banks(
        &self,
        anchor: &Model,
        now: usize,
        source: usize,
    ) -> ([usize; PROBE_BANKS], bool) {
        let candidate = &self.forecast.staging.active;
        let mut ranked = std::array::from_fn::<_, BANKS, _>(|b| {
            let prior = &anchor.banks[b].slope;
            let current = &candidate.banks[b].slope;
            let changed = (0..4).map(|s| distance(prior[s], current[s])).sum::<f64>() / 4.;
            let risk = self.monitor.previous[b]
                .filter(|snapshot| snapshot.source == source)
                .map_or(0., |snapshot| {
                    (0..4)
                        .filter(|&s| snapshot.present & (1 << s) != 0)
                        .map(|s| {
                            distance(snapshot.slope[s], current[s])
                                - distance(snapshot.slope[s], prior[s])
                        })
                        .sum::<f64>()
                        / f64::from(snapshot.present.count_ones().max(1))
                });
            (b, changed, risk)
        });
        let suspicious = match self.controls.partial {
            PartialCheck::Off => false,
            PartialCheck::AfterGap => true,
            PartialCheck::EvidenceOnly => ranked
                .iter()
                .any(|&(_, delta, risk)| delta > 0.004 && risk > 0.025),
            PartialCheck::Suspicious => {
                let doubtful = ranked
                    .iter()
                    .any(|&(_, delta, risk)| delta > 0.004 && risk > 0.008);
                let marginal = self.forecast.last.as_ref().is_some_and(|forecast| {
                    forecast
                        .validity
                        .get(now - forecast.source)
                        .is_some_and(|&p| p < 0.72)
                });
                doubtful || marginal
            }
        };
        ranked.sort_unstable_by(|a, b| {
            (b.1 + b.2.max(0.))
                .total_cmp(&(a.1 + a.2.max(0.)))
                .then(a.0.cmp(&b.0))
        });
        (std::array::from_fn(|i| ranked[i].0), suspicious)
    }

    fn renew(&mut self, now: usize, source: usize) -> bool {
        self.renewal = self.renewal_window(now, source);
        self.renewal.is_some()
    }

    fn renewal_window(&self, now: usize, source: usize) -> Option<Renewal> {
        let last = self.forecast.last.as_ref()?;
        if source <= last.source
            || now + 1 - source > MAX_LEAD
            || self.adverse_at.is_some_and(|stamp| stamp >= last.source)
        {
            return None;
        }
        let original_end = last.source + MAX_LEAD;
        let until = (source + MAX_LEAD).min(original_end + MAX_RENEWAL);
        let first_output = (now + 1).max(original_end + 1);
        (first_output <= until
            && (!self.controls.probe_timing.needs_persistence()
                || persists(last, source, first_output)))
        .then_some(Renewal {
            evidence: source,
            until,
        })
    }

    fn expire(&mut self, now: usize, tick: &mut Tick) {
        let (deadline, adverse) = self.forecast.last.as_ref().map_or((false, false), |last| {
            (
                self.controls.expiry.deadline() && now + 1 - last.source > MAX_LEAD,
                self.controls.expiry.adverse()
                    && self.adverse_at.is_some_and(|stamp| last.source <= stamp),
            )
        });
        let valid_candidate = self.forecast.last.is_some()
            && !adverse
            && self.validation == Validation::Clear
            && self.probe.is_none();
        let renewed = valid_candidate
            && deadline
            && self.renewal.is_some_and(|lease| {
                now < lease.until
                    && (!self.controls.probe_timing.needs_persistence()
                        || self
                            .forecast
                            .last
                            .as_ref()
                            .is_some_and(|last| persists(last, lease.evidence, now + 1)))
            });
        let eligible = valid_candidate && (!deadline || renewed);
        tick.renewal_used = renewed;
        let enabled = self.forecast.serving.enabled;
        tick.expire_deadline = enabled && deadline && !renewed;
        tick.expire_adverse = enabled && adverse;
        tick.expired = enabled && !eligible;
        self.forecast.serving.enabled = (enabled || renewed) && eligible;
        if !self.forecast.serving.enabled {
            // Record all active gates. A prediction failure can coincide with
            // a hard deadline or a newer observation invalidating the source.
            let absent = self.forecast.last.is_none();
            let current = self.forecast.last.as_ref().is_some_and(|last| last.current);
            tick.deployment_blocks = u8::from(absent)
                | (u8::from(deadline && !renewed) << 1)
                | (u8::from(adverse) << 2)
                | (u8::from(!absent && !current) << 3)
                | (u8::from(current && !enabled && !renewed) << 4)
                | (u8::from(self.validation != Validation::Clear || self.probe.is_some()) << 5);
        }
    }
}

fn guard_supports(candidate: &Model, anchor: &Model, guard: &[Reading]) -> bool {
    let banks = std::array::from_fn::<_, BANKS, _>(|b| b);
    supports_candidate(candidate, anchor, guard, &banks, SAMPLES)
}

fn supports_candidate(
    candidate: &Model,
    anchor: &Model,
    guard: &[Reading],
    banks: &[usize],
    rows: usize,
) -> bool {
    let mut mean = 0.;
    let mut m2 = 0.;
    let mut count = 0.;
    for reading in guard.iter().take(rows) {
        let s = state(anchor.gate, &reading.input);
        let x = reading.input.x;
        let mut gain = 0.;
        for &b in banks {
            let y = reading.aligned(b);
            gain += distance(anchor.banks[b].predict(s, x), y)
                - distance(candidate.banks[b].predict(s, x), y);
        }
        gain /= banks.len() as f64;
        count += 1.;
        let delta = gain - mean;
        mean += delta / count;
        m2 += delta * (gain - mean);
    }
    count >= 2. && mean > 0.0001 && mean > 1.5 * (m2.max(0.) / (count * (count - 1.))).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_respect_the_budget_at_every_prefix() {
        for schedule in [
            Schedule::Fixed,
            Schedule::Rotate,
            Schedule::Full4,
            Schedule::Hybrid8,
            Schedule::RotateEnergy,
        ] {
            let mut used = 0;
            for packet in 0..16 {
                used += schedule.banks(packet).count_ones() as usize;
                assert!(used <= (packet + 1) * 16);
                if packet % 8 == 7 {
                    assert_eq!(used, (packet + 1) * 16);
                }
            }
        }
    }

    #[test]
    fn rotated_history_compares_physical_banks_and_finds_blind_group() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut monitor = Monitor::default();
        for source in 0..8 {
            let edit: Vec<_> = (0..16)
                .map(|i| {
                    let mut tokens = [2; WIDTH];
                    tokens[0] = (i % 2) as u32;
                    tokens[1] = (4 + (i / 2) % 2) as u32;
                    let mut channels = [[0.; 4]; BANKS];
                    if source >= 4 {
                        channels[1].fill(if i % 2 == 0 { 0.6 } else { -0.6 });
                    }
                    Reading {
                        input: Input { tokens, x: 1. },
                        channels,
                        frame: 0,
                    }
                })
                .collect();
            let o = monitor.observe(Schedule::Rotate, &anchor, source, &edit, None);
            assert_eq!(o.compared, if source < 4 { 0 } else { o.scanned });
            assert_eq!(o.detected, if source == 5 { 1 << 1 } else { 0 });
        }
    }
    #[test]
    fn common_shift_requires_a_second_matching_visit() {
        let baseline = Snapshot {
            slope: [[0.; 4]; 4],
            present: 15,
            source: 0,
        };
        let onset = Snapshot {
            slope: [[0.5; 4]; 4],
            present: 15,
            source: 4,
        };
        let suspected = CommonChange {
            before: baseline,
            onset,
        };
        assert!(suspected.confirmed(Snapshot { source: 8, ..onset }));
        assert!(!suspected.confirmed(Snapshot {
            source: 8,
            ..baseline
        }));
        assert!(!suspected.confirmed(Snapshot {
            source: 17,
            ..onset
        }));
    }

    #[test]
    fn expiry_uses_the_next_prediction_horizon() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut learner = Learner::with_controls(
            &anchor,
            Schedule::Rotate,
            Controls {
                expiry: Expiry::Both,
                ..Controls::default()
            },
        );
        learner.forecast.last = Some(super::super::lifetime::Forecast {
            source: 10,
            ..Default::default()
        });
        learner.forecast.serving.enabled = true;
        let mut tick = Tick::default();
        learner.expire(16, &mut tick);
        assert!(!tick.expired);
        learner.expire(17, &mut tick);
        assert!(tick.expire_deadline);
        assert!(!tick.expire_adverse);
        learner.forecast.serving.enabled = true;
        learner.adverse_at = Some(10);
        learner.expire(13, &mut tick);
        assert!(tick.expire_adverse);
        assert!(!tick.expire_deadline);
    }

    #[test]
    fn post_gap_check_consumes_training_credit_without_writes() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut learner = Learner::with_controls(
            &anchor,
            Schedule::Rotate,
            Controls {
                validation: true,
                ..Controls::default()
            },
        );
        let mut backend = Backend::default();
        learner.last_delivery = Some(0);
        learner.forecast.serving.enabled = true;
        learner.advance(&anchor, DELIVERY_GAP, None, &mut backend);
        assert!(!learner.forecast.serving.enabled);
        assert!(learner.validation == Validation::Prepare);
        learner.validation = Validation::Verify;
        learner.credit = 4;
        let tick = learner.advance(&anchor, 6, Some((3, &[], &[])), &mut backend);
        assert_eq!(tick.validation, 1);
        assert!(!tick.train);
        assert_eq!(learner.credit, 3);
        assert_eq!(learner.forecast.staging.active.revision, 0);
    }
    #[test]
    fn a_partial_probe_charges_one_credit_and_cannot_change_weights() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut learner = Learner::with_controls(
            &anchor,
            Schedule::Rotate,
            Controls {
                expiry: Expiry::Both,
                partial: PartialCheck::Suspicious,
                ..Controls::default()
            },
        );
        learner.probe = Some(PendingProbe {
            banks: std::array::from_fn(|i| i),
            paid: false,
        });
        learner.credit = 4;
        let tick = learner.advance(&anchor, 6, Some((3, &[], &[])), &mut Backend::default());
        assert_eq!(tick.partial, 1);
        assert!(!tick.train);
        assert_eq!(learner.credit, 6);
        assert_eq!(learner.forecast.staging.active.revision, 0);
    }

    #[test]
    fn a_fresh_candidate_competes_for_one_delivery_after_a_gap() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let holdout: [_; PROBE_ROWS] = std::array::from_fn(|_| Reading {
            input: Input {
                tokens: [2; WIDTH],
                x: 1.,
            },
            channels: [[0.5; 4]; BANKS],
            frame: 0,
        });
        for (resume, candidate_source) in [
            (Resume::Regress, 10),
            (Resume::Verify, 10),
            (Resume::Verify, 8),
        ] {
            let mut learner = Learner::with_controls(
                &anchor,
                Schedule::Rotate,
                Controls {
                    expiry: Expiry::Both,
                    resume,
                    ..Controls::default()
                },
            );
            learner.last_delivery = Some(10);
            learner.last_training = Some(candidate_source);
            learner.credit = 2;
            learner.forecast.staging.active.banks.fill(Bank {
                offset: [[0.; 4]; 4],
                slope: [[0.5; 4]; 4],
            });
            learner.forecast.last = Some(Forecast {
                source: candidate_source,
                current: true,
                validity: [1.; super::super::lifetime::H],
                ..Default::default()
            });
            let tick = learner.advance_with_holdout(
                &anchor,
                15,
                Some((12, &[], &[])),
                &holdout,
                &mut Backend::default(),
            );
            let verify = candidate_source == 10 && resume == Resume::Verify;
            assert_eq!(tick.resume_compare, candidate_source == 10);
            assert_eq!(tick.resume_train, !verify);
            assert_eq!(tick.train, !verify);
            assert_eq!(tick.partial, if verify { 2 } else { 0 });
            assert_eq!(learner.credit, if verify { 4 } else { 1 });
            assert_eq!(learner.resume_followup, candidate_source == 8);
            assert!(!tick.renewal_granted);
        }
    }

    #[test]
    fn resuming_can_distinguish_late_delivery_from_missing_observations() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        for (resume, delivered, source, balance, promoted, deferred) in [
            (Resume::Regress, 11, 11, 4, true, false),
            (Resume::Source, 11, 11, 4, false, false),
            (Resume::Regress, 16, 15, 4, false, false),
            (Resume::Source, 16, 15, 4, true, false),
            (Resume::Reserve, 16, 15, 4, false, true),
            (Resume::Reserve, 16, 15, 5, true, false),
        ] {
            let mut learner = Learner::with_controls(
                &anchor,
                Schedule::Rotate,
                Controls {
                    expiry: Expiry::Both,
                    resume,
                    ..Controls::default()
                },
            );
            learner.last_delivery = Some(delivered);
            learner.last_source = Some(10);
            learner.last_training = Some(10);
            learner.credit = balance;
            let tick = learner.advance(
                &anchor,
                17,
                Some((source, &[], &[])),
                &mut Backend::default(),
            );
            assert_eq!(tick.resume_promoted, promoted);
            assert_eq!(tick.resume_deferred, deferred);
            assert_eq!(tick.train, promoted);
            assert_eq!(learner.credit, balance + 3 - 4 * usize::from(promoted));
        }
    }

    #[test]
    fn a_delivery_batch_monitors_both_packets_and_trains_at_most_once() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        for (order, newest, expected) in [
            (BatchPriority::Oldest, 10, 9),
            (BatchPriority::Newest, 10, 10),
            (BatchPriority::Oldest, 14, 14),
        ] {
            let mut learner = Learner::with_controls(
                &anchor,
                Schedule::Rotate,
                Controls {
                    expiry: Expiry::Both,
                    resume: Resume::Source,
                    ..Controls::default()
                },
            );
            learner.last_source = Some(8);
            learner.last_delivery = Some(10);
            learner.last_training = Some(8);
            learner.forecast.serving.enabled = true;
            let tick = learner.advance_batch(
                &anchor,
                15,
                &[(9, &[], &[]), (newest, &[], &[])],
                order,
                &mut Backend::default(),
            );
            assert_eq!(tick.trained_source, Some(expected));
            assert_eq!(tick.scanned, 32);
            assert_eq!(learner.credit, 2);
            assert_eq!(learner.last_source, Some(newest));
            assert_eq!(learner.forecast.last.unwrap().source, expected);
        }
    }

    #[test]
    fn conditional_batch_selection_requires_two_supported_indicators() {
        let quiet = MonitorSummary {
            compared: 16,
            ..MonitorSummary::default()
        };
        let changed = MonitorSummary {
            changed: 4,
            ..quiet
        };
        let sparse = MonitorSummary {
            compared: 7,
            changed: 4,
            ..quiet
        };
        let deadline_and_gap = ranking_signals(15, (9, quiet), (11, quiet));
        assert_eq!(deadline_and_gap, SHORT_DEADLINE | AGE_GAP);
        let gap_and_disagreement = ranking_signals(15, (11, quiet), (13, changed));
        assert_eq!(gap_and_disagreement, AGE_GAP | DISAGREEMENT);
        let unconfirmed_gap = ranking_signals(15, (11, quiet), (13, sparse));
        assert_eq!(unconfirmed_gap, AGE_GAP);
        let retention = Retention::default();
        assert!(BatchPriority::Conditional.prefers_newest(deadline_and_gap, retention));
        assert!(BatchPriority::Conditional.prefers_newest(gap_and_disagreement, retention));
        assert!(!BatchPriority::Conditional.prefers_newest(unconfirmed_gap, retention));
    }

    #[test]
    fn retention_limits_only_switches_without_a_matched_change() {
        let timing = SHORT_DEADLINE | AGE_GAP;
        let live = Retention {
            candidate_next: true,
            older_after_next: false,
            ..Retention::default()
        };
        let fallback = Retention {
            candidate_next: false,
            older_after_next: true,
            ..Retention::default()
        };
        assert!(!BatchPriority::Retain.prefers_newest(timing, live));
        assert!(BatchPriority::Retain.prefers_newest(timing, fallback));
        assert!(!BatchPriority::Guard.prefers_newest(timing, live));
        assert!(!BatchPriority::Guard.prefers_newest(timing, fallback));
        assert!(BatchPriority::Guard.prefers_newest(timing, Retention::default()));
        assert!(BatchPriority::Guard.prefers_newest(timing | DISAGREEMENT, live));
        assert!(BatchPriority::Guard.prefers_newest(AGE_GAP | DISAGREEMENT, fallback));
        assert!(BatchPriority::Horizon.prefers_newest(
            0,
            Retention {
                extends_horizon: true,
                ..Retention::default()
            }
        ));
        assert!(!BatchPriority::Horizon.prefers_newest(timing, fallback));
    }

    #[test]
    fn candidate_lookahead_rechecks_deadline_adverse_evidence_and_forecast() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut learner = Learner::new(&anchor, Schedule::Rotate);
        let mut forecast = Forecast {
            source: 10,
            current: true,
            validity: [0.55; super::super::lifetime::H],
            ..Forecast::default()
        };
        assert!(!learner.candidate_usable_next(16, &forecast));
        learner.forecast.serving.enabled = true;
        assert!(learner.candidate_usable_next(16, &forecast));
        assert!(!learner.candidate_usable_next(17, &forecast));
        learner.adverse_at = Some(10);
        assert!(!learner.candidate_usable_next(16, &forecast));
        learner.adverse_at = None;
        forecast.current = false;
        assert!(!learner.candidate_usable_next(16, &forecast));
    }

    #[test]
    fn same_bank_match_distinguishes_state_dependent_change_from_shared_direction() {
        let snapshot = |slope, source| {
            Some(Snapshot {
                slope,
                source,
                present: 15,
            })
        };
        let older = BatchEvidence {
            common: [snapshot([[0.; 4]; 4], 7); MATCHED_BANKS],
            ..BatchEvidence::default()
        };
        let mut newer = BatchEvidence {
            common: [snapshot([[0.5; 4]; 4], 8); MATCHED_BANKS],
            ..BatchEvidence::default()
        };
        assert!(!matched_change(&older, &newer));
        newer.common[0..2].fill(snapshot([[0.5; 4], [-0.5; 4], [0.5; 4], [-0.5; 4]], 8));
        assert!(matched_change(&older, &newer));
    }

    #[test]
    fn forecast_fork_uses_the_other_observation_without_spending_the_live_budget() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut live = Learner::with_controls(
            &anchor,
            Schedule::Rotate,
            Controls {
                expiry: Expiry::Both,
                resume: Resume::Source,
                ..Controls::default()
            },
        );
        live.forecast.serving.enabled = true;
        let mut regular = live.clone();
        let packets: [Packet<'_>; 2] = [(9, &[], &[]), (10, &[], &[])];
        let mut backend = Backend::default();
        let ordinary =
            regular.advance_batch(&anchor, 15, &packets, BatchPriority::Retain, &mut backend);
        let (audited, fork) =
            live.advance_batch_audited(&anchor, 15, &packets, BatchPriority::Retain, &mut backend);
        assert_eq!(ordinary.trained_source, Some(9));
        assert_eq!(ordinary.trained_source, audited.trained_source);
        let (alternate, hold) = fork.unwrap().branches(15, 9, &mut backend);
        assert_eq!(alternate.forecast.last.unwrap().source, 10);
        assert!(hold.forecast.last.is_none());
        assert_eq!(live.forecast.last.unwrap().source, 9);
        assert_eq!(
            live.forecast.staging.active,
            regular.forecast.staging.active
        );
        assert_eq!(live.credit, regular.credit);
        assert_eq!(alternate.credit, live.credit);
        assert_eq!(hold.credit, live.credit + 4);
    }

    #[test]
    fn a_single_delivery_replay_reserves_the_same_slot_for_hold() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut live = Learner::with_controls(
            &anchor,
            Schedule::Rotate,
            Controls {
                expiry: Expiry::Both,
                resume: Resume::Source,
                ..Controls::default()
            },
        );
        live.credit = 4;
        live.forecast.serving.enabled = true;
        let mut backend = Backend::default();
        let (tick, fork) = live.capture_batch(
            &anchor,
            13,
            &[(10, &[], &[])],
            BatchPriority::Retain,
            &mut backend,
            Some(10),
        );
        assert_eq!(tick.trained_source, Some(10));
        assert_eq!(tick.deployment_blocks, 8); // no current gain
        let fork = fork.unwrap();
        assert_eq!(fork.sources(), [10, 10]);
        let (alternate, (hold, held_tick)) = fork.replay_reserved(13, 10, &mut backend);
        assert!(alternate.is_none());
        assert_eq!(held_tick.deployment_blocks, 1); // no candidate
        assert_eq!(live.credit(), hold.credit());
        assert_eq!(hold.last_training, None);
    }

    #[test]
    fn deployment_reports_concurrent_blockers_even_if_the_prediction_has_failed() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let controls = Controls {
            expiry: Expiry::Both,
            ..Controls::default()
        };
        let mut learner = Learner::with_controls(&anchor, Schedule::Rotate, controls);
        learner.adverse_at = Some(12);
        learner.forecast.last = Some(Forecast {
            source: 11,
            current: true,
            ..Forecast::default()
        });
        let mut tick = Tick::default();
        learner.expire(18, &mut tick);
        assert_eq!(tick.deployment_blocks, 2 | 4 | 16);
        assert!(!tick.expired);
    }

    #[test]
    fn the_two_expiry_reasons_can_be_enabled_independently() {
        for rule in [Expiry::Deadline, Expiry::Adverse] {
            let anchor = Model {
                gate: [1, 0, 2],
                banks: [Bank::ZERO; BANKS],
                revision: 0,
            };
            let mut learner = Learner::with_controls(
                &anchor,
                Schedule::Rotate,
                Controls {
                    expiry: rule,
                    ..Controls::default()
                },
            );
            learner.forecast.last = Some(super::super::lifetime::Forecast {
                source: 7,
                ..Default::default()
            });
            learner.adverse_at = Some(7);
            learner.forecast.serving.enabled = true;
            let mut tick = Tick::default();
            learner.expire(14, &mut tick);
            assert_eq!(tick.expire_deadline, rule == Expiry::Deadline);
            assert_eq!(tick.expire_adverse, rule == Expiry::Adverse);
        }
    }
    #[test]
    fn same_and_next_delivery_use_the_same_credit_and_disjoint_probe_rows() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let probe_rows: Vec<_> = (0..PROBE_ROWS)
            .map(|_| Reading {
                input: Input {
                    tokens: [2; WIDTH],
                    x: 1.,
                },
                channels: [[0.5; 4]; BANKS],
                frame: 0,
            })
            .collect();
        for timing in [ProbeTiming::SameDelivery, ProbeTiming::NextDelivery] {
            let mut learner = Learner::with_controls(
                &anchor,
                Schedule::Rotate,
                Controls {
                    expiry: Expiry::Both,
                    partial: PartialCheck::Suspicious,
                    probe_timing: timing,
                    ..Controls::default()
                },
            );
            learner.forecast.staging.active.banks.fill(Bank {
                offset: [[0.; 4]; 4],
                slope: [[0.5; 4]; 4],
            });
            learner.forecast.last = Some(super::super::lifetime::Forecast {
                source: 3,
                current: true,
                validity: [1.; super::super::lifetime::H],
                ..Default::default()
            });
            learner.forecast.serving.enabled = true;
            learner.credit = 1;
            let mut tick = Tick::default();
            learner.schedule_probe(&anchor, &probe_rows, std::array::from_fn(|b| b), &mut tick);
            assert_eq!(learner.credit, 0);
            assert!(tick.probe_charged);
            if timing == ProbeTiming::SameDelivery {
                assert_eq!(tick.partial, 2);
                assert!(learner.forecast.serving.enabled);
            } else {
                assert_eq!(tick.partial, 0);
                assert!(!learner.forecast.serving.enabled);
                // Only the separate probe rows can establish support.
                let next = learner.advance_with_holdout(
                    &anchor,
                    7,
                    Some((4, &[], &[])),
                    &probe_rows,
                    &mut Backend::default(),
                );
                assert_eq!(next.partial, 2);
                assert!(!next.probe_charged);
                assert!(!next.train);
            }
        }
    }
    #[test]
    fn positive_check_can_extend_the_same_candidate_but_adverse_evidence_vetoes() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut learner = Learner::with_controls(
            &anchor,
            Schedule::Rotate,
            Controls {
                expiry: Expiry::Both,
                partial: PartialCheck::Suspicious,
                probe_timing: ProbeTiming::NextRenewal,
                ..Controls::default()
            },
        );
        learner.forecast.last = Some(super::super::lifetime::Forecast {
            source: 10,
            current: true,
            validity: [1.; super::super::lifetime::H],
            ..Default::default()
        });
        let mut tick = Tick::default();
        // Without a check, output at 18 is beyond the seven-window expiry.
        learner.expire(17, &mut tick);
        assert!(!learner.forecast.serving.enabled);
        assert!(learner.renew(17, 11));
        learner.expire(17, &mut tick);
        assert!(tick.renewal_used && learner.forecast.serving.enabled);
        learner.expire(18, &mut tick);
        assert!(!learner.forecast.serving.enabled);
        learner.adverse_at = Some(11);
        assert!(!learner.renew(17, 11));
        learner.expire(17, &mut tick);
        assert!(!learner.forecast.serving.enabled);
    }

    #[test]
    fn persistence_is_required_at_the_first_and_each_later_extended_output() {
        let anchor = Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        };
        let mut learner = Learner::with_controls(
            &anchor,
            Schedule::Rotate,
            Controls {
                expiry: Expiry::Both,
                probe_timing: ProbeTiming::NextPersistent,
                ..Controls::default()
            },
        );
        let mut last = Forecast {
            source: 10,
            environment: [0.8; super::super::lifetime::H],
            ..Default::default()
        };
        last.environment[7] = 0.59;
        last.environment[8..].fill(0.5);
        learner.forecast.last = Some(last);
        // Output 17 is within the original deadline. Its score cannot
        // authorize output 18, where persistence is below the threshold.
        assert!(!learner.renew(16, 12));
        learner.forecast.last.as_mut().unwrap().environment[7] = 0.65;
        assert!(learner.renew(16, 12));
        let mut tick = Tick::default();
        learner.expire(17, &mut tick);
        assert!(tick.renewal_used && learner.forecast.serving.enabled);
        learner.expire(18, &mut tick);
        assert!(!tick.renewal_used && !learner.forecast.serving.enabled);
    }

    #[test]
    fn a_flat_low_survival_curve_cannot_support_renewal() {
        let last = Forecast {
            source: 10,
            environment: [0.05; super::super::lifetime::H],
            ..Default::default()
        };
        assert!(!persists(&last, 12, 18));
        assert!(!persists(&last, 9, 18));
        assert!(!persists(&last, 12, 23));
    }
}
