//! E13 schedules for an equal derived monitoring budget. Bank histories are
//! indexed by physical bank so comparisons never mix rotated groups.
use super::lifetime::Forecaster;
use super::switching::Decision;
use super::*;

const QUARTER: u64 = 0x1111_1111_1111_1111;
const ALL: u64 = u64::MAX;
const SAMPLES: usize = 16;
const DELIVERY_GAP: usize = 5;
const MAX_LEAD: usize = 7;

#[derive(Clone, Copy, Default)]
pub(super) struct Controls {
    pub expiry: bool,
    pub persistence: bool,
    pub validation: bool,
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

#[derive(Clone, Copy)]
struct CommonChange {
    before: Snapshot,
    onset: Snapshot,
}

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
                        if let Some((candidate, _)) = options.filter(|(_, c)| c.expiry) {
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
}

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
    adverse_at: Option<usize>,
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
            adverse_at: None,
        }
    }

    pub fn advance(
        &mut self,
        anchor: &Model,
        now: usize,
        packet: Option<(usize, &[Reading], &[Reading])>,
        backend: &mut Backend,
    ) -> Tick {
        if self.controls.validation && self.last_delivery.is_some_and(|t| now - t == DELIVERY_GAP) {
            self.validation = Validation::Prepare;
            self.forecast.serving.enabled = false;
        }
        let Some((source, edit, guard)) = packet else {
            self.forecast.advance(now, None, backend);
            return Tick {
                expired: self.expire(now),
                ..Tick::default()
            };
        };
        self.last_delivery = Some(now);
        let options = Some((&self.forecast.staging.active, self.controls));
        let observation = self
            .monitor
            .observe(self.schedule, anchor, source, edit, options);
        if observation.adverse {
            self.adverse_at = Some(source);
        }

        self.credit = (self.credit + 3).min(8);
        let elapsed = self.last_training.map_or(source + 1, |last| source - last);
        let ready = self.forecast.serving.enabled
            || now - source <= 1
            || self.monitor.quiet >= 32
            || elapsed >= 16;
        let available = self.credit >= 4;
        let mut tick = Tick {
            observation,
            ..Tick::default()
        };
        if available && self.validation == Validation::Verify {
            self.credit -= 4;
            let passed = guard_supports(&self.forecast.staging.active, anchor, guard);
            tick.validation = if passed { 2 } else { 1 };
            self.validation = Validation::Clear;
            if !passed {
                self.forecast.last = None;
            }
            self.forecast.advance(now, None, backend);
        } else if available && ready {
            self.credit -= 4;
            if self.reset_on_resume || elapsed > 12 {
                self.forecast.resume_training(self.monitor.changed);
            }
            self.reset_on_resume = false;
            self.last_training = Some(source);
            self.monitor.changed = false;
            tick.decision = self.forecast.advance(now, packet, backend);
            tick.train = true;
            if self.validation == Validation::Prepare && self.forecast.serving.enabled {
                self.validation = Validation::Verify;
            }
        } else {
            // A skipped training slot need not break a stable run.
            self.reset_on_resume |= !ready || tick.observation.detected != 0;
            self.forecast.advance(now, None, backend);
        }
        tick.expired = self.expire(now);
        tick
    }

    fn expire(&mut self, now: usize) -> bool {
        let eligible = self.forecast.last.as_ref().is_some_and(|last| {
            !self.controls.expiry
                || (now + 1 - last.source <= MAX_LEAD
                    && self.adverse_at.is_none_or(|stamp| last.source > stamp))
        });
        let expired =
            self.forecast.serving.enabled && (!eligible || self.validation != Validation::Clear);
        self.forecast.serving.enabled &= eligible && self.validation == Validation::Clear;
        expired
    }
}

fn guard_supports(candidate: &Model, anchor: &Model, guard: &[Reading]) -> bool {
    // The verification call spends one normal training slot, and reads just
    // 16 existing guard rows, all 64 banks. It cannot edit the candidate.
    let mut mean = 0.;
    let mut m2 = 0.;
    let mut count = 0.;
    for reading in guard.iter().take(SAMPLES) {
        let s = state(anchor.gate, &reading.input);
        let x = reading.input.x;
        let mut gain = 0.;
        for b in 0..BANKS {
            let y = reading.aligned(b);
            gain += distance(anchor.banks[b].predict(s, x), y)
                - distance(candidate.banks[b].predict(s, x), y);
        }
        gain /= BANKS as f64;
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
                expiry: true,
                ..Controls::default()
            },
        );
        learner.forecast.last = Some(super::super::lifetime::Forecast {
            source: 10,
            ..Default::default()
        });
        learner.forecast.serving.enabled = true;
        assert!(!learner.expire(16));
        assert!(learner.expire(17));
        learner.forecast.serving.enabled = true;
        learner.adverse_at = Some(10);
        assert!(learner.expire(13));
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
}
