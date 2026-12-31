//! E13 schedules for an equal derived monitoring budget. Bank histories are
//! indexed by physical bank so comparisons never mix rotated groups.
use super::lifetime::Forecaster;
use super::switching::Decision;
use super::*;

const QUARTER: u64 = 0x1111_1111_1111_1111;
const ALL: u64 = u64::MAX;
const SAMPLES: usize = 16;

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

struct Monitor {
    previous: [Option<Snapshot>; BANKS],
    packets: usize,
    quiet: usize,
    changed: bool,
}

impl Default for Monitor {
    fn default() -> Self {
        Self {
            previous: [None; BANKS],
            packets: 0,
            quiet: 0,
            changed: false,
        }
    }
}

#[derive(Default)]
pub(super) struct Observation {
    pub scanned: u64,
    pub compared: u64,
    pub detected: u64,
}

fn detects(current: &Matrix, old: &Snapshot, common: u8, raw: bool) -> bool {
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
    energy > 0.015 && (raw || centered > 0.009)
}

impl Monitor {
    fn observe(
        &mut self,
        schedule: Schedule,
        anchor: &Model,
        source: usize,
        edit: &[Reading],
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
            if let Some(old) = &self.previous[b] {
                let common = present & old.present;
                if source - old.source <= 12 && common.count_ones() >= 2 {
                    result.compared |= 1 << b;
                    if detects(
                        &slope,
                        old,
                        common,
                        matches!(schedule, Schedule::RotateEnergy),
                    ) {
                        result.detected |= 1 << b;
                    }
                }
            }
            self.previous[b] = Some(Snapshot {
                slope,
                present,
                source,
            });
        }
        if result.detected != 0 {
            self.changed = true;
            self.quiet = 0;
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
}

pub(super) struct Learner {
    pub forecast: Forecaster,
    schedule: Schedule,
    monitor: Monitor,
    last_training: Option<usize>,
    reset_on_resume: bool,
    credit: usize,
}

impl Learner {
    pub fn new(model: &Model, schedule: Schedule) -> Self {
        Self {
            forecast: Forecaster::new(model),
            schedule,
            monitor: Monitor::default(),
            last_training: None,
            reset_on_resume: false,
            credit: 0,
        }
    }

    pub fn advance(
        &mut self,
        anchor: &Model,
        now: usize,
        packet: Option<(usize, &[Reading], &[Reading])>,
        backend: &mut Backend,
    ) -> Tick {
        let Some((source, edit, _)) = packet else {
            self.forecast.advance(now, None, backend);
            return Tick::default();
        };
        let observation = self.monitor.observe(self.schedule, anchor, source, edit);
        self.credit = (self.credit + 3).min(8);
        let elapsed = self.last_training.map_or(source + 1, |last| source - last);
        let ready = self.forecast.serving.enabled
            || now - source <= 1
            || self.monitor.quiet >= 32
            || elapsed >= 16;
        let train = ready && self.credit >= 4;
        let decision = if train {
            self.credit -= 4;
            if self.reset_on_resume || elapsed > 12 {
                self.forecast.resume_training(self.monitor.changed);
            }
            self.reset_on_resume = false;
            self.last_training = Some(source);
            self.monitor.changed = false;
            self.forecast.advance(now, packet, backend)
        } else {
            // A skipped training slot need not break a stable run. For
            // example, a 3/4 budget still allows five supporting packets.
            self.reset_on_resume |= !ready || observation.detected != 0;
            self.forecast.advance(now, None, backend)
        };
        Tick {
            decision,
            observation,
            train,
        }
    }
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
            let o = monitor.observe(Schedule::Rotate, &anchor, source, &edit);
            assert_eq!(o.compared, if source < 4 { 0 } else { o.scanned });
            assert_eq!(o.detected, if source == 5 { 1 << 1 } else { 0 });
        }
    }
}
