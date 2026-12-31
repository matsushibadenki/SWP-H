//! Keep candidate training dormant during holds until the delivered samples
//! indicate that a sustained change can still matter at the next prediction.
use super::lifetime::Forecaster;
use super::switching::Decision;
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Policy {
    Always,
    Periodic(usize),
    Adaptive,
    MonitorAll,
}

const BANK_STRIDE: usize = 4;
const MONITORED: usize = BANKS / BANK_STRIDE;
const SAMPLES: usize = 16;

struct Sketch {
    values: [[Vector; 4]; MONITORED],
    counts: [usize; 4],
}

impl Sketch {
    fn from_readings(anchor: &Model, edit: &[Reading]) -> Self {
        let mut values = [[[0.; 4]; 4]; MONITORED];
        let mut counts = [0; 4];
        for row in edit.iter().take(SAMPLES) {
            let s = state(anchor.gate, &row.input);
            counts[s] += 1;
            for (i, bank) in values.iter_mut().enumerate() {
                let b = i * BANK_STRIDE;
                for (j, sum) in bank[s].iter_mut().enumerate() {
                    let y = row.channels[b][(j + row.frame) % 4];
                    *sum += row.input.x * (y - anchor.banks[b].offset[s][j]);
                }
            }
        }
        for bank in &mut values {
            for (row, n) in bank.iter_mut().zip(counts) {
                if n > 0 {
                    *row = row.map(|v| v / n as f64);
                }
            }
        }
        Self { values, counts }
    }

    // Remove the state-independent component on banks with at least two
    // states in common. The simulated shared disturbance has that component.
    fn movement(&self, other: &Self) -> Option<(usize, usize)> {
        let common = std::array::from_fn::<_, 4, _>(|s| self.counts[s] > 0 && other.counts[s] > 0);
        let n = common.iter().filter(|&&present| present).count();
        if n < 2 {
            return None;
        }
        let mut change = 0;
        let mut strong = 0;
        for (a, b) in self.values.iter().zip(&other.values) {
            let (mut sum, mut square) = ([0.; 4], 0.);
            for (s, &present) in common.iter().enumerate() {
                if present {
                    for (j, total) in sum.iter_mut().enumerate() {
                        let delta = a[s][j] - b[s][j];
                        *total += delta;
                        square += delta * delta;
                    }
                }
            }
            let energy = square / n as f64 / 4.;
            let centered = energy - dot(sum, sum) / (4 * n * n) as f64;
            change += usize::from(centered > 0.009 && energy > 0.015);
            strong += usize::from(centered > 0.025 && energy > 0.035);
        }
        Some((change, strong))
    }
}

#[derive(Default)]
struct Monitor {
    previous: Option<(usize, Sketch)>,
    quiet: usize,
    changed: bool,
}

impl Monitor {
    fn observe(&mut self, anchor: &Model, source: usize, edit: &[Reading]) -> bool {
        let current = Sketch::from_readings(anchor, edit);
        let movement = self.previous.as_ref().and_then(|(old, sketch)| {
            (source - old <= 6)
                .then(|| current.movement(sketch))
                .flatten()
        });
        self.previous = Some((source, current));
        match movement {
            Some((0, _)) => self.quiet += 1,
            Some(_) => {
                self.quiet = 0;
                self.changed = true;
            }
            None => self.quiet = 0,
        }
        movement.is_some_and(|(_, strong)| strong > 0)
    }
}

#[derive(Default)]
pub(super) struct Tick {
    pub decision: Decision,
    pub monitor: bool,
    pub train: bool,
}

pub(super) struct Learner {
    pub forecast: Forecaster,
    policy: Policy,
    monitor: Monitor,
    last_training: Option<usize>,
    skipped: bool,
}

impl Learner {
    pub fn new(model: &Model, policy: Policy) -> Self {
        Self {
            forecast: Forecaster::new(model),
            policy,
            monitor: Monitor::default(),
            last_training: None,
            skipped: false,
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
        let mut monitor = false;
        let train = self.forecast.serving.enabled
            || match self.policy {
                Policy::Always => true,
                Policy::Periodic(period) => self.last_training.is_none_or(|t| source - t >= period),
                Policy::Adaptive if now - source <= 1 => true,
                Policy::Adaptive | Policy::MonitorAll => {
                    monitor = true;
                    let strong = self.monitor.observe(anchor, source, edit);
                    let age = now - source;
                    let elapsed = self.last_training.map_or(source + 1, |t| source - t);
                    // Move quickly with recent evidence. With lag, require repeated
                    // agreement. Occasional full probes cover blind spots in the sketch.
                    (age == 0 && (strong || self.monitor.quiet >= 1 || elapsed >= 3))
                        || (age > 0 && self.monitor.quiet >= 2)
                        || elapsed >= 16
                }
            };
        if train {
            if self.skipped {
                self.forecast.resume_training(
                    self.monitor.changed || matches!(self.policy, Policy::Periodic(_)),
                );
            }
            self.skipped = false;
            self.last_training = Some(source);
            self.monitor.changed = false;
            let decision = self.forecast.advance(now, packet, backend);
            if self.forecast.serving.enabled {
                self.monitor = Monitor::default();
            }
            Tick {
                decision,
                monitor,
                train,
            }
        } else {
            self.skipped = true;
            self.forecast.advance(now, None, backend);
            Tick {
                monitor,
                ..Tick::default()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model {
        Model {
            gate: [1, 0, 2],
            banks: [Bank::ZERO; BANKS],
            revision: 0,
        }
    }

    fn readings(state_dependent: bool) -> Vec<Reading> {
        (0..48)
            .map(|i| {
                let mut tokens = [2; WIDTH];
                tokens[0] = (i % 2) as u32;
                tokens[1] = (4 + (i / 2) % 2) as u32;
                let mut channels = [[0.; 4]; BANKS];
                let value = if state_dependent && i % 2 == 0 {
                    -0.45
                } else {
                    0.45
                };
                for b in (0..BANKS).step_by(BANK_STRIDE) {
                    channels[b] = [value; 4];
                }
                Reading {
                    input: Input { tokens, x: 1. },
                    channels,
                    frame: 0,
                }
            })
            .collect()
    }

    #[test]
    fn monitored_hold_disallows_writes_then_stable_observations_wake_training() {
        let anchor = model();
        let data = readings(true);
        let mut backend = Backend::default();
        let mut learner = Learner::new(&anchor, Policy::Adaptive);
        for source in 0..2 {
            let tick = learner.advance(
                &anchor,
                source + 3,
                Some((source, &data, &data)),
                &mut backend,
            );
            assert!(tick.monitor && !tick.train);
            assert_eq!(learner.forecast.staging.active.revision, 0);
        }
        let tick = learner.advance(&anchor, 5, Some((2, &data, &data)), &mut backend);
        assert!(tick.monitor && tick.train);
        assert!(tick.decision.written > 0);
    }

    #[test]
    fn shared_disturbance_differs_from_state_dependent_change() {
        let anchor = model();
        let mut stable = readings(false);
        for row in &mut stable {
            row.channels = [[0.; 4]; BANKS];
        }
        let snapshot = Sketch::from_readings(&anchor, &stable);
        let shared = Sketch::from_readings(&anchor, &readings(false));
        let variant = Sketch::from_readings(&anchor, &readings(true));
        assert_eq!(shared.movement(&snapshot), Some((0, 0)));
        assert_eq!(variant.movement(&snapshot), Some((MONITORED, MONITORED)));
    }
}
