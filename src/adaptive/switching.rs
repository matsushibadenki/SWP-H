//! Causal controller for E10. It sees only delivered samples and their age.
use super::backend::{Scores, Signature};
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Switch,
    Immediate,
    FixedWait,
    NoRate,
    NoRecall,
    LocalOnly,
    RegressionOnly,
    Tracking,
    Cap(usize),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) enum Action {
    #[default]
    Hold,
    Restore,
    Local,
    Regress,
}

#[derive(Debug, Default)]
pub(super) struct Decision {
    pub action: Action,
    pub changed: usize,
    pub persistent: usize,
    pub longest: usize,
    pub attempted: usize,
    pub written: usize,
    pub restored: bool,
    pub saved: bool,
    pub guard_gain: f64,
    pub energy_sum: u64,
    pub stale: bool,
    pub events: u32,
    pub jump: bool,
}

const SCALE: f64 = 512.;
const CUTOFF: f64 = 0.004;
fn encode(matrix: &Matrix) -> [[i16; 4]; 4] {
    matrix.map(|row| row.map(|x| (x * SCALE).round().clamp(-2047., 2047.) as i16))
}
fn signature(model: &Model) -> Signature {
    std::array::from_fn(|b| encode(&model.banks[b].slope))
}

fn loss(score: u32) -> f64 {
    score as f64 / (96. * SCALE * SCALE)
}

fn mean(scores: &Scores) -> f64 {
    scores.iter().map(|&x| loss(x).min(0.15)).sum::<f64>() / BANKS as f64
}

// A bias common to every state can be transient. Independent state
// changes provide stronger evidence, so only shared shifts need confirmation.
fn variation(a: &[[i16; 4]; 4], b: &[[i16; 4]; 4]) -> f64 {
    let mut total = 0;
    for j in 0..4 {
        let mut sum = 0;
        let mut square = 0;
        for s in 0..4 {
            let x = i32::from(a[s][j]) - i32::from(b[s][j]);
            sum += x;
            square += x * x;
        }
        total += 4 * square - sum * sum;
    }
    total as f64 / (64. * SCALE * SCALE)
}

// Sufficient statistics for y = offset + x*slope, with x in {-1,+1}.
struct Estimate {
    slope: [Matrix; BANKS],
    count: Vector,
}
impl Estimate {
    fn new(model: &Model, edit: &[Reading]) -> Self {
        let mut slope = [[[0.; 4]; 4]; BANKS];
        let mut count = [0.; 4];
        for r in edit {
            let s = state(model.gate, &r.input);
            let x = r.input.x;
            debug_assert_eq!(x.abs(), 1.);
            count[s] += 1.;
            for (b, m) in slope.iter_mut().enumerate() {
                let bias = model.banks[b].offset[s];
                let y = r.aligned(b);
                for j in 0..4 {
                    m[s][j] += x * (y[j] - bias[j]);
                }
            }
        }
        for (m, bank) in slope.iter_mut().zip(&model.banks) {
            for (s, &n) in count.iter().enumerate() {
                m[s] = if n == 0. {
                    bank.slope[s]
                } else {
                    m[s].map(|v| v / n)
                };
            }
        }
        Self { slope, count }
    }
}

#[derive(Clone)]
pub(super) struct Controller {
    pub active: Model,
    mode: Mode,
    memories: Vec<Model>,
    // Packed for a single dispatch: active, previous observation, memories.
    references: Vec<Signature>,
    streak: [usize; BANKS],
    candidate: Option<usize>,
    hits: usize,
    history: u32,
    quiet: usize,
    mass: [Vector; BANKS],
}

impl Controller {
    pub fn new(initial: &Model, mode: Mode) -> Self {
        let sig = signature(initial);
        let mut references = vec![sig, sig];
        let mut memories = Vec::new();
        if mode != Mode::NoRecall {
            memories.push(initial.clone());
            references.push(sig);
        }
        Self {
            active: initial.clone(),
            mode,
            memories,
            references,
            streak: [0; BANKS],
            candidate: None,
            hits: 0,
            history: 0,
            quiet: 0,
            mass: [[24.; 4]; BANKS],
        }
    }

    // Packed slopes after the latest decision, the delivered observation and
    // the pinned initial model. The latter is present for Tracking.
    pub fn tracking_signatures(&self) -> (&Signature, &Signature, &Signature) {
        assert_eq!(self.mode, Mode::Tracking);
        (
            &self.references[0],
            &self.references[1],
            &self.references[2],
        )
    }

    pub fn break_observation_streak(&mut self) {
        self.streak.fill(0);
        self.quiet = 0;
        self.hits = 0;
        self.candidate = None;
    }

    pub fn slots(&self) -> usize {
        self.memories.len()
    }

    fn save(&mut self) {
        if self.memories.len() == 4 {
            self.memories.remove(1);
            self.references.remove(3);
        }
        self.memories.push(self.active.clone());
        self.references.push(self.references[0]);
    }

    fn restore(&mut self, i: usize) {
        self.active.banks = self.memories[i].banks;
        self.active.revision += 1;
        self.references[0] = self.references[2 + i];
        self.mass = [[24.; 4]; BANKS];
        self.streak.fill(0);
        self.quiet = 0;
        self.hits = 0;
        self.candidate = None;
    }

    pub fn step(
        &mut self,
        backend: &mut Backend,
        age: usize,
        edit: &[Reading],
        guard: &[Reading],
    ) -> Decision {
        let estimate = Estimate::new(&self.active, edit);
        let observed = std::array::from_fn(|b| encode(&estimate.slope[b]));
        let scores = backend.changes(&observed, &self.references);
        let fixed = self.mode == Mode::FixedWait;
        let jump = (0..BANKS)
            .filter(|&b| {
                loss(scores[1][b]) > 0.02 && variation(&observed[b], &self.references[1][b]) > 0.01
            })
            .take(3)
            .count()
            == 3;
        // Debounce adjacent jumps (e.g. several readings in a noisy transition).
        let event = jump && self.history & 3 == 0;
        self.history = (self.history << 1) | u32::from(event);
        self.references[1] = observed;
        let mut decision = Decision {
            jump,
            energy_sum: scores.iter().flatten().map(|&v| u64::from(v)).sum(),
            ..Decision::default()
        };
        let instant = self.mode == Mode::Immediate;
        let required = if instant { 1 } else { age + 2 };
        let mut ids = Vec::with_capacity(BANKS);
        for (b, run) in self.streak.iter_mut().enumerate() {
            let d = loss(scores[0][b]);
            let movement = loss(scores[1][b]);
            *run = if d < CUTOFF {
                0
            } else if movement > 0.003 + 0.4 * d {
                1
            } else {
                *run + 1
            };
            decision.changed += usize::from(*run > 0);
            decision.longest = decision.longest.max(*run);
            let distinct =
                !fixed && *run > 0 && variation(&observed[b], &self.references[0][b]) > 0.003;
            if *run >= required || distinct {
                ids.push(b);
            }
        }
        decision.persistent = self.streak.iter().filter(|&&n| n >= required).count();
        decision.events = self.history.count_ones();
        // At least one detected jump per two forecast horizons in the last
        // 32 observations makes stale changes risky. Resume after eight quiet windows.
        if !instant
            && !fixed
            && !matches!(self.mode, Mode::NoRate | Mode::Tracking)
            && age > 0
            && (decision.events as usize) * 2 * (age + 1) >= 32
            && self.history & 255 != 0
        {
            decision.stale = true;
            self.quiet = 0;
            if self
                .memories
                .first()
                .is_some_and(|m| m.banks != self.active.banks)
            {
                self.restore(0);
                decision.action = Action::Restore;
                decision.restored = true;
            }
            return decision;
        }
        let current = mean(&scores[0]);
        let nearest = scores[2..]
            .iter()
            .enumerate()
            .map(|(i, s)| (i, mean(s)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let better = nearest.filter(|&(_, v)| v + 0.00035 < current && v < 0.8 * current);
        let candidate = better.map(|(i, _)| i);
        self.hits = if self.candidate == candidate {
            self.hits + 1
        } else {
            1
        };
        self.candidate = candidate;
        // FixedWait requires repeated support even for familiar environments.
        if let Some(i) = candidate {
            self.quiet = 0;
            if !fixed || self.hits > age {
                self.restore(i);
                decision.action = Action::Restore;
                decision.restored = true;
            }
            return decision;
        }
        self.quiet = if current < 0.0016 && decision.changed == 0 {
            self.quiet + 1
        } else {
            0
        };
        if self.quiet == 3 && nearest.is_some_and(|(_, v)| v > current + 0.0004) {
            self.save();
            decision.saved = true;
        }
        if ids.is_empty() {
            return decision;
        }
        ids.sort_unstable_by_key(|&b| (std::cmp::Reverse(scores[0][b]), b));
        let local = match self.mode {
            Mode::LocalOnly => true,
            Mode::RegressionOnly | Mode::Tracking => false,
            _ => ids.len() <= 2,
        };
        if local {
            decision.action = Action::Local;
            ids.truncate(1);
        } else {
            decision.action = Action::Regress;
            if let Mode::Cap(n) = self.mode {
                ids.truncate(n);
            }
        }
        decision.attempted = ids.len();
        for b in ids {
            let old = self.active.banks[b];
            let mut mass = [24.; 4];
            let result = if local {
                self.active
                    .evaluate(&self.active.propose(b, edit), guard, true)
            } else {
                // Discounted per-state regression, staged until the guard passes.
                let mut new = old;
                for (s, n) in mass.iter_mut().enumerate() {
                    let prior = 0.1 * self.mass[b][s];
                    *n = prior + estimate.count[s];
                    let alpha = estimate.count[s] / *n;
                    for j in 0..4 {
                        new.slope[s][j] += alpha * (estimate.slope[b][s][j] - old.slope[s][j]);
                    }
                }
                Model::validate(old, new, b, self.active.gate, guard, true)
            };
            if let Some((new, gain, true)) = result {
                self.active.install(b, new).expect("revision overflow");
                self.references[0][b] = encode(&new.slope);
                self.mass[b] = mass;
                self.streak[b] = 0;
                decision.written += 1;
                decision.guard_gain += gain / BANKS as f64;
            }
        }
        decision
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Model {
        Model {
            banks: [Bank::ZERO; BANKS],
            gate: [1, 0, 2],
            revision: 0,
        }
    }

    fn samples(count: usize, shared: bool) -> Vec<Reading> {
        (0..48)
            .map(|i| {
                let mut tokens = [2; WIDTH];
                tokens[0] = i & 1;
                tokens[1] = 4 + ((i >> 1) & 1);
                let x = if i & 4 == 0 { 1. } else { -1. };
                let sign = if shared || i & 1 == 0 { 1. } else { -1. };
                let mut channels = [[0.; 4]; BANKS];
                channels[..count].fill([sign * x * 0.5; 4]);
                Reading {
                    input: Input { tokens, x },
                    channels,
                    frame: 0,
                }
            })
            .collect()
    }

    #[test]
    fn switch_actions_and_check_restored_cache() {
        let mut backend = Backend::default();
        let mut c = Controller::new(&base(), Mode::Switch);
        let stable = samples(0, false);
        let one = samples(1, false);
        let many = samples(9, false);
        let mut step = |c: &mut Controller, obs: &[Reading]| c.step(&mut backend, 0, obs, obs);
        assert_eq!(step(&mut c, &stable).action, Action::Hold);
        let local = step(&mut c, &one);
        assert_eq!((local.action, local.written), (Action::Local, 1));
        for _ in 0..3 {
            step(&mut c, &one);
        }
        assert_eq!(c.slots(), 2);
        let learned = c.active.banks;
        assert_eq!(step(&mut c, &stable).action, Action::Restore);
        assert_eq!(c.active.banks, base().banks);
        let restored = step(&mut c, &one);
        assert_eq!(restored.action, Action::Restore);
        assert_eq!(c.active.banks, learned);
        let broad = step(&mut c, &many);
        assert_eq!((broad.action, broad.written), (Action::Regress, 8));
        assert_eq!(c.references[0], signature(&c.active));
        assert!(c.active.banks.iter().all(|b| b.offset == Bank::ZERO.offset));
    }

    #[test]
    fn shared_bias_requires_persistence_and_rejection_is_atomic_per_bank() {
        let mut backend = Backend::default();
        let noisy = samples(8, true);
        let stable = samples(0, false);
        let mut c = Controller::new(&base(), Mode::Switch);
        for _ in 0..4 {
            assert_eq!(c.step(&mut backend, 3, &noisy, &noisy).action, Action::Hold);
        }
        let rejected = c.step(&mut backend, 3, &noisy, &stable);
        assert_eq!(
            (rejected.action, rejected.attempted, rejected.written),
            (Action::Regress, 8, 0)
        );
        assert_eq!(c.active, base());
        assert_eq!(c.references[0], signature(&base()));
        let pass = c.step(&mut backend, 3, &noisy, &noisy);
        assert_eq!(pass.written, 8);
        assert!(pass.guard_gain > 0.);
    }

    #[test]
    fn delayed_jumps_trigger_fallback_then_release_after_quiet() {
        let mut backend = Backend::default();
        let mut c = Controller::new(&base(), Mode::Switch);
        let many = samples(8, false);
        let stable = samples(0, false);
        for rows in [&many, &stable, &many, &stable] {
            for _ in 0..3 {
                c.step(&mut backend, 3, rows, rows);
            }
        }
        assert_eq!(c.active.banks, base().banks);
        assert!(c.step(&mut backend, 3, &stable, &stable).stale);
        for _ in 0..5 {
            c.step(&mut backend, 3, &stable, &stable);
        }
        assert!(!c.step(&mut backend, 3, &stable, &stable).stale);
    }

    #[test]
    fn fifo_eviction_keeps_signatures_aligned() {
        let mut c = Controller::new(&base(), Mode::Switch);
        for i in 1..8 {
            c.active.banks[0].slope[0][0] = i as f64 / 10.;
            c.references[0] = signature(&c.active);
            c.save();
        }
        assert_eq!(c.memories[0], base());
        assert_eq!(c.slots(), 4);
        assert_eq!(c.memories[1].banks[0].slope[0][0], 0.5);
        for (m, s) in c.memories.iter().zip(&c.references[2..]) {
            assert_eq!(signature(m), *s);
        }
    }

    #[test]
    fn fixed_point_energy_matches_explicit_projection_at_limits() {
        let a = [encode(&[[10.; 4]; 4]); BANKS];
        let b = [encode(&[[-10.; 4]; 4]); BANKS];
        let scores = Backend::default().changes(&a, &[a, b]);
        assert_eq!(scores[0], [0; BANKS]);
        let maximum = 4_i64 * 2 * (4 * 4094_i64).pow(2);
        assert_eq!(scores[1], [maximum as u32; BANKS]);
        assert!(maximum < i32::MAX as i64);
    }
}
