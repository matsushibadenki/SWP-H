//! Online controller. No references to simulator state, task IDs or scoring data.
use super::*;

pub(super) const POOL: usize = 4;
const FEATURES: usize = 5;
type Features = [f64; FEATURES];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Method {
    Integrated,
    NoMemory,
    First,
    Residual,
    Random,
    Analytic,
    Clipped,
    Simple,
    Flat,
    Regression,
    RecallRegression,
    Frozen,
}

impl Method {
    fn learns_gain(self) -> bool {
        matches!(self, Self::Integrated | Self::NoMemory | Self::Clipped)
    }
}

/// A regularized linear correction to the gain estimated on edit examples.
/// Only the one selected action's subsequent guard gain is available for learning.
#[derive(Default)]
struct Forecaster {
    gram: [Features; FEATURES],
    cross: Features,
    count: usize,
}

impl Forecaster {
    fn learn(&mut self, x: Features, y: f64) {
        for i in 0..FEATURES {
            self.cross[i] += x[i] * (y - x[1]);
            for (v, z) in self.gram[i].iter_mut().zip(x) {
                *v += x[i] * z;
            }
        }
        self.count += 1;
    }

    fn coefficients(&self) -> Features {
        // The ridge term makes the normal matrix positive definite.
        let mut a = self.gram;
        let mut b = self.cross;
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += 0.01;
        }
        for i in 0..FEATURES {
            let pivot = a[i][i];
            for v in &mut a[i] {
                *v /= pivot;
            }
            b[i] /= pivot;
            let row = a[i];
            for j in 0..FEATURES {
                if i == j {
                    continue;
                }
                let ratio = a[j][i];
                for (entry, value) in a[j][i..].iter_mut().zip(&row[i..]) {
                    *entry -= ratio * value;
                }
                b[j] -= ratio * b[i];
            }
        }
        b
    }
}

struct Archive {
    // The initial model is pinned. Later entries are FIFO and never edited in place.
    slots: Vec<Model>,
    quiet: usize,
}

fn discrepancy(model: &Model, rows: &[Reading]) -> f64 {
    let mut total = 0.;
    for row in rows {
        let s = state(model.gate, &row.input);
        for (b, bank) in model.banks.iter().enumerate() {
            total += distance(bank.predict(s, row.input.x), row.aligned(b)).min(0.07);
        }
    }
    total / (rows.len() * BANKS) as f64
}

impl Archive {
    fn nearest<'a>(&'a self, active: &'a Model, monitor: &[Reading]) -> (&'a Model, f64) {
        let current = discrepancy(active, monitor);
        let mut best = (active, current);
        for model in &self.slots {
            let loss = discrepancy(model, monitor);
            if loss < best.1 && loss + 0.0006 < current {
                best = (model, loss);
            }
        }
        best
    }

    fn update(&mut self, active: &mut Model, monitor: &[Reading]) -> bool {
        let (best, loss) = self.nearest(active, monitor);
        let restored = !std::ptr::eq(active, best);
        if restored {
            // Preserve monotonic revisions, even when reactivating an old solution.
            active.banks = best.banks;
            active.revision += 1;
            self.quiet = 0;
        }
        self.quiet = if loss < 0.0087 { self.quiet + 1 } else { 0 };
        if self.quiet == 3 {
            let distinct = self.slots.iter().all(|m| {
                let difference: f64 = m
                    .banks
                    .iter()
                    .zip(&active.banks)
                    .map(|(a, b)| {
                        a.slope
                            .iter()
                            .zip(b.slope)
                            .map(|(x, y)| distance(*x, y))
                            .sum::<f64>()
                    })
                    .sum();
                difference / (BANKS * 4) as f64 > 0.0008
            });
            if distinct {
                if self.slots.len() == 4 {
                    self.slots.remove(1);
                }
                self.slots.push(active.clone());
            }
        }
        restored
    }
}

pub(super) struct Candidate {
    patch: Patch,
    features: Features,
    pub forecast: f64,
}

impl Candidate {
    pub fn analytic_gain(&self) -> f64 {
        self.features[1]
    }
}

fn propose(model: &Model, b: usize, edit: &[Reading], weights: Features) -> Candidate {
    let patch = model.propose(b, edit);
    let mut loss = 0.;
    let mut gain = 0.;
    let mut square = 0.;
    for row in edit {
        let s = state(model.gate, &row.input);
        let x = row.input.x;
        let y = row.aligned(b);
        let estimate = model.banks[b].predict(s, x);
        let changed = std::array::from_fn(|i| estimate[i] + x * patch.u[s] * patch.v[i]);
        let before = distance(estimate, y);
        let improvement = before - distance(changed, y);
        loss += before;
        gain += improvement;
        square += improvement * improvement;
    }
    let n = edit.len() as f64;
    gain /= n;
    let uncertainty = ((square / n - gain * gain).max(0.) / n).sqrt();
    let features = [1., gain, loss / n, dot(patch.u, patch.u) / 16., uncertainty];
    let forecast = gain
        + features
            .iter()
            .zip(weights)
            .map(|(a, b)| a * b)
            .sum::<f64>();
    Candidate {
        patch,
        features,
        forecast,
    }
}

pub(super) struct Plan {
    pub candidates: Vec<Candidate>,
    pub selected: usize,
    pub restored: bool,
}

/// Decide whether to deploy the adaptive model or keep serving the initial one.
/// Score the historical challenger that actually existed when inputs arrived.
#[derive(Default)]
pub(super) struct Deployment {
    pending: std::collections::VecDeque<Model>,
    advantage: f64,
}

impl Deployment {
    pub fn hold(&mut self, active: &Model) -> bool {
        self.pending.push_back(active.clone());
        self.advantage < 0.
    }

    pub fn observe(&mut self, initial: &Model, feedback: &[Reading]) {
        let historical = self.pending.pop_front().expect("missing prediction");
        let mut gain = 0.;
        for r in feedback {
            for b in 0..BANKS {
                let y = r.aligned(b);
                gain += distance(initial.forecast(&r.input, b), y)
                    - distance(historical.forecast(&r.input, b), y);
            }
        }
        self.advantage = 0.97 * self.advantage + gain / (feedback.len() * BANKS) as f64;
    }
}

fn shortlist(e: &Window, method: Method) -> [usize; POOL] {
    fn top<const N: usize>(banks: [usize; N], scores: [f64; N]) -> [usize; POOL] {
        let mut order: [usize; N] = std::array::from_fn(|i| i);
        order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        std::array::from_fn(|i| banks[order[i]])
    }
    if method == Method::Flat {
        return top(
            std::array::from_fn::<_, BANKS, _>(|i| i),
            crate::score_window(e, Rule::Clipped, 5., [0.; 3]),
        );
    }
    let mask = route(e);
    let mut ids = (0..BANKS).filter(|&i| mask[i]);
    let banks: [usize; 16] = std::array::from_fn(|_| ids.next().unwrap());
    let signals = std::array::from_fn(|t| banks.map(|b| e[t][b]));
    let scores = if matches!(method, Method::Clipped | Method::Simple) {
        crate::score_window(&signals, Rule::Clipped, 5., [0.; 3])
    } else {
        crate::score_window(&signals, Rule::Refractory, 1., [0.85, 0.45, 0.20])
    };
    top(banks, scores)
}

pub(super) struct Learner {
    pub active: Model,
    method: Method,
    archive: Archive,
    estimator: Forecaster,
    // Per-state effective sample counts for exponentially weighted regression.
    mass: Vector,
}

impl Learner {
    pub fn new(model: &Model, method: Method) -> Self {
        let slots = if matches!(
            method,
            Method::NoMemory | Method::Regression | Method::Frozen
        ) {
            vec![]
        } else {
            vec![model.clone()]
        };
        Self {
            active: model.clone(),
            method,
            archive: Archive { slots, quiet: 0 },
            estimator: Forecaster::default(),
            mass: [24.; 4],
        }
    }
    pub fn recall(&self, probe: &[Reading]) -> &Model {
        self.archive.nearest(&self.active, probe).0
    }
    pub fn last_saved(&self) -> Option<u64> {
        self.archive.slots.last().map(|m| m.revision)
    }
    pub fn slots(&self) -> usize {
        self.archive.slots.len()
    }

    pub fn plan(
        &mut self,
        backend: &mut Backend,
        monitor: &[Reading],
        edit: &[Reading],
        random: usize,
    ) -> Plan {
        let restored =
            !self.archive.slots.is_empty() && self.archive.update(&mut self.active, monitor);
        let inputs: Vec<_> = monitor.iter().map(|r| r.input).collect();
        let e = self
            .active
            .evidence(backend, &inputs, Some(monitor), false)
            .expect("finite observation window");
        let banks = shortlist(&e, self.method);
        let weights = if self.method.learns_gain() {
            self.estimator.coefficients()
        } else {
            [0.; FEATURES]
        };
        let candidates: Vec<_> = banks
            .iter()
            .map(|&b| propose(&self.active, b, edit, weights))
            .collect();
        let rank = |i: usize| match self.method {
            Method::Residual => candidates[i].features[2],
            Method::Analytic | Method::Simple | Method::Flat => candidates[i].analytic_gain(),
            _ => candidates[i].forecast,
        };
        let selected = match self.method {
            Method::Random => random % POOL,
            Method::First => 0,
            _ => (1..POOL).fold(0, |best, i| if rank(i) > rank(best) { i } else { best }),
        };
        Plan {
            candidates,
            selected,
            restored,
        }
    }

    pub fn apply(&mut self, plan: &Plan, guard: &[Reading]) -> Option<(bool, f64)> {
        let c = &plan.candidates[plan.selected];
        let (bank, gain, pass) = self.active.evaluate(&c.patch, guard, true)?;
        if self.method.learns_gain() {
            self.estimator.learn(c.features, gain);
        }
        if pass {
            self.active.install(c.patch.bank, bank)?;
        }
        Some((pass, gain))
    }

    pub fn recall_for_regression(&mut self, monitor: &[Reading]) -> bool {
        let restored = self.archive.update(&mut self.active, monitor);
        if restored {
            // Do not carry the previous regime's effective sample counts across a switch.
            self.mass = [24.; 4];
        }
        restored
    }

    /// Equal sensor budget, unrestricted writes. All 64 slope maps are
    /// fitted to the same edit + validation observations with discount 0.7.
    pub fn regress(&mut self, edit: &[Reading], guard: &[Reading]) {
        self.mass = self.mass.map(|x| 0.7 * x);
        for obs in edit.iter().chain(guard) {
            let s = state(self.active.gate, &obs.input);
            let x = obs.input.x;
            self.mass[s] += x * x;
            for (i, b) in self.active.banks.iter_mut().enumerate() {
                let old = b.predict(s, x);
                for (j, y) in obs.aligned(i).into_iter().enumerate() {
                    b.slope[s][j] += x * (y - old[j]) / self.mass[s];
                }
            }
        }
        self.active.revision += 1;
    }
}

impl Plan {
    pub fn bank(&self) -> usize {
        self.candidates[self.selected].patch.bank
    }
    /// Offline diagnostics only. The evaluator receives a snapshot and
    /// runs this *after* committing the one action chosen by the learner.
    pub fn audit(&self, snapshot: &Model, guard: &[Reading]) -> [f64; POOL] {
        std::array::from_fn(|i| {
            snapshot
                .evaluate(&self.candidates[i].patch, guard, true)
                .unwrap()
                .1
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant(value: f64) -> Model {
        Model {
            gate: [1, 0, 2],
            banks: [Bank {
                slope: [[value; 4]; 4],
                ..Bank::ZERO
            }; BANKS],
            revision: 0,
        }
    }

    fn observation(value: f64) -> Reading {
        Reading {
            input: Input {
                tokens: [0; WIDTH],
                x: 1.,
            },
            channels: [[value; 4]; BANKS],
            frame: 0,
        }
    }

    #[test]
    fn archive_pins_initial_and_recall_does_not_mutate() {
        let initial = constant(0.);
        let mut learner = Learner::new(&initial, Method::Integrated);
        for level in 1..=5 {
            let value = level as f64;
            learner.active = constant(value);
            // Force separation between stable runs.
            learner
                .archive
                .update(&mut learner.active, &[observation(-1.)]);
            for _ in 0..3 {
                learner
                    .archive
                    .update(&mut learner.active, &[observation(value)]);
            }
        }
        assert_eq!(learner.slots(), 4);
        assert_eq!(learner.archive.slots[1], constant(3.));
        assert_eq!(learner.recall(&[observation(0.)]), &initial);
        assert_eq!(learner.active, constant(5.));
        assert!(learner
            .archive
            .update(&mut learner.active, &[observation(0.)]));
        assert_eq!(learner.active.banks, initial.banks);
        assert_eq!(learner.active.revision, 1);
    }

    #[test]
    fn delayed_comparison_scores_the_historical_model() {
        let mut deployment = Deployment::default();
        let initial = constant(0.);
        assert!(!deployment.hold(&constant(-2.)));
        assert!(!deployment.hold(&constant(1.)));
        deployment.observe(&initial, &[observation(1.)]);
        assert!(deployment.hold(&constant(1.)));
        assert_eq!(deployment.pending.len(), 2);
        assert_eq!(deployment.advantage, -8.);
    }

    #[test]
    fn rejected_edit_trains_once_and_audit_never_trains() {
        let initial = constant(0.);
        let mut learner = Learner::new(&initial, Method::Integrated);
        let rows = |v, n| (0..n).map(|_| observation(v)).collect::<Vec<_>>();
        let plan = learner.plan(&mut Backend::default(), &rows(1., TICKS), &rows(1., 48), 0);
        assert_eq!(learner.estimator.count, 0);
        let guard = rows(0., 48);
        let (accepted, gain) = learner.apply(&plan, &guard).unwrap();
        assert!(!accepted && gain < 0.);
        assert_eq!(learner.active, initial);
        assert_eq!(plan.audit(&initial, &guard)[plan.selected], gain);
        assert_eq!(learner.estimator.count, 1);
        let next = learner.plan(&mut Backend::default(), &rows(1., TICKS), &rows(1., 48), 0);
        assert!(next.candidates[next.selected].forecast < 0.);
    }
}
