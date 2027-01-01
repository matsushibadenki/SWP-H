//! E11. Forecast the lifetime of a staged readout from timestamped feedback.
//! No change labels, simulator, future observations or scoring probes enter here.
use super::backend::Signature;
use super::switching::{Controller, Decision, Mode};
use super::*;
use std::collections::VecDeque;

pub(super) const H: usize = 12;
pub(super) const MARGIN: f64 = 0.0001;
type Curve = [f64; H];

#[derive(Clone, Copy, Default)]
struct Counts {
    n: Curve,
    same: Curve,
    eligible: Curve,
    useful: Curve,
}

impl Counts {
    fn update(&mut self, h: usize, same: bool, eligible: bool, valid: bool) {
        let k = h - 1;
        self.n[k] = self.n[k] * 0.94 + 1.;
        self.same[k] = self.same[k] * 0.94 + f64::from(same);
        if eligible {
            self.eligible[k] = self.eligible[k] * 0.94 + 1.;
            self.useful[k] = self.useful[k] * 0.94 + f64::from(valid);
        }
    }

    fn predict(&self, rate: f64, current: bool) -> (Curve, Curve) {
        let mut env = [0.; H];
        let mut valid = [0.; H];
        let mut prior = 1.;
        let mut last_env: f64 = 1.;
        let mut last_valid: f64 = if current { 1. } else { 0. };
        for k in 0..H {
            prior *= 1. - rate;
            last_env = last_env.min((self.same[k] + 4. * prior) / (self.n[k] + 4.));
            // Shrink the sparse utility estimates towards the environmental curve.
            last_valid = last_valid.min((self.useful[k] + 6. * last_env) / (self.eligible[k] + 6.));
            env[k] = last_env;
            valid[k] = last_valid;
        }
        (env, valid)
    }
}

// Project the historical candidate's advantage onto a later slope estimate.
// Only changed banks contribute. Signed 64-bit accumulation covers all 64 banks.
#[derive(Clone)]
struct Contrast(Vec<(usize, [[i16; 4]; 4])>);
impl Contrast {
    fn new(proposal: &Signature, base: &Signature) -> Self {
        Self(
            proposal
                .iter()
                .enumerate()
                .filter(|(b, m)| **m != base[*b])
                .map(|(b, m)| (b, *m))
                .collect(),
        )
    }
    fn useful(&self, obs: &Signature, base: &Signature) -> bool {
        let mut total = 0i64;
        for (b, m) in &self.0 {
            for (s, row) in m.iter().enumerate() {
                for (j, &x) in row.iter().enumerate() {
                    let y = i32::from(obs[*b][s][j]);
                    let a = i32::from(base[*b][s][j]);
                    total += i64::from((y - a).pow(2) - (y - i32::from(x)).pow(2));
                }
            }
        }
        total as f64 > MARGIN * 512. * 512. * (BANKS * 16) as f64
    }
}

#[derive(Clone)]
struct Pending {
    origin: usize,
    context: usize,
    contrast: Contrast,
    same: bool,
    eligible: bool,
    valid: bool,
}

#[derive(Clone, Default)]
pub(super) struct Forecast {
    pub source: usize,
    pub run: usize,
    pub events: usize,
    pub current: bool,
    pub environment: Curve,
    pub validity: Curve,
}

#[derive(Clone, Default)]
struct Predictor {
    counts: [Counts; 6],
    pending: VecDeque<Pending>,
    changes: VecDeque<usize>,
    since: usize,
}

impl Predictor {
    fn observe(
        &mut self,
        source: usize,
        jump: bool,
        signatures: (&Signature, &Signature, &Signature),
    ) -> Forecast {
        let (proposal, observation, anchor) = signatures;
        if let Some(previous) = self.pending.back() {
            assert!(source > previous.origin);
            if jump {
                self.changes.push_back(source);
                self.since = source;
            }
        } else {
            self.since = source;
        }
        self.changes.retain(|&t| source - t < 24);
        let events = self.changes.len();
        let run = source - self.since + 1;
        let context = 3 * usize::from(events >= 3) + usize::from(run >= 2) + usize::from(run >= 6);
        // Mature only targets with an actual later reading. Unobserved lags
        // have no label. Once a failure is observed it ends that spell.
        self.pending.retain(|old| source - old.origin <= H);
        for old in &mut self.pending {
            old.same &= !jump;
            old.valid = old.valid && old.contrast.useful(observation, anchor);
            self.counts[old.context].update(source - old.origin, old.same, old.eligible, old.valid);
        }
        let contrast = Contrast::new(proposal, anchor);
        let current = contrast.useful(observation, anchor);
        let rate = (events + 1) as f64 / ((source + 1).min(24) + 8) as f64;
        let (environment, validity) = self.counts[context].predict(rate, current);
        self.pending.push_back(Pending {
            origin: source,
            context,
            contrast,
            same: true,
            eligible: current,
            valid: current,
        });
        Forecast {
            source,
            run,
            events,
            current,
            environment,
            validity,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Gate {
    Predict,
    Duration,
    NoExpiry,
    Latched,
}

#[derive(Clone, Default)]
pub(super) struct Deployment {
    pub enabled: bool,
    locked: bool,
}

impl Deployment {
    pub(super) fn supports(&self, mode: Gate, now: usize, f: &Forecast) -> bool {
        // Decisions made after scoring window t first affect t+1.
        let lead = now + 1 - f.source;
        let curve = if mode == Gate::Duration {
            &f.environment
        } else {
            &f.validity
        };
        let threshold = if self.enabled { 0.5 } else { 0.60 };
        f.current && curve.get(lead - 1).is_some_and(|&p| p >= threshold)
    }

    pub fn advance(&mut self, mode: Gate, now: usize, forecast: Option<&Forecast>, fresh: bool) {
        let Some(f) = forecast else { return };
        if self.locked || (!fresh && mode == Gate::NoExpiry) {
            return;
        }
        let supported = self.supports(mode, now, f);
        if self.enabled && !supported && mode == Gate::Latched {
            self.locked = true;
        }
        self.enabled = supported;
    }
}

#[derive(Clone)]
pub(super) struct Forecaster {
    pub staging: Controller,
    predictor: Predictor,
    pub last: Option<Forecast>,
    pub serving: Deployment,
}
impl Forecaster {
    pub fn new(model: &Model) -> Self {
        Self {
            staging: Controller::new(model, Mode::Tracking),
            predictor: Predictor::default(),
            last: None,
            serving: Deployment::default(),
        }
    }
    // Preserve learned rates and expire unobserved candidate comparisons when
    // a pause overlaps a detected change. No synthetic labels are added.
    pub fn resume_training(&mut self, changed: bool) {
        self.staging.break_observation_streak();
        if changed {
            self.predictor.pending.clear();
        }
    }

    pub fn deployed<'a>(&'a self, initial: &'a Model) -> &'a Model {
        if self.serving.enabled {
            &self.staging.active
        } else {
            initial
        }
    }

    pub fn advance(
        &mut self,
        now: usize,
        packet: Option<(usize, &[Reading], &[Reading])>,
        backend: &mut Backend,
    ) -> Decision {
        let mut d = Decision::default();
        if let Some((source, edit, guard)) = packet {
            d = self.staging.step(backend, now - source, edit, guard);
            self.last = Some(self.predictor.observe(
                source,
                d.jump,
                self.staging.tracking_signatures(),
            ));
        }
        self.serving
            .advance(Gate::Predict, now, self.last.as_ref(), packet.is_some());
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expires_without_data_then_recovers_with_hysteresis() {
        let mut gate = Deployment::default();
        let mut f = Forecast {
            source: 2,
            current: true,
            validity: [0.65; H],
            ..Forecast::default()
        };
        f.validity[2] = 0.52;
        f.validity[3..].fill(0.4);
        gate.advance(Gate::Predict, 3, Some(&f), true);
        assert!(gate.enabled);
        gate.advance(Gate::Predict, 4, Some(&f), false);
        assert!(gate.enabled);
        gate.advance(Gate::Predict, 5, Some(&f), false);
        assert!(!gate.enabled);
        f.source = 4;
        gate.advance(Gate::Predict, 6, Some(&f), true);
        assert!(!gate.enabled);
        f.source = 7;
        gate.advance(Gate::Predict, 7, Some(&f), true);
        assert!(gate.enabled);
        gate.advance(Gate::Predict, 7 + H, Some(&f), false);
        assert!(!gate.enabled);
    }

    #[test]
    fn delayed_labels_do_not_fill_missing_horizons_or_rewrite_history() {
        let anchor = [[[0; 4]; 4]; BANKS];
        let mut proposal = anchor;
        proposal[0] = [[512; 4]; 4];
        let mut p = Predictor::default();
        let first = p.observe(0, false, (&proposal, &proposal, &anchor));
        assert!(first.current);
        assert_eq!(p.counts[0].n, [0.; H]);
        let old = first.validity;
        p.observe(3, true, (&proposal, &proposal, &anchor));
        assert_eq!(p.counts[0].n[..3], [0., 0., 1.]);
        assert_eq!(p.counts[0].same[2], 0.);
        assert_eq!(p.counts[0].useful[2], 1.);
        p.observe(4, false, (&anchor, &anchor, &anchor));
        p.observe(5, false, (&proposal, &proposal, &anchor));
        assert_eq!(p.counts[0].useful[4], 0.);
        assert_eq!(first.validity, old);
        p.observe(H + 6, false, (&proposal, &proposal, &anchor));
        assert_eq!(p.pending.len(), 1);
    }

    #[test]
    fn initially_ineffective_readouts_do_not_shorten_useful_spells() {
        let mut counts = Counts::default();
        counts.update(1, true, true, true);
        for _ in 0..10 {
            counts.update(1, true, false, false);
        }
        assert_eq!(counts.eligible[0], 1.);
        assert_eq!(counts.useful[0], 1.);
        assert_eq!(counts.predict(0.1, false).1, [0.; H]);
        for v in [counts.predict(0.1, true).0, counts.predict(0.1, true).1] {
            assert!(v.windows(2).all(|pair| pair[0] >= pair[1]));
        }
    }
}
