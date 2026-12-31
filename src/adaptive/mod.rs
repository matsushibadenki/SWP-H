//! E8: forecast the next sensor reading and adapt one local map at a time.
//! The learner never receives the simulator, the true state or the scoring set.
mod backend;
mod checkpoint;
mod continual;
mod coverage;
pub mod experiment;
mod lifetime;
mod recovery;
mod switching;
use crate::{select_window, Rule, Window, BANKS, TICKS};
pub use backend::Backend;

const WIDTH: usize = 12;
type Vector = [f64; 4];
type Matrix = [Vector; 4];

#[derive(Clone, Copy, Debug, PartialEq)]
struct Bank {
    offset: Matrix,
    slope: Matrix,
}

impl Bank {
    const ZERO: Self = Self {
        offset: [[0.; 4]; 4],
        slope: [[0.; 4]; 4],
    };
    fn predict(&self, s: usize, x: f64) -> Vector {
        std::array::from_fn(|j| self.offset[s][j] + x * self.slope[s][j])
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Model {
    gate: [u32; 3],
    banks: [Bank; BANKS],
    revision: u64,
}

#[derive(Clone, Copy)]
struct Input {
    tokens: [u32; WIDTH],
    x: f64,
}

struct Reading {
    input: Input,
    channels: [Vector; BANKS],
    frame: usize,
}

impl Reading {
    fn aligned(&self, bank: usize) -> Vector {
        std::array::from_fn(|j| self.channels[bank][(j + self.frame) % 4])
    }
}

fn state(gate: [u32; 3], input: &Input) -> usize {
    input.tokens.iter().fold(0, |s, &word| {
        let mask = gate[(word >> 1) as usize];
        (s & !mask) | ((word & 1) * mask)
    }) as usize
}

fn distance(a: Vector, b: Vector) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / 4.
}

fn project(y: Vector) -> [f64; 2] {
    [
        (y[0] + y[1] + y[2] + y[3]) * 0.5,
        (y[0] - y[1] + y[2] - y[3]) * 0.5,
    ]
}

fn offsets(gate: [u32; 3], observations: &[Reading]) -> [Bank; BANKS] {
    let mut banks = [Bank::ZERO; BANKS];
    let mut counts = [0u32; 4];
    for obs in observations {
        let s = state(gate, &obs.input);
        counts[s] += 1;
        for (b, bank) in banks.iter_mut().enumerate() {
            for (sum, y) in bank.offset[s].iter_mut().zip(obs.aligned(b)) {
                *sum += y;
            }
        }
    }
    for bank in &mut banks {
        for (row, n) in bank.offset.iter_mut().zip(counts) {
            for v in row {
                *v /= n.max(1) as f64;
            }
        }
    }
    banks
}

impl Model {
    fn build(
        fit: &[Reading],
        validation: &[Reading],
        excitation: &[Reading],
        available: &[bool; BANKS],
    ) -> Self {
        let mut best = f64::INFINITY;
        let mut gate = [0; 3];
        for code in 0..27 {
            let candidate = [code % 3, (code / 3) % 3, code / 9];
            let banks = offsets(candidate, fit);
            let mut error = 0.;
            for row in validation {
                let s = state(candidate, &row.input);
                for (b, bank) in banks.iter().enumerate() {
                    error += distance(bank.offset[s], row.aligned(b));
                }
            }
            if error < best {
                best = error;
                gate = candidate;
            }
        }
        let mut banks = offsets(gate, fit);
        let mut gram = [0.01; 4];
        for obs in excitation {
            let s = state(gate, &obs.input);
            let x = obs.input.x;
            gram[s] += x * x;
            for (b, bank) in banks.iter_mut().enumerate() {
                if !available[b] {
                    continue;
                }
                for (j, y) in obs.aligned(b).into_iter().enumerate() {
                    bank.slope[s][j] += x * (y - bank.offset[s][j]);
                }
            }
        }
        for bank in &mut banks {
            for (row, n) in bank.slope.iter_mut().zip(gram) {
                for v in row {
                    *v /= n;
                }
            }
        }
        Self {
            gate,
            banks,
            revision: 0,
        }
    }

    fn forecast(&self, input: &Input, b: usize) -> Vector {
        self.banks[b].predict(state(self.gate, input), input.x)
    }

    // The protected subspace consists of x=0 inputs. Restrict the outer
    // product to the four slope rows, leaving all offsets exactly unchanged.
    fn propose(&self, b: usize, observations: &[Reading]) -> Patch {
        let mut cross = [[0.; 4]; 4];
        let mut gram = [0.1; 4];
        for obs in observations {
            let x = obs.input.x;
            let s = state(self.gate, &obs.input);
            let estimate = self.banks[b].predict(s, x);
            gram[s] += x * x;
            for (j, y) in obs.aligned(b).into_iter().enumerate() {
                cross[s][j] += x * (y - estimate[j]);
            }
        }
        // Power iteration on C^T G^-1 C. Start from the largest weighted row.
        let mut v = (0..4)
            .max_by(|&i, &j| {
                (dot(cross[i], cross[i]) / gram[i]).total_cmp(&(dot(cross[j], cross[j]) / gram[j]))
            })
            .map(|i| cross[i])
            .unwrap();
        for _ in 0..12 {
            let a: Vector = std::array::from_fn(|i| dot(cross[i], v) / gram[i]);
            let next: Vector = std::array::from_fn(|j| (0..4).map(|i| a[i] * cross[i][j]).sum());
            let norm = dot(next, next).sqrt().max(1e-15);
            v = next.map(|x| x / norm);
        }
        let u = std::array::from_fn(|i| dot(cross[i], v) / gram[i]);
        Patch {
            base: self.revision,
            bank: b,
            u,
            v,
        }
    }

    fn commit(&mut self, p: &Patch, guard: &[Reading], strict: bool) -> Option<Undo> {
        let (new, _, pass) = self.evaluate(p, guard, strict)?;
        if !pass {
            return None;
        }
        self.install(p.bank, new)
    }

    fn evaluate(&self, p: &Patch, guard: &[Reading], strict: bool) -> Option<(Bank, f64, bool)> {
        if p.base != self.revision || p.bank >= BANKS {
            return None;
        }
        let old = self.banks[p.bank];
        let mut new = old;
        for (i, row) in new.slope.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value += p.u[i] * p.v[j];
                if !value.is_finite() {
                    return None;
                }
            }
        }
        Self::validate(old, new, p.bank, self.gate, guard, strict)
    }

    fn validate(
        old: Bank,
        new: Bank,
        bank: usize,
        gate: [u32; 3],
        guard: &[Reading],
        strict: bool,
    ) -> Option<(Bank, f64, bool)> {
        if guard.len() < 2 {
            return None;
        }
        // Paired gains on fresh observations. Welford's algorithm avoids
        // cancellation near zero. The multiplier is a heuristic, not a p-value.
        let (mut original, mut mean, mut m2) = (0., 0., 0.);
        for (i, obs) in guard.iter().enumerate() {
            let s = state(gate, &obs.input);
            let y = obs.aligned(bank);
            let before = distance(old.predict(s, obs.input.x), y);
            let gain = before - distance(new.predict(s, obs.input.x), y);
            let d = gain - mean;
            mean += d / (i + 1) as f64;
            m2 += d * (gain - mean);
            original += before;
        }
        let n = guard.len() as f64;
        let noise = (m2.max(0.) / (n * (n - 1.))).sqrt();
        if !mean.is_finite() || !m2.is_finite() || !original.is_finite() || new.offset != old.offset
        {
            return None;
        }
        Some((
            new,
            mean,
            mean > 0.05 * original / n && (!strict || mean > 2.5 * noise),
        ))
    }

    fn install(&mut self, bank: usize, new: Bank) -> Option<Undo> {
        let old = self.banks[bank];
        self.revision = self.revision.checked_add(1)?;
        self.banks[bank] = new;
        Some(Undo {
            revision: self.revision,
            bank,
            old,
        })
    }

    fn rollback(&mut self, undo: Undo) -> bool {
        if undo.revision != self.revision || self.revision == u64::MAX {
            return false;
        }
        self.banks[undo.bank] = undo.old;
        self.revision += 1;
        true
    }
}

fn dot(x: Vector, y: Vector) -> f64 {
    x.into_iter().zip(y).map(|(a, b)| a * b).sum()
}

struct Patch {
    base: u64,
    bank: usize,
    u: Vector,
    v: Vector,
}
struct Undo {
    revision: u64,
    bank: usize,
    old: Bank,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Policy {
    Spiking,
    Loose,
    Spaced,
    Clipped,
    NoForecast,
    Flat,
    Guarded,
    Instant,
    Random,
    Frozen,
}

fn route(e: &Window) -> [bool; BANKS] {
    let mut groups: [(usize, f64); 8] = std::array::from_fn(|g| {
        let mut score: [f64; 8] =
            std::array::from_fn(|i| e.iter().map(|row| row[g * 8 + i].min(6.)).sum());
        score.sort_by(f64::total_cmp);
        (g, score[6] + score[7])
    });
    groups.sort_by(|a, b| b.1.total_cmp(&a.1));
    std::array::from_fn(|b| b / 8 == groups[0].0 || b / 8 == groups[1].0)
}

fn temporal<const N: usize>(e: &[[f64; N]; TICKS], policy: Policy) -> Option<usize> {
    let bank = if policy == Policy::Instant {
        let row = &e[TICKS - 1];
        (0..N).max_by(|&i, &j| row[i].total_cmp(&row[j]))?
    } else {
        let (rule, scale) = match policy {
            Policy::Guarded => (Rule::Guarded, 6.),
            Policy::Clipped => (Rule::Clipped, 5.),
            Policy::Spaced => (Rule::Spaced, 2.2),
            _ => (Rule::Refractory, 1.),
        };
        select_window(e, rule, scale, [0.85, 0.45, 0.20])
    };
    e.iter().any(|row| row[bank] > 0.).then_some(bank)
}

fn choose(e: Window, policy: Policy) -> Option<usize> {
    if policy == Policy::Flat {
        return temporal(&e, policy);
    }
    // Compact in ascending bank order so tie-breaking is stable.
    let active = route(&e);
    let mut ids = (0..BANKS).filter(|&i| active[i]);
    let candidates: [usize; 16] = std::array::from_fn(|_| ids.next().unwrap());
    let local = std::array::from_fn(|t| candidates.map(|b| e[t][b]));
    temporal(&local, policy).map(|i| candidates[i])
}

impl Model {
    // Observation is the delayed, noisy reading that actually followed the input.
    fn decide(
        &self,
        backend: &mut Backend,
        policy: Policy,
        inputs: &[Input],
        feedback: Option<&[Reading]>,
    ) -> Option<usize> {
        choose(
            self.evidence(backend, inputs, feedback, policy == Policy::NoForecast)?,
            policy,
        )
    }

    fn evidence(
        &self,
        backend: &mut Backend,
        inputs: &[Input],
        feedback: Option<&[Reading]>,
        suppress: bool,
    ) -> Option<Window> {
        if inputs.len() != TICKS {
            return None;
        }
        let predicted = backend.predict(self, inputs);
        let feedback = feedback?;
        if feedback.len() != TICKS {
            return None;
        }
        let mut e = [[0.; BANKS]; TICKS];
        for (t, row) in feedback.iter().enumerate() {
            for b in 0..BANKS {
                let z = project(row.aligned(b));
                let p = if suppress {
                    [0.; 2]
                } else {
                    predicted[t * BANKS + b]
                };
                let energy = ((z[0] - p[0]).powi(2) + (z[1] - p[1]).powi(2)) / 2.;
                if !energy.is_finite() {
                    return None;
                }
                e[t][b] = energy;
            }
            let mut sorted = e[t];
            sorted.sort_by(f64::total_cmp);
            let denom = ((sorted[31] + sorted[32]) * 0.5).max(1e-6);
            for x in &mut e[t] {
                *x /= denom;
            }
        }
        Some(e)
    }
}

#[test]
fn group_routing_and_time_competition() {
    let mut e = [[0.2; BANKS]; TICKS];
    for row in &mut e {
        row[39] = 5.;
        row[5] = 2.;
    }
    e[15][4] = 20.;
    let active = route(&e);
    assert_eq!(active.iter().filter(|&&x| x).count(), 16);
    assert!(active[39] && active[4]);
    assert_eq!(choose(e, Policy::Instant), Some(4));
    assert_eq!(choose(e, Policy::Spiking), Some(39));
}
