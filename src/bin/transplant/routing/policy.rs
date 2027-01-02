use super::{Scores, HEADS};

pub const BOUND: f64 = 1.64;
pub const MIN_GAIN: f64 = 0.015;
pub const MAX_RISK: f64 = 0.55;
pub const PROTECTED_LIMIT: f64 = 0.01;

#[derive(Clone, Copy)]
pub struct Stats {
    pub mean: f64,
    pub se: f64,
}

impl Stats {
    pub fn from_samples(iter: impl Iterator<Item = f64> + Clone) -> Self {
        let n = iter.clone().count() as f64;
        assert!(n > 1.);
        let mean = iter.clone().sum::<f64>() / n;
        let variance = iter.map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.);
        Self {
            mean,
            se: (variance / n).sqrt(),
        }
    }

    pub fn lower(self) -> f64 {
        self.mean - BOUND * self.se
    }

    pub fn upper(self) -> f64 {
        self.mean + BOUND * self.se
    }
}

pub struct Evidence {
    pub mean: f64,
    pub upper: f64,
    pub gain_direct: f64,
    pub gain_permutation: f64,
    pub available: bool,
}

pub fn confidence_choice(evidence: &[Evidence; 3]) -> Option<usize> {
    let mut preferred = 0;
    for (i, candidate) in evidence.iter().enumerate().skip(1) {
        let gain = if preferred == 0 {
            candidate.gain_direct
        } else {
            candidate.gain_permutation
        };
        if candidate.available && gain > MIN_GAIN {
            preferred = i;
        }
    }
    (evidence[preferred].upper <= MAX_RISK).then_some(preferred + 1)
}

pub fn minimum_mean(evidence: &[Evidence; 3], from: usize) -> Option<usize> {
    (from..evidence.len())
        .filter(|&i| evidence[i].available)
        .min_by(|&a, &b| {
            evidence[a]
                .mean
                .total_cmp(&evidence[b].mean)
                .then(a.cmp(&b))
        })
        .map(|i| i + 1)
}

pub fn passes(candidate: Scores, frozen: Scores, rows: usize) -> bool {
    candidate.target_loss <= 0.95 * frozen.target_loss
        && candidate.acquired >= frozen.acquired + (5 * rows).div_ceil(100)
        && candidate.retained + rows / 100 >= frozen.retained
        && candidate.protected_loss / (rows * HEADS) as f64 <= PROTECTED_LIMIT
}

pub fn protected_upper(candidate: Scores, rows: usize) -> f64 {
    let mean = candidate.protected_loss / rows as f64;
    let residual = candidate.protected_square_loss - mean * candidate.protected_loss;
    let se = (residual.max(0.) / (rows * (rows - 1)) as f64).sqrt();
    (mean + BOUND * se) / HEADS as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evidence(mean: f64, upper: f64, against_direct: f64, against_permutation: f64) -> Evidence {
        Evidence {
            mean,
            upper,
            gain_direct: against_direct,
            gain_permutation: against_permutation,
            available: true,
        }
    }

    #[test]
    fn paired_bounds_favor_the_simple_map_and_allow_abstention() {
        let mut scores = [
            evidence(0.22, 0.30, 0., 0.),
            evidence(0.21, 0.33, -0.02, 0.),
            evidence(0.20, 0.35, -0.03, -0.05),
        ];
        assert_eq!(minimum_mean(&scores, 0), Some(3));
        assert_eq!(confidence_choice(&scores), Some(1));
        scores[0].upper = 0.7;
        assert_eq!(confidence_choice(&scores), None);
        scores[1].gain_direct = 0.04;
        assert_eq!(confidence_choice(&scores), Some(2));
        scores[2].gain_permutation = 0.04;
        assert_eq!(confidence_choice(&scores), Some(3));
        scores[2].available = false;
        assert_eq!(confidence_choice(&scores), Some(2));
    }

    #[test]
    fn independent_guard_requires_target_gain_and_protection() {
        let base = Scores {
            acquired: 4,
            retained: 16,
            target_loss: 80.,
            ..Scores::default()
        };
        let mut candidate = Scores {
            acquired: 5,
            retained: 16,
            target_loss: 70.,
            protected_loss: 0.5,
            protected_square_loss: 0.25,
        };
        assert!(passes(candidate, base, 16));
        assert!(protected_upper(candidate, 16) > PROTECTED_LIMIT);
        candidate.retained = 15;
        assert!(!passes(candidate, base, 16));
        candidate.retained = 16;
        candidate.acquired = 4;
        assert!(!passes(candidate, base, 16));
    }
}
