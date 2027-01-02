//! Synthetic worlds, report provenance, and independently generated probe pools.
pub const WINDOWS: usize = 48;
pub const CHANGE: usize = 18;
pub const SCOPES: usize = 3;
pub const OBSERVE: usize = 12;
pub const VERIFY: usize = 6;
pub const INITIAL: [i8; SCOPES] = [1, 1, -1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    Wrong,
    Changed,
    InsufficientTrue,
    InsufficientFalse,
    Stable,
}

impl Case {
    pub fn truth(self, scope: usize, generated: i16) -> i8 {
        if scope == 0
            && (matches!(self, Self::Wrong | Self::InsufficientFalse)
                || (self == Self::Changed && generated >= CHANGE as i16))
        {
            -1
        } else {
            INITIAL[scope]
        }
    }

    fn diagnostic(self, scope: usize) -> bool {
        scope != 0 || !matches!(self, Self::InsufficientTrue | Self::InsufficientFalse)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Delay {
    Prompt,
    Mixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copies {
    None,
    Within,
    Shared,
}

#[derive(Clone, Copy)]
pub struct Condition {
    pub case: Case,
    pub copies: Copies,
    pub delay: Delay,
    pub missing: usize,
    pub noise: usize,
}

pub struct Rng(pub u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    fn index(&mut self, n: usize) -> usize {
        ((u64::from(self.next()) * n as u64) >> 32) as usize
    }

    fn percent(&mut self, percent: usize) -> bool {
        self.index(100) < percent
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Observation {
    pub origin: u16,
    pub scope: usize,
    pub generated: i16,
    pub input: i8,
    pub value: i8,
}

impl Observation {
    pub fn sign(self) -> i8 {
        self.input * self.value
    }
}

#[derive(PartialEq, Eq)]
pub struct Window {
    pub observations: [Option<Observation>; OBSERVE],
    pub verification: [Option<Observation>; VERIFY],
}

impl Condition {
    fn probe(self, t: usize, i: usize, scope: usize, rng: &mut Rng) -> Observation {
        let age = match self.delay {
            Delay::Prompt => rng.index(2),
            Delay::Mixed if rng.percent(50) => 6 + rng.index(5),
            Delay::Mixed => rng.index(3),
        };
        let generated = t as i16 - age as i16;
        let sign = if rng.percent(50) { -1 } else { 1 };
        let error = rng.percent(self.noise);
        let input = if self.case.diagnostic(scope) { sign } else { 0 };
        let polarity = self.case.truth(scope, generated);
        Observation {
            origin: (t * (OBSERVE + VERIFY) + i) as u16,
            scope,
            generated,
            input,
            value: if error {
                -input * polarity
            } else {
                input * polarity
            },
        }
    }

    pub fn window(self, t: usize, rng: &mut Rng) -> Window {
        let scope = t % SCOPES;
        let mut observed = std::array::from_fn(|i| {
            let where_ = (scope + i.saturating_sub(6) / 2) % SCOPES;
            self.probe(t, i, where_, rng)
        });
        let mut verification = std::array::from_fn(|i| {
            let where_ = (scope + i.saturating_sub(3)) % SCOPES;
            self.probe(t, i + OBSERVE, where_, rng)
        });
        let shared = 1 + rng.index(3);
        if self.copies != Copies::None {
            let first = observed[0];
            observed[1..5].fill(first);
        }
        match self.copies {
            Copies::None => {}
            Copies::Within => {
                let first = verification[0];
                verification[1..3].fill(first);
            }
            Copies::Shared => verification[..shared].fill(observed[0]),
        }
        Window {
            observations: observed.map(|record| (!rng.percent(self.missing)).then_some(record)),
            verification: verification.map(|record| (!rng.percent(self.missing)).then_some(record)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indistinguishable_worlds_have_identical_visible_histories() {
        let cond = Condition {
            case: Case::InsufficientTrue,
            copies: Copies::Shared,
            delay: Delay::Mixed,
            missing: 25,
            noise: 20,
        };
        let twin = Condition {
            case: Case::InsufficientFalse,
            ..cond
        };
        let (mut a, mut b) = (Rng(8), Rng(8));
        for t in 0..WINDOWS {
            assert!(cond.window(t, &mut a) == twin.window(t, &mut b));
        }
        assert_ne!(cond.case.truth(0, 0), twin.case.truth(0, 0));
        assert_eq!(Case::Changed.truth(0, CHANGE as i16 - 1), 1);
        assert_eq!(Case::Changed.truth(0, CHANGE as i16), -1);
    }
}
