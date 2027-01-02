use super::world::{Observation, Window, INITIAL, OBSERVE, SCOPES, VERIFY};
use swph::compute::Backend;

const MAX_AGE: i16 = 6;
const FEATURES: usize = 2 * (OBSERVE + VERIFY);
const MAX_BATCH: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Frozen,
    Majority,
    Scoped,
    ScopedFresh,
    Deduplicated,
    Independent,
}

pub const METHODS: [Method; 6] = [
    Method::Frozen,
    Method::Majority,
    Method::Scoped,
    Method::ScopedFresh,
    Method::Deduplicated,
    Method::Independent,
];

impl Method {
    fn accepts(self, record: Observation, now: usize) -> bool {
        let scope = matches!(self, Self::Frozen | Self::Majority) || now % SCOPES == record.scope;
        let fresh = matches!(self, Self::Frozen | Self::Majority | Self::Scoped)
            || now as i16 - record.generated <= MAX_AGE;
        scope && fresh && record.sign() != 0
    }

    fn deduplicates(self) -> bool {
        matches!(self, Self::Deduplicated | Self::Independent)
    }
}

pub struct Prepared {
    features: [f32; FEATURES],
    pub guard: [Option<Observation>; VERIFY],
    pub guard_shared: usize,
}

pub fn prepare(window: &Window, now: usize, method: Method) -> Prepared {
    let mut features = [0.; FEATURES];
    let mut seen = [None; OBSERVE];
    for (i, record) in window.observations.iter().copied().enumerate() {
        if let Some(record) = record.filter(|&r| method.accepts(r, now)) {
            if method.deduplicates() && seen[..i].contains(&Some(record.origin)) {
                continue;
            }
            seen[i] = Some(record.origin);
            features[2 * i] = f32::from(record.sign());
            features[2 * i + 1] = 1.;
        }
    }
    let mut guard = [None; VERIFY];
    let mut shared = 0;
    for (i, record) in window.verification.iter().copied().enumerate() {
        if let Some(record) = record.filter(|&r| method.accepts(r, now)) {
            if method == Method::Independent && seen.contains(&Some(record.origin)) {
                shared += 1;
                continue;
            }
            if method.deduplicates()
                && guard[..i]
                    .iter()
                    .flatten()
                    .any(|r: &Observation| r.origin == record.origin)
            {
                continue;
            }
            guard[i] = Some(record);
            features[2 * (OBSERVE + i)] = f32::from(record.sign());
            features[2 * (OBSERVE + i) + 1] = 1.;
        }
    }
    Prepared {
        features,
        guard,
        guard_shared: shared,
    }
}

#[derive(Clone, Copy, Default)]
pub struct Vote {
    pub observe_bias: i8,
    pub observe_n: usize,
    pub guard_bias: i8,
    pub guard_n: usize,
}

pub fn score(backend: &mut Backend, prepared: &[Prepared]) -> Vec<Vote> {
    const OUTPUTS: usize = 4;
    // Each row reduces signed evidence and counts for both hypotheses'
    // common observations and their separate validation observations.
    let coefficients = std::array::from_fn::<_, { FEATURES * OUTPUTS }, _>(|i| {
        let input = i / OUTPUTS;
        let stage = usize::from(input >= 2 * OBSERVE);
        f32::from(i % OUTPUTS == 2 * stage + input % 2)
    });
    let mut votes = Vec::with_capacity(prepared.len());
    for chunk in prepared.chunks(MAX_BATCH) {
        let rows: Vec<_> = chunk.iter().flat_map(|row| row.features).collect();
        let sums = backend.multiply(&rows, &coefficients, FEATURES, OUTPUTS);
        votes.extend(sums.as_chunks::<OUTPUTS>().0.iter().map(|a| Vote {
            observe_bias: a[0] as i8,
            observe_n: a[1] as usize,
            guard_bias: a[2] as i8,
            guard_n: a[3] as usize,
        }));
    }
    votes
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Hold,
    Keep,
    Revise,
}

impl Decision {
    pub fn code(self) -> u8 {
        match self {
            Self::Hold => 0,
            Self::Keep => 1,
            Self::Revise => 2,
        }
    }
}

#[derive(Clone, Copy)]
struct Version {
    value: i8,
    adopted: usize,
    guard_origins: [Option<u16>; VERIFY],
}

pub struct Memory {
    versions: [Vec<Version>; SCOPES],
}

impl Memory {
    pub fn new() -> Self {
        Self {
            versions: INITIAL.map(|value| {
                vec![Version {
                    value,
                    adopted: 0,
                    guard_origins: [None; VERIFY],
                }]
            }),
        }
    }

    pub fn mask(&self) -> u8 {
        self.versions
            .iter()
            .enumerate()
            .map(|(j, versions)| u8::from(versions.last().unwrap().value > 0) << j)
            .sum()
    }

    pub fn adopt(
        &mut self,
        now: usize,
        method: Method,
        vote: Vote,
        guard: &[Option<Observation>; VERIFY],
    ) -> Decision {
        if method == Method::Frozen {
            return Decision::Keep;
        }
        let candidate = vote.observe_bias.signum();
        if vote.observe_n < 3
            || vote.guard_n < 2
            || vote.observe_bias.abs() < 2
            || vote.guard_bias * candidate < 2
        {
            return Decision::Hold;
        }
        let versions = &mut self.versions[now % SCOPES];
        let active = versions.last().unwrap();
        if candidate == active.value {
            return Decision::Keep;
        }
        let guard_origins = guard.map(|r| r.filter(|p| p.sign() == candidate).map(|r| r.origin));
        versions.push(Version {
            value: candidate,
            adopted: now + 1,
            guard_origins,
        });
        Decision::Revise
    }

    pub fn revision(&self, scope: usize) -> usize {
        self.versions[scope].len() - 1
    }

    pub fn adopted(&self, scope: usize) -> usize {
        self.versions[scope].last().unwrap().adopted
    }

    pub fn guard_roots(&self, scope: usize) -> usize {
        let origins = self.versions[scope].last().unwrap().guard_origins;
        origins
            .iter()
            .enumerate()
            .filter(|&(i, r)| r.is_some() && !origins[..i].contains(r))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evidence(origin: u16, scope: usize, generated: i16, sign: i8) -> Option<Observation> {
        Some(Observation {
            origin,
            scope,
            generated,
            input: 1,
            value: sign,
        })
    }

    #[test]
    fn shared_origins_cannot_verify_their_own_proposal() {
        let mut window = Window {
            observations: [None; OBSERVE],
            verification: [None; VERIFY],
        };
        window.observations[..6].copy_from_slice(&[
            evidence(1, 0, 12, -1),
            evidence(1, 0, 12, -1),
            evidence(2, 0, 12, -1),
            evidence(3, 0, 12, -1),
            evidence(4, 1, 12, 1),
            evidence(5, 0, 3, 1),
        ]);
        window.verification[..3].copy_from_slice(&[
            evidence(1, 0, 12, -1),
            evidence(1, 0, 12, -1),
            evidence(6, 0, 12, -1),
        ]);
        let deduplicated = prepare(&window, 12, Method::Deduplicated);
        let independent = prepare(&window, 12, Method::Independent);
        assert_eq!(independent.guard_shared, 2);
        let inputs = [deduplicated, independent];
        let votes = score(&mut Backend::default(), &inputs);
        assert_eq!((votes[1].observe_bias, votes[1].observe_n), (-3, 3));
        assert_eq!((votes[1].guard_bias, votes[1].guard_n), (-1, 1));
        let mut memory = Memory::new();
        assert_eq!(
            memory.adopt(12, Method::Independent, votes[1], &inputs[1].guard),
            Decision::Hold
        );
        assert_eq!(
            memory.adopt(12, Method::Deduplicated, votes[0], &inputs[0].guard),
            Decision::Revise
        );
        assert_eq!(memory.mask(), 2);
        assert_eq!(memory.versions[0][0].value, INITIAL[0]);
        assert_eq!(memory.adopted(0), 13);
        assert_eq!(memory.guard_roots(0), 2);
    }

    #[test]
    fn equally_strong_support_and_refutation_use_the_same_threshold() {
        let mut memory = Memory::new();
        let mut vote = Vote {
            observe_bias: 4,
            observe_n: 4,
            guard_bias: 2,
            guard_n: 2,
        };
        assert_eq!(
            memory.adopt(0, Method::Independent, vote, &[None; VERIFY]),
            Decision::Keep
        );
        vote.observe_bias *= -1;
        vote.guard_bias *= -1;
        assert_eq!(
            memory.adopt(3, Method::Independent, vote, &[None; VERIFY]),
            Decision::Revise
        );
        assert_eq!(memory.revision(0), 1);
    }
}
