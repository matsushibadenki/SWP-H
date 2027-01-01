//! E15. Stability length and outage location are crossed on paired worlds.
use super::long_run::{interfere, Test};
use super::switching_run::{Regime, Schedule as Generator};
use super::*;
use crate::adaptive::coverage::{
    Controls, Expiry, Learner, PartialCheck, ProbeTiming, Resume, Schedule, Tick,
};
use std::{collections::VecDeque, time::Instant};

const WINDOWS: usize = 512;
const CYCLE: usize = 128;
const START: usize = 96;
const DELAY: usize = 3;
const LENGTHS: [usize; 3] = [12, 20, 32];
const OFF: Controls = Controls {
    expiry: Expiry::None,
    persistence: false,
    validation: false,
    partial: PartialCheck::Off,
    probe_timing: ProbeTiming::LegacyNext,
    resume: Resume::Normal,
};
const BOTH: Controls = Controls {
    expiry: Expiry::Both,
    ..OFF
};
const METHODS: [(&str, Controls); 7] = [
    ("Both", BOTH),
    ("NoExpiry", OFF),
    (
        "Deadline",
        Controls {
            expiry: Expiry::Deadline,
            ..OFF
        },
    ),
    (
        "Adverse",
        Controls {
            expiry: Expiry::Adverse,
            ..OFF
        },
    ),
    (
        "Suspicious",
        Controls {
            partial: PartialCheck::Suspicious,
            ..BOTH
        },
    ),
    (
        "EvidenceProbe",
        Controls {
            partial: PartialCheck::EvidenceOnly,
            ..BOTH
        },
    ),
    (
        "AllAfterGap",
        Controls {
            partial: PartialCheck::AfterGap,
            ..BOTH
        },
    ),
];

#[derive(Clone, Copy, Debug)]
enum Outage {
    None,
    Before,
    Start,
    After,
}

impl Outage {
    fn loses(self, source: usize) -> bool {
        let offset = source % CYCLE;
        match self {
            Self::None => false,
            Self::Before => (START - 6..START).contains(&offset),
            Self::Start => (START..START + 6).contains(&offset),
            Self::After => (START + 6..START + 12).contains(&offset),
        }
    }
}

fn stable_length(t: usize, length: usize) -> bool {
    (START..START + length).contains(&(t % CYCLE))
}

pub(super) fn worlds(base: &World, seed: usize) -> (Vec<World>, [World; 4]) {
    let mut generator = Generator::new(base.clone(), Rng(seed as u64 + 10_000_000));
    let mut durations = Rng(seed as u64 + 20_000_000);
    let mut novelty = Rng(seed as u64 + 30_000_000);
    let mut sequence = Vec::with_capacity(WINDOWS);
    let mut prior = Regime::Initial;
    while sequence.len() < WINDOWS {
        let start = sequence.len();
        let end = (start + 2 + durations.next() % 4).min(WINDOWS);
        let (regime, target) = generator.next(prior);
        prior = regime;
        for t in start..end {
            sequence.push(if regime == Regime::Ramp {
                generator.ramp(&target, (t - start + 1) as f64 / (end - start) as f64)
            } else {
                target.clone()
            });
        }
    }
    let stable = std::array::from_fn(|_| {
        let mut target = base.clone();
        let n = 8 + novelty.next() % 17;
        target.change(Case::Shift, &novelty.banks()[..n], &mut novelty);
        target
    });
    (sequence, stable)
}

fn series(
    seed: usize,
    length: usize,
    outage: Outage,
    backend: &mut Backend,
    steps: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let (anchor, base, _) = setup(seed, Case::Stable);
    let (acute, stable) = worlds(&base, seed);
    let test = Test::new(&anchor, &mut Rng(seed as u64 + 60_000_000));
    let mut readings = Rng(seed as u64 + 70_000_000);
    let mut noise = Rng(seed as u64 + 80_000_000);
    let mut learners = METHODS.map(|(_, c)| Learner::with_controls(&anchor, Schedule::Rotate, c));
    let mut waiting = VecDeque::new();
    let mut elapsed = [0u64; METHODS.len()];
    for (t, background) in acute.iter().enumerate() {
        let is_stable = stable_length(t, length);
        let world = if is_stable {
            &stable[t / CYCLE]
        } else {
            background
        };
        let mut block = Block::new(world, &mut readings);
        interfere(&mut block, &mut noise);
        waiting.push_back(block);
        let delivered = (waiting.len() > DELAY).then(|| waiting.pop_front().unwrap());
        let packet = delivered.as_ref().and_then(|block| {
            let source = t - DELAY;
            (!outage.loses(source)).then_some((
                source,
                block.edit.as_slice(),
                block.guard.as_slice(),
            ))
        });
        let mut results = [const { None }; METHODS.len()];
        for offset in 0..METHODS.len() {
            let j = (offset + t + seed) % METHODS.len();
            let f = &learners[j].forecast;
            let enabled = f.serving.enabled;
            let mse = test.mse(world, f.deployed(&anchor));
            let timer = Instant::now();
            let tick = learners[j].advance(&anchor, t, packet, backend);
            elapsed[j] += timer.elapsed().as_nanos() as u64;
            results[j] = Some((mse, enabled, tick));
        }
        write!(
            steps,
            "{seed},{length},{outage:?},{t},{},{},{:.10}",
            is_stable as u8,
            packet.is_some() as u8,
            test.mse(world, &anchor)
        )?;
        for result in results {
            let (
                mse,
                enabled,
                Tick {
                    decision: d,
                    observation: o,
                    train,
                    partial,
                    expire_deadline,
                    expire_adverse,
                    ..
                },
            ) = result.unwrap();
            write!(
                steps,
                ",{mse:.10},{},{},{partial},{},{},{},{},{},{}",
                enabled as u8,
                train as u8,
                expire_deadline as u8,
                expire_adverse as u8,
                d.written,
                d.restored as u8,
                d.saved as u8,
                o.scanned.count_ones()
            )?;
        }
        writeln!(steps)?;
    }
    write!(timing, "{seed},{length},{outage:?}")?;
    for ns in elapsed {
        write!(timing, ",{ns}")?;
    }
    writeln!(timing)
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = io::BufWriter::new(fs::File::create(out.join("timing.csv"))?);
    write!(steps, "seed,length,outage,t,stable,delivered,frozen")?;
    write!(timing, "seed,length,outage")?;
    for (name, _) in METHODS {
        for field in [
            "mse", "enabled", "train", "probe", "deadline", "adverse", "writes", "restored",
            "saved", "scanned",
        ] {
            write!(steps, ",{name}_{field}")?;
        }
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, base, _) = setup(23999, Case::Stable);
    let block = Block::new(&base, &mut Rng(42));
    for (_, controls) in METHODS {
        let mut learner = Learner::with_controls(&anchor, Schedule::Rotate, controls);
        for t in 0..24 {
            learner.advance(
                &anchor,
                t + 3,
                Some((t, &block.edit, &block.guard)),
                backend,
            );
        }
    }
    for length in LENGTHS {
        for outage in [Outage::None, Outage::Before, Outage::Start, Outage::After] {
            for seed in if pilot { 24000..24012 } else { 25000..25032 } {
                series(seed, length, outage, backend, &mut steps, &mut timing)?;
            }
            eprintln!("Completed {length} {outage:?}");
        }
    }
    steps.flush()?;
    timing.flush()
}
