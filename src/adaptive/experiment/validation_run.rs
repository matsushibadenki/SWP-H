//! E14 paired tests of expiry, persistent changes and post-gap validation.
use super::coverage_run::{experiment, Condition};
use super::long_run::{interfere, Test};
use super::*;
use crate::adaptive::coverage::{
    Controls, Expiry, Learner, PartialCheck, ProbeTiming, Resume, Schedule,
};
use std::{collections::VecDeque, time::Instant};

const OFF: Controls = Controls {
    expiry: Expiry::None,
    persistence: false,
    validation: false,
    partial: PartialCheck::Off,
    probe_timing: ProbeTiming::LegacyNext,
    resume: Resume::Normal,
};
const METHODS: [(&str, Controls); 6] = [
    ("Rotate", OFF),
    (
        "Expiry",
        Controls {
            expiry: Expiry::Both,
            ..OFF
        },
    ),
    (
        "Persistence",
        Controls {
            persistence: true,
            ..OFF
        },
    ),
    (
        "Validation",
        Controls {
            validation: true,
            ..OFF
        },
    ),
    (
        "ExpiryPersistence",
        Controls {
            expiry: Expiry::Both,
            persistence: true,
            ..OFF
        },
    ),
    (
        "Combined",
        Controls {
            expiry: Expiry::Both,
            persistence: true,
            validation: true,
            ..OFF
        },
    ),
];

#[derive(Clone, Copy, Debug)]
enum Scenario {
    MixedLag,
    ShortLag,
    ShortOutage,
    ShortMissing,
    SparseBlind,
    SparseShared,
}

impl Scenario {
    fn condition(self) -> Condition {
        match self {
            Self::MixedLag => Condition::MixedLag,
            Self::ShortLag | Self::ShortOutage => Condition::ShortLag,
            Self::ShortMissing => Condition::ShortMissing,
            Self::SparseBlind => Condition::SparseBlind,
            Self::SparseShared => Condition::SparseShared,
        }
    }
    fn sparse(self) -> bool {
        matches!(self, Self::SparseBlind | Self::SparseShared)
    }
}

fn series(
    seed: usize,
    scenario: Scenario,
    backend: &mut Backend,
    steps: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let (anchor, base, _) = setup(seed, Case::Stable);
    let (frames, mut arrivals) = experiment(&base, seed, scenario.condition());
    if matches!(scenario, Scenario::ShortOutage) {
        for source in &mut arrivals {
            if source.is_some_and(|s| (105..111).contains(&(s % 128))) {
                *source = None;
            }
        }
    }
    let test = Test::new(&anchor, &mut Rng(seed as u64 + 60_000_000));
    let mut readings = Rng(seed as u64 + 70_000_000);
    let mut noise = Rng(seed as u64 + 80_000_000);
    let mut learners = METHODS.map(|(_, c)| Learner::with_controls(&anchor, Schedule::Rotate, c));
    let mut pending = VecDeque::new();
    let mut elapsed = [0u64; METHODS.len()];
    for (t, frame) in frames.iter().enumerate() {
        let mut block = Block::new(&frame.world, &mut readings);
        interfere(&mut block, &mut noise);
        pending.push_back((t, block));
        while pending.front().is_some_and(|(source, _)| t - source > 10) {
            pending.pop_front();
        }
        let packet = arrivals[t].map(|source| {
            let b = &pending.iter().find(|(s, _)| *s == source).unwrap().1;
            (source, b.edit.as_slice(), b.guard.as_slice())
        });
        let mut results = [const { None }; METHODS.len()];
        for offset in 0..METHODS.len() {
            let j = (offset + t + seed) % METHODS.len();
            let f = &learners[j].forecast;
            let enabled = f.serving.enabled;
            let mse = test.mse(&frame.world, f.deployed(&anchor));
            let timer = Instant::now();
            let tick = learners[j].advance(&anchor, t, packet, backend);
            elapsed[j] += timer.elapsed().as_nanos() as u64;
            results[j] = Some((mse, enabled, tick));
        }
        let target = if scenario.sparse() && !frame.fast {
            frame
                .world
                .0
                .iter()
                .zip(&base.0)
                .enumerate()
                .fold(0u64, |m, (b, (bank, prior))| {
                    if bank.slope != prior.slope {
                        m | 1 << b
                    } else {
                        m
                    }
                })
        } else {
            0
        };
        let source = arrivals[t].map(|s| s.to_string()).unwrap_or_default();
        write!(
            steps,
            "{seed},{scenario:?},{t},{},{},{},{source},{:.10},{target:016x}",
            frame.fast as u8,
            frame.start,
            frame.end,
            test.mse(&frame.world, &anchor)
        )?;
        for result in results {
            let (mse, enabled, tick) = result.unwrap();
            let o = tick.observation;
            let d = tick.decision;
            write!(
                steps,
                ",{mse:.10},{},{},{},{},{},{},{},{:016x},{:016x},{:016x},{:016x}",
                enabled as u8,
                tick.train as u8,
                tick.validation,
                tick.expired as u8,
                d.written,
                d.restored as u8,
                d.saved as u8,
                o.scanned,
                o.compared,
                o.detected,
                o.confirmed
            )?;
        }
        writeln!(steps)?;
    }
    write!(timing, "{seed},{scenario:?}")?;
    for ns in elapsed {
        write!(timing, ",{ns}")?;
    }
    writeln!(timing)
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = io::BufWriter::new(fs::File::create(out.join("timing.csv"))?);
    write!(
        steps,
        "seed,condition,t,fast,start,end,source,frozen,target"
    )?;
    write!(timing, "seed,condition")?;
    for (name, _) in METHODS {
        for key in [
            "mse",
            "enabled",
            "train",
            "validation",
            "expired",
            "writes",
            "restored",
            "saved",
            "scanned",
            "compared",
            "detected",
            "confirmed",
        ] {
            write!(steps, ",{name}_{key}")?;
        }
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, base, _) = setup(21999, Case::Stable);
    let block = Block::new(&base, &mut Rng(42));
    for (_, controls) in METHODS {
        let mut learner = Learner::with_controls(&anchor, Schedule::Rotate, controls);
        for t in 0..32 {
            learner.advance(
                &anchor,
                t + 3,
                Some((t, &block.edit, &block.guard)),
                backend,
            );
        }
    }
    for scenario in [
        Scenario::MixedLag,
        Scenario::ShortLag,
        Scenario::ShortOutage,
        Scenario::ShortMissing,
        Scenario::SparseBlind,
        Scenario::SparseShared,
    ] {
        for seed in if pilot { 22000..22012 } else { 23000..23032 } {
            series(seed, scenario, backend, &mut steps, &mut timing)?;
        }
        eprintln!("Completed {scenario:?}");
    }
    steps.flush()?;
    timing.flush()
}
