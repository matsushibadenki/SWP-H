//! E20. Compare resume policies under ordered, variable-latency delivery.
use super::expiry_run::worlds;
use super::holdout_run::{stable_length, varied_start, BASELINE};
use super::long_run::{interfere, Test};
use super::*;
use crate::adaptive::coverage::{Controls, Learner, Resume, Schedule};
use std::{collections::VecDeque, time::Instant};

pub(super) const CYCLE: usize = 128;
const METHODS: [(&str, Controls); 4] = [
    ("Baseline", BASELINE),
    (
        "Clock",
        Controls {
            resume: Resume::Regress,
            ..BASELINE
        },
    ),
    (
        "Source",
        Controls {
            resume: Resume::Source,
            ..BASELINE
        },
    ),
    (
        "Reserve",
        Controls {
            resume: Resume::Reserve,
            ..BASELINE
        },
    ),
];

#[derive(Clone, Copy, Debug)]
pub(super) enum Delay {
    Fixed3,
    Fixed6,
    Variable,
}

impl Delay {
    pub(super) fn requested(self, seed: usize, source: usize) -> usize {
        match self {
            Self::Fixed3 => 3,
            Self::Fixed6 => 6,
            Self::Variable => {
                if (source + seed * 17) % 64 < 32 {
                    1
                } else {
                    6
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Outage {
    pub name: &'static str,
    pub offset: usize,
    pub length: usize,
}

pub(super) const OUTAGES: [Outage; 5] = [
    Outage {
        name: "None",
        offset: 0,
        length: 0,
    },
    Outage {
        name: "Onset4",
        offset: 0,
        length: 4,
    },
    Outage {
        name: "Onset8",
        offset: 0,
        length: 8,
    },
    Outage {
        name: "Middle4",
        offset: 6,
        length: 4,
    },
    Outage {
        name: "Middle8",
        offset: 6,
        length: 8,
    },
];

fn series(
    seed: usize,
    outage: Outage,
    delay: Delay,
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
    let mut pending = VecDeque::new();
    let mut elapsed = [0u64; METHODS.len()];
    for (t, background) in acute.iter().enumerate() {
        let cycle = t / CYCLE;
        let start = varied_start(seed, cycle);
        let local = t % CYCLE;
        let world = if (start..start + stable_length(seed, cycle)).contains(&local) {
            &stable[cycle]
        } else {
            background
        };
        let mut block = Block::new(world, &mut readings);
        interfere(&mut block, &mut noise);
        let gap = start + outage.offset;
        if !(gap..gap + outage.length).contains(&local) {
            pending.push_back((t + delay.requested(seed, t), t, block));
        }
        // Preserve source order and the one-delivery-per-window capacity.
        let packet = if pending.front().is_some_and(|(due, _, _)| *due <= t) {
            pending.pop_front()
        } else {
            None
        };
        let frozen = test.mse(world, &anchor);
        let mut results = [const { None }; METHODS.len()];
        for offset in 0..METHODS.len() {
            let j = (offset + t + seed) % METHODS.len();
            let learner = &mut learners[j];
            let on = learner.forecast.serving.enabled;
            let mse = if on {
                test.mse(world, learner.forecast.deployed(&anchor))
            } else {
                frozen
            };
            let clock = Instant::now();
            let tick = learner.advance(
                &anchor,
                t,
                packet
                    .as_ref()
                    .map(|(_, source, b)| (*source, b.edit.as_slice(), b.guard.as_slice())),
                backend,
            );
            elapsed[j] += clock.elapsed().as_nanos() as u64;
            results[j] = Some((mse, on, tick));
        }
        write!(steps, "{seed},{},{delay:?},{t},", outage.name)?;
        if let Some((_, source, _)) = &packet {
            write!(steps, "{source}")?;
        } else {
            write!(steps, "-1")?;
        }
        write!(steps, ",{frozen:.10}")?;
        for result in results {
            let (mse, on, tick) = result.unwrap();
            let d = tick.decision;
            write!(
                steps,
                ",{mse:.10},{},{},{},{},{},{},{},{},{}",
                on as u8,
                tick.train as u8,
                d.written,
                d.restored as u8,
                d.saved as u8,
                tick.observation.scanned.count_ones(),
                tick.resume_train as u8,
                tick.resume_promoted as u8,
                tick.resume_deferred as u8
            )?;
        }
        writeln!(steps)?;
    }
    write!(timing, "{seed},{},{delay:?}", outage.name)?;
    for ns in elapsed {
        write!(timing, ",{ns}")?;
    }
    writeln!(timing)
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = io::BufWriter::new(fs::File::create(out.join("timing.csv"))?);
    write!(steps, "seed,outage,delay,t,source,frozen")?;
    write!(timing, "seed,outage,delay")?;
    for (name, _) in METHODS {
        for field in [
            "mse", "on", "train", "writes", "restored", "saved", "scanned", "priority", "promoted",
            "deferred",
        ] {
            write!(steps, ",{name}_{field}")?;
        }
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, world, _) = setup(34999, Case::Stable);
    let block = Block::new(&world, &mut Rng(42));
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
    for outage in OUTAGES {
        for delay in [Delay::Fixed3, Delay::Fixed6, Delay::Variable] {
            for seed in if pilot { 35000..35008 } else { 36000..36032 } {
                series(seed, outage, delay, backend, &mut steps, &mut timing)?;
            }
            eprintln!("Completed {} {delay:?}", outage.name);
        }
    }
    steps.flush()?;
    timing.flush()
}
