//! E13. Ground truth is used only for scoring, after each prediction.
use super::lifetime_run::{timeline, transport, Frame, Stream};
use super::long_run::{interfere, Test};
use super::*;
use crate::adaptive::{coverage, recovery};
use std::{collections::VecDeque, time::Instant};

const METHODS: [(&str, coverage::Schedule); 5] = [
    ("Fixed", coverage::Schedule::Fixed),
    ("Rotate", coverage::Schedule::Rotate),
    ("Full4", coverage::Schedule::Full4),
    ("Hybrid8", coverage::Schedule::Hybrid8),
    ("RotateEnergy", coverage::Schedule::RotateEnergy),
];

#[derive(Clone, Copy, Debug)]
pub(super) enum Condition {
    MixedLag,
    ShortLag,
    ShortMissing,
    SparseSeen,
    SparseBlind,
    SparseShared,
}

pub(super) fn experiment(
    base: &World,
    seed: usize,
    condition: Condition,
) -> (Vec<Frame>, Vec<Option<usize>>) {
    let lag3 = || (0..512).map(|t: usize| t.checked_sub(3)).collect();
    let stream = match condition {
        Condition::MixedLag => Stream::MixedLag,
        Condition::ShortLag | Condition::ShortMissing => Stream::Short,
        Condition::SparseSeen | Condition::SparseBlind | Condition::SparseShared => {
            let mut frames = timeline(base, seed, Stream::Short);
            let mut rng = Rng(seed as u64 + 90_000_000);
            let group = if matches!(condition, Condition::SparseSeen) {
                0
            } else {
                1 + rng.next() % 3
            };
            // Consume the same random draw in the seen and blind controls.
            if group == 0 {
                rng.next();
            }
            let banks: Vec<_> = rng
                .banks()
                .into_iter()
                .filter(|b| b % 4 == group)
                .take(4)
                .collect();
            let mut shifted = base.clone();
            for &b in &banks {
                let delta = rng
                    .vector(0.20)
                    .map(|v| v + if v >= 0. { 0.58 } else { -0.58 });
                for (s, row) in shifted.0[b].slope.iter_mut().enumerate() {
                    for (weight, d) in row.iter_mut().zip(delta) {
                        *weight += if s % 2 == 0 || matches!(condition, Condition::SparseShared) {
                            d
                        } else {
                            -d
                        };
                    }
                }
            }
            for frame in &mut frames {
                frame.world = if frame.fast {
                    base.clone()
                } else {
                    shifted.clone()
                };
            }
            return (frames, lag3());
        }
    };
    let arrivals = if matches!(condition, Condition::ShortMissing) {
        transport(seed, stream)
    } else {
        lag3()
    };
    (timeline(base, seed, stream), arrivals)
}

fn series(
    seed: usize,
    condition: Condition,
    backend: &mut Backend,
    steps: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let (initial, base, _) = setup(seed, Case::Stable);
    let (frames, arrivals) = experiment(&base, seed, condition);
    let test = Test::new(&initial, &mut Rng(seed as u64 + 60_000_000));
    let mut readings = Rng(seed as u64 + 70_000_000);
    let mut noise = Rng(seed as u64 + 80_000_000);
    let mut comparison = recovery::Learner::new(&initial, recovery::Policy::Adaptive);
    let mut learners = METHODS.map(|(_, schedule)| coverage::Learner::new(&initial, schedule));
    let mut pending = VecDeque::new();
    let mut elapsed = [0u64; METHODS.len() + 1];
    let mut monitoring_only_time = [0u64; METHODS.len() + 1];
    let mut monitoring_only_count = [0usize; METHODS.len() + 1];

    for (t, frame) in frames.iter().enumerate() {
        let mut block = Block::new(&frame.world, &mut readings);
        interfere(&mut block, &mut noise);
        pending.push_back((t, block));
        while pending.front().is_some_and(|(s, _)| t - s > 10) {
            pending.pop_front();
        }
        let packet = arrivals[t].map(|source| {
            let block = &pending.iter().find(|(s, _)| *s == source).unwrap().1;
            (source, block.edit.as_slice(), block.guard.as_slice())
        });
        let mut results = [const { None }; METHODS.len() + 1];
        for offset in 0..results.len() {
            let j = (offset + t + seed) % results.len();
            let forecast = if j == 0 {
                &comparison.forecast
            } else {
                &learners[j - 1].forecast
            };
            let enabled = forecast.serving.enabled;
            let mse = test.mse(&frame.world, forecast.deployed(&initial));
            let timer = Instant::now();
            let tick = if j == 0 {
                let reference = comparison.advance(&initial, t, packet, backend);
                coverage::Tick {
                    decision: reference.decision,
                    observation: coverage::Observation {
                        scanned: if reference.monitor {
                            0x1111_1111_1111_1111
                        } else {
                            0
                        },
                        ..coverage::Observation::default()
                    },
                    train: reference.train,
                    ..coverage::Tick::default()
                }
            } else {
                learners[j - 1].advance(&initial, t, packet, backend)
            };
            let ns = timer.elapsed().as_nanos() as u64;
            elapsed[j] += ns;
            if !tick.train && tick.observation.scanned != 0 {
                monitoring_only_time[j] += ns;
                monitoring_only_count[j] += 1;
            }
            results[j] = Some((enabled, mse, tick));
        }
        let source = arrivals[t].map(|s| s.to_string()).unwrap_or_default();
        // Quantify coverage of the explicitly injected sparse changes. This
        // metadata is only used to evaluate alerts, never to select banks.
        let target = if matches!(
            condition,
            Condition::SparseSeen | Condition::SparseBlind | Condition::SparseShared
        ) {
            frame.world.0.iter().zip(&base.0).enumerate().fold(
                0u64,
                |mask, (b, (bank, initial))| {
                    if bank.slope != initial.slope {
                        mask | (1 << b)
                    } else {
                        mask
                    }
                },
            )
        } else {
            0
        };
        write!(
            steps,
            "{seed},{condition:?},{t},{},{},{},{source},{:.10},{target:016x}",
            frame.fast as u8,
            frame.start,
            frame.end,
            test.mse(&frame.world, &initial)
        )?;
        for result in results {
            let (enabled, mse, tick) = result.unwrap();
            let o = tick.observation;
            let d = tick.decision;
            write!(
                steps,
                ",{mse:.10},{},{},{},{},{},{:016x},{:016x},{:016x}",
                enabled as u8,
                tick.train as u8,
                d.written,
                d.restored as u8,
                d.saved as u8,
                o.scanned,
                o.compared,
                o.detected
            )?;
        }
        writeln!(steps)?;
    }
    write!(timing, "{seed},{condition:?}")?;
    for i in 0..elapsed.len() {
        write!(
            timing,
            ",{},{},{}",
            elapsed[i], monitoring_only_time[i], monitoring_only_count[i]
        )?;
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
    for name in std::iter::once("E12").chain(METHODS.map(|(name, _)| name)) {
        for key in [
            "mse", "enabled", "train", "writes", "restored", "saved", "scanned", "compared",
            "detected",
        ] {
            write!(steps, ",{name}_{key}")?;
        }
        write!(timing, ",{name}_ns,{name}_monitor_ns,{name}_monitor_n")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (initial, base, _) = setup(19999, Case::Stable);
    let block = Block::new(&base, &mut Rng(42));
    for (_, schedule) in METHODS {
        let mut learner = coverage::Learner::new(&initial, schedule);
        for t in 0..28 {
            learner.advance(
                &initial,
                t + 3,
                Some((t, &block.edit, &block.guard)),
                backend,
            );
        }
    }
    for condition in [
        Condition::MixedLag,
        Condition::ShortLag,
        Condition::ShortMissing,
        Condition::SparseSeen,
        Condition::SparseBlind,
        Condition::SparseShared,
    ] {
        let seeds = if pilot { 20000..20012 } else { 21000..21032 };
        for seed in seeds {
            series(seed, condition, backend, &mut steps, &mut timing)?;
        }
        eprintln!("Completed {condition:?}");
    }
    steps.flush()?;
    timing.flush()
}
