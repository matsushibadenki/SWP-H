//! Paired studies of bounded candidate renewal under delayed observations.
use super::expiry_run::worlds;
use super::long_run::Test;
use super::*;
use crate::adaptive::coverage::{
    Controls, Expiry, Learner, PartialCheck, ProbeTiming, Resume, Schedule,
};
use std::{collections::VecDeque, time::Instant};

const CYCLE: usize = 128;
const START: usize = 96;
const GAP: usize = 6;
const HOLDOUT: usize = 8;
const BASELINE: Controls = Controls {
    expiry: Expiry::Both,
    persistence: false,
    validation: false,
    partial: PartialCheck::Off,
    probe_timing: ProbeTiming::LegacyNext,
    resume: Resume::Normal,
};
const RENEW: Controls = Controls {
    partial: PartialCheck::Suspicious,
    probe_timing: ProbeTiming::NextRenewal,
    ..BASELINE
};
const METHODS: [(&str, Controls); 3] = [
    ("Baseline", BASELINE),
    (
        "Verify",
        Controls {
            partial: PartialCheck::Suspicious,
            probe_timing: ProbeTiming::NextDelivery,
            ..BASELINE
        },
    ),
    ("Renew", RENEW),
];
const PERSISTENCE_METHODS: [(&str, Controls); 4] = [
    ("Baseline", BASELINE),
    ("Renew", RENEW),
    (
        "Persistent",
        Controls {
            probe_timing: ProbeTiming::NextPersistent,
            ..RENEW
        },
    ),
    (
        "Selective",
        Controls {
            probe_timing: ProbeTiming::NextSelective,
            ..RENEW
        },
    ),
];

#[derive(Clone, Copy, Debug)]
enum Noise {
    Independent,
    Shared,
}

pub(super) type Burst = [(usize, Vector); 16];

pub(super) fn burst(rng: &mut Rng) -> Option<Burst> {
    if rng.next() & 3 != 0 {
        return None;
    }
    let banks = rng.banks();
    Some(std::array::from_fn(|i| (banks[i], rng.vector(0.95))))
}

pub(super) fn corrupt(rows: &mut [Reading], event: Option<Burst>) {
    if let Some(event) = event {
        for row in rows {
            for (bank, direction) in event {
                for (j, delta) in direction.iter().enumerate() {
                    row.channels[bank][(j + row.frame) % 4] += row.input.x * delta;
                }
            }
        }
    }
}

fn world_at<'a>(t: usize, length: usize, acute: &'a [World], stable: &'a [World; 4]) -> &'a World {
    if (START..START + length).contains(&(t % CYCLE)) {
        &stable[t / CYCLE]
    } else {
        &acute[t]
    }
}

fn series<const N: usize>(
    seed: usize,
    condition: (usize, usize, Noise),
    methods: [(&str, Controls); N],
    backend: &mut Backend,
    steps: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let (length, delay, noise) = condition;
    let (anchor, base, _) = setup(seed, Case::Stable);
    let (acute, stable) = worlds(&base, seed);
    let test = Test::new(&anchor, &mut Rng(seed as u64 + 60_000_000));
    let mut reading_rng = Rng(seed as u64 + 70_000_000);
    let mut burst_rng = Rng(seed as u64 + 80_000_000);
    let mut holdout_rng = Rng(seed as u64 + 90_000_000);
    let mut holdout_burst_rng = Rng(seed as u64 + 100_000_000);
    let mut train_burst = None;
    let mut audit_burst = None;
    let mut learners = methods.map(|(_, c)| Learner::with_controls(&anchor, Schedule::Rotate, c));
    let mut pending = VecDeque::new();
    let mut elapsed = [0u64; N];

    for t in 0..acute.len() {
        let world = world_at(t, length, &acute, &stable);
        if t % 4 == 0 {
            train_burst = burst(&mut burst_rng);
            audit_burst = match noise {
                Noise::Shared => train_burst,
                Noise::Independent => burst(&mut holdout_burst_rng),
            };
        }
        let mut block = Block::new(world, &mut reading_rng);
        corrupt(&mut block.edit, train_burst);
        corrupt(&mut block.guard, train_burst);
        let mut holdout = world.draw(&mut holdout_rng, HOLDOUT, false);
        corrupt(&mut holdout, audit_burst);
        pending.push_back((block, holdout));
        let delivered = (pending.len() > delay).then(|| pending.pop_front().unwrap());
        let packet = delivered.as_ref().and_then(|(block, audit)| {
            let source = t - delay;
            (!(START..START + GAP).contains(&(source % CYCLE))).then_some((
                source,
                block.edit.as_slice(),
                block.guard.as_slice(),
                audit.as_slice(),
            ))
        });
        let frozen = test.mse(world, &anchor);
        let mut outcomes = [const { None }; N];
        for offset in 0..N {
            let j = (offset + t + seed) % N;
            let learner = &mut learners[j];
            let on = learner.forecast.serving.enabled;
            let mse = test.mse(world, learner.forecast.deployed(&anchor));
            let clock = Instant::now();
            let tick = learner.advance_with_holdout(
                &anchor,
                t,
                packet.map(|(s, e, g, _)| (s, e, g)),
                packet.map_or(&[], |(_, _, _, audit)| audit),
                backend,
            );
            elapsed[j] += clock.elapsed().as_nanos() as u64;
            // Evaluator-only, paired true loss on the sampled and application
            // environments. This scoring never provides feedback to a learner.
            let (bad_source, bad_next, next_audited) = if tick.partial == 2 {
                let source = packet.unwrap().0;
                let candidate = &learner.forecast.staging.active;
                let harmful = |i| {
                    let w = world_at(i, length, &acute, &stable);
                    test.mse(w, candidate) > test.mse(w, &anchor) + 0.0001
                };
                (
                    harmful(source),
                    t + 1 < acute.len() && harmful(t + 1),
                    t + 1 < acute.len(),
                )
            } else {
                (false, false, false)
            };
            outcomes[j] = Some((mse, on, tick, bad_source, bad_next, next_audited));
        }
        write!(
            steps,
            "{seed},{length},{delay},{noise:?},{t},{},{frozen:.10}",
            packet.is_some() as u8
        )?;
        for outcome in outcomes {
            let (mse, on, tick, bad_source, bad_next, next_audited) = outcome.unwrap();
            let d = tick.decision;
            write!(
                steps,
                ",{mse:.10},{},{},{},{},{},{},{},{},{},{},{},{}",
                on as u8,
                tick.train as u8,
                tick.partial,
                tick.probe_charged as u8,
                tick.renewal_granted as u8,
                tick.renewal_used as u8,
                bad_source as u8,
                bad_next as u8,
                next_audited as u8,
                d.written,
                d.restored as u8,
                d.saved as u8
            )?;
        }
        writeln!(steps)?;
    }
    write!(timing, "{seed},{length},{delay},{noise:?}")?;
    for ns in elapsed {
        write!(timing, ",{ns}")?;
    }
    writeln!(timing)
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    let seeds = if pilot { 28000..28008 } else { 29000..29032 };
    run_study(out, backend, METHODS, seeds)
}

pub fn run_persistence(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    let seeds = if pilot { 31000..31008 } else { 32000..32032 };
    run_study(out, backend, PERSISTENCE_METHODS, seeds)
}

fn run_study<const N: usize>(
    out: &Path,
    backend: &mut Backend,
    methods: [(&str, Controls); N],
    seeds: std::ops::Range<usize>,
) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = io::BufWriter::new(fs::File::create(out.join("timing.csv"))?);
    write!(steps, "seed,length,delay,noise,t,delivered,frozen")?;
    write!(timing, "seed,length,delay,noise")?;
    for (name, _) in methods {
        for field in [
            "mse",
            "on",
            "train",
            "probe",
            "charged",
            "grant",
            "use",
            "bad_source",
            "bad_next",
            "next_audited",
            "writes",
            "restored",
            "saved",
        ] {
            write!(steps, ",{name}_{field}")?;
        }
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, base, _) = setup(27999, Case::Stable);
    let block = Block::new(&base, &mut Rng(42));
    for (_, controls) in methods {
        let mut learner = Learner::with_controls(&anchor, Schedule::Rotate, controls);
        for t in 0..24 {
            learner.advance_with_holdout(
                &anchor,
                t + 3,
                Some((t, &block.edit, &block.guard)),
                &block.guard[..8],
                backend,
            );
        }
    }
    for length in [14, 20, 32] {
        for delay in [1, 3, 6] {
            for noise in [Noise::Independent, Noise::Shared] {
                for seed in seeds.clone() {
                    series(
                        seed,
                        (length, delay, noise),
                        methods,
                        backend,
                        &mut steps,
                        &mut timing,
                    )?;
                }
                eprintln!("Completed {length} {delay} {noise:?}");
            }
        }
    }
    steps.flush()?;
    timing.flush()
}
