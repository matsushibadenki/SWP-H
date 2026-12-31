//! E16. Compare verification timing with disjoint, identically drawn rows.
use super::expiry_run::worlds;
use super::long_run::{interfere, Test};
use super::*;
use crate::adaptive::coverage::{Controls, Expiry, Learner, PartialCheck, ProbeTiming, Schedule};
use std::{collections::VecDeque, time::Instant};

const CYCLE: usize = 128;
const START: usize = 96;
const HOLDOUT: usize = 8;
const BASELINE: Controls = Controls {
    expiry: Expiry::Both,
    persistence: false,
    validation: false,
    partial: PartialCheck::Off,
    probe_timing: ProbeTiming::LegacyNext,
};
const METHODS: [(&str, Controls); 5] = [
    ("Baseline", BASELINE),
    (
        "Same",
        Controls {
            partial: PartialCheck::Suspicious,
            probe_timing: ProbeTiming::SameDelivery,
            ..BASELINE
        },
    ),
    (
        "Next",
        Controls {
            partial: PartialCheck::Suspicious,
            probe_timing: ProbeTiming::NextDelivery,
            ..BASELINE
        },
    ),
    (
        "SameAll",
        Controls {
            partial: PartialCheck::AfterGap,
            probe_timing: ProbeTiming::SameDelivery,
            ..BASELINE
        },
    ),
    (
        "NextAll",
        Controls {
            partial: PartialCheck::AfterGap,
            probe_timing: ProbeTiming::NextDelivery,
            ..BASELINE
        },
    ),
];

fn stable_length(seed: usize, cycle: usize) -> usize {
    // Swap the order across paired seeds. Each trace contains two short and
    // two longer spells, and all methods see the same order.
    if (seed + cycle).is_multiple_of(2) {
        16
    } else {
        28
    }
}

fn series(
    seed: usize,
    gap: usize,
    delay: usize,
    backend: &mut Backend,
    steps: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let (anchor, base, _) = setup(seed, Case::Stable);
    let (acute, stable) = worlds(&base, seed);
    let test = Test::new(&anchor, &mut Rng(seed as u64 + 60_000_000));
    let mut readings = Rng(seed as u64 + 70_000_000);
    let mut noise = Rng(seed as u64 + 80_000_000);
    let mut audit_readings = Rng(seed as u64 + 90_000_000);
    let mut learners =
        METHODS.map(|(_, controls)| Learner::with_controls(&anchor, Schedule::Rotate, controls));
    let mut pending = VecDeque::new();
    let mut elapsed = [0u64; METHODS.len()];
    for (t, background) in acute.iter().enumerate() {
        let length = stable_length(seed, t / CYCLE);
        let stable_now = (START..START + length).contains(&(t % CYCLE));
        let world = if stable_now {
            &stable[t / CYCLE]
        } else {
            background
        };
        let mut block = Block::new(world, &mut readings);
        interfere(&mut block, &mut noise);
        // Probe observations have the same ordinary sensor noise as edit and
        // guard observations, with a separate RNG and no shared interference.
        let holdout = world.draw(&mut audit_readings, HOLDOUT, false);
        pending.push_back((block, holdout));
        let delivered = (pending.len() > delay).then(|| pending.pop_front().unwrap());
        let packet = delivered.as_ref().and_then(|(block, audit)| {
            let source = t - delay;
            (!(START..START + gap).contains(&(source % CYCLE))).then_some((
                source,
                block.edit.as_slice(),
                block.guard.as_slice(),
                audit.as_slice(),
            ))
        });
        let mut results = [const { None }; METHODS.len()];
        for offset in 0..METHODS.len() {
            let j = (offset + t + seed) % METHODS.len();
            let forecaster = &learners[j].forecast;
            let on = forecaster.serving.enabled;
            let mse = test.mse(world, forecaster.deployed(&anchor));
            let clock = Instant::now();
            let tick = learners[j].advance_with_holdout(
                &anchor,
                t,
                packet.map(|(s, edit, guard, _)| (s, edit, guard)),
                packet.map_or(&[], |(_, _, _, audit)| audit),
                backend,
            );
            elapsed[j] += clock.elapsed().as_nanos() as u64;
            results[j] = Some((mse, on, tick));
        }
        write!(
            steps,
            "{seed},{gap},{delay},{t},{length},{},{},{:.10}",
            stable_now as u8,
            packet.is_some() as u8,
            test.mse(world, &anchor)
        )?;
        for result in results {
            let (mse, on, tick) = result.unwrap();
            let d = tick.decision;
            write!(
                steps,
                ",{mse:.10},{},{},{},{},{},{},{},{},{},{}",
                on as u8,
                tick.train as u8,
                tick.partial,
                tick.probe_reserved as u8,
                tick.probe_charged as u8,
                tick.same_delivery as u8,
                d.written,
                d.restored as u8,
                d.saved as u8,
                tick.observation.scanned.count_ones()
            )?;
        }
        writeln!(steps)?;
    }
    write!(timing, "{seed},{gap},{delay}")?;
    for ns in elapsed {
        write!(timing, ",{ns}")?;
    }
    writeln!(timing)
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = io::BufWriter::new(fs::File::create(out.join("timing.csv"))?);
    write!(steps, "seed,gap,delay,t,length,stable,delivered,frozen")?;
    write!(timing, "seed,gap,delay")?;
    for (name, _) in METHODS {
        for field in [
            "mse",
            "enabled",
            "train",
            "probe",
            "reserved",
            "charged",
            "same_delivery",
            "writes",
            "restored",
            "saved",
            "scanned",
        ] {
            write!(steps, ",{name}_{field}")?;
        }
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, base, _) = setup(25999, Case::Stable);
    let block = Block::new(&base, &mut Rng(42));
    let holdout = base.draw(&mut Rng(43), HOLDOUT, false);
    for (_, controls) in METHODS {
        let mut learner = Learner::with_controls(&anchor, Schedule::Rotate, controls);
        for t in 0..24 {
            learner.advance_with_holdout(
                &anchor,
                t + 3,
                Some((t, &block.edit, &block.guard)),
                &holdout,
                backend,
            );
        }
    }
    for gap in [0, 4, 8, 12] {
        for delay in [1, 3, 6] {
            for seed in if pilot { 26000..26012 } else { 27000..27032 } {
                series(seed, gap, delay, backend, &mut steps, &mut timing)?;
            }
            eprintln!("Completed {gap} {delay}");
        }
    }
    steps.flush()?;
    timing.flush()
}
