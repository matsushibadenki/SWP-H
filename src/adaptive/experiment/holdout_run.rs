//! Paired studies of how to use observations that arrive after a gap.
use super::expiry_run::worlds;
use super::long_run::{interfere, Test};
use super::*;
use crate::adaptive::coverage::{
    Controls, Expiry, Learner, PartialCheck, ProbeTiming, Resume, Schedule,
};
use std::{collections::VecDeque, time::Instant};

const CYCLE: usize = 128;
const START: usize = 96;
const HOLDOUT: usize = 8;
pub(super) const BASELINE: Controls = Controls {
    expiry: Expiry::Both,
    persistence: false,
    validation: false,
    partial: PartialCheck::Off,
    probe_timing: ProbeTiming::LegacyNext,
    resume: Resume::Normal,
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
const RESUME_METHODS: [(&str, Controls); 3] = [
    ("Baseline", BASELINE),
    (
        "Regress",
        Controls {
            resume: Resume::Regress,
            ..BASELINE
        },
    ),
    (
        "Verify",
        Controls {
            resume: Resume::Verify,
            ..BASELINE
        },
    ),
];

struct Study<const N: usize> {
    methods: [(&'static str, Controls); N],
    seeds: std::ops::Range<usize>,
    record_resume: bool,
}

impl<const N: usize> Study<N> {
    fn start(&self, seed: usize, cycle: usize) -> usize {
        if self.record_resume {
            // Vary the credit phase at which each outage begins.
            varied_start(seed, cycle)
        } else {
            START
        }
    }
}

pub(super) fn varied_start(seed: usize, cycle: usize) -> usize {
    START - 3 + (seed + cycle) % 7
}

pub(super) fn stable_length(seed: usize, cycle: usize) -> usize {
    // Swap the order across paired seeds. Each trace contains two short and
    // two longer spells, and all methods see the same order.
    if (seed + cycle).is_multiple_of(2) {
        16
    } else {
        28
    }
}

fn series<const N: usize>(
    seed: usize,
    gap: usize,
    delay: usize,
    study: &Study<N>,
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
    let mut learners = study
        .methods
        .map(|(_, controls)| Learner::with_controls(&anchor, Schedule::Rotate, controls));
    let mut pending = VecDeque::new();
    let mut elapsed = [0u64; N];
    for (t, background) in acute.iter().enumerate() {
        let length = stable_length(seed, t / CYCLE);
        let start = study.start(seed, t / CYCLE);
        let stable_now = (start..start + length).contains(&(t % CYCLE));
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
            let start = study.start(seed, source / CYCLE);
            (!(start..start + gap).contains(&(source % CYCLE))).then_some((
                source,
                block.edit.as_slice(),
                block.guard.as_slice(),
                audit.as_slice(),
            ))
        });
        let mut results = [const { None }; N];
        for offset in 0..N {
            let j = (offset + t + seed) % N;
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
            if study.record_resume {
                write!(
                    steps,
                    ",{},{}",
                    tick.resume_train as u8, tick.resume_compare as u8
                )?;
            }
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
    let seeds = if pilot { 26000..26012 } else { 27000..27032 };
    run_study(
        out,
        backend,
        Study {
            methods: METHODS,
            seeds,
            record_resume: false,
        },
    )
}

pub fn run_resume(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    let seeds = if pilot { 33000..33008 } else { 34000..34032 };
    run_study(
        out,
        backend,
        Study {
            methods: RESUME_METHODS,
            seeds,
            record_resume: true,
        },
    )
}

fn run_study<const N: usize>(out: &Path, backend: &mut Backend, study: Study<N>) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = io::BufWriter::new(fs::File::create(out.join("timing.csv"))?);
    write!(steps, "seed,gap,delay,t,length,stable,delivered,frozen")?;
    write!(timing, "seed,gap,delay")?;
    for (name, _) in study.methods {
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
        if study.record_resume {
            write!(steps, ",{name}_resume_train,{name}_resume_compare")?;
        }
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, base, _) = setup(25999, Case::Stable);
    let block = Block::new(&base, &mut Rng(42));
    let holdout = base.draw(&mut Rng(43), HOLDOUT, false);
    for (_, controls) in study.methods {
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
            for seed in study.seeds.clone() {
                series(seed, gap, delay, &study, backend, &mut steps, &mut timing)?;
            }
            eprintln!("Completed {gap} {delay}");
        }
    }
    steps.flush()?;
    timing.flush()
}
