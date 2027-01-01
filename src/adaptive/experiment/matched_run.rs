//! E23. Same-bank comparisons when delayed observations arrive together.
use super::expiry_run::worlds;
use super::gap_run::{Delay, Outage, CYCLE, OUTAGES};
use super::holdout_run::{stable_length, varied_start, BASELINE};
use super::long_run::Test;
use super::renewal_run::{burst, corrupt};
use super::*;
use crate::adaptive::coverage::{BatchPriority, Controls, Learner, Resume, Schedule, MAX_BATCH};
use std::{collections::VecDeque, time::Instant};

const PRELUDE: usize = 8;
const METHODS: [(&str, BatchPriority); 4] = [
    ("Oldest", BatchPriority::Oldest),
    ("Conditional", BatchPriority::Conditional),
    ("CommonRates", BatchPriority::CommonRates),
    ("Common", BatchPriority::Common),
];
const RETENTION_METHODS: [(&str, BatchPriority); 5] = [
    ("Oldest", BatchPriority::Oldest),
    ("Conditional", BatchPriority::Conditional),
    ("Common", BatchPriority::Common),
    ("Retain", BatchPriority::Retain),
    ("Guard", BatchPriority::Guard),
];
const CONTROLS: Controls = Controls {
    resume: Resume::Source,
    ..BASELINE
};

#[derive(Clone, Copy, Debug)]
enum Sharing {
    Independent,
    Shared,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Transition {
    NoStep,
    Step,
}

#[derive(Clone, Copy)]
struct Condition {
    outage: Outage,
    delay: Delay,
    sharing: Sharing,
    transition: Transition,
}

impl Condition {
    fn requested(self, seed: usize, t: usize) -> usize {
        if matches!(self.delay, Delay::Fixed3) {
            return 3;
        }
        let cycle = t / CYCLE;
        let fall = varied_start(seed, cycle) - 1 + (seed + cycle) % 3;
        if (fall - 32..fall).contains(&(t % CYCLE)) {
            4 + (seed / 3 + cycle) % 3
        } else {
            1
        }
    }

    fn write_key(self, out: &mut impl Write, seed: usize) -> io::Result<()> {
        write!(
            out,
            "{seed},{},{:?},{:?},{:?}",
            self.outage.name, self.delay, self.sharing, self.transition
        )
    }
}

fn series<const N: usize>(
    seed: usize,
    condition: Condition,
    methods: [(&str, BatchPriority); N],
    record_retention: bool,
    backend: &mut Backend,
    steps: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let (anchor, base, _) = setup(seed, Case::Stable);
    let (acute, stable) = worlds(&base, seed);
    let mut change_rng = Rng(seed as u64 + 110_000_000);
    let precursor = stable.clone().map(|mut world| {
        world.change(Case::Shift, &change_rng.banks()[..24], &mut change_rng);
        world
    });
    let test = Test::new(&anchor, &mut Rng(seed as u64 + 60_000_000));
    let mut readings = Rng(seed as u64 + 70_000_000);
    let mut noise = Rng(seed as u64 + 80_000_000);
    let mut event = None;
    let mut learners = methods.map(|_| Learner::with_controls(&anchor, Schedule::Rotate, CONTROLS));
    let mut pending = VecDeque::new();
    let mut delivery = Vec::with_capacity(MAX_BATCH);
    let mut elapsed = [0u64; N];
    for (t, background) in acute.iter().enumerate() {
        let cycle = t / CYCLE;
        let start = varied_start(seed, cycle);
        let local = t % CYCLE;
        let world = if (start..start + stable_length(seed, cycle)).contains(&local) {
            &stable[cycle]
        } else if (start - PRELUDE..start).contains(&local) {
            if condition.transition == Transition::Step {
                &precursor[cycle]
            } else {
                &stable[cycle]
            }
        } else {
            background
        };
        let mut block = Block::new(world, &mut readings);
        if matches!(condition.sharing, Sharing::Independent)
            || t == 0
            || (t + seed % 4).is_multiple_of(4)
        {
            event = burst(&mut noise);
        }
        corrupt(&mut block.edit, event);
        corrupt(&mut block.guard, event);
        let gap = start + condition.outage.offset;
        if !(gap..gap + condition.outage.length).contains(&local) {
            pending.push_back((t + condition.requested(seed, t), t, block));
        }
        delivery.clear();
        while delivery.len() < MAX_BATCH && pending.front().is_some_and(|(due, _, _)| *due <= t) {
            delivery.push(pending.pop_front().unwrap());
        }
        let mut slots: [(usize, &[Reading], &[Reading]); MAX_BATCH] = [(0, &[], &[]); MAX_BATCH];
        let packets = &mut slots[..delivery.len()];
        for (packet, (_, source, data)) in packets.iter_mut().zip(&delivery) {
            *packet = (*source, &data.edit, &data.guard);
        }
        let frozen = test.mse(world, &anchor);
        let mut results = [const { None }; N];
        for offset in 0..N {
            let j = (offset + t + seed) % N;
            let learner = &mut learners[j];
            let on = learner.forecast.serving.enabled;
            let mse = if on {
                test.mse(world, learner.forecast.deployed(&anchor))
            } else {
                frozen
            };
            let clock = Instant::now();
            let tick = learner.advance_batch(&anchor, t, packets, methods[j].1, backend);
            elapsed[j] += clock.elapsed().as_nanos() as u64;
            results[j] = Some((mse, on, tick));
        }
        condition.write_key(steps, seed)?;
        write!(steps, ",{t},{frozen:.10}")?;
        for i in 0..MAX_BATCH {
            write!(steps, ",{}", packets.get(i).map_or(-1, |p| p.0 as isize))?;
        }
        for result in results {
            let (mse, on, tick) = result.unwrap();
            let d = tick.decision;
            write!(
                steps,
                ",{mse:.10},{},{},{},{},{},{},{},{},{}",
                on as u8,
                tick.trained_source.map_or(-1, |source| source as isize),
                d.written,
                d.restored as u8,
                d.saved as u8,
                tick.scanned,
                tick.oldest_eligible.map_or(-1, |source| source as isize),
                tick.signals,
                tick.shared_scans,
            )?;
            if record_retention {
                write!(
                    steps,
                    ",{},{}",
                    tick.candidate_next as u8, tick.older_after_next as u8
                )?;
            }
        }
        writeln!(steps)?;
    }
    condition.write_key(timing, seed)?;
    for ns in elapsed {
        write!(timing, ",{ns}")?;
    }
    writeln!(timing)
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    let seeds = if pilot { 41000..41008 } else { 42000..42032 };
    run_study(out, backend, METHODS, seeds, false)
}

pub fn run_retention(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    let seeds = if pilot { 43000..43008 } else { 44000..44032 };
    run_study(out, backend, RETENTION_METHODS, seeds, true)
}

fn run_study<const N: usize>(
    out: &Path,
    backend: &mut Backend,
    methods: [(&str, BatchPriority); N],
    seeds: std::ops::Range<usize>,
    record_retention: bool,
) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = io::BufWriter::new(fs::File::create(out.join("timing.csv"))?);
    write!(
        steps,
        "seed,outage,delay,sharing,transition,t,frozen,source0,source1,source2"
    )?;
    write!(timing, "seed,outage,delay,sharing,transition")?;
    for (name, _) in methods {
        for field in [
            "mse",
            "on",
            "trained_source",
            "writes",
            "restored",
            "saved",
            "scanned",
            "oldest",
            "signals",
            "shared_scans",
        ] {
            write!(steps, ",{name}_{field}")?;
        }
        if record_retention {
            write!(steps, ",{name}_candidate_next,{name}_older_after_next")?;
        }
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, world, _) = setup(40999, Case::Stable);
    let block = Block::new(&world, &mut Rng(42));
    for (_, order) in methods {
        let mut learner = Learner::with_controls(&anchor, Schedule::Rotate, CONTROLS);
        for i in 0..24 {
            let packets = std::array::from_fn::<_, MAX_BATCH, _>(|j| {
                (3 * i + j, block.edit.as_slice(), block.guard.as_slice())
            });
            learner.advance_batch(&anchor, 3 * i + 4, &packets, order, backend);
        }
    }
    for outage in OUTAGES {
        for delay in [Delay::Fixed3, Delay::Variable] {
            for sharing in [Sharing::Independent, Sharing::Shared] {
                for transition in [Transition::NoStep, Transition::Step] {
                    let condition = Condition {
                        outage,
                        delay,
                        sharing,
                        transition,
                    };
                    for seed in seeds.clone() {
                        series(
                            seed,
                            condition,
                            methods,
                            record_retention,
                            backend,
                            &mut steps,
                            &mut timing,
                        )?;
                    }
                }
            }
            eprintln!("Completed {} {delay:?}", outage.name);
        }
    }
    steps.flush()?;
    timing.flush()
}
