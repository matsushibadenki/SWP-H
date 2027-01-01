//! E21. Compare training priorities when an ordered delivery queue catches up.
use super::expiry_run::worlds;
use super::gap_run::{Delay, Outage, CYCLE, OUTAGES};
use super::holdout_run::{stable_length, varied_start, BASELINE};
use super::long_run::{interfere, Test};
use super::renewal_run::{burst, corrupt};
use super::*;
use crate::adaptive::coverage::{BatchPriority, Controls, Learner, Resume, Schedule, MAX_BATCH};
use std::{collections::VecDeque, time::Instant};

const METHODS: [(&str, BatchPriority); 2] = [
    ("Oldest", BatchPriority::Oldest),
    ("Newest", BatchPriority::Newest),
];
const CONDITIONAL_METHODS: [(&str, BatchPriority); 6] = [
    ("Oldest", BatchPriority::Oldest),
    ("Newest", BatchPriority::Newest),
    ("Deadline", BatchPriority::Deadline),
    ("AgeGap", BatchPriority::AgeGap),
    ("Disagreement", BatchPriority::Disagreement),
    ("Conditional", BatchPriority::Conditional),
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

#[derive(Clone, Copy)]
struct Condition {
    outage: Outage,
    delay: Delay,
    sharing: Option<Sharing>,
}

impl Condition {
    fn capacity(self) -> usize {
        if self.sharing.is_some() {
            MAX_BATCH
        } else {
            2
        }
    }

    fn write_key(self, out: &mut impl Write, seed: usize) -> io::Result<()> {
        write!(out, "{seed},{},{:?}", self.outage.name, self.delay)?;
        if let Some(sharing) = self.sharing {
            write!(out, ",{sharing:?}")?;
        }
        Ok(())
    }
}

fn series<const N: usize>(
    seed: usize,
    condition: Condition,
    methods: [(&str, BatchPriority); N],
    backend: &mut Backend,
    steps: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let capacity = condition.capacity();
    let Condition {
        outage,
        delay,
        sharing,
    } = condition;
    let (anchor, base, _) = setup(seed, Case::Stable);
    let (acute, stable) = worlds(&base, seed);
    let test = Test::new(&anchor, &mut Rng(seed as u64 + 60_000_000));
    let mut readings = Rng(seed as u64 + 70_000_000);
    let mut noise = Rng(seed as u64 + 80_000_000);
    let mut event = None;
    let mut learners = methods.map(|_| Learner::with_controls(&anchor, Schedule::Rotate, CONTROLS));
    let mut pending = VecDeque::new();
    let mut delivery = Vec::with_capacity(capacity);
    let mut elapsed = [0u64; N];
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
        if let Some(sharing) = sharing {
            // Both conditions draw from the same marginal burst law.
            if matches!(sharing, Sharing::Independent) || t == 0 || (t + seed % 4).is_multiple_of(4)
            {
                event = burst(&mut noise);
            }
            corrupt(&mut block.edit, event);
            corrupt(&mut block.guard, event);
        } else {
            interfere(&mut block, &mut noise);
        }
        let gap = start + outage.offset;
        if !(gap..gap + outage.length).contains(&local) {
            pending.push_back((t + delay.requested(seed, t), t, block));
        }
        delivery.clear();
        while delivery.len() < capacity && pending.front().is_some_and(|(due, _, _)| *due <= t) {
            delivery.push(pending.pop_front().unwrap());
        }
        let frozen = test.mse(world, &anchor);
        let mut packet_slots: [(usize, &[Reading], &[Reading]); MAX_BATCH] =
            [(0, &[], &[]); MAX_BATCH];
        let packets = &mut packet_slots[..delivery.len()];
        for (packet, (_, source, block)) in packets.iter_mut().zip(&delivery) {
            *packet = (*source, &block.edit, &block.guard);
        }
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
        for i in 0..capacity {
            write!(steps, ",{}", packets.get(i).map_or(-1, |p| p.0 as isize))?;
        }
        for result in results {
            let (mse, on, tick) = result.unwrap();
            let d = tick.decision;
            write!(
                steps,
                ",{mse:.10},{},{},{},{},{},{}",
                on as u8,
                tick.trained_source.map_or(-1, |s| s as isize),
                d.written,
                d.restored as u8,
                d.saved as u8,
                tick.scanned,
            )?;
            if sharing.is_some() {
                write!(steps, ",{},{}", tick.choice as u8, tick.signals)?;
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
    let seeds = if pilot { 37000..37008 } else { 38000..38032 };
    run_study(out, backend, METHODS, seeds, &[None])
}

pub fn run_conditional(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    let seeds = if pilot { 39000..39008 } else { 40000..40032 };
    run_study(
        out,
        backend,
        CONDITIONAL_METHODS,
        seeds,
        &[Some(Sharing::Independent), Some(Sharing::Shared)],
    )
}

fn run_study<const N: usize>(
    out: &Path,
    backend: &mut Backend,
    methods: [(&str, BatchPriority); N],
    seeds: std::ops::Range<usize>,
    sharings: &[Option<Sharing>],
) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = io::BufWriter::new(fs::File::create(out.join("timing.csv"))?);
    write!(steps, "seed,outage,delay")?;
    write!(timing, "seed,outage,delay")?;
    let conditional = sharings[0].is_some();
    if conditional {
        write!(steps, ",sharing")?;
        write!(timing, ",sharing")?;
    }
    write!(steps, ",t,frozen,source0,source1")?;
    if conditional {
        write!(steps, ",source2")?;
    }
    for (name, _) in methods {
        for field in [
            "mse",
            "on",
            "trained_source",
            "writes",
            "restored",
            "saved",
            "scanned",
        ] {
            write!(steps, ",{name}_{field}")?;
        }
        if conditional {
            write!(steps, ",{name}_choice,{name}_signals")?;
        }
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, world, _) = setup(36999, Case::Stable);
    let block = Block::new(&world, &mut Rng(42));
    for (_, order) in methods {
        let mut learner = Learner::with_controls(&anchor, Schedule::Rotate, CONTROLS);
        for t in 0..24 {
            let packets = [
                (2 * t, block.edit.as_slice(), block.guard.as_slice()),
                (2 * t + 1, block.edit.as_slice(), block.guard.as_slice()),
            ];
            learner.advance_batch(&anchor, 2 * t + 4, &packets, order, backend);
        }
    }
    for outage in OUTAGES {
        for delay in [Delay::Fixed3, Delay::Variable] {
            for &sharing in sharings {
                let condition = Condition {
                    outage,
                    delay,
                    sharing,
                };
                for seed in seeds.clone() {
                    series(seed, condition, methods, backend, &mut steps, &mut timing)?;
                }
                eprintln!("Completed {} {delay:?} {sharing:?}", outage.name);
            }
        }
    }
    steps.flush()?;
    timing.flush()
}
