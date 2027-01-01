//! E21. Compare training priorities when an ordered delivery queue catches up.
use super::expiry_run::worlds;
use super::gap_run::{Delay, Outage, CYCLE, OUTAGES};
use super::holdout_run::{stable_length, varied_start, BASELINE};
use super::long_run::{interfere, Test};
use super::*;
use crate::adaptive::coverage::{BatchPriority, Controls, Learner, Resume, Schedule};
use std::{collections::VecDeque, time::Instant};

const CAPACITY: usize = 2;
const METHODS: [(&str, BatchPriority); 2] = [
    ("Oldest", BatchPriority::Oldest),
    ("Newest", BatchPriority::Newest),
];
const CONTROLS: Controls = Controls {
    resume: Resume::Source,
    ..BASELINE
};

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
    let mut learners = METHODS.map(|_| Learner::with_controls(&anchor, Schedule::Rotate, CONTROLS));
    let mut pending = VecDeque::new();
    let mut delivery = Vec::with_capacity(CAPACITY);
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
        delivery.clear();
        while delivery.len() < CAPACITY && pending.front().is_some_and(|(due, _, _)| *due <= t) {
            delivery.push(pending.pop_front().unwrap());
        }
        let frozen = test.mse(world, &anchor);
        let mut packet_slots: [(usize, &[Reading], &[Reading]); CAPACITY] =
            [(0, &[], &[]); CAPACITY];
        let packets = &mut packet_slots[..delivery.len()];
        for (packet, (_, source, block)) in packets.iter_mut().zip(&delivery) {
            *packet = (*source, &block.edit, &block.guard);
        }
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
            let tick = learner.advance_batch(&anchor, t, packets, METHODS[j].1, backend);
            elapsed[j] += clock.elapsed().as_nanos() as u64;
            results[j] = Some((mse, on, tick));
        }
        write!(steps, "{seed},{},{delay:?},{t},{frozen:.10}", outage.name)?;
        for i in 0..CAPACITY {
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
    write!(steps, "seed,outage,delay,t,frozen,source0,source1")?;
    write!(timing, "seed,outage,delay")?;
    for (name, _) in METHODS {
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
        write!(timing, ",{name}_ns")?;
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (anchor, world, _) = setup(36999, Case::Stable);
    let block = Block::new(&world, &mut Rng(42));
    for (_, order) in METHODS {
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
            for seed in if pilot { 37000..37008 } else { 38000..38032 } {
                series(seed, outage, delay, backend, &mut steps, &mut timing)?;
            }
            eprintln!("Completed {} {delay:?}", outage.name);
        }
    }
    steps.flush()?;
    timing.flush()
}
