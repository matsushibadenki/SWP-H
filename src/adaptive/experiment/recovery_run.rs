//! E12 paired evaluation. All methods receive the same causal packet stream.
use super::lifetime_run::{timeline, transport, Stream};
use super::long_run::{interfere, Test};
use super::*;
use crate::adaptive::recovery::{Learner, Policy};
use std::{collections::VecDeque, time::Instant};

const METHODS: [(&str, Policy); 5] = [
    ("Always", Policy::Always),
    ("Periodic4", Policy::Periodic(4)),
    ("Periodic8", Policy::Periodic(8)),
    ("Adaptive", Policy::Adaptive),
    ("MonitorAll", Policy::MonitorAll),
];

fn series(
    seed: usize,
    stream: Stream,
    backend: &mut Backend,
    steps: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let (initial, base, _) = setup(seed, Case::Stable);
    let frames = timeline(&base, seed, stream);
    let arrivals = transport(seed, stream);
    let test = Test::new(&initial, &mut Rng(seed as u64 + 60_000_000));
    let mut readings = Rng(seed as u64 + 70_000_000);
    let mut noise = Rng(seed as u64 + 80_000_000);
    let mut learners = METHODS.map(|(_, policy)| Learner::new(&initial, policy));
    let mut pending = VecDeque::new();
    let mut times = [0u64; METHODS.len()];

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
        let frozen = test.mse(&frame.world, &initial);
        let mut results = [const { None }; METHODS.len()];
        for offset in 0..METHODS.len() {
            let index = (offset + seed + t) % METHODS.len();
            let learner = &mut learners[index];
            let enabled = learner.forecast.serving.enabled;
            let mse = test.mse(&frame.world, learner.forecast.deployed(&initial));
            let revision = learner.forecast.staging.active.revision;
            let timer = Instant::now();
            let tick = learner.advance(&initial, t, packet, backend);
            times[index] += timer.elapsed().as_nanos() as u64;
            assert!(tick.train || revision == learner.forecast.staging.active.revision);
            assert!(learner
                .forecast
                .staging
                .active
                .banks
                .iter()
                .zip(initial.banks.iter())
                .all(|(a, b)| a.offset == b.offset));
            results[index] = Some((enabled, mse, tick));
        }
        let source = arrivals[t].map(|s| s.to_string()).unwrap_or_default();
        write!(
            steps,
            "{seed},{stream:?},{t},{},{},{},{source},{frozen:.10}",
            u8::from(frame.fast),
            frame.start,
            frame.end
        )?;
        for result in results {
            let (enabled, mse, tick) = result.unwrap();
            let d = tick.decision;
            write!(
                steps,
                ",{mse:.10},{},{},{},{},{},{}",
                enabled as u8,
                tick.monitor as u8,
                tick.train as u8,
                d.written,
                d.restored as u8,
                d.saved as u8
            )?;
        }
        writeln!(steps)?;
    }
    write!(timing, "{seed},{stream:?}")?;
    for ns in times {
        write!(timing, ",{ns}")?;
    }
    writeln!(timing)
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let open = |name| fs::File::create(out.join(name)).map(io::BufWriter::new);
    let mut steps = open("steps.csv")?;
    let mut timing = open("timing.csv")?;
    write!(steps, "seed,stream,t,fast,start,end,source,frozen")?;
    write!(timing, "seed,stream")?;
    for (name, _) in METHODS {
        write!(timing, ",{name}_ns")?;
        for field in [
            "mse", "enabled", "monitor", "train", "writes", "restores", "saves",
        ] {
            write!(steps, ",{name}_{field}")?;
        }
    }
    writeln!(steps)?;
    writeln!(timing)?;
    let (model, world, _) = setup(17999, Case::Stable);
    let block = Block::new(&world, &mut Rng(42));
    for (_, policy) in METHODS {
        let mut learner = Learner::new(&model, policy);
        for t in 0..24 {
            learner.advance(&model, t, Some((t, &block.edit, &block.guard)), backend);
        }
    }
    let seeds = if pilot { 18000..18016 } else { 19000..19032 };
    for stream in [
        Stream::Fast,
        Stream::FastLag,
        Stream::Mixed,
        Stream::MixedLag,
        Stream::Jitter,
        Stream::Missing,
        Stream::Severe,
        Stream::Short,
    ] {
        for seed in seeds.clone() {
            series(seed, stream, backend, &mut steps, &mut timing)?;
        }
        eprintln!("Completed {stream:?}");
    }
    steps.flush()?;
    timing.flush()
}
