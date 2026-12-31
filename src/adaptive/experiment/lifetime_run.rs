//! E11. The transport simulator and all future scores are evaluator-only.
use super::long_run::{interfere, Test};
use super::switching_run::{Regime, Schedule};
use super::*;
use crate::adaptive::lifetime::{Deployment, Forecaster, Gate, H, MARGIN};
use crate::adaptive::switching::{Controller, Decision, Mode};
use std::time::Instant;

const WINDOWS: usize = 512;
const SEEDS: std::ops::Range<usize> = 17000..17032;
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Stream {
    Fast,
    FastLag,
    Mixed,
    MixedLag,
    Jitter,
    Missing,
    Severe,
    Short,
}

pub(super) struct Frame {
    pub(super) world: World,
    pub(super) fast: bool,
    pub(super) start: usize,
    pub(super) end: usize,
    regime: Regime,
}

pub(super) fn timeline(base: &World, seed: usize, stream: Stream) -> Vec<Frame> {
    let mut tasks = Schedule::new(base.clone(), Rng(seed as u64 + 10_000_000));
    let mut durations = Rng(seed as u64 + 20_000_000);
    let mut novelty = Rng(seed as u64 + 30_000_000);
    let mut frames = Vec::with_capacity(WINDOWS);
    let mut previous = Regime::Initial;
    let mut familiar = base.clone();
    familiar.change(Case::Shift, &novelty.banks()[..16], &mut novelty);
    for cycle in 0..4 {
        let end = (cycle + 1) * 128;
        let stable = if matches!(stream, Stream::Fast | Stream::FastLag) {
            end
        } else if stream == Stream::Short {
            end - 12 - durations.next() % 13
        } else {
            cycle * 128 + 48 + durations.next() % 33
        };
        while frames.len() < stable {
            let start = frames.len();
            let stop = (start + 2 + durations.next() % 4).min(stable);
            let (regime, target) = tasks.next(previous);
            previous = regime;
            for t in start..stop {
                let world = if regime == Regime::Ramp {
                    tasks.ramp(&target, (t - start + 1) as f64 / (stop - start) as f64)
                } else {
                    target.clone()
                };
                frames.push(Frame {
                    world,
                    fast: true,
                    start,
                    end: stop,
                    regime,
                });
            }
        }
        if stable < end {
            let (regime, world) = if cycle % 2 == 0 {
                (Regime::Broad, familiar.clone())
            } else {
                let mut w = base.clone();
                let n = 8 + novelty.next() % 17;
                w.change(Case::Shift, &novelty.banks()[..n], &mut novelty);
                (Regime::Novel, w)
            };
            frames.extend((stable..end).map(|_| Frame {
                world: world.clone(),
                fast: false,
                start: stable,
                end,
                regime,
            }));
            previous = regime;
        }
    }
    frames
}

fn in_blackout(stream: Stream, source: usize) -> bool {
    let cycle_offset = source % 128;
    match stream {
        Stream::Short => (105..117).contains(&cycle_offset),
        Stream::Missing | Stream::Severe => (55..67).contains(&cycle_offset),
        _ => false,
    }
}

pub(super) fn transport(seed: usize, stream: Stream) -> Vec<Option<usize>> {
    let mut lag = Rng(seed as u64 + 40_000_000);
    let mut loss = Rng(seed as u64 + 50_000_000);
    let mut arrivals = vec![None; WINDOWS];
    for s in 0..WINDOWS {
        let delay = match stream {
            Stream::Fast | Stream::Mixed => 0,
            Stream::FastLag | Stream::MixedLag => 3,
            Stream::Jitter | Stream::Missing | Stream::Short => lag.next() % 7,
            Stream::Severe => 4 + lag.next() % 7,
        };
        if matches!(stream, Stream::Missing | Stream::Severe | Stream::Short)
            && (loss.next().is_multiple_of(5) || in_blackout(stream, s))
        {
            continue;
        }
        // Later sources win ties, and we never process packets out of order.
        if s + delay < WINDOWS {
            arrivals[s + delay] = Some(s);
        }
    }
    let mut newest = None;
    for slot in &mut arrivals {
        if *slot > newest {
            newest = *slot;
        } else {
            *slot = None;
        }
    }
    arrivals
}

type Log = io::BufWriter<fs::File>;
struct Logs {
    steps: Log,
    predictions: Log,
    timing: Log,
}

fn curve(log: &mut Log, x: &[f64; H]) -> io::Result<()> {
    for v in x {
        write!(log, ",{v:.7}")?;
    }
    Ok(())
}

fn series(seed: usize, stream: Stream, backend: &mut Backend, logs: &mut Logs) -> io::Result<()> {
    let (initial, base, _) = setup(seed, Case::Stable);
    let frames = timeline(&base, seed, stream);
    let arrivals = transport(seed, stream);
    let test = Test::new(&initial, &mut Rng(seed as u64 + 60_000_000));
    let anchor: Vec<_> = frames
        .iter()
        .map(|f| test.mse(&f.world, &initial))
        .collect();
    let mut data = Rng(seed as u64 + 70_000_000);
    let mut noise = Rng(seed as u64 + 80_000_000);
    let mut blocks = std::collections::VecDeque::new();
    let mut predictor = Forecaster::new(&initial);
    let mut references =
        [Mode::RegressionOnly, Mode::Switch].map(|mode| Controller::new(&initial, mode));
    let mut comparisons =
        [Gate::Duration, Gate::NoExpiry, Gate::Latched].map(|mode| (mode, Deployment::default()));
    let mut totals = [0u64; 3];
    for (t, frame) in frames.iter().enumerate() {
        let mut block = Block::new(&frame.world, &mut data);
        interfere(&mut block, &mut noise);
        blocks.push_back((t, block));
        while blocks.front().is_some_and(|(s, _)| t - s > 10) {
            blocks.pop_front();
        }
        let delivered = arrivals[t].map(|s| {
            let b = &blocks.iter().find(|(origin, _)| *origin == s).unwrap().1;
            (s, b.edit.as_slice(), b.guard.as_slice())
        });
        let frozen = anchor[t];
        let candidate = test.mse(&frame.world, &predictor.staging.active);
        let baseline = references
            .each_ref()
            .map(|r| test.mse(&frame.world, &r.active));
        let enabled = std::ptr::eq(predictor.deployed(&initial), &predictor.staging.active);
        let [duration, no_expiry, latched] = comparisons.each_ref().map(|(_, d)| d.enabled as u8);
        let mut decisions: [Decision; 3] = std::array::from_fn(|_| Decision::default());
        for offset in 0..3 {
            let j = (offset + t + seed) % 3;
            let timer = Instant::now();
            if j == 0 {
                decisions[j] = predictor.advance(t, delivered, backend);
            } else if let Some((s, edit, guard)) = delivered {
                decisions[j] = references[j - 1].step(backend, t - s, edit, guard);
            }
            totals[j] += timer.elapsed().as_nanos() as u64;
        }
        for (mode, d) in &mut comparisons {
            d.advance(*mode, t, predictor.last.as_ref(), delivered.is_some());
        }
        let src = arrivals[t].map(|v| v.to_string()).unwrap_or_default();
        write!(logs.steps,"{seed},{stream:?},{t},{},{:?},{},{},{src},{frozen:.10},{candidate:.10},{:.10},{:.10},{},{duration},{no_expiry},{latched}",
            frame.fast as u8,frame.regime,frame.start,frame.end,baseline[0],baseline[1],enabled as u8)?;
        for d in &decisions {
            write!(
                logs.steps,
                ",{},{},{},{},{}",
                d.written, d.restored as u8, d.saved as u8, d.stale as u8, d.energy_sum
            )?;
        }
        writeln!(logs.steps)?;
        if let Some(s) = arrivals[t] {
            // Freeze this candidate in the evaluator only. Never feed its true
            // lifetime or the scheduled segment boundary back to the estimator.
            if s + H < WINDOWS {
                let f = predictor.last.as_ref().unwrap();
                let model = &predictor.staging.active;
                let useful = |i: usize| anchor[i] - test.mse(&frames[i].world, model) > MARGIN;
                let life = if useful(s) {
                    (1..=H).take_while(|h| useful(s + h)).count()
                } else {
                    0
                };
                let remaining = (frames[s].end - 1 - s).min(H);
                writeln_prediction(&mut logs.predictions, seed, stream, t, f, remaining, life)?;
            }
        }
    }
    writeln!(
        logs.timing,
        "{seed},{stream:?},{},{},{}",
        totals[0], totals[1], totals[2]
    )
}

fn writeln_prediction(
    log: &mut Log,
    seed: usize,
    stream: Stream,
    t: usize,
    f: &crate::adaptive::lifetime::Forecast,
    remaining: usize,
    life: usize,
) -> io::Result<()> {
    write!(
        log,
        "{seed},{stream:?},{t},{},{},{},{},{remaining},{life}",
        f.source, f.run, f.events, f.current as u8
    )?;
    curve(log, &f.environment)?;
    curve(log, &f.validity)?;
    writeln!(log)
}

pub fn run(out: &Path, backend: &mut Backend) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let open = |file| fs::File::create(out.join(file)).map(Log::new);
    let mut logs = Logs {
        steps: open("steps.csv")?,
        predictions: open("predictions.csv")?,
        timing: open("timing.csv")?,
    };
    write!(logs.steps,"seed,stream,t,fast,regime,start,end,source,frozen,candidate,e10_three,e10_four,enabled,duration,no_expiry,latched")?;
    for name in ["stage", "three", "four"] {
        write!(
            logs.steps,
            ",{name}_writes,{name}_restored,{name}_saved,{name}_stale,{name}_energy"
        )?;
    }
    writeln!(logs.steps)?;
    write!(
        logs.predictions,
        "seed,stream,t,source,run,events,current,remaining,life"
    )?;
    for name in ["same", "valid"] {
        for i in 1..=H {
            write!(logs.predictions, ",{name}_{i}")?;
        }
    }
    writeln!(logs.predictions)?;
    writeln!(
        logs.timing,
        "seed,stream,predict_ns,e10_three_ns,e10_four_ns"
    )?;
    let (model, world, _) = setup(15999, Case::Stable);
    let warm = Block::new(&world, &mut Rng(42));
    let mut predictor = Forecaster::new(&model);
    for t in 0..8 {
        predictor.advance(t, Some((t, &warm.edit, &warm.guard)), backend);
    }
    for stream in [
        Stream::Fast,
        Stream::FastLag,
        Stream::Mixed,
        Stream::MixedLag,
        Stream::Jitter,
        Stream::Missing,
        Stream::Severe,
    ] {
        for seed in SEEDS {
            series(seed, stream, backend, &mut logs)?;
        }
        eprintln!("Completed {stream:?}");
    }
    logs.steps.flush()?;
    logs.predictions.flush()?;
    logs.timing.flush()
}

#[test]
fn packets_are_causal_and_missing_sources_stay_missing() {
    for stream in [
        Stream::Jitter,
        Stream::Missing,
        Stream::Severe,
        Stream::Short,
    ] {
        let arrivals = transport(123, stream);
        let mut previous = None;
        for (t, entry) in arrivals.into_iter().enumerate() {
            if let Some(s) = entry {
                assert!(s <= t && Some(s) > previous);
                assert!(!in_blackout(stream, s));
                previous = entry;
            }
        }
    }
}

#[test]
fn hold_serves_anchor_while_candidate_changes() {
    let (model, _, _) = setup(42, Case::Stable);
    let mut learner = Forecaster::new(&model);
    learner.staging.active.revision += 1;
    assert_eq!(learner.deployed(&model), &model);
    learner.serving.enabled = true;
    assert_eq!(learner.deployed(&model).revision, model.revision + 1);
}
