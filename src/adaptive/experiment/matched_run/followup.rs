//! E26. Replay the same later deliveries after changing one training decision.
use super::*;
use crate::adaptive::coverage::BatchTick;
use crate::adaptive::switching::Action;

const ORDER: BatchPriority = BatchPriority::Retain;
const BRANCHES: [&str; 3] = ["oldest", "newest", "hold"];

struct Replay {
    alternate: Option<Learner>,
    hold: Learner,
    reference: usize,
}

#[derive(Clone, Copy)]
struct Trace {
    mse: f64,
    served: bool,
    source: Option<usize>,
    scanned: usize,
    action: Action,
    attempted: usize,
    written: usize,
    saved: bool,
    blocks: u8,
    forecast: Option<usize>,
    credit: usize,
}

impl Trace {
    fn new(mse: f64, served: bool, learner: &Learner, tick: &BatchTick, scanned: usize) -> Self {
        Self {
            mse,
            served,
            source: tick.trained_source,
            scanned,
            action: tick.decision.action,
            attempted: tick.decision.attempted,
            written: tick.decision.written,
            saved: tick.decision.saved,
            blocks: tick.deployment_blocks,
            forecast: learner.forecast.last.as_ref().map(|f| f.source),
            credit: learner.credit(),
        }
    }

    fn write(self, out: &mut impl Write) -> io::Result<()> {
        let action = match self.action {
            Action::Hold => 0,
            Action::Restore => 1,
            Action::Local => 2,
            Action::Regress => 3,
        };
        write!(
            out,
            ",{:.10},{},{},{},{action},{},{},{},{},{},{}",
            self.mse,
            u8::from(self.served),
            stamp(self.source),
            self.scanned,
            self.attempted,
            self.written,
            u8::from(self.saved),
            self.blocks,
            stamp(self.forecast),
            self.credit,
        )
    }
}

fn stamp(window: Option<usize>) -> isize {
    window.map_or(-1, |t| t as isize)
}

fn score(learner: &Learner, scene: &Scene, world: &World, frozen: f64) -> (f64, bool) {
    if learner.forecast.serving.enabled {
        (
            scene
                .test
                .mse(world, learner.forecast.deployed(&scene.anchor)),
            true,
        )
    } else {
        (frozen, false)
    }
}

fn series(
    seed: usize,
    condition: Condition,
    backend: &mut Backend,
    out: &mut Csv,
) -> io::Result<()> {
    let scene = Scene::new(seed);
    let anchor = &scene.anchor;
    let mut reference = Learner::with_controls(anchor, Schedule::Rotate, CONTROLS);
    let mut deliveries = Deliveries::new(seed);
    let mut replay: Option<Replay> = None;
    for t in 0..scene.acute.len() {
        let (cycle, local) = (t / CYCLE, t % CYCLE);
        if local == 0 {
            replay = None;
        }
        let onset = cycle * CYCLE + varied_start(seed, cycle);
        let end = onset + stable_length(seed, cycle);
        let world = scene.world(seed, condition, t);
        let frozen = scene.test.mse(world, anchor);
        deliveries.advance(world, seed, condition, t);
        let mut slots = [(0, &[][..], &[][..]); MAX_BATCH];
        let packets = deliveries.packets(&mut slots);
        let (mse, served) = score(&reference, &scene, world, frozen);
        let opportunity = replay.is_none()
            && onset <= t
            && t + 1 < end
            && (matches!(condition.delay, Delay::Fixed3) || packets.len() > 1);
        let (tick, fork) = if opportunity {
            reference.capture_batch(anchor, t, packets, ORDER, backend, Some(onset))
        } else {
            (
                reference.advance_batch(anchor, t, packets, ORDER, backend),
                None,
            )
        };
        let live = Trace::new(mse, served, &reference, &tick, tick.scanned);
        let mut traces = [live; BRANCHES.len()];
        let mut sources = [None; 2];
        if let Some(fork) = fork {
            let [old, new] = fork.sources();
            let chosen = tick.trained_source.unwrap();
            sources = [Some(old), Some(new)];
            let j = usize::from(old != new && chosen == new);
            let (alternative, (hold, hold_tick)) = fork.replay_reserved(t, chosen, backend);
            let alternate = alternative.map(|(learner, alt_tick)| {
                traces[1 - j] = Trace::new(mse, served, &learner, &alt_tick, tick.scanned);
                learner
            });
            traces[2] = Trace::new(mse, served, &hold, &hold_tick, tick.scanned);
            replay = Some(Replay {
                alternate,
                hold,
                reference: j,
            });
        } else if let Some(active) = &mut replay {
            for (branch, learner) in [
                (1 - active.reference, active.alternate.as_mut()),
                (2, Some(&mut active.hold)),
            ] {
                if let Some(learner) = learner {
                    let (mse, served) = score(learner, &scene, world, frozen);
                    let tick = learner.advance_batch(anchor, t, packets, ORDER, backend);
                    traces[branch] = Trace::new(mse, served, learner, &tick, tick.scanned);
                }
            }
        }
        condition.write_key(out, seed)?;
        write!(
            out,
            ",{t},{frozen:.10},{},{},{},{}",
            stamp(sources[0]),
            stamp(sources[1]),
            replay.as_ref().map_or(0, |active| active.reference),
            packets.len(),
        )?;
        for i in 0..MAX_BATCH {
            write!(out, ",{}", stamp(packets.get(i).map(|p| p.0)))?;
        }
        for trace in traces {
            trace.write(out)?;
        }
        writeln!(out)?;
    }
    Ok(())
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    let seeds = if pilot { 47000..47008 } else { 48000..48032 };
    fs::create_dir_all(out)?;
    let mut steps = io::BufWriter::new(fs::File::create(out.join("steps.csv"))?);
    write!(steps, "seed,outage,delay,sharing,transition,t,frozen,fork_old,fork_new,reference,arrivals,source0,source1,source2")?;
    for name in BRANCHES {
        for field in [
            "mse",
            "served",
            "trained",
            "scanned",
            "action",
            "attempted",
            "written",
            "saved",
            "blocks",
            "forecast",
            "credit",
        ] {
            write!(steps, ",{name}_{field}")?;
        }
    }
    writeln!(steps)?;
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
                        series(seed, condition, backend, &mut steps)?;
                    }
                }
            }
            eprintln!("Completed {} {delay:?}", outage.name);
        }
    }
    steps.flush()
}
