//! E10. Only the evaluator has the time table, clean targets or test probes.
use super::long_run::{interfere, Test};
use super::*;
use crate::adaptive::continual::{Learner, Method};
use crate::adaptive::switching::{Action, Controller, Decision, Mode};
use std::{collections::VecDeque, time::Instant};

const WINDOWS: usize = 256;
const SEEDS: std::ops::Range<usize> = 15000..15032;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Stream {
    Clean,
    Noise,
    Lagged,
    Mixed,
    Fast,
    FastLag,
}
impl Stream {
    fn lag(self) -> usize {
        if matches!(self, Self::Lagged | Self::Mixed | Self::FastLag) {
            3
        } else {
            0
        }
    }
    fn duration(self, rng: &mut Rng) -> usize {
        match self {
            Self::Mixed => 1 + rng.next() % 32,
            Self::Fast | Self::FastLag => 2 + rng.next() % 4,
            _ => 14 + rng.next() % 19,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Regime {
    Initial,
    Single,
    Small,
    Broad,
    Reverse,
    Ramp,
    Protected,
    Novel,
    Shared,
}

pub(super) struct Schedule {
    base: World,
    single: World,
    small: World,
    broad: World,
    reverse: World,
    protected: World,
    rng: Rng,
    order: Vec<Regime>,
}
impl Schedule {
    pub(super) fn new(base: World, mut rng: Rng) -> Self {
        let ids = rng.banks();
        let mut make = |case, banks: &[usize]| {
            let mut world = base.clone();
            world.change(case, banks, &mut rng);
            world
        };
        let single = make(Case::Shift, &ids[..1]);
        let small = make(Case::Shift, &ids[..4]);
        let protected = make(Case::Protected, &ids[..8]);
        let mut broad = make(Case::Shift, &ids[..24]);
        broad.change(Case::Shift, &ids[..24], &mut rng);
        let mut reverse = base.clone();
        for &b in &ids[..4] {
            for (v, x) in reverse.0[b]
                .slope
                .iter_mut()
                .flatten()
                .zip(small.0[b].slope.iter().flatten())
            {
                *v = 2. * *v - x;
            }
        }
        Self {
            base,
            single,
            small,
            broad,
            reverse,
            protected,
            rng,
            order: vec![Regime::Initial],
        }
    }

    pub(super) fn next(&mut self, previous: Regime) -> (Regime, World) {
        use Regime::*;
        if self.order.is_empty() {
            self.order = vec![
                Initial, Single, Small, Broad, Reverse, Ramp, Protected, Novel, Shared, Small,
                Broad,
            ];
            for i in 0..self.order.len() {
                let j = i + self.rng.next() % (self.order.len() - i);
                self.order.swap(i, j);
            }
        }
        let pos = self.order.iter().rposition(|&r| r != previous).unwrap_or(0);
        let regime = self.order.remove(pos);
        let world = match regime {
            Initial => self.base.clone(),
            Single => self.single.clone(),
            Small => self.small.clone(),
            Broad | Ramp => self.broad.clone(),
            Reverse => self.reverse.clone(),
            Protected => self.protected.clone(),
            Shared => {
                let mut w = self.base.clone();
                for &b in &self.rng.banks()[..8] {
                    let delta = self.rng.vector(0.65);
                    for row in &mut w.0[b].slope {
                        for (x, d) in row.iter_mut().zip(delta) {
                            *x += d;
                        }
                    }
                }
                w
            }
            Novel => {
                let mut w = self.base.clone();
                let n = 1 + self.rng.next() % 32;
                w.change(Case::Shift, &self.rng.banks()[..n], &mut self.rng);
                w
            }
        };
        (regime, world)
    }

    pub(super) fn ramp(&self, target: &World, f: f64) -> World {
        let mut w = self.base.clone();
        for (b, t) in w.0.iter_mut().zip(&target.0) {
            for (v, x) in b.slope.iter_mut().flatten().zip(t.slope.iter().flatten()) {
                *v += f * (x - *v);
            }
        }
        w
    }
}

enum Policy {
    Adaptive(Box<Controller>),
    Fixed(Method, Box<Learner>),
}

impl Policy {
    fn active(&self) -> &Model {
        match self {
            Self::Adaptive(c) => &c.active,
            Self::Fixed(_, m) => &m.active,
        }
    }
    fn slots(&self) -> usize {
        match self {
            Self::Adaptive(c) => c.slots(),
            Self::Fixed(_, m) => m.slots(),
        }
    }
    fn step(&mut self, backend: &mut Backend, age: usize, b: &Block) -> Decision {
        match self {
            Self::Adaptive(c) => c.step(backend, age, &b.edit, &b.guard),
            Self::Fixed(method, m) => {
                let last = m.last_saved();
                let mut d = Decision::default();
                match method {
                    Method::Simple => {
                        let plan = m.plan(backend, &b.monitor, &b.edit, b.random);
                        d.restored = plan.restored;
                        let (pass, gain) = m.apply(&plan, &b.guard).unwrap();
                        d.action = Action::Local;
                        d.attempted = 1;
                        if pass {
                            d.written = 1;
                            d.guard_gain = gain / BANKS as f64;
                        }
                    }
                    Method::RecallRegression | Method::Regression => {
                        d.restored = *method == Method::RecallRegression
                            && m.recall_for_regression(&b.monitor);
                        m.regress(&b.edit, &b.guard);
                        d.action = Action::Regress;
                        d.attempted = BANKS;
                        d.written = BANKS;
                    }
                    Method::Frozen => (),
                    _ => unreachable!(),
                }
                d.saved = last != m.last_saved();
                d
            }
        }
    }
}

fn policies(model: &Model) -> [(&'static str, Policy); 14] {
    let new = |mode| Policy::Adaptive(Box::new(Controller::new(model, mode)));
    let fixed = |m| Policy::Fixed(m, Box::new(Learner::new(model, m)));
    [
        ("Switch", new(Mode::Switch)),
        ("Immediate", new(Mode::Immediate)),
        ("FixedWait", new(Mode::FixedWait)),
        ("NoRate", new(Mode::NoRate)),
        ("NoRecall", new(Mode::NoRecall)),
        ("LocalOnly", new(Mode::LocalOnly)),
        ("RegressionOnly", new(Mode::RegressionOnly)),
        ("Cap1", new(Mode::Cap(1))),
        ("Cap4", new(Mode::Cap(4))),
        ("Cap16", new(Mode::Cap(16))),
        ("Simple", fixed(Method::Simple)),
        ("RecallRegression", fixed(Method::RecallRegression)),
        ("Regression", fixed(Method::Regression)),
        ("Frozen", fixed(Method::Frozen)),
    ]
}

type Log = io::BufWriter<fs::File>;
fn series(
    seed: usize,
    stream: Stream,
    backend: &mut Backend,
    trace: &mut Log,
    timing: &mut Log,
) -> io::Result<()> {
    let (model, base, _) = setup(seed, Case::Stable);
    let mut schedule = Schedule::new(base.clone(), Rng(seed as u64 + 10_000_000));
    let mut durations = Rng(seed as u64 + 20_000_000);
    let mut data = Rng(seed as u64 + 30_000_000);
    let mut noise = Rng(seed as u64 + 40_000_000);
    let test = Test::new(&model, &mut Rng(seed as u64 + 50_000_000));
    let mut learners = policies(&model);
    let mut samples = vec![Vec::<u64>::new(); learners.len()];
    let mut pending = VecDeque::new();
    let mut regime = Regime::Initial;
    let mut target = base;
    let (mut start, mut span) = (0, 0);
    for t in 0..WINDOWS {
        if t == start + span {
            (regime, target) = schedule.next(regime);
            start = t;
            span = stream.duration(&mut durations);
        }
        let ramp;
        let world = if regime == Regime::Ramp {
            ramp = schedule.ramp(&target, (t - start + 1) as f64 / span as f64);
            &ramp
        } else {
            &target
        };
        let mut block = Block::new(world, &mut data);
        if stream != Stream::Clean {
            interfere(&mut block, &mut noise);
        }
        pending.push_back((t, block));
        let delivered = if pending.len() > stream.lag() {
            pending.pop_front()
        } else {
            None
        };
        // Rotate timing order to distribute first-use and scheduling effects.
        for index in 0..learners.len() {
            let j = (index + seed + t) % learners.len();
            let (name, learner) = &mut learners[j];
            let before = test.mse(world, learner.active());
            let (source, d) = if let Some((origin, b)) = &delivered {
                let timer = Instant::now();
                let d = learner.step(backend, t - origin, b);
                samples[j].push(timer.elapsed().as_nanos() as u64);
                (origin.to_string(), d)
            } else {
                (String::new(), Decision::default())
            };
            let gain = if d.written > 0 || d.restored {
                before - test.mse(world, learner.active())
            } else {
                0.
            };
            assert!(learner
                .active()
                .banks
                .iter()
                .zip(&model.banks)
                .all(|(a, b)| a.offset == b.offset));
            writeln!(trace,"{seed},{stream:?},{name},{t},{regime:?},{start},{span},{source},{before:.10},{:?},{},{},{},{},{},{},{},{},{:.12},{gain:.12},{},{},{}",
                d.action,d.changed,d.persistent,d.longest,d.attempted,d.written,d.restored as u8,d.saved as u8,learner.slots(),d.guard_gain,d.energy_sum,d.events,d.stale as u8)?;
        }
    }
    for ((name, _), mut ns) in learners.into_iter().zip(samples) {
        ns.sort_unstable();
        let n = ns.len();
        writeln!(
            timing,
            "{seed},{stream:?},{name},{n},{},{},{}",
            ns.iter().sum::<u64>(),
            ns[n / 2],
            ns[n * 95 / 100]
        )?;
    }
    Ok(())
}

pub fn run(out: &Path, backend: &mut Backend) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut trace = Log::new(fs::File::create(out.join("steps.csv"))?);
    let mut timing = Log::new(fs::File::create(out.join("timing.csv"))?);
    writeln!(trace,"seed,stream,method,t,regime,start,span,source,mse,action,changed,persistent,longest,attempted,written,restored,saved,slots,guard_gain,live_gain,energy_sum,events,stale")?;
    writeln!(timing, "seed,stream,method,n,total_ns,median_ns,p95_ns")?;
    let (model, world, _) = setup(13999, Case::Stable);
    let block = Block::new(&world, &mut Rng(42));
    for (_, mut learner) in policies(&model) {
        for _ in 0..4 {
            learner.step(backend, 0, &block);
        }
    }
    for stream in [
        Stream::Clean,
        Stream::Noise,
        Stream::Lagged,
        Stream::Mixed,
        Stream::Fast,
        Stream::FastLag,
    ] {
        for seed in SEEDS {
            series(seed, stream, backend, &mut trace, &mut timing)?;
        }
        eprintln!("Completed {stream:?}");
    }
    trace.flush()?;
    timing.flush()
}
