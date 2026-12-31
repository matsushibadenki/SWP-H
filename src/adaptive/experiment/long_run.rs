//! E9 evaluator. The simulator, change schedule and scoring probes are confined here.
use super::*;
use crate::adaptive::continual::{Deployment, Learner, Method, POOL};
use std::collections::VecDeque;

const FIRST_SEED: usize = 13000;
const SEED_COUNT: usize = 32;
const STEPS: usize = 256;
const METHODS: [Method; 12] = [
    Method::Integrated,
    Method::NoMemory,
    Method::First,
    Method::Residual,
    Method::Random,
    Method::Analytic,
    Method::Clipped,
    Method::Simple,
    Method::Flat,
    Method::Regression,
    Method::RecallRegression,
    Method::Frozen,
];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Stream {
    Clean,
    LagOnly,
    NoiseOnly,
    Delayed,
    RapidImmediate,
    Rapid,
}
impl Stream {
    fn period(self) -> usize {
        if matches!(self, Self::Rapid | Self::RapidImmediate) {
            4
        } else {
            32
        }
    }
    fn lag(self) -> usize {
        if matches!(self, Self::LagOnly | Self::Delayed | Self::Rapid) {
            3
        } else {
            0
        }
    }
}

struct Environments {
    base: World,
    positive: World,
    reversed: World,
    dense: World,
    protected: World,
}
impl Environments {
    fn new(base: World, rng: &mut Rng) -> Self {
        let ids = rng.banks();
        let mut positive = base.clone();
        positive.change(Case::Shift, &ids[..8], rng);
        let mut reversed = base.clone();
        for &i in &ids[..8] {
            for (a, b) in reversed.0[i]
                .slope
                .iter_mut()
                .flatten()
                .zip(positive.0[i].slope.iter().flatten())
            {
                *a = 2. * *a - b;
            }
        }
        let mut dense = base.clone();
        for _ in 0..2 {
            dense.change(Case::Shift, &ids[..24], rng);
        }
        let mut protected = base.clone();
        protected.change(Case::Protected, &ids[..8], rng);
        Self {
            base,
            positive,
            reversed,
            dense,
            protected,
        }
    }
    fn current(&self, phase: usize, fraction: f64) -> World {
        match phase {
            0 | 3 => self.base.clone(),
            1 | 4 => self.positive.clone(),
            2 | 7 => self.reversed.clone(),
            5 => {
                let mut w = self.base.clone();
                for (bank, target) in w.0.iter_mut().zip(&self.dense.0) {
                    for (a, b) in bank
                        .slope
                        .iter_mut()
                        .flatten()
                        .zip(target.slope.iter().flatten())
                    {
                        *a += fraction * (b - *a);
                    }
                }
                w
            }
            6 => self.protected.clone(),
            _ => unreachable!(),
        }
    }
}

// Scores are constant for each (true state, inferred state, x) triple.
// Compress the independent test inputs into an exact frequency table.
pub(super) struct Test(Vec<(usize, usize, f64, f64)>);
impl Test {
    pub(super) fn new(model: &Model, rng: &mut Rng) -> Self {
        let mut histogram = [0u32; 32];
        for _ in 0..128 {
            let x = rng.input(false);
            let key = state([1, 0, 2], &x) * 8 + state(model.gate, &x) * 2 + usize::from(x.x > 0.);
            histogram[key] += 1;
        }
        Self(
            histogram
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(k, &n)| {
                    (
                        k / 8,
                        k / 2 % 4,
                        if k & 1 == 1 { 1. } else { -1. },
                        n as f64 / (128 * BANKS) as f64,
                    )
                })
                .collect(),
        )
    }
    pub(super) fn mse(&self, w: &World, m: &Model) -> f64 {
        let mut sum = 0.;
        for &(s, h, x, weight) in &self.0 {
            sum += weight
                * w.0
                    .iter()
                    .zip(&m.banks)
                    .map(|(a, b)| distance(a.predict(s, x), b.predict(h, x)))
                    .sum::<f64>();
        }
        sum
    }
}

// A shared transient, including in validation, can masquerade as a real change.
pub(super) fn interfere(block: &mut Block, rng: &mut Rng) {
    if rng.next() & 3 != 0 {
        return;
    }
    for &bank in &rng.banks()[..8] {
        let direction = rng.vector(0.65);
        for obs in block
            .monitor
            .iter_mut()
            .chain(&mut block.edit)
            .chain(&mut block.guard)
        {
            for (j, d) in direction.iter().enumerate() {
                obs.channels[bank][(j + obs.frame) % 4] += obs.input.x * d;
            }
        }
    }
}

type Log = io::BufWriter<fs::File>;
struct Logs {
    steps: Log,
    retention: Log,
    actions: Log,
}
impl Logs {
    fn new(out: &Path) -> io::Result<Self> {
        fs::create_dir_all(out)?;
        let make = |name| fs::File::create(out.join(name)).map(io::BufWriter::new);
        let mut logs = Self {
            steps: make("steps.csv")?,
            retention: make("retention.csv")?,
            actions: make("actions.csv")?,
        };
        writeln!(
            logs.steps,
            "seed,stream,method,step,phase,mse,source,bank,committed,restored,slots,patch_gain,restore_gain,served_mse,held"
        )?;
        writeln!(
            logs.retention,
            "seed,stream,method,step,task,active_mse,recall_mse"
        )?;
        writeln!(
            logs.actions,
            "seed,stream,step,rank,selected,predicted,analytic,actual"
        )?;
        Ok(logs)
    }
}

fn series(seed: usize, stream: Stream, backend: &mut Backend, logs: &mut Logs) -> io::Result<()> {
    let (model, base, _) = setup(seed, Case::Stable);
    let worlds = Environments::new(base, &mut Rng(seed as u64 + 10_000_000));
    let mut data = Rng(seed as u64 + 20_000_000);
    let mut noise = Rng(seed as u64 + 30_000_000);
    let mut eval = Rng(seed as u64 + 40_000_000);
    let test = Test::new(&model, &mut eval);
    let past = [&worlds.base, &worlds.positive, &worlds.reversed];
    let probes = past.map(|w| Block::new(w, &mut eval).monitor);
    let mut learners = METHODS.map(|method| Learner::new(&model, method));
    let mut pending = VecDeque::new();
    let mut deployments =
        METHODS.map(|m| matches!(m, Method::Integrated | Method::Simple).then(Deployment::default));
    let period = stream.period();
    for step in 0..STEPS {
        let phase = step / period % 8;
        let world = worlds.current(phase, (step % period + 1) as f64 / period as f64);
        let mut block = Block::new(&world, &mut data);
        if !matches!(stream, Stream::Clean | Stream::LagOnly) {
            interfere(&mut block, &mut noise);
        }
        pending.push_back((step, block));
        let delivered = if pending.len() > stream.lag() {
            pending.pop_front()
        } else {
            None
        };
        for ((method, learner), deployment) in
            METHODS.into_iter().zip(&mut learners).zip(&mut deployments)
        {
            // Score the current world *before* releasing even the delayed observations.
            let mse = test.mse(&world, &learner.active);
            let held = deployment.as_mut().is_some_and(|d| d.hold(&learner.active));
            let served = if held { test.mse(&world, &model) } else { mse };
            let (mut patch_gain, mut restore_gain) = (0., 0.);
            let (mut committed, mut restored, mut bank) = (false, false, None);
            if let Some((_, b)) = &delivered {
                if let Some(d) = deployment {
                    d.observe(&model, &b.edit);
                }
                match method {
                    Method::Frozen => (),
                    Method::Regression | Method::RecallRegression => {
                        if method == Method::RecallRegression {
                            restored = learner.recall_for_regression(&b.monitor);
                            if restored {
                                restore_gain = mse - test.mse(&world, &learner.active);
                            }
                        }
                        learner.regress(&b.edit, &b.guard);
                    }
                    _ => {
                        let plan = learner.plan(backend, &b.monitor, &b.edit, b.random);
                        restored = plan.restored;
                        bank = Some(plan.bank());
                        // Evaluation-only deltas on the live world. Neither is fed back.
                        let pre_patch = if restored {
                            test.mse(&world, &learner.active)
                        } else {
                            mse
                        };
                        restore_gain = mse - pre_patch;
                        let before = (method == Method::Integrated).then(|| learner.active.clone());
                        let (pass, observed) = learner.apply(&plan, &b.guard).expect("valid guard");
                        committed = pass;
                        if pass {
                            patch_gain = pre_patch - test.mse(&world, &learner.active);
                        }
                        if let Some(snapshot) = before {
                            let gains = plan.audit(&snapshot, &b.guard);
                            assert_eq!(observed, gains[plan.selected]);
                            for (i, c) in plan.candidates.iter().enumerate().take(POOL) {
                                writeln!(
                                    logs.actions,
                                    "{seed},{stream:?},{step},{i},{},{:.10},{:.10},{:.10}",
                                    u8::from(i == plan.selected),
                                    c.forecast,
                                    c.analytic_gain(),
                                    gains[i]
                                )?;
                            }
                        }
                    }
                }
            }
            let source = delivered
                .as_ref()
                .map(|(t, _)| t.to_string())
                .unwrap_or_default();
            writeln!(
                logs.steps,
                "{seed},{stream:?},{method:?},{step},{phase},{mse:.10},{source},{},{},{},{},{patch_gain:.12},{restore_gain:.12},{served:.10},{}",
                bank.map(|b| b.to_string()).unwrap_or_default(),
                committed as u8,
                restored as u8,
                learner.slots(), held as u8
            )?;
            // Never allow probes to mutate a model, archive or predictor.
            for (task, w) in past.iter().enumerate() {
                if step + 1 == (task + 1) * period || step + 1 == STEPS {
                    let recalled = learner.recall(&probes[task]);
                    writeln!(
                        logs.retention,
                        "{seed},{stream:?},{method:?},{step},{task},{:.10},{:.10}",
                        test.mse(w, &learner.active),
                        test.mse(w, recalled)
                    )?;
                }
            }
            assert!(learner
                .active
                .banks
                .iter()
                .zip(&model.banks)
                .all(|(a, b)| a.offset == b.offset));
        }
    }
    Ok(())
}

pub fn run(out: &Path, backend: &mut Backend) -> io::Result<()> {
    let mut logs = Logs::new(out)?;
    for stream in [
        Stream::Clean,
        Stream::LagOnly,
        Stream::NoiseOnly,
        Stream::Delayed,
        Stream::RapidImmediate,
        Stream::Rapid,
    ] {
        for seed in FIRST_SEED..FIRST_SEED + SEED_COUNT {
            series(seed, stream, backend, &mut logs)?;
        }
        eprintln!("Completed {stream:?}");
    }
    logs.steps.flush()?;
    logs.retention.flush()?;
    logs.actions.flush()
}

#[test]
fn compressed_scores_match_independent_simulator_even_with_wrong_gate() {
    let (mut model, base, _) = setup(FIRST_SEED, Case::Stable);
    let worlds = Environments::new(base, &mut Rng(42));
    for gate in [model.gate, [2, 1, 0]] {
        model.gate = gate;
        let test = Test::new(&model, &mut Rng(123));
        let mut rng = Rng(123);
        let inputs: Vec<_> = (0..128).map(|_| rng.input(false)).collect();
        for phase in 0..8 {
            let w = worlds.current(phase, 0.5);
            assert!((test.mse(&w, &model) - w.metrics(&model, &inputs).0).abs() < 1e-12);
        }
    }
}
