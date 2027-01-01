//! A synthetic world exposes noisy delayed observations. Exact future values
//! and the environment's masks remain private to generation and scoring.
use super::*;
pub mod batch_run;
pub mod coverage_run;
pub mod expiry_run;
pub mod gap_run;
pub mod holdout_run;
pub mod lifetime_run;
pub mod long_run;
pub mod matched_run;
pub mod recovery_run;
pub mod renewal_run;
pub mod switching_run;
pub mod validation_run;
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

const ROUNDS: usize = 16;
const SEEDS: usize = 64;
const FIRST: usize = 11000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as usize
    }
    fn value(&mut self) -> f64 {
        self.next() as f64 / 2147483648. - 1.
    }
    fn vector(&mut self, scale: f64) -> Vector {
        std::array::from_fn(|_| self.value() * scale)
    }
    fn input(&mut self, anchor: bool) -> Input {
        let stop = 4 + self.next() % 7;
        let tokens = std::array::from_fn(|t| {
            let cue = if t < stop { self.next() % 3 } else { 1 };
            (2 * cue + self.next() % 2) as u32
        });
        Input {
            tokens,
            x: if anchor {
                0.
            } else if self.next() & 1 == 0 {
                -1.
            } else {
                1.
            },
        }
    }
    fn banks(&mut self) -> [usize; BANKS] {
        let mut order = std::array::from_fn(|i| i);
        for i in 0..BANKS {
            order.swap(i, i + self.next() % (BANKS - i));
        }
        order
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    Sparse,
    Shift,
    Stable,
    Protected,
}

#[derive(Clone)]
struct World([Bank; BANKS]);
impl World {
    fn new(rng: &mut Rng) -> Self {
        Self(std::array::from_fn(|_| Bank {
            offset: std::array::from_fn(|_| rng.vector(0.7)),
            slope: std::array::from_fn(|_| rng.vector(0.8)),
        }))
    }
    fn expected(&self, x: &Input, b: usize) -> Vector {
        // Simulator implements the physical registers independently of Model.
        let (mut a, mut c) = (0, 0);
        for w in x.tokens {
            match w >> 1 {
                0 => a = w & 1,
                2 => c = w & 1,
                _ => (),
            }
        }
        let s = (a + 2 * c) as usize;
        std::array::from_fn(|i| self.0[b].offset[s][i] + x.x * self.0[b].slope[s][i])
    }
    fn draw(&self, rng: &mut Rng, n: usize, anchor: bool) -> Vec<Reading> {
        (0..n)
            .map(|_| {
                let input = rng.input(anchor);
                let frame = rng.next() % 4;
                let channels = std::array::from_fn(|b| {
                    let mut y = self.expected(&input, b);
                    for v in &mut y {
                        *v += 0.14 * rng.value();
                    }
                    y.rotate_right(frame);
                    y
                });
                Reading {
                    input,
                    channels,
                    frame,
                }
            })
            .collect()
    }
    fn change(&mut self, case: Case, affected: &[usize], rng: &mut Rng) {
        for &b in affected {
            let matrix = match case {
                Case::Shift => &mut self.0[b].slope,
                Case::Protected => &mut self.0[b].offset,
                _ => return,
            };
            let direction = rng.vector(1.2);
            for row in matrix {
                let amplitude = rng.value();
                for (v, d) in row.iter_mut().zip(direction) {
                    *v += amplitude * d;
                }
            }
        }
    }

    // This method is called only by the evaluator. It cannot mutate the model.
    fn metrics(&self, model: &Model, test: &[Input]) -> (f64, f64) {
        let mut loss = 0.;
        let mut correct = 0;
        let class = |x: Vector| (0..4).max_by(|&i, &j| x[i].total_cmp(&x[j])).unwrap();
        for x in test {
            for b in 0..BANKS {
                let y = self.expected(x, b);
                let p = model.forecast(x, b);
                loss += distance(y, p);
                correct += usize::from(class(y) == class(p));
            }
        }
        let n = (test.len() * BANKS) as f64;
        (loss / n, correct as f64 / n)
    }
}

struct Block {
    monitor: Vec<Reading>,
    edit: Vec<Reading>,
    guard: Vec<Reading>,
    random: usize,
}

impl Block {
    fn new(world: &World, rng: &mut Rng) -> Self {
        let mut monitor = world.draw(rng, TICKS, false);
        // Temporary interference in the monitor, independent of long-term change.
        for &b in &rng.banks()[..6] {
            let start = rng.next() % (TICKS - 2);
            for row in &mut monitor[start..start + 3] {
                for y in &mut row.channels[b] {
                    *y += rng.value() * 1.5;
                }
            }
        }
        Self {
            monitor,
            edit: world.draw(rng, 48, false),
            guard: world.draw(rng, 48, false),
            random: rng.next() % BANKS,
        }
    }
}

fn setup(seed: usize, case: Case) -> (Model, World, Vec<usize>) {
    let mut rng = Rng(seed as u64);
    let mut world = World::new(&mut rng);
    let affected = rng.banks()[..8].to_vec();
    let mut available = [true; BANKS];
    if case == Case::Sparse {
        for &b in &affected {
            available[b] = false;
        }
    }
    let model = Model::build(
        &world.draw(&mut rng, 256, true),
        &world.draw(&mut rng, 128, true),
        &world.draw(&mut rng, 96, false),
        &available,
    );
    world.change(case, &affected, &mut rng);
    (model, world, affected)
}

pub fn run(out: &Path, backend: &mut Backend) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut trace = io::BufWriter::new(fs::File::create(out.join("rounds.csv"))?);
    writeln!(
        trace,
        "seed,case,policy,round,selected,affected,accepted,revision"
    )?;
    let mut summary = io::BufWriter::new(fs::File::create(out.join("seeds.csv"))?);
    writeln!(summary,"seed,case,policy,before_mse,after_mse,before_accuracy,after_accuracy,accepted,protected_drift")?;
    let mut progress = io::BufWriter::new(fs::File::create(out.join("progress.csv"))?);
    writeln!(progress, "seed,case,step,revision,mse,accuracy")?;
    let mut parity = io::BufWriter::new(fs::File::create(out.join("parity.csv"))?);
    writeln!(parity, "windows,predictions,max_abs_error")?;
    let policies = [
        Policy::Spiking,
        Policy::Loose,
        Policy::Spaced,
        Policy::Clipped,
        Policy::NoForecast,
        Policy::Flat,
        Policy::Guarded,
        Policy::Instant,
        Policy::Random,
        Policy::Frozen,
    ];
    for case in [Case::Sparse, Case::Shift, Case::Stable, Case::Protected] {
        for seed in FIRST..FIRST + SEEDS {
            let (initial, world, affected) = setup(seed, case);
            let mut stream = Rng(seed as u64 + 1_000_000);
            let mut scoring = Rng(seed as u64 + 2_000_000);
            let test: Vec<_> = (0..128).map(|_| scoring.input(false)).collect();
            if case == Case::Sparse && seed == FIRST {
                let mut probe = Rng(3_000_000);
                for windows in [1, 8, 64, 512] {
                    let inputs: Vec<_> = (0..windows * TICKS).map(|_| probe.input(false)).collect();
                    let max = backend.compare(&initial, &inputs);
                    writeln!(parity, "{windows},{},{max:e}", inputs.len() * BANKS)?;
                }
            }
            let snapshot = case == Case::Sparse && seed == FIRST;
            if snapshot {
                initial.save(out, 0)?;
            }
            let mut models = policies.map(|_| initial.clone());
            // Read-only snapshots are scored only after all edit decisions.
            let mut history = Vec::with_capacity(ROUNDS + 1);
            history.push(initial.clone());
            for step in 0..ROUNDS {
                let block = Block::new(&world, &mut stream);
                let inputs: Vec<_> = block.monitor.iter().map(|r| r.input).collect();
                for (model, policy) in models.iter_mut().zip(policies) {
                    let choice = match policy {
                        Policy::Frozen => None,
                        Policy::Random => Some(block.random),
                        _ => model.decide(backend, policy, &inputs, Some(&block.monitor)),
                    };
                    let mut accepted = false;
                    if let Some(bank) = choice {
                        let p = model.propose(bank, &block.edit);
                        let prior = model.banks[bank];
                        if let Some(undo) = model.commit(&p, &block.guard, policy != Policy::Loose)
                        {
                            // Audit rollback on a disposable snapshot, not the live trajectory.
                            let mut audit = model.clone();
                            assert!(audit.rollback(undo));
                            assert_eq!(audit.banks[bank], prior);
                            accepted = true;
                        }
                    }
                    let hit = choice.is_some_and(|b| affected.contains(&b)) && case != Case::Stable;
                    writeln!(
                        trace,
                        "{seed},{case:?},{policy:?},{step},{},{},{},{}",
                        choice.map(|b| b.to_string()).unwrap_or_default(),
                        hit as u8,
                        accepted as u8,
                        model.revision
                    )?;
                }
                if snapshot {
                    let id = step + 1;
                    models[0].save(out, id)?;
                    let loaded = Model::load(out, id)?;
                    assert_eq!(loaded, models[0]);
                    models[0] = loaded;
                }
                history.push(models[0].clone());
            }
            for (step, version) in history.iter().enumerate() {
                let (loss, accuracy) = world.metrics(version, &test);
                writeln!(
                    progress,
                    "{seed},{case:?},{step},{},{loss:.12},{accuracy:.12}",
                    version.revision
                )?;
            }
            let (before, acc) = world.metrics(&initial, &test);
            for (model, policy) in models.iter().zip(policies) {
                let (after, final_acc) = world.metrics(model, &test);
                let mut drift = 0f64;
                for (a, b) in model.banks.iter().zip(&initial.banks) {
                    for (x, y) in a.offset.iter().flatten().zip(b.offset.iter().flatten()) {
                        drift = drift.max((x - y).abs());
                    }
                }
                writeln!(summary,"{seed},{case:?},{policy:?},{before:.12},{after:.12},{acc:.12},{final_acc:.12},{},{drift}",model.revision)?;
            }
        }
    }
    progress.flush()?;
    trace.flush()?;
    summary.flush()?;
    parity.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_future_or_invalid_data_means_no_choice() {
        let (model, world, _) = setup(32001, Case::Stable);
        let mut block = Block::new(&world, &mut Rng(5));
        let inputs: Vec<_> = block.monitor.iter().map(|r| r.input).collect();
        let mut cpu = Backend::default();
        assert!(model
            .decide(&mut cpu, Policy::Spiking, &inputs, None)
            .is_none());
        block.monitor[4].channels[17][2] = f64::NAN;
        assert!(model
            .decide(&mut cpu, Policy::Spiking, &inputs, Some(&block.monitor))
            .is_none());
    }

    #[test]
    fn updates_are_local_versioned_and_reversible() {
        let (mut model, world, affected) = setup(32002, Case::Sparse);
        let old = model.clone();
        let block = Block::new(&world, &mut Rng(6));
        let b = affected[0];
        let patch = model.propose(b, &block.edit);
        let undo = model.commit(&patch, &block.guard, true).unwrap();
        assert_eq!(model.revision, 1);
        for (i, bank) in model.banks.iter().enumerate() {
            assert_eq!(old.banks[i].offset, bank.offset);
            assert_eq!(old.banks[i] == *bank, i != b);
        }
        let after = model.clone();
        assert!(model.commit(&patch, &block.guard, true).is_none());
        assert_eq!(after, model);
        assert!(model.rollback(undo));
        assert_eq!(model.banks, old.banks);
        assert_eq!(model.revision, 2);
        assert!(model.commit(&patch, &block.guard, true).is_none());
    }

    #[test]
    fn rejected_candidates_cannot_mutate_model() {
        let (mut model, world, _) = setup(32003, Case::Stable);
        let old = model.clone();
        let block = Block::new(&world, &mut Rng(7));
        for value in [0., 100., f64::NAN] {
            let bad = Patch {
                base: 0,
                bank: 3,
                u: [value; 4],
                v: [1.; 4],
            };
            assert!(model.commit(&bad, &block.guard, true).is_none());
            assert_eq!(model, old);
        }
    }

    #[test]
    fn predictions_and_updates_follow_the_observation_frame() {
        let (model, world, _) = setup(32004, Case::Sparse);
        let mut block = Block::new(&world, &mut Rng(9));
        let inputs: Vec<_> = block.monitor.iter().map(|r| r.input).collect();
        let mut cpu = Backend::default();
        let predict = |cpu: &mut Backend, feedback: &[Reading]| {
            model.decide(cpu, Policy::Spiking, &inputs, Some(feedback))
        };
        let b = predict(&mut cpu, &block.monitor).unwrap();
        let p = model.propose(b, &block.edit);
        for obs in block.monitor.iter_mut().chain(&mut block.edit) {
            for row in &mut obs.channels {
                row.rotate_right(1);
            }
            obs.frame = (obs.frame + 1) % 4;
        }
        assert_eq!(Some(b), predict(&mut cpu, &block.monitor));
        let q = model.propose(b, &block.edit);
        assert_eq!((p.u, p.v), (q.u, q.v));
    }

    #[test]
    fn end_to_end_without_oracle_during_learning() {
        let (mut model, world, _) = setup(32005, Case::Sparse);
        let initial = model.clone();
        let mut stream = Rng(44);
        let mut cpu = Backend::default();
        for _ in 0..ROUNDS {
            let block = Block::new(&world, &mut stream);
            let inputs: Vec<_> = block.monitor.iter().map(|r| r.input).collect();
            let b = model
                .decide(&mut cpu, Policy::Spiking, &inputs, Some(&block.monitor))
                .unwrap();
            let update = model.propose(b, &block.edit);
            model.commit(&update, &block.guard, true);
        }
        let mut rng = Rng(45);
        let test: Vec<_> = (0..128).map(|_| rng.input(false)).collect();
        assert!(world.metrics(&model, &test).0 < 0.5 * world.metrics(&initial, &test).0);
    }
}
