//! Equal-write transfer of local readouts between synthetic circuits.
mod alignment;
mod backend;
mod routing;

use alignment::{apply, fit, identity, product, transpose};
use backend::Backend;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DIM: usize = 8;
const HEADS: usize = DIM / 2;
const WRITES: usize = 2 * HEADS;
const GUARD: usize = 128;
const TEST: usize = 256;
const METHODS: [&str; 6] = ["Frozen", "Direct", "Random", "Aligned", "Ridge", "Oracle"];
type Vector = [f32; DIM];
type Matrix = [Vector; DIM];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn index(&mut self, n: usize) -> usize {
        ((u64::from(self.next()) * n as u64) >> 32) as usize
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 24) as f32
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            slice.swap(i, self.index(i + 1));
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Frame {
    Shared,
    Permuted,
    Rotated,
}

impl Frame {
    fn basis(self, rng: &mut Rng) -> Matrix {
        let mut q = identity();
        match self {
            Self::Shared => {}
            Self::Permuted => rng.shuffle(&mut q),
            Self::Rotated => {
                for _ in 0..64 {
                    let i = rng.index(DIM - 1);
                    let d = 1 + rng.index(DIM - 1);
                    let j = (i + d) % DIM;
                    let (sin, cos) = (std::f32::consts::TAU * rng.unit()).sin_cos();
                    let [first, second] = q.get_disjoint_mut([i, j]).unwrap();
                    for (a, b) in first.iter_mut().zip(second) {
                        let (x, y) = (*a, *b);
                        *a = cos * x - sin * y;
                        *b = sin * x + cos * y;
                    }
                }
            }
        }
        q
    }
}

#[derive(Clone, Copy)]
struct Condition {
    frame: Frame,
    pairs: usize,
    noise_pct: usize,
    missing_pct: usize,
}

impl Condition {
    fn key(self, out: &mut impl Write, seed: u64) -> io::Result<()> {
        write!(
            out,
            "{seed},{:?},{},{},{}",
            self.frame, self.pairs, self.noise_pct, self.missing_pct
        )
    }
}

fn features([a, b, c, d, e, f]: [f32; 6]) -> Vector {
    [a, b, c, a * b * c, d, e, f, d * e * f]
}

fn recall(tokens: &[(usize, f32)]) -> Vector {
    let mut latches = [-1.; 6];
    for &(register, value) in tokens {
        if let Some(cell) = latches.get_mut(register) {
            *cell = value;
        }
    }
    features(latches)
}

struct Sample {
    encoded: Vector,
    truth: Vector,
}

fn samples(seed: u64, count: usize, width: usize, balanced: bool) -> Vec<Sample> {
    let mut rng = Rng(seed);
    let mut tokens = Vec::with_capacity(width);
    (0..count)
        .map(|row| {
            tokens.clear();
            let pattern = if balanced { row % 64 } else { rng.index(64) };
            let end = 8 + rng.index(6);
            let final_values = std::array::from_fn(|register| {
                let magnitude = 0.8 + 0.4 * rng.unit();
                if pattern & (1 << register) == 0 {
                    -magnitude
                } else {
                    magnitude
                }
            });
            for _ in 0..end - 6 {
                let register = rng.index(8);
                tokens.push((register, 2. * rng.unit() - 1.));
            }
            let mut writes = std::array::from_fn::<_, 6, _>(|i| (i, final_values[i]));
            rng.shuffle(&mut writes);
            tokens.extend(writes);
            while tokens.len() < width {
                tokens.push((6 + rng.index(2), 2. * rng.unit() - 1.));
            }
            Sample {
                encoded: recall(&tokens),
                truth: features(final_values),
            }
        })
        .collect()
}

fn readouts(seed: u64) -> (Matrix, Matrix) {
    let mut rng = Rng(seed);
    let mut base = [[0.; DIM]; DIM];
    let mut delta = base;
    // The target half of the common start has a distractor mapping, so the
    // output probes span both halves before the donor learns the new task.
    for i in 0..HEADS {
        let next = (i + 1) % HEADS;
        base[i][i] = 0.55 + 0.25 * rng.unit();
        base[i][next] = 0.08 + 0.10 * rng.unit();
        base[HEADS + i][HEADS + next] = 0.44 + 0.22 * rng.unit();
        delta[HEADS + i][HEADS + i] = 1.15 + 0.40 * rng.unit();
        delta[HEADS + i][HEADS + next] = -0.32 - 0.10 * rng.unit();
    }
    (base, delta)
}

fn ranked(delta: &Matrix) -> [(usize, f32); WRITES] {
    let data = delta.as_flattened();
    let mut sites = std::array::from_fn::<_, { DIM * DIM }, _>(|i| i);
    sites.sort_unstable_by(|&a, &b| data[b].abs().total_cmp(&data[a].abs()).then(a.cmp(&b)));
    std::array::from_fn(|i| (sites[i], data[sites[i]]))
}

fn patch(base: &Matrix, edits: &[(usize, f32)]) -> Matrix {
    let mut result = *base;
    for &(id, gain) in edits {
        result[id / DIM][id % DIM] += gain;
    }
    assert_eq!(
        result
            .as_flattened()
            .iter()
            .zip(base.as_flattened())
            .filter(|(a, b)| a != b)
            .count(),
        edits.len(),
        "every reserved weight must change exactly once"
    );
    result
}

#[derive(Clone, Copy)]
struct Maps {
    input: Matrix,
    output: Matrix,
}

impl Maps {
    fn identity() -> Self {
        Self {
            input: identity(),
            output: identity(),
        }
    }

    fn move_delta(self, backend: &mut Backend, donor_delta: &Matrix) -> Matrix {
        let mid = product(backend, donor_delta, &self.input);
        product(backend, &self.output, &mid)
    }
}

fn add_noise(mut vector: Vector, sigma: f32, rng: &mut Rng) -> Vector {
    for value in &mut vector {
        *value += (2. * rng.unit() - 1.) * 3_f32.sqrt() * sigma;
    }
    vector
}

struct ProbePairs {
    receiver_in: Vec<Vector>,
    donor_in: Vec<Vector>,
    receiver_out: Vec<Vector>,
    donor_out: Vec<Vector>,
}

fn paired_probes(seed: u64, count: usize, sigma: f32, base: &Matrix, truth: Maps) -> ProbePairs {
    let data = samples(seed, count, 16, false);
    let mut receiver_in = Vec::with_capacity(count);
    let mut donor_in = Vec::with_capacity(count);
    let mut receiver_out = Vec::with_capacity(count);
    let mut donor_out = Vec::with_capacity(count);
    let mut rng = Rng(seed + 1_000_000);
    let out_in_donor = transpose(&truth.output);
    for row in data {
        let x = row.encoded;
        let y = apply(base, &x);
        receiver_in.push(add_noise(x, sigma, &mut rng));
        donor_in.push(add_noise(apply(&truth.input, &x), sigma, &mut rng));
        receiver_out.push(add_noise(y, sigma, &mut rng));
        donor_out.push(add_noise(apply(&out_in_donor, &y), sigma, &mut rng));
    }
    ProbePairs {
        receiver_in,
        donor_in,
        receiver_out,
        donor_out,
    }
}

fn calibration(
    backend: &mut Backend,
    seed: u64,
    cond: Condition,
    base: &Matrix,
    truth: Maps,
) -> (Option<Maps>, Maps) {
    let count = cond.pairs * (100 - cond.missing_pct) / 100;
    let pairs = paired_probes(seed, count, cond.noise_pct as f32 / 100., base, truth);
    let rotate = matches!(cond.frame, Frame::Rotated);
    let input = fit(backend, &pairs.receiver_in, &pairs.donor_in, rotate);
    let output = fit(backend, &pairs.donor_out, &pairs.receiver_out, rotate);
    (
        input
            .aligned
            .zip(output.aligned)
            .map(|(input, output)| Maps { input, output }),
        Maps {
            input: input.ridge,
            output: output.ridge,
        },
    )
}

#[derive(Clone, Copy, Default)]
struct Scores {
    acquired: usize,
    retained: usize,
    target_loss: f64,
    protected_loss: f64,
    protected_square_loss: f64,
}

fn score(row: &[f32], reference: &Vector, scores: &mut Scores) {
    let hits = |start: usize| (start..start + HEADS).all(|i| row[i] * reference[i] > 0.);
    scores.retained += usize::from(hits(0));
    scores.acquired += usize::from(hits(HEADS));
    let mut protected = 0.;
    for i in 0..HEADS {
        let loss = (f64::from(row[i]) - f64::from(reference[i])).powi(2);
        scores.protected_loss += loss;
        protected += loss;
        scores.target_loss += (f64::from(row[HEADS + i]) - f64::from(reference[HEADS + i])).powi(2);
    }
    scores.protected_square_loss += protected * protected;
}

fn evaluate(
    backend: &mut Backend,
    seed: u64,
    teacher: &Matrix,
    candidates: &[Matrix; METHODS.len()],
) -> ([Scores; METHODS.len()], [Scores; METHODS.len()]) {
    let guard = samples(seed, GUARD, 24, true);
    let test = samples(seed + 1_000_000, TEST, 72, true);
    evaluate_sets(backend, teacher, candidates, &guard, &test, None)
}

fn evaluate_sets<const N: usize>(
    backend: &mut Backend,
    teacher: &Matrix,
    candidates: &[Matrix; N],
    guard: &[Sample],
    test: &[Sample],
    decoder: Option<&Matrix>,
) -> ([Scores; N], [Scores; N]) {
    let width = DIM * N;
    let input: Vec<_> = guard.iter().chain(test).flat_map(|s| s.encoded).collect();
    let weights: Vec<_> = (0..DIM)
        .flat_map(|i| {
            candidates
                .iter()
                .flat_map(move |matrix| matrix.iter().map(move |row| row[i]))
        })
        .collect();
    let prediction = backend.multiply(&input, &weights, DIM, width);
    let mut validation = [Scores::default(); N];
    let mut measured = validation;
    for (t, (observed, sample)) in prediction
        .chunks_exact(width)
        .zip(guard.iter().chain(test))
        .enumerate()
    {
        let reference = apply(teacher, &sample.truth);
        let metrics = if t < guard.len() {
            &mut validation
        } else {
            &mut measured
        };
        for (row, m) in observed.as_chunks::<DIM>().0.iter().zip(metrics) {
            if let Some(decoder) = decoder {
                score(&apply(decoder, row), &reference, m);
            } else {
                score(row, &reference, m);
            }
        }
    }
    (validation, measured)
}

fn donor_difference(backend: &mut Backend, truth: Maps, base: &Matrix, full: &Matrix) -> Matrix {
    let donor_out = transpose(&truth.output);
    let donor_in = transpose(&truth.input);
    let donor_coordinates_base = product(backend, &donor_out, base);
    let donor_coordinates_full = product(backend, &donor_out, full);
    let donor_base = product(backend, &donor_coordinates_base, &donor_in);
    let donor_full = product(backend, &donor_coordinates_full, &donor_in);
    std::array::from_fn(|i| std::array::from_fn(|j| donor_full[i][j] - donor_base[i][j]))
}

fn alignment_error(maps: Maps, truth: Maps, probes: &[Sample], base: &Matrix) -> f64 {
    let receiver_output_in_donor = transpose(&truth.output);
    let mut total = 0.;
    for row in probes {
        let y = apply(base, &row.encoded);
        for (a, b) in [
            (
                apply(&maps.input, &row.encoded),
                apply(&truth.input, &row.encoded),
            ),
            (
                apply(&maps.output, &apply(&receiver_output_in_donor, &y)),
                y,
            ),
        ] {
            total += a
                .into_iter()
                .zip(b)
                .map(|(x, y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum::<f64>();
        }
    }
    total / (2 * probes.len() * DIM) as f64
}

fn trial(
    backend: &mut Backend,
    seed: u64,
    condition: Condition,
    scores: &mut impl Write,
    timings: &mut impl Write,
) -> io::Result<()> {
    let (base, known_delta) = readouts(seed);
    let mut rng = Rng(seed + 10_000_000);
    let truth = Maps {
        input: condition.frame.basis(&mut rng),
        output: transpose(&condition.frame.basis(&mut rng)),
    };
    let teacher = patch(&base, &ranked(&known_delta));
    let mut sites = std::array::from_fn::<_, { DIM * DIM }, _>(|i| i);
    Rng(seed + 11_000_000).shuffle(&mut sites);

    let clock = Instant::now();
    let (aligned, ridge) = calibration(backend, seed + 12_000_000, condition, &base, truth);
    let fit_ns = clock.elapsed().as_nanos();
    let clock = Instant::now();
    let donor_delta = donor_difference(backend, truth, &base, &teacher);
    let direct = ranked(&donor_delta);
    let random = std::array::from_fn::<_, WRITES, _>(|i| (sites[i], direct[i].1));
    let map = aligned.unwrap_or_else(Maps::identity);
    let candidates = [
        base,
        patch(&base, &direct),
        patch(&base, &random),
        patch(&base, &ranked(&map.move_delta(backend, &donor_delta))),
        patch(&base, &ranked(&ridge.move_delta(backend, &donor_delta))),
        patch(&base, &ranked(&truth.move_delta(backend, &donor_delta))),
    ];
    let patch_ns = clock.elapsed().as_nanos();
    let clock = Instant::now();
    let (validation, test) = evaluate(backend, seed + 13_000_000, &teacher, &candidates);
    let score_ns = clock.elapsed().as_nanos();
    let probe_set = samples(seed + 15_000_000, 64, 32, true);
    let errors = [
        Maps::identity(),
        Maps::identity(),
        Maps::identity(),
        map,
        ridge,
        truth,
    ]
    .map(|estimate| alignment_error(estimate, truth, &probe_set, &base));
    condition.key(timings, seed)?;
    writeln!(timings, ",{fit_ns},{patch_ns},{score_ns}")?;
    for (i, method) in METHODS.into_iter().enumerate() {
        let g = validation[i];
        let t = test[i];
        let guard_pass = i != 0
            && g.target_loss <= 0.95 * validation[0].target_loss
            && g.retained + GUARD / 100 >= validation[0].retained
            && g.protected_loss / (GUARD * HEADS) as f64 <= 0.01;
        let mut target_sites = 0;
        let mut protected_sites = 0;
        for (row, (candidate, original)) in candidates[i].iter().zip(&base).enumerate() {
            for (col, (&weight, &before)) in candidate.iter().zip(original).enumerate() {
                if weight != before {
                    target_sites += usize::from(known_delta[row][col] != 0.);
                    protected_sites += usize::from(row < HEADS);
                }
            }
        }
        condition.key(scores, seed)?;
        writeln!(
            scores,
            ",{method},{},{},{},{},{},{},{},{:.10},{:.10},{:.10},{:.10},{:.10},{},{}",
            usize::from(i != 0) * WRITES,
            target_sites,
            protected_sites,
            g.acquired,
            g.retained,
            t.acquired,
            t.retained,
            g.target_loss / (GUARD * HEADS) as f64,
            g.protected_loss / (GUARD * HEADS) as f64,
            t.target_loss / (TEST * HEADS) as f64,
            t.protected_loss / (TEST * HEADS) as f64,
            errors[i],
            u8::from(i == 3 && aligned.is_none()),
            u8::from(guard_pass),
        )?;
    }
    Ok(())
}

fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut scores = BufWriter::new(File::create(out.join("trials.csv"))?);
    let mut timings = BufWriter::new(File::create(out.join("timing.csv"))?);
    let key = "seed,frame,pairs,noise_pct,missing_pct";
    writeln!(scores, "{key},method,writes,target_sites,protected_sites,guard_acquired,guard_retained,test_acquired,test_retained,guard_target_mse,guard_protected_mse,target_mse,protected_mse,alignment_mse,used_fallback,guard_pass")?;
    writeln!(timings, "{key},fit_ns,patch_ns,score_ns")?;
    let seeds = if pilot { 51000..51008 } else { 52000..52064 };
    for frame in [Frame::Shared, Frame::Permuted, Frame::Rotated] {
        for pairs in [16, 64, 256] {
            for noise_pct in [0, 10, 30] {
                for missing_pct in [0, 50] {
                    let condition = Condition {
                        frame,
                        pairs,
                        noise_pct,
                        missing_pct,
                    };
                    for seed in seeds.clone() {
                        trial(backend, seed, condition, &mut scores, &mut timings)?;
                    }
                }
            }
        }
        eprintln!("Completed {frame:?}");
    }
    scores.flush()?;
    timings.flush()
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "cpu".into());
    let mut backend = match mode.as_str() {
        "cpu" => Backend::default(),
        "metal" => Backend::metal()?,
        _ => return Err("expected cpu or metal, followed by an optional output directory".into()),
    };
    let path = PathBuf::from(
        args.next()
            .unwrap_or_else(|| format!("runs/transplant-{mode}")),
    );
    match args.next().as_deref() {
        None => run(&path, &mut backend, false),
        Some("pilot") => run(&path, &mut backend, true),
        Some("adaptive") => routing::run(&path, &mut backend, false),
        Some("adaptive-pilot") => routing::run(&path, &mut backend, true),
        Some(_) => return Err("expected pilot, adaptive, or adaptive-pilot".into()),
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_transfer_restores_a_known_permuted_patch_within_the_write_budget() {
        let mut backend = Backend::default();
        let (base, delta) = readouts(1);
        let truth = Maps {
            input: Frame::Permuted.basis(&mut Rng(2)),
            output: Frame::Permuted.basis(&mut Rng(3)),
        };
        let donor = product(&mut backend, &transpose(&truth.output), &delta);
        let donor = product(&mut backend, &donor, &transpose(&truth.input));
        let restored = truth.move_delta(&mut backend, &donor);
        let installed = patch(&base, &ranked(&restored));
        assert_eq!(patch(&base, &ranked(&delta)), installed);
        assert_ne!(patch(&base, &ranked(&donor)), installed);
        assert_eq!(base[..HEADS], installed[..HEADS]);
        assert!(samples(4, 64, 72, true)
            .iter()
            .all(|s| s.encoded == s.truth));
    }
}
