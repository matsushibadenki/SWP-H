//! E28: evaluate one proposed patch or hold without seeing the coordinate family.
mod policy;

use super::*;
use alignment::fit_unknown;
use policy::{
    confidence_choice, minimum_mean, passes, protected_upper, Evidence, Stats, PROTECTED_LIMIT,
};

const GUARD_ROWS: usize = 16;
const CANDIDATES: [&str; 5] = ["Frozen", "Direct", "Permutation", "Orthogonal", "Oracle"];
const POLICIES: [&str; 7] = [
    "Frozen",
    "DirectGuard",
    "AlignGuard",
    "MinProbeGuard",
    "ConfidenceGuard",
    "ConfidenceBound",
    "OracleGuard",
];

#[derive(Clone, Copy, Debug)]
enum Overlap {
    Disjoint,
    Mild,
    Intermediate,
    Strong,
}

impl Overlap {
    fn readout(self) -> Matrix {
        let sine: f32 = match self {
            Self::Disjoint => 0.,
            Self::Mild => 0.07,
            Self::Intermediate => 0.25,
            Self::Strong => 0.45,
        };
        let cosine = (1. - sine * sine).sqrt();
        let mut mix = identity();
        for i in 0..HEADS {
            mix[i][i] = cosine;
            mix[i + HEADS][i + HEADS] = cosine;
            mix[i][i + HEADS] = -sine;
            mix[i + HEADS][i] = sine;
        }
        mix
    }
}

#[derive(Clone, Copy)]
struct Condition {
    frame: Frame,
    overlap: Overlap,
    pairs: usize,
    noise: usize,
    checked_axes: usize,
}

impl Condition {
    fn key(self, out: &mut impl Write, seed: u64) -> io::Result<()> {
        write!(
            out,
            "{seed},{:?},{:?},{},{},{}",
            self.frame, self.overlap, self.pairs, self.noise, self.checked_axes
        )
    }
}

fn maps_from_pairs(backend: &mut Backend, pairs: &ProbePairs) -> [Option<Maps>; 3] {
    let (permutation_in, rotation_in) = fit_unknown(backend, &pairs.receiver_in, &pairs.donor_in);
    let (permutation_out, rotation_out) =
        fit_unknown(backend, &pairs.donor_out, &pairs.receiver_out);
    [
        Some(Maps::identity()),
        Some(Maps {
            input: permutation_in,
            output: permutation_out,
        }),
        rotation_in
            .zip(rotation_out)
            .map(|(input, output)| Maps { input, output }),
    ]
}

fn heldout_errors(
    backend: &mut Backend,
    source: &[Vector],
    target: &[Vector],
    candidates: [Matrix; 3],
    axes: usize,
    rng: &mut Rng,
) -> Vec<[f64; 3]> {
    let weights: Vec<_> = (0..DIM)
        .flat_map(|i| {
            candidates
                .iter()
                .flat_map(move |matrix| matrix.iter().map(move |row| row[i]))
        })
        .collect();
    let predictions = backend.multiply(source.as_flattened(), &weights, DIM, 3 * DIM);
    let mut target_energy = 0.;
    let mut errors: Vec<[f64; 3]> = target
        .iter()
        .zip(predictions.as_chunks::<{ 3 * DIM }>().0)
        .map(|(target, predictions)| {
            let mut visible = std::array::from_fn::<_, DIM, _>(|i| i);
            rng.shuffle(&mut visible);
            let visible = &visible[..axes];
            target_energy += visible
                .iter()
                .map(|&i| f64::from(target[i]).powi(2))
                .sum::<f64>();
            let predictions = predictions.as_chunks::<DIM>().0;
            std::array::from_fn(|j| {
                visible
                    .iter()
                    .map(|&i| (f64::from(target[i]) - f64::from(predictions[j][i])).powi(2))
                    .sum()
            })
        })
        .collect();
    let mean_energy = (target_energy / target.len() as f64).max(1e-6);
    for x in errors.iter_mut().flatten() {
        *x /= mean_energy;
    }
    errors
}

fn correspondence(
    backend: &mut Backend,
    maps: [Option<Maps>; 3],
    validation: &ProbePairs,
    axes: usize,
    seed: u64,
) -> [Evidence; 3] {
    let usable = maps.map(|m| m.unwrap_or_else(Maps::identity));
    let mut rng = Rng(seed);
    let input = heldout_errors(
        backend,
        &validation.receiver_in,
        &validation.donor_in,
        usable.map(|m| m.input),
        axes,
        &mut rng,
    );
    let output = heldout_errors(
        backend,
        &validation.donor_out,
        &validation.receiver_out,
        usable.map(|m| m.output),
        axes,
        &mut rng,
    );
    let pair_errors: Vec<[f64; 3]> = input
        .iter()
        .zip(output)
        .map(|(a, b)| std::array::from_fn(|i| 0.5 * (a[i] + b[i])))
        .collect();
    std::array::from_fn(|i| {
        let absolute = Stats::from_samples(pair_errors.iter().map(|row| row[i]));
        let gain_direct =
            Stats::from_samples(pair_errors.iter().map(|row| row[0] - row[i])).lower();
        let gain_permutation =
            Stats::from_samples(pair_errors.iter().map(|row| row[1] - row[i])).lower();
        Evidence {
            mean: absolute.mean,
            upper: absolute.upper(),
            gain_direct,
            gain_permutation,
            available: maps[i].is_some(),
        }
    })
}

struct Proposal {
    index: Option<usize>,
    selected: usize,
    reason: &'static str,
}

impl Proposal {
    fn validate(index: Option<usize>, guard_pass: &[bool; CANDIDATES.len()]) -> Self {
        let (selected, reason) = match index {
            Some(i) if guard_pass[i] => (i, "Commit"),
            Some(_) => (0, "Guard"),
            None => (0, "Uncertain"),
        };
        Self {
            index,
            selected,
            reason,
        }
    }

    fn protect(mut self, upper: &[f64; CANDIDATES.len()]) -> Self {
        if self.selected != 0 && upper[self.selected] > PROTECTED_LIMIT {
            self.selected = 0;
            self.reason = "ProtectedRisk";
        }
        self
    }
}

fn report_outcome(
    out: &mut impl Write,
    prefix: &str,
    score: Scores,
    count: usize,
    pass: bool,
) -> io::Result<()> {
    let n = (count * HEADS) as f64;
    write!(
        out,
        "{prefix}{},{},{:.10},{:.10},{}",
        score.acquired,
        score.retained,
        score.target_loss / n,
        score.protected_loss / n,
        u8::from(pass),
    )
}

struct Logs {
    candidates: BufWriter<File>,
    trials: BufWriter<File>,
    timing: BufWriter<File>,
}

fn series(backend: &mut Backend, cond: Condition, seed: u64, logs: &mut Logs) -> io::Result<()> {
    let (base_logical, delta) = readouts(seed);
    let teacher = patch(&base_logical, &ranked(&delta));
    let mix = cond.overlap.readout();
    let decoder = transpose(&mix);
    let base = product(backend, &mix, &base_logical);
    let donor_checkpoint = product(backend, &mix, &teacher);
    let mut rng = Rng(seed + 20_000_000);
    let truth = Maps {
        input: cond.frame.basis(&mut rng),
        output: transpose(&cond.frame.basis(&mut rng)),
    };
    let donor_delta = donor_difference(backend, truth, &base, &donor_checkpoint);
    let sigma = cond.noise as f32 / 100.;
    let fit_count = 2 * cond.pairs / 3;
    let timer = Instant::now();
    // Model selection sees the two sets of paired activations, not the
    // simulator's coordinate family, mixing angle, or noise setting.
    let fit = paired_probes(seed + 21_000_000, fit_count, sigma, &base, truth);
    let check = paired_probes(
        seed + 22_000_000,
        cond.pairs - fit_count,
        sigma,
        &base,
        truth,
    );
    let maps = maps_from_pairs(backend, &fit);
    let evidence = correspondence(backend, maps, &check, cond.checked_axes, seed + 23_000_000);
    let fit_ns = timer.elapsed().as_nanos();
    let timer = Instant::now();
    let maps = [None, maps[0], maps[1], maps[2], Some(truth)];
    let edits = maps.map(|m| m.map(|map| ranked(&map.move_delta(backend, &donor_delta))));
    let candidates = edits.map(|e| e.map_or(base, |edits| patch(&base, &edits)));
    let guard_data = samples(seed + 24_000_000, GUARD_ROWS, 24, false);
    let (guard, _) = evaluate_sets(
        backend,
        &teacher,
        &candidates,
        &guard_data,
        &[],
        Some(&decoder),
    );
    let guard_pass =
        std::array::from_fn(|i| edits[i].is_some() && passes(guard[i], guard[0], GUARD_ROWS));
    let protective_upper = guard.map(|score| protected_upper(score, GUARD_ROWS));
    let confidence = || Proposal::validate(confidence_choice(&evidence), &guard_pass);
    let proposals = [
        Proposal {
            index: None,
            selected: 0,
            reason: "Frozen",
        },
        Proposal::validate(Some(1), &guard_pass),
        Proposal::validate(minimum_mean(&evidence, 1), &guard_pass),
        Proposal::validate(minimum_mean(&evidence, 0), &guard_pass),
        confidence(),
        confidence().protect(&protective_upper),
        Proposal::validate(Some(4), &guard_pass),
    ];
    let guard_ns = timer.elapsed().as_nanos();
    let timer = Instant::now();
    let test_data = samples(seed + 25_000_000, TEST, 72, true);
    let (_, test) = evaluate_sets(
        backend,
        &teacher,
        &candidates,
        &[],
        &test_data,
        Some(&decoder),
    );
    let test_pass = std::array::from_fn::<_, { CANDIDATES.len() }, _>(|i| {
        edits[i].is_some() && passes(test[i], test[0], TEST)
    });
    let test_ns = timer.elapsed().as_nanos();
    for (i, name) in CANDIDATES.iter().enumerate() {
        cond.key(&mut logs.candidates, seed)?;
        write!(
            &mut logs.candidates,
            ",{name},{}",
            u8::from(i == 0 || edits[i].is_some())
        )?;
        if let Some(e) = i.checked_sub(1).and_then(|j| evidence.get(j)) {
            write!(
                &mut logs.candidates,
                ",{:.10},{:.10},{:.10},{:.10}",
                e.mean, e.upper, e.gain_direct, e.gain_permutation,
            )?;
        } else {
            write!(&mut logs.candidates, ",0,0,0,0")?;
        }
        write!(&mut logs.candidates, ",{:.10}", protective_upper[i])?;
        report_outcome(
            &mut logs.candidates,
            ",",
            guard[i],
            GUARD_ROWS,
            guard_pass[i],
        )?;
        report_outcome(&mut logs.candidates, ",", test[i], TEST, test_pass[i])?;
        writeln!(&mut logs.candidates)?;
    }
    for (p, proposal) in POLICIES.iter().zip(proposals) {
        let decided = proposal.selected;
        let writes = edits[decided].map_or(0, |patch| patch.len());
        let label = proposal.index.map_or("None", |i| CANDIDATES[i]);
        cond.key(&mut logs.trials, seed)?;
        write!(
            &mut logs.trials,
            ",{p},{label},{},{},{writes},{}",
            CANDIDATES[decided],
            proposal.reason,
            u8::from(decided != 0 && !test_pass[decided]),
        )?;
        report_outcome(
            &mut logs.trials,
            ",",
            test[decided],
            TEST,
            test_pass[decided],
        )?;
        writeln!(&mut logs.trials)?;
    }
    cond.key(&mut logs.timing, seed)?;
    writeln!(&mut logs.timing, ",{fit_ns},{guard_ns},{test_ns}")
}

pub fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let open = |name: &str| File::create(out.join(name)).map(BufWriter::new);
    let mut logs = Logs {
        candidates: open("candidates.csv")?,
        trials: open("trials.csv")?,
        timing: open("timing.csv")?,
    };
    let key = "seed,frame,overlap,pairs,noise_pct,checked_axes";
    let test = "test_acquired,test_retained,target_mse,protected_mse,test_pass";
    writeln!(logs.candidates, "{key},candidate,available,error_mean,error_upper,gain_direct,gain_permutation,protected_upper,guard_acquired,guard_retained,guard_target_mse,guard_protected_mse,guard_pass,{test}")?;
    writeln!(
        logs.trials,
        "{key},policy,proposal,selected,outcome,writes,false_approval,{test}"
    )?;
    writeln!(logs.timing, "{key},fit_ns,guard_ns,test_ns")?;
    let seeds = if pilot { 53000..53008 } else { 54000..54064 };
    for frame in [Frame::Shared, Frame::Permuted, Frame::Rotated] {
        for overlap in [
            Overlap::Disjoint,
            Overlap::Mild,
            Overlap::Intermediate,
            Overlap::Strong,
        ] {
            for pairs in [12, 24, 48] {
                for noise in [0, 15, 30] {
                    for checked_axes in [4, 8] {
                        let condition = Condition {
                            frame,
                            overlap,
                            pairs,
                            noise,
                            checked_axes,
                        };
                        for seed in seeds.clone() {
                            series(backend, condition, seed, &mut logs)?;
                        }
                    }
                }
            }
        }
        eprintln!("Completed {frame:?}");
    }
    logs.candidates.flush()?;
    logs.trials.flush()?;
    logs.timing.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_physical_readout_can_harm_the_protected_task() {
        let mut backend = Backend::default();
        let (base, delta) = readouts(7);
        let teacher = patch(&base, &ranked(&delta));
        let data = samples(9, 64, 24, true);
        let mut protected = Vec::new();
        for overlap in [Overlap::Disjoint, Overlap::Intermediate] {
            let mix = overlap.readout();
            let physical = product(&mut backend, &mix, &base);
            let physical_delta = product(&mut backend, &mix, &delta);
            let candidate = patch(&physical, &ranked(&physical_delta));
            let (score, _) = evaluate_sets(
                &mut backend,
                &teacher,
                &[candidate],
                &data,
                &[],
                Some(&transpose(&mix)),
            );
            protected.push(score[0].protected_loss);
        }
        assert_eq!(protected[0], 0.);
        assert!(protected[1] > 0.1);
    }
}
