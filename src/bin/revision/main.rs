//! E29: revising scoped claims using separately budgeted observations and verification.
mod voting;
mod world;

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use swph::compute::Backend;
use voting::{prepare, score, Memory, Prepared, METHODS};
use world::{Case, Condition, Copies, Delay, Rng, Window, CHANGE, SCOPES, WINDOWS};

const CASES: [Case; 5] = [
    Case::Wrong,
    Case::Changed,
    Case::InsufficientTrue,
    Case::InsufficientFalse,
    Case::Stable,
];

fn key(out: &mut impl Write, cond: Condition) -> io::Result<()> {
    write!(
        out,
        "{:?},{:?},{:?},{},{}",
        cond.case, cond.copies, cond.delay, cond.missing, cond.noise,
    )
}

fn eligible_guard(now: usize, cond: Condition, proposal: &Prepared) -> usize {
    let first = if cond.case == Case::Changed {
        CHANGE as i16
    } else {
        i16::MIN
    };
    proposal
        .guard
        .iter()
        .flatten()
        .filter(|r| r.scope == now % SCOPES && r.generated >= first)
        .count()
}

fn series(
    cond: Condition,
    seeds: std::ops::Range<usize>,
    backend: &mut Backend,
    out: &mut impl Write,
    timing: &mut impl Write,
) -> io::Result<()> {
    let start = Instant::now();
    let mut windows = Vec::with_capacity(seeds.len() * WINDOWS);
    let mut prepared = Vec::with_capacity(seeds.len() * WINDOWS * METHODS.len());
    for seed in seeds.clone() {
        let mut rng = Rng(seed as u64);
        for now in 0..WINDOWS {
            let window = cond.window(now, &mut rng);
            prepared.extend(METHODS.map(|m| prepare(&window, now, m)));
            windows.push(window);
        }
    }
    let prepare_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let votes = score(backend, &prepared);
    let score_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut results = Vec::with_capacity(prepared.len());
    for (i, _) in seeds.clone().enumerate() {
        let mut memories = METHODS.map(|_| Memory::new());
        for now in 0..WINDOWS {
            let scope = now % SCOPES;
            let offset = (i * WINDOWS + now) * METHODS.len();
            for (j, (method, memory)) in METHODS.into_iter().zip(&mut memories).enumerate() {
                let index = offset + j;
                let vote = votes[index];
                let decision = memory.adopt(now, method, vote, &prepared[index].guard);
                results.push((
                    vote,
                    prepared[index].guard_shared,
                    decision,
                    memory.mask(),
                    memory.revision(scope),
                    memory.adopted(scope),
                    memory.guard_roots(scope),
                ));
            }
        }
    }
    let revision_ns = start.elapsed().as_nanos();
    key(timing, cond)?;
    writeln!(timing, ",{prepare_ns},{score_ns},{revision_ns}")?;
    for (i, seed) in seeds.enumerate() {
        for now in 0..WINDOWS {
            let index = i * WINDOWS + now;
            let offset = index * METHODS.len();
            let Window {
                observations,
                verification,
            } = &windows[index];
            let truth: u8 = (0..SCOPES)
                .map(|j| u8::from(cond.case.truth(j, now as i16) > 0) << j)
                .sum();
            write!(out, "{seed},")?;
            key(out, cond)?;
            write!(
                out,
                ",{now},{truth},{},{},{}",
                observations.iter().flatten().count(),
                verification.iter().flatten().count(),
                eligible_guard(now, cond, &prepared[offset + METHODS.len() - 1]),
            )?;
            for &(vote, shared, decision, mask, revision, adopted, roots) in
                &results[offset..offset + METHODS.len()]
            {
                write!(
                    out,
                    ",{},{},{},{},{shared},{},{mask},{revision},{adopted},{roots}",
                    vote.observe_bias,
                    vote.observe_n,
                    vote.guard_bias,
                    vote.guard_n,
                    decision.code(),
                )?;
            }
            writeln!(out)?;
        }
    }
    Ok(())
}

fn run(out: &Path, backend: &mut Backend, pilot: bool) -> io::Result<()> {
    fs::create_dir_all(out)?;
    let mut steps = BufWriter::new(File::create(out.join("steps.csv"))?);
    let mut timing = BufWriter::new(File::create(out.join("timing.csv"))?);
    let dimensions = "case,copies,delay,missing_pct,noise_pct";
    write!(
        steps,
        "seed,{dimensions},t,truth,observed,verified,independent_current"
    )?;
    for method in METHODS {
        for field in [
            "observe_bias",
            "observe_n",
            "guard_bias",
            "guard_n",
            "guard_shared",
            "decision",
            "active",
            "revision",
            "adopted",
            "cited_roots",
        ] {
            write!(steps, ",{method:?}_{field}")?;
        }
    }
    writeln!(steps)?;
    writeln!(timing, "{dimensions},prepare_ns,score_ns,revision_ns")?;
    let seeds = if pilot { 55000..55008 } else { 56000..56064 };
    for case in CASES {
        for copies in [Copies::None, Copies::Within, Copies::Shared] {
            for delay in [Delay::Prompt, Delay::Mixed] {
                for missing in [0, 25] {
                    for noise in [5, 20, 35] {
                        let condition = Condition {
                            case,
                            copies,
                            delay,
                            missing,
                            noise,
                        };
                        series(condition, seeds.clone(), backend, &mut steps, &mut timing)?;
                    }
                }
            }
        }
        eprintln!("Completed {case:?}");
    }
    steps.flush()?;
    timing.flush()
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
            .unwrap_or_else(|| format!("runs/revision-{mode}")),
    );
    let pilot = match args.next().as_deref() {
        None => false,
        Some("pilot") => true,
        _ => return Err("expected pilot or the default full study".into()),
    };
    run(&path, &mut backend, pilot).map_err(|e| e.to_string())
}
