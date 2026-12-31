"""E9 prequential scores, paired seed intervals and counterfactual audit."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = range(13000, 13032)
STEPS = 256
METHODS = (
    "Integrated",
    "NoMemory",
    "First",
    "Residual",
    "Random",
    "Analytic",
    "Clipped",
    "Simple",
    "Flat",
    "Regression",
    "RecallRegression",
    "Frozen",
)
# Name, extra lag in windows, length of each phase.
STREAMS = (
    ("Clean", 0, 32),
    ("LagOnly", 3, 32),
    ("NoiseOnly", 0, 32),
    ("Delayed", 3, 32),
    ("RapidImmediate", 0, 4),
    ("Rapid", 3, 4),
)


def raw(folder, name):
    path = folder / f"{name}.csv"
    return path.open("rb") if path.exists() else gzip.open(str(path) + ".gz", "rb")


def rows(folder, name):
    with raw(folder, name) as f:
        reader = csv.reader(line.decode("ascii") for line in f)
        next(reader)
        yield from reader


def digest(folder, name):
    h = hashlib.sha256()
    with raw(folder, name) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def interval(x):
    draws = np.random.default_rng(901).integers(len(SEEDS), size=(5000, len(SEEDS)))
    lo, hi = np.quantile(x[draws].mean(axis=1), [0.025, 0.975])
    return [x.mean().item(), lo.item(), hi.item()]


def audit(actions, stream, lag):
    data = np.empty((len(SEEDS), STEPS - lag, 4, 4))
    for i, seed in enumerate(SEEDS):
        for step in range(lag, STEPS):
            for rank in range(4):
                s, w, t, r, *values = next(actions)
                assert (int(s), w, int(t), int(r)) == (seed, stream, step, rank)
                data[i, step - lag, rank] = values
    selected, pred, analytic, actual = data.transpose(3, 0, 1, 2)
    assert np.isfinite(data).all() and (selected.sum(axis=2) == 1).all()
    assert np.allclose(pred[:, 0], analytic[:, 0])
    assert np.allclose(
        (pred * selected).sum(axis=2), pred.max(axis=2), atol=1e-10, rtol=0
    )
    err = np.abs(pred - actual)
    baseline = np.abs(analytic - actual)
    chosen = (actual * selected).sum(axis=2)
    best = actual.max(axis=2)
    return dict(
        decisions=chosen.size,
        forecast_mae=err.mean(),
        analytic_mae=baseline.mean(),
        mae_difference=interval((err - baseline).mean(axis=(1, 2))),
        forecast_rmse=np.sqrt(np.mean(err**2)),
        analytic_rmse=np.sqrt(np.mean(baseline**2)),
        chosen_gain=chosen.mean(),
        best_of_four_gain=best.mean(),
        best_fraction=(best == chosen).mean(),
    )


def summarize(folder):
    steps, retention, actions = (
        rows(folder, n) for n in ("steps", "retention", "actions")
    )
    report = {}
    for stream, lag, period in STREAMS:
        # (seed, window, method, measurement)
        records = np.empty((len(SEEDS), STEPS, len(METHODS), 8))
        probes = np.empty((len(SEEDS), 2, len(METHODS), 3, 2))
        for i, seed in enumerate(SEEDS):
            for t in range(STEPS):
                source = str(t - lag) if t >= lag else ""
                for j, m in enumerate(METHODS):
                    (
                        s,
                        w,
                        method,
                        step,
                        phase,
                        mse,
                        src,
                        bank,
                        commit,
                        restore,
                        slots,
                        pg,
                        rg,
                        served,
                        held,
                    ) = next(steps)
                    assert (int(s), w, method, int(step), int(phase), src) == (
                        seed,
                        stream,
                        m,
                        t,
                        t // period % 8,
                        source,
                    )
                    local = m not in ("Regression", "RecallRegression", "Frozen")
                    assert bool(bank) == (local and t >= lag)
                    assert not bank or 0 <= int(bank) < 64
                    assert 0 <= int(slots) <= 4 and (int(slots) > 0) == (
                        m not in ("NoMemory", "Regression", "Frozen")
                    )
                    assert restore == "0" or (t >= lag and int(slots) > 0)
                    assert (bank or commit == "0") and (commit == "1" or float(pg) == 0)
                    assert (restore == "1" or float(rg) == 0) and (
                        m in ("Simple", "Integrated") or held == "0"
                    )
                    records[i, t, j] = mse, commit, restore, slots, pg, rg, served, held
                    if t == STEPS - 1:
                        tasks = range(3)
                    elif t + 1 <= 3 * period and (t + 1) % period == 0:
                        tasks = [(t + 1) // period - 1]
                    else:
                        continue
                    for task in tasks:
                        s, w, method, step, k, active, recall = next(retention)
                        assert (int(s), w, method, int(step), int(k)) == (
                            seed,
                            stream,
                            m,
                            t,
                            task,
                        )
                        probes[i, int(t == STEPS - 1), j, task] = active, recall
        assert np.isfinite(records).all() and np.isfinite(probes).all()
        mse, commits, restores, slots, pg, rg, served, held = records.transpose(
            3, 2, 0, 1
        )
        assert np.array_equal(served, np.where(held, mse[-1], mse))
        assert not np.any(commits[-1]) and not np.any(restores[1])
        results = {}
        for j, m in enumerate(METHODS):
            initial, final = probes[:, :, j, :, 1].transpose(1, 0, 2)
            result = dict(
                mse=mse[j].mean(),
                integrated_minus_method=interval((mse[0] - mse[j]).mean(axis=1)),
                initial_recall=initial.mean(axis=0).tolist(),
                final_active=probes[:, 1, j, :, 0].mean(axis=0).tolist(),
                final_recall=final.mean(axis=0).tolist(),
                recall_change=interval((final - initial).mean(axis=1)),
            )
            if m in (
                "Integrated",
                "Simple",
                "NoMemory",
                "Regression",
                "RecallRegression",
                "Frozen",
            ):
                curve = mse[j].reshape(len(SEEDS), -1, 8, period)
                # First and second contact with B. Right-censor at the phase length.
                hits = curve[:, 0, [1, 4], :] <= 0.003
                reached = hits.any(axis=2)
                result.update(
                    b_reached_fraction=reached.mean(axis=0).tolist(),
                    b_windows_to_target=np.where(reached, hits.argmax(axis=2), period)
                    .mean(axis=0)
                    .tolist(),
                    phase_mean=curve.mean(axis=(0, 1, 3)).tolist(),
                    phase_last=curve[:, :, :, -1].mean(axis=(0, 1)).tolist(),
                    cycle_mean=curve.mean(axis=(0, 2, 3)).tolist(),
                )
            if m in ("Integrated", "Simple", "NoMemory"):
                result.update(
                    commits=commits[j].sum(axis=1).mean(),
                    harmful_commits=(pg[j] < 0).sum(axis=1).mean(),
                    restores=restores[j].sum(axis=1).mean(),
                    harmful_restores=(rg[j] < 0).sum(axis=1).mean(),
                    final_slots=slots[j, :, -1].mean(),
                )
            if m in ("Integrated", "Simple"):
                result.update(
                    served_mse=served[j].mean(),
                    held_fraction=held[j].mean(),
                    served_minus_frozen=interval((served[j] - mse[-1]).mean(axis=1)),
                )
            results[m] = result
        report[stream] = dict(
            methods=results,
            audit=audit(actions, stream, lag),
            simple_minus_flat=interval(
                (mse[METHODS.index("Simple")] - mse[METHODS.index("Flat")]).mean(axis=1)
            ),
        )
    assert all(next(it, None) is None for it in (steps, retention, actions))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare-cpu", type=Path)
    args = parser.parse_args()
    if args.compare_cpu:
        for name in ("steps", "retention", "actions"):
            if digest(args.folder, name) != digest(args.compare_cpu, name):
                raise ValueError(f"{name}.csv differs between backends")
        print("All three CSV files match.")
    report = summarize(args.folder)
    (args.folder / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for stream, r in report.items():
        print(stream, {m: round(x["mse"], 6) for m, x in r["methods"].items()})


if __name__ == "__main__":
    main()
