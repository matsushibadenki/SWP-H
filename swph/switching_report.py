"""E10. Audit causal records and compare policies on paired environment seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .continual_report import digest, rows

SEEDS = range(15000, 15032)
STREAMS = {"Clean": 0, "Noise": 0, "Lagged": 3, "Mixed": 3, "Fast": 0, "FastLag": 3}
METHODS = (
    "Switch",
    "Immediate",
    "FixedWait",
    "NoRate",
    "NoRecall",
    "LocalOnly",
    "RegressionOnly",
    "Cap1",
    "Cap4",
    "Cap16",
    "Simple",
    "RecallRegression",
    "Regression",
    "Frozen",
)
ACTIONS = ("Hold", "Restore", "Local", "Regress")
REGIMES = (
    "Initial",
    "Single",
    "Small",
    "Broad",
    "Reverse",
    "Ramp",
    "Protected",
    "Novel",
    "Shared",
)
DRAWS = np.random.default_rng(1010).integers(len(SEEDS), size=(5000, len(SEEDS)))


def paired(x):
    lo, hi = np.quantile(x[DRAWS].mean(axis=1), [0.025, 0.975])
    return [x.mean(), lo, hi]


def timing(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        times = {}
        for stream, lag in STREAMS.items():
            for seed in SEEDS:
                for method in METHODS:
                    r = next(reader)
                    assert (int(r["seed"]), r["stream"], r["method"]) == (
                        seed,
                        stream,
                        method,
                    )
                    n = int(r["n"])
                    assert n == 256 - lag and int(r["median_ns"]) <= int(r["p95_ns"])
                    times[stream, seed, method] = (
                        int(r["total_ns"]) / n / 1000,
                        int(r["p95_ns"]) / 1000,
                    )
        assert next(reader, None) is None
    return times


def read_stream(records, stream, lag):
    values = np.empty((len(METHODS), len(SEEDS), 256, 9))
    labels = np.empty((len(SEEDS), 256), dtype=int)
    for i, seed in enumerate(SEEDS):
        end = 0
        for t in range(256):
            source = str(t - lag) if t >= lag else ""
            for k in range(len(METHODS)):
                j = (k + seed + t) % len(METHODS)
                (
                    s,
                    w,
                    m,
                    step,
                    regime,
                    start,
                    span,
                    src,
                    mse,
                    action,
                    changed,
                    persistent,
                    longest,
                    attempted,
                    written,
                    restored,
                    saved,
                    slots,
                    guard,
                    live,
                    energy,
                    events,
                    stale,
                ) = next(records)
                assert (s, w, m, step, src) == (
                    str(seed),
                    stream,
                    METHODS[j],
                    str(t),
                    source,
                )
                if k == 0 and t == end:
                    assert int(start) == t and int(span) > 0
                    stage = (regime, start, span)
                    end = t + int(span)
                assert stage == (regime, start, span)
                labels[i, t] = REGIMES.index(regime)
                writes, attempts = int(written), int(attempted)
                assert 0 <= writes <= attempts <= 64
                assert (
                    0 <= int(persistent) <= int(changed) <= 64 and int(longest) <= t + 1
                )
                assert 0 <= int(slots) <= 4 and (int(slots) > 0) == (
                    m not in ("NoRecall", "Regression", "Frozen")
                )
                assert int(events) <= 32 and int(energy) >= 0
                assert source or (
                    action == "Hold" and restored == saved == "0" and not attempts
                )
                assert (action in ("Hold", "Restore")) == (attempts == 0)
                assert action != "Local" or attempts == 1
                assert writes or restored == "1" or float(live) == 0
                assert stale == "0" or (lag and not attempts)
                if j < METHODS.index("Simple"):
                    assert (action == "Restore") == (restored == "1")
                    assert (float(guard) > 0) == (writes > 0)
                    if m.startswith("Cap"):
                        assert attempts <= int(m[3:])
                values[j, i, t] = (
                    mse,
                    writes,
                    restored,
                    saved,
                    guard,
                    live,
                    stale,
                    ACTIONS.index(action),
                    attempts,
                )
    assert np.isfinite(values).all()
    # Before any delivery, all learners must still give the frozen prediction.
    assert (values[:, :, : lag + 1, 0] == values[-1, :, : lag + 1, 0]).all()
    return values, labels


def summarize(folder, extra_timing=None):
    cpu = timing(folder / "timing.csv")
    metal = timing(extra_timing) if extra_timing else None
    records = rows(folder, "steps")
    results = {}
    combined = []
    for stream, lag in STREAMS.items():
        data, labels = read_stream(records, stream, lag)
        methods = {}
        measures = []
        for j, m in enumerate(METHODS):
            mse, writes, restores, saves, guard, live, stale, action, attempts = data[
                j
            ].transpose(2, 0, 1)
            # One distinct slope block per written bank, plus whole-model copies.
            logical_kib = (writes / 8 + 16 * (restores + saves)).sum(axis=1)
            elapsed, p95 = np.array([cpu[stream, s, m] for s in SEEDS]).T
            measures.append([mse.mean(axis=1), elapsed, logical_kib])
            stats = dict(
                mse=mse.mean(),
                cpu_us=elapsed.mean(),
                cpu_p95_us=np.median(p95),
                weight_kib=logical_kib.mean(),
                written=writes.sum(axis=1).mean(),
                attempted=attempts.sum(axis=1).mean(),
                restores=restores.sum(axis=1).mean(),
                saves=saves.sum(axis=1).mean(),
                stale_fraction=stale[:, lag:].mean(),
                actions={
                    a: (action[:, lag:] == idx).sum(axis=1).mean()
                    for idx, a in enumerate(ACTIONS)
                },
                harmful_steps=(live < 0).sum(axis=1).mean(),
                switch_minus_mse=paired((data[0, :, :, 0] - mse).mean(axis=1)),
                switch_minus_cpu_us=paired(measures[0][1] - elapsed),
            )
            if metal and j <= METHODS.index("Simple"):
                dispatch, tail = np.array([metal[stream, s, m] for s in SEEDS]).T
                stats.update(metal_us=dispatch.mean(), metal_p95_us=np.median(tail))
            if m == "Switch":
                stats.update(
                    regime_mse={
                        r: mse[labels == i].mean()
                        for i, r in enumerate(REGIMES)
                        if (labels == i).any()
                    },
                    updates=(writes > 0).sum(axis=1).mean(),
                    rejected=(attempts - writes).sum(axis=1).mean(),
                    harmful_updates=((writes > 0) & (live < 0)).sum(axis=1).mean(),
                    harmful_restores=((restores > 0) & (live < 0)).sum(axis=1).mean(),
                    guarded_gain=guard.sum(axis=1).mean(),
                    live_update_gain=np.where(writes > 0, live, 0).sum(axis=1).mean(),
                )
            methods[m] = stats
        combined.append(measures)
        results[stream] = methods
    assert next(records, None) is None
    # Retain paired environments across conditions before resampling.
    pooled = np.mean(combined, axis=0)
    ordinary = np.mean([x for s, x in zip(STREAMS, combined) if s != "FastLag"], axis=0)
    overview = {}
    for j, m in enumerate(METHODS):
        overview[m] = {
            name: dict(mean=x.mean(), switch_minus=paired(pooled[0, k] - x))
            for k, (name, x) in enumerate(
                zip(("mse", "cpu_us", "weight_kib"), pooled[j])
            )
        }
        overview[m]["without_fast_lag_mse"] = dict(
            mean=ordinary[j, 0].mean(),
            switch_minus=paired(ordinary[0, 0] - ordinary[j, 0]),
        )
        if metal and j <= METHODS.index("Simple"):
            overview[m]["metal_us"] = dict(
                mean=np.mean([r[m]["metal_us"] for r in results.values()])
            )
    return dict(overview=overview, streams=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    args = parser.parse_args()
    extra = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "steps") != digest(args.metal, "steps"):
            raise ValueError("CPU and Metal traces differ")
        print("CPU and Metal traces match.")
        extra = args.metal / "timing.csv"
    report = summarize(args.cpu, extra if extra.exists() else None)
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for m, x in report["overview"].items():
        print(m, {k: round(v["mean"], 7) for k, v in x.items()})


if __name__ == "__main__":
    main()
