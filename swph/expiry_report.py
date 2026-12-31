"""E15 audit of expiry mechanisms and the length-by-outage experiment."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .recovery_report import first_three

SEEDS = range(25000, 25032)
LENGTHS = (12, 20, 32)
OUTAGES = ("None", "Before", "Start", "After")
METHODS = (
    "Both",
    "NoExpiry",
    "Deadline",
    "Adverse",
    "Suspicious",
    "EvidenceProbe",
    "AllAfterGap",
)
T = 512
START = 96
CYCLE = 128
DRAWS = np.random.default_rng(15).integers(len(SEEDS), size=(5000, len(SEEDS)))


def interval(delta):
    lo, hi = np.quantile(delta[DRAWS].mean(axis=1), [0.025, 0.975])
    return [delta.mean(), lo, hi]


def timing(path):
    with path.open() as f:
        reader = csv.reader(f)
        next(reader)
        result = {}
        for length, outage in product(LENGTHS, OUTAGES):
            ns = []
            for seed in SEEDS:
                s, n, p, *times = next(reader)
                assert (int(s), int(n), p) == (seed, length, outage)
                ns.append([int(v) / T / 1000 for v in times])
            result[length, outage] = np.array(ns)
        assert next(reader, None) is None
    return result


def read_cell(reader, length, outage):
    data = np.empty((len(SEEDS), T, len(METHODS), 10))
    delivered = np.empty((len(SEEDS), T), dtype=bool)
    baseline = np.empty((len(SEEDS), T))
    # The same fixed three-window lag applies to every retained source.
    banned = {
        "None": range(0),
        "Before": range(90, 96),
        "Start": range(96, 102),
        "After": range(102, 108),
    }[outage]
    for i, seed in enumerate(SEEDS):
        for t in range(T):
            s, n, p, tick, stable, arrived, frozen, *values = next(reader)
            assert (int(s), int(n), p, int(tick)) == (seed, length, outage, t)
            assert int(stable) == (START <= t % CYCLE < START + length)
            assert int(arrived) == (t >= 3 and (t - 3) % CYCLE not in banned)
            delivered[i, t] = int(arrived)
            baseline[i, t] = float(frozen)
            data[i, t] = np.asarray(values, dtype=float).reshape(len(METHODS), 10)
    return data, delivered, baseline


def pooled_summary(parts):
    # Aggregate within seed before resampling the same seeds for each contrast.
    risk = np.mean([p[0] for p in parts], axis=0)
    recovered = np.mean([p[1] for p in parts], axis=0)
    return {
        method: dict(
            worst16=risk[j].mean(),
            recovery_rate=recovered[j].mean(),
            worst16_delta=interval(risk[j] - risk[0]),
            recovery_rate_delta=interval(recovered[j] - recovered[0]),
        )
        for j, method in enumerate(METHODS)
    }


def paired_mechanisms(parts):
    worst, recovered = np.mean(parts, axis=0)
    # Four arms of the same 2×2 expiry experiment, all without probes.
    pairs = (
        ("deadline_without_adverse", "Deadline", "NoExpiry"),
        ("adverse_without_deadline", "Adverse", "NoExpiry"),
        ("deadline_with_adverse", "Both", "Adverse"),
        ("adverse_with_deadline", "Both", "Deadline"),
    )
    return {
        name: dict(
            worst16_delta=interval(
                worst[METHODS.index(on)] - worst[METHODS.index(off)]
            ),
            recovery_rate_delta=interval(
                recovered[METHODS.index(on)] - recovered[METHODS.index(off)]
            ),
        )
        for name, on, off in pairs
    }


def summarize(folder, metal_path=None):
    reader = rows(folder, "steps")
    cpu = timing(folder / "timing.csv")
    metal = timing(metal_path) if metal_path else None
    cells = {}
    paired = {}
    worlds = {}
    for length, outage in product(LENGTHS, OUTAGES):
        data, delivered, baseline = read_cell(reader, length, outage)
        if length in worlds:
            assert np.array_equal(worlds[length], baseline)
        else:
            worlds[length] = baseline
        mse, on, train, probe, deadline, adverse, written, restored, saved, scanned = (
            data.transpose(3, 2, 0, 1)
        )
        assert np.isfinite(data).all()
        assert np.array_equal(np.where(on, mse, baseline), mse)
        assert np.all(scanned == 16 * delivered)
        assert not np.any((train > 0) & (probe > 0))
        spent = 4 * train + (probe > 0)
        assert not spent[:, ~delivered].any()
        assert (spent.cumsum(axis=2) <= 3 * delivered.cumsum(axis=1)).all()
        assert not (written + restored + saved)[train == 0].any()
        assert not probe[:4].any()
        assert not deadline[[1, 3]].any()
        assert not adverse[[1, 2]].any()
        if outage == "None":
            assert not probe.any()
            assert all(np.array_equal(mse[0], variant) for variant in mse[4:])
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        kib = (written / 8 + 16 * (restored + saved)).sum(axis=2)
        methods = {}
        recovered = np.zeros((len(METHODS), len(SEEDS)))
        for j, name in enumerate(METHODS):
            wait = []
            for i in range(len(SEEDS)):
                for start in range(START, T, CYCLE):
                    latency, reached = first_three(
                        mse[j, i, start : start + length] <= 0.003
                    )
                    wait.append(latency)
                    recovered[j, i] += reached
            interval_wait = np.array(wait).reshape(-1, 4).mean(axis=1)
            methods[name] = dict(
                recovery=int(recovered[j].sum()),
                spells=len(wait),
                recovery_rate_delta=interval((recovered[j] - recovered[0]) / 4),
                censored_wait=interval_wait.mean(),
                mse=mse[j].mean(),
                worst16=worst[j].mean(),
                worst16_delta=interval(worst[j] - worst[0]),
                deadline=int(deadline[j].sum()),
                adverse=int(adverse[j].sum()),
                overlap=int((deadline[j] * adverse[j]).sum()),
                probes=int((probe[j] > 0).sum()),
                passed=int((probe[j] == 2).sum()),
                train=train[j].sum(axis=1).mean(),
                credits=spent[j].sum(axis=1).mean(),
                kib=kib[j].mean(),
                cpu_us=cpu[length, outage][:, j].mean(),
            )
            if metal:
                methods[name]["metal_us"] = metal[length, outage][:, j].mean()
        cells[f"{length}-{outage}"] = methods
        paired[length, outage] = (worst, recovered / 4)
    # Each stable length reuses the same underlying worlds where they overlap.
    for a, b in zip(LENGTHS, LENGTHS[1:]):
        offset = np.arange(T) % CYCLE
        changed = (START + a <= offset) & (offset < START + b)
        assert np.array_equal(worlds[a][:, ~changed], worlds[b][:, ~changed])
    assert next(reader, None) is None
    summary = dict(
        all=pooled_summary(list(paired.values())),
        short=pooled_summary([v for (n, _), v in paired.items() if n == 12]),
        with_outage=pooled_summary([v for (_, p), v in paired.items() if p != "None"]),
    )
    mechanism_effects = dict(
        all=paired_mechanisms(list(paired.values())),
        short=paired_mechanisms([v for (n, _), v in paired.items() if n == 12]),
        with_outage=paired_mechanisms(
            [v for (_, p), v in paired.items() if p != "None"]
        ),
    )
    return dict(summary=summary, mechanism_effects=mechanism_effects, cells=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    args = parser.parse_args()
    extra = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "steps") != digest(args.metal, "steps"):
            raise ValueError("CPU and Metal histories differ")
        extra = args.metal / "timing.csv"
        print("CPU and Metal histories match")
    result = summarize(args.cpu, extra if extra.exists() else None)
    (args.cpu / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for cell, methods in result["cells"].items():
        print(
            cell,
            {
                name: (v["recovery"], round(v["worst16"], 6))
                for name, v in methods.items()
            },
        )


if __name__ == "__main__":
    main()
