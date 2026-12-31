"""E14 paired recovery, worst rolling error and equal-budget audit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .coverage_report import detections
from .recovery_report import first_three

SEEDS = range(23000, 23032)
CONDITIONS = (
    "MixedLag",
    "ShortLag",
    "ShortOutage",
    "ShortMissing",
    "SparseBlind",
    "SparseShared",
)
METHODS = (
    "Rotate",
    "Expiry",
    "Persistence",
    "Validation",
    "ExpiryPersistence",
    "Combined",
)
T = 512
DRAWS = np.random.default_rng(14).integers(len(SEEDS), size=(5000, len(SEEDS)))


def interval(delta):
    lo, hi = np.quantile(delta[DRAWS].mean(axis=1), [0.025, 0.975])
    return [delta.mean(), lo, hi]


def timing(path):
    with path.open() as f:
        reader = csv.reader(f)
        next(reader)
        result = {}
        for condition in CONDITIONS:
            values = []
            for seed in SEEDS:
                s, c, *ns = next(reader)
                assert (int(s), c) == (seed, condition)
                values.append([int(n) / T / 1000 for n in ns])
            result[condition] = np.array(values).mean(axis=0)
        assert next(reader, None) is None
    return result


def read_steps(reader, condition):
    data = np.empty((len(SEEDS), T, len(METHODS), 8))
    masks = np.empty((len(SEEDS), T, len(METHODS), 4), dtype=np.uint64)
    target = np.empty((len(SEEDS), T), dtype=np.uint64)
    source = np.full((len(SEEDS), T), -1, dtype=int)
    frozen = np.empty((len(SEEDS), T))
    spells = []
    for i, seed in enumerate(SEEDS):
        end = 0
        last = -1
        for t in range(T):
            s, c, tick, fast, start, stop, src, loss, truth, *fields = next(reader)
            assert (int(s), c, int(tick)) == (seed, condition, t)
            if t == end:
                assert int(start) == t
                end = int(stop)
                segment = fast, start, stop
                if fast == "0":
                    spells.append((i, t, end))
            assert segment == (fast, start, stop) and t < end <= T
            if src:
                stamp = int(src)
                assert last < stamp <= t and (
                    t - stamp <= 6 if condition == "ShortMissing" else t - stamp == 3
                )
                if condition == "ShortOutage":
                    assert not 105 <= stamp % 128 < 111
                source[i, t] = stamp
                last = stamp
            frozen[i, t] = float(loss)
            target[i, t] = int(truth, 16)
            assert len(fields) == len(METHODS) * 12
            for j in range(len(METHODS)):
                row = fields[j * 12 : (j + 1) * 12]
                data[i, t, j] = row[:8]
                masks[i, t, j] = [int(x, 16) for x in row[8:]]
        assert end == T
    return data, masks, target, source, frozen, spells


def summarize(folder, metal_path=None):
    reader = rows(folder, "steps")
    cpu = timing(folder / "timing.csv")
    metal = timing(metal_path) if metal_path else None
    result = {}
    for condition in CONDITIONS:
        data, masks, target, source, frozen, spells = read_steps(reader, condition)
        mse, on, train, validation, expired, written, restored, saved = data.transpose(
            3, 2, 0, 1
        )
        scanned, compared, detected, confirmed = masks.transpose(3, 2, 0, 1)
        arrived = source >= 0
        assert np.isfinite(data).all()
        assert (mse == np.where(on, mse, frozen)).all()
        assert not masks[~arrived].any()
        assert not (compared & ~scanned).any()
        assert not (detected & ~compared).any()
        assert not (confirmed & ~detected).any()
        assert not (train * validation).any()
        spent = train + (validation > 0)
        assert not spent[:, ~arrived].any()
        assert not (written + restored + saved)[train == 0].any()
        assert (4 * spent.cumsum(axis=2) <= 3 * arrived.cumsum(axis=1)).all()
        scans = np.vectorize(lambda x: int(x).bit_count(), otypes=[int])(scanned)
        assert (scans == arrived * 16).all() and (scanned == scanned[0]).all()
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        kib = (written / 8 + 16 * (restored + saved)).sum(axis=2)
        methods = {}
        for j, name in enumerate(METHODS):
            hits = np.zeros(len(SEEDS))
            delays = []
            for i, start, end in spells:
                wait, passed = first_three(mse[j, i, start:end] <= 0.003)
                hits[i] += passed
                delays.append(wait)
            if j == 0:
                baseline = hits
            entry = dict(
                mse=mse[j].mean(),
                worst16=worst[j].mean(),
                worst16_delta=interval(worst[j] - worst[0]),
                recovery=int(hits.sum()),
                spells=len(spells),
                recovery_rate_delta=interval((hits - baseline) / 4),
                censored_wait=np.mean(delays),
                cpu_us=cpu[condition][j],
                kib=kib[j].mean(),
                train=train[j].sum(axis=1).mean(),
                checks=int((validation[j] > 0).sum()),
                passed=int((validation[j] == 2).sum()),
                expired=int(expired[j].sum()),
                used=on[j].mean(),
            )
            if metal:
                entry["metal_us"] = metal[condition][j]
            if condition.startswith("Sparse"):
                entry["first4"] = detections(masks[:, :, j, :3], target, source, spells)
                entry["first8"] = detections(
                    masks[:, :, j, :3], target, source, spells, horizon=8
                )
                entry["confirmed_banks"] = sum(
                    int(x).bit_count() for x in confirmed[j].flat
                )
            methods[name] = entry
        result[condition] = dict(frozen=frozen.mean(), methods=methods)
    assert next(reader, None) is None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    args = parser.parse_args()
    metal = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "steps") != digest(args.metal, "steps"):
            raise ValueError("CPU and Metal histories differ")
        metal = args.metal / "timing.csv"
        print("CPU and Metal histories match")
    report = summarize(args.cpu, metal if metal.exists() else None)
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for condition, row in report.items():
        print(
            condition,
            {
                m: (v["recovery"], round(v["worst16"], 6))
                for m, v in row["methods"].items()
            },
        )


if __name__ == "__main__":
    main()
