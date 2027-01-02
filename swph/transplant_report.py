"""Summarize the E27 equal-write synthetic weight transfer experiment."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from .continual_report import digest, rows
from .renewal_report import interval

FRAMES = ("Shared", "Permuted", "Rotated")
PAIRS = (16, 64, 256)
NOISE = (0, 10, 30)
MISSING = (0, 50)
METHODS = ("Frozen", "Direct", "Random", "Aligned", "Ridge", "Oracle")
METRICS = (
    "target_exact",
    "protected_exact",
    "target_mse",
    "protected_mse",
    "alignment_mse",
    "writes",
    "target_sites",
    "protected_sites",
    "fallback_rate",
    "guard_pass_rate",
    "guard_pass_and_test_fail_rate",
)
GUARD = 128
TEST = 256
WRITES = 8


def cells():
    return product(FRAMES, PAIRS, NOISE, MISSING)


def audit_fields(fields):
    (
        writes,
        target_sites,
        protected_sites,
        guard_target,
        guard_protected,
        test_target,
        test_protected,
        guard_target_mse,
        guard_protected_mse,
        target_mse,
        protected_mse,
        alignment_mse,
        fallback,
        guard_pass,
    ) = fields.transpose(2, 0, 1)
    assert np.isfinite(fields).all() and (fields >= 0).all()
    assert (writes[:, 0] == 0).all() and (writes[:, 1:] == WRITES).all()
    assert ((target_sites + protected_sites) <= writes).all()
    assert (guard_target <= GUARD).all() and (guard_protected <= GUARD).all()
    assert (test_target <= TEST).all() and (test_protected <= TEST).all()
    assert np.isin(fallback, (0, 1)).all() and not (fallback[:, [0, 1, 2, 4, 5]]).any()
    assert np.isin(guard_pass, (0, 1)).all()
    assert (guard_protected[:, 0] == GUARD).all() and (
        test_protected[:, 0] == TEST
    ).all()
    assert (protected_mse[:, 0] == 0).all()
    assert (target_sites[:, -1] == WRITES).all() and (test_target[:, -1] == TEST).all()
    assert (target_mse[:, -1] < 1e-9).all() and (protected_mse[:, -1] == 0).all()
    expected = (
        (guard_target_mse <= 0.95 * guard_target_mse[:, :1])
        & (guard_protected + GUARD // 100 >= guard_protected[:, :1])
        & (guard_protected_mse <= 0.01)
    )
    assert np.array_equal(guard_pass, expected)
    test_ok = (
        (target_mse <= 0.95 * target_mse[:, :1])
        & (test_protected + TEST // 100 >= test_protected[:, :1])
        & (protected_mse <= 0.01)
    )
    output = np.stack(
        (
            test_target / TEST,
            test_protected / TEST,
            target_mse,
            protected_mse,
            alignment_mse,
            writes,
            target_sites,
            protected_sites,
            fallback,
            guard_pass,
            guard_pass.astype(bool) & ~test_ok,
        ),
        axis=2,
    )
    return output


def read_trials(folder, seeds):
    data = {}
    stream = rows(folder, "trials")
    for cell in cells():
        fields = np.empty((len(seeds), len(METHODS), 14))
        for i, seed in enumerate(seeds):
            for j, method in enumerate(METHODS):
                s, frame, pairs, noise, missing, label, *values = next(stream)
                assert (int(s), frame, int(pairs), int(noise), int(missing), label) == (
                    seed,
                    *cell,
                    method,
                )
                fields[i, j] = values
        values = audit_fields(fields)
        if cell[0] == "Shared":
            assert np.array_equal(values[:, 1], values[:, 5])
        data[cell] = values
    assert next(stream, None) is None
    return data


def read_timing(path, seeds):
    timings = {}
    with path.open() as stream:
        reader = csv.reader(stream)
        fields = next(reader)[5:]
        assert fields == ["fit_ns", "patch_ns", "score_ns"]
        for cell in cells():
            times = []
            for seed in seeds:
                s, frame, pairs, noise, missing, *values = next(reader)
                assert (int(s), frame, int(pairs), int(noise), int(missing)) == (
                    seed,
                    *cell,
                )
                times.append([int(t) for t in values])
            timings[cell] = np.asarray(times, dtype=float) / 1000.0
        assert next(reader, None) is None
    return timings


def timing_summary(timings):
    times = np.concatenate(tuple(timings))
    median = np.median(times, axis=0)
    return dict(
        zip(("fit_us", "patch_us", "score_us"), median),
        total_us=np.median(times.sum(axis=1)),
    )


def summarize(groups, draws):
    # Keep all conditions with the same circuit seed in the same draw.
    sample = np.stack(groups)
    seed_means = sample.mean(axis=0)
    scores = seed_means.mean(axis=0)
    comparisons = {}
    for a, b in (("Aligned", "Direct"), ("Aligned", "Random"), ("Aligned", "Frozen")):
        delta = seed_means[:, METHODS.index(a), :] - seed_means[:, METHODS.index(b), :]
        comparisons[f"{a}-{b}"] = {
            metric: interval(delta[:, i], draws) for i, metric in enumerate(METRICS[:4])
        }
    return {
        "conditions": len(groups),
        "trials_per_method": len(groups) * len(seed_means),
        "methods": {
            name: dict(zip(METRICS, row)) for name, row in zip(METHODS, scores)
        },
        "paired_difference_95": comparisons,
    }


def report(folder, metal_timing, seeds):
    data = read_trials(folder, seeds)
    cpu = read_timing(folder / "timing.csv", seeds)
    gpu = read_timing(metal_timing, seeds) if metal_timing.is_file() else None
    draws = np.random.default_rng(27).integers(len(seeds), size=(5000, len(seeds)))
    groups = {frame: [cell for cell in data if cell[0] == frame] for frame in FRAMES}
    groups["all"] = list(data)
    return {
        "test_sequences_per_trial": TEST,
        "guard_sequences_per_trial": GUARD,
        "persistent_write_slots": WRITES,
        "bits_per_weight": 32,
        "frames": {
            name: summarize([data[cell] for cell in selected], draws)
            for name, selected in groups.items()
        },
        "cells": {
            f"{frame}/{pairs}/{noise}/{missing}": summarize([values], draws)
            for (frame, pairs, noise, missing), values in data.items()
        },
        "timing_medians": {
            "cpu": timing_summary(cpu.values()),
            "metal": timing_summary(gpu.values()) if gpu else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    metal_timing = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "trials") != digest(args.metal, "trials"):
            raise ValueError("CPU and Metal transfer histories differ")
        print("CPU and Metal transfer histories match")
        metal_timing = args.metal / "timing.csv"
    seeds = range(51000, 51008) if args.pilot else range(52000, 52064)
    summary = report(args.cpu, metal_timing, seeds)
    (args.cpu / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for frame in FRAMES:
        scores = summary["frames"][frame]["methods"]
        print(
            frame,
            {
                name: (scores[name]["target_exact"], scores[name]["protected_exact"])
                for name in METHODS
            },
        )


if __name__ == "__main__":
    main()
