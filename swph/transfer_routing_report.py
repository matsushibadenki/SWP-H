"""Audit and summarize E28's proposed, accepted, and held weight transfers."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from .continual_report import digest, rows
from .renewal_report import interval, ready_interval
from .transplant_report import FRAMES, TEST, WRITES

OVERLAPS = ("Disjoint", "Mild", "Intermediate", "Strong")
PAIRS = (12, 24, 48)
NOISE = (0, 15, 30)
AXES = (4, 8)
CANDIDATES = ("Frozen", "Direct", "Permutation", "Orthogonal", "Oracle")
POLICIES = (
    "Frozen",
    "DirectGuard",
    "AlignGuard",
    "MinProbeGuard",
    "ConfidenceGuard",
    "ConfidenceBound",
    "OracleGuard",
)
GUARD = 16
MAX_RISK = 0.55
MIN_GAIN = 0.015
PROTECTED_LIMIT = 0.01
MEASURES = (
    "target_exact",
    "protected_exact",
    "target_mse",
    "protected_mse",
    "writes",
    "transfers",
    "false_approvals",
    "false_target",
    "false_protection",
    "copied",
    "permuted",
    "rotated",
    "uncertain",
    "guard_rejected",
    "protected_bound_rejected",
)


def cells():
    return product(FRAMES, OVERLAPS, PAIRS, NOISE, AXES)


def read_key(row):
    seed, frame, overlap, pairs, noise, axes, *values = row
    return (int(seed), frame, overlap, int(pairs), int(noise), int(axes)), values


def passes(data, n):
    acquired, retained, target_mse, protected_mse = data[:, :4].T
    target = (target_mse <= 0.95 * target_mse[0]) & (
        acquired >= acquired[0] + (5 * n + 99) // 100
    )
    protection = (protected_mse <= PROTECTED_LIMIT) & (
        retained + n // 100 >= retained[0]
    )
    return target, protection


def candidate_audit(fields):
    available, mean, upper, gain_direct, gain_permutation, protective_upper = fields[
        :, :6
    ].T
    guard = fields[:, 6:11]
    test = fields[:, 11:]
    assert np.isfinite(fields).all()
    assert available[[0, 1, 2, 4]].all() and np.isin(available, (0, 1)).all()
    assert (mean >= 0).all() and (mean <= upper).all()
    assert (guard[:, 3] <= protective_upper + 1e-10).all()
    for data, n in ((guard, GUARD), (test, TEST)):
        assert (data >= 0).all() and (data[:, :2] <= n).all()
        assert np.array_equal(data[:, :2], data[:, :2].astype(int))
        assert data[0, 1] == n
        assert np.isin(data[:, 4], (0, 1)).all()
        a, b = passes(data, n)
        assert np.array_equal(data[:, 4], a & b & available.astype(bool))

    ranked = [i for i in range(1, 4) if available[i]]
    alignment = min(ranked[1:], key=lambda i: (mean[i], i))
    any_map = min(ranked, key=lambda i: (mean[i], i))
    confident = 1
    for i in ranked[1:]:
        if (gain_direct[i] if confident == 1 else gain_permutation[i]) > MIN_GAIN:
            confident = i
    if upper[confident] > MAX_RISK:
        confident = 0
    return (0, 1, alignment, any_map, confident, confident, 4), guard, test


def add_trial(trial_rows, key, fields):
    proposals, guard, tests = candidate_audit(fields)
    learned_target, holds_protection = passes(tests, TEST)
    collected = []
    for policy, proposal in zip(POLICIES, proposals):
        row_key, values = read_key(next(trial_rows))
        assert row_key == key and values[0] == policy
        _, proposed, selected, status, writes, bad, *scored = values
        assert proposed == (CANDIDATES[proposal] if proposal else "None")
        committed = proposal > 0 and guard[proposal, 4] == 1
        reason = "Commit" if committed else "Guard"
        if proposal == 0:
            reason = "Frozen" if policy == "Frozen" else "Uncertain"
        if (
            policy == "ConfidenceBound"
            and committed
            and fields[proposal, 5] > PROTECTED_LIMIT
        ):
            committed = False
            reason = "ProtectedRisk"
        i = proposal if committed else 0
        false = committed and tests[i, 4] == 0
        assert selected == CANDIDATES[i] and status == reason
        assert int(writes) == (WRITES if committed else 0) and int(bad) == false
        assert np.array_equal(np.asarray(scored, dtype=float), tests[i])
        collected.append(
            (
                tests[i, 0] / TEST,
                tests[i, 1] / TEST,
                tests[i, 2],
                tests[i, 3],
                int(writes),
                committed,
                false,
                committed and not learned_target[i],
                committed and not holds_protection[i],
                i == 1,
                i == 2,
                i == 3,
                reason == "Uncertain",
                reason == "Guard",
                reason == "ProtectedRisk",
            )
        )
    extra = np.array(
        [
            float(tests[1:4, 4].any()),
            tests[4, 0] / TEST,
            tests[4, 1] / TEST,
            tests[4, 3],
            tests[4, 4],
        ]
    )
    return collected, extra


def read_data(folder, seeds):
    candidate_rows = rows(folder, "candidates")
    trial_rows = rows(folder, "trials")
    data, extras = {}, {}
    for cell in cells():
        policies, diagnostics = [], []
        for seed in seeds:
            key = (seed, *cell)
            fields = np.empty((len(CANDIDATES), 16))
            for i, label in enumerate(CANDIDATES):
                row_key, values = read_key(next(candidate_rows))
                assert row_key == key and values[0] == label
                fields[i] = values[1:]
            trial, extra = add_trial(trial_rows, key, fields)
            policies.append(trial)
            diagnostics.append(extra)
        data[cell] = np.asarray(policies)
        extras[cell] = np.asarray(diagnostics)
    assert next(candidate_rows, None) is None and next(trial_rows, None) is None
    return data, extras


def timing(path, seeds):
    times = []
    with path.open() as stream:
        reader = csv.reader(stream)
        assert next(reader)[6:] == ["fit_ns", "guard_ns", "test_ns"]
        for cell in cells():
            for seed in seeds:
                key, ns = read_key(next(reader))
                assert key == (seed, *cell)
                times.append([int(x) for x in ns])
        assert next(reader, None) is None
    values = np.asarray(times, dtype=float) / 1000.0
    return dict(zip(("fit_us", "guard_us", "test_us"), np.median(values, axis=0)))


def summarize(data, extras, draws):
    trial_count = data.shape[0] * data.shape[1]
    by_seed = data.sum(axis=0)
    metrics = {}
    for name, local in zip(POLICIES, by_seed.transpose(1, 0, 2)):
        score = dict(zip(MEASURES, local.sum(axis=0) / trial_count))
        count = local[:, MEASURES.index("transfers")].astype(int)
        bad = local[:, MEASURES.index("false_approvals")].astype(int)
        for i in range(5, len(MEASURES)):
            score[MEASURES[i]] = int(local[:, i].sum())
        score["transfer_rate"] = count.sum() / trial_count
        score["false_approval_per_trial"] = bad.sum() / trial_count
        score["false_approval_among_transfers_95"] = (
            ready_interval(bad, count, draws) if count.any() else None
        )
        metrics[name] = score
    diff = {}
    for a, b in (
        ("ConfidenceGuard", "DirectGuard"),
        ("ConfidenceGuard", "MinProbeGuard"),
        ("ConfidenceBound", "ConfidenceGuard"),
    ):
        x = (
            by_seed[:, POLICIES.index(a)] - by_seed[:, POLICIES.index(b)]
        ) / data.shape[0]
        diff[f"{a}-{b}"] = {
            metric: interval(x[:, MEASURES.index(metric)], draws)
            for metric in (
                "target_exact",
                "protected_exact",
                "protected_mse",
                "writes",
                "transfers",
                "false_approvals",
            )
        }
    return {
        "trials": trial_count,
        "policies": metrics,
        "paired_difference_95": diff,
        "diagnostics": dict(
            zip(
                (
                    "any_candidate_passed_hidden_test",
                    "oracle_target_exact",
                    "oracle_protected_exact",
                    "oracle_protected_mse",
                    "oracle_passed_hidden_test",
                ),
                extras.mean(axis=(0, 1)),
            )
        ),
    }


def report(folder, metal_timing, seeds):
    data, extras = read_data(folder, seeds)
    draws = np.random.default_rng(28).integers(len(seeds), size=(5000, len(seeds)))
    groups = {"All": list(data)}
    for axis, values in enumerate((FRAMES, OVERLAPS, PAIRS, NOISE, AXES)):
        for value in values:
            groups[f"{axis}_{value}"] = [cell for cell in data if cell[axis] == value]
    for overlap in OVERLAPS:
        groups[f"Rotated_{overlap}"] = [
            cell for cell in data if cell[0] == "Rotated" and cell[1] == overlap
        ]
    groups["Rotated_12_30"] = [
        cell for cell in data if cell[0] == "Rotated" and cell[2:4] == (12, 30)
    ]
    results = {
        label: summarize(
            np.stack([data[cell] for cell in chosen]),
            np.stack([extras[cell] for cell in chosen]),
            draws,
        )
        for label, chosen in groups.items()
    }
    cell_outcomes = {
        "/".join(map(str, cell)): {
            policy: {
                "transferred": int(values[:, i, 5].sum()),
                "false_approvals": int(values[:, i, 6].sum()),
                "target_exact": values[:, i, 0].mean(),
                "protected_exact": values[:, i, 1].mean(),
                "protected_mse": values[:, i, 3].mean(),
            }
            for i, policy in enumerate(POLICIES)
        }
        for cell, values in data.items()
    }
    return {
        "guard_sequences": GUARD,
        "test_sequences": TEST,
        "write_limit": WRITES,
        "groups": results,
        "cell_outcomes": cell_outcomes,
        "median_experiment_timing": {
            "cpu": timing(folder / "timing.csv", seeds),
            "metal": timing(metal_timing, seeds) if metal_timing.is_file() else None,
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
        for name in ("candidates", "trials"):
            if digest(args.cpu, name) != digest(args.metal, name):
                raise ValueError(f"CPU and Metal {name} histories differ")
        print("CPU and Metal candidate and policy histories match")
        metal_timing = args.metal / "timing.csv"
    seeds = range(53000, 53008) if args.pilot else range(54000, 54064)
    summary = report(args.cpu, metal_timing, seeds)
    (args.cpu / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for name, result in summary["groups"]["All"]["policies"].items():
        print(
            name, result["transfers"], result["false_approvals"], result["target_exact"]
        )


if __name__ == "__main__":
    main()
