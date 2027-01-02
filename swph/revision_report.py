"""Audit E29 and compare correction, abstention, and retention at equal budgets."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from .continual_report import digest, rows
from .renewal_report import ready_interval

CASES = ("Wrong", "Changed", "InsufficientTrue", "InsufficientFalse", "Stable")
COPIES = ("None", "Within", "Shared")
DELAYS = ("Prompt", "Mixed")
MISSING = (0, 25)
NOISE = (5, 20, 35)
METHODS = ("Frozen", "Majority", "Scoped", "ScopedFresh", "Deduplicated", "Independent")
WINDOWS = 48
CHANGE = 18
SCOPES = 3
OBSERVE = 12
VERIFY = 6
INITIAL = 3


def cells():
    return product(CASES, COPIES, DELAYS, MISSING, NOISE)


def read_cell(stream, cell, seeds):
    raw = np.empty((len(seeds), WINDOWS, 4 + len(METHODS) * 10), dtype=np.int16)
    for i, seed in enumerate(seeds):
        for t, line in enumerate(raw[i]):
            s, case, copies, delay, missing, noise, tick, *values = next(stream)
            assert (
                int(s),
                case,
                copies,
                delay,
                int(missing),
                int(noise),
                int(tick),
            ) == (
                seed,
                *cell,
                t,
            )
            line[:] = values
    return raw


def audit(raw, case):
    n = len(raw)
    truth, observed, verified, independent_current = raw[:, :, :4].transpose(2, 0, 1)
    fields = raw[:, :, 4:].reshape(n, WINDOWS, len(METHODS), 10)
    (
        seen,
        count,
        guard,
        validations,
        shared,
        decision,
        mask,
        revisions,
        adopted,
        roots,
    ) = fields.transpose(3, 0, 1, 2)
    t = np.arange(WINDOWS)
    wrong = np.full(WINDOWS, case in ("Wrong", "InsufficientFalse"), dtype=int)
    if case == "Changed":
        wrong[t >= CHANGE] = 1
    assert (truth == INITIAL - wrong).all()
    assert ((0 <= observed) & (observed <= OBSERVE)).all()
    assert ((0 <= verified) & (verified <= VERIFY)).all()
    assert ((0 <= count) & (count <= observed[:, :, None])).all()
    assert ((0 <= validations) & (validations + shared <= verified[:, :, None])).all()
    assert (np.abs(seen) <= count).all() and (np.abs(guard) <= validations).all()
    assert not np.any((seen + count) % 2) and not np.any((guard + validations) % 2)
    assert (shared[:, :, :-1] == 0).all()
    assert (independent_current <= validations[:, :, -1]).all()
    assert (
        np.isin(mask, range(1 << SCOPES)).all() and np.isin(decision, (0, 1, 2)).all()
    )
    assert np.array_equal(fields[:, :, 0, :5], fields[:, :, 1, :5])
    assert (mask[:, :, 0] == INITIAL).all()

    scope = 1 << (t % SCOPES)[None, :, None]
    before = np.concatenate(
        (np.full((n, 1, len(METHODS)), INITIAL), mask[:, :-1]), axis=1
    )
    candidate = np.sign(seen)
    allowed = (
        (count >= 3)
        & (validations >= 2)
        & (np.abs(seen) >= 2)
        & (guard * candidate >= 2)
    )
    agrees = ((before & scope) != 0) == (candidate > 0)
    expected = np.where(allowed, np.where(agrees, 1, 2), 0)
    expected[:, :, 0] = 1
    assert np.array_equal(expected, decision)
    assert np.array_equal(before ^ mask, np.where(decision == 2, scope, 0))

    for j in range(SCOPES):
        turns = slice(j, None, SCOPES)
        edited = decision[:, turns] == 2
        assert np.array_equal(revisions[:, turns], edited.cumsum(axis=1))
        assert np.array_equal(
            adopted[:, turns],
            np.maximum.accumulate(
                np.where(edited, t[turns][None, :, None] + 1, 0), axis=1
            ),
        )
    assert ((roots >= 0) & (roots <= VERIFY)).all()
    assert not ((decision == 2) & (roots == 0)).any()
    assert not ((decision[:, :, -1] == 2) & (roots[:, :, -1] < 2)).any()
    return truth, observed, verified, independent_current, before, mask, decision


def evaluate(raw, case):
    truth, observed, verified, ready, before, after, decision = audit(raw, case)
    t = np.arange(WINDOWS)
    focus = t % SCOPES == 0
    scope = (1 << (t % SCOPES))[None, :, None]
    before_error = before ^ truth[:, :, None]
    after_error = after ^ truth[:, :, None]
    right_before = before_error & scope == 0
    edits = decision == 2
    holds = decision == 0
    kept = (after_error & 2 == 0).astype(int) + (after_error & 4 == 0)
    focus_correct = (after_error & 1) == 0
    n, _, methods = after.shape

    def count(hits, denominator):
        totals = hits.sum(axis=1)
        return totals, np.broadcast_to(denominator, totals.shape)

    measures = {
        "focus_terminal_correct": count(focus_correct[:, -1:], 1),
        "false_rejection_rate": count(edits & right_before, right_before.sum(axis=1)),
        "false_revisions_per_window": count(edits & right_before, WINDOWS),
        "hold_rate": count(holds, WINDOWS),
        "focus_hold_rate": count(holds[:, focus], int(focus.sum())),
        "protected_retention": count(kept, 2 * WINDOWS),
        "protected_both_retained": count(kept == 2, WINDOWS),
        "window_revision_rate": count(edits, WINDOWS),
        "focus_ever_revised": count(edits[:, focus].any(axis=1)[:, None, :], 1),
    }
    if case in ("Wrong", "Changed"):
        onset = CHANGE if case == "Changed" else 0
        regressed = ~focus_correct[:, onset:]
        measures["correction_rate"] = count(focus_correct[:, -1:], 1)
        measures["focus_accuracy_after_onset"] = count(
            focus_correct[:, onset:], WINDOWS - onset
        )
        end_error = np.where(regressed, t[onset:][None, :, None] + 1, onset).max(axis=1)
        measures["correction_wait_from_onset"] = (
            end_error - onset,
            np.ones((n, methods)),
        )
        sent = (t >= onset) & focus & (ready >= 2)
        can_measure = sent.any(axis=1)
        first = sent.argmax(axis=1)[:, None]
        wait = np.maximum(0, end_error - first)
        measures["correction_wait_from_independent_evidence"] = (
            wait * can_measure[:, None],
            np.broadcast_to(can_measure[:, None], wait.shape),
        )
    return measures, (observed.sum(), verified.sum())


def read_study(folder, seeds):
    stream = rows(folder, "steps")
    data, budgets, twins = {}, {}, {}
    for cell in cells():
        raw = read_cell(stream, cell, seeds)
        data[cell], budgets[cell] = evaluate(raw, cell[0])
        if cell[0] == "InsufficientTrue":
            twins[cell[1:]] = raw[:, :, 1:].copy()
        if cell[0] == "InsufficientFalse":
            assert np.array_equal(twins.pop(cell[1:]), raw[:, :, 1:])
    assert next(stream, None) is None and not twins
    return data, budgets


def difference(numer, denom, a, b, draws):
    if not denom[:, a].any() or not denom[:, b].any():
        return None
    totals = denom[draws].sum(axis=1)
    valid = (totals[:, a] > 0) & (totals[:, b] > 0)
    selection = [a, b]
    samples = (
        numer[:, selection][draws[valid]].sum(axis=1) / totals[valid][:, selection]
    )
    lo, hi = np.quantile(samples[:, 0] - samples[:, 1], (0.025, 0.975))
    mean = numer[:, selection].sum(axis=0) / denom[:, selection].sum(axis=0)
    return [mean[0] - mean[1], lo, hi]


def summarize(cells_, data, budgets, seeds, draws):
    methods = {name: {} for name in METHODS}
    contrasts = {
        f"Independent-{b}": {}
        for b in ("Majority", "Scoped", "ScopedFresh", "Deduplicated")
    }
    metric_names = sorted({metric for cell in cells_ for metric in data[cell]})
    for metric in metric_names:
        samples = [data[cell][metric] for cell in cells_ if metric in data[cell]]
        numer = np.sum([part[0] for part in samples], axis=0)
        denom = np.sum([part[1] for part in samples], axis=0)
        for i, name in enumerate(METHODS):
            n, d = numer[:, i], denom[:, i]
            methods[name][metric] = {
                "total": int(n.sum()),
                "denominator": int(d.sum()),
                "estimate_95": ready_interval(n, d, draws) if d.any() else None,
            }
        for b, destination in zip(
            ("Majority", "Scoped", "ScopedFresh", "Deduplicated"), contrasts.values()
        ):
            destination[metric] = difference(
                numer, denom, len(METHODS) - 1, METHODS.index(b), draws
            )
    windows = len(cells_) * len(seeds) * WINDOWS
    counts = np.sum([budgets[cell] for cell in cells_], axis=0)
    return {
        "conditions": len(cells_),
        "series": len(cells_) * len(seeds),
        "windows": windows,
        "raw_observations_per_window": counts[0] / windows,
        "raw_verification_per_window": counts[1] / windows,
        "methods": methods,
        "paired_difference_95": contrasts,
    }


def timing(path, seeds):
    times = []
    with path.open() as stream:
        reader = csv.reader(stream)
        names = next(reader)[5:]
        assert names == ["prepare_ns", "score_ns", "revision_ns"]
        for cell in cells():
            case, copies, delay, missing, noise, *values = next(reader)
            assert (case, copies, delay, int(missing), int(noise)) == cell
            times.append([int(x) for x in values])
        assert next(reader, None) is None
    normalized = np.asarray(times) / (1000 * len(seeds) * WINDOWS)
    return dict(
        zip(("prepare_us", "score_us", "revision_us"), np.median(normalized, axis=0))
    )


def report(folder, metal_time, seeds):
    data, budgets = read_study(folder, seeds)
    draws = np.random.default_rng(29).integers(len(seeds), size=(5000, len(seeds)))
    groups = {"All": list(data)}
    for axis, values in enumerate((CASES, COPIES, DELAYS, MISSING, NOISE)):
        for value in values:
            groups[f"{axis}_{value}"] = [cell for cell in data if cell[axis] == value]
    for case, copies in product(CASES, COPIES):
        groups[f"{case}_{copies}"] = [
            cell for cell in data if cell[:2] == (case, copies)
        ]
    groups["Shared_Mixed_25"] = [
        cell for cell in data if cell[1:4] == ("Shared", "Mixed", 25)
    ]
    groups["Correctable"] = [cell for cell in data if cell[0] in ("Wrong", "Changed")]
    groups["Insufficient"] = [
        cell for cell in data if cell[0].startswith("Insufficient")
    ]
    return {
        "budget": {
            "observations_per_window": OBSERVE,
            "verification_per_window": VERIFY,
            "max_revisions_per_window": 1,
        },
        "timing_median_per_window": {
            "cpu": timing(folder / "timing.csv", seeds),
            "metal": timing(metal_time, seeds) if metal_time.is_file() else None,
        },
        "groups": {
            label: summarize(group, data, budgets, seeds, draws)
            for label, group in groups.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    metal_time = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "steps") != digest(args.metal, "steps"):
            raise ValueError("CPU and Metal revision histories differ")
        print("CPU and Metal evidence and revision histories match")
        metal_time = args.metal / "timing.csv"
    seeds = range(55000, 55008) if args.pilot else range(56000, 56064)
    summary = report(args.cpu, metal_time, seeds)
    (args.cpu / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for name, study in (
        ("correction_rate", "Correctable"),
        ("focus_hold_rate", "Insufficient"),
        ("false_rejection_rate", "All"),
        ("protected_retention", "All"),
    ):
        values = summary["groups"][study]["methods"]
        print(
            name, {method: values[method][name]["estimate_95"][0] for method in METHODS}
        )


if __name__ == "__main__":
    main()
