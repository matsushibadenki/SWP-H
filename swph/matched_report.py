"""Paired evaluation of shared-bank comparisons and unnecessary switches."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .batch_report import DELAYS, SHARINGS, audit_budget, report_metrics
from .continual_report import digest, rows
from .gap_report import OUTAGES, evaluate_recovery
from .holdout_report import CYCLE, WINDOWS, stable_length
from .renewal_report import Study, ready_interval
from .resume_report import stable_start

TRANSITIONS = ("NoStep", "Step")
STUDY = Study(
    range(42000, 42032),
    ("Oldest", "Conditional", "CommonRates", "Common"),
    ((1, 0), (2, 1), (3, 0), (3, 1), (3, 2)),
    4,
    23,
)
RETENTION = Study(
    range(44000, 44032),
    ("Oldest", "Conditional", "Common", "Retain", "Guard"),
    ((1, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3)),
    5,
    24,
)
RETENTION_COUNTS = (
    "temporal_choices",
    "temporal_live_candidate",
    "temporal_older_covers_later",
    "blocked_by_candidate",
    "blocked_by_older_horizon",
)
SWITCH_COUNTS = (
    "no_step_choices",
    "false_switches",
    "false_signal_switches",
    "step_choices",
    "true_switches",
    "true_signal_switches",
    "no_step_signals",
    "step_signals",
    "common_no_step_choices",
    "common_false_switches",
    "common_step_choices",
    "common_true_switches",
)
BLOCKED_SWITCH_COUNTS = (
    "blocked_no_step",
    "blocked_step",
    "blocked_common_step",
)


def transport(seed, outage, delay):
    offset, length = OUTAGES[outage]
    sources = np.full((WINDOWS, 3), -1, dtype=int)
    previous = -1
    for source in range(WINDOWS):
        cycle, local = divmod(source, CYCLE)
        start = stable_start(seed, cycle)
        if start + offset <= local < start + offset + length:
            continue
        fall = start - 1 + (seed + cycle) % 3
        high = 4 + (seed // 3 + cycle) % 3
        lag = 3 if delay == "Fixed3" else (high if fall - 32 <= local < fall else 1)
        arrival = max(previous, source + lag)
        if arrival < WINDOWS and sources[arrival, -1] >= 0:
            arrival += 1
        if arrival >= WINDOWS:
            break
        sources[arrival, (sources[arrival] >= 0).sum()] = source
        previous = arrival
    return sources


def read_cell(reader, cell, study, retention=False):
    shape = (len(study.seeds), WINDOWS)
    width = 12 if retention else 10
    data = np.empty((*shape, len(study.methods), width))
    frozen = np.empty(shape)
    sources = np.empty((*shape, 3), dtype=int)
    for i, seed in enumerate(study.seeds):
        sources[i] = transport(seed, *cell[:2])
        for t in range(WINDOWS):
            s, outage, delay, sharing, transition, tick, anchor, *values = next(reader)
            assert (int(s), outage, delay, sharing, transition, int(tick)) == (
                seed,
                *cell,
                t,
            )
            assert tuple(map(int, values[:3])) == tuple(sources[i, t])
            frozen[i, t] = float(anchor)
            data[i, t] = np.asarray(values[3:], dtype=float).reshape(
                len(study.methods), width
            )
    return data, frozen, sources


def read_timing(path, seeds):
    result = {}
    with path.open() as stream:
        reader = csv.reader(stream)
        next(reader)
        for cell in product(OUTAGES, DELAYS, SHARINGS, TRANSITIONS):
            times = []
            for seed in seeds:
                s, outage, delay, sharing, transition, *ns = next(reader)
                assert (int(s), outage, delay, sharing, transition) == (seed, *cell)
                times.append(np.asarray(ns, dtype=float) / (1000 * WINDOWS))
            result[cell] = np.mean(times, axis=0)
        assert next(reader, None) is None
    return result


def switch_counts(oldest, trained, latest, signals, study, transition, blocked=None):
    choice = oldest >= 0
    switched = choice & (trained == latest)
    local = np.zeros_like(choice)
    step = np.zeros_like(choice)
    for i, seed in enumerate(study.seeds):
        for cycle in range(WINDOWS // CYCLE):
            start = cycle * CYCLE + stable_start(seed, cycle)
            end = start + stable_length(seed, cycle)
            valid = choice[:, i] & (oldest[:, i] >= start - 8) & (latest[i] < end)
            local[:, i] |= valid
            if transition == "Step":
                step[:, i] |= valid & (oldest[:, i] < start) & (latest[i] >= start)
    no_step = local & ~step
    # Evaluate matched opportunities separately, so differing admission and
    # budget histories cannot change the comparison's denominator.
    shared_pair = choice.all(axis=0) & (oldest == oldest[:1]).all(axis=0)
    common_no_step = no_step & shared_pair
    common_step = step & shared_pair
    decisive = np.isin(signals, (5, 6))
    scored = (
        no_step,
        no_step & switched,
        no_step & switched & decisive,
        step,
        step & switched,
        step & switched & decisive,
        no_step & (signals & 4 != 0),
        step & (signals & 4 != 0),
        common_no_step,
        common_no_step & switched,
        common_step,
        common_step & switched,
    )
    if blocked is not None:
        scored += (no_step & blocked, step & blocked, common_step & blocked)
    return np.stack([ok.sum(axis=2) for ok in scored], axis=2)


def add_switch_metrics(out, counts, study, draws):
    for j, name in enumerate(study.methods):
        out["methods"][name].update(
            dict(
                zip(
                    SWITCH_COUNTS + BLOCKED_SWITCH_COUNTS,
                    counts[j].sum(axis=0).tolist(),
                )
            )
        )
    for a, b in study.contrasts:
        contrast = out["contrasts"][f"{study.methods[a]}-{study.methods[b]}"]
        for key, event, sample in (
            (
                "common_false_switch_rate",
                "common_false_switches",
                "common_no_step_choices",
            ),
            ("common_true_switch_rate", "common_true_switches", "common_step_choices"),
        ):
            n = counts[a, :, SWITCH_COUNTS.index(sample)]
            assert np.array_equal(n, counts[b, :, SWITCH_COUNTS.index(sample)])
            if n.any():
                i = SWITCH_COUNTS.index(event)
                contrast[key] = ready_interval(
                    counts[a, :, i] - counts[b, :, i], n, draws
                )


def selection(data, oldest, latest, signals, retention, horizon):
    # Audit each rule using only the evidence recorded before the training
    # decision, independent of the simulator's recovery and truth labels.
    choose_newest = np.isin(signals[1:], (3, 5, 6, 7))
    if not retention:
        return choose_newest, None, None
    candidate, older = data[10:]
    choice = oldest >= 0
    assert np.isin(candidate, (0, 1)).all() and np.isin(older, (0, 1)).all()
    assert not (candidate * (~choice)).any()
    assert np.array_equal(older, choice & (np.arange(WINDOWS) + 2 - oldest <= 7))
    candidate = candidate.astype(bool)
    older = older.astype(bool)
    assert not (candidate & ~older).any()
    temporal = (signals == 3) & choice
    block_candidate = np.zeros_like(candidate)
    block_candidate[3:5] = temporal[3:5] & candidate[3:5]
    block_horizon = np.zeros_like(candidate)
    block_horizon[4] = temporal[4] & ~candidate[4] & older[4]
    blocked = block_candidate | block_horizon
    choose_newest &= ~blocked[1:]
    if horizon:
        next_four = np.arange(WINDOWS) + 4
        extends = (next_four - oldest[-1] > 7) & (next_four - latest <= 7)
        choose_newest[-1] = extends | (choose_newest[-1] & (signals[-1] & 4 != 0))
    counts = (
        temporal,
        temporal & candidate,
        temporal & older,
        block_candidate,
        block_horizon,
    )
    return (
        choose_newest,
        blocked,
        [
            dict(zip(RETENTION_COUNTS, row))
            for row in np.array(counts).sum(axis=(2, 3)).T.tolist()
        ],
    )


def summarize(folder, metal_path=None, study=STUDY, retention=False, audit=None):
    steps = rows(folder, "steps")
    n = len(study.seeds)
    draws = np.random.default_rng(study.bootstrap_seed).integers(n, size=(5000, n))
    cpu = read_timing(folder / "timing.csv", study.seeds)
    metal = read_timing(metal_path, study.seeds) if metal_path else None
    cells, paired, switches, anchors = {}, {}, {}, {}
    for cell in product(OUTAGES, DELAYS, SHARINGS, TRANSITIONS):
        outage, delay, _, transition = cell
        data, frozen, sources = read_cell(steps, cell, study, retention)
        assert np.array_equal(frozen, anchors.setdefault(transition, frozen))
        fields = data.transpose(3, 2, 0, 1)
        mse, on, trained, writes, restored, saved, scanned, oldest, signals, shared = (
            fields[:10]
        )
        count = (sources >= 0).sum(axis=2)
        batch = count > 1
        latest = sources.max(axis=2)
        train = trained >= 0
        choice = oldest >= 0
        signals = signals.astype(int)
        assert np.isfinite(data).all() and (np.where(on, mse, frozen) == mse).all()
        assert (scanned == 16 * count).all()
        assert not shared[:2].any() and (shared[2:] == 8 * count * batch).all()
        assert np.isin(signals, range(8)).all()
        assert not (choice & ~(train & batch)).any()
        assert ((trained[..., None] == sources[None, ...]).any(axis=3) | ~train).all()
        assert ((oldest[..., None] == sources[None, ...]).any(axis=3) | ~choice).all()
        assert not ((writes + restored + saved) * (~train)).any()
        assert np.array_equal(trained[0][choice[0]], oldest[0][choice[0]])
        newest, blocked, reasons = selection(
            fields, oldest, latest, signals, retention, study.methods[-1] == "Horizon"
        )
        expected = np.where(newest, latest, oldest[1:])
        assert np.array_equal(trained[1:][choice[1:]], expected[choice[1:]])
        audit_budget(count, train)
        if delay == "Fixed3":
            assert not batch.any() and (data == data[:, :, :1]).all()
        if audit is not None:
            audit(cell, fields, sources, frozen)
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        hit, ready_hit, wait, short, _, _ = evaluate_recovery(
            mse, sources, outage, study.seeds
        )
        written = (writes / 8 + 16 * (restored + saved)).sum(axis=2)
        paired[cell] = (
            worst,
            hit,
            ready_hit,
            wait,
            hit[:, short].reshape(len(study.methods), n, -1),
            written,
        )
        switches[cell] = switch_counts(
            oldest, trained, latest, signals, study, transition, blocked
        )
        out = report_metrics(paired[cell], study, draws)
        out["delivery"] = dict(
            packets=int(count.sum()),
            batches=int(batch.sum()),
            three_packets=int((count == 3).sum()),
        )
        add_switch_metrics(out, switches[cell], study, draws)
        for j, name in enumerate(study.methods):
            v = out["methods"][name]
            v.update(spent=4 * train[j].sum(axis=1).mean(), cpu_us=cpu[cell][j])
            if reasons is not None:
                v.update(reasons[j])
            if metal is not None:
                v["metal_us"] = metal[cell][j]
        cells["-".join(cell)] = out
    assert next(steps, None) is None

    outages = [k for k in paired if k[0] != "None"]
    variable = [k for k in outages if k[1] == "Variable"]
    all_variable = [k for k in paired if k[1] == "Variable"]
    subsets = {
        "with_outages": outages,
        "Fixed3": [k for k in outages if k[1] == "Fixed3"],
        "Variable": variable,
        "all_variable": all_variable,
        **{f"variable_{k}": [c for c in variable if c[3] == k] for k in TRANSITIONS},
        **{
            f"all_variable_{s}_{k}": [c for c in all_variable if c[2:] == (s, k)]
            for s, k in product(SHARINGS, TRANSITIONS)
        },
    }
    pooled = {}
    for label, subset in subsets.items():
        worst = np.mean([paired[k][0] for k in subset], axis=0)
        recovery = [
            np.concatenate([paired[k][j] for k in subset], axis=2) for j in range(1, 5)
        ]
        written = np.mean([paired[k][5] for k in subset], axis=0)
        out = report_metrics((worst, *recovery, written), study, draws)
        add_switch_metrics(
            out, np.sum([switches[k] for k in subset], axis=0), study, draws
        )
        selected = [cells["-".join(k)] for k in subset]
        out["delivery"] = {
            key: sum(s["delivery"][key] for s in selected)
            for key in selected[0]["delivery"]
        }
        for name in study.methods:
            v = out["methods"][name]
            for key in ("spent", "cpu_us", "metal_us"):
                if key in selected[0]["methods"][name]:
                    v[key] = np.mean([s["methods"][name][key] for s in selected])
            if retention:
                v.update(
                    {
                        key: sum(s["methods"][name][key] for s in selected)
                        for key in RETENTION_COUNTS
                    }
                )
        pooled[label] = out
    return dict(cells=cells, pooled=pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--retention", action="store_true")
    args = parser.parse_args()
    metal = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "steps") != digest(args.metal, "steps"):
            raise ValueError("CPU and Metal histories differ")
        metal = args.metal / "timing.csv"
        print("CPU and Metal histories match")
    study = RETENTION if args.retention else STUDY
    if args.pilot:
        study = study._replace(
            seeds=range(43000, 43008) if args.retention else range(41000, 41008)
        )
    report = summarize(
        args.cpu, metal if metal.exists() else None, study, args.retention
    )
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for label in ("Variable", "Fixed3", "all_variable"):
        scores = report["pooled"][label]["methods"]
        print(
            label,
            {
                name: (
                    v["short_recovered"],
                    v["ready_censored_wait"],
                    v["worst16"],
                    v["false_switches"],
                    v["true_switches"],
                )
                for name, v in scores.items()
            },
        )


if __name__ == "__main__":
    main()
