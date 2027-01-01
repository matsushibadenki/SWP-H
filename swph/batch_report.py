"""Paired recovery when delayed observations arrive together."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .gap_report import OUTAGES, evaluate_recovery, read_timing
from .holdout_report import CYCLE, WINDOWS
from .renewal_report import Study, interval, metrics
from .resume_report import stable_start

DELAYS = ("Fixed3", "Variable")
STUDY = Study(range(38000, 38032), ("Oldest", "Newest"), ((1, 0),), 2, 21)
CONDITIONAL = Study(
    range(40000, 40032),
    ("Oldest", "Newest", "Deadline", "AgeGap", "Disagreement", "Conditional"),
    ((1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1)),
    6,
    22,
)
SHARINGS = ("Independent", "Shared")
COUNTS = (
    "short_recovered",
    "short_spells",
    "training",
    "trained_in_batch",
    "newest_in_batch",
    "batch_training_age_sum",
)


def transport(seed, outage, delay, capacity=2):
    offset, length = OUTAGES[outage]
    sources = np.full((WINDOWS, capacity), -1, dtype=int)
    previous = -1
    for source in range(WINDOWS):
        gap = stable_start(seed, source // CYCLE) + offset
        if gap <= source % CYCLE < gap + length:
            continue
        jitter = 1 if (source + seed * 17) % 64 < 32 else 6
        due = source + (3 if delay == "Fixed3" else jitter)
        arrival = max(due, previous)
        if arrival < WINDOWS and sources[arrival, -1] >= 0:
            arrival += 1
        if arrival >= WINDOWS:
            break
        sources[arrival, (sources[arrival] >= 0).sum()] = source
        previous = arrival
    return sources


def read_cell(reader, cell, study):
    shape = (len(study.seeds), WINDOWS)
    conditional = len(cell) == 3
    capacity = 3 if conditional else 2
    width = 9 if conditional else 7
    data = np.empty((*shape, len(study.methods), width))
    frozen = np.empty(shape)
    sources = np.empty((*shape, capacity), dtype=int)
    for i, seed in enumerate(study.seeds):
        sources[i] = transport(seed, *cell[:2], capacity)
        for t in range(WINDOWS):
            s, *fields = next(reader)
            assert (int(s), *fields[: len(cell)]) == (seed, *cell)
            tick, anchor, *values = fields[len(cell) :]
            assert int(tick) == t
            assert tuple(map(int, values[:capacity])) == tuple(sources[i, t])
            frozen[i, t] = float(anchor)
            data[i, t] = np.asarray(values[capacity:], dtype=float).reshape(
                len(study.methods), width
            )
    return data, frozen, sources


def audit_budget(count, train):
    balance = np.zeros(train.shape[:2], dtype=int)
    for t in range(WINDOWS):
        balance = np.minimum(balance + 3 * count[:, t], 8) - 4 * train[:, :, t]
        assert (balance >= 0).all()


def report_metrics(paired, study, draws):
    worst, hit, ready_hit, wait, short_hit, written_kib = paired
    out = metrics(worst, hit, ready_hit, wait, study, draws)
    for j, name in enumerate(study.methods):
        out["methods"][name]["short_recovered"] = int(short_hit[j].sum())
        out["methods"][name]["short_spells"] = short_hit[j].size
        out["methods"][name]["written_kib"] = written_kib[j].mean()
    for a, b in study.contrasts:
        contrast = out["contrasts"][f"{study.methods[a]}-{study.methods[b]}"]
        contrast["short_recovery_rate"] = interval(
            (short_hit[a] - short_hit[b]).mean(axis=1), draws
        )
        contrast["written_kib"] = interval(written_kib[a] - written_kib[b], draws)
    return out


def choice_counts(data, training, latest):
    choice, signals = data.astype(int)
    assert np.isin(choice, (0, 1)).all() and np.isin(signals, range(8)).all()
    assert not (choice * (~training)).any()
    rules = (
        np.zeros_like(choice[0]),
        np.ones_like(choice[0]),
        signals[2] & 1 != 0,
        signals[3] & 2 != 0,
        signals[4] & 4 != 0,
        np.isin(signals[5], (3, 5, 6, 7)),
    )
    assert np.array_equal(choice * np.asarray(rules), choice * latest)
    return [
        dict(
            eligible_choices=int(available.sum()),
            selected_newest=int((available * preferred).sum()),
            deadline_signal=int((available * (signal & 1 != 0)).sum()),
            age_gap_signal=int((available * (signal & 2 != 0)).sum()),
            disagreement_signal=int((available * (signal & 4 != 0)).sum()),
            temporal_signals=int((available * (signal & 3 == 3)).sum()),
            decisive_disagreement=int((available * np.isin(signal, (5, 6))).sum()),
        )
        for available, signal, preferred in zip(choice, signals, latest)
    ]


def summarize(folder, metal_path=None, study=STUDY, sharings=()):
    steps = rows(folder, "steps")
    n = len(study.seeds)
    draws = np.random.default_rng(study.bootstrap_seed).integers(n, size=(5000, n))
    cpu = read_timing(folder / "timing.csv", study, DELAYS, sharings)
    metal = read_timing(metal_path, study, DELAYS, sharings) if metal_path else None
    cells = {}
    histories = {}
    anchor = None
    groups = (OUTAGES, DELAYS, sharings) if sharings else (OUTAGES, DELAYS)
    for cell in product(*groups):
        data, frozen, sources = read_cell(steps, cell, study)
        if anchor is None:
            anchor = frozen
        assert np.array_equal(frozen, anchor)
        fields = data.transpose(3, 2, 0, 1)
        mse, on, trained, writes, restored, saved, scanned = fields[:7]
        count = (sources >= 0).sum(axis=2)
        batch = count > 1
        train = trained >= 0
        assert np.isfinite(data).all() and (np.where(on, mse, frozen) == mse).all()
        assert (scanned == 16 * count).all()
        assert ((trained[..., None] == sources[None, ...]).any(axis=3) | ~train).all()
        assert not ((writes + restored + saved) * (~train)).any()
        audit_budget(count, train)
        if cell[1] == "Fixed3":
            assert not batch.any()
            assert (data == data[:, :, :1]).all()
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        hit, ready_hit, wait, short, _, _ = evaluate_recovery(
            mse, sources, cell[0], study.seeds
        )
        short_hit = hit[:, short].reshape(len(study.methods), n, -1)
        written_kib = (writes / 8 + 16 * (restored + saved)).sum(axis=2)
        paired = (worst, hit, ready_hit, wait, short_hit, written_kib)
        histories[cell] = paired
        out = report_metrics(paired, study, draws)
        both = batch & train[:2].all(axis=0)
        out["delivery"] = dict(
            packets=int(count.sum()),
            batches=int(batch.sum()),
            both_train=int(both.sum()),
            different_training_sources=int((both & (trained[0] != trained[1])).sum()),
        )
        latest = trained == sources.max(axis=2)
        if sharings:
            out["delivery"]["three_packets"] = int((count == 3).sum())
            choices = choice_counts(fields[7:], batch & train, latest)
        for j, name in enumerate(study.methods):
            v = out["methods"][name]
            trained_in_batch = batch & train[j]
            v.update(
                training=int(train[j].sum()),
                trained_in_batch=int(trained_in_batch.sum()),
                newest_in_batch=int((trained_in_batch & latest[j]).sum()),
                batch_training_age_sum=int(
                    ((np.arange(WINDOWS) - trained[j]) * trained_in_batch).sum()
                ),
                spent=4 * train[j].sum(axis=1).mean(),
                cpu_us=cpu[cell][j],
            )
            if sharings:
                v.update(choices[j])
            if metal:
                v["metal_us"] = metal[cell][j]
        cells["-".join(cell)] = out
    assert next(steps, None) is None
    outage_cells = [k for k in histories if k[0] != "None"]
    variable = [k for k in outage_cells if k[1] == "Variable"]
    subsets = {
        "with_outage": outage_cells,
        "Fixed3": [k for k in outage_cells if k[1] == "Fixed3"],
        "Variable": variable,
        "variable_onset": [k for k in variable if k[0].startswith("Onset")],
        "variable_middle": [k for k in variable if k[0].startswith("Middle")],
    }
    for sharing in sharings:
        for delay in DELAYS:
            subsets[f"{delay}_{sharing}"] = [
                k for k in outage_cells if k[1:] == (delay, sharing)
            ]
    pooled = {}
    for label, subset in subsets.items():
        worst = np.mean([histories[k][0] for k in subset], axis=0)
        rest = [
            np.concatenate([histories[k][j] for k in subset], axis=2)
            for j in range(1, 5)
        ]
        written_kib = np.mean([histories[k][5] for k in subset], axis=0)
        out = report_metrics((worst, *rest, written_kib), study, draws)
        selected = [cells["-".join(k)] for k in subset]
        out["delivery"] = {
            key: sum(x["delivery"][key] for x in selected)
            for key in selected[0]["delivery"]
        }
        for name in study.methods:
            method = [x["methods"][name] for x in selected]
            v = out["methods"][name]
            v.update({key: sum(x[key] for x in method) for key in COUNTS})
            if sharings:
                for key in (
                    "eligible_choices",
                    "selected_newest",
                    "deadline_signal",
                    "age_gap_signal",
                    "disagreement_signal",
                    "temporal_signals",
                    "decisive_disagreement",
                ):
                    v[key] = sum(x[key] for x in method)
            for key in ("spent", "cpu_us", "metal_us"):
                if key in method[0]:
                    v[key] = np.mean([x[key] for x in method])
        pooled[label] = out
    return dict(cells=cells, pooled=pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--conditional", action="store_true")
    args = parser.parse_args()
    metal = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "steps") != digest(args.metal, "steps"):
            raise ValueError("CPU and Metal histories differ")
        metal = args.metal / "timing.csv"
        print("CPU and Metal histories match")
    study = CONDITIONAL if args.conditional else STUDY
    if args.pilot:
        study = study._replace(
            seeds=range(39000, 39008) if args.conditional else range(37000, 37008)
        )
    sharings = SHARINGS if args.conditional else ()
    report = summarize(args.cpu, metal if metal.exists() else None, study, sharings)
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for label in ("Variable", "Fixed3"):
        scores = report["pooled"][label]["methods"]
        print(
            label,
            {
                name: (
                    v["short_recovered"],
                    v["ready_censored_wait"],
                    v["worst16"],
                    v["written_kib"],
                )
                for name, v in scores.items()
            },
        )


if __name__ == "__main__":
    main()
