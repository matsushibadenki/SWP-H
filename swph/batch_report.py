"""E21 paired recovery when delayed observations arrive together."""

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
COUNTS = (
    "short_recovered",
    "short_spells",
    "training",
    "trained_in_batch",
    "newest_in_batch",
    "batch_training_age_sum",
)


def transport(seed, outage, delay):
    offset, length = OUTAGES[outage]
    sources = np.full((WINDOWS, 2), -1, dtype=int)
    previous = -1
    for source in range(WINDOWS):
        gap = stable_start(seed, source // CYCLE) + offset
        if gap <= source % CYCLE < gap + length:
            continue
        jitter = 1 if (source + seed * 17) % 64 < 32 else 6
        due = source + (3 if delay == "Fixed3" else jitter)
        arrival = max(due, previous)
        if arrival < WINDOWS and sources[arrival, 1] >= 0:
            arrival += 1
        if arrival >= WINDOWS:
            break
        sources[arrival, int(sources[arrival, 0] >= 0)] = source
        previous = arrival
    return sources


def read_cell(reader, cell, study):
    shape = (len(study.seeds), WINDOWS)
    data = np.empty((*shape, len(study.methods), 7))
    frozen = np.empty(shape)
    sources = np.empty((*shape, 2), dtype=int)
    for i, seed in enumerate(study.seeds):
        sources[i] = transport(seed, *cell)
        for t in range(WINDOWS):
            s, outage, delay, tick, anchor, first, second, *values = next(reader)
            assert (int(s), outage, delay, int(tick)) == (seed, *cell, t)
            assert (int(first), int(second)) == tuple(sources[i, t])
            frozen[i, t] = float(anchor)
            data[i, t] = np.asarray(values, dtype=float).reshape(len(study.methods), 7)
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
    out["contrasts"]["Newest-Oldest"]["short_recovery_rate"] = interval(
        (short_hit[1] - short_hit[0]).mean(axis=1), draws
    )
    out["contrasts"]["Newest-Oldest"]["written_kib"] = interval(
        written_kib[1] - written_kib[0], draws
    )
    return out


def summarize(folder, metal_path=None, study=STUDY):
    steps = rows(folder, "steps")
    n = len(study.seeds)
    draws = np.random.default_rng(study.bootstrap_seed).integers(n, size=(5000, n))
    cpu = read_timing(folder / "timing.csv", study, DELAYS)
    metal = read_timing(metal_path, study, DELAYS) if metal_path else None
    cells = {}
    histories = {}
    anchor = None
    for cell in product(OUTAGES, DELAYS):
        data, frozen, sources = read_cell(steps, cell, study)
        if anchor is None:
            anchor = frozen
        assert np.array_equal(frozen, anchor)
        mse, on, trained, writes, restored, saved, scanned = data.transpose(3, 2, 0, 1)
        count = (sources >= 0).sum(axis=2)
        batch = count == 2
        train = trained >= 0
        assert np.isfinite(data).all() and (np.where(on, mse, frozen) == mse).all()
        assert (scanned == 16 * count).all()
        assert ((trained[..., None] == sources[None, ...]).any(axis=3) | ~train).all()
        assert not ((writes + restored + saved) * (~train)).any()
        audit_budget(count, train)
        if cell[1] == "Fixed3":
            assert not batch.any()
            assert np.array_equal(data[:, :, 0], data[:, :, 1])
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        hit, ready_hit, wait, short, _, _ = evaluate_recovery(
            mse, sources, cell[0], study.seeds
        )
        short_hit = hit[:, short].reshape(len(study.methods), n, -1)
        written_kib = (writes / 8 + 16 * (restored + saved)).sum(axis=2)
        paired = (worst, hit, ready_hit, wait, short_hit, written_kib)
        histories[cell] = paired
        out = report_metrics(paired, study, draws)
        both = batch & train.all(axis=0)
        out["delivery"] = dict(
            packets=int(count.sum()),
            batches=int(batch.sum()),
            both_train=int(both.sum()),
            different_training_sources=int((both & (trained[0] != trained[1])).sum()),
        )
        for j, name in enumerate(study.methods):
            v = out["methods"][name]
            trained_in_batch = batch & train[j]
            v.update(
                training=int(train[j].sum()),
                trained_in_batch=int(trained_in_batch.sum()),
                newest_in_batch=int(
                    (trained_in_batch & (trained[j] == sources[:, :, 1])).sum()
                ),
                batch_training_age_sum=int(
                    ((np.arange(WINDOWS) - trained[j]) * trained_in_batch).sum()
                ),
                spent=4 * train[j].sum(axis=1).mean(),
                cpu_us=cpu[cell][j],
            )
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
    args = parser.parse_args()
    metal = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "steps") != digest(args.metal, "steps"):
            raise ValueError("CPU and Metal histories differ")
        metal = args.metal / "timing.csv"
        print("CPU and Metal histories match")
    study = STUDY._replace(seeds=range(37000, 37008)) if args.pilot else STUDY
    report = summarize(args.cpu, metal if metal.exists() else None, study)
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for label in ("Variable", "Fixed3"):
        print(label, report["pooled"][label])


if __name__ == "__main__":
    main()
