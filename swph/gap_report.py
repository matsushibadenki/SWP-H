"""E20 paired recovery under delivered gaps and ordered variable delay."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .holdout_report import CYCLE, WINDOWS, stable_length
from .recovery_report import first_three
from .renewal_report import Study, metrics
from .resume_report import stable_start

OUTAGES = {
    "None": (0, 0),
    "Onset4": (0, 4),
    "Onset8": (0, 8),
    "Middle4": (6, 4),
    "Middle8": (6, 8),
}
DELAYS = ("Fixed3", "Fixed6", "Variable")
STUDY = Study(
    range(36000, 36032),
    ("Baseline", "Clock", "Source", "Reserve"),
    ((1, 0), (2, 0), (3, 0), (2, 1), (3, 2)),
    4,
    20,
)


def delivery_times(seed, outage, delay):
    offset, length = OUTAGES[outage]
    sources = np.full(WINDOWS, -1, dtype=int)
    last = -1
    for source in range(WINDOWS):
        start = stable_start(seed, source // CYCLE) + offset
        if start <= source % CYCLE < start + length:
            continue
        if delay == "Variable":
            lag = 1 if (source + seed * 17) % 64 < 32 else 6
        else:
            lag = int(delay[-1])
        arrival = max(source + lag, last + 1)
        assert arrival - source <= 6
        if arrival >= WINDOWS:
            break
        sources[arrival] = source
        last = arrival
    return sources


def read_cell(reader, cell, study):
    n = len(study.seeds)
    data = np.empty((n, WINDOWS, len(study.methods), 10))
    frozen = np.empty((n, WINDOWS))
    sources = np.empty((n, WINDOWS), dtype=int)
    for i, seed in enumerate(study.seeds):
        sources[i] = delivery_times(seed, *cell)
        for t in range(WINDOWS):
            s, outage, delay, tick, source, anchor, *values = next(reader)
            assert (int(s), outage, delay, int(tick)) == (seed, *cell, t)
            assert int(source) == sources[i, t]
            frozen[i, t] = float(anchor)
            data[i, t] = np.asarray(values, dtype=float).reshape(len(study.methods), 10)
    return data, frozen, sources


def read_timing(path, study, delays=DELAYS, sharings=()):
    result = {}
    with path.open() as stream:
        reader = csv.reader(stream)
        next(reader)
        groups = (OUTAGES, delays, sharings) if sharings else (OUTAGES, delays)
        for cell in product(*groups):
            times = []
            for seed in study.seeds:
                s, *fields = next(reader)
                assert (int(s), *fields[: len(cell)]) == (seed, *cell)
                values = fields[len(cell) :]
                times.append(np.asarray(values, dtype=float) / (1000 * WINDOWS))
            result[cell] = np.mean(times, axis=0)
        assert next(reader, None) is None
    return result


def gap_flags(sources):
    clock = np.zeros_like(sources, dtype=bool)
    source = np.zeros_like(clock)
    for i, stream in enumerate(sources):
        delivered = np.flatnonzero(stream >= 0)
        clock[i, delivered[1:]] = np.diff(delivered) >= 5
        source[i, delivered[1:]] = np.diff(stream[delivered]) >= 5
    return clock, source


def audit_budget(arrived, train, deferred):
    balance = np.zeros(train.shape[:2], dtype=int)
    available = np.empty(train.shape, dtype=int)
    assert not train[:, ~arrived].any()
    assert not deferred[:3].any()
    for t in range(WINDOWS):
        balance = np.minimum(balance + 3 * arrived[:, t], 8)
        assert not (deferred[:, :, t] * ((balance < 4) | (balance >= 8))).any()
        available[:, :, t] = balance
        balance -= 4 * train[:, :, t].astype(int)
        assert (balance >= 0).all()
    return available


def evaluate_recovery(mse, sources, outage, seeds):
    """Evaluate after deliveries from the end of each outage, excluding earlier accuracy."""
    hit = np.zeros((*mse.shape[:2], 4))
    ready_hit = np.zeros_like(hit)
    wait = np.full_like(hit, np.nan)
    short = np.zeros((len(seeds), 4), dtype=bool)
    first = np.zeros(sources.shape[:2], dtype=bool)
    next_three = np.zeros_like(first)
    offset, length = OUTAGES[outage]
    for i, seed in enumerate(seeds):
        for cycle in range(4):
            start = cycle * CYCLE + stable_start(seed, cycle)
            end = start + stable_length(seed, cycle)
            short[i, cycle] = end - start == 16
            target = start + offset + length
            # Track training on early deliveries even if they arrive too
            # late to affect this stable spell.
            returned = np.nonzero(sources[i] >= target)[0]
            if len(returned):
                first[i, returned[0]] = True
                next_three[i, returned[1:4]] = True
            evidence = np.nonzero((sources[i] >= target) & (sources[i] < end))[0]
            if not len(evidence) or evidence[0] + 1 > end - 3:
                continue
            for j in range(mse.shape[0]):
                _, hit[j, i, cycle] = first_three(
                    mse[j, i, evidence[0] + 1 : end] <= 0.003
                )
                if len(evidence) >= 3 and evidence[2] + 1 <= end - 3:
                    wait[j, i, cycle], ready_hit[j, i, cycle] = first_three(
                        mse[j, i, evidence[2] + 1 : end] <= 0.003
                    )
    return hit, ready_hit, wait, short, first, next_three


def summarize(folder, metal_path=None, study=STUDY):
    reader = rows(folder, "steps")
    n = len(study.seeds)
    draws = np.random.default_rng(study.bootstrap_seed).integers(n, size=(5000, n))
    cpu = read_timing(folder / "timing.csv", study)
    metal = read_timing(metal_path, study) if metal_path else None
    anchor = None
    cells = {}
    paired = {}
    counts = (
        "short_recovered",
        "short_spells",
        "first_train",
        "first_credit_below_eight",
        "next_three_train",
        "promoted",
        "promoted_clock_only",
        "deferred",
        "harmful_outputs",
    )
    for cell in product(OUTAGES, DELAYS):
        outage, delay = cell
        data, frozen, sources = read_cell(reader, cell, study)
        if anchor is None:
            anchor = frozen
        assert np.array_equal(frozen, anchor)
        (
            mse,
            on,
            train,
            writes,
            restored,
            saved,
            scanned,
            priority,
            promoted,
            deferred,
        ) = data.transpose(3, 2, 0, 1)
        arrived = sources >= 0
        clock_gap, source_gap = gap_flags(sources)
        clock_only = clock_gap & ~source_gap
        source_only = source_gap & ~clock_gap
        assert np.isfinite(data).all() and (np.where(on, mse, frozen) == mse).all()
        assert (scanned == 16 * arrived).all()
        assert not ((writes + restored + saved) * (1 - train)).any()
        assert (
            not (priority * (1 - train)).any() and not (promoted * (1 - priority)).any()
        )
        assert not (deferred * train).any() and not priority[0].any()
        for j, eligible in enumerate((clock_gap, source_gap, source_gap), start=1):
            allowed = eligible | np.roll(eligible, 1, axis=1)
            assert not priority[j][~allowed].any()
            assert not deferred[j][~allowed].any()
        if delay != "Variable":
            assert np.array_equal(data[:, :, 1], data[:, :, 2])
        if outage == "None":
            assert np.array_equal(data[:, :, 0], data[:, :, 2])
            assert np.array_equal(data[:, :, 0], data[:, :, 3])
        available = audit_budget(arrived, train, deferred)
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        hit, ready_hit, wait, short, first, next_three = evaluate_recovery(
            mse, sources, outage, study.seeds
        )
        paired[cell] = worst, hit, ready_hit, wait
        out = metrics(worst, hit, ready_hit, wait, study, draws)
        ages = (
            np.broadcast_to(np.arange(WINDOWS), sources.shape)[arrived]
            - sources[arrived]
        )
        out["delivery"] = dict(
            clock_only=int(clock_only.sum()),
            source_only=int(source_only.sum()),
            both=int((clock_gap & source_gap).sum()),
            age_counts=np.bincount(ages, minlength=7).tolist(),
        )
        for j, name in enumerate(study.methods):
            v = out["methods"][name]
            v.update(
                short_recovered=int(hit[j][short].sum()),
                short_spells=int(short.sum()),
                first_train=int(train[j][first].sum()),
                first_credit_below_eight=int((available[j][first] < 8).sum()),
                next_three_train=int(train[j][next_three].sum()),
                promoted=int(promoted[j].sum()),
                promoted_clock_only=int(promoted[j][clock_only].sum()),
                deferred=int(deferred[j].sum()),
                harmful_outputs=int((on[j] * (mse[j] > frozen + 0.0001)).sum()),
                spent=4 * train[j].sum(axis=1).mean(),
                written_kib=(writes[j] / 8 + 16 * (restored[j] + saved[j]))
                .sum(axis=1)
                .mean(),
                cpu_us=cpu[cell][j],
            )
            if metal is not None:
                v["metal_us"] = metal[cell][j]
        cells["-".join(cell)] = out
    assert next(reader, None) is None
    with_outages = [k for k in paired if k[0] != "None"]
    subsets = {
        "with_outages": with_outages,
        **{d: [k for k in with_outages if k[1] == d] for d in DELAYS},
        "onset": [k for k in with_outages if k[0].startswith("Onset")],
        "middle": [k for k in with_outages if k[0].startswith("Middle")],
        "variable_onset": [
            k for k in with_outages if k[1] == "Variable" and k[0].startswith("Onset")
        ],
        "variable_middle": [
            k for k in with_outages if k[1] == "Variable" and k[0].startswith("Middle")
        ],
    }
    pooled = {}
    for label, subset in subsets.items():
        worst = np.mean([paired[k][0] for k in subset], axis=0)
        hit, ready_hit, wait = [
            np.concatenate([paired[k][j] for k in subset], axis=2) for j in (1, 2, 3)
        ]
        out = metrics(worst, hit, ready_hit, wait, study, draws)
        selected = [cells["-".join(k)] for k in subset]
        out["delivery"] = {
            key: sum(x["delivery"][key] for x in selected)
            for key in ("clock_only", "source_only", "both")
        }
        for name in study.methods:
            v = out["methods"][name]
            per_method = [x["methods"][name] for x in selected]
            v.update({key: sum(x[key] for x in per_method) for key in counts})
            for key in ("spent", "written_kib", "cpu_us", "metal_us"):
                if key in per_method[0]:
                    v[key] = np.mean([x[key] for x in per_method])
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
    study = STUDY._replace(seeds=range(35000, 35008)) if args.pilot else STUDY
    report = summarize(args.cpu, metal if metal.exists() else None, study)
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, scores in report["pooled"]["with_outages"]["methods"].items():
        print(name, scores)


if __name__ == "__main__":
    main()
