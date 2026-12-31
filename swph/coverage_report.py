"""E13 paired evaluation of monitoring schedules under a shared work budget."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .recovery_report import first_three

SEEDS = range(21000, 21032)
T = 512
CONDITIONS = (
    "MixedLag",
    "ShortLag",
    "ShortMissing",
    "SparseSeen",
    "SparseBlind",
    "SparseShared",
)
METHODS = ("E12", "Fixed", "Rotate", "Full4", "Hybrid8", "RotateEnergy")
DRAWS = np.random.default_rng(13).integers(len(SEEDS), size=(5000, len(SEEDS)))


def interval(delta):
    lower, upper = np.quantile(delta[DRAWS].mean(axis=1), [0.025, 0.975])
    return [delta.mean(), lower, upper]


def read_timing(path):
    with path.open() as f:
        reader = csv.reader(f)
        next(reader)
        result = {}
        for condition in CONDITIONS:
            result[condition] = []
            for seed in SEEDS:
                s, c, *values = next(reader)
                assert (int(s), c) == (seed, condition)
                result[condition].append(
                    np.asarray(values, dtype=np.int64).reshape(len(METHODS), 3)
                )
        assert next(reader, None) is None
    return {k: np.stack(v) for k, v in result.items()}


def read_steps(reader, condition):
    data = np.empty((len(SEEDS), T, len(METHODS), 6))
    masks = np.empty((len(SEEDS), T, len(METHODS), 3), dtype=np.uint64)
    target = np.empty((len(SEEDS), T), dtype=np.uint64)
    source = np.full((len(SEEDS), T), -1, dtype=int)
    frozen = np.empty((len(SEEDS), T))
    spells = []
    for i, seed in enumerate(SEEDS):
        end = 0
        last = -1
        for t in range(T):
            s, c, tick, fast, start, stop, src, loss, truth, *methods = next(reader)
            assert (int(s), c, int(tick)) == (seed, condition, t)
            if t == end:
                assert int(start) == t
                end = int(stop)
                frame = fast, start, stop
                if fast == "0":
                    spells.append((i, t, end))
            assert frame == (fast, start, stop)
            if src:
                stamp = int(src)
                assert last < stamp <= t and (
                    t - stamp <= 6 if condition == "ShortMissing" else t - stamp == 3
                )
                source[i, t] = stamp
                last = stamp
            frozen[i, t] = float(loss)
            target[i, t] = int(truth, 16)
            for j in range(len(METHODS)):
                row = methods[j * 9 : (j + 1) * 9]
                data[i, t, j] = row[:6]
                masks[i, t, j] = [int(x, 16) for x in row[6:]]
        assert end == T
    return data, masks, target, source, frozen, spells


def detections(masks, target, source, spells, horizon=4):
    covered = 0
    found = 0
    found_banks = 0
    changed_banks = 0
    for seed, start, _ in spells:
        expected = int(target[seed, start])
        assert expected.bit_count() == 4
        exposure, detected = 0, 0
        # Score generated observations within the specified post-change horizon.
        for _, compared, alert in masks[
            seed, (source[seed] >= start) & (source[seed] < start + horizon)
        ]:
            exposure |= int(compared)
            detected |= int(alert)
        covered += bool(exposure & expected)
        found += bool(detected & expected)
        found_banks += (detected & expected).bit_count()
        changed_banks += expected.bit_count()
    # Long quiet portions of the controlled base phase. Allow at least 12
    # generated windows since the last return so old comparisons cannot count.
    quiet_compared = 0
    quiet_alerts = 0
    for seed, tick in np.argwhere(source >= 0):
        stamp = source[seed, tick]
        if stamp >= 12 and not target[seed, stamp - 12 : stamp + 1].any():
            quiet_compared += int(masks[seed, tick, 1]).bit_count()
            quiet_alerts += int(masks[seed, tick, 2]).bit_count()
    return dict(
        onsets=len(spells),
        overlap=covered,
        hits=found,
        detected_banks=found_banks,
        changed_banks=changed_banks,
        quiet_compared=quiet_compared,
        quiet_alerts=quiet_alerts,
        quiet_alarm_fraction=quiet_alerts / quiet_compared if quiet_compared else None,
    )


def summarize(folder, metal_path=None):
    reader = rows(folder, "steps")
    cpu = read_timing(folder / "timing.csv")
    metal = read_timing(metal_path) if metal_path else None
    result = {}
    for condition in CONDITIONS:
        data, masks, target, source, frozen, spells = read_steps(reader, condition)
        arrival = source >= 0
        mse, on, train, writes, restores, saves = data.transpose(3, 2, 0, 1)
        assert np.isfinite(data).all() and not train[:, ~arrival].any()
        assert not (writes + restores + saves)[train == 0].any()
        assert np.array_equal(np.where(on, mse, frozen), mse)
        assert not masks[~arrival].any()
        scanned, compared, detected = masks.transpose(3, 2, 0, 1)
        assert not (compared & ~scanned).any()
        assert not (detected & ~compared).any()
        visits = np.vectorize(lambda mask: int(mask).bit_count(), otypes=[int])(scanned)
        credit = 16 * arrival.cumsum(axis=1)
        spent = visits.cumsum(axis=2)
        assert (spent[1:] <= credit).all()
        assert ((credit - spent[1:]) <= 112).all()
        assert (4 * train[1:].cumsum(axis=2) <= 3 * arrival.cumsum(axis=1)).all()
        for i in range(len(SEEDS)):
            totals = visits[1:, i, arrival[i]]
            prefix = totals[:, : totals.shape[1] // 8 * 8].reshape(
                len(METHODS) - 1, -1, 8
            )
            assert (prefix.sum(axis=2) == 128).all()
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        kib = (writes / 8 + 16 * (restores + saves)).sum(axis=2)
        methods = {}
        reached_by_method = []
        for j, name in enumerate(METHODS):
            hits = np.zeros(len(SEEDS))
            wait = []
            for i, start, end in spells:
                duration, reached = first_three(mse[j, i, start:end] <= 0.003)
                hits[i] += reached
                wait.append(duration)
            reached_by_method.append(hits)
            ns, monitor_ns, monitor_n = cpu[condition][:, j, :].T
            methods[name] = dict(
                mse=mse[j].mean(),
                worst16=worst[j].mean(),
                worst16_minus_fixed=interval(worst[j] - worst[1]),
                worst16_minus_full4=interval(worst[j] - worst[3]),
                weight_kib=kib[j].mean(),
                cpu_us=ns.mean() / T / 1000,
                monitor_only_us=monitor_ns.sum() / max(1, monitor_n.sum()) / 1000,
                monitor_banks=visits[j].sum(axis=1).mean(),
                train=train[j].sum(axis=1).mean(),
                recovery_count=int(hits.sum()),
                spells=len(spells),
                censored_recovery_windows=np.mean(wait),
                recovery_rate_difference_fixed=interval(
                    (hits - reached_by_method[1]) / 4
                )
                if j
                else None,
            )
            if condition.startswith("Sparse") and j > 0:
                methods[name]["detection"] = detections(
                    masks[:, :, j], target, source, spells
                )
            if metal:
                methods[name]["metal_us"] = metal[condition][:, j, 0].mean() / T / 1000
        result[condition] = dict(
            delivered=arrival.sum(axis=1).mean(),
            frozen_mse=frozen.mean(),
            methods=methods,
        )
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
    result = summarize(args.cpu, metal if metal.exists() else None)
    (args.cpu / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for condition, entry in result.items():
        print(
            condition,
            {
                k: (m["recovery_count"], round(m["worst16"], 6))
                for k, m in entry["methods"].items()
            },
        )


if __name__ == "__main__":
    main()
