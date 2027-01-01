"""E16 audit and paired recovery measured from delivered stable observations."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .recovery_report import first_three

SEEDS = range(27000, 27032)
GAPS = (0, 4, 8, 12)
DELAYS = (1, 3, 6)
METHODS = ("Baseline", "Same", "Next", "SameAll", "NextAll")
WINDOWS = 512
CYCLE = 128
START = 96
DRAWS = np.random.default_rng(16).integers(len(SEEDS), size=(5000, len(SEEDS)))


def interval(delta):
    lo, hi = np.quantile(delta[DRAWS].mean(axis=1), [0.025, 0.975])
    return [delta.mean(), lo, hi]


def timing(path, seeds=SEEDS):
    with path.open() as stream:
        reader = csv.reader(stream)
        next(reader)
        result = {}
        for gap, delay in product(GAPS, DELAYS):
            times = []
            for seed in seeds:
                s, g, d, *values = next(reader)
                assert (int(s), int(g), int(d)) == (seed, gap, delay)
                times.append([int(v) / WINDOWS / 1000 for v in values])
            result[gap, delay] = np.asarray(times).mean(axis=0)
        assert next(reader, None) is None
    return result


def fixed_start(seed, cycle):
    return START


def read_cell(
    reader, gap, delay, seeds=SEEDS, methods=METHODS, fields=11, start_at=fixed_start
):
    data = np.empty((len(seeds), WINDOWS, len(methods), fields))
    arrivals = np.zeros((len(seeds), WINDOWS), dtype=bool)
    frozen = np.empty((len(seeds), WINDOWS))
    for i, seed in enumerate(seeds):
        for t in range(WINDOWS):
            s, g, d, tick, n, stable, arrived, loss, *values = next(reader)
            assert (int(s), int(g), int(d), int(tick)) == (seed, gap, delay, t)
            assert int(n) == stable_length(seed, t // CYCLE)
            start = start_at(seed, t // CYCLE)
            assert (stable == "1") == (start <= t % CYCLE < start + int(n))
            source = t - delay
            start = start_at(seed, source // CYCLE)
            expected = source >= 0 and not start <= source % CYCLE < start + gap
            assert (arrived == "1") == expected
            arrivals[i, t] = expected
            frozen[i, t] = float(loss)
            data[i, t] = np.asarray(values, dtype=float).reshape(len(methods), fields)
    return data, arrivals, frozen


def stable_length(seed, cycle):
    return 16 if (seed + cycle) % 2 == 0 else 28


def evaluate_recovery(mse, arrivals, delay, seeds=SEEDS, start_at=fixed_start):
    """Return per-seed rates and loss before/after the first 3 deliveries."""
    shape = (*mse.shape[:2], 4)
    reached = np.zeros(shape)
    ready_reached = np.zeros(shape)
    waits = np.full(shape, np.nan)
    ready = np.zeros((len(seeds), 4), dtype=bool)
    lengths = np.zeros((len(seeds), 4), dtype=int)
    for i, seed in enumerate(seeds):
        for cycle in range(4):
            start = cycle * CYCLE + start_at(seed, cycle)
            length = stable_length(seed, cycle)
            end = start + length
            lengths[i, cycle] = length
            times = np.flatnonzero(arrivals[i, start + delay : end]) + start + delay
            origin = times[2] + 1 if len(times) >= 3 else end
            ready[i, cycle] = origin <= end - 3
            for j in range(mse.shape[0]):
                _, hit = first_three(mse[j, i, start:end] <= 0.003)
                reached[j, i, cycle] = hit
                if ready[i, cycle]:
                    latency, post_hit = first_three(mse[j, i, origin:end] <= 0.003)
                    ready_reached[j, i, cycle] = post_hit
                    waits[j, i, cycle] = latency
    return reached, ready_reached, waits, ready, lengths


def summarize(folder, metal_timing=None):
    reader = rows(folder, "steps")
    cpu = timing(folder / "timing.csv")
    metal = timing(metal_timing) if metal_timing else None
    results = {}
    paired = []
    frozen_world = None
    for gap, delay in product(GAPS, DELAYS):
        data, arrivals, frozen = read_cell(reader, gap, delay)
        if frozen_world is None:
            frozen_world = frozen
        assert np.array_equal(frozen, frozen_world)
        (
            mse,
            on,
            train,
            probes,
            reserved,
            charged,
            same,
            written,
            restored,
            saved,
            scanned,
        ) = data.transpose(3, 2, 0, 1)
        assert np.isfinite(data).all()
        assert (np.where(on, mse, frozen) == mse).all()
        assert (scanned == 16 * arrivals).all()
        assert not (written + restored + saved)[train == 0].any()
        assert not (train * (probes > 0) * (1 - same)).any()
        assert not same[[0, 2, 4]].any()
        assert np.array_equal(same[[1, 3]], probes[[1, 3]] > 0)
        assert not reserved[[1, 3]].any()
        assert not (same * (probes == 0)).any()
        assert not probes[0].any()
        spent = 4 * train + charged
        actual = 4 * train + (probes > 0)
        assert not spent[:, ~arrivals].any()
        assert (spent.cumsum(axis=2) <= 3 * arrivals.cumsum(axis=1)).all()
        assert (actual.cumsum(axis=2) <= spent.cumsum(axis=2)).all()
        if gap == 0:
            assert not probes.any() and (mse == mse[0]).all()
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        total_kib = (written / 8 + 16 * (restored + saved)).sum(axis=2)
        hit, ready_hit, wait, ready, length = evaluate_recovery(mse, arrivals, delay)
        ready_count = int(ready.sum())
        assert not ready_count or ready_count % len(SEEDS) == 0
        methods = {}
        for j, name in enumerate(METHODS):
            methods[name] = dict(
                recovery=int(hit[j].sum()),
                spells=hit[j].size,
                short_recovery=int(hit[j][length == 16].sum()),
                ready_spells=ready_count,
                ready_recovery=int(ready_hit[j].sum()),
                ready_censored_wait=wait[j][ready].mean() if ready_count else None,
                ready_mean_success_wait=wait[j][ready_hit[j] == 1].mean()
                if ready_hit[j].any()
                else None,
                worst16=worst[j].mean(),
                mse=mse[j].mean(),
                cpu_us=cpu[gap, delay][j],
                checks=int((probes[j] > 0).sum()),
                passed=int((probes[j] == 2).sum()),
                same_delivery=int(same[j].sum()),
                queued=int(reserved[j].sum()),
                spent=spent[j].sum(axis=1).mean(),
                written_kib=total_kib[j].mean(),
            )
            if metal:
                methods[name]["metal_us"] = metal[gap, delay][j]
        combos = {}
        for a, b in ((1, 2), (3, 4), (1, 0), (2, 0)):
            combos[f"{METHODS[a]}-{METHODS[b]}"] = contrast(
                worst, hit, ready_hit, wait, ready, a, b
            )
        results[f"{gap}-{delay}"] = dict(methods=methods, contrasts=combos)
        if gap:
            paired.append((worst, hit, ready_hit, wait, ready))
    assert next(reader, None) is None
    # Every cell has four spells and the same seeds. Latency calculations
    # pool only spells with an evaluable post-evidence interval.
    worst = np.mean([x[0] for x in paired], axis=0)
    hit = np.concatenate([x[1] for x in paired], axis=2)
    ready_hit = np.concatenate([x[2] for x in paired], axis=2)
    wait = np.concatenate([x[3] for x in paired], axis=2)
    ready = np.concatenate([x[4] for x in paired], axis=1)
    pooled = {}
    for j, name in enumerate(METHODS):
        pooled[name] = dict(
            recovery=int(hit[j].sum()),
            spells=hit[j].size,
            ready_recovery=int(ready_hit[j].sum()),
            ready_spells=int(ready.sum()),
            ready_censored_wait=wait[j][ready].mean(),
            worst16=worst[j].mean(),
        )
    comparisons = {
        f"{METHODS[a]}-{METHODS[b]}": contrast(worst, hit, ready_hit, wait, ready, a, b)
        for a, b in ((1, 2), (3, 4), (1, 0), (2, 0))
    }
    return dict(cells=results, with_gaps=pooled, with_gaps_contrasts=comparisons)


def contrast(worst, hit, ready_hit, wait, ready, a, b):
    result = dict(
        worst16_delta=interval(worst[a] - worst[b]),
        recovery_rate_delta=interval((hit[a] - hit[b]).mean(axis=1)),
    )
    count = ready.sum(axis=1)
    assert (count == count[0]).all()
    if count[0] > 0:
        result.update(
            ready_recovery_rate_delta=interval(
                (ready_hit[a] - ready_hit[b]).sum(axis=1) / count
            ),
            ready_censored_wait_delta=interval(
                np.nansum(wait[a] - wait[b], axis=1) / count
            ),
        )
    return result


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
    for cell, scores in result["cells"].items():
        print(
            cell,
            {
                name: (v["recovery"], v["ready_recovery"], round(v["worst16"], 6))
                for name, v in scores["methods"].items()
            },
        )


if __name__ == "__main__":
    main()
