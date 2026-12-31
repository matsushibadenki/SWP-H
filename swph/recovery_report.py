"""E12 paired accuracy, recovery and work during holds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows

SEEDS = range(19000, 19032)
STREAMS = (
    "Fast",
    "FastLag",
    "Mixed",
    "MixedLag",
    "Jitter",
    "Missing",
    "Severe",
    "Short",
)
METHODS = ("Always", "Periodic4", "Periodic8", "Adaptive", "MonitorAll")
T = 512
DRAWS = np.random.default_rng(12).integers(len(SEEDS), size=(5000, len(SEEDS)))


def interval(delta):
    lo, hi = np.quantile(delta[DRAWS].mean(axis=1), [0.025, 0.975])
    return [delta.mean(), lo, hi]


def timing(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        data = {}
        for stream in STREAMS:
            matrix = []
            for seed in SEEDS:
                r = next(reader)
                assert (int(r["seed"]), r["stream"]) == (seed, stream)
                matrix.append([int(r[f"{m}_ns"]) / T / 1000 for m in METHODS])
            data[stream] = np.array(matrix).T
        assert next(reader, None) is None
    return data


def read_stream(reader, stream):
    data = np.empty((len(SEEDS), T, len(METHODS), 7))
    fixed = np.empty((len(SEEDS), T))
    arrived = np.zeros((len(SEEDS), T), dtype=bool)
    spells = []
    for i, seed in enumerate(SEEDS):
        end = 0
        last_source = -1
        for t in range(T):
            s, name, tick, fast, start, stop, source, frozen, *values = next(reader)
            assert (int(s), name, int(tick)) == (seed, stream, t)
            if t == end:
                assert int(start) == t
                end = int(stop)
                segment = fast, start, stop
                if fast == "0":
                    spells.append((i, t, end))
            assert segment == (fast, start, stop) and t < end <= T
            if source:
                origin = int(source)
                assert last_source < origin <= t and t - origin <= 10
                arrived[i, t] = True
                last_source = origin
            fixed[i, t] = float(frozen)
            data[i, t] = np.asarray(values, dtype=float).reshape(len(METHODS), 7)
        assert end == T
    assert np.isfinite(data).all()
    mse, on, monitor, train, written, restored, saved = data.transpose(3, 2, 0, 1)
    for flags in (on, monitor, train, restored, saved):
        assert ((flags == 0) | (flags == 1)).all()
    assert not on[:, :, 0].any()
    assert (mse == np.where(on, mse, fixed)).all()
    assert not monitor[:, ~arrived].any()
    assert not train[:, ~arrived].any()
    assert np.array_equal(train[0], arrived)
    assert not monitor[on.astype(bool)].any()
    assert ((0 <= written) & (written <= 64)).all()
    assert not (written + restored + saved)[train == 0].any()
    return data, fixed, arrived, spells


def first_three(mask):
    eligible = sliding_window_view(mask, 3).all(axis=1)
    return (int(eligible.argmax()), True) if eligible.any() else (len(mask), False)


def recovery(mse, enabled, timeline):
    hits = []
    resumes = []
    for seed, start, end in timeline:
        wait, reached = first_three(mse[seed, start:end] <= 0.003)
        hits.append((seed, wait, reached))
        if not enabled[seed, start]:
            resumes.append(first_three(enabled[seed, start:end]))
    hits = np.array(hits)
    resumptions = np.array(resumes).reshape(-1, 2)
    return (
        dict(
            spells=len(hits),
            reached=int(hits[:, 2].sum()),
            wait=hits[:, 1].mean(),
            p90=np.quantile(hits[:, 1], 0.9),
            began_held=len(resumptions),
            resumed=int(resumptions[:, 1].sum()),
            resume_wait=resumptions[:, 0].mean() if len(resumptions) else None,
        ),
        np.array([hits[hits[:, 0] == i, 1].mean() for i in range(len(SEEDS))]),
    )


def summarize(folder, metal_timing=None):
    cpu = timing(folder / "timing.csv")
    metal = timing(metal_timing) if metal_timing else None
    log = rows(folder, "steps")
    report = {}
    pooled = []
    for stream in STREAMS:
        data, fixed, arrived, spells = read_stream(log, stream)
        metrics = []
        methods = {}
        for j, name in enumerate(METHODS):
            mse, on, monitor, train, written, restored, saved = data[:, :, j].transpose(
                2, 0, 1
            )
            kib = (written / 8 + 16 * (restored + saved)).sum(axis=1)
            worst = sliding_window_view(mse, 16, axis=1).mean(axis=2).max(axis=1)
            full_under_hold = (train * (1 - on)).sum(axis=1)
            monitored_only = (monitor * (1 - train)).sum(axis=1)
            held_packets = ((on == 0) & arrived).sum(axis=1)
            vector = [mse.mean(axis=1), cpu[stream][j], kib, worst]
            metrics.append(vector)
            methods[name] = dict(
                mse=mse.mean(),
                cpu_us=cpu[stream][j].mean(),
                weight_kib=kib.mean(),
                worst16=worst.mean(),
                train=train.sum(axis=1).mean(),
                held=held_packets.mean(),
                train_while_held=full_under_hold.mean(),
                monitor_only=monitored_only.mean(),
                restored=restored.sum(axis=1).mean(),
                saved=saved.sum(axis=1).mean(),
                edited_banks=written.sum(axis=1).mean(),
                harmful_serving=((on == 1) & (mse > fixed + 0.0001)).sum(axis=1).mean(),
                versus_always={
                    k: interval(v - metrics[0][i])
                    for i, (k, v) in enumerate(
                        zip(("mse", "cpu_us", "weight_kib", "worst16"), vector)
                    )
                },
            )
            if metal:
                methods[name]["metal_us"] = metal[stream][j].mean()
            if spells:
                summary, latencies = recovery(mse, on, spells)
                if j == 0:
                    baseline = latencies
                summary["wait_minus_always"] = interval(latencies - baseline)
                methods[name]["recovery"] = summary
        pooled.append(metrics)
        report[stream] = dict(
            frozen_mse=fixed.mean(), delivery=arrived.mean(), methods=methods
        )
    assert next(log, None) is None
    data = np.mean(pooled, axis=0)
    overview = {}
    for j, name in enumerate(METHODS):
        overview[name] = {
            k: dict(
                mean=data[j, i].mean(), versus_always=interval(data[j, i] - data[0, i])
            )
            for i, k in enumerate(("mse", "cpu_us", "weight_kib", "worst16"))
        }
        if metal:
            overview[name]["metal_us"] = np.mean(
                [r["methods"][name]["metal_us"] for r in report.values()]
            )
    return dict(overview=overview, streams=report)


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
    result = summarize(args.cpu, metal if metal.exists() else None)
    (args.cpu / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for name, v in result["overview"].items():
        print(
            name,
            {
                k: round(x["mean"] if isinstance(x, dict) else x, 6)
                for k, x in v.items()
            },
        )


if __name__ == "__main__":
    main()
