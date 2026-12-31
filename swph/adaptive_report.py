"""Audit and summarize the native E8 trajectories. Never used by the learner."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(folder, name):
    path = folder / f"{name}.csv"
    with path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt") as f:
        return list(csv.DictReader(f))


def summarize(folder):
    records = load(folder, "seeds")
    traces = defaultdict(list)
    for r in load(folder, "rounds"):
        traces[(r["case"], r["policy"], r["seed"])].append(r)
    progress = defaultdict(list)
    for r in load(folder, "progress"):
        progress[r["case"], r["seed"]].append(r)
    groups = defaultdict(dict)
    for r in records:
        case, m, seed = r["case"], r["policy"], r["seed"]
        trajectory = traces.pop((case, m, seed))
        assert [int(t["round"]) for t in trajectory] == list(range(16))
        revision = 0
        for t in trajectory:
            revision += int(t["accepted"])
            assert revision == int(t["revision"])
        assert int(r["accepted"]) == revision and float(r["protected_drift"]) == 0
        if m == "Spiking":
            curve = progress[case, seed]
            assert [int(t["step"]) for t in curve] == list(range(17))
            assert [t["revision"] for t in curve[1:]] == [
                t["revision"] for t in trajectory
            ]
            assert (
                curve[0]["mse"] == r["before_mse"]
                and curve[-1]["mse"] == r["after_mse"]
            )
        groups[case].setdefault(m, []).append(r)
    assert not traces and len(groups) == 4 and len(records) == 2560
    draws = np.random.default_rng(100).integers(64, size=(5000, 64))

    def interval(values):
        return np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()

    def vec(rows, key):
        return np.array([float(r[key]) for r in rows])

    report = {}
    for case, methods in groups.items():
        ref = methods["Spiking"]
        denominator = vec(ref, "before_mse")
        primary = 1 - vec(ref, "after_mse") / denominator
        curves = np.array(
            [[float(x["mse"]) for x in progress[case, r["seed"]]] for r in ref]
        )
        result = {
            "mean_mse_per_round": curves.mean(axis=0).tolist(),
            "rounds_with_increase": int((np.diff(curves) > 0).sum()),
            "methods": {},
        }
        for m, rows in methods.items():
            assert [int(r["seed"]) for r in rows] == list(range(11000, 11064))
            np.testing.assert_array_equal(vec(rows, "before_mse"), denominator)
            final = vec(rows, "after_mse")
            gain = 1 - final / denominator
            result["methods"][m] = dict(
                mse=float(final.mean()),
                accuracy=float(vec(rows, "after_accuracy").mean()),
                recovery=float(gain.mean()),
                ci95=interval(gain),
                spiking_minus_method_ci95=interval(primary - gain),
                improved=int((gain > 0).sum()),
                worse=int((gain < 0).sum()),
                commits=int(vec(rows, "accepted").sum()),
            )
        report[case] = result
    return report


def verify_backends(cpu, metal):
    names = ["seeds.csv", "rounds.csv", "progress.csv"] + [
        f"step-{i:02}.swph" for i in range(17)
    ]
    for name in names:
        if (cpu / name).read_bytes() != (metal / name).read_bytes():
            raise ValueError(f"CPU/Metal mismatch in {name}")
    print("CPU and Metal agree on all decisions, results and 17 snapshots.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare-cpu", type=Path)
    args = parser.parse_args()
    if args.compare_cpu:
        verify_backends(args.compare_cpu, args.folder)
    report = summarize(args.folder)
    (args.folder / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for c, summary in report.items():
        print(
            c,
            "mean MSE at steps 0/4/8/12/16",
            summary["mean_mse_per_round"][::4],
            "regressions",
            summary["rounds_with_increase"],
        )
        for m, r in summary["methods"].items():
            print(
                m,
                round(r["recovery"] * 100, 3),
                r["commits"],
                r["worse"],
                [round(x * 100, 3) for x in r["spiking_minus_method_ci95"]],
            )
        print("Spiking 95%", summary["methods"]["Spiking"]["ci95"])
