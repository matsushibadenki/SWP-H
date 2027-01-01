"""E19 paired recovery after spending a delivery on regression or verification."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .holdout_report import (
    CYCLE,
    DELAYS,
    GAPS,
    START,
    WINDOWS,
    evaluate_recovery,
    read_cell,
    timing,
)
from .renewal_report import Study, metrics

STUDY = Study(
    range(34000, 34032),
    ("Baseline", "Regress", "Verify"),
    ((1, 0), (2, 0), (1, 2)),
    3,
    19,
)


def stable_start(seed, cycle):
    return START - 3 + (seed + cycle) % 7


def early_arrivals(seeds, gap, delay):
    first = np.zeros((len(seeds), WINDOWS), dtype=bool)
    if gap:
        for i, seed in enumerate(seeds):
            for cycle in range(WINDOWS // CYCLE):
                first[i, cycle * CYCLE + stable_start(seed, cycle) + gap + delay] = True
    return first, np.roll(first, 1, axis=1)


def audit_budget(arrivals, spent):
    credit = np.zeros(spent.shape[:2])
    assert not spent[:, ~arrivals].any()
    for delivered, cost in zip(arrivals.T, spent.transpose(2, 0, 1)):
        credit = np.minimum(credit + 3 * delivered, 8) - cost
        assert (credit >= 0).all()


def summarize(folder, metal_path=None, study=STUDY):
    steps = rows(folder, "steps")
    n = len(study.seeds)
    draws = np.random.default_rng(study.bootstrap_seed).integers(n, size=(5000, n))
    cpu = timing(folder / "timing.csv", study.seeds)
    metal = timing(metal_path, study.seeds) if metal_path else None
    cells = {}
    paired = {}
    frozen_world = None
    for gap, delay in product(GAPS, DELAYS):
        data, arrivals, frozen = read_cell(
            steps, gap, delay, study.seeds, study.methods, 13, stable_start
        )
        if frozen_world is None:
            frozen_world = frozen
        assert np.array_equal(frozen, frozen_world)
        (
            mse,
            on,
            train,
            probe,
            reserved,
            charged,
            same,
            written,
            restored,
            saved,
            scanned,
            early,
            compare,
        ) = data.transpose(3, 2, 0, 1)
        first, second = early_arrivals(study.seeds, gap, delay)
        assert np.isfinite(data).all() and (np.where(on, mse, frozen) == mse).all()
        assert (scanned == 16 * arrivals).all()
        assert not ((written + restored + saved) * (1 - train)).any()
        assert not (reserved.any() or probe[:2].any() or (train * (probe > 0)).any())
        assert np.array_equal(charged, probe > 0) and np.array_equal(same, charged)
        assert not early[0].any() and not compare[0].any()
        assert not (early * (1 - train)).any()
        assert not early[:, ~(first | second)].any()
        assert not compare[:, ~(first | second)].any()
        assert np.array_equal(compare[1][second], early[1][second])
        assert not early[2][second].any() and np.array_equal(compare[2], charged[2])
        if gap == 0:
            assert np.array_equal(data[:, :, 0], data[:, :, 1])
            assert np.array_equal(data[:, :, 0], data[:, :, 2])
        spent = 4 * train + charged
        audit_budget(arrivals, spent)
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        hit, ready_hit, wait, _, lengths = evaluate_recovery(
            mse, arrivals, delay, study.seeds, stable_start
        )
        paired[gap, delay] = worst, hit, ready_hit, wait
        out = metrics(worst, hit, ready_hit, wait, study, draws)
        for j, name in enumerate(study.methods):
            v = out["methods"][name]
            v.update(
                short_recovered=int(hit[j][lengths == 16].sum()),
                short_spells=int((lengths == 16).sum()),
                first_train=int(train[j][first].sum()),
                early_train=int(early[j].sum()),
                early_train_first=int(early[j][first].sum()),
                first_compare=int(compare[j][first].sum()),
                second_compare=int(compare[j][second].sum()),
                verification_passed=int((probe[j] == 2).sum()),
                checks=int(charged[j].sum()),
                harmful_outputs=int((on[j] * (mse[j] > frozen + 0.0001)).sum()),
                spent=spent[j].sum(axis=1).mean(),
                written_kib=(written[j] / 8 + 16 * (restored[j] + saved[j]))
                .sum(axis=1)
                .mean(),
                cpu_us=cpu[gap, delay][j],
            )
            if metal is not None:
                v["metal_us"] = metal[gap, delay][j]
        cells[f"{gap}-{delay}"] = out
    assert next(steps, None) is None
    with_gaps = [k for k in paired if k[0]]
    subsets = {
        "with_gaps": with_gaps,
        **{f"delay_{d}": [k for k in with_gaps if k[1] == d] for d in DELAYS},
        **{f"gap_{g}": [k for k in with_gaps if k[0] == g] for g in GAPS if g},
    }
    pooled = {}
    for label, subset in subsets.items():
        worst = np.mean([paired[k][0] for k in subset], axis=0)
        hit, ready_hit, wait = [
            np.concatenate([paired[k][j] for k in subset], axis=2) for j in (1, 2, 3)
        ]
        out = metrics(worst, hit, ready_hit, wait, study, draws)
        for name in study.methods:
            v = out["methods"][name]
            selected = [cells[f"{g}-{d}"]["methods"][name] for g, d in subset]
            for key in (
                "short_recovered",
                "short_spells",
                "first_train",
                "early_train",
                "early_train_first",
                "first_compare",
                "second_compare",
                "verification_passed",
                "checks",
                "harmful_outputs",
            ):
                v[key] = sum(x[key] for x in selected)
            for key in ("spent", "written_kib", "cpu_us", "metal_us"):
                if key in selected[0]:
                    v[key] = np.mean([x[key] for x in selected])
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
    study = STUDY._replace(seeds=range(33000, 33008)) if args.pilot else STUDY
    report = summarize(args.cpu, metal if metal.exists() else None, study)
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, scores in report["pooled"]["with_gaps"]["methods"].items():
        print(name, scores)


if __name__ == "__main__":
    main()
