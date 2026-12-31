"""E4 and E5. Paired CPU study with five independent learning histories."""

import argparse
import ctypes as ct
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .controller import Controller
from .editor import mse, propose
from .experiment import write_csv
from .model import BANKS, STEPS, make_trial

ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    "count",
    "clipped",
    "recurrent",
    "independent",
    "refractory",
    "spaced",
    "guarded",
    "censored",
)
SCALES = (0.7, 0.85, 1.0, 1.15, 1.3, 1.5)
THRESHOLDS = (1.3, 1.6, 1.9, 2.2, 2.5, 3.0)
GRID = dict(
    count=THRESHOLDS,
    clipped=(2.0, 3.0, 4.0, 5.0, 6.0, 8.0),
    recurrent=SCALES,
    independent=SCALES,
    refractory=SCALES,
    spaced=THRESHOLDS,
    guarded=(3.0, 4.0, 5.0, 6.0, 8.0, 10.0),
    frozen=SCALES,
)
STABLE_GRID = dict(
    GRID, censored=(6.0, 8.0, 10.0, 12.0, 16.0, 20.0), baseline=SCALES, init=SCALES
)
INIT = (0.85, 0.45, 0.2)
HISTORIES = 5
TRAIN, DEV, TEST = 64, 32, 200
TEST_START = 5000
FROZEN = (0.28, 0.35, 0.6)


@lru_cache
def library():
    ext = "dylib" if sys.platform == "darwin" else "so"
    fn = ct.CDLL(str(ROOT / "target" / "release" / f"libswph.{ext}")).swph_select
    fn.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_uint32,
        ct.c_double,
        ct.POINTER(ct.c_double),
    ]
    fn.restype = ct.c_int32
    return fn


class Selector:
    def __init__(self, method, scale, weights):
        self.fn = library()
        self.mode = METHODS.index(
            "recurrent" if method in ("frozen", "init", "baseline") else method
        )
        self.scale = scale
        self.weights = (ct.c_double * 3)(
            *({"frozen": FROZEN, "init": INIT}.get(method, weights))
        )

    def __call__(self, evidence):
        if evidence.shape != (STEPS, BANKS):
            raise ValueError("expected a [16,64] window")
        x = np.require(evidence, dtype=np.float64, requirements=("C", "A"))
        bank = self.fn(x.ctypes.data, x.size, self.mode, self.scale, self.weights)
        if not 0 <= bank < BANKS:
            raise ValueError("invalid selector argument")
        return bank


def learn(start, stable):
    c = Controller()
    if stable:
        c.weights[:] = INIT
        c.traces.lr = 0.006
    accepted = 0
    for seed in range(start, start + TRAIN):
        t = make_trial(seed, "bursts", mixed=True)
        d = c.select(t.evidence, flat=True)
        ok = propose(t, d.bank, seed, rank=None)[1]
        c.reward(d, ok)
        if stable:
            c.weights[:] = np.clip(c.weights * (1.5 / c.weights.sum()), 0.02, 1.0)
        accepted += ok
    return c.weights, accepted


def calibrate(history, stable=False):
    """Use commit decisions as feedback. No fault indices or test labels."""
    start = (6000 if stable else 4000) + history * (TRAIN + DEV)
    grid = STABLE_GRID if stable else GRID
    weights, accepted = learn(start, stable)
    original, raw_count = learn(start, False) if stable else (weights, accepted)
    sweep = {
        name: [
            Selector(name, v, original if name == "baseline" else weights)
            for v in values
        ]
        for name, values in grid.items()
    }
    scores = {m: np.zeros(len(g), dtype=int) for m, g in grid.items()}
    for seed in range(start + TRAIN, start + TRAIN + DEV):
        t = make_trial(seed, "bursts", mixed=True)
        rewards = {}
        for name, choices in sweep.items():
            for i, select in enumerate(choices):
                b = select(t.evidence)
                if b not in rewards:
                    rewards[b] = propose(t, b, seed, rank=None)[1]
                scores[name][i] += rewards[b]
    best = {m: g[int(scores[m].argmax())] for m, g in grid.items()}
    return dict(
        start=start,
        train_accepted=accepted,
        weights=weights.tolist(),
        original=original.tolist(),
        raw_accepted=raw_count,
        saturated=int(np.count_nonzero((weights == 1) | (weights == 0.02))),
        grid_accepts={k: v.tolist() for k, v in scores.items()},
        best=best,
    )


def score(t, bank, seed):
    patch, ok, _ = propose(t, bank, seed, rank=None)
    delta = patch.left @ patch.right.T if ok else np.zeros_like(t.damaged[bank])
    drift = float(np.max(np.abs(t.retention @ delta)))
    base = t.damaged[bank] - t.clean[bank]
    before = (
        0.0
        if t.fault is None
        else mse(t.test @ (t.damaged[t.fault] - t.clean[t.fault]), 0)
    )
    after = mse(t.test @ (base + delta), 0) + (before if bank != t.fault else 0.0)
    return dict(
        accepted=int(ok),
        drift=drift,
        hit=int(bank == t.fault) if before else None,
        recovery=1 - after / before if before else None,
    )


def interval(difference):
    """Crossed bootstrap over training histories and shared test seeds."""
    rng = np.random.default_rng(901)
    n, k = difference.shape
    h = rng.integers(n, size=(3000, n, 1))
    s = rng.integers(k, size=(3000, 1, k))
    return np.quantile(difference[h, s].mean(axis=(1, 2)), [0.025, 0.975]).tolist()


def summarize(rows):
    output = {}
    for scenario in sorted({r["scenario"] for r in rows}):
        grouped = {}
        for row in rows:
            if row["scenario"] == scenario:
                grouped.setdefault(row["method"], []).append(row)
        results = {}
        for method, g in grouped.items():
            result = dict(
                accepted=float(np.mean([r["accepted"] for r in g])),
                max_drift=max(r["drift"] for r in g),
            )
            if scenario != "healthy":
                for key in ("hit", "recovery"):
                    values = np.array([r[key] for r in g]).reshape(-1, HISTORIES).T
                    result[key] = float(values.mean())
                    result[key + "_by_history"] = values.mean(axis=1).tolist()
                    ref = (
                        np.array([r[key] for r in grouped["recurrent"]])
                        .reshape(-1, HISTORIES)
                        .T
                    )
                    result["minus_recurrent_" + key + "_ci"] = interval(values - ref)
            results[method] = result
        output[scenario] = results
    return output


def timing_probe(selectors, first):
    # Exactly four peaks per bank. Only their ordering carries information.
    results = {m: 0 for m in selectors[0]}
    for seed in range(first, first + TEST):
        rng = np.random.default_rng([81, seed])
        target = int(rng.integers(BANKS))
        x = np.ones((STEPS, BANKS))
        for bank in range(BANKS):
            start = int(rng.integers(13))
            x[start : start + 4, bank] = 5.0
        x[:, target] = 1.0
        x[rng.integers(4) :: 4, target] = 5.0
        for methods in selectors:
            for m, select in methods.items():
                results[m] += int(select(x) == target)
    return {m: v / (TEST * HISTORIES) for m, v in results.items()}


def run(out, stable=False):
    out.mkdir(parents=True, exist_ok=True)
    histories = [calibrate(h, stable) for h in range(HISTORIES)]
    selectors = [
        {
            m: Selector(m, v, h["original" if m == "baseline" else "weights"])
            for m, v in h["best"].items()
        }
        for h in histories
    ]
    previous = Controller()
    previous.weights[:] = json.loads(
        (ROOT / "docs/results/main/summary.json").read_text()
    )["weights"]
    rows = []
    first = 7000 if stable else TEST_START
    cases = (
        ("bursts", "short", "long", "healthy", "single")
        if stable
        else ("bursts", "single", "rank4", "healthy", "null", "rotated")
    )
    for seed in range(first, first + TEST):
        for case in cases:
            t = make_trial(
                seed,
                {"rotated": "null", "short": "bursts", "long": "bursts"}.get(
                    case, case
                ),
                burst_length={"short": 1, "long": 6}.get(case, 3),
                mixed=True,
                rotate=case == "rotated",
            )
            reference = previous.select(t.evidence, focus=True).bank
            cached = {}
            for h, methods in enumerate(selectors):
                banks = {m: select(t.evidence) for m, select in methods.items()}
                banks["e3"] = reference
                for method, bank in banks.items():
                    if bank not in cached:
                        cached[bank] = score(t, bank, seed)
                    rows.append(
                        dict(
                            scenario=case,
                            seed=seed,
                            history=h,
                            method=method,
                            bank=bank,
                            fault=t.fault,
                            **cached[bank],
                        )
                    )
    write_csv(out / "trials.csv", rows)
    report = dict(
        train=TRAIN,
        dev=DEV,
        test=TEST,
        first_test=first,
        grid=STABLE_GRID if stable else GRID,
        timing_probe=timing_probe(selectors, first),
        histories=histories,
        results=summarize(rows),
    )
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for case, methods in report["results"].items():
        print(
            case,
            {
                m: round(100 * v.get("hit", v["accepted"]), 1)
                for m, v in methods.items()
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stable", action="store_true")
    args = parser.parse_args()
    run(args.out or Path("runs/stable" if args.stable else "runs/study"), args.stable)
