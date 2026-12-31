"""E6. A synthetic correspondence control inspired by 360°-JEPA, not a panorama model."""

import argparse
import json
from pathlib import Path

import numpy as np

from .experiment import write_csv

MODES = ("same", "visible", "hidden", "both", "wrong")
N = 64


def align(target, shifted, mode):
    """Undo a known channel permutation on either of two blocks, or both."""
    if mode not in MODES:
        raise ValueError(mode)
    result = target.copy()
    for block, scope in ((slice(0, 4), "visible"), (slice(4, 8), "hidden")):
        if mode in (scope, "both", "wrong"):
            result[:, shifted, block] = np.roll(
                target[:, shifted, block], 1 if mode == "wrong" else -1, axis=-1
            )
    return result


def sample(seed):
    rng = np.random.default_rng(seed)
    # Only the first four context coordinates are available at inference.
    mapping = np.linalg.qr(rng.normal(size=(4, 4)))[0]

    def pair(n):
        z = rng.normal(size=(n, 4))
        context = z + rng.normal(0, 0.15, z.shape)
        target = np.hstack((z, z @ mapping)) + rng.normal(0, 0.15, (n, 8))
        return context, target

    x, y = pair(256)
    w = np.linalg.solve(x.T @ x + 0.1 * np.eye(4), x.T @ y)
    x, y = pair(16 * N)
    prediction = (x @ w).reshape(16, N, 8)
    y = y.reshape(16, N, 8)
    shifted = rng.choice(N, size=8, replace=False)
    fault = int(rng.integers(N))
    direction = rng.normal(size=8)
    direction /= np.linalg.norm(direction)
    faulty = y.copy()
    faulty[:, fault] += rng.normal(size=(16, 1)) * direction
    return prediction, y, faulty, shifted, fault


def score(predicted, observed):
    return np.mean((observed - predicted) ** 2, axis=(0, 2))


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    maxima = []
    for seed in range(9000, 9200):
        predicted, y, *_ = sample(seed)
        maxima.append(score(predicted, y).max())
    threshold = float(np.quantile(maxima, 0.95))
    rows = []
    for seed in range(9200, 9400):
        predicted, normal, faulty, shifted, fault = sample(seed)
        for mode in ("unshifted", *MODES):

            def observe(data):
                if mode == "unshifted":
                    return score(predicted, data)
                target = data.copy()
                for i in (0, 4):
                    target[:, shifted, i : i + 4] = np.roll(
                        target[:, shifted, i : i + 4], 1, axis=-1
                    )
                return score(predicted, align(target, shifted, mode))

            healthy = observe(normal)
            damaged = observe(faulty)
            rows.append(
                dict(
                    seed=seed,
                    mode=mode,
                    fault=fault,
                    bank=int(damaged.argmax()),
                    hit=int(damaged.argmax() == fault),
                    alarm=int(healthy.max() > threshold),
                    normal_mse=float(healthy.mean()),
                    detected=int(damaged.max() > threshold),
                )
            )
    summary = {}
    for mode in ("unshifted", *MODES):
        summary[mode] = {
            k: float(np.mean([r[k] for r in rows if r["mode"] == mode]))
            for k in ("hit", "alarm", "normal_mse", "detected")
        }
    report = dict(threshold=threshold, results=summary)
    write_csv(out / "trials.csv", rows)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/transport"))
    print(json.dumps(run(parser.parse_args().out), indent=2))
