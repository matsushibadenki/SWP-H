"""Stage-level CPU/wall measurements, separate from the quality study."""

import argparse
import json
import os
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np

from .controller import Controller
from .editor import compile_patch, validate
from .model import (
    BANKS,
    LATENT,
    STEPS,
    WIDTH,
    fit_observer,
    latent_error,
    make_trial,
    projection,
)
from .study import Selector


def stages(seed, history):
    t = make_trial(seed, "bursts", mixed=True)
    rng = np.random.default_rng([seed, 91])
    sensor = projection()
    train = rng.normal(size=(96, WIDTH))
    target = train @ (t.clean @ sensor).transpose(1, 0, 2).reshape(WIDTH, -1)
    target += rng.normal(0, 0.16, target.shape)
    forecast = fit_observer(train, target)
    state = rng.normal(size=(STEPS, WIDTH))
    observed = (state @ (t.damaged @ sensor)).transpose(1, 0, 2)
    observed += rng.normal(0, 0.16, (STEPS, BANKS, LATENT))
    selectors = {
        m: Selector(m, history["best"][m], history["weights"])
        for m in (
            "recurrent",
            "independent",
            "refractory",
            "count",
            "clipped",
            "spaced",
            "guarded",
            "censored",
        )
    }
    c = Controller()
    c.weights[:] = history["weights"]
    # Hold the candidate fixed to isolate costs from the selector's accuracy.
    i = t.fault
    base = t.damaged[i]
    residual = t.labels(i, "fit", seed) - t.fit @ base
    labels = t.labels(i, "validation", seed)

    def edit():
        return compile_patch(i, t.fit, residual, t.protected, rank=None)

    patch = edit()

    def local():
        return validate(
            base, base + patch.left @ patch.right.T, t.validation, labels, t.guard
        )

    def full():
        return validate(base, patch.apply(t.damaged)[i], t.validation, labels, t.guard)

    assert local() == full()
    assert c.select(t.evidence, flat=True).bank == Selector(
        "recurrent", 1.0, c.weights
    )(t.evidence)

    def pipeline(rule, copy):
        b = rule(t.evidence)
        w = t.damaged[b]
        delta = compile_patch(
            b, t.fit, t.labels(b, "fit", seed) - t.fit @ w, t.protected, rank=None
        )
        candidate = (
            delta.apply(t.damaged)[b] if copy else w + delta.left @ delta.right.T
        )
        return validate(
            w, candidate, t.validation, t.labels(b, "validation", seed), t.guard
        )

    reference = Selector("recurrent", 1.0, c.weights)

    def python_rule(e):
        return c.select(e, flat=True).bank

    assert pipeline(python_rule, True) == pipeline(reference, False)
    return {
        "fit": (lambda: fit_observer(train, target), 3),
        "sensor_fixed": (lambda: t.damaged @ sensor, 10),
        "sensor_rotate": (lambda: t.damaged @ projection([seed, 72]), 10),
        "predict_error": (lambda: latent_error(state, forecast, observed), 10),
        "python_rsnn": (lambda: python_rule(t.evidence), 3),
        "rust_rsnn_same": (lambda: reference(t.evidence), 120),
        **{
            m: (lambda rule=rule: rule(t.evidence), 120)
            for m, rule in selectors.items()
        },
        "compile": (edit, 8),
        "validate_full": (full, 10),
        "validate_local": (local, 10),
        "python_full": (lambda: pipeline(python_rule, True), 3),
        "rust_local_same": (lambda: pipeline(reference, False), 5),
        "guarded_local": (lambda: pipeline(selectors["guarded"], False), 5),
        "censored_local": (lambda: pipeline(selectors["censored"], False), 5),
    }


def measure(history):
    results = {}
    rng = np.random.default_rng(454)
    for seed in range(8000, 8032):
        jobs = stages(seed, history)
        for name in rng.permutation(list(jobs)):
            call, repeats = jobs[name]
            call()
            cpu = time.process_time_ns()
            wall = time.perf_counter_ns()
            for _ in range(repeats):
                call()
            elapsed = time.perf_counter_ns() - wall
            used = time.process_time_ns() - cpu
            tracemalloc.start()
            call()
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            results.setdefault(str(name), []).append(
                (used / repeats / 1000, elapsed / repeats / 1000, peak)
            )
    return {
        name: dict(
            cpu_us=float(np.median(a, axis=0)[0]),
            wall_us=float(np.median(a, axis=0)[1]),
            wall_p95_us=float(np.quantile(a, 0.95, axis=0)[1]),
            traced_peak_bytes=int(np.max(a, axis=0)[2]),
        )
        for name, a in results.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/stable/summary.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/profile.json"))
    args = parser.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        parser.error("run with OPENBLAS_NUM_THREADS=1")
    h = json.loads(args.study.read_text())["histories"][0]
    report = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        first_seed=8000,
        windows=32,
        stages=measure(h),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for name, r in report["stages"].items():
        print(
            name, round(r["cpu_us"], 2), round(r["wall_us"], 2), r["traced_peak_bytes"]
        )
