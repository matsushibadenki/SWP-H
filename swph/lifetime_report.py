"""E11 paired loss, recovery latency, forecast calibration and cost audit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows

SEEDS = range(17000, 17032)
STREAMS = ("Fast", "FastLag", "Mixed", "MixedLag", "Jitter", "Missing", "Severe")
T = 512
H = 12
DRAWS = np.random.default_rng(11).integers(len(SEEDS), size=(5000, len(SEEDS)))


def interval(d):
    lo, hi = np.quantile(d[DRAWS].mean(axis=1), [0.025, 0.975])
    return [d.mean(), lo, hi]


def timing(path):
    with path.open() as f:
        lines = csv.reader(f)
        next(lines)
        result = {}
        for stream in STREAMS:
            times = []
            for seed in SEEDS:
                s, w, *ns = next(lines)
                assert (int(s), w) == (seed, stream)
                times.append([int(n) / T / 1000 for n in ns])
            result[stream] = np.array(times).mean(axis=0)
        assert next(lines, None) is None
    return result


def read_stream(steps, forecasts, stream):
    data = np.empty((len(SEEDS), T, 25))
    audit = []
    for i, seed in enumerate(SEEDS):
        last = -1
        end = 0
        for t in range(T):
            s, w, step, fast, regime, start, stop, origin, *fields = next(steps)
            assert (int(s), w, int(step)) == (seed, stream, t)
            if t == end:
                assert int(start) == t
                end = int(stop)
                segment = (fast, regime, start, stop)
            assert segment == (fast, regime, start, stop) and t < end <= T
            source = int(origin) if origin else -1
            data[i, t] = int(fast), source, *fields
            if source == -1:
                assert (data[i, t, 10:] == 0).all()
                continue
            assert last < source <= t and t - source <= 10
            last = source
            if source + H >= T:
                continue
            a, b, c, d, run, events, current, remaining, life, *probs = next(forecasts)
            assert (int(a), b, int(c), int(d)) == (seed, stream, t, source)
            assert 0 < int(run) <= source + 1 and 0 <= int(events) <= 24
            assert 0 <= int(life) <= H and len(probs) == 2 * H
            audit.append(
                (i, t, source, int(current), int(remaining), int(life), *probs)
            )
        assert end == T
    assert np.isfinite(data).all()
    return data, np.array(audit, dtype=float)


def calibration(a, steps):
    i, t, source, current, remaining, life = a[:, :6].astype(int).T
    same, valid = np.split(a[:, 6:], 2, axis=1)
    assert ((0 <= a[:, 6:]) & (a[:, 6:] <= 1)).all()
    assert (np.diff(same, axis=1) <= 0).all() and (np.diff(valid, axis=1) <= 0).all()
    assert (valid[current == 0] == 0).all()
    h = np.arange(1, H + 1)
    lead = t - source + 1
    update = (steps[i, t, 10] + steps[i, t, 11]) > 0
    # The policy recorded at t+1 must correspond to the prediction at t.
    threshold = np.where(steps[i, t, 6] > 0, 0.50, 0.60)
    p = valid[np.arange(len(t)), lead - 1]
    unambiguous = np.abs(p - threshold) > 1e-7
    assert np.all((steps[i, t + 1, 6] == (p >= threshold)) | ~unambiguous)
    result = {"n": len(t), "updates": int(update.sum())}
    for name, curve, actual, baseline in (
        ("duration", same, remaining, 0.875**h),
        ("validity", valid, life, same * current[:, None]),
    ):
        target = actual[:, None] >= h
        error = (curve - target) ** 2
        control = (baseline - target) ** 2
        result[name] = dict(
            expected=curve.sum(axis=1).mean(),
            observed=actual.mean(),
            mae=np.abs(curve.sum(axis=1) - actual).mean(),
            brier=error.mean(),
            control_brier=control.mean(),
            paired_difference=interval(
                np.array(
                    [
                        (error[i == j] - control[i == j]).mean()
                        for j in range(len(SEEDS))
                    ]
                )
            ),
            lead_brier=error[np.arange(len(t)), lead - 1].mean(),
            brier_by_horizon=error.mean(axis=0).tolist(),
        )
    result["update_validity"] = dict(
        observed=life[update].mean(),
        expected=valid[update].sum(axis=1).mean(),
        mae=np.abs(valid[update].sum(axis=1) - life[update]).mean(),
        valid_at_lead=(life[update] >= lead[update]).mean(),
        forecast_at_lead=p[update].mean(),
        lead_brier=np.mean((p[update] - (life[update] >= lead[update])) ** 2),
    )
    return result


def recovery(mse, stable):
    # Three consecutive successes. If none occur, charge the full stable spell.
    waits = []
    for i, mask in enumerate(stable):
        for cycle in range(4):
            end = (cycle + 1) * 128
            start = cycle * 128 + mask[cycle * 128 : end].argmax()
            assert mask[start:end].all()
            ok = sliding_window_view(mse[i, start:end] <= 0.003, 3).all(axis=1)
            waits.append((ok.any(), ok.argmax() if ok.any() else end - start))
    hit, wait = np.asarray(waits).T
    return dict(
        reached=int(hit.sum()),
        n=len(wait),
        mean_wait=wait.mean(),
        p90_wait=np.quantile(wait, 0.90),
    )


def resume(enabled, stable):
    # Count only spells not already serving a candidate at the first stable tick.
    times = []
    for i, mask in enumerate(stable):
        for cycle in range(4):
            end = (cycle + 1) * 128
            start = cycle * 128 + mask[cycle * 128 : end].argmax()
            if not enabled[i, start]:
                on = sliding_window_view(enabled[i, start:end], 3).all(axis=1)
                times.append((on.any(), on.argmax() if on.any() else end - start))
    if not times:
        return dict(n=0)
    hit, wait = np.asarray(times).T
    return dict(n=len(times), resumed=int(hit.sum()), mean_wait=wait.mean())


def summarize(folder, metal_timing=None):
    steps = rows(folder, "steps")
    forecasts = rows(folder, "predictions")
    times = timing(folder / "timing.csv")
    gpu = timing(metal_timing) if metal_timing else None
    report = {}
    pooled = []
    for stream in STREAMS:
        data, audit = read_stream(steps, forecasts, stream)
        (
            fast,
            source,
            frozen,
            candidate,
            three,
            four,
            enabled,
            duration,
            no_expiry,
            latched,
        ) = data.transpose(2, 0, 1)[:10]
        fast = fast.astype(bool)
        stable = ~fast
        assert not enabled[:, 0].any()
        assert (np.diff(latched, axis=1) > 0).sum(axis=1).max() <= 1
        assert (data[:, :, 10::5] <= 64).all()
        assert not data[:, :, 13].any()
        policy = np.where(enabled, candidate, frozen)
        scores = dict(
            Predict=policy,
            E10=three,
            E10Four=four,
            Frozen=frozen,
            Always=candidate,
            Duration=np.where(duration, candidate, frozen),
            NoExpiry=np.where(no_expiry, candidate, frozen),
            Latched=np.where(latched, candidate, frozen),
        )
        result = dict(
            delivered=(source >= 0).mean(),
            active=enabled.mean(),
            fast_active=enabled[fast].mean(),
            false_adoptions=((enabled > 0) & (candidate > frozen + 0.0001))
            .sum(axis=1)
            .mean(),
            missed_gain=np.where(enabled, 0, np.maximum(0, frozen - candidate)).mean(),
            calibration=calibration(audit, data),
        )
        if stable.any():
            result.update(
                stable_active=enabled[stable].mean(), resume=resume(enabled, stable)
            )
        methods = {}
        for name, v in scores.items():
            worst = sliding_window_view(v, 16, axis=1).mean(axis=2).max(axis=1)
            m = dict(
                mse=v.mean(),
                worst16=worst.mean(),
                fast_mse=v[fast].mean(),
                predict_minus=interval((policy - v).mean(axis=1)),
            )
            if stable.any():
                m.update(stable_mse=v[stable].mean(), recovery=recovery(v, stable))
            methods[name] = m
        for j, name in enumerate(("Predict", "E10", "E10Four")):
            writes, restores, saves, stale, energy = data[
                :, :, 10 + 5 * j : 15 + 5 * j
            ].transpose(2, 0, 1)
            assert (energy[source < 0] == 0).all()
            methods[name].update(
                cpu_us=times[stream][j],
                written=writes.sum(axis=1).mean(),
                weight_kib=(writes / 8 + 16 * (restores + saves)).sum(axis=1).mean(),
                restored=restores.sum(axis=1).mean(),
                saved=saves.sum(axis=1).mean(),
                stale_fraction=stale.mean(),
            )
            if gpu:
                methods[name]["metal_us"] = gpu[stream][j]
        result["methods"] = methods
        report[stream] = result
        pooled.append([v.mean(axis=1) for v in scores.values()])
    assert next(steps, None) is None and next(forecasts, None) is None
    overall = np.mean(pooled, axis=0)
    overview = {
        name: dict(mse=v.mean(), predict_minus=interval(overall[0] - v))
        for name, v in zip(scores, overall)
    }
    for name in ("Predict", "E10", "E10Four"):
        for key in ("cpu_us", "weight_kib", "metal_us"):
            if key in methods[name]:
                overview[name][key] = np.mean(
                    [v["methods"][name][key] for v in report.values()]
                )
    return dict(overview=overview, streams=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    args = parser.parse_args()
    extra = args.cpu / "metal_timing.csv"
    if args.metal:
        for name in ("steps", "predictions"):
            if digest(args.cpu, name) != digest(args.metal, name):
                raise ValueError(f"{name}.csv differs between CPU and Metal")
        extra = args.metal / "timing.csv"
        print("CPU and Metal traces match.")
    report = summarize(args.cpu, extra if extra.exists() else None)
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, x in report["overview"].items():
        print(name, round(x["mse"], 7))


if __name__ == "__main__":
    main()
