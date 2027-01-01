"""Paired recovery, false approvals and verification-based expiry renewal."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .recovery_report import first_three

LENGTHS = (14, 20, 32)
DELAYS = (1, 3, 6)
NOISE = ("Independent", "Shared")
T = 512
START = 96
CYCLE = 128
GAP = 6


class Study(NamedTuple):
    seeds: range
    methods: tuple[str, ...]
    contrasts: tuple[tuple[int, int], ...]
    first_renewal: int
    bootstrap_seed: int


RENEWAL = Study(
    range(29000, 29032),
    ("Baseline", "Verify", "Renew"),
    ((2, 0), (2, 1), (1, 0)),
    2,
    17,
)
PERSISTENCE = Study(
    range(32000, 32032),
    ("Baseline", "Renew", "Persistent", "Selective"),
    ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)),
    1,
    18,
)


def cells():
    return product(LENGTHS, DELAYS, NOISE)


def interval(delta, draws):
    low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    return [delta.mean(), low, high]


def ready_interval(total_delta, count, draws):
    if (count == count[0]).all():
        return interval(total_delta / count[0], draws)
    # Variable delivery can leave a different number of evaluable spells in
    # each seed. Resample whole seeds and pool their spells within each draw.
    n = count[draws].sum(axis=1)
    valid = n > 0
    paired = total_delta[draws[valid]].sum(axis=1) / n[valid]
    lo, hi = np.quantile(paired, [0.025, 0.975])
    return [total_delta.sum() / count.sum(), lo, hi]


def timing(path, seeds):
    with path.open() as f:
        reader = csv.reader(f)
        next(reader)
        result = {}
        for cell in cells():
            values = []
            for seed in seeds:
                s, n, d, noise, *ns = next(reader)
                assert (int(s), int(n), int(d), noise) == (seed, *cell)
                values.append([int(v) / T / 1000 for v in ns])
            result[cell] = np.array(values).mean(axis=0)
        assert next(reader, None) is None
    return result


def read_cell(reader, cell, study):
    length, delay, noise = cell
    values = np.empty((len(study.seeds), T, len(study.methods), 13))
    frozen = np.empty((len(study.seeds), T))
    delivered = np.empty((len(study.seeds), T), dtype=bool)
    for i, seed in enumerate(study.seeds):
        for t in range(T):
            s, n, d, k, tick, arrive, baseline, *fields = next(reader)
            assert (int(s), int(n), int(d), k, int(tick)) == (
                seed,
                length,
                delay,
                noise,
                t,
            )
            allowed = t >= delay and not START <= (t - delay) % CYCLE < START + GAP
            assert int(arrive) == allowed
            delivered[i, t] = allowed
            frozen[i, t] = float(baseline)
            values[i, t] = np.asarray(fields, dtype=float).reshape(
                len(study.methods), 13
            )
    return values, delivered, frozen


def recovery(mse, length, delay, arrival):
    hit = np.zeros((*mse.shape[:2], 4))
    ready_hit = np.zeros_like(hit)
    wait = np.full_like(hit, np.nan)
    remaining = length - (GAP + delay + 3)
    for i in range(mse.shape[1]):
        for cycle, start in enumerate(range(START, T, CYCLE)):
            end = start + length
            delivered = np.flatnonzero(arrival[i, start + delay : end]) + start + delay
            origin = delivered[2] + 1 if len(delivered) >= 3 else end
            for j in range(mse.shape[0]):
                _, hit[j, i, cycle] = first_three(mse[j, i, start:end] <= 0.003)
                if remaining >= 3:
                    assert end - origin == remaining
                    wait[j, i, cycle], ready_hit[j, i, cycle] = first_three(
                        mse[j, i, origin:end] <= 0.003
                    )
    return hit, ready_hit, wait, remaining


def metrics(worst, hit, ready_hit, wait, study, draws):
    ready = np.isfinite(wait[0])
    result = {}
    for j, name in enumerate(study.methods):
        result[name] = dict(
            worst16=worst[j].mean(),
            recovered=int(hit[j].sum()),
            spells=hit[j].size,
            ready_recovered=int(ready_hit[j].sum()),
            ready_spells=int(ready.sum()),
            ready_censored_wait=wait[j][ready].mean() if ready.any() else None,
        )
    contrasts = {}
    for a, b in study.contrasts:
        d = dict(
            worst16=interval(worst[a] - worst[b], draws),
            recovery_rate=interval((hit[a] - hit[b]).mean(axis=1), draws),
        )
        count = ready.sum(axis=1)
        if count.any():
            d["ready_recovery_rate"] = ready_interval(
                (ready_hit[a] - ready_hit[b]).sum(axis=1), count, draws
            )
            d["ready_censored_wait"] = ready_interval(
                np.nansum(wait[a] - wait[b], axis=1), count, draws
            )
        contrasts[f"{study.methods[a]}-{study.methods[b]}"] = d
    return dict(methods=result, contrasts=contrasts)


def summarize(folder, metal_path=None, study=RENEWAL):
    n = len(study.seeds)
    draws = np.random.default_rng(study.bootstrap_seed).integers(n, size=(5000, n))
    reader = rows(folder, "steps")
    cpu = timing(folder / "timing.csv", study.seeds)
    metal = timing(metal_path, study.seeds) if metal_path else None
    traces = {}
    paired = {}
    anchors = {}
    baseline_by_noise = {}
    counts = (
        "checks",
        "accepted",
        "bad_source",
        "audited_next",
        "bad_next",
        "grants",
        "bad_grant",
        "renewed_outputs",
        "bad_renewed_outputs",
        "harmful_outputs",
    )
    for cell in cells():
        length, delay, noise = cell
        data, delivered, frozen = read_cell(reader, cell, study)
        (
            mse,
            on,
            train,
            probe,
            charged,
            grant,
            use,
            bad_src,
            bad_next,
            audited,
            writes,
            restores,
            saves,
        ) = data.transpose(3, 2, 0, 1)
        assert np.isfinite(data).all() and (np.where(on, mse, frozen) == mse).all()
        if length in anchors:
            assert np.array_equal(frozen, anchors[length])
        else:
            anchors[length] = frozen
        key = length, delay
        if key in baseline_by_noise:
            assert np.array_equal(data[:, :, 0], baseline_by_noise[key])
        else:
            baseline_by_noise[key] = data[:, :, 0].copy()
        accepted = probe == 2
        assert not (grant * (~accepted)).any()
        assert not probe[0].any()
        assert (
            not grant[: study.first_renewal].any()
            and not use[: study.first_renewal].any()
        )
        assert not ((bad_src + bad_next + audited) * (~accepted)).any()
        assert not (bad_next * (1 - audited)).any()
        assert not (train * (probe > 0)).any()
        spent = 4 * train + charged
        assert not spent[:, ~delivered].any()
        assert (spent.cumsum(axis=2) <= 3 * delivered.cumsum(axis=1)).all()
        assert ((4 * train + (probe > 0)).cumsum(axis=2) <= spent.cumsum(axis=2)).all()
        assert not (((writes + restores + saves) > 0) & (train == 0)).any()
        assert not (use[:, :, :-1] * (1 - on[:, :, 1:])).any()
        worse = mse > frozen + 0.0001
        worst = sliding_window_view(mse, 16, axis=2).mean(axis=-1).max(axis=2)
        hit, ready_hit, wait, remaining = recovery(mse, length, delay, delivered)
        out = metrics(worst, hit, ready_hit, wait, study, draws)
        out["remaining_after_three"] = max(0, remaining)
        for j, name in enumerate(study.methods):
            v = out["methods"][name]
            v.update(
                checks=int((probe[j] > 0).sum()),
                accepted=int(accepted[j].sum()),
                bad_source=int(bad_src[j].sum()),
                audited_next=int(audited[j].sum()),
                bad_next=int(bad_next[j].sum()),
                grants=int(grant[j].sum()),
                bad_grant=int((grant[j] * bad_next[j]).sum()),
                renewed_outputs=int(use[j, :, :-1].sum()),
                bad_renewed_outputs=int((use[j, :, :-1] * worse[j, :, 1:]).sum()),
                harmful_outputs=int((on[j] * worse[j]).sum()),
                spent=spent[j].sum(axis=1).mean(),
                written_kib=(writes[j] / 8 + 16 * (restores[j] + saves[j]))
                .sum(axis=1)
                .mean(),
                cpu_us=cpu[cell][j],
            )
            if metal:
                v["metal_us"] = metal[cell][j]
        traces[f"{length}-{delay}-{noise}"] = out
        paired[cell] = (worst, hit, ready_hit, wait)
    assert next(reader, None) is None
    pooled = {}
    subsets = {
        "all": list(paired),
        **{k: [c for c in paired if c[2] == k] for k in NOISE},
        **{f"delay_{n}": [c for c in paired if c[1] == n] for n in DELAYS},
        **{f"length_{n}": [c for c in paired if c[0] == n] for n in LENGTHS},
    }
    for label, subset in subsets.items():
        worst = np.mean([paired[c][0] for c in subset], axis=0)
        hit, ready_hit, wait = [
            np.concatenate([paired[c][j] for c in subset], axis=2) for j in (1, 2, 3)
        ]
        out = metrics(worst, hit, ready_hit, wait, study, draws)
        for name in study.methods:
            selected = [traces[f"{a}-{b}-{k}"]["methods"][name] for a, b, k in subset]
            out["methods"][name].update(
                {key: sum(v[key] for v in selected) for key in counts}
            )
        pooled[label] = out
    return dict(cells=traces, pooled=pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    parser.add_argument("--persistence", action="store_true")
    parser.add_argument(
        "--pilot", action="store_true", help="Analyze the E18 pilot seeds"
    )
    args = parser.parse_args()
    if args.pilot and not args.persistence:
        parser.error("--pilot requires --persistence")
    study = PERSISTENCE if args.persistence else RENEWAL
    if args.pilot:
        study = study._replace(seeds=range(31000, 31008))
    metal = args.cpu / "metal_timing.csv"
    if args.metal:
        if digest(args.cpu, "steps") != digest(args.metal, "steps"):
            raise ValueError("CPU and Metal histories differ")
        metal = args.metal / "timing.csv"
        print("CPU and Metal histories match")
    report = summarize(args.cpu, metal if metal.exists() else None, study)
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for rule, v in report["pooled"]["all"]["methods"].items():
        print(rule, v)


if __name__ == "__main__":
    main()
