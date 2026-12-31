"""Reproducible paired experiments. Run with python -m swph.experiment."""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

from .controller import Controller, route
from .editor import mse, propose
from .model import BANKS, RANK, delayed_xor, make_trial

TRAIN = 128
FIRST_TEST = 2000


def train():
    controller = Controller()
    log = []
    for seed in range(TRAIN):
        trial = make_trial(seed, "bursts")
        decision = controller.select(trial.evidence)
        _, accepted, _ = propose(trial, decision.bank, seed)
        controller.reward(decision, accepted)
        log.append(
            dict(
                seed=seed,
                bank=decision.bank,
                accepted=int(accepted),
                **dict(zip(("low", "high", "extreme"), controller.weights)),
            )
        )
    return controller, log


def selections(trial, controller, seed):
    e = trial.evidence
    full = controller.select(e)
    yield "swph", full.bank, full
    yield "edit4", full.bank, full
    yield "unprotected", full.bank, full
    for name, decision in [
        ("frozen", Controller().select(e)),
        ("flat", controller.select(e, flat=True)),
        ("no_recurrence", controller.select(e, recurrent=False)),
        ("last_token", controller.select(trial.forgetful)),
    ]:
        yield name, decision.bank, decision
    yield "energy", int(np.argmax(e.mean(axis=0))), None
    yield "median", int(np.argmax(np.median(e, axis=0))), None
    candidates = route(e)
    counts = (e[:, candidates] > 1.6).sum(axis=0)
    yield "count", int(candidates[np.argmax(counts)]), None
    yield "clipped", int(np.argmax(np.minimum(e, 5).mean(axis=0))), None
    yield "random", int(np.random.default_rng([seed, 108]).integers(BANKS)), None
    if trial.fault is not None:
        yield "oracle", trial.fault, None


def followup_selections(trial, controller, mixed):
    base = controller.select(trial.evidence)
    focus = controller.select(trial.evidence, focus=True)
    rotated = controller.select(mixed.evidence)
    both = controller.select(mixed.evidence, focus=True)
    yield "swph", base.bank, base
    yield "focus", focus.bank, focus
    yield "mixed", rotated.bank, rotated
    yield "both", both.bank, both
    yield "adaptive", both.bank, both
    clipped = np.minimum(mixed.evidence, 5).mean(axis=0)
    yield "mixed_clipped", int(np.argmax(clipped)), None


def evaluate(trial, method, bank, decision, seed, scenario):
    patch, accepted, drift = propose(
        trial,
        bank,
        seed,
        protect=method != "unprotected",
        rank={"edit4": 4, "adaptive": None, "mixed_clipped": None}.get(method, 1),
    )
    final = patch.apply(trial.damaged) if accepted else trial.damaged
    # All other banks are exactly unchanged. Score the union to charge wrong edits.
    affected = {bank}
    if trial.fault is not None:
        affected.add(trial.fault)

    def loss(weights):
        return sum(
            mse(trial.test @ weights[i], trial.test @ trial.clean[i])
            for i in sorted(affected)
        )

    before, after = loss(trial.damaged), loss(final)
    retention = np.max(np.abs(trial.retention @ (final[bank] - trial.damaged[bank])))
    return dict(
        scenario=scenario,
        seed=seed,
        method=method,
        fault=trial.fault,
        bank=bank,
        routed=int(trial.fault in decision.candidates) if decision and before else None,
        rank=patch.left.shape[1],
        cells=len(decision.candidates) if decision else 0,
        spikes=decision.spikes if decision else 0,
        hit=int(bank == trial.fault) if before else None,
        accepted=int(accepted),
        before=before,
        after=after,
        recovery=1 - after / before if before else None,
        guard_drift=drift,
        test_drift=float(retention),
        changed=int(np.count_nonzero(final[bank] != trial.damaged[bank])),
    ), patch


def summarize(rows):
    results = {}
    for scenario in RANK:
        selected = [r for r in rows if r["scenario"] == scenario]
        reference = [r for r in selected if r["method"] == "swph"]
        results[scenario] = {}
        for name in sorted({r["method"] for r in selected}):
            group = [r for r in selected if r["method"] == name]
            metrics = {}
            for key in (
                "routed",
                "hit",
                "accepted",
                "before",
                "after",
                "recovery",
                "rank",
                "spikes",
                "changed",
            ):
                values = [r[key] for r in group if r[key] is not None]
                if values:
                    metrics[key] = float(np.mean(values))
            for key in ("guard_drift", "test_drift"):
                metrics["max_" + key] = max(r[key] for r in group)
            if "recovery" in metrics:
                delta = np.array(
                    [
                        a["recovery"] - b["recovery"]
                        for a, b in zip(reference, group, strict=True)
                    ]
                )
                samples = np.random.default_rng(42).choice(
                    delta, size=(5000, len(delta))
                )
                metrics["swph_minus_method_95ci"] = np.quantile(
                    samples.mean(axis=1), [0.025, 0.975]
                ).tolist()
            results[scenario][name] = metrics
    return results


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, seeds, first_test=FIRST_TEST, followup=False):
    if first_test < TRAIN:
        raise ValueError("training and evaluation seeds must be disjoint")
    if seeds < 1:
        raise ValueError("seeds must be positive")
    out.mkdir(parents=True, exist_ok=True)
    controller, log = train()
    write_csv(out / "training.csv", log)
    rows = []
    example = None
    for seed in range(first_test, first_test + seeds):
        for scenario in RANK:
            trial = make_trial(seed, scenario)
            if followup:
                mixed = make_trial(seed, scenario, mixed=True)
                choices = followup_selections(trial, controller, mixed)
            else:
                choices = selections(trial, controller, seed)
            for method, bank, decision in choices:
                row, patch = evaluate(trial, method, bank, decision, seed, scenario)
                rows.append(row)
                if (
                    scenario == "bursts"
                    and method == "swph"
                    and row["accepted"]
                    and example is None
                ):
                    example = dict(seed=seed, scenario=scenario, bank=bank)
                    patch.save(out / "example.npz")
    write_csv(out / "trials.csv", rows)
    report = dict(
        followup=followup,
        python=platform.python_version(),
        numpy=np.__version__,
        first_test=first_test,
        seeds=seeds,
        train=TRAIN,
        weights=controller.weights.tolist(),
        example=example,
        xor=delayed_xor(),
        results=summarize(rows),
    )
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--first-test", type=int)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    if args.first_test is None:
        args.first_test = 3000 if args.followup else FIRST_TEST
    if args.out is None:
        args.out = Path("runs/followup" if args.followup else "runs/main")
    report = run(args.out, args.seeds, args.first_test, args.followup)
    print("Delayed XOR", report["xor"], "Synapses", report["weights"])
    for scenario, methods in report["results"].items():
        print(scenario, "    hit   accept  recovery")
        for name, m in methods.items():
            hit = f"{m['hit']:.1%}" if "hit" in m else "-"
            recovery = f"{m['recovery']:.1%}" if "recovery" in m else "-"
            print(f"{name:12} {hit:>5} {m['accepted']:6.1%} {recovery:>7}")
