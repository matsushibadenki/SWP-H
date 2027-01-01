"""E25 forecasts after choosing different observations from the same state."""

import argparse
import json
from pathlib import Path

import numpy as np

from .continual_report import digest, rows
from .holdout_report import CYCLE, WINDOWS, stable_length
from .matched_report import RETENTION, summarize
from .renewal_report import ready_interval
from .resume_report import stable_start

STUDY = RETENTION._replace(
    seeds=range(46000, 46032),
    methods=(*RETENTION.methods, "Horizon"),
    contrasts=(*RETENTION.contrasts, (5, 0), (5, 2), (5, 3), (5, 4)),
    bootstrap_seed=25,
)
HORIZONS = (1, 2, 4)
MARGIN = 0.0001


class ForkAudit:
    def __init__(self, folder, seeds):
        self.reader = rows(folder, "forks")
        self.seeds = seeds
        self.events = []

    def __call__(self, cell, fields, sources, frozen):
        # The observational history used to fork is the live Retain policy.
        mse, on, chosen = fields[:3, 3]
        oldest, signals, _, candidate, older_horizon = fields[7:, 3].astype(int)
        latest = sources.max(axis=2)
        choices = oldest[:, : WINDOWS - HORIZONS[-1]] >= 0
        for i, t in zip(*np.nonzero(choices)):
            seed = self.seeds[i]
            s, outage, delay, sharing, transition, *values = next(self.reader)
            assert (int(s), outage, delay, sharing, transition) == (seed, *cell)
            time, old, new, picked, signal, live, room = map(int, values[:7])
            assert (time, old, new, picked, signal, live, room) == (
                t,
                oldest[i, t],
                latest[i, t],
                chosen[i, t],
                signals[i, t],
                candidate[i, t],
                older_horizon[i, t],
            )
            assert old < new <= t and picked in (old, new)
            scores = np.asarray(values[7:], dtype=float).reshape(len(HORIZONS), 3, 2)
            assert np.isfinite(scores).all() and (scores[:, :, 0] >= 0).all()
            loss = scores[:, :, 0]
            enabled = scores[:, :, 1]
            assert np.isin(enabled, (0, 1)).all()
            actual = int(picked == new)
            assert (
                loss[0, actual] == mse[i, t + 1] and enabled[0, actual] == on[i, t + 1]
            )
            fallback = frozen[i, t + np.asarray(HORIZONS)][:, None]
            assert (np.where(enabled, loss, fallback) == loss).all()
            assert not np.any(np.diff(enabled, axis=0) > 0)
            cycle = new // CYCLE
            onset = cycle * CYCLE + stable_start(seed, cycle)
            end = onset + stable_length(seed, cycle)
            if old < onset - 8 or new >= end:
                truth = "background"
            elif transition == "Step" and old < onset <= new:
                truth = "step"
            else:
                truth = "same_environment"
            self.events.append(
                (
                    i,
                    outage,
                    sharing,
                    truth,
                    new - old,
                    signal,
                    live,
                    room,
                    actual,
                    t + 4 - old > 7 and t + 4 - new <= 7,
                    loss,
                    enabled,
                )
            )

    def result(self):
        assert next(self.reader, None) is None
        (
            i,
            outage,
            sharing,
            truth,
            age_gap,
            signals,
            live,
            room,
            actual,
            extends,
            loss,
            enabled,
        ) = (np.asarray(column) for column in zip(*self.events))
        votes = np.isin(signals, (3, 5, 6, 7))
        assert np.array_equal(actual, votes & ((signals != 3) | (live == 0)))
        policies = {
            "Oldest": np.zeros_like(actual),
            "Newest": np.ones_like(actual),
            "Common": votes.astype(int),
            "Retain": actual,
            "Guard": (votes & ((signals != 3) | ((live == 0) & (room == 0)))).astype(
                int
            ),
            "Horizon": (extends | (votes & (signals & 4 != 0))).astype(int),
        }
        groups = {
            "all": np.ones(len(i), dtype=bool),
            "with_outages": outage != "None",
            "no_outage": outage == "None",
            "onset_outage": np.char.startswith(outage, "Onset"),
            "middle_outage": np.char.startswith(outage, "Middle"),
            "Independent": sharing == "Independent",
            "Shared": sharing == "Shared",
            "step": truth == "step",
            "same_environment": truth == "same_environment",
            "background": truth == "background",
            "age_gap_1": age_gap == 1,
            "age_gap_at_least_2": age_gap >= 2,
            "candidate_usable": live != 0,
            "candidate_unusable": live == 0,
            "switched_by_match": (signals & 4 != 0) & (actual != 0),
            "timing_only": signals == 3,
            "timing_only_with_live_candidate": (signals == 3) & (live != 0),
            "timing_only_with_older_horizon": (signals == 3)
            & (live == 0)
            & (room != 0),
            "extends_four_window_deadline": extends,
        }
        n = len(self.seeds)
        draws = np.random.default_rng(STUDY.bootstrap_seed).integers(n, size=(5000, n))
        results = {}
        for name, mask in groups.items():
            if not mask.any():
                continue
            count = np.bincount(i[mask], minlength=n)
            sample = loss[mask]
            horizons = {f"h{h}": sample[:, j] for j, h in enumerate(HORIZONS)}
            horizons["mean_horizons"] = sample.mean(axis=1)
            results[name] = {
                "choices": int(mask.sum()),
                "seeds": int((count > 0).sum()),
                "horizons": {
                    label: evaluate(
                        losses,
                        i[mask],
                        count,
                        draws,
                        {name: choices[mask] for name, choices in policies.items()},
                    )
                    for label, losses in horizons.items()
                },
                "serving": {
                    f"h{h}": enabled[mask, j].sum(axis=0).astype(int).tolist()
                    for j, h in enumerate(HORIZONS)
                },
                "deployment_pairs": {
                    f"h{h}": deployment_pairs(sample[:, j], enabled[mask, j])
                    for j, h in enumerate(HORIZONS)
                },
            }
        return results


def deployment_pairs(loss, enabled):
    old, new = enabled[:, :2].astype(bool).T
    difference = loss[:, 1] - loss[:, 0]
    states = {
        "neither": ~(old | new),
        "oldest_only": old & ~new,
        "newest_only": new & ~old,
        "both": old & new,
    }
    return {
        label: dict(
            choices=int(state.sum()),
            contribution_to_mean=difference[state].sum() / len(difference),
        )
        for label, state in states.items()
    }


def evaluate(loss, seeds, count, draws, policies):
    old, new, hold = loss.T
    difference = new - old
    totals = np.bincount(seeds, weights=difference, minlength=len(count))
    oracle = np.minimum(old, new)
    selected = {}
    for name, newest in policies.items():
        prediction_error = np.where(newest, new, old)
        selected[name] = dict(
            newest=int(newest.sum()),
            mse=prediction_error.mean(),
            excess_over_better_input=(prediction_error - oracle).mean(),
            worse_input=int((prediction_error - oracle > MARGIN).sum()),
            improved_over_hold=int((hold - prediction_error > MARGIN).sum()),
            worse_than_hold=int((prediction_error - hold > MARGIN).sum()),
        )
    return dict(
        mse=loss.mean(axis=0).tolist(),
        newest_minus_oldest=ready_interval(totals, count, draws),
        oldest_better=int((difference > MARGIN).sum()),
        newest_better=int((difference < -MARGIN).sum()),
        within_margin=int((np.abs(difference) <= MARGIN).sum()),
        either_update_improves=int((hold - oracle > MARGIN).sum()),
        both_updates_worse=int((oracle - hold > MARGIN).sum()),
        choices=selected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    metal = args.cpu / "metal_timing.csv"
    if args.metal:
        for name in ("steps", "forks"):
            if digest(args.cpu, name) != digest(args.metal, name):
                raise ValueError(f"CPU and Metal {name} histories differ")
        metal = args.metal / "timing.csv"
        print("CPU and Metal live and fork histories match")
    study = STUDY._replace(seeds=range(45000, 45008)) if args.pilot else STUDY
    audit = ForkAudit(args.cpu, study.seeds)
    report = summarize(args.cpu, metal if metal.exists() else None, study, True, audit)
    report["forks"] = audit.result()
    (args.cpu / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for group in ("all", "with_outages", "step", "timing_only_with_live_candidate"):
        scores = report["forks"].get(group)
        if scores:
            print(
                group,
                scores["choices"],
                scores["horizons"]["mean_horizons"]["newest_minus_oldest"],
            )


if __name__ == "__main__":
    main()
