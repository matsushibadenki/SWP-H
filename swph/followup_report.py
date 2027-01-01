"""E26 paired recovery after changing only the first regression decision."""

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .continual_report import digest, rows
from .holdout_report import CYCLE, WINDOWS, stable_length
from .matched_report import DELAYS, OUTAGES, SHARINGS, TRANSITIONS, transport
from .recovery_report import first_three
from .renewal_report import ready_interval
from .resume_report import stable_start

METHODS = ("oldest", "newest", "hold")
CONTRASTS = ((0, 2), (1, 2), (1, 0))
BLOCKS = ("no_candidate", "deadline", "adverse", "no_current_gain", "low_probability")
ADMISSION = (
    "no_selected_banks",
    "restored",
    "all_rejected",
    "some_accepted",
    "all_accepted",
)
HORIZONS = (1, 2, 4, 8)


@dataclass
class Sample:
    seed: int
    cell: tuple[str, ...]
    forked: bool
    metrics: dict[str, np.ndarray]
    diagnostics: dict[str, np.ndarray]


def read_series(reader, seed, cell):
    key = (str(seed), *cell)
    data = np.empty((WINDOWS, 8 + len(METHODS) * 11))
    for t, line in enumerate(data):
        row = next(reader)
        assert tuple(row[:5]) == key and int(row[5]) == t
        line[:] = row[6:]
    return data


def audit(data, sources, seed, cell):
    frozen = data[:, 0]
    older, newer, reference, deliveries = data[:, 1:5].astype(int).T
    fields = data[:, 8:].reshape(WINDOWS, len(METHODS), 11).transpose(2, 0, 1)
    mse = fields[0]
    (
        served,
        trained,
        scanned,
        action,
        attempted,
        written,
        saved,
        blocks,
        last,
        credit,
    ) = fields[1:].astype(int)
    assert np.array_equal(data[:, 5:8], sources)
    assert np.array_equal(deliveries, (sources >= 0).sum(axis=1))
    assert (scanned == 16 * deliveries[:, None]).all()
    assert np.isfinite(mse).all() and (mse >= 0).all()
    assert np.isin(served, (0, 1)).all()
    assert np.all(np.where(served, mse, frozen[:, None]) == mse)
    assert np.isin(action, (0, 1, 3)).all() and np.isin(saved, (0, 1)).all()
    assert ((0 <= written) & (written <= attempted) & (attempted <= 64)).all()
    assert np.all((action == 3) == (attempted > 0))
    assert not np.any((action + saved) * (trained < 0))
    assert (
        ((trained[:, :, None] == sources[:, None, :]).any(axis=2)) | (trained == -1)
    ).all()
    assert np.isin(blocks, range(32)).all()
    assert np.array_equal(blocks & 1 != 0, last == -1)
    assert np.array_equal(
        blocks & 2 != 0, (last >= 0) & (np.arange(WINDOWS)[:, None] + 1 - last > 7)
    )
    assert not ((blocks & 8 != 0) & (blocks & 16 != 0)).any()
    assert np.isin(reference, (0, 1)).all()
    fork = older >= 0
    assert np.array_equal(fork, newer >= 0)
    assert (older[fork] <= newer[fork]).all()
    assert np.array_equal(newer[fork], sources[fork].max(axis=1))
    assert np.array_equal(
        trained[fork, :2], np.stack((older[fork], newer[fork]), axis=1)
    )
    assert (trained[fork, 2] == -1).all()
    assert (served[fork] == served[fork, :1]).all()
    assert (mse[fork] == mse[fork, :1]).all()
    if cell[1] == "Fixed3":
        assert (deliveries <= 1).all() and (older == newer).all()
        assert (fields[:, :, 0] == fields[:, :, 1]).all()
    else:
        assert (older[fork] < newer[fork]).all()
    positions = fork.reshape(-1, CYCLE).sum(axis=1)
    assert (positions <= 1).all()
    for cycle, present in enumerate(positions):
        cycle_start = cycle * CYCLE
        end = cycle_start + CYCLE
        start = cycle_start + stable_start(seed, cycle)
        stop = start + stable_length(seed, cycle)
        if present:
            t = cycle_start + np.argmax(fork[cycle_start:end])
            assert start <= t < stop - 1
            if cell[1] == "Fixed3":
                assert start <= older[t] == newer[t]
                assert not np.any(trained[start:t, 0] >= start)
            else:
                assert older[t] < start <= newer[t]
            assert (reference[t:end] == reference[t]).all()
        else:
            t = end
        assert (reference[cycle_start:t] == 0).all()
        assert (fields[:, cycle_start:t] == fields[:, cycle_start:t, :1]).all()
    previous_credit = np.vstack((np.zeros(len(METHODS), dtype=int), credit[:-1]))
    previous_last = np.vstack((np.full(len(METHODS), -1), last[:-1]))
    next_blocks = blocks[:-1].copy()
    # At a cycle boundary all branches start from the uninterrupted reference.
    for t in range(CYCLE, WINDOWS, CYCLE):
        j = reference[t - 1]
        previous_credit[t] = credit[t - 1, j]
        previous_last[t] = last[t - 1, j]
        next_blocks[t - 1] = blocks[t - 1, j]
    charged = (trained >= 0).astype(int)
    charged[fork, 2] = 1
    assert np.array_equal(
        credit, np.minimum(previous_credit + 3 * deliveries[:, None], 8) - 4 * charged
    )
    assert ((0 <= credit) & (credit <= 8)).all() and (
        credit[fork] == credit[fork, :1]
    ).all()
    assert np.array_equal(last, np.where(trained >= 0, trained, previous_last))
    assert np.array_equal(served[1:] != 0, next_blocks == 0)
    kib = written / 8 + 16 * ((action == 1).astype(int) + saved)
    return (
        fork,
        mse,
        served,
        trained,
        action,
        attempted,
        written,
        blocks,
        last,
        kib,
        charged,
    )


def worst16(mse):
    return sliding_window_view(mse, 16, axis=0).mean(axis=-1).max(axis=0)


def diagnose(t, end, mse, served, trained, action, attempted, written, blocks, last):
    acts, counts, writes = action[t, :2], attempted[t, :2], written[t, :2]
    admissions = np.stack(
        (
            acts == 0,
            acts == 1,
            (counts > 0) & (writes == 0),
            (writes > 0) & (writes < counts),
            (counts > 0) & (writes == counts),
        ),
        axis=1,
    )
    assert (admissions.sum(axis=1) == 1).all()
    result = {
        "initial_admission": admissions,
        "initial_accepted_banks": writes,
        "initial_attempted_banks": counts,
        "initial_forecast_ever_served": (
            served[t + 1 : end] & (last[t : end - 1] == trained[t]) & (trained[t] >= 0)
        ).any(axis=0),
    }
    for h in HORIZONS:
        if t + h >= end:
            continue
        flags = blocks[t + h - 1]
        reasons = flags[:, None] & (1 << np.arange(len(BLOCKS))) != 0
        original = (trained[t] >= 0) & (last[t + h - 1] == trained[t])
        result.update(
            {
                f"h{h}_blocks": reasons,
                f"h{h}_initial_blocks": reasons * original[:, None],
                f"h{h}_retained_initial_forecast": original,
                f"h{h}_served": served[t + h],
                f"h{h}_served_initial_forecast": served[t + h] * original,
                f"h{h}_mse": mse[t + h],
            }
        )
        if h == 1:
            result["initial_admission_by_next_block"] = (
                admissions[:, :, None] & reasons[:2, None, :]
            )
    return result


def samples(data, sources, seed, cell):
    fork, mse, on, trained, action, attempted, written, blocks, last, kib, charged = (
        audit(data, sources, seed, cell)
    )
    offset, length = OUTAGES[cell[0]]
    series = Sample(
        seed,
        cell,
        bool(fork.any()),
        {
            "worst16_series": worst16(mse),
            "written_kib_series": kib.sum(axis=0),
            "training_slots_series": (trained >= 0).sum(axis=0),
            "budget_series": 4 * charged.sum(axis=0),
        },
        {},
    )
    spells = []
    comparable = []
    for cycle in range(WINDOWS // CYCLE):
        start = cycle * CYCLE + stable_start(seed, cycle)
        end = start + stable_length(seed, cycle)
        cycle_end = (cycle + 1) * CYCLE
        arrivals = np.nonzero((sources >= start + offset + length) & (sources < end))[0]
        triggers = np.flatnonzero(fork[start:end]) + start
        t = int(triggers[0]) if len(triggers) else None
        sets = [(spells, start, {})]
        if t is not None:
            diagnostics = diagnose(
                t, cycle_end, mse, on, trained, action, attempted, written, blocks, last
            )
            sets.append((comparable, t + 1, diagnostics))
        for output, floor, diagnostics in sets:
            write_metric = (
                "written_kib_from_fork" if diagnostics else "written_kib_stable"
            )
            scores = {
                "worst16_stable": worst16(mse[start:end]),
                # A fork's initial writes count even though its output first
                # becomes observable in the next window.
                write_metric: kib[(t if diagnostics else start) : end].sum(axis=0),
            }
            if end - start == 16:
                hits = np.zeros(len(METHODS))
                if len(arrivals):
                    origin = max(int(arrivals[0]) + 1, floor)
                    if origin <= end - 3:
                        for j in range(len(METHODS)):
                            hits[j] = first_three(mse[origin:end, j] <= 0.003)[1]
                scores["short_recovery_rate"] = hits
            if len(arrivals) >= 3:
                origin = max(int(arrivals[2]) + 1, floor)
                if origin <= end - 3:
                    wait, hit = np.array(
                        [
                            first_three(mse[origin:end, j] <= 0.003)
                            for j in range(len(METHODS))
                        ]
                    ).T
                    scores["ready_wait"] = wait
                    scores["ready_recovery_rate"] = hit
            output.append(Sample(seed, cell, t is not None, scores, diagnostics))
    return series, spells, comparable


def summarize(samples, seeds, draws):
    metrics = {}
    for metric in sorted({key for sample in samples for key in sample.metrics}):
        observed = [sample for sample in samples if metric in sample.metrics]
        index = np.array([sample.seed - seeds.start for sample in observed])
        values = np.stack([sample.metrics[metric] for sample in observed])
        count = np.bincount(index, minlength=len(seeds))
        score = {"n": len(index), "mean": dict(zip(METHODS, values.mean(axis=0)))}
        if metric.endswith("recovery_rate"):
            score["recovered"] = dict(
                zip(METHODS, values.sum(axis=0).astype(int).tolist())
            )
        score["paired_difference_95"] = {
            f"{METHODS[i]}-{METHODS[j]}": ready_interval(
                np.bincount(
                    index, weights=values[:, i] - values[:, j], minlength=len(seeds)
                ),
                count,
                draws,
            )
            for i, j in CONTRASTS
        }
        metrics[metric] = score
    diagnostics = {}
    for name in sorted({key for sample in samples for key in sample.diagnostics}):
        values = np.stack(
            [
                sample.diagnostics[name]
                for sample in samples
                if name in sample.diagnostics
            ]
        )
        diagnostics[name] = {
            "n": len(values),
            "values": (
                values.mean(axis=0) if name.endswith("_mse") else values.sum(axis=0)
            ).tolist(),
        }
    return {
        "n": len(samples),
        "with_fork": sum(sample.forked for sample in samples),
        "metrics": metrics,
        "diagnostics": diagnostics,
    }


def report(folder, seeds):
    stream = rows(folder, "steps")
    series, spells, comparable = [], [], []
    for cell in product(OUTAGES, DELAYS, SHARINGS, TRANSITIONS):
        for seed in seeds:
            batch, all_spells, forked = samples(
                read_series(stream, seed, cell), transport(seed, *cell[:2]), seed, cell
            )
            series.append(batch)
            spells.extend(all_spells)
            comparable.extend(forked)
    assert next(stream, None) is None
    draws = np.random.default_rng(26).integers(len(seeds), size=(5000, len(seeds)))
    groups = {}
    for delay, transition in product(DELAYS, TRANSITIONS):
        key = f"{delay}_{transition}"

        def subset(records):
            return [
                s for s in records if s.cell[1] == delay and s.cell[3] == transition
            ]

        full = subset(spells)
        forks = subset(comparable)
        groups[key] = {
            "series": summarize(subset(series), seeds, draws),
            "spells": summarize(full, seeds, draws),
            "forks": summarize(forks, seeds, draws),
            "series_with_outages": summarize(
                [s for s in subset(series) if s.cell[0] != "None"], seeds, draws
            ),
            "forks_by_outage": {
                outage: summarize(
                    [s for s in forks if s.cell[0] == outage], seeds, draws
                )
                for outage in OUTAGES
            },
            "forks_by_sharing": {
                sharing: summarize(
                    [s for s in forks if s.cell[2] == sharing], seeds, draws
                )
                for sharing in SHARINGS
            },
            "forks_by_newest_initial_action": {
                label: summarize(
                    [s for s in forks if s.diagnostics["initial_admission"][1, i]],
                    seeds,
                    draws,
                )
                for i, label in enumerate(ADMISSION)
            },
        }
    return {
        "branches": METHODS,
        "block_columns": BLOCKS,
        "admission_columns": ADMISSION,
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--metal", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.metal and digest(args.cpu, "steps") != digest(args.metal, "steps"):
        raise ValueError("CPU and Metal replay histories differ")
    seeds = range(47000, 47008) if args.pilot else range(48000, 48032)
    summary = report(args.cpu, seeds)
    (args.cpu / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for key, group in summary["groups"].items():
        print(key, group["forks"]["n"], group["forks"]["metrics"].get("ready_wait"))


if __name__ == "__main__":
    main()
