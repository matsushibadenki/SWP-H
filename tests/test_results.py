"""Check that published aggregates and the seeded experiments agree."""

import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from swph.controller import Controller
from swph.experiment import evaluate, followup_selections, selections
from swph.model import make_trial

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"


class ReportTests(unittest.TestCase):
    def test_summary_and_splits(self):
        previous = set()
        for name in ("main", "followup"):
            folder = RESULTS / name
            report = json.loads((folder / "summary.json").read_text())
            start = report["first_test"]
            seeds = set(range(start, start + report["seeds"]))
            self.assertTrue(seeds.isdisjoint(previous))
            self.assertGreaterEqual(start, report["train"])
            previous.update(seeds)
            groups = defaultdict(list)
            with (folder / "trials.csv").open() as f:
                for row in csv.DictReader(f):
                    groups[row["scenario"], row["method"]].append(row)
                    if row["accepted"] == "0":
                        self.assertEqual(row["before"], row["after"])
                        self.assertEqual(row["changed"], "0")
                    else:
                        self.assertLessEqual(float(row["guard_drift"]), 1e-9)
            for scenario, methods in report["results"].items():
                for method, metrics in methods.items():
                    rows = groups.pop((scenario, method))
                    self.assertEqual([int(r["seed"]) for r in rows], sorted(seeds))
                    for column in [
                        "accepted",
                        "before",
                        "after",
                        "recovery",
                        "hit",
                        "routed",
                        "spikes",
                        "rank",
                        "changed",
                    ]:
                        values = [float(r[column]) for r in rows if r[column]]
                        if values:
                            self.assertAlmostEqual(metrics[column], np.mean(values))
                        else:
                            self.assertNotIn(column, metrics)
                    for column in ["guard_drift", "test_drift"]:
                        self.assertEqual(
                            metrics["max_" + column],
                            max(float(r[column]) for r in rows),
                        )
            self.assertFalse(groups)

    def test_replay_first_burst_case(self):
        for name in ("main", "followup"):
            folder = RESULTS / name
            report = json.loads((folder / "summary.json").read_text())
            seed = report["first_test"]
            controller = Controller()
            controller.weights[:] = report["weights"]
            t = make_trial(seed, "bursts")
            if report["followup"]:
                choices = followup_selections(
                    t, controller, make_trial(seed, "bursts", mixed=True)
                )
            else:
                choices = selections(t, controller, seed)
            with (folder / "trials.csv").open() as f:
                recorded = {
                    r["method"]: r
                    for r in csv.DictReader(f)
                    if r["scenario"] == "bursts" and int(r["seed"]) == seed
                }
            for method, bank, decision in choices:
                row, _ = evaluate(t, method, bank, decision, seed, "bursts")
                expected = recorded.pop(method)
                self.assertEqual(bank, int(expected["bank"]))
                self.assertAlmostEqual(
                    row["recovery"], float(expected["recovery"]), places=8
                )
            self.assertFalse(recorded)
