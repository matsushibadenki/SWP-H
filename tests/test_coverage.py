import json
import unittest
from pathlib import Path

from swph.coverage_report import summarize


class CoverageTests(unittest.TestCase):
    def test_archived_budget_and_coverage(self):
        folder = Path(__file__).resolve().parents[1] / "docs/results/coverage"
        report = summarize(folder, folder / "metal_timing.csv")
        self.assertEqual(report, json.loads((folder / "summary.json").read_text()))
        blind = report["SparseBlind"]["methods"]
        self.assertEqual(blind["Fixed"]["detection"]["overlap"], 0)
        self.assertEqual(blind["Rotate"]["detection"]["overlap"], 128)
        self.assertEqual(blind["Full4"]["detection"]["overlap"], 128)
        self.assertEqual(
            report["SparseShared"]["methods"]["Rotate"]["detection"]["hits"], 0
        )
