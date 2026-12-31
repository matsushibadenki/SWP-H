import json
import unittest
from pathlib import Path

from swph.holdout_report import summarize


class HoldoutTests(unittest.TestCase):
    def test_archived_paired_budget_and_evidence_clock(self):
        folder = Path(__file__).resolve().parents[1] / "docs/results/holdout"
        report = summarize(folder, folder / "metal_timing.csv")
        self.assertEqual(report, json.loads((folder / "summary.json").read_text()))
        self.assertEqual(
            report["cells"]["12-6"]["methods"]["Baseline"]["ready_spells"], 64
        )
        self.assertEqual(report["with_gaps"]["Baseline"]["ready_spells"], 832)
        for cell in report["cells"].values():
            methods = cell["methods"]
            self.assertEqual(
                methods["Same"]["same_delivery"], methods["Same"]["checks"]
            )
            self.assertEqual(methods["Next"]["same_delivery"], 0)
