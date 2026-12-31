import json
import unittest
from pathlib import Path

from swph.adaptive_report import load, summarize

E8 = Path(__file__).resolve().parents[1] / "docs/results/adaptive"


class AdaptiveTests(unittest.TestCase):
    def test_stored_summary_and_revision_history(self):
        report = summarize(E8)
        self.assertEqual(report, json.loads((E8 / "summary.json").read_text()))
        for case in report.values():
            self.assertEqual(case["methods"]["Frozen"]["recovery"], 0)
            self.assertEqual(case["methods"]["Frozen"]["commits"], 0)

    def test_metal_parity(self):
        rows = load(E8, "parity")
        self.assertEqual([int(r["windows"]) for r in rows], [1, 8, 64, 512])
        for row in rows:
            self.assertEqual(int(row["predictions"]), int(row["windows"]) * 16 * 64)
            self.assertLessEqual(float(row["max_abs_error"]), 1e-5)
