import json
import unittest
from pathlib import Path

from swph.continual_report import summarize

E9 = Path(__file__).resolve().parents[1] / "docs/results/continual"


class ContinualTests(unittest.TestCase):
    def test_causal_trace_and_saved_results(self):
        report = summarize(E9)
        self.assertEqual(report, json.loads((E9 / "summary.json").read_text()))
        for stream in report.values():
            methods = stream["methods"]
            for m in ("Frozen", "NoMemory", "Regression"):
                self.assertEqual(methods[m]["final_active"], methods[m]["final_recall"])
            self.assertEqual(
                methods["Frozen"]["initial_recall"], methods["Frozen"]["final_recall"]
            )
            audit = stream["audit"]
            self.assertLessEqual(audit["chosen_gain"], audit["best_of_four_gain"])
        self.assertEqual(sum(r["audit"]["decisions"] for r in report.values()), 48864)
