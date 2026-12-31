import json
import unittest
from pathlib import Path

from swph.expiry_report import summarize


class ExpiryTests(unittest.TestCase):
    def test_reproduces_factorial_results_and_budgets(self):
        path = Path(__file__).resolve().parents[1] / "docs/results/expiry"
        result = summarize(path, path / "metal_timing.csv")
        self.assertEqual(result, json.loads((path / "summary.json").read_text()))
        for length in (12, 20, 32):
            no_gap = result["cells"][f"{length}-None"]
            self.assertEqual(no_gap["Suspicious"]["probes"], 0)
            self.assertEqual(no_gap["Both"]["worst16"], no_gap["Suspicious"]["worst16"])
        self.assertTrue(
            all(row["recovery"] == 0 for row in result["cells"]["12-Start"].values())
        )
