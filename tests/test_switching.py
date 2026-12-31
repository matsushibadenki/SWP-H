import json
import unittest
from pathlib import Path

from swph.switching_report import STREAMS, summarize

E10 = Path(__file__).resolve().parents[1] / "docs/results/switching"


class SwitchingTests(unittest.TestCase):
    def test_archived_run_and_action_budgets(self):
        report = summarize(E10, E10 / "metal_timing.csv")
        self.assertEqual(report, json.loads((E10 / "summary.json").read_text()))
        for stream, methods in report["streams"].items():
            n = 256 - STREAMS[stream]
            switch = methods["Switch"]
            self.assertEqual(sum(switch["actions"].values()), n)
            self.assertTrue(all(v > 0 for v in switch["actions"].values()))
            self.assertEqual(switch["restores"], switch["actions"]["Restore"])
            self.assertEqual(methods["RecallRegression"]["written"], 64 * n)
            self.assertEqual(methods["NoRecall"]["restores"], 0)
            self.assertEqual(methods["Frozen"]["weight_kib"], 0)
            self.assertGreater(switch["metal_us"], 0)
            if not STREAMS[stream]:
                self.assertEqual(switch["mse"], methods["NoRate"]["mse"])
