import json
import unittest
from pathlib import Path

from swph.lifetime_report import SEEDS, STREAMS, summarize

E11 = Path(__file__).resolve().parents[1] / "docs/results/lifetime"


class LifetimeTests(unittest.TestCase):
    def test_saved_forecasts_recovery_and_matched_inputs(self):
        report = summarize(E11, E11 / "metal_timing.csv")
        self.assertEqual(report, json.loads((E11 / "summary.json").read_text()))
        streams = report["streams"]
        self.assertEqual(sum(s["calibration"]["n"] for s in streams.values()), 82524)
        for name in STREAMS:
            v = streams[name]
            self.assertLessEqual(v["calibration"]["updates"], v["calibration"]["n"])
            self.assertEqual(
                v["methods"]["Frozen"]["mse"],
                streams["Fast" if name.startswith("Fast") else "Mixed"]["methods"][
                    "Frozen"
                ]["mse"],
            )
            if not name.startswith("Fast"):
                self.assertEqual(
                    v["methods"]["Predict"]["recovery"]["n"], 4 * len(SEEDS)
                )
                self.assertLessEqual(v["resume"]["resumed"], v["resume"]["n"])
            if name in ("Fast", "Mixed", "FastLag", "MixedLag"):
                self.assertEqual(
                    v["methods"]["Predict"]["mse"], v["methods"]["NoExpiry"]["mse"]
                )
