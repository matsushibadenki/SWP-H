import json
import unittest
from pathlib import Path

from swph.recovery_report import summarize

E12 = Path(__file__).resolve().parents[1] / "docs/results/recovery"


class RecoveryTests(unittest.TestCase):
    def test_archived_cpu_and_metal_results(self):
        result = summarize(E12, E12 / "metal_timing.csv")
        self.assertEqual(result, json.loads((E12 / "summary.json").read_text()))
        for stream in ("Fast", "Mixed"):
            methods = result["streams"][stream]["methods"]
            for key in ("mse", "train", "weight_kib"):
                self.assertEqual(methods["Adaptive"][key], methods["Always"][key])
        for stream in ("FastLag", "MixedLag", "Jitter", "Missing", "Severe", "Short"):
            methods = result["streams"][stream]["methods"]
            adaptive = methods["Adaptive"]
            self.assertGreater(adaptive["monitor_only"], 0)
            self.assertEqual(
                adaptive["train"] + adaptive["monitor_only"], methods["Always"]["train"]
            )
