import json
import unittest
from pathlib import Path

from swph.validation_report import summarize


class ValidationTests(unittest.TestCase):
    def test_equal_budget_and_archived_results(self):
        path = Path(__file__).resolve().parents[1] / "docs/results/validation"
        result = summarize(path, path / "metal_timing.csv")
        self.assertEqual(result, json.loads((path / "summary.json").read_text()))
        short = result["ShortLag"]["methods"]
        self.assertEqual(short["Validation"]["checks"], 0)
        self.assertEqual(short["Validation"]["worst16"], short["Rotate"]["worst16"])
        missing = result["ShortMissing"]["methods"]
        self.assertGreater(missing["Validation"]["checks"], 0)
        self.assertLessEqual(
            missing["Validation"]["passed"], missing["Validation"]["checks"]
        )
