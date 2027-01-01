import json
import unittest
from pathlib import Path

from swph.async_study import study
from swph.renewal_report import summarize

RESULTS = Path(__file__).resolve().parents[1] / "docs/results"


class RenewalTests(unittest.TestCase):
    def test_archived_renewal_timing_and_false_approvals(self):
        root = RESULTS / "renewal"
        report = summarize(root, root / "metal_timing.csv")
        self.assertEqual(report, json.loads((root / "summary.json").read_text()))
        all_conditions = report["pooled"]["all"]["methods"]
        self.assertEqual(all_conditions["Verify"]["renewed_outputs"], 0)
        self.assertLessEqual(
            all_conditions["Renew"]["bad_renewed_outputs"],
            all_conditions["Renew"]["renewed_outputs"],
        )

    def test_causal_scheduling_matches_synchronous_spikes(self):
        result = study()
        self.assertEqual(result, json.loads((RESULTS / "async-study.json").read_text()))
        self.assertEqual(result["dense-1-staggered"]["relative"], 1)
        self.assertLess(result["ring-4-staggered"]["relative"], 1)
