import csv
import gzip
import json
import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from swph.controller import Controller
from swph.editor import Patch, propose, validate
from swph.model import make_trial, projection
from swph.study import ROOT, Selector, interval, library
from swph.transport import align, sample

RESULTS = ROOT / "docs/results"


class ResearchTests(unittest.TestCase):
    def test_sensor_null_and_resampling(self):
        fixed = make_trial(99, "null", mixed=True)
        other = make_trial(99, "null", rotate=True)
        diff = fixed.damaged[fixed.fault] - fixed.clean[fixed.fault]
        np.testing.assert_allclose(diff @ projection(), 0, atol=1e-12)
        np.testing.assert_array_equal(fixed.damaged, other.damaged)
        self.assertGreater(np.linalg.norm(diff @ projection([99, 72])), 0.01)

    def test_local_edit_matches_full_validation_without_copy(self):
        t = make_trial(621, "rank4", mixed=True)
        for bank in (t.fault, (t.fault + 1) % 64):
            with patch.object(Patch, "apply", side_effect=AssertionError):
                p, accepted, drift = propose(t, bank, 621, rank=None)
            expected = validate(
                t.damaged[bank],
                p.apply(t.damaged)[bank],
                t.validation,
                t.labels(bank, "validation", 621),
                t.guard,
            )
            self.assertEqual((accepted, drift), expected)

    def test_transport_and_negative_control(self):
        _, normal, _, shifted, _ = sample(9456)
        moved = normal.copy()
        for j in (0, 4):
            moved[:, shifted, j : j + 4] = np.roll(
                normal[:, shifted, j : j + 4], 1, axis=-1
            )
        np.testing.assert_array_equal(align(moved, shifted, "both"), normal)
        self.assertFalse(np.array_equal(align(moved, shifted, "wrong"), normal))
        partial = align(moved, shifted, "visible")
        np.testing.assert_array_equal(partial[:, :, :4], normal[:, :, :4])
        np.testing.assert_array_equal(partial[:, :, 4:], moved[:, :, 4:])

    def test_crossed_resampling(self):
        self.assertEqual(interval(np.zeros((5, 200))), [0.0, 0.0])
        self.assertEqual(interval(np.ones((5, 200))), [1.0, 1.0])

    def test_sweep_splits_and_saved_results(self):
        for folder in ("study", "stable"):
            p = RESULTS / folder
            doc = json.loads((p / "summary.json").read_text())
            used = set()
            for h in doc["histories"]:
                seeds = set(range(h["start"], h["start"] + doc["train"] + doc["dev"]))
                self.assertTrue(used.isdisjoint(seeds))
                used.update(seeds)
                self.assertLess(max(seeds), doc["first_test"])
                for m, g in doc["grid"].items():
                    self.assertEqual(len(g), 6)
                    self.assertEqual(h["best"][m], g[np.argmax(h["grid_accepts"][m])])
            groups = defaultdict(list)
            with gzip.open(p / "trials.csv.gz", "rt") as f:
                for r in csv.DictReader(f):
                    groups[r["scenario"], r["method"]].append(r)
            for case, methods in doc["results"].items():
                for method, result in methods.items():
                    rows = groups.pop((case, method))
                    self.assertEqual(
                        [(int(r["seed"]), int(r["history"])) for r in rows],
                        [
                            (doc["first_test"] + n, h)
                            for n in range(doc["test"])
                            for h in range(5)
                        ],
                    )
                    for metric in ("accepted", "hit", "recovery"):
                        if metric in result:
                            self.assertAlmostEqual(
                                result[metric],
                                np.mean([float(r[metric]) for r in rows]),
                            )
                    self.assertLessEqual(max(float(r["drift"]) for r in rows), 1e-9)
            self.assertFalse(groups)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            library()
        except OSError as exc:
            raise unittest.SkipTest(
                "Build the Rust library with cargo build --release"
            ) from exc

    def test_rsnn_matches_python(self):
        rng = np.random.default_rng(789)
        c = Controller()
        for _ in range(16):
            e = rng.exponential(2.0, size=(16, 64))
            c.weights[:] = rng.uniform(0.02, 1, 3)
            for mode in ("recurrent", "independent"):
                cpu = c.select(e, flat=True, recurrent=mode == "recurrent")
                self.assertEqual(cpu.bank, Selector(mode, 1.0, c.weights)(e))

    def test_shape_and_layout(self):
        select = Selector("clipped", 5.0, (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            select(np.zeros((64, 16)))
        e = np.zeros((16, 128), dtype=np.float32)
        e[:, 12] = 1
        self.assertEqual(select(e[:, ::2]), 6)


if __name__ == "__main__":
    unittest.main()
