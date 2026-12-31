import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from swph.controller import Controller, route
from swph.editor import Patch, compile_patch, mse, propose, validate
from swph.experiment import evaluate, run, selections, summarize
from swph.model import delayed_xor, make_trial, remember
from swph.sara.three_factor_learning import ThreeFactorLearningManager


class TaskTests(unittest.TestCase):
    def test_delayed_logic(self):
        self.assertEqual(delayed_xor(), {"sequences": 64, "selective": 64, "last": 32})
        self.assertEqual(remember([2, 3, 4, 5], [0, 1, 1, 0]), 4)

    def test_fault_geometry_and_paired_inputs(self):
        a = make_trial(14, "single")
        for scenario, rank in [("single", 1), ("rank4", 4), ("blind", 1)]:
            b = make_trial(14, scenario)
            self.assertEqual(a.fault, b.fault)
            np.testing.assert_array_equal(a.test, b.test)
            diff = b.damaged - b.clean
            self.assertEqual(np.count_nonzero(np.any(diff, axis=(1, 2))), 1)
            self.assertEqual(np.linalg.matrix_rank(diff[b.fault]), rank)
            self.assertAlmostEqual(np.linalg.norm(diff), 2.5)
            np.testing.assert_allclose(b.protected.T @ diff[b.fault], 0, atol=1e-12)

    def test_unobserved_fault_indistinguishable_from_healthy(self):
        blind, normal = [make_trial(29, key) for key in ("blind", "healthy")]
        np.testing.assert_array_equal(blind.evidence, normal.evidence)
        self.assertFalse(np.array_equal(blind.damaged, normal.damaged))
        rotated = make_trial(29, "blind", mixed=True)
        rotated_normal = make_trial(29, "healthy", mixed=True)
        np.testing.assert_array_equal(rotated.damaged, blind.damaged)
        np.testing.assert_array_equal(rotated.fit, blind.fit)
        self.assertEqual(rotated.evidence.shape, blind.evidence.shape)
        self.assertFalse(np.array_equal(rotated.evidence, rotated_normal.evidence))

    def test_disjoint_seeds(self):
        with self.assertRaises(ValueError):
            run(Path("."), 1, 127)


class SpikeTests(unittest.TestCase):
    def test_focused_route_rescues_isolated_peak(self):
        e = np.ones((16, 64))
        e[:, :16] = 1.6
        e[:, 24] = 10
        self.assertNotIn(24, route(e))
        self.assertIn(24, route(e, focus=True))

    def test_route_and_contest(self):
        evidence = np.ones((16, 64))
        evidence[:, 39] = 15
        evidence[:, 52] = 2
        banks = route(evidence)
        self.assertEqual(set(banks), set(range(32, 40)) | set(range(48, 56)))
        d = Controller().select(evidence)
        self.assertEqual(d.bank, 39)
        self.assertTrue(d.posts.all())

    def test_signed_delayed_credit_and_expiry(self):
        traces = ThreeFactorLearningManager(lr=1, trace_decay=0.5, max_trace_age=4)
        traces.update_trace(0, 0, 1, 0)
        traces.update_trace(1, 0, -1, 0)
        self.assertEqual(traces.apply_reward(1, time=2), {(0, 0): 0.25, (1, 0): -0.25})
        self.assertEqual(traces.apply_reward(1, time=6), {})

    def test_reward_and_frozen_inference(self):
        for accepted in (True, False):
            c = Controller()
            before = c.weights.copy()
            e = np.zeros((16, 64))
            e[:, 0] = 20
            decision = c.select(e)
            np.testing.assert_array_equal(before, c.weights)
            c.reward(decision, accepted)
            self.assertTrue(
                np.all(c.weights > before if accepted else c.weights < before)
            )
            after = c.weights.copy()
            c.reward(c.select(np.zeros_like(e)), not accepted)
            np.testing.assert_array_equal(after, c.weights)


class EditTests(unittest.TestCase):
    def test_rank_selection_uses_residual_spectrum(self):
        for spectrum, k in [
            ([1, 0.3, 0.1, 0, 0], 1),
            ([2, 1, 0, 0, 0], 2),
            ([1] * 5, 4),
        ]:
            patch = compile_patch(
                0, np.eye(5), np.diag(spectrum), np.empty((5, 0)), rank=None
            )
            self.assertEqual(patch.left.shape, (5, k))
            self.assertEqual(patch.right.shape, (5, k))

    def setUp(self):
        self.t = make_trial(0, "bursts")
        self.bank = self.t.fault

    def test_patch_roundtrip_and_locality(self):
        t, i = self.t, self.bank
        original = t.damaged.copy()
        patch, accepted, drift = propose(t, i, 0)
        self.assertTrue(accepted)
        self.assertLess(drift, 1e-12)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            patch.save(path)
            result = Patch.load(path).apply(t.damaged)
        np.testing.assert_array_equal(result, patch.apply(t.damaged))
        np.testing.assert_array_equal(original, t.damaged)
        mask = np.arange(len(original)) != i
        np.testing.assert_array_equal(result[mask], original[mask])
        change = result[i] - original[i]
        self.assertEqual(np.linalg.matrix_rank(change, tol=1e-10), 1)
        np.testing.assert_allclose(t.retention @ change, 0, atol=1e-12)
        self.assertLess(
            mse(t.test @ result[i], t.test @ t.clean[i]),
            mse(t.test @ original[i], t.test @ t.clean[i]),
        )

    def test_reject_harm_even_when_fit_is_perfect(self):
        a, b = np.zeros((2, 2)), np.eye(2)
        self.assertFalse(validate(a, b, b, b, b)[0])
        self.assertFalse(validate(a, b, b, a, a)[0])
        self.assertTrue(validate(a, b, b, b, a)[0])

    def test_rejected_edit_reverts_to_exact_baseline(self):
        row, _ = evaluate(self.t, "unprotected", self.bank, None, 0, "bursts")
        self.assertEqual(row["accepted"], 0)
        self.assertGreater(row["guard_drift"], 1e-9)
        self.assertEqual(row["changed"], 0)
        self.assertEqual(row["before"], row["after"])

    def test_complete_protection_suppresses_update(self):
        patch = compile_patch(0, np.eye(5), np.eye(5), np.eye(5))
        np.testing.assert_array_equal(patch.left, 0)
        with self.assertRaises(ValueError):
            compile_patch(0, np.eye(5), np.eye(5), np.eye(5), rank=6)

    def test_test_set_and_fault_index_do_not_affect_proposal(self):
        altered = replace(
            self.t, test=self.t.test * 10, retention=self.t.retention * 10, fault=None
        )
        a, b = (list(selections(t, Controller(), 0)) for t in (self.t, altered))
        self.assertEqual(
            [(m, i) for m, i, _ in a if m != "oracle"], [(m, i) for m, i, _ in b]
        )
        p, accept, _ = propose(self.t, self.bank, 0)
        q, again, _ = propose(altered, self.bank, 0)
        self.assertEqual(accept, again)
        np.testing.assert_array_equal(p.left, q.left)

    def test_no_false_commit_and_null_recovery(self):
        trial = make_trial(0, "healthy")
        rows = [
            evaluate(trial, m, i, d, 0, "healthy")[0]
            for m, i, d in selections(trial, Controller(), 0)
        ]
        self.assertTrue(all(r["accepted"] == 0 and r["recovery"] is None for r in rows))
        self.assertNotIn("hit", summarize(rows)["healthy"]["swph"])


if __name__ == "__main__":
    unittest.main()
