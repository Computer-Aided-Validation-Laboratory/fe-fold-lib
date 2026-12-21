"""Tests for CGAL vs msolve root reconciliation and admission."""

import unittest

from fe_fold_lib.comproots import match_root_sets


class ReconcileTests(unittest.TestCase):
    def test_genuine_miss(self):
        ok, matched, reason = match_root_sets([], [])
        self.assertTrue(ok)
        self.assertEqual(matched, [])
        self.assertEqual(reason, "ok")

    def test_reversed_depth_order_matches_and_sorts(self):
        r_near = {"xi": 0.2, "eta": 0.3, "depth_m": 1.0}
        r_far = {"xi": 0.7, "eta": 0.8, "depth_m": 1.5}
        ok, matched, reason = match_root_sets(
            [r_far, r_near], [r_near, r_far]
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")
        self.assertEqual(matched[0][0]["depth_m"], 1.0)
        self.assertEqual(matched[1][0]["depth_m"], 1.5)

    def test_equal_depth_tie_is_unresolved(self):
        r1 = {"xi": 0.2, "eta": 0.3, "depth_m": 1.0}
        r2 = {"xi": 0.7, "eta": 0.8, "depth_m": 1.0}
        ok, _, reason = match_root_sets([r1, r2], [r1, r2])
        self.assertFalse(ok)
        self.assertEqual(reason, "unresolved_depth_tie")

    def test_intentional_backend_disagreement(self):
        r1 = {"xi": 0.2, "eta": 0.3, "depth_m": 1.0}
        r2 = {"xi": 0.25, "eta": 0.3, "depth_m": 1.0}
        ok, _, reason = match_root_sets([r1], [r2])
        self.assertFalse(ok)
        self.assertEqual(reason, "unmatched_parent_coords")


if __name__ == "__main__":
    unittest.main()
