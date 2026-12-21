"""Tests for world-space admissibility and A0 midside displacement screen."""

import math
import unittest

import numpy as np

from fe_fold_lib.basis import NODES
from fe_fold_lib.world_validity import (
    check_a0_midside_screen,
    check_world_validity,
)


def _rect_quad(element, length, height):
    corners = np.array([
        [0.0, 0.0, 1.0],
        [length, 0.0, 1.0],
        [length, height, 1.0],
        [0.0, height, 1.0],
    ])
    mids = 0.5 * (corners + np.roll(corners, -1, axis=0))
    nodes = np.vstack((corners, mids))
    if element == "quad9":
        nodes = np.vstack((nodes, corners.mean(axis=0)))
    return nodes


class WorldValidityTests(unittest.TestCase):
    def test_regular_flat_elements(self):
        for el in ("tri3", "quad4", "tri6", "quad8", "quad9"):
            uv = NODES[el]
            nodes = np.column_stack((uv[:, 0], uv[:, 1], np.ones(len(uv))))
            res = check_world_validity(el, nodes)
            self.assertEqual(res["status"], "regular_embedded")
            self.assertTrue(res["rank_proven"])
            scr = check_a0_midside_screen(el, nodes, version="v2")
            self.assertTrue(scr["passed"])

    def test_rank_deficient_coincident_nodes(self):
        nodes = _rect_quad("quad8", 1.0, 1.0)
        nodes[1] = nodes[0]
        res = check_world_validity("quad8", nodes)
        self.assertEqual(res["status"], "rank_deficient")

    def test_32_to_1_rectangle_a0_caps(self):
        # 32:1 rectangle: L=32, h=1, q=1/32.
        # Long-edge caps: t=20%, inward=0.625%, outward=0.78125%, n=0.3125%
        base = _rect_quad("quad8", 32.0, 1.0)

        # Just inside inward cap (0.625% of 32 = 0.20)
        ok_in = base.copy()
        ok_in[4, 1] += 0.1999
        self.assertTrue(check_a0_midside_screen("quad8", ok_in, "v2")["passed"])

        # Just outside inward cap
        bad_in = base.copy()
        bad_in[4, 1] += 0.201
        scr_in = check_a0_midside_screen("quad8", bad_in, "v2")
        self.assertFalse(scr_in["passed"])
        self.assertEqual(scr_in["reason"], "radial_inward")

        # Just inside outward cap (0.78125% of 32 = 0.25)
        ok_out = base.copy()
        ok_out[4, 1] -= 0.2499
        self.assertTrue(check_a0_midside_screen("quad8", ok_out, "v2")["passed"])

        # Just outside outward cap
        bad_out = base.copy()
        bad_out[4, 1] -= 0.251
        scr_out = check_a0_midside_screen("quad8", bad_out, "v2")
        self.assertFalse(scr_out["passed"])
        self.assertEqual(scr_out["reason"], "radial_outward")

        # Just outside normal cap (0.3125% of 32 = 0.10)
        bad_n = base.copy()
        bad_n[4, 2] += 0.101
        scr_n = check_a0_midside_screen("quad8", bad_n, "v2")
        self.assertFalse(scr_n["passed"])
        self.assertEqual(scr_n["reason"], "normal")

        # Just outside tangential cap (20% of 32 = 6.4)
        bad_t = base.copy()
        bad_t[4, 0] += 6.41
        scr_t = check_a0_midside_screen("quad8", bad_t, "v2")
        self.assertFalse(scr_t["passed"])
        self.assertEqual(scr_t["reason"], "tangential")

    def test_joint_transverse_cap(self):
        # Square quad8: L=1, h=1, q=1. r=0.11, n=0.11 -> hypot=0.1555 > 0.15
        nodes = _rect_quad("quad8", 1.0, 1.0)
        nodes[4, 1] -= 0.11  # outward < 0.15
        nodes[4, 2] += 0.11  # normal > 0.10, try n=0.095, r=0.12 -> hypot=0.153
        nodes[4, 1] = -0.12
        nodes[4, 2] = 1.0 + 0.095
        scr = check_a0_midside_screen("quad8", nodes, "v2")
        self.assertFalse(scr["passed"])
        self.assertEqual(scr["reason"], "joint_transverse")

    def test_valid_projection_fold_is_world_embedded(self):
        # Shallow curved sheet viewed at grazing angle folds in projection
        # but is strictly regular_embedded in world space.
        nodes = _rect_quad("quad8", 0.05, 0.05)
        nodes[4, 2] += 0.004
        nodes[6, 2] += 0.004
        res = check_world_validity("quad8", nodes)
        self.assertEqual(res["status"], "regular_embedded")
        self.assertTrue(check_a0_midside_screen("quad8", nodes, "v2")["passed"])


if __name__ == "__main__":
    unittest.main()
