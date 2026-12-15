from fractions import Fraction
import unittest

from fe_fold_lib.msolve import admissible_boxes, parse_output


class MsolveIntervalTests(unittest.TestCase):
    def test_dyadic_bounds_preserve_bits(self):
        status, boxes = parse_output("[0, [1, [[[1 / 2^128, 2 / 2^128], [-1 / 2^3, 1 / 2^3]]]]]:")
        self.assertEqual(status, "probabilistic")
        self.assertEqual(boxes[0][0], (Fraction(1, 2**128), Fraction(2, 2**128)))

    def test_box_straddling_triangle_boundary_is_ambiguous(self):
        coefficients = ((0, 1, 0, 0, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0, 0, 0, 0))
        depth = (1, 0, 0, 0, 0, 0, 0, 0, 0)
        box = ((Fraction(-1, 16), Fraction(1, 16)), (Fraction(1, 2), Fraction(1, 2)))
        self.assertEqual(admissible_boxes("tri3", [box], depth, coefficients), ([], True))
