from fractions import Fraction
import unittest

import numpy as np

from fe_fold_lib.basis import from_native, reverse_native
from fe_fold_lib.polynomial import MONOMIALS, NODE_SLOTS, camera_polynomials, equations, shape_coefficients


class NativePolynomialTests(unittest.TestCase):
    def test_nodal_basis(self):
        for element, slots in NODE_SLOTS.items():
            coefficients = shape_coefficients(element)
            for index, (x, y) in enumerate(slots):
                values = [sum(row[j] * Fraction(x)**a * Fraction(y)**b
                              for row, (a, b) in zip(coefficients, MONOMIALS))
                          for j in range(len(slots))]
                self.assertEqual(values, [index == j for j in range(len(slots))], element)

    def test_coordinate_round_trip(self):
        for element, slots in NODE_SLOTS.items():
            values = np.asarray(slots, dtype=float)
            np.testing.assert_array_equal(reverse_native(element, from_native(element, values)), values)

    def test_exact_world_to_camera_before_projection(self):
        nodes = [(0, 0, -1), (1, 0, -1), (0, 1, -1)]
        rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
        poly = camera_polynomials("tri3", nodes, rotation, (.125, .25, -.5))
        f, g = equations(poly, 0, 0)
        self.assertEqual(f[:3], (1, 0, -8))
        self.assertEqual(g[:3], (-1, -4, 0))
        self.assertEqual(poly[2][0], Fraction(3, 2))


if __name__ == "__main__":
    unittest.main()
