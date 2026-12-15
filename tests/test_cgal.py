from fractions import Fraction
import os
import unittest

from fe_fold_lib.cgal import CgalWorker, packet


def polynomial(*coefficients):
    return tuple(map(Fraction, coefficients + (0,) * (9 - len(coefficients))))


@unittest.skipUnless(os.environ.get("FE_FOLD_TEST_CGAL"), "set FE_FOLD_TEST_CGAL to the worker")
class CgalTests(unittest.TestCase):
    def setUp(self):
        self.worker = CgalWorker(os.environ["FE_FOLD_TEST_CGAL"], 5)
        self.addCleanup(self.worker.close)

    def roots(self, x, y, depth, element="quad9"):
        status, roots, _, _ = self.worker.solve(packet(element, (x, y, depth), 0, 0))
        return status, roots

    def test_nearest_back_facing(self):
        status, roots = self.roots(polynomial(-.25, 0, 0, 1), polynomial(0, 0, 1), polynomial(2, -1))
        self.assertEqual(status, "resolved")
        self.assertEqual(len(roots), 2)
        self.assertEqual([sign for sign, _ in roots], [1, -1])
        self.assertLess(roots[0][1][5], roots[1][1][4])

    def test_tangent_with_repeated_root(self):
        status, roots = self.roots(polynomial(0, 0, 0, 1), polynomial(0, 0, 1), polynomial(2))
        self.assertEqual(status, "resolved")
        self.assertEqual(len(roots), 1)
        self.assertEqual(roots[0][0], 0)

    def test_closed_parent_boundary_and_zero_depth(self):
        status, roots = self.roots(polynomial(-1, 1), polynomial(0, 0, 1), polynomial(2), "tri3")
        self.assertEqual(status, "resolved")
        self.assertEqual(len(roots), 1)
        self.assertEqual(self.roots(polynomial(-1, 1), polynomial(0, 0, 1), polynomial(0)), ("resolved", []))

    def test_common_factor_and_certified_miss(self):
        self.assertEqual(self.roots(polynomial(0, 1), polynomial(0, 0, 0, 1), polynomial(1)), ("unsupported", []))
        self.assertEqual(self.roots(polynomial(1), polynomial(0, 0, 1), polynomial(1)), ("resolved", []))

    def test_equal_depth_is_unresolved(self):
        status, roots = self.roots(polynomial(-.25, 0, 0, 1), polynomial(0, 0, 1), polynomial(2))
        self.assertEqual(status, "unresolved")
        self.assertEqual(len(roots), 2)

    def test_nearly_coincident_roots_are_distinct(self):
        epsilon = Fraction(1, 2**35)
        status, roots = self.roots(polynomial(-epsilon**2, 0, 0, 1),
                                   polynomial(0, 0, 1), polynomial(1, 1))
        self.assertEqual(status, "resolved")
        self.assertEqual(len(roots), 2)
        self.assertLess(roots[0][1][1], roots[1][1][0])

    def test_strict_parent_domain_and_zero_equation(self):
        y = polynomial(0, 0, 1)
        self.assertEqual(self.roots(polynomial(-1 - Fraction(1, 2**40), 1), y, polynomial(1), "tri3"),
                         ("resolved", []))
        self.assertEqual(self.roots(polynomial(0), y, polynomial(1)), ("unsupported", []))
