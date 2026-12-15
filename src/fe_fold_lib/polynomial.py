"""Exact native-parent pinhole equations using binary-rational inputs."""

from fractions import Fraction
from functools import cache
from math import gcd, lcm

MONOMIALS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (2, 2))
TRI_NODES = ((0, 0), (1, 0), (0, 1), (Fraction(1, 2), 0),
             (Fraction(1, 2), Fraction(1, 2)), (0, Fraction(1, 2)))
QUAD_NODES = ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0), (0, 0))
NODE_SLOTS = {"tri3": TRI_NODES[:3], "tri6": TRI_NODES, "quad4": QUAD_NODES[:4],
              "quad8": QUAD_NODES[:8], "quad9": QUAD_NODES}
ACTIVE = {"tri3": (0, 1, 2), "tri6": tuple(range(6)), "quad4": (0, 1, 2, 4),
          "quad8": tuple(range(8)), "quad9": tuple(range(9))}


@cache
def shape_coefficients(element):
    """Invert the exact nodal Vandermonde, with rows indexed by monomial."""
    slots, active = NODE_SLOTS[element], ACTIVE[element]
    size = len(slots)
    matrix = [
        [Fraction(xi)**MONOMIALS[k][0] * Fraction(eta)**MONOMIALS[k][1] for k in active]
        + [Fraction(i == j) for j in range(size)]
        for i, (xi, eta) in enumerate(slots)
    ]
    for col in range(size):
        pivot = next(row for row in range(col, size) if matrix[row][col])
        matrix[pivot], matrix[col] = matrix[col], matrix[pivot]
        value = matrix[col][col]
        matrix[col] = [a / value for a in matrix[col]]
        for row in range(size):
            if row != col:
                factor = matrix[row][col]
                matrix[row] = [a - factor * b for a, b in zip(matrix[row], matrix[col])]
    zero = (Fraction(0),) * size
    coefficients = dict(zip(active, (tuple(row[size:]) for row in matrix), strict=True))
    return tuple(coefficients.get(i, zero) for i in range(len(MONOMIALS)))


def camera_polynomials(element, nodes, rotation, translation):
    """Return X, Y, Z coefficient vectors in the positive-depth camera frame."""
    positions = tuple(tuple(Fraction(float(value)) for value in node) for node in nodes)
    if len(positions) != len(NODE_SLOTS[element]) or any(len(node) != 3 for node in positions):
        raise ValueError(f"Wrong node shape for {element}")
    matrix = tuple(tuple(Fraction(float(value)) for value in row) for row in rotation)
    offset = tuple(Fraction(float(value)) for value in translation)
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix) or len(offset) != 3:
        raise ValueError("Expected a 3x3 rotation and a three-component translation")
    shape = shape_coefficients(element)
    transformed = tuple(
        tuple(sign * (sum(a*b for a, b in zip(row, node)) + t) for node in positions)
        for row, t, sign in zip(matrix, offset, (1, -1, -1))
    )
    return tuple(tuple(sum(a*b for a, b in zip(coeff, axis)) for coeff in shape)
                 for axis in transformed)


def _integer_coefficients(coefficients):
    denominator = lcm(*(value.denominator for value in coefficients))
    values = tuple(value.numerator * (denominator // value.denominator) for value in coefficients)
    content = gcd(*values) or 1
    return tuple(value // content for value in values)


def equations(polynomials, qx, qy):
    """Form primitive integer equations F and G in the public monomial order."""
    x, y, z = polynomials
    return tuple(_integer_coefficients(tuple(a - q*d for a, d in zip(axis, z, strict=True)))
                 for axis, q in ((x, Fraction(float(qx))), (y, Fraction(float(qy)))))
