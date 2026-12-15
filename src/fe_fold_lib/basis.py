"""Legacy canonical interpolation and native coordinate conversion."""
from functools import lru_cache

import numpy as np

from . import settings as p


TRI = np.array(((0,0), (1,0), (0,1), (.5,0), (.5,.5), (0,.5)))


QUAD = np.array(((0,0), (1,0), (1,1), (0,1), (.5,0), (1,.5), (.5,1), (0,.5), (.5,.5)))


NODES = {name: (TRI if name.startswith("tri") else QUAD)[:int(name[-1])] for name in p.ELEMENTS}


def swap_order(element):
    nodes = NODES[element]
    return np.argmax(np.all(nodes[:, None] == nodes[None, :, ::-1], axis=-1), axis=1)


def world(camera_xyz):
    return np.asarray(camera_xyz) * (1, -1, -1)


def from_native(element, uv):
    uv = uv if element.startswith("tri") else (uv + 1) / 2
    return uv[..., ::-1]


def reverse_native(element, uv):
    uv = uv[..., ::-1]
    return uv if element.startswith("tri") else 2*uv-1


def domain(element, uv, margin=0):
    return ((uv >= margin).all(axis=-1)
            & ((uv.sum(axis=-1) <= 1-margin) if element.startswith("tri")
               else (uv <= 1-margin).all(axis=-1)))


def distance_to_parent_boundary(element, uv):
    far = 1-uv.sum(axis=-1) if element.startswith("tri") else np.min(1-uv, axis=-1)
    return np.minimum(np.min(uv, axis=-1), far)


def tensor(element, count, margin=0):
    line = np.linspace(margin, 1-margin, count) if count > 1 else np.array([.5])
    grid = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)
    return grid[domain(element, grid, margin)]


def anchor(element):
    return np.full(2, 1/3 if element.startswith("tri") else .5)


def rotation(angle):
    a = np.deg2rad(angle)
    return np.array(((np.cos(a), -np.sin(a)), (np.sin(a), np.cos(a))))


@lru_cache
def basis(element):
    exponents = [(0,0),(1,0),(0,1)]
    if element != "tri3":
        exponents += [(1,1)]
    if element in p.HIGH_ORDER:
        exponents += [(2,0),(0,2)]
    if element in ("quad8","quad9"):
        exponents += [(2,1),(1,2)]
    if element == "quad9":
        exponents += [(2,2)]
    powers = np.array(exponents)
    return powers, np.linalg.inv(monomials(NODES[element], powers))


def monomials(uv, powers):
    return (uv[..., None, 0] ** powers[:, 0]) * (uv[..., None, 1] ** powers[:, 1])


def polynomial(element, nodes):
    powers, inverse = basis(element)
    return powers, inverse @ nodes


def evaluate(poly, uv):
    exponents, coefficients = poly
    return monomials(uv, exponents) @ coefficients


def derivatives(poly, uv):
    exponents, coefficients = poly
    return np.stack([monomials(uv, np.maximum(exponents-axis,0)) @
                     (coefficients*exponents[:, i, None]) for i,axis in enumerate(np.eye(2,dtype=int))],
                    axis=-1)
