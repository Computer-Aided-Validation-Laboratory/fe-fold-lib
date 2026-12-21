"""v2 geometry generators for A-F fold families, controls, and LHS."""

import csv
import gzip
import hashlib
import json
from math import cos, pi, radians, sin, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from shapely.geometry import Polygon

from . import settings as p
from .basis import (
    NODES,
    anchor,
    domain,
    evaluate,
    polynomial,
    swap_order,
    tensor,
)
from .geometry import FOCAL_PX, facing, stream_seed
from .world_validity import check_a0_midside_screen, check_world_validity

QUADRATIC_TYPES = ("tri6", "quad8", "quad9")
V2_QUOTAS = {
    "A": 82,
    "B": 82,
    "C": 82,
    "D": 20,
    "E": 20,
    "F": 20,
    "lhs": 1000,
}
NARROW_OVERLAPS = (0.0001, 0.001, 0.005)
DIRECTIONS = ("front_to_front", "back_to_back")


def _corners(element):
    return NODES[element][: 3 if element.startswith("tri") else 4]


def _outline(vertices, n_seg):
    tt = np.arange(n_seg)[:, None] / n_seg
    return np.concatenate([
        a + tt * (b - a)
        for a, b in zip(vertices, np.roll(vertices, -1, axis=0))
    ])


def _clip_poly(vertices, axis, level, sign):
    out = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        aa = sign * (float(a @ axis) - level)
        bb = sign * (float(b @ axis) - level)
        if aa >= 0:
            out.append(a)
        if aa * bb < 0:
            out.append(a + aa / (aa - bb) * (b - a))
    return np.asarray(out)


def _projected_polygons(mapping, regions, n_seg):
    polys = []
    for region in regions:
        if len(region) < 3:
            return None
        pts = mapping(_outline(region, n_seg))
        if np.min(pts[:, 2]) <= 0:
            return None
        poly = Polygon(pts[:, :2] / pts[:, 2:])
        if not poly.is_valid or poly.area <= 0:
            return None
        polys.append(poly)
    return polys


def _strip_crossings(vertices, axis, level):
    coords = vertices @ axis - level
    cuts = []
    for idx, (a, b) in enumerate(zip(coords, np.roll(coords, -1))):
        if a * b < 0:
            pos = float(a / (a - b))
            pt = vertices[idx] + pos * (
                vertices[(idx + 1) % len(vertices)] - vertices[idx]
            )
            cuts.append((idx, pos, pt))
    return cuts


def _strip_family(vertices, axis, cuts):
    if len(cuts) != 2:
        return None
    edges = np.roll(vertices, -1, axis=0) - vertices
    nearest_par = np.min(
        np.abs(edges @ axis) / np.linalg.norm(edges, axis=1)
    )
    if nearest_par <= np.sin(np.deg2rad(1.0)):
        return "A"
    for (i, pos, _), (j, other, _) in (cuts, cuts[::-1]):
        if (i + 1) % len(vertices) == j and 1 - pos <= 0.5 and other <= 0.5:
            return "B"
    return "C"


def _positive_depth(element, nodes):
    poly = polynomial(element, nodes)
    pts = evaluate(poly, tensor(element, 17))
    return float(pts[:, 2].min()) > 1e-6


def _is_valid_v2(element, nodes):
    """Check positive depth, world embedding, and A0 v2 midside screen."""
    if not _positive_depth(element, nodes):
        return False, None, None
    world = check_world_validity(element, nodes)
    if world["status"] != "regular_embedded":
        return False, world, None
    screen = check_a0_midside_screen(element, nodes, version="v2")
    if not screen["passed"]:
        return False, world, screen
    return True, world, screen


def _strip_candidate(
    element, axis, level, bend, tilt_deg, roll_deg, yaw_deg, span=256.0
):
    """Build a strip element with small bend and grazing tilt."""
    verts = _corners(element)
    across = np.array([-axis[1], axis[0]])
    centre = anchor(element)
    rot = Rotation.from_euler(
        "xyz", (tilt_deg, yaw_deg, roll_deg), degrees=True
    ).as_matrix()

    def local(uv):
        q = uv @ axis - level
        return np.stack(
            (bend * q * q, (uv - centre) @ across, q), axis=-1
        ) @ rot.T

    boundary = local(_outline(verts, 32))
    distance = 0.30
    ptp_xy = max(float(np.ptp(boundary[:, 0])), float(np.ptp(boundary[:, 1])))
    if ptp_xy <= 1e-12:
        return None
    scale_guess = distance * span / FOCAL_PX / ptp_xy

    def width_px(scale):
        z = distance + scale * boundary[:, 2:3]
        if float(z.min()) <= 1e-6:
            return float("inf")
        proj = scale * boundary[:, :2] / z
        return float(max(np.ptp(proj[:, 0]), np.ptp(proj[:, 1]))) * FOCAL_PX

    try:
        scale = brentq(
            lambda s: width_px(s) - span, 1e-9, 4.0 * scale_guess
        )
    except ValueError:
        return None

    offset = np.array([0.0, 0.0, distance])

    def mapping(uv):
        return scale * local(uv) + offset

    nodes = mapping(NODES[element])
    eye = rot.T @ (-offset / scale)
    roots = np.roots((bend, -2.0 * bend * eye[2], eye[0]))
    lo = float(np.min(verts @ axis))
    hi = float(np.max(verts @ axis))
    crit = sorted(
        float(r.real + level)
        for r in roots
        if abs(r.imag) < 1e-12 and lo < r.real + level < hi
    )
    if len(crit) != 1:
        return None
    cuts = _strip_crossings(verts, axis, crit[0])
    fam = _strip_family(verts, axis, cuts)
    if fam is None:
        return None
    regions = [_clip_poly(verts, axis, crit[0], s) for s in (-1, 1)]
    polys = _projected_polygons(mapping, regions, 64)
    if polys is None:
        return None
    union = polys[0].union(polys[1])
    overlap = polys[0].intersection(polys[1])
    if union.area <= 0 or overlap.area <= 0:
        return None
    frac = float(overlap.area / union.area)
    return {
        "nodes": nodes,
        "family": fam,
        "critical_level": crit[0],
        "fold_axis": axis.tolist(),
        "overlap_fraction": frac,
        "overlap_px2": float(overlap.area * FOCAL_PX ** 2),
        "union_px2": float(union.area * FOCAL_PX ** 2),
        "bend": bend,
        "tilt_deg": tilt_deg,
        "roll_deg": roll_deg,
        "yaw_deg": yaw_deg,
    }


def _strip_axis_for_family(element, family, variant_idx):
    if family == "A":
        if element == "tri6":
            axes = (
                np.array([1.0, 0.0]),
                np.array([0.0, 1.0]),
                np.array([1.0, 1.0]) / sqrt(2.0),
            )
            return axes[variant_idx % len(axes)]
        return (
            np.array([1.0, 0.0]) if variant_idx % 2 == 0 else np.array([0.0, 1.0])
        )
    if family == "B":
        angle = np.deg2rad(42.0 + 6.0 * (variant_idx % 3))
        return np.array([cos(angle), sin(angle)])
    angle = np.deg2rad(22.0 + 5.0 * (variant_idx % 4))
    return np.array([cos(angle), sin(angle)])


def generate_strip_case(
    element, family, target_overlap, direction, variant_idx, seed
):
    """Generate a single valid A/B/C strip case meeting A0 v2 limits."""
    axis = _strip_axis_for_family(element, family, variant_idx)
    verts = _corners(element)
    proj = verts @ axis
    lo, hi = float(proj.min()), float(proj.max())
    rng = np.random.default_rng(seed)
    sign = 1.0 if direction == "front_to_front" else -1.0

    # Try bends strictly within A0 v2 normal cap (bend * L^2 / 4 <= 0.09 * h)
    # Use grazing yaw/tilt to control the critical line and overlap fraction.
    for attempt in range(40):
        bend = sign * float(rng.uniform(0.06, 0.16))
        if family == "B":
            frac_lvl = float(rng.uniform(0.18, 0.34))
        else:
            frac_lvl = float(rng.uniform(0.32, 0.68))
        level = lo + frac_lvl * (hi - lo)
        roll = float(rng.uniform(-25.0, 25.0))
        tilt = float(rng.uniform(-12.0, 12.0))
        # Search yaw to hit target_overlap
        best = None
        best_err = float("inf")
        for yaw in np.linspace(-82.0, 82.0, 33):
            cand = _strip_candidate(
                element, axis, level, bend, tilt, roll, float(yaw)
            )
            if cand is None or cand["family"] != family:
                continue
            err = abs(cand["overlap_fraction"] - target_overlap)
            if err < best_err:
                ok, world, screen = _is_valid_v2(element, cand["nodes"])
                if ok:
                    best = (cand, world, screen)
                    best_err = err
        if best is not None and best_err <= max(0.02, 0.5 * target_overlap):
            return best
        if best is not None and attempt >= 15:
            return best
    return None


def generate_cusp_case(element, variant_idx, seed):
    """Generate a valid D (cusp) case passing world and A0 v2 checks."""
    rng = np.random.default_rng(seed)
    uv = NODES[element]
    ctr = anchor(element)
    # 6 strength/depth, 6 location/orientation, 3 asymmetric, 5 core
    for attempt in range(60):
        if variant_idx < 6:
            strength = (0.045, 0.065, 0.085)[variant_idx % 3]
            depth_z = 0.22 if (variant_idx // 3) == 0 else 0.38
            u0, v0 = float(ctr[0]), float(ctr[1])
            asym = 0.0
            roll = float(rng.uniform(-15.0, 15.0))
        elif variant_idx < 12:
            strength = 0.065
            depth_z = 0.28
            loc = (variant_idx - 6) % 3
            if loc == 0:
                u0, v0 = float(ctr[0]), float(ctr[1])
            elif loc == 1:
                u0, v0 = float(ctr[0]) + 0.14, float(ctr[1])
            else:
                u0, v0 = float(ctr[0]) + 0.10, float(ctr[1]) + 0.10
            asym = 0.0
            roll = 0.0 if (variant_idx - 6) < 3 else 45.0
        elif variant_idx < 15:
            strength = 0.070
            depth_z = 0.28
            u0, v0 = float(ctr[0]), float(ctr[1])
            asym = 0.015 * ((variant_idx - 12) + 1)
            roll = float(rng.uniform(-30.0, 30.0))
        else:
            strength = float(rng.uniform(0.050, 0.085))
            depth_z = float(rng.uniform(0.24, 0.36))
            u0 = float(ctr[0] + rng.uniform(-0.08, 0.08))
            v0 = float(ctr[1] + rng.uniform(-0.08, 0.08))
            asym = float(rng.uniform(-0.01, 0.01))
            roll = float(rng.uniform(-45.0, 45.0))

        du = uv[:, 0] - u0
        dv = uv[:, 1] - v0
        # Shallow saddle/cubic-like quadratic sheet within A0 v2 cap
        z_loc = (
            strength * (du * du - dv * dv)
            + asym * du * dv
        )
        local = np.column_stack((du, dv, z_loc))
        tilt = float(rng.uniform(82.0, 88.8))
        yaw = float(rng.uniform(-25.0, 25.0))
        rot = Rotation.from_euler(
            "xyz", (tilt, yaw, roll), degrees=True
        ).as_matrix()
        scale = 0.05
        nodes = (local @ rot.T) * scale + np.array([0.0, 0.0, depth_z])
        ok, world, screen = _is_valid_v2(element, nodes)
        if not ok:
            continue
        # Verify sign change in facing (fold exists)
        poly = polynomial(element, nodes)
        grid = tensor(element, 33)
        f_vals = facing(poly, grid)
        if float(f_vals.min()) < -1e-4 and float(f_vals.max()) > 1e-4:
            info = {
                "family": "D",
                "variant_idx": variant_idx,
                "strength": strength,
                "depth_z": depth_z,
                "tilt_deg": tilt,
                "roll_deg": roll,
                "cusp_uv": [u0, v0],
            }
            return nodes, info, world, screen
    return None


def generate_interior_case(element, family, variant_idx, seed):
    """Generate a valid E (centred) or F (off-centre) interior fold case."""
    rng = np.random.default_rng(seed)
    uv = NODES[element]
    ctr = anchor(element)
    for attempt in range(60):
        if family == "E":
            extent = (0.045, 0.055, 0.065, 0.075, 0.085)[variant_idx % 5]
            aniso_id = (variant_idx // 5) % 3
            ax_u = 1.0 if aniso_id == 0 else (1.25 if aniso_id == 1 else 0.8)
            ax_v = 1.0 if aniso_id == 0 else (0.8 if aniso_id == 1 else 1.25)
            u0, v0 = float(ctr[0]), float(ctr[1])
            loc_tag = "centred"
        else:
            extent = (0.050, 0.065, 0.080)[variant_idx % 3]
            loc_id = (variant_idx // 3) % 5
            if element == "tri6":
                offsets = (
                    (0.06, 0.04),
                    (-0.05, 0.06),
                    (0.08, -0.05),
                    (-0.08, -0.04),
                    (0.10, 0.02),
                )
            else:
                offsets = (
                    (0.10, 0.08),
                    (0.0, 0.12),
                    (0.06, 0.06),
                    (0.14, 0.0),
                    (0.12, 0.12),
                )
            du_off, dv_off = offsets[loc_id]
            u0 = float(ctr[0] + du_off)
            v0 = float(ctr[1] + dv_off)
            ax_u, ax_v = 1.0, 1.0
            loc_tag = (
                "child_interior",
                "shared_child_edge",
                "child_junction",
                "near_parent_edge",
                "near_parent_corner",
            )[loc_id]

        du = uv[:, 0] - u0
        dv = uv[:, 1] - v0
        z_loc = extent * (ax_u * du * du + ax_v * dv * dv)
        local = np.column_stack((du, dv, z_loc))
        tilt = float(rng.uniform(82.0, 88.8))
        roll = float(rng.uniform(-30.0, 30.0))
        rot = Rotation.from_euler(
            "xyz", (tilt, 0.0, roll), degrees=True
        ).as_matrix()
        scale = 0.05
        depth_z = float(rng.uniform(0.22, 0.34))
        nodes = (local @ rot.T) * scale + np.array([0.0, 0.0, depth_z])
        ok, world, screen = _is_valid_v2(element, nodes)
        if not ok:
            continue
        poly = polynomial(element, nodes)
        grid = tensor(element, 33)
        f_vals = facing(poly, grid)
        if float(f_vals.min()) < -1e-4 and float(f_vals.max()) > 1e-4:
            info = {
                "family": family,
                "variant_idx": variant_idx,
                "extent": extent,
                "location_tag": loc_tag,
                "centre_uv": [u0, v0],
                "tilt_deg": tilt,
                "roll_deg": roll,
            }
            return nodes, info, world, screen
    return None


def generate_lhs_replacement(element, count, seed):
    """Generate stratified LHS geometries passing world + A0 v2 checks."""
    uv = NODES[element]
    n_nodes = len(uv)
    n_corners = 3 if element.startswith("tri") else 4
    dims = 7 + 3 * n_nodes
    sampler = qmc.LatinHypercube(d=dims, seed=seed)
    accepted = []
    rejected = 0
    batch_size = max(64, count * 2)
    while len(accepted) < count:
        vectors = sampler.random(n=batch_size)
        for vec in vectors:
            if len(accepted) >= count:
                break
            aspect = 1.0 + 3.0 * float(vec[0])
            shear = (float(vec[1]) - 0.5) * 0.4
            distance = 2.0 * (15.0 ** float(vec[2]))
            width = 20.0 * (40.0 ** float(vec[3]))
            inclination = 82.0 * float(vec[4])
            azimuth = 360.0 * float(vec[5])
            roll = 360.0 * float(vec[6])

            local_xy = (uv - anchor(element)) @ np.array(
                [[1.0, 0.0], [shear, 1.0 / aspect]]
            )
            local = np.column_stack((local_xy, np.zeros(n_nodes)))
            var = (2.0 * vec[7 : 7 + 3 * n_nodes] - 1.0).reshape(n_nodes, 3)
            # Keep midside perturbations small enough to pass A0 v2 screen
            local[:n_corners, :2] += 0.04 * var[:n_corners, :2] / aspect
            local[n_corners:, :2] += 0.03 * var[n_corners:, :2] / aspect
            local[:, 2] = 0.025 * var[:, 2] / aspect

            scale = width * distance / FOCAL_PX
            rot = Rotation.from_euler(
                "zyz", (azimuth, inclination, roll), degrees=True
            ).as_matrix()
            nodes = (local @ rot.T) * scale + np.array(
                [0.0, 0.0, distance * scale]
            )
            ok, world, screen = _is_valid_v2(element, nodes)
            if ok:
                info = {
                    "family": "lhs",
                    "aspect": aspect,
                    "shear": shear,
                    "inclination_deg": inclination,
                    "azimuth_deg": azimuth,
                    "roll_deg": roll,
                }
                accepted.append((nodes, info, world, screen))
            else:
                rejected += 1
    return accepted, rejected


def generate_three_root_case(element, family, variant_idx, seed):
    """Generate a valid 3-root cusp/interior case passing world + A0 v2."""
    rng = np.random.default_rng(seed)
    uv = NODES[element]
    ctr = anchor(element)
    # Vary centre slightly for F (off-centre), keep centred for D/E
    if family == "F":
        off_u = float(rng.uniform(-0.06, 0.06))
        off_v = float(rng.uniform(-0.06, 0.06))
    else:
        off_u = 0.0
        off_v = 0.0
    u0 = float(ctr[0]) + off_u
    v0 = float(ctr[1]) + off_v
    u = uv[:, 0] - u0
    v = uv[:, 1] - v0

    for attempt in range(50):
        if element == "tri6":
            a = float(rng.uniform(0.11, 0.16))
            b = float(rng.uniform(0.22, 0.34))
            v_root = float(rng.uniform(0.14, 0.21))
            z_stretch = float(rng.uniform(9.0, 12.0))
        else:
            a = float(rng.uniform(0.45, 0.78))
            b = float(rng.uniform(0.65, 1.05))
            v_root = float(rng.uniform(0.18, 0.26))
            z_stretch = float(rng.uniform(6.0, 9.0))
        c = a * b * v_root * v_root
        scale = float(rng.uniform(0.045, 0.055))
        depth_z = float(rng.uniform(0.28, 0.36))
        x = scale * (u - a * v * v)
        y = scale * (b * u * v - c * v)
        z = depth_z + scale * z_stretch * v
        nodes = np.column_stack((x, y, z))
        # Apply a small roll around Z (preserves 3 roots at (0, 0)!)
        roll = float(rng.uniform(-45.0, 45.0))
        rot_z = Rotation.from_euler("z", roll, degrees=True).as_matrix()
        nodes = nodes @ rot_z.T
        ok, world, screen = _is_valid_v2(element, nodes)
        if not ok:
            continue
        info = {
            "family": family,
            "variant_idx": variant_idx,
            "three_root_ray": [0.0, 0.0],
            "cusp_uv": [u0, v0],
            "a": a,
            "b": b,
            "c": c,
            "z_stretch": z_stretch,
            "roll_deg": roll,
        }
        return nodes, info, world, screen
    return None
