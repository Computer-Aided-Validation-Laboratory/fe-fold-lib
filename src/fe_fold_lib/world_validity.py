"""World-space admissibility checks and A0 midside displacement screen."""

from functools import lru_cache
import importlib.resources
import json
from math import comb, fsum, hypot, lcm
from pathlib import Path

import numpy as np

from .basis import NODES, basis, derivatives, evaluate, polynomial, tensor


@lru_cache(maxsize=4)
def load_validity_limits(version="v2"):
    """Load element validity limits JSON for v1 or v2."""
    name = f"element_validity_limits_{version}.json"
    resource = importlib.resources.files("fe_fold_lib") / "data" / name
    return json.loads(Path(str(resource)).read_text(encoding="utf-8"))


def integer_polynomial(element, nodes):
    """Exact integer polynomials for binary64 nodal coordinates."""
    powers, inverse = basis(element)
    weights = np.rint(inverse).astype(int)
    if not np.array_equal(weights, inverse):
        raise ValueError(f"Non-integer basis inverse for {element}")
    ratios = [
        [float(val).as_integer_ratio() for val in node]
        for node in nodes
    ]
    denom = max(d for row in ratios for _, d in row)
    int_nodes = np.array(
        [[n * (denom // d) for n, d in row] for row in ratios],
        dtype=object,
    )
    coeffs = weights.astype(object) @ int_nodes
    return tuple(
        {
            tuple(map(int, power)): int(coeff)
            for power, coeff in zip(powers, col)
            if coeff
        }
        for col in coeffs.T
    )


def poly_add(a, b, factor=1):
    result = dict(a)
    for key, val in b.items():
        result[key] = result.get(key, 0) + factor * val
    return {k: v for k, v in result.items() if v}


def poly_scale(a, factor):
    if factor == 0:
        return {}
    return {k: factor * v for k, v in a.items() if factor * v}


def poly_mul(a, b):
    result = {}
    for (i, j), x in a.items():
        for (k, l), y in b.items():
            key = (i + k, j + l)
            result[key] = result.get(key, 0) + x * y
    return {k: v for k, v in result.items() if v}


def poly_deriv(a, axis):
    return {
        (i - (axis == 0), j - (axis == 1)): val * (i, j)[axis]
        for (i, j), val in a.items()
        if (i, j)[axis]
    }


def split_box_poly(a, axis, offset):
    degree = max((key[axis] for key in a), default=0)
    result = {}
    for (i, j), coeff in a.items():
        power = (i, j)[axis]
        scaled = coeff << (degree - power)
        for k in range(power + 1):
            key = (k, j) if axis == 0 else (i, k)
            term = scaled * comb(power, k) * (offset ** (power - k))
            result[key] = result.get(key, 0) + term
    return {k: v for k, v in result.items() if v}


def bernstein_positive_box(a):
    """Exact strict positivity on [0, 1]^2 via Bernstein coefficients."""
    if not a:
        return False
    deg_u = max(i for i, _ in a)
    deg_v = max(j for _, j in a)
    dx = lcm(*(comb(deg_u, i) for i in range(deg_u + 1)))
    dy = lcm(*(comb(deg_v, j) for j in range(deg_v + 1)))
    scaled = {
        (i, j): val * (dx // comb(deg_u, i)) * (dy // comb(deg_v, j))
        for (i, j), val in a.items()
    }
    return all(
        sum(
            val * comb(k, i) * comb(l, j)
            for (i, j), val in scaled.items()
            if i <= k and j <= l
        )
        > 0
        for k in range(deg_u + 1)
        for l in range(deg_v + 1)
    )


def bernstein_positive_tri(a):
    """Exact strict positivity on u>=0, v>=0, u+v<=1 via Bernstein."""
    if not a:
        return False
    deg = max(i + j for i, j in a)
    # Convert monomial u^i v^j to total-degree Bernstein B_{p,q,r}^d
    # where p + q + r = d. Using multinomial identity:
    # u^i v^j = sum_{p>=i, q>=j, p+q<=d} C(p,i)C(q,j)/C(d,i+j)...
    # Scale by d! to keep everything exact integer.
    fact = [1] * (deg + 1)
    for k in range(2, deg + 1):
        fact[k] = fact[k - 1] * k
    for p in range(deg + 1):
        for q in range(deg + 1 - p):
            r = deg - p - q
            total = 0
            for (i, j), val in a.items():
                if i <= p and j <= q:
                    w = deg - i - j
                    # coeff of B_{p,q,r} in u^i v^j (1-u-v)^0 * d!
                    # = (p! q! r! / ((p-i)! (q-j)! r!)) * w! / ...
                    # Exact: u^i v^j = u^i v^j (u+v+w_var)^(d-i-j)
                    # Coefficient of B_{p,q,r}^d is:
                    # (p! q! (d-i-j)!) / ((p-i)! (q-j)! d!)
                    # Multiply all by d! -> p! q! (d-i-j)! / ((p-i)!(q-j)!)
                    num = fact[p] * fact[q] * fact[w]
                    den = fact[p - i] * fact[q - j]
                    total += val * (num // den)
            if total <= 0:
                return False
    return True


def positive_on_box(a, subdivisions=4):
    if bernstein_positive_box(a):
        return True
    if subdivisions == 0 or not a or all(v <= 0 for v in a.values()):
        return False
    axis = subdivisions % 2
    return all(
        positive_on_box(split_box_poly(a, axis, off), subdivisions - 1)
        for off in (0, 1)
    )


def _subdivide_tri_poly(a, corner):
    """Map triangle to one of 3 sub-triangles or central sub-triangle."""
    # corner 0: (u/2, v/2)
    # corner 1: ((u+1)/2, v/2)
    # corner 2: (u/2, (v+1)/2)
    # corner 3: ((1-u)/2, (1-v)/2) -> central triangle
    deg = max((i + j for i, j in a), default=0)
    result = {}
    for (i, j), coeff in a.items():
        scale_pow = 1 << (deg - i - j)
        c_scaled = coeff * scale_pow
        if corner == 0:
            result[(i, j)] = result.get((i, j), 0) + c_scaled
        elif corner == 1:
            for k in range(i + 1):
                key = (k, j)
                result[key] = result.get(key, 0) + c_scaled * comb(i, k)
        elif corner == 2:
            for l in range(j + 1):
                key = (i, l)
                result[key] = result.get(key, 0) + c_scaled * comb(j, l)
        else:
            for k in range(i + 1):
                for l in range(j + 1):
                    sign = -1 if (k + l) % 2 else 1
                    key = (k, l)
                    term = c_scaled * sign * comb(i, k) * comb(j, l)
                    result[key] = result.get(key, 0) + term
    return {k: v for k, v in result.items() if v}


def positive_on_tri(a, subdivisions=3):
    if bernstein_positive_tri(a):
        return True
    if subdivisions == 0 or not a or all(v <= 0 for v in a.values()):
        return False
    return all(
        positive_on_tri(_subdivide_tri_poly(a, c), subdivisions - 1)
        for c in range(4)
    )


def positive_on_domain(element, a, subdivisions=4):
    if element.startswith("tri"):
        return positive_on_tri(a, min(subdivisions, 3))
    return positive_on_box(a, subdivisions)


def _edge_indices(element):
    if element == "tri3":
        return ((0, 1, None), (1, 2, None), (2, 0, None))
    if element == "tri6":
        return ((0, 1, 3), (1, 2, 4), (2, 0, 5))
    if element == "quad4":
        return ((0, 1, None), (1, 2, None), (2, 3, None), (3, 0, None))
    return ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))


def _quad8_equivalent_centre(nodes):
    return np.array([
        fsum(
            (-0.25 if idx < 4 else 0.5) * float(val)
            for idx, val in enumerate(col)
        )
        for col in nodes[:8].T
    ])


def check_a0_midside_screen(element, nodes, version="v2"):
    """Apply A0 world-space midside displacement screen to an element."""
    nodes = np.asarray(nodes, dtype=float)
    limits_cfg = load_validity_limits(version)
    if element not in limits_cfg["elements"]:
        return {
            "passed": True,
            "version": version,
            "worst_edge": -1,
            "worst_utilisation": 0.0,
            "reason": "linear_element",
            "warped_corners": False,
            "quad9_centre_offset_m": 0.0,
            "edges": [],
        }

    elem_lim = limits_cfg["elements"][element]
    n_corners = 3 if element == "tri6" else 4
    corners = nodes[:n_corners]
    centroid = corners.mean(axis=0)

    # Check corner planarity for quads
    warped = False
    if n_corners == 4:
        e0 = corners[1] - corners[0]
        e1 = corners[3] - corners[0]
        n_ref = np.cross(e0, e1)
        n_norm = float(np.linalg.norm(n_ref))
        if n_norm > 0:
            n_unit = n_ref / n_norm
            diag = float(np.linalg.norm(corners[2] - corners[0]))
            planarity = abs(float(np.dot(corners[2] - corners[0], n_unit)))
            warped = planarity > 1e-10 * max(diag, 1e-12)

    edges_out = []
    worst_util = 0.0
    worst_edge = -1
    worst_reason = "ok"
    eps = 1e-12

    # Compute mean surface normal from corners
    if n_corners == 3:
        normal_vec = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    else:
        normal_vec = (
            np.cross(corners[1] - corners[0], corners[3] - corners[0])
            + np.cross(corners[3] - corners[2], corners[1] - corners[2])
        )
    norm_len = float(np.linalg.norm(normal_vec))
    if norm_len <= 0:
        return {
            "passed": False,
            "version": version,
            "worst_edge": 0,
            "worst_utilisation": float("inf"),
            "reason": "degenerate_corner_normal",
            "warped_corners": warped,
            "quad9_centre_offset_m": 0.0,
            "edges": [],
        }
    n_hat = normal_vec / norm_len

    for edge_idx, (c0_idx, c1_idx, mid_idx) in enumerate(_edge_indices(element)):
        p0 = corners[c0_idx]
        p1 = corners[c1_idx]
        chord = p1 - p0
        chord_len = float(np.linalg.norm(chord))
        if chord_len <= 0:
            return {
                "passed": False,
                "version": version,
                "worst_edge": edge_idx,
                "worst_utilisation": float("inf"),
                "reason": "collapsed_chord",
                "warped_corners": warped,
                "quad9_centre_offset_m": 0.0,
                "edges": edges_out,
            }
        t_hat = chord / chord_len
        r_hat = np.cross(t_hat, n_hat)
        r_norm = float(np.linalg.norm(r_hat))
        if r_norm <= 0:
            r_hat = np.zeros(3)
        else:
            r_hat /= r_norm
        mid = 0.5 * (p0 + p1)
        if float(np.dot(r_hat, mid - centroid)) < 0:
            r_hat = -r_hat
            n_edge = -n_hat
        else:
            n_edge = n_hat

        # Local perpendicular dimension h from opposite corners to chord line
        opp_indices = [
            idx for idx in range(n_corners) if idx not in (c0_idx, c1_idx)
        ]
        perp_dists = []
        for opp in opp_indices:
            vec = corners[opp] - p0
            perp = vec - float(np.dot(vec, t_hat)) * t_hat
            perp_dists.append(float(np.linalg.norm(perp)))
        h_perp = min(perp_dists) if perp_dists else 0.0
        q_ratio = h_perp / chord_len if chord_len > 0 else 0.0

        disp = nodes[mid_idx] - mid
        t_comp = float(np.dot(disp, t_hat))
        r_comp = float(np.dot(disp, r_hat))
        n_comp = float(np.dot(disp, n_edge))
        trans_mag = hypot(r_comp, n_comp)

        if version == "v1":
            r_lim = (
                elem_lim["inward"] if r_comp < 0 else elem_lim["outward"]
            )
            t_lim = float("inf")
            n_lim = float("inf")
            joint_lim = float("inf")
        else:
            t_lim = float(elem_lim["tangential"])
            r_cfg = elem_lim["inward"] if r_comp < 0 else elem_lim["outward"]
            r_lim = min(float(r_cfg["cap"]), float(r_cfg["q_factor"]) * q_ratio)
            n_cfg = elem_lim["normal"]
            n_lim = min(float(n_cfg["cap"]), float(n_cfg["q_factor"]) * q_ratio)
            joint_lim = float(limits_cfg["joint_transverse_cap"])

        u_t = abs(t_comp) / (chord_len * t_lim) if t_lim < 1e9 else 0.0
        u_r = (
            abs(r_comp) / (chord_len * r_lim)
            if r_lim > 0
            else (float("inf") if abs(r_comp) > 0 else 0.0)
        )
        u_n = (
            abs(n_comp) / (chord_len * n_lim)
            if n_lim > 0 and n_lim < 1e9
            else (0.0 if n_lim >= 1e9 else float("inf"))
        )
        u_j = (
            trans_mag / (chord_len * joint_lim)
            if joint_lim < 1e9
            else 0.0
        )

        edge_checks = [
            ("tangential", u_t),
            ("radial_inward" if r_comp < 0 else "radial_outward", u_r),
            ("normal", u_n),
            ("joint_transverse", u_j),
        ]
        edge_reason, edge_util = max(edge_checks, key=lambda item: item[1])
        if edge_util > worst_util:
            worst_util = edge_util
            worst_edge = edge_idx
            worst_reason = edge_reason if edge_util > 1.0 + eps else "ok"

        edges_out.append({
            "edge": edge_idx,
            "L": chord_len,
            "h": h_perp,
            "q": q_ratio,
            "t": t_comp,
            "r": r_comp,
            "n": n_comp,
            "t_lim": t_lim,
            "r_lim": r_lim,
            "n_lim": n_lim,
            "joint_lim": joint_lim,
            "utilisation": edge_util,
            "worst_component": edge_reason,
        })

    q9_offset = 0.0
    if element == "quad9":
        q8_centre = _quad8_equivalent_centre(nodes)
        q9_offset = float(np.linalg.norm(nodes[8] - q8_centre))

    passed = worst_util <= 1.0 + eps
    return {
        "passed": passed,
        "version": version,
        "worst_edge": worst_edge,
        "worst_utilisation": worst_util,
        "reason": "ok" if passed else worst_reason,
        "warped_corners": warped,
        "quad9_centre_offset_m": q9_offset,
        "edges": edges_out,
    }


def _simple_projected_boundary(element, poly, basis_u, basis_v, n_seg=64):
    """Check if the projected quadratic boundary is simple (one-to-one)."""
    from shapely.geometry import LineString

    n_corners = 3 if element.startswith("tri") else 4
    corner_uv = NODES[element][:n_corners]
    t_vals = np.linspace(0.0, 1.0, n_seg, endpoint=False)
    pts_uv = []
    for idx in range(n_corners):
        a = corner_uv[idx]
        b = corner_uv[(idx + 1) % n_corners]
        pts_uv.append(a + t_vals[:, None] * (b - a))
    ring_uv = np.vstack(pts_uv)
    xyz = evaluate(poly, ring_uv)
    proj = np.column_stack((xyz @ basis_u, xyz @ basis_v))
    closed = np.vstack((proj, proj[:1]))
    ring = LineString(closed)
    return bool(ring.is_simple and ring.length > 0)


def _auxiliary_plane_certificate(element, nodes, poly):
    """Seek an auxiliary plane certifying regular global embedding."""
    n_corners = 3 if element.startswith("tri") else 4
    corners = nodes[:n_corners]
    # Candidate normals: mean normal, corner normal, coordinate axes
    jac_grid = derivatives(poly, tensor(element, 9))
    normals = np.cross(jac_grid[:, :, 0], jac_grid[:, :, 1])
    mean_n = normals.mean(axis=0)
    candidates = []
    if float(np.linalg.norm(mean_n)) > 1e-12:
        candidates.append(("mean_normal", mean_n / np.linalg.norm(mean_n)))
    c_n = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    if float(np.linalg.norm(c_n)) > 1e-12:
        candidates.append(("corner_normal", c_n / np.linalg.norm(c_n)))
    for name, axis in (
        ("xy_plane", np.array([0.0, 0.0, 1.0])),
        ("xz_plane", np.array([0.0, 1.0, 0.0])),
        ("yz_plane", np.array([1.0, 0.0, 0.0])),
    ):
        candidates.append((name, axis))

    px, py, pz = integer_polynomial(element, nodes)
    pxu, pxv = poly_deriv(px, 0), poly_deriv(px, 1)
    pyu, pyv = poly_deriv(py, 0), poly_deriv(py, 1)
    pzu, pzv = poly_deriv(pz, 0), poly_deriv(pz, 1)
    # Cross product components: (Xu x Xv) = (nx, ny, nz)
    nx = poly_add(poly_mul(pyu, pzv), poly_mul(pzu, pyv), -1)
    ny = poly_add(poly_mul(pzu, pxv), poly_mul(pxu, pzv), -1)
    nz = poly_add(poly_mul(pxu, pyv), poly_mul(pyu, pxv), -1)

    for name, axis in candidates:
        # Rational approximation of axis direction (exact integer dot product)
        scale_int = 10000
        ax = int(round(float(axis[0]) * scale_int))
        ay = int(round(float(axis[1]) * scale_int))
        az = int(round(float(axis[2]) * scale_int))
        if ax == 0 and ay == 0 and az == 0:
            continue
        dot_n = poly_add(
            poly_add(poly_scale(nx, ax), poly_scale(ny, ay)),
            poly_scale(nz, az),
        )
        one_signed = (
            positive_on_domain(element, dot_n, subdivisions=3)
            or positive_on_domain(element, poly_scale(dot_n, -1), subdivisions=3)
        )
        if not one_signed:
            continue
        # Orthonormal basis for plane perpendicular to axis
        unit = np.array([ax, ay, az], dtype=float)
        unit /= np.linalg.norm(unit)
        ref = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(unit, ref))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0])
        bu = np.cross(unit, ref)
        bu /= np.linalg.norm(bu)
        bv = np.cross(unit, bu)
        if _simple_projected_boundary(element, poly, bu, bv):
            return True, f"auxiliary_plane:{name}"
    return False, "auxiliary_plane_inconclusive"


def check_world_validity(element, nodes):
    """Validate world-space regularity and global embedding of an element."""
    nodes = np.asarray(nodes, dtype=float)
    expected = len(NODES[element])
    if nodes.shape != (expected, 3) or not np.all(np.isfinite(nodes)):
        return {
            "status": "rank_deficient",
            "method": "finite_shape_check",
            "js_min": 0.0,
            "js_max": 0.0,
            "js_ratio": float("inf"),
            "max_sv_ratio": float("inf"),
            "rank_proven": False,
        }

    # Distinct required nodes check
    for i in range(expected):
        for j in range(i + 1, expected):
            if float(np.linalg.norm(nodes[i] - nodes[j])) <= 1e-15:
                return {
                    "status": "rank_deficient",
                    "method": "coincident_nodes",
                    "js_min": 0.0,
                    "js_max": 0.0,
                    "js_ratio": float("inf"),
                    "max_sv_ratio": float("inf"),
                    "rank_proven": False,
                }

    poly = polynomial(element, nodes)
    grid = tensor(element, 17)
    jac = derivatives(poly, grid)
    xu = jac[:, :, 0]
    xv = jac[:, :, 1]
    cross = np.cross(xu, xv)
    js_vals = np.linalg.norm(cross, axis=1)
    js_min = float(js_vals.min())
    js_max = float(js_vals.max())
    js_ratio = js_max / js_min if js_min > 0 else float("inf")

    # Singular-value ratio of B = [Xu, Xv]
    g11 = np.sum(xu * xu, axis=1)
    g22 = np.sum(xv * xv, axis=1)
    g12 = np.sum(xu * xv, axis=1)
    trace = g11 + g22
    disc = np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 ** 2)
    root = np.sqrt(disc)
    lam_max = 0.5 * (trace + root)
    lam_min = np.maximum(0.0, 0.5 * (trace - root))
    if float(lam_min.min()) <= 0.0:
        max_sv_ratio = float("inf")
    else:
        max_sv_ratio = float(np.sqrt(lam_max / lam_min).max())

    if js_min <= 1e-15 * max(js_max, 1e-15):
        return {
            "status": "rank_deficient",
            "method": "sampled_zero_area_factor",
            "js_min": js_min,
            "js_max": js_max,
            "js_ratio": js_ratio,
            "max_sv_ratio": max_sv_ratio,
            "rank_proven": False,
        }

    # Try auxiliary-plane embedding certificate (also proves rank 2!)
    certified, cert_method = _auxiliary_plane_certificate(element, nodes, poly)
    if certified:
        return {
            "status": "regular_embedded",
            "method": cert_method,
            "js_min": js_min,
            "js_max": js_max,
            "js_ratio": js_ratio,
            "max_sv_ratio": max_sv_ratio,
            "rank_proven": True,
        }

    # Check exact Js^2 > 0 via Bernstein
    px, py, pz = integer_polynomial(element, nodes)
    pxu, pxv = poly_deriv(px, 0), poly_deriv(px, 1)
    pyu, pyv = poly_deriv(py, 0), poly_deriv(py, 1)
    pzu, pzv = poly_deriv(pz, 0), poly_deriv(pz, 1)
    nx = poly_add(poly_mul(pyu, pzv), poly_mul(pzu, pyv), -1)
    ny = poly_add(poly_mul(pzu, pxv), poly_mul(pxu, pzv), -1)
    nz = poly_add(poly_mul(pxu, pyv), poly_mul(pyu, pxv), -1)
    js_sq = poly_add(
        poly_add(poly_mul(nx, nx), poly_mul(ny, ny)),
        poly_mul(nz, nz),
    )
    rank_proven = positive_on_domain(element, js_sq, subdivisions=2)

    return {
        "status": "unresolved",
        "method": cert_method,
        "js_min": js_min,
        "js_max": js_max,
        "js_ratio": js_ratio,
        "max_sv_ratio": max_sv_ratio,
        "rank_proven": rank_proven,
    }
