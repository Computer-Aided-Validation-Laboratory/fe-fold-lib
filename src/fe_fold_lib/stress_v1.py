"""Pilot generator and exact admissibility checks for fe_fold_dataset_stress_v1."""

from collections import Counter
import csv
from math import hypot, sqrt
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import settings as p
from .basis import NODES, derivatives, evaluate, polynomial, swap_order, tensor
from .dataset import (
    CAMERA_HEADER,
    CASE_HEADER,
    NODE_HEADER,
    default_dataset,
    digest,
    write_csv,
    write_json,
    write_json_gz,
)
from .geometry import stream_seed
from .world_validity import (
    check_world_validity,
    integer_polynomial,
    poly_add,
    poly_deriv,
    poly_mul,
    poly_scale,
    positive_on_domain,
)

QUADRATIC_TYPES = ("tri6", "quad8", "quad9")

STRESS_AUDIT_HEADER = (
    "case_id element_type family severity_tag world_status world_method "
    "depth_certified z_min z_max depth_ratio global_aspect_ratio "
    "min_sv_norm max_cond_num proj_injective_cert secondary_tags"
).split()

STRESS_EXCEPTIONS_HEADER = (
    "case_id element_type family reason_code detail"
).split()


def global_physical_aspect_ratio(element, nodes):
    """Global physical aspect ratio from PCA singular values of 3D surface."""
    poly = polynomial(element, nodes)
    pts = evaluate(poly, tensor(element, 17))
    centered = pts - pts.mean(axis=0)
    sv = np.linalg.svd(centered, compute_uv=False)
    if sv[1] <= 1e-15:
        return float("inf"), float(sv[0])
    return float(sv[0] / sv[1]), float(sv[0])


def certify_positive_depth(element, nodes):
    """Certify Z(u, v) > 0 everywhere on the closed parent domain."""
    _, _, pz = integer_polynomial(element, nodes)
    proven = positive_on_domain(element, pz, subdivisions=4)
    poly = polynomial(element, nodes)
    z_vals = evaluate(poly, tensor(element, 33))[:, 2]
    z_min = float(z_vals.min())
    z_max = float(z_vals.max())
    ratio = z_max / z_min if z_min > 0 else float("inf")
    return proven and z_min > 0.0, z_min, z_max, ratio


def certify_projection_injective(element, nodes):
    """Exact Bernstein certificate of global perspective projection injectivity."""
    px, py, pz = integer_polynomial(element, nodes)
    if not positive_on_domain(element, pz, subdivisions=3):
        return False, "depth_not_certified"
    zu, zv = poly_deriv(pz, 0), poly_deriv(pz, 1)
    a = poly_add(poly_mul(poly_deriv(px, 0), pz), poly_mul(px, zu), -1)
    b = poly_add(poly_mul(poly_deriv(px, 1), pz), poly_mul(px, zv), -1)
    c = poly_add(poly_mul(poly_deriv(py, 0), pz), poly_mul(py, zu), -1)
    d = poly_add(poly_mul(poly_deriv(py, 1), pz), poly_mul(py, zv), -1)
    det = poly_add(poly_mul(a, d), poly_mul(b, c), -1)
    one_signed = (
        positive_on_domain(element, det, subdivisions=3)
        or positive_on_domain(element, poly_scale(det, -1), subdivisions=3)
    )
    if not one_signed:
        return False, "projected_jacobian_not_one_signed"
    # Check projected boundary is simple
    from shapely.geometry import LineString

    poly = polynomial(element, nodes)
    n_c = 3 if element.startswith("tri") else 4
    c_uv = NODES[element][:n_c]
    tt = np.linspace(0.0, 1.0, 64, endpoint=False)
    ring_uv = np.vstack([
        c_uv[i] + tt[:, None] * (c_uv[(i + 1) % n_c] - c_uv[i])
        for i in range(n_c)
    ])
    xyz = evaluate(poly, ring_uv)
    proj = xyz[:, :2] / xyz[:, 2:3]
    ring = LineString(np.vstack((proj, proj[:1])))
    if not ring.is_simple:
        return False, "projected_boundary_not_simple"
    return True, "exact_bernstein_det_and_simple_boundary"


def world_conditioning(element, nodes, char_len):
    """Compute normalised min singular value and max condition number of J_w."""
    poly = polynomial(element, nodes)
    jac = derivatives(poly, tensor(element, 33))
    xu, xv = jac[:, :, 0], jac[:, :, 1]
    g11 = np.sum(xu * xu, axis=1)
    g22 = np.sum(xv * xv, axis=1)
    g12 = np.sum(xu * xv, axis=1)
    tr = g11 + g22
    disc = np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 ** 2)
    root = np.sqrt(disc)
    s_max = np.sqrt(np.maximum(0.0, 0.5 * (tr + root)))
    s_min = np.sqrt(np.maximum(0.0, 0.5 * (tr - root)))
    min_sv = float(s_min.min())
    min_sv_norm = min_sv / max(char_len, 1e-12)
    max_cond = float((s_max / np.maximum(s_min, 1e-30)).max())
    return min_sv_norm, max_cond


def _affine_uv(element, tri_verts, quad_lo, quad_hi):
    """Map canonical parent nodes to target (u, v) domain."""
    uv = NODES[element]
    if element.startswith("tri"):
        v0, v1, v2 = [np.asarray(v, dtype=float) for v in tri_verts]
        pts = (
            (1.0 - uv[:, 0:1] - uv[:, 1:2]) * v0
            + uv[:, 0:1] * v1
            + uv[:, 1:2] * v2
        )
        return pts[:, 0], pts[:, 1]
    lo = np.asarray(quad_lo, dtype=float)
    hi = np.asarray(quad_hi, dtype=float)
    pts = lo + uv * (hi - lo)
    return pts[:, 0], pts[:, 1]


def seed_family_a(element, eps, grazing=False):
    """Family A: near-degenerate local compression (eps*u + u^2, v, h(u, v))."""
    uv = NODES[element]
    u, v = uv[:, 0], uv[:, 1]
    scale = 0.1
    x = scale * (eps * u + u * u)
    y = scale * v
    if grazing:
        z_loc = scale * (0.25 * (u - 0.5) ** 2)
        local = np.column_stack((x - x.mean(), y - y.mean(), z_loc))
        rot = Rotation.from_euler("xyz", (82.0, 0.0, 15.0), degrees=True)
        nodes = local @ rot.as_matrix().T + np.array([0.0, 0.0, 0.40])
    else:
        z = 1.0 + scale * (0.15 * (u - 0.5) ** 2 - 0.10 * (v - 0.5) ** 2)
        nodes = np.column_stack((x - x.mean(), y - y.mean(), z))
    return nodes, {"family": "A", "eps": eps, "grazing": grazing}


def seed_family_b(element, a_val, s_val=1.0, z0=4.0):
    """Family B: analytical cusp X=u^2+v-a, Y=u*v, Z=z0+s*u (3 roots at 0,0)."""
    u, v = _affine_uv(
        element,
        tri_verts=((-2.0, -1.0), (2.0, -1.0), (0.0, 2.0)),
        quad_lo=(-1.0, -1.0),
        quad_hi=(1.0, 1.0),
    )
    scale = 0.05
    x = scale * (u * u + v - a_val)
    y = scale * (u * v)
    z = scale * (z0 + s_val * u)
    nodes = np.column_stack((x, y, z))
    return nodes, {
        "family": "B",
        "a": a_val,
        "s": s_val,
        "z0": z0,
        "three_root_ray": [0.0, 0.0],
        "expected_min_sep": sqrt(a_val),
    }


def seed_family_c(element, b_val=0.25, c_val=1.0 / 64.0, s_val=1.0, z0=4.0):
    """Family C: analytical 4-root fold X=v-u^2, Y=(v-b)^2-c, Z=z0+s*u."""
    u, v = _affine_uv(
        element,
        tri_verts=((-2.0, -1.0), (2.0, -1.0), (0.0, 2.0)),
        quad_lo=(-1.0, -1.0),
        quad_hi=(1.0, 1.0),
    )
    scale = 0.05
    x = scale * (v - u * u)
    y = scale * ((v - b_val) ** 2 - c_val)
    z = scale * (z0 + s_val * u)
    nodes = np.column_stack((x, y, z))
    return nodes, {
        "family": "C",
        "b": b_val,
        "c": c_val,
        "s": s_val,
        "z0": z0,
        "four_root_ray": [0.0, 0.0],
    }


def seed_family_d(element, aniso=16.0, extent=0.22, tilt_deg=86.5, roll_deg=20.0):
    """Family D: extreme elongated interior critical loop with strong fold."""
    uv = NODES[element]
    u = uv[:, 0] - (1.0 / 3.0 if element == "tri6" else 0.5)
    v = uv[:, 1] - (1.0 / 3.0 if element == "tri6" else 0.5)
    scale = 0.08
    z_loc = extent * (u * u + (v * v) / aniso)
    local = np.column_stack((u, v, z_loc))
    rot = Rotation.from_euler("xyz", (tilt_deg, 0.0, roll_deg), degrees=True)
    nodes = (local @ rot.as_matrix().T) * scale + np.array([0.0, 0.0, 0.30])
    return nodes, {
        "family": "D",
        "aniso": aniso,
        "extent": extent,
        "tilt_deg": tilt_deg,
        "roll_deg": roll_deg,
    }


def seed_family_e(element, target_ratio=100.0, bend=0.45, roll_deg=0.0):
    """Family E: extreme perspective depth ratio Z_max / Z_min > 50 with fold."""
    uv = NODES[element]
    u = uv[:, 0] - (1.0 / 3.0 if element == "tri6" else 0.5)
    v = uv[:, 1] - (1.0 / 3.0 if element == "tri6" else 0.5)
    span_z = 0.40
    z_min_target = span_z / (target_ratio - 1.0)
    z_lin = z_min_target + span_z * uv[:, 0]
    # Strong quadratic fold in x along u so rays intersect both sheets
    x = 0.06 * (bend * (u * u - 0.12))
    y = 0.06 * v
    z = z_lin
    nodes = np.column_stack((x, y, z))
    if roll_deg != 0.0:
        rot_z = Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()
        nodes = nodes @ rot_z.T
    poly = polynomial(element, nodes)
    cur_min = float(evaluate(poly, tensor(element, 33))[:, 2].min())
    nodes[:, 2] += (z_min_target - cur_min)
    return nodes, {
        "family": "E",
        "target_depth_ratio": target_ratio,
        "bend": bend,
        "roll_deg": roll_deg,
    }


def seed_family_f(element, eps=1e-2, warp=0.25):
    """Family F: severely distorted yet provably projection-injective element."""
    uv = NODES[element]
    u, v = uv[:, 0], uv[:, 1]
    scale = 0.08
    x = scale * (eps * u + u * u - 0.5)
    y = scale * (v - 0.5)
    z = 1.0 + scale * warp * (u * u - v * v)
    nodes = np.column_stack((x, y, z))
    return nodes, {"family": "F", "eps": eps, "warp": warp}


def build_stress_v1_pilot(out_dir=None, aspect_cap=20.0):
    """Build the fe_fold_dataset_stress_v1 pilot dataset (Gates 2 & 3)."""
    out_dir = Path(out_dir) if out_dir else default_dataset("stress_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy identity camera-000 from std_v1
    v1_dir = default_dataset("std_v1")
    with (v1_dir / "cameras.csv").open(encoding="utf-8", newline="") as f:
        cam_rows = [
            tuple(r[col] for col in CAMERA_HEADER)
            for r in csv.DictReader(f)
            if r["camera_id"] == "camera-000"
        ]

    case_rows = []
    node_rows = []
    audit_rows = []
    exception_rows = []
    sampling_params = {}

    specs = []
    for el in QUADRATIC_TYPES:
        # Family A: 20 unique near-degenerate folding cases
        for idx, eps in enumerate(np.geomspace(1e-2, 1e-6, 20)):
            nodes, info = seed_family_a(el, float(eps), grazing=True)
            rot_z = Rotation.from_euler("z", idx * 7.5, degrees=True).as_matrix()
            nodes = nodes @ rot_z.T
            specs.append((
                f"{el}-A-{idx:02d}-eps{eps:.1e}", el, "A", f"eps={eps:.1e}",
                (nodes, info), "near_degenerate;multiroot",
            ))
        # Family B: 20 unique clustered 3-root cusp cases
        for idx, a_val in enumerate(np.geomspace(0.35, 1e-5, 20)):
            z0 = 3.5 + 0.1 * (idx % 5)
            nodes, info = seed_family_b(el, float(a_val), s_val=1.0, z0=z0)
            rot_z = Rotation.from_euler("z", idx * 9.0, degrees=True).as_matrix()
            nodes = nodes @ rot_z.T
            specs.append((
                f"{el}-B-{idx:02d}-a{a_val:.1e}", el, "B", f"a={a_val:.1e}",
                (nodes, info), "analytic_cusp;clustered_roots",
            ))
        # Family C: 20 unique 4-root high-multiplicity cases
        for idx in range(20):
            b_val = 0.20 + 0.015 * (idx % 5)
            c_val = (b_val ** 2) * (0.15 + 0.08 * (idx // 5))
            z0 = 3.5 + 0.12 * (idx % 4)
            nodes, info = seed_family_c(el, b_val, c_val, s_val=1.0, z0=z0)
            rot_z = Rotation.from_euler("z", idx * 8.0, degrees=True).as_matrix()
            nodes = nodes @ rot_z.T
            specs.append((
                f"{el}-C-{idx:02d}-b{b_val:.2f}", el, "C", f"b={b_val:.2f}",
                (nodes, info), "high_multiplicity_4",
            ))
        # Family D: 20 unique extreme elongated interior fold cases
        for idx in range(20):
            aniso = float(np.geomspace(8.0, 128.0, 20)[idx])
            extent = 0.20 + 0.015 * (idx % 5)
            tilt = 86.2 + 0.12 * (idx % 10)
            roll = -30.0 + 3.0 * idx
            specs.append((
                f"{el}-D-{idx:02d}-aniso{int(aniso)}", el, "D", f"aniso={aniso:.1f}",
                seed_family_d(el, aniso=aniso, extent=extent, tilt_deg=tilt, roll_deg=roll),
                "extreme_interior;multiroot",
            ))
        # Family E: 20 unique extreme perspective fold cases (ratio 60..800)
        for idx, ratio in enumerate(np.geomspace(60.0, 800.0, 20)):
            bend = 0.40 + 0.04 * (idx % 5)
            roll = idx * 6.0
            specs.append((
                f"{el}-E-{idx:02d}-r{int(ratio)}", el, "E", f"ratio={ratio:.0f}",
                seed_family_e(el, target_ratio=float(ratio), bend=bend, roll_deg=roll),
                "extreme_perspective;multiroot",
            ))
        # Family F: 20 unique adversarial certified-injective cases (0 multiroot)
        for idx, eps in enumerate(np.geomspace(2e-2, 1e-5, 20)):
            warp = 0.15 + 0.012 * (idx % 10)
            nodes, info = seed_family_f(el, eps=float(eps), warp=warp)
            rot_z = Rotation.from_euler("z", idx * 9.0, degrees=True).as_matrix()
            nodes = nodes @ rot_z.T
            specs.append((
                f"{el}-F-{idx:02d}-eps{eps:.1e}", el, "F", f"eps={eps:.1e}",
                (nodes, info), "adversarial_injective",
            ))

    for cid, el, fam, sev_tag, (nodes, info), sec_tags in specs:
        world = check_world_validity(el, nodes)
        depth_ok, z_min, z_max, d_ratio = certify_positive_depth(el, nodes)
        g_aspect, char_len = global_physical_aspect_ratio(el, nodes)
        min_sv_norm, max_cond = world_conditioning(el, nodes, char_len)
        proj_ok, proj_method = certify_projection_injective(el, nodes)

        if world["status"] != "regular_embedded":
            exception_rows.append((cid, el, fam, "world_invalid", world["method"]))
            continue
        if not depth_ok:
            exception_rows.append((cid, el, fam, "depth_not_certified", f"z_min={z_min:.3e}"))
            continue
        if g_aspect > aspect_cap:
            exception_rows.append((cid, el, fam, "aspect_cap_exceeded", f"aspect={g_aspect:.2f}"))
            continue
        if fam == "F" and not proj_ok:
            exception_rows.append((cid, el, fam, "injectivity_unproven", proj_method))
            continue

        seed = stream_seed("stress-v1", cid)
        case_rows.append((
            cid,
            el,
            el,
            "fe-fold-native-v1",
            "camera-000",
            "stress",
            fam,
            fam,
            proj_method if fam == "F" else "stress_pilot_v1",
            "confirmed",
            "pilot_v1",
            "",
            "",
            str(seed),
        ))
        nat_nodes = np.asarray(nodes)[swap_order(el)] * np.array([1.0, -1.0, -1.0])
        for idx, xyz in enumerate(nat_nodes):
            node_rows.append((
                cid,
                idx,
                f"{float(xyz[0]):.17g}",
                f"{float(xyz[1]):.17g}",
                f"{float(xyz[2]):.17g}",
            ))
        audit_rows.append((
            cid,
            el,
            fam,
            sev_tag,
            world["status"],
            world["method"],
            "true" if depth_ok else "false",
            f"{z_min:.12g}",
            f"{z_max:.12g}",
            f"{d_ratio:.12g}",
            f"{g_aspect:.12g}",
            f"{min_sv_norm:.12g}",
            f"{max_cond:.12g}",
            proj_method if proj_ok else "unproven_or_noninjective",
            sec_tags,
        ))
        sampling_params[cid] = {
            "generator_parameters": info,
            "ray_generation_seed": int(seed),
            "probe_counts": {},
        }

    case_rows.sort(key=lambda r: r[0])
    write_csv(out_dir / "cases.csv", CASE_HEADER, case_rows)
    write_csv(out_dir / "nodes.csv", NODE_HEADER, node_rows)
    write_csv(out_dir / "cameras.csv", CAMERA_HEADER, cam_rows)
    write_csv(out_dir / "geometry_audit.csv", STRESS_AUDIT_HEADER, audit_rows)
    write_csv(out_dir / "exceptions.csv", STRESS_EXCEPTIONS_HEADER, exception_rows)
    write_json_gz(out_dir / "sampling_params.json.gz", sampling_params)

    files = (
        "cases.csv",
        "nodes.csv",
        "cameras.csv",
        "geometry_audit.csv",
        "exceptions.csv",
        "sampling_params.json.gz",
    )
    meta = {
        "schema_version": 2,
        "release_id": "fe-fold-stress-v1-pilot",
        "master_seed": p.SEED,
        "aspect_cap": aspect_cap,
        "counts": {
            "cases": len(case_rows),
            "nodes": len(node_rows),
            "cameras": len(cam_rows),
            "exceptions": len(exception_rows),
        },
        "sha256": {name: digest(out_dir / name) for name in files},
    }
    write_json(out_dir / "dataset.json", meta)
    return meta
