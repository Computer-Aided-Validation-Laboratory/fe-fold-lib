"""Build the frozen fe-fold-geometry-v2 catalogue with A0 validity screen."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from . import settings as p
from .basis import swap_order
from .dataset import (
    CAMERA_HEADER,
    CASE_HEADER,
    NODE_HEADER,
    default_dataset,
    digest,
    read_sampling_params,
    write_csv,
    write_json,
    write_json_gz,
)
from .generators import (
    DIRECTIONS,
    NARROW_OVERLAPS,
    QUADRATIC_TYPES,
    V2_QUOTAS,
    generate_cusp_case,
    generate_interior_case,
    generate_lhs_replacement,
    generate_strip_case,
    generate_three_root_case,
)
from .geometry import stream_seed
from .world_validity import check_a0_midside_screen, check_world_validity

AUDIT_HEADER = (
    "case_id element_type population family world_status world_method "
    "js_min js_max js_ratio max_sv_ratio a0_passed a0_worst_edge "
    "a0_worst_utilisation a0_reason warped_corners quad9_centre_offset_m "
    "provenance"
).split()

EXCEPTIONS_HEADER = (
    "source_case_id element_type population family world_status "
    "a0_passed a0_reason disposition"
).split()

METRICS_HEADER = (
    "case_id target_overlap achieved_overlap overlap_px2 union_px2 "
    "world_status a0_worst_utilisation"
).split()


def _audit_row(cid, el, pop, fam, world, screen, provenance):
    return (
        cid,
        el,
        pop,
        fam,
        world["status"],
        world["method"],
        f"{world['js_min']:.12g}",
        f"{world['js_max']:.12g}",
        f"{world['js_ratio']:.12g}",
        f"{world['max_sv_ratio']:.12g}",
        "true" if screen["passed"] else "false",
        screen["worst_edge"],
        f"{screen['worst_utilisation']:.12g}",
        screen["reason"],
        "true" if screen["warped_corners"] else "false",
        f"{screen['quad9_centre_offset_m']:.12g}",
        provenance,
    )


def build_v2_dataset(out_dir, v1_dir=None):
    """Build fe-fold-geometry-v2 in out_dir, auditing and extending v1."""
    v1_dir = Path(v1_dir) if v1_dir else default_dataset("v1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (v1_dir / "cases.csv").open(encoding="utf-8", newline="") as f:
        v1_cases = list(csv.DictReader(f))
    with (v1_dir / "cameras.csv").open(encoding="utf-8", newline="") as f:
        v1_cameras = list(csv.DictReader(f))
    v1_nodes = defaultdict(list)
    with (v1_dir / "nodes.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v1_nodes[row["case_id"]].append((
                int(row["node_index"]),
                float(row["x_m"]),
                float(row["y_m"]),
                float(row["z_m"]),
            ))
    v1_params = read_sampling_params(v1_dir) or {}
    v1_metrics = {}
    with (v1_dir / "case_metrics.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v1_metrics[row["case_id"]] = row

    kept_cases = []
    node_rows = []
    audit_rows = []
    exception_rows = []
    metric_rows = []
    sampling_params = {}
    retained_counts = Counter()

    def _add_case(
        case_row, can_nodes, params, world, screen, target_ov, ach_ov,
        ov_px2, un_px2, provenance, already_opengl=False
    ):
        cid = case_row["case_id"]
        el = case_row["element_type"]
        kept_cases.append(case_row)
        nat_nodes = np.asarray(can_nodes)[swap_order(el)]
        if not already_opengl:
            nat_nodes = nat_nodes * np.array([1.0, -1.0, -1.0])
        for idx, xyz in enumerate(nat_nodes):
            node_rows.append((
                cid,
                idx,
                f"{float(xyz[0]):.17g}",
                f"{float(xyz[1]):.17g}",
                f"{float(xyz[2]):.17g}",
            ))
        if "generator_parameters" in params:
            sampling_params[cid] = params
        else:
            sampling_params[cid] = {
                "generator_parameters": params,
                "ray_generation_seed": int(case_row["generation_seed"]),
                "probe_counts": {},
            }
        fam = case_row["target_family"] or case_row["observed_family"]
        audit_rows.append(
            _audit_row(
                cid, el, case_row["population"], fam, world, screen, provenance
            )
        )
        metric_rows.append((
            cid,
            "" if target_ov is None else f"{target_ov:.12g}",
            "" if ach_ov is None else f"{ach_ov:.12g}",
            "" if ov_px2 is None else f"{ov_px2:.12g}",
            "" if un_px2 is None else f"{un_px2:.12g}",
            world["status"],
            f"{screen['worst_utilisation']:.12g}",
        ))

    # 1. Audit and retain valid v1 cases
    for row in v1_cases:
        cid = row["case_id"]
        el = row["element_type"]
        pop = row["population"]
        fam = row["target_family"] or row["observed_family"]
        nat_pts = np.asarray([r[1:] for r in sorted(v1_nodes[cid])])
        can_pts = nat_pts[swap_order(el)]
        world = check_world_validity(el, can_pts)
        screen = check_a0_midside_screen(el, can_pts, version="v2")
        if world["status"] == "regular_embedded" and screen["passed"]:
            m = v1_metrics.get(cid, {})
            ach = (
                float(m["achieved_overlap"])
                if m.get("achieved_overlap")
                else None
            )
            _add_case(
                row,
                can_pts,
                v1_params.get(cid, {"family": fam}),
                world,
                screen,
                None,
                ach,
                None,
                None,
                "retained_v1",
                already_opengl=True,
            )
            retained_counts[(pop, fam, el)] += 1
        else:
            exception_rows.append((
                cid,
                el,
                pop,
                fam,
                world["status"],
                "true" if screen["passed"] else "false",
                screen["reason"],
                "excluded_v1_replaced",
            ))

    # 2. Expand & replace A-C to quota 82 per family per quadratic type
    for el in QUADRATIC_TYPES:
        for fam in ("A", "B", "C"):
            # First add the 6 narrow-overlap cases
            added = 0
            for ov in NARROW_OVERLAPS:
                for direction in DIRECTIONS:
                    tag = f"{int(round(ov * 10000)):04d}"
                    cid = f"{el}-{fam}-v2-narrow-o{tag}-{direction}"
                    seed = stream_seed("v2", el, fam, ov, direction)
                    res = generate_strip_case(
                        el, fam, ov, direction, added, seed
                    )
                    if res is None:
                        exception_rows.append((
                            cid, el, "manufactured", fam, "unresolved",
                            "false", "generation_shortfall", "shortfall"
                        ))
                        continue
                    cand, world, screen = res
                    row = {
                        "case_id": cid,
                        "element_type": el,
                        "basis_id": el,
                        "node_order_id": "fe-fold-native-v1",
                        "camera_id": "camera-000",
                        "population": "manufactured",
                        "target_family": fam,
                        "observed_family": fam,
                        "classification_method": "Exact strip critical line",
                        "classification_status": "confirmed",
                        "sweep": "narrow_v2",
                        "parent_case_id": "",
                        "requested_direction": direction,
                        "generation_seed": str(seed),
                    }
                    params = {
                        "family": fam,
                        "fold_axis": cand["fold_axis"],
                        "critical_level": cand["critical_level"],
                        "target_overlap": ov,
                        "achieved_overlap": cand["overlap_fraction"],
                    }
                    _add_case(
                        row, cand["nodes"], params, world, screen, ov,
                        cand["overlap_fraction"], cand["overlap_px2"],
                        cand["union_px2"], "generated_v2_narrow"
                    )
                    added += 1

            # Replace rejected v1 A-C cases to reach quota 82
            cur = retained_counts[("manufactured", fam, el)] + added
            need = max(0, V2_QUOTAS[fam] - cur)
            ov_grid = (0.01, 0.05, 0.15, 0.30, 0.50)
            for idx in range(need):
                ov = ov_grid[idx % len(ov_grid)]
                direction = DIRECTIONS[idx % 2]
                cid = f"{el}-{fam}-v2-rep-{idx:03d}-{direction}"
                seed = stream_seed("v2-rep", el, fam, idx)
                res = generate_strip_case(
                    el, fam, ov, direction, idx + 6, seed
                )
                if res is None:
                    exception_rows.append((
                        cid, el, "manufactured", fam, "unresolved",
                        "false", "generation_shortfall", "shortfall"
                    ))
                    continue
                cand, world, screen = res
                row = {
                    "case_id": cid,
                    "element_type": el,
                    "basis_id": el,
                    "node_order_id": "fe-fold-native-v1",
                    "camera_id": "camera-000",
                    "population": "manufactured",
                    "target_family": fam,
                    "observed_family": fam,
                    "classification_method": "Exact strip critical line",
                    "classification_status": "confirmed",
                    "sweep": "replacement_v2",
                    "parent_case_id": "",
                    "requested_direction": direction,
                    "generation_seed": str(seed),
                }
                params = {
                    "family": fam,
                    "fold_axis": cand["fold_axis"],
                    "critical_level": cand["critical_level"],
                    "target_overlap": ov,
                    "achieved_overlap": cand["overlap_fraction"],
                }
                _add_case(
                    row, cand["nodes"], params, world, screen, ov,
                    cand["overlap_fraction"], cand["overlap_px2"],
                    cand["union_px2"], "generated_v2_replacement"
                )

    # 3. Generate D, E, F to quota 20 per family per quadratic type
    for el in QUADRATIC_TYPES:
        for idx in range(V2_QUOTAS["D"]):
            cid = f"{el}-D-v2-{idx:02d}"
            seed = stream_seed("v2-D", el, idx)
            res = generate_cusp_case(el, idx, seed)
            if res is None:
                exception_rows.append((
                    cid, el, "manufactured", "D", "unresolved",
                    "false", "generation_shortfall", "shortfall"
                ))
                continue
            nodes, info, world, screen = res
            row = {
                "case_id": cid,
                "element_type": el,
                "basis_id": el,
                "node_order_id": "fe-fold-native-v1",
                "camera_id": "camera-000",
                "population": "manufactured",
                "target_family": "D",
                "observed_family": "D",
                "classification_method": "Grazing cusp construction",
                "classification_status": "confirmed",
                "sweep": "expansion_v2",
                "parent_case_id": "",
                "requested_direction": "",
                "generation_seed": str(seed),
            }
            _add_case(
                row, nodes, info, world, screen, None, None, None, None,
                "generated_v2_cusp"
            )

        for fam in ("E", "F"):
            for idx in range(V2_QUOTAS[fam]):
                cid = f"{el}-{fam}-v2-{idx:02d}"
                seed = stream_seed(f"v2-{fam}", el, idx)
                res = generate_interior_case(el, fam, idx, seed)
                if res is None:
                    exception_rows.append((
                        cid, el, "manufactured", fam, "unresolved",
                        "false", "generation_shortfall", "shortfall"
                    ))
                    continue
                nodes, info, world, screen = res
                row = {
                    "case_id": cid,
                    "element_type": el,
                    "basis_id": el,
                    "node_order_id": "fe-fold-native-v1",
                    "camera_id": "camera-000",
                    "population": "manufactured",
                    "target_family": fam,
                    "observed_family": fam,
                    "classification_method": "Grazing interior fold",
                    "classification_status": "confirmed",
                    "sweep": "expansion_v2",
                    "parent_case_id": "",
                    "requested_direction": "",
                    "generation_seed": str(seed),
                }
                _add_case(
                    row, nodes, info, world, screen, None, None, None, None,
                    f"generated_v2_{fam.lower()}"
                )

        # Add 5 verified 3-root cases to each of D, E, F per quadratic type
        for fam in ("D", "E", "F"):
            for idx in range(5):
                cid = f"{el}-{fam}-v2-3root-{idx:02d}"
                seed = stream_seed(f"v2-{fam}-3root", el, idx)
                res = generate_three_root_case(el, fam, idx, seed)
                if res is None:
                    exception_rows.append((
                        cid, el, "manufactured", fam, "unresolved",
                        "false", "generation_shortfall_3root", "shortfall"
                    ))
                    continue
                nodes, info, world, screen = res
                row = {
                    "case_id": cid,
                    "element_type": el,
                    "basis_id": el,
                    "node_order_id": "fe-fold-native-v1",
                    "camera_id": "camera-000",
                    "population": "manufactured",
                    "target_family": fam,
                    "observed_family": fam,
                    "classification_method": "Analytic 3-root Whitney cusp",
                    "classification_status": "confirmed",
                    "sweep": "three_root_v2",
                    "parent_case_id": "",
                    "requested_direction": "",
                    "generation_seed": str(seed),
                }
                _add_case(
                    row, nodes, info, world, screen, None, None, None, None,
                    f"generated_v2_{fam.lower()}_3root"
                )

    # 4. Replace rejected LHS draws to reach 1,000 per quadratic type
    lhs_attrition = {}
    for el in QUADRATIC_TYPES:
        cur = retained_counts[("randomized", "unknown_or_mixed", el)]
        need = max(0, V2_QUOTAS["lhs"] - cur)
        seed = stream_seed("v2-lhs", el)
        accepted, rejected = generate_lhs_replacement(el, need, seed)
        lhs_attrition[el] = {
            "retained_v1": cur,
            "generated_v2": len(accepted),
            "rejected_draws": rejected,
        }
        for idx, (nodes, info, world, screen) in enumerate(accepted):
            cid = f"{el}-lhs-v2-{idx:04d}"
            row = {
                "case_id": cid,
                "element_type": el,
                "basis_id": el,
                "node_order_id": "fe-fold-native-v1",
                "camera_id": "camera-000",
                "population": "randomized",
                "target_family": "",
                "observed_family": "unknown_or_mixed",
                "classification_method": "Constrained LHS v2",
                "classification_status": "unresolved",
                "sweep": "lhs_v2",
                "parent_case_id": "",
                "requested_direction": "",
                "generation_seed": str(seed),
            }
            _add_case(
                row, nodes, info, world, screen, None, None, None, None,
                "generated_v2_lhs"
            )

    kept_cases.sort(key=lambda r: r["case_id"])
    case_rows = [
        tuple(row[col] for col in CASE_HEADER) for row in kept_cases
    ]
    cam_rows = [
        tuple(row[col] for col in CAMERA_HEADER) for row in v1_cameras
    ]

    write_csv(out_dir / "cases.csv", CASE_HEADER, case_rows)
    write_csv(out_dir / "nodes.csv", NODE_HEADER, node_rows)
    write_csv(out_dir / "cameras.csv", CAMERA_HEADER, cam_rows)
    write_csv(out_dir / "case_metrics.csv", METRICS_HEADER, metric_rows)
    write_csv(out_dir / "geometry_audit.csv", AUDIT_HEADER, audit_rows)
    write_csv(out_dir / "exceptions.csv", EXCEPTIONS_HEADER, exception_rows)
    write_json_gz(out_dir / "sampling_params.json.gz", sampling_params)

    files = (
        "cases.csv",
        "nodes.csv",
        "cameras.csv",
        "case_metrics.csv",
        "geometry_audit.csv",
        "exceptions.csv",
        "sampling_params.json.gz",
    )
    metadata = {
        "schema_version": 2,
        "release_id": "fe-fold-geometry-v2",
        "master_seed": p.SEED,
        "counts": {
            "cases": len(kept_cases),
            "nodes": len(node_rows),
            "cameras": len(cam_rows),
            "exceptions": len(exception_rows),
        },
        "lhs_attrition": lhs_attrition,
        "sha256": {name: digest(out_dir / name) for name in files},
    }
    write_json(out_dir / "dataset.json", metadata)
    return metadata
