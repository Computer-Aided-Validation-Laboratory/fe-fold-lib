"""Reconcile CGAL and msolve reference roots and enforce admission."""

from collections import Counter, defaultdict
import csv
import gzip
from math import hypot
from pathlib import Path

from .dataset import write_csv, write_json


def _read_gz_csv(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def match_root_sets(roots_a, roots_b, parent_tol=1e-7, depth_tol=1e-9):
    """One-to-one matching of two root lists in parent coordinates + depth."""
    if len(roots_a) != len(roots_b):
        return False, [], "root_count_mismatch"
    if not roots_a:
        return True, [], "ok"

    used = set()
    matched = []
    for ra in roots_a:
        best_j = None
        best_dist = float("inf")
        for j, rb in enumerate(roots_b):
            if j in used:
                continue
            dist = hypot(ra["xi"] - rb["xi"], ra["eta"] - rb["eta"])
            if dist <= parent_tol and dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j is None:
            return False, [], "unmatched_parent_coords"
        rb = roots_b[best_j]
        if abs(ra["depth_m"] - rb["depth_m"]) > depth_tol:
            return False, [], "depth_mismatch"
        used.add(best_j)
        matched.append((ra, rb, best_dist))

    matched.sort(key=lambda pair: pair[0]["depth_m"])
    # Check for distinct roots with equal depths (unresolved ordering)
    for idx in range(len(matched) - 1):
        d0 = matched[idx][0]["depth_m"]
        d1 = matched[idx + 1][0]["depth_m"]
        if abs(d1 - d0) <= depth_tol:
            return False, matched, "unresolved_depth_tie"
    return True, matched, "ok"


def reconcile_runs(
    primary_dir, secondary_dir, out_dir, parent_tol=1e-7, depth_tol=1e-9
):
    """Reconcile primary (CGAL) and secondary (msolve) solver outputs."""
    primary_dir = Path(primary_dir)
    secondary_dir = Path(secondary_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sol_a = {}
    sid_to_key_a = {}
    for row in _read_gz_csv(primary_dir / "solutions.csv.gz"):
        key = f"{row['case_id']}:{row['sample_index']}"
        sol_a[key] = row
        sid_to_key_a[row["solution_id"]] = key

    sol_b = {}
    sid_to_key_b = {}
    for row in _read_gz_csv(secondary_dir / "solutions.csv.gz"):
        key = f"{row['case_id']}:{row['sample_index']}"
        sol_b[key] = row
        sid_to_key_b[row["solution_id"]] = key

    roots_a = defaultdict(list)
    for row in _read_gz_csv(primary_dir / "roots.csv.gz"):
        key = sid_to_key_a.get(row["solution_id"], row["solution_id"])
        roots_a[key].append({
            "xi": float(row["xi"]),
            "eta": float(row["eta"]),
            "depth_m": float(row["depth_m"]),
            "facing": row.get("facing", ""),
            "residual_px": (
                float(row["residual_px"]) if row.get("residual_px") else 0.0
            ),
        })

    roots_b = defaultdict(list)
    for row in _read_gz_csv(secondary_dir / "roots.csv.gz"):
        key = sid_to_key_b.get(row["solution_id"], row["solution_id"])
        roots_b[key].append({
            "xi": float(row["xi"]),
            "eta": float(row["eta"]),
            "depth_m": float(row["depth_m"]),
            "facing": row.get("facing", ""),
            "residual_px": (
                float(row["residual_px"]) if row.get("residual_px") else 0.0
            ),
        })

    common_ids = sorted(set(sol_a) & set(sol_b))
    outcome_counts = Counter()
    root_hist = Counter()
    case_witnesses = defaultdict(list)
    summary_rows = []
    root_rows = []

    for sid in common_ids:
        ra = sol_a[sid]
        rb = sol_b[sid]
        cid = ra["case_id"]
        st_a = ra["status"]
        st_b = rb["status"]

        if st_a != "resolved" or st_b != "resolved":
            if "timeout" in (st_a, st_b):
                outcome = "timeout"
            elif "unsupported" in (st_a, st_b):
                outcome = "non_isolated"
            elif "unresolved" in (st_a, st_b):
                outcome = "unresolved_ordering"
            else:
                outcome = "backend_error"
            outcome_counts[outcome] += 1
            summary_rows.append((
                cid, sid, st_a, st_b, outcome, "", "", ""
            ))
            continue

        ok, matched, reason = match_root_sets(
            roots_a[sid], roots_b[sid], parent_tol, depth_tol
        )
        if not ok:
            outcome = (
                "unresolved_ordering"
                if reason == "unresolved_depth_tie"
                else "disagreement"
            )
            outcome_counts[outcome] += 1
            summary_rows.append((
                cid, sid, st_a, st_b, outcome, "", "", reason
            ))
            continue

        n_roots = len(matched)
        outcome = "resolved_miss" if n_roots == 0 else "resolved_hit"
        outcome_counts[outcome] += 1
        root_hist[n_roots] += 1
        nearest_id = f"{sid}#0" if n_roots > 0 else ""
        summary_rows.append((
            cid, sid, st_a, st_b, outcome, n_roots, nearest_id, "ok"
        ))
        if n_roots >= 2:
            case_witnesses[cid].append((sid, n_roots))

        for r_idx, (root_p, _, dist) in enumerate(matched):
            root_rows.append((
                cid,
                sid,
                f"{sid}#{r_idx}",
                r_idx,
                f"{root_p['xi']:.17g}",
                f"{root_p['eta']:.17g}",
                f"{root_p['depth_m']:.17g}",
                root_p["facing"],
                f"{root_p['residual_px']:.17g}",
                f"{dist:.3e}",
            ))

    write_csv(
        out_dir / "reconciled_solutions.csv.gz",
        [
            "case_id",
            "sample_id",
            "primary_status",
            "secondary_status",
            "reconciliation_outcome",
            "distinct_root_count",
            "nearest_root_id",
            "detail",
        ],
        summary_rows,
    )
    write_csv(
        out_dir / "reconciled_roots.csv.gz",
        [
            "case_id",
            "sample_id",
            "root_id",
            "depth_rank",
            "xi",
            "eta",
            "depth_m",
            "facing",
            "residual_px",
            "parent_match_dist",
        ],
        root_rows,
    )

    # Case-level admission report
    all_cases = sorted({sol_a[sid]["case_id"] for sid in common_ids})
    admission_rows = []
    for cid in all_cases:
        wits = case_witnesses[cid]
        max_roots = max((n for _, n in wits), default=0)
        best_sid = ""
        if wits:
            best_sid = max(wits, key=lambda item: item[1])[0]
        admitted = max_roots >= 2
        admission_rows.append((
            cid,
            "confirmed_non_injective" if admitted else "no_multiroot_witness",
            max_roots,
            len(wits),
            best_sid,
        ))
    write_csv(
        out_dir / "case_admission.csv",
        [
            "case_id",
            "admission_status",
            "max_distinct_roots",
            "multiroot_ray_count",
            "witness_sample_id",
        ],
        admission_rows,
    )

    summary = {
        "queries_compared": len(common_ids),
        "outcomes": dict(outcome_counts),
        "root_count_histogram": {
            str(k): v for k, v in sorted(root_hist.items())
        },
        "cases_with_multiroot_witness": sum(
            1 for cid in all_cases if case_witnesses[cid]
        ),
        "total_cases": len(all_cases),
    }
    write_json(out_dir / "summary.json", summary)
    return summary
