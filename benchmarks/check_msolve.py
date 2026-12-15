"""Compare reported msolve isolating boxes with CGAL on smoke queries."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import tomllib

from fe_fold_lib.cgal import CgalWorker, packet
from fe_fold_lib.msolve import solve
from fe_fold_lib.polynomial import camera_polynomials, equations
from fe_fold_lib.workflow import camera_input, load_geometry, read_csv, select_cases


def main():
    parser = argparse.ArgumentParser()
    for name in ("dataset", "samples", "native", "msolve"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    cases, cameras, nodes = load_geometry(args.dataset)
    profile = tomllib.loads((Path(__file__).resolve().parents[1] / "profiles/smoke.toml").read_text())
    selected = set(select_cases(cases, profile))
    counts = Counter()
    failures = []
    worker = CgalWorker(args.native.resolve(), 5)
    try:
        rows = read_csv(args.samples / "samples.csv.gz")
        for case_id, entries in itertools.groupby(rows, key=lambda row: row["case_id"]):
            if case_id not in selected:
                continue
            element = cases[case_id]["element_type"]
            rotation, offset = camera_input(cameras[cases[case_id]["camera_id"]])
            poly = camera_polynomials(element, nodes[case_id], rotation, offset)
            row = next(row for row in entries if row["probe_class"] == "forward")
            qx, qy = float(row["qx"]), float(row["qy"])
            status, roots, _, _ = worker.solve(packet(element, poly, qx, qy))
            try:
                other, boxes = solve(args.msolve.resolve(), equations(poly, qx, qy), timeout=15)
            except (RuntimeError, ValueError, OSError) as error:
                counts["msolve_error"] += 1
                failures.append((row["sample_id"], str(error)))
                continue
            if status != "resolved" or other != "probabilistic":
                counts["unresolved"] += 1
                failures.append((row["sample_id"], (status, other)))
                continue
            # msolve returns unfiltered global roots. Verify each admissible
            # CGAL root has exactly one overlapping coordinate box.
            matched = []
            for _, (xlo, xhi, ylo, yhi, _, _) in roots:
                candidates = [i for i, ((a, b), (c, d)) in enumerate(boxes)
                              if a <= xhi and b >= xlo and c <= yhi and d >= ylo]
                matched.append(candidates)
            if roots and all(len(items) == 1 for items in matched) and len({items[0] for items in matched}) == len(roots):
                counts["cgal_roots_matched"] += 1
            else:
                counts["box_disagreement"] += 1
                failures.append((row["sample_id"], (len(roots), len(boxes))))
    finally:
        worker.close()
    print(json.dumps(dict(counts=counts, issues=failures), indent=2))


if __name__ == "__main__":
    main()
