"""Time fresh-kernel passes over the same prebuilt, warmed-up workload."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import tomllib

import numpy as np

from fe_fold_lib.cgal import CgalWorker, packet
from fe_fold_lib.polynomial import camera_polynomials
from fe_fold_lib.workflow import camera_input, load_geometry, read_csv, select_cases, select_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=Path(__file__).with_name("representative.toml"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=5)
    args = parser.parse_args()
    profile = tomllib.loads(args.profile.read_text())
    cases, cameras, nodes = load_geometry(args.dataset)
    selected = set(select_cases(cases, profile))
    packets = []
    for case_id, rows in itertools.groupby(read_csv(args.samples / "samples.csv.gz"), key=lambda r: r["case_id"]):
        if case_id in selected:
            element = cases[case_id]["element_type"]
            rotation, offset = camera_input(cameras[cases[case_id]["camera_id"]])
            poly = camera_polynomials(element, nodes[case_id], rotation, offset)
            for row in select_samples(list(rows), profile.get("samples_per_case")):
                packets.append(packet(element, poly, float(row["qx"]), float(row["qy"])))
    repeats = []
    for _ in range(args.repeats):
        worker = CgalWorker(args.native.resolve(), args.timeout)
        try:
            for index in np.linspace(0, len(packets) - 1, 24, dtype=int):
                worker.solve(packets[index])
            timings = [worker.solve(system) for system in packets]
        finally:
            worker.close()
        count = Counter(result[0] for result in timings)
        distribution = {}
        for i, label in ((2, "solve_ms"), (3, "native_ms")):
            values = [row[i] / 1e6 for row in timings if row[i] > 0]
            distribution[label] = dict(zip(("p50", "p90", "p95", "p99"),
                                           np.percentile(values, (50, 90, 95, 99)).tolist())) if values else {}
        repeats.append(dict(statuses=count, **distribution))
    print(json.dumps(dict(systems=len(packets), repeats=repeats), indent=2))


if __name__ == "__main__":
    main()
