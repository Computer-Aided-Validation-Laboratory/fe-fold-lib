"""Validation and numerical solving on standalone dataset tables."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import itertools
import json
from pathlib import Path
import sys
import time
import tomllib

import numpy as np

from .basis import reverse_native, swap_order
from .dataset import (
    SAMPLE_HEADER,
    digest,
    read_sampling_params,
    write_csv,
    write_json,
)
from .newton import rays_oracle
from .polynomial import camera_polynomials, equations


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def load_geometry(dataset):
    cases = {row["case_id"]: row for row in read_csv(dataset / "cases.csv")}
    cameras = {row["camera_id"]: row for row in read_csv(dataset / "cameras.csv")}
    nodes = defaultdict(list)
    for row in read_csv(dataset / "nodes.csv"):
        coordinates = nodes[row["case_id"]]
        if int(row["node_index"]) != len(coordinates):
            raise ValueError(f"Nonsequential node index for {row['case_id']}")
        coordinates.append(tuple(float(row[f"{axis}_m"]) for axis in "xyz"))
    return cases, cameras, nodes


def camera_input(camera):
    rotation = [[float(camera[f"r{i}{j}"]) for j in range(3)] for i in range(3)]
    offset = [float(camera[f"t{axis}_m"]) for axis in "xyz"]
    return rotation, offset


def verify_hashes(directory, hashes):
    for name, expected in hashes.items():
        if digest(directory / name) != expected:
            raise ValueError(f"Hash mismatch for {directory / name}")


def load_generator_parameters(dataset):
    params = read_sampling_params(dataset)
    if params is not None:
        return {
            case_id: entry["generator_parameters"]
            for case_id, entry in params.items()
        }
    manifest = json.loads((dataset / "source_manifest.json").read_text())
    return {
        case["case_id"]: case["generator_parameters"]
        for case in manifest["cases"]
    }


def validate(dataset, samples=None):
    geometry_meta = json.loads((dataset / "dataset.json").read_text())
    verify_hashes(dataset, geometry_meta["sha256"])
    cases, cameras, nodes = load_geometry(dataset)
    params = read_sampling_params(dataset)
    manifest_path = dataset / "source_manifest.json"
    if params is not None:
        if set(cases) != set(nodes) or set(cases) != set(params):
            raise ValueError("Geometry case keys differ from sampling params")
    elif manifest_path.is_file():
        snapshot = json.loads(manifest_path.read_text())
        source_cases = {row["case_id"]: row for row in snapshot["cases"]}
        if set(cases) != set(nodes) or cases.keys() != source_cases.keys():
            raise ValueError("Geometry case keys differ from source catalogue")
        for case_id in cases:
            expected_nodes = [tuple(n) for n in source_cases[case_id]["nodes"]]
            if nodes[case_id] != expected_nodes:
                raise ValueError(f"Frozen nodes changed for {case_id}")
    elif set(cases) != set(nodes):
        raise ValueError("Geometry case keys differ from nodes table")
    for case_id, case in cases.items():
        camera = cameras[case["camera_id"]]
        rotation, offset = camera_input(camera)
        camera_polynomials(
            case["element_type"], nodes[case_id], rotation, offset
        )
    if samples is None:
        return {"cases": len(cases)}
    sample_meta = json.loads((samples / "dataset.json").read_text())
    if sample_meta["source_manifest_sha256"] != geometry_meta["source_manifest_sha256"]:
        raise ValueError("Sample and geometry manifests refer to different snapshots")
    verify_hashes(samples, sample_meta["sha256"])
    verify_hashes(samples, {row["file"]: row["sha256"] for row in sample_meta["checkpoints"].values()})
    count = 0
    class_counts = Counter()
    seen = set()
    with gzip.open(samples / "samples.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != SAMPLE_HEADER:
            raise ValueError("Unexpected sample table header")
        for case_id, entries in itertools.groupby(reader, key=lambda row: row["case_id"]):
            if case_id in seen or case_id not in cases:
                raise ValueError(f"Invalid sample case key {case_id}")
            seen.add(case_id)
            case = cases[case_id]
            rotation, offset = camera_input(cameras[case["camera_id"]])
            poly = camera_polynomials(case["element_type"], nodes[case_id], rotation, offset)
            with gzip.open(samples / sample_meta["checkpoints"][case_id]["file"], "rt", encoding="utf-8") as checkpoint:
                frozen = json.load(checkpoint)
            size = 0
            for index, (row, ray, probe_class) in enumerate(zip(entries, frozen["rays"], frozen["strategies"], strict=True)):
                q = (float(row["qx"]), float(row["qy"]))
                identifier = f"{sample_meta['profile']}:{case_id}:{probe_class}:{index:04d}"
                if (int(row["sample_index"]) != index or row["sample_id"] != identifier
                        or q != tuple(ray) or row["probe_class"] != probe_class
                        or not np.isfinite(q).all()):
                    raise ValueError(f"Sample does not match checkpoint: {row['sample_id']}")
                if index == 0:
                    equations(poly, *q)
                size += 1
                class_counts[probe_class] += 1
            if size != (128 if case["population"] == "randomized" else 1024):
                raise ValueError(f"Unexpected sample budget for {case_id}")
            count += size
    if seen != cases.keys() or count != sample_meta["samples"] or class_counts != sample_meta["probe_counts"]:
        raise ValueError("Incomplete sample inventory")
    return {"cases": len(cases), "samples": count}


def select_cases(cases, profile):
    cap = profile.get("cases_per_stratum")
    counters = Counter()
    for case_id, case in cases.items():
        stratum = (case["element_type"], case["population"], case["target_family"])
        if cap is None or counters[stratum] < cap:
            counters[stratum] += 1
            yield case_id


def select_samples(rows, cap):
    if cap is None or len(rows) <= cap:
        return rows
    required = [row for row in rows if row["probe_class"] == "analytic_cusp"]
    by_class = defaultdict(list)
    for row in rows:
        if row["probe_class"] != "analytic_cusp":
            by_class[row["probe_class"]].append(row)
    for candidates in itertools.zip_longest(*by_class.values()):
        for candidate in candidates:
            if candidate is not None and len(required) < cap:
                required.append(candidate)
        if len(required) >= cap:
            break
    return sorted(required, key=lambda row: int(row["sample_index"]))


def newton_case(task):
    case, world_nodes, camera, parameters, rows = task
    element = case["element_type"]
    rotation, offset = camera_input(camera)
    legacy = (np.asarray(world_nodes)[swap_order(element)] @ np.asarray(rotation).T + offset) * (1, -1, -1)
    q = np.asarray([(float(row["qx"]), float(row["qy"])) for row in rows])
    parameters = dict(parameters, focal_px=float(camera["focal_length_m"]) / float(camera["pitch_x_m"]))
    answers = rays_oracle(element, legacy, q, [row["probe_class"] for row in rows], parameters)
    solutions = []
    roots = []
    for row, answer in zip(rows, answers, strict=True):
        solution_id = f"newton-v1:{row['case_id']}:{row['sample_index']}"
        values = answer["roots"]
        resolved = values is not None
        # A close depth pair or near-tangent root makes a numerical nearest
        # decision ambiguous, even when multistart has stabilized.
        issues = answer["issues"]
        nearest = 0 if values and not issues else None
        status = "resolved" if resolved and not issues else "unresolved"
        solutions.append((solution_id, row["case_id"], row["sample_index"], "newton-v1",
                          status, "numerical" if resolved else "none",
                          len(values) if status == "resolved" else None, nearest, " | ".join(issues)))
        for index, value in enumerate(values or ()):
            xi, eta = reverse_native(element, np.array([value["xi"], value["eta"]]))
            cosine = value["facing_cosine"]
            facing = "uncertain" if abs(cosine) <= 1e-10 else ("front" if cosine > 0 else "back")
            roots.append((solution_id, index, xi, eta, value["depth"], facing,
                          value["reprojection_error_px"], None))
    return solutions, roots


def solve_newton(dataset, samples, out, profile_path, workers):
    with profile_path.open("rb") as stream:
        profile = tomllib.load(stream)
    if (out / "run.json").exists():
        raise ValueError(f"Solver run already exists at {out}")
    cases, cameras, nodes = load_geometry(dataset)
    selected = set(select_cases(cases, profile))
    parameters = load_generator_parameters(dataset)

    def tasks():
        rows = read_csv(samples / "samples.csv.gz")
        for case_id, entries in itertools.groupby(rows, key=lambda row: row["case_id"]):
            if case_id in selected:
                case = cases[case_id]
                yield (case, nodes[case_id], cameras[case["camera_id"]], parameters[case_id],
                       select_samples(list(entries), profile.get("samples_per_case")))

    solution_rows = []
    root_rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for solutions, roots in pool.map(newton_case, tasks()):
            solution_rows.extend(solutions)
            root_rows.extend(roots)
    write_csv(out / "solvers.csv", "solver_id name version source_revision configuration_id arithmetic certification_policy".split(),
              [("newton-v1", "multistart Newton", 1, None, "legacy-grids-v1", "f64", "numerical")])
    write_csv(out / "solutions.csv", "solution_id case_id sample_index solver_id status certification root_count nearest_root_index issue_code".split(), solution_rows)
    write_csv(out / "roots.csv", "solution_id root_index xi eta depth_m facing residual_px multiplicity".split(), root_rows)
    counts = dict(Counter(row[4] for row in solution_rows))
    write_json(out / "run.json", dict(profile=profile, solver_id="newton-v1", counts=counts,
               samples_sha256=digest(samples / "samples.csv.gz")))
    return counts


def start_cgal_worker(executable, timeout):
    from .cgal import CgalWorker
    global _cgal_worker
    _cgal_worker = CgalWorker(executable, timeout)


def cgal_case(task):
    from fractions import Fraction
    from time import perf_counter_ns

    from .cgal import packet
    from .polynomial import MONOMIALS

    case, world_nodes, camera, rows, chunk, run_id, benchmark = task
    if chunk.is_file():
        data = json.loads(chunk.read_text())
        if (data["run_id"] != run_id
                or [row[2] for row in data["solutions"]] != [row["sample_index"] for row in rows]
                or sum(data["counts"].values()) != len(rows)):
            raise ValueError(f"Checkpoint differs from planned queries for {chunk}")
        return Counter(data["counts"])
    case_id = case["case_id"]
    element = case["element_type"]
    rotation, offset = camera_input(camera)
    setup_begin = perf_counter_ns()
    poly = camera_polynomials(element, world_nodes, rotation, offset)
    setup_ns = perf_counter_ns() - setup_begin
    counts = Counter()
    solution_rows = []
    root_rows = []
    interval_rows = []
    timings = []
    for row in rows:
        index = row["sample_index"]
        qx, qy = float(row["qx"]), float(row["qy"])
        start = perf_counter_ns()
        payload = packet(element, poly, qx, qy)
        construct_ns = perf_counter_ns() - start
        status, entries, kernel_ns, native_ns = _cgal_worker.solve(payload)
        transport_ns = perf_counter_ns() - start - construct_ns
        solution_id = f"cgal-5.6-v1:{case_id}:{index}"
        issues = {"unresolved": "depth_order_or_interval_tolerance",
                  "unsupported": "zero_equation_or_common_factor", "timeout": "timeout",
                  "error": "native_error"}
        issue = issues.get(status)
        for root_index, (sign, bounds) in enumerate(entries):
            _, _, _, _, dlo, dhi = bounds
            xi, eta, depth = (float((a + b) / 2) for a, b in zip(bounds[::2], bounds[1::2]))
            x, y = Fraction(xi), Fraction(eta)
            powers = [x**i * y**j for i, j in MONOMIALS]
            px, py, z = (sum(c*m for c, m in zip(axis, powers)) for axis in poly)
            residual = None
            if z:
                dx = float(px/z - Fraction(qx)) * float(camera["focal_length_m"]) / float(camera["pitch_x_m"])
                dy = float(py/z - Fraction(qy)) * float(camera["focal_length_m"]) / float(camera["pitch_y_m"])
                error = float(np.hypot(dx, dy))
                if np.isfinite(error):
                    residual = error
            if (residual is None or residual > 1e-9
                    or max(abs(Fraction(depth) - dlo), abs(Fraction(depth) - dhi)) > Fraction(1, 10**9)):
                status, issue = "unresolved", "approximation_tolerance"
            facing = {-1: "front", 0: "tangent", 1: "back"}[sign]
            root_rows.append((solution_id, root_index, xi, eta, depth, facing, residual, None))
            interval_rows.append((solution_id, root_index, *(v for bound in bounds
                                                               for v in (bound.numerator, bound.denominator))))
        counts[status] += 1
        resolved = status == "resolved"
        solution_rows.append((solution_id, case_id, index, "cgal-5.6-v1", status,
                              "certified" if resolved else "none",
                              len(entries) if resolved or status == "unresolved" else None,
                              0 if resolved and entries else None, issue))
        if benchmark:
            timings.append((case_id, index, status, setup_ns, construct_ns, kernel_ns, native_ns, transport_ns))
        setup_ns = 0
    write_json(chunk, dict(run_id=run_id, counts=counts, solutions=solution_rows,
                           roots=root_rows, intervals=interval_rows, timings=timings))
    return counts


def solve_cgal(
    dataset,
    samples,
    out,
    profile_path,
    executable,
    timeout,
    workers=1,
    benchmark=False,
    perf_dir=None,
):
    import hashlib

    with profile_path.open("rb") as stream:
        profile = tomllib.load(stream)
    cases, cameras, nodes = load_geometry(dataset)
    selected = set(select_cases(cases, profile))
    config = dict(profile=profile, solver_id="cgal-5.6-v1", timeout_seconds=timeout, benchmark=benchmark,
                  executable_sha256=digest(executable), samples_sha256=digest(samples / "samples.csv.gz"),
                  geometry_sha256=digest(dataset / "dataset.json"),
                  source_sha256={name: digest(Path(__file__).with_name(name))
                                 for name in ("workflow.py", "cgal.py", "polynomial.py")})
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    pending = out / "configuration.json"
    if pending.exists() and json.loads(pending.read_text()) != config:
        raise ValueError(f"Output directory already belongs to another solver configuration: {out}")
    write_json(pending, config)
    chunks = {case_id: out / "checkpoints" / f"{case_id}.json" for case_id in sorted(selected)}

    def tasks():
        rows = read_csv(samples / "samples.csv.gz")
        for case_id, entries in itertools.groupby(rows, key=lambda row: row["case_id"]):
            if case_id in selected:
                case = cases[case_id]
                yield (case, nodes[case_id], cameras[case["camera_id"]],
                       select_samples(list(entries), profile.get("samples_per_case")),
                       chunks[case_id], run_id, benchmark)

    counts = Counter()
    total_cases = len(selected)
    completed = 0
    t_start = time.monotonic()
    last_log = t_start

    def _log_progress(force=False):
        nonlocal last_log
        now = time.monotonic()
        if not force and now - last_log < 2.0:
            return
        last_log = now
        elapsed = now - t_start
        pct = 100.0 * completed / total_cases if total_cases else 100.0
        rays_done = sum(counts.values())
        print(
            f"[cgal] {completed}/{total_cases} cases ({pct:.1f}%) "
            f"| {rays_done:,} rays | {elapsed:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    if workers == 1:
        start_cgal_worker(executable, timeout)
        try:
            for task in tasks():
                counts.update(cgal_case(task))
                completed += 1
                _log_progress()
        finally:
            _cgal_worker.close()
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=start_cgal_worker,
                                 initargs=(executable, timeout)) as pool:
            # Bound submitted work to keep the complete sample CSV off the heap.
            pending_tasks = set()
            from concurrent.futures import FIRST_COMPLETED, wait
            for task in tasks():
                pending_tasks.add(pool.submit(cgal_case, task))
                if len(pending_tasks) >= workers * 2:
                    done, pending_tasks = wait(pending_tasks, return_when=FIRST_COMPLETED)
                    for future in done:
                        counts.update(future.result())
                        completed += 1
                    _log_progress()
            for future in pending_tasks:
                counts.update(future.result())
                completed += 1
                _log_progress()
    _log_progress(force=True)

    def output_rows(table):
        for chunk in chunks.values():
            yield from json.loads(chunk.read_text())[table]

    write_csv(out / "solvers.csv", "solver_id name version source_revision configuration_id arithmetic certification_policy".split(),
              [("cgal-5.6-v1", "CGAL Algebraic Kernel", "5.6", config["executable_sha256"], run_id,
                "exact integer and rational", "exact admissibility and disjoint depth intervals")])
    write_csv(out / "solutions.csv.gz", "solution_id case_id sample_index solver_id status certification root_count nearest_root_index issue_code".split(), output_rows("solutions"))
    write_csv(out / "roots.csv.gz", "solution_id root_index xi eta depth_m facing residual_px multiplicity".split(), output_rows("roots"))
    intervals_header = ["solution_id", "root_index"] + [
        f"{axis}_{side}_{part}" for axis in ("xi", "eta", "depth") for side in ("lo", "hi") for part in ("num", "den")
    ]
    write_csv(out / "root_intervals.csv.gz", intervals_header, output_rows("intervals"))
    if benchmark or perf_dir is not None:
        timing_header = (
            "case_id sample_index status setup_ns coefficient_ns "
            "kernel_ns native_ns transport_ns"
        ).split()
        if benchmark:
            write_csv(out / "timings.csv", timing_header, output_rows("timings"))
        if perf_dir is not None:
            timings_gz = perf_dir / "timings.csv.gz"
            write_csv(timings_gz, timing_header, output_rows("timings"))
            write_json(
                perf_dir / "perf.json",
                dict(
                    solver_id="cgal-5.6-v1",
                    run_id=run_id,
                    workers=workers,
                    counts=dict(counts),
                    executable_sha256=config["executable_sha256"],
                    timings_sha256=digest(timings_gz),
                ),
            )
    write_json(out / "run.json", dict(config, counts=dict(counts), run_id=run_id, workers=workers))
    return dict(counts)
