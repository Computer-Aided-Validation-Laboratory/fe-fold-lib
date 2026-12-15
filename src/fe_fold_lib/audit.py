"""Independent consistency checks for portable reference output."""

from collections import Counter
from fractions import Fraction
import itertools
import math
import random

from .exchange import reference_records
from .polynomial import MONOMIALS, camera_polynomials, equations
from .workflow import camera_input, load_geometry, read_csv, validate


def reference_sample(geometry, samples, solutions, maximum=200):
    """Validate an archive and independently forward-project sampled roots."""
    size = validate(geometry, samples)["samples"]
    rng = random.Random(20261205)
    selected = set(rng.sample(range(size), min(size, maximum)))
    cases, cameras, nodes = load_geometry(geometry)
    scenario = {}
    for i, row in enumerate(read_csv(samples / "samples.csv.gz")):
        if i in selected:
            scenario[(row["case_id"], row["sample_index"])] = row
    # Include all cases with analytic probes. They exercise exact zero queries.
    for row in read_csv(samples / "samples.csv.gz"):
        if row["probe_class"] == "analytic_cusp":
            scenario[(row["case_id"], row["sample_index"])] = row

    statuses = Counter()
    checked = 0
    from_samples = read_csv(samples / "samples.csv.gz")
    full = next(from_samples, None)
    for row, roots, nearest in reference_records(solutions):
        statuses[row["status"]] += 1
        key = (row["case_id"], int(row["sample_index"]))
        while full and (full["case_id"], int(full["sample_index"])) < key:
            full = next(from_samples, None)
        if not full or (full["case_id"], int(full["sample_index"])) != key:
            raise ValueError(f"Reference has no input sample at {key}")
        full = next(from_samples, None)
        if row["status"] == "resolved":
            if len(roots) != int(row["root_count"]) or bool(roots) != bool(nearest):
                raise ValueError(f"Inconsistent reference root count or nearest root at {key}")
            if roots and (nearest is not roots[0] or
                          any(float(a["depth_m"]) > float(b["depth_m"]) for a, b in itertools.pairwise(roots))):
                raise ValueError(f"Invalid nearest-root policy at {key}")
        query = scenario.get((row["case_id"], row["sample_index"]))
        if query is None or row["certification"] != "certified":
            continue
        case_id = row["case_id"]
        case = cases[case_id]
        camera = cameras[case["camera_id"]]
        rotation, offset = camera_input(camera)
        poly = camera_polynomials(case["element_type"], nodes[case_id], rotation, offset)
        qx, qy = float(query["qx"]), float(query["qy"])
        equations(poly, qx, qy)
        for root in roots:
            x, y = Fraction(float(root["xi"])), Fraction(float(root["eta"]))
            values = [x**i * y**j for i, j in MONOMIALS]
            px, py, z = (sum(a*b for a, b in zip(coefficients, values)) for coefficients in poly)
            if z <= 0 or abs(float(z) - float(root["depth_m"])) > 1e-9:
                raise ValueError(f"Inconsistent reference depth at {key}")
            scale_x = float(camera["focal_length_m"]) / float(camera["pitch_x_m"])
            scale_y = float(camera["focal_length_m"]) / float(camera["pitch_y_m"])
            residual = math.hypot(float(px/z - Fraction(qx))*scale_x, float(py/z - Fraction(qy))*scale_y)
            if residual > 1e-9:
                raise ValueError(f"Forward projection outside tolerance at {key}")
        checked += 1
    return {"statuses": dict(statuses), "forward_projection_checks": checked}


def recompute_reference(geometry, samples, solutions, executable, size=64):
    """Rebuild and resolve a deterministic sample of released systems."""
    import json

    from .cgal import CgalWorker, packet

    count = json.loads((samples / "dataset.json").read_text())["samples"]
    indices = set(random.Random(20261205).sample(range(count), min(size, count)))
    selected = {}
    for index, row in enumerate(read_csv(samples / "samples.csv.gz")):
        if index in indices or row["probe_class"] == "analytic_cusp":
            selected[(row["case_id"], row["sample_index"])] = row
    cases, cameras, nodes = load_geometry(geometry)
    checked = 0
    worker = CgalWorker(executable, 10)
    try:
        for reference, roots, _ in reference_records(solutions):
            case_id = reference["case_id"]
            sample = selected.get((case_id, reference["sample_index"]))
            if sample is None or reference["certification"] != "certified":
                continue
            case = cases[case_id]
            element = case["element_type"]
            rotation, offset = camera_input(cameras[case["camera_id"]])
            poly = camera_polynomials(element, nodes[case_id], rotation, offset)
            status, recomputed, _, _ = worker.solve(packet(element, poly, float(sample["qx"]), float(sample["qy"])))
            if status != "resolved" or len(recomputed) != len(roots):
                raise ValueError(f"Algebraic replay differs for {sample['sample_id']}")
            for (sign, bounds), root in zip(recomputed, roots, strict=True):
                for lo, hi, field in zip(bounds[::2], bounds[1::2], ("xi", "eta", "depth_m")):
                    if abs(float((lo + hi) / 2) - float(root[field])) > 1e-10:
                        raise ValueError(f"Algebraic root differs for {sample['sample_id']}")
                if {-1: "front", 0: "tangent", 1: "back"}[sign] != root["facing"]:
                    raise ValueError(f"Algebraic facing differs for {sample['sample_id']}")
            checked += 1
    finally:
        worker.close()
    return checked
