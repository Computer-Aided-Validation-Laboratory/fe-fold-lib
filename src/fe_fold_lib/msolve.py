"""Optional msolve CLI adapter for characteristic-zero smoke comparisons."""

from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from .polynomial import MONOMIALS

_DYADIC = re.compile(r"(-?\d+)\s*/\s*2\^(\d+)")
_RATIONAL = re.compile(r"(-?\d+)\s*/\s*(\d+)")


def _expression(coefficients):
    terms = []
    for coefficient, (x, y) in zip(coefficients, MONOMIALS, strict=True):
        if coefficient:
            pieces = [str(coefficient)]
            for axis, exponent in (("x", x), ("y", y)):
                if exponent:
                    pieces.append(axis if exponent == 1 else f"{axis}^{exponent}")
            terms.append("*".join(pieces))
    return "+".join(terms).replace("+-", "-") or "0"


def parse_output(text):
    text = _DYADIC.sub(r'"\1@\2"', text.strip().removesuffix(":"))
    text = _RATIONAL.sub(r'"\1/\2"', text)
    result = json.loads(text)
    if result == [-1]:
        return "empty", []
    if result[0] == 1:
        return "positive_dimensional", []
    if result[0] != 0 or len(result) != 2 or len(result[1]) != 2:
        raise ValueError("Unrecognized msolve output")
    boxes = []

    def exact(token):
        if isinstance(token, str) and "@" in token:
            numerator, exponent = map(int, token.split("@"))
            return Fraction(numerator, 2**exponent)
        if not isinstance(token, (str, int)):
            raise ValueError("Expected an exact msolve interval endpoint")
        return Fraction(token)

    for box in result[1][1]:
        if len(box) != 2:
            raise ValueError("Expected a two-coordinate msolve isolating box")
        bounds = tuple(tuple(map(exact, interval)) for interval in box)
        if any(len(interval) != 2 or interval[0] > interval[1] for interval in bounds):
            raise ValueError("Invalid msolve isolating interval")
        boxes.append(bounds)
    return "probabilistic", boxes


def solve(executable, coefficients, timeout=30):
    """Return exact dyadic bounds reported by the CLI, with solver status."""
    if any(not any(row) for row in coefficients):
        return "unsupported", []
    with tempfile.TemporaryDirectory(prefix="fe-fold-msolve-") as directory:
        source = Path(directory) / "system.txt"
        result = Path(directory) / "roots.txt"
        source.write_text("x,y\n0\n" + ",\n".join(map(_expression, coefficients)) + "\n", encoding="ascii")
        completed = subprocess.run([str(executable), "-f", str(source), "-o", str(result)],
                                   capture_output=True, text=True, timeout=timeout)
        if completed.returncode:
            raise RuntimeError(completed.stderr.strip() or f"msolve exited with {completed.returncode}")
        return parse_output(result.read_text(encoding="ascii"))


def _add(left, right):
    return left[0] + right[0], left[1] + right[1]


def _multiply(left, right):
    products = [a*b for a in left for b in right]
    return min(products), max(products)


def _evaluate(coefficients, x, y):
    xp = [(1, 1), x, _multiply(x, x)]
    yp = [(1, 1), y, _multiply(y, y)]
    result = (0, 0)
    for coefficient, (i, j) in zip(coefficients, MONOMIALS):
        result = _add(result, _multiply((coefficient, coefficient), _multiply(xp[i], yp[j])))
    return result


def _derivative(coefficients, axis):
    terms = dict(zip(MONOMIALS, (0,) * len(MONOMIALS)))
    for coefficient, (i, j) in zip(coefficients, MONOMIALS):
        if axis == 0 and i:
            terms[i - 1, j] = i * coefficient
        elif axis == 1 and j:
            terms[i, j - 1] = j * coefficient
    return tuple(terms[key] for key in MONOMIALS)


def admissible_boxes(element, boxes, depth, system):
    """Filter msolve's reported boxes with conservative interval predicates."""
    roots = []
    ambiguous = False
    fx, fy, gx, gy = (_derivative(row, axis) for row in system for axis in (0, 1))
    for x, y in boxes:
        xlo, xhi = x
        ylo, yhi = y
        if element.startswith("tri"):
            domain = (x, y, (1 - xhi - yhi, 1 - xlo - ylo))
        else:
            domain = ((1 + xlo, 1 + xhi), (1 - xhi, 1 - xlo),
                      (1 + ylo, 1 + yhi), (1 - yhi, 1 - ylo))
        z = _evaluate(depth, x, y)
        if any(hi < 0 for _, hi in domain) or z[1] <= 0:
            continue
        if any(lo < 0 for lo, _ in domain) or z[0] <= 0:
            ambiguous = True
            continue
        positive = _multiply(_evaluate(fx, x, y), _evaluate(gy, x, y))
        negative = _multiply(_evaluate(fy, x, y), _evaluate(gx, x, y))
        sign = _add(positive, (-negative[1], -negative[0]))
        facing = "front" if sign[1] < 0 else "back" if sign[0] > 0 else "uncertain"
        if sign == (0, 0):
            facing = "tangent"
        roots.append((x, y, z, facing))
    roots.sort(key=lambda root: root[2][0])
    ambiguous |= any(left[2][1] >= right[2][0] for left, right in zip(roots, roots[1:]))
    return roots, ambiguous


def solve_profile(dataset, samples, out, profile_path, executable, timeout, workers):
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    import itertools
    import tomllib

    from .dataset import digest, write_csv, write_json
    from .workflow import camera_input, load_geometry, read_csv, select_cases, select_samples

    if (out / "run.json").exists():
        raise ValueError(f"Solver run already exists at {out}")
    profile = tomllib.loads(profile_path.read_text())
    cases, cameras, nodes = load_geometry(dataset)
    selected = set(select_cases(cases, profile))
    counts = Counter()
    solution_rows = []
    root_rows = []
    interval_rows = []

    def tasks():
        rows = read_csv(samples / "samples.csv.gz")
        for case_id, entries in itertools.groupby(rows, key=lambda row: row["case_id"]):
            if case_id not in selected:
                continue
            case = cases[case_id]
            camera = cameras[case["camera_id"]]
            rotation, offset = camera_input(camera)
            yield (case, nodes[case_id], rotation, offset, executable, timeout,
                   select_samples(list(entries), profile.get("samples_per_case")))

    total_cases = len(selected)
    completed = 0
    t_start = time.monotonic()
    last_log = t_start
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for solutions, roots, intervals in pool.map(_profile_case, tasks()):
            solution_rows.extend(solutions)
            root_rows.extend(roots)
            interval_rows.extend(intervals)
            counts.update(row[4] for row in solutions)
            completed += 1
            now = time.monotonic()
            if completed == total_cases or now - last_log >= 2.0:
                last_log = now
                pct = 100.0 * completed / total_cases if total_cases else 100.0
                print(
                    f"[msolve] {completed}/{total_cases} cases ({pct:.1f}%) "
                    f"| {sum(counts.values()):,} rays | {now - t_start:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    executable_hash = digest(executable)
    write_csv(out / "solvers.csv", "solver_id name version source_revision configuration_id arithmetic certification_policy".split(),
              [("msolve-cli-v1", "msolve CLI", None, executable_hash, "characteristic-zero-v1",
                "multimodular", "probabilistic")])
    write_csv(out / "solutions.csv.gz", "solution_id case_id sample_index solver_id status certification root_count nearest_root_index issue_code".split(), solution_rows)
    write_csv(out / "roots.csv.gz", "solution_id root_index xi eta depth_m facing residual_px multiplicity".split(), root_rows)
    fields = ["solution_id", "root_index"] + [f"{axis}_{side}_{kind}"
              for axis in ("xi", "eta", "depth") for side in ("lo", "hi") for kind in ("num", "den")]
    write_csv(out / "root_intervals.csv.gz", fields, interval_rows)
    write_json(out / "run.json", dict(solver_id="msolve-cli-v1", profile=profile, counts=counts,
               executable_sha256=executable_hash, timeout_seconds=timeout, workers=workers,
               samples_sha256=digest(samples / "samples.csv.gz")))
    return dict(counts)


def _profile_case(task):
    from .polynomial import camera_polynomials, equations

    case, nodes, rotation, offset, executable, timeout, rows = task
    element = case["element_type"]
    poly = camera_polynomials(element, nodes, rotation, offset)
    solutions, roots, intervals = [], [], []
    for row in rows:
        case_id, index = row["case_id"], row["sample_index"]
        identifier = f"msolve-cli-v1:{case_id}:{index}"
        system = equations(poly, float(row["qx"]), float(row["qy"]))
        values = []
        try:
            outcome, boxes = solve(executable, system, timeout=timeout)
            if outcome in ("empty", "probabilistic"):
                values, ambiguous = admissible_boxes(element, boxes, poly[2], system)
                status, issue = ("unresolved", "ambiguous_interval") if ambiguous else ("resolved", None)
            else:
                status, issue = "unsupported", outcome
        except subprocess.TimeoutExpired:
            status, issue = "error", "timeout"
        except (OSError, RuntimeError, ValueError):
            status, issue = "error", "msolve_error"
        resolved = status == "resolved"
        solutions.append((identifier, case_id, index, "msolve-cli-v1", status,
                          "probabilistic" if resolved else "none", len(values) if resolved else None,
                          0 if resolved and values else None, issue))
        for root_index, (x, y, z, facing) in enumerate(values):
            coordinates = tuple(float(sum(interval)/2) for interval in (x, y, z))
            roots.append((identifier, root_index, *coordinates, facing, None, None))
            intervals.append((identifier, root_index, *(v for bound in (*x, *y, *z)
                                                       for v in (bound.numerator, bound.denominator))))
    return solutions, roots, intervals
