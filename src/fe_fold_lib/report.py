"""Reports, reference adoption and local dataset packaging."""

from collections import Counter
import itertools
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import linear_sum_assignment

from .dataset import atomic_file, digest, write_csv, write_json
from .workflow import read_csv

REFERENCE_HEADER = "case_id sample_index solution_id status certification root_count nearest_root_index issue_code".split()


def table_path(directory, name):
    plain = directory / f"{name}.csv"
    return plain if plain.exists() else directory / f"{name}.csv.gz"


def solution_groups(run):
    rows = read_csv(table_path(run, "solutions"))
    roots = itertools.groupby(read_csv(table_path(run, "roots")), key=lambda row: row["solution_id"])
    root_id, group = next(roots, (None, ()))

    def join():
        nonlocal root_id, group
        for row in rows:
            if row["solution_id"] == root_id:
                row["roots"] = list(group)
                root_id, group = next(roots, (None, ()))
            else:
                row["roots"] = []
            yield row
        if root_id is not None:
            raise ValueError(f"Orphan root rows in {run}")

    return itertools.groupby(join(), key=lambda row: row["case_id"])


def compare_roots(left, right, parent_tol=1e-7, depth_tol=1e-9):
    if left["status"] != "resolved" or right["status"] != "resolved":
        return "unresolved", None, None
    if left["root_count"] != right["root_count"]:
        return "root_count_differs", None, None
    if not left["roots"] and not right["roots"]:
        return "agree", 0, 0
    values = [
        np.asarray(
            [[float(root[k]) for k in ("xi", "eta", "depth_m")]
             for root in side["roots"]]
        )
        for side in (left, right)
    ]
    offsets = values[0][:, None] - values[1][None, :]
    parent = np.linalg.norm(offsets[:, :, :2], axis=2)
    depth = abs(offsets[:, :, 2])
    row, col = linear_sum_assignment(
        np.maximum(parent / parent_tol, depth / depth_tol)
    )
    parent_error = float(parent[row, col].max())
    depth_error = float(depth[row, col].max())
    if parent_error > parent_tol or depth_error > depth_tol:
        return "root_coordinates_differ", parent_error, depth_error
    if col[int(left["nearest_root_index"])] != int(right["nearest_root_index"]):
        return "nearest_differs", parent_error, depth_error
    return "agree", parent_error, depth_error


def adopt_reference(run, out):
    """Adopt the CGAL rows, preserving unresolved cases and their status."""
    metadata = json.loads((run / "run.json").read_text())
    if metadata["solver_id"] != "cgal-5.6-v1":
        raise ValueError("Automatic reference adoption requires a CGAL run")
    rows = read_csv(table_path(run, "solutions"))
    write_csv(out, REFERENCE_HEADER, ([row[name] for name in REFERENCE_HEADER] for row in rows))


def compare(primary, secondary, out, parent_tol=1e-7, depth_tol=1e-9):
    """Compare overlapping queries and retain unresolved comparisons."""
    primary_rows = iter(solution_groups(primary))
    primary_case, primary_group = next(primary_rows, (None, ()))

    def rows():
        nonlocal primary_case, primary_group
        for case_id, secondary_group in solution_groups(secondary):
            while primary_case is not None and primary_case < case_id:
                primary_case, primary_group = next(primary_rows, (None, ()))
            if primary_case != case_id:
                continue
            indexed = {row["sample_index"]: row for row in primary_group}
            for right in secondary_group:
                index = right["sample_index"]
                left = indexed.get(index)
                if left is None:
                    continue
                result, parent_error, depth_error = compare_roots(
                    left, right, parent_tol=parent_tol, depth_tol=depth_tol
                )
                yield (case_id, index, left["solution_id"], right["solution_id"],
                       left["root_count"], right["root_count"], result, parent_error, depth_error)
            primary_case, primary_group = next(primary_rows, (None, ()))

    write_csv(out, "case_id sample_index primary_solution_id secondary_solution_id primary_root_count secondary_root_count result max_parent_error max_depth_error_m".split(), rows())


def topology_table(dataset):
    counts = Counter((row["element_type"], row["target_family"] or row["population"])
                     for row in read_csv(dataset / "cases.csv"))
    families = ("A", "B", "C", "D", "E", "F", "control", "randomized")
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\hline",
             "Element & " + " & ".join(families) + r" \\", r"\hline"]
    for element in ("tri3", "quad4", "tri6", "quad8", "quad9"):
        lines.append(" & ".join([element, *(str(counts[element, family]) for family in families)]) + r" \\")
    return "\n".join(lines + [r"\hline", r"\end{tabular}"])


def package(dataset, samples, run, out):
    """Stage portable files and their hashes for a maintainer-managed release."""
    if (out / "package.json").exists():
        raise ValueError(f"Package already exists at {out}")
    geometry_meta = json.loads((dataset / "dataset.json").read_text())
    geometry_files = ("dataset.json", *geometry_meta["sha256"].keys())
    paths = [
        (dataset, "geometry", geometry_files),
        (samples, "samples", ("dataset.json", "samples.csv.gz")),
        (run, "solutions", ("run.json", "solvers.csv", "solutions.csv.gz", "roots.csv.gz",
                             "root_intervals.csv.gz")),
    ]
    samples_metadata = json.loads((samples / "dataset.json").read_text())
    checkpoint_paths = tuple(record["file"] for record in samples_metadata["checkpoints"].values())
    paths.append((samples, "samples", checkpoint_paths))
    if (run / "native_build.json").is_file():
        paths.append((run, "solutions", ("native_build.json",)))
    hashes = {}
    for directory, name, files in paths:
        for filename in files:
            target = out / name / filename
            with atomic_file(target) as temporary:
                shutil.copyfile(directory / filename, temporary)
            hashes[f"{name}/{filename}"] = digest(target)
    adopt_reference(run, out / "solutions/reference.csv.gz")
    hashes["solutions/reference.csv.gz"] = digest(out / "solutions/reference.csv.gz")
    repository = Path(__file__).resolve().parents[2]
    package_sources = (
        repository / "case_conventions.md", repository / "CITATION.cff",
        *sorted((repository / "profiles").glob("*.toml")),
        *sorted((repository / "schemas").glob("*.json")),
    )
    for source in package_sources:
        if source.is_file():
            target = out / source.relative_to(repository)
            with atomic_file(target) as temporary:
                shutil.copyfile(source, temporary)
            hashes[str(target.relative_to(out))] = digest(target)
    dataset_readme = repository / "docs" / "README.md"
    if dataset_readme.is_file():
        target = out / "README.md"
        with atomic_file(target) as temporary:
            shutil.copyfile(dataset_readme, temporary)
        hashes["README.md"] = digest(target)
    write_json(out / "package.json", dict(schema_version=1, sha256=hashes))
