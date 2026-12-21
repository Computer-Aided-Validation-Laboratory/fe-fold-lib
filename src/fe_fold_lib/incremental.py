"""Incremental solver updates: reuse unchanged cases and solve only new ones."""

from collections import Counter
import csv
import gzip
from pathlib import Path
import shutil
import tempfile

from .dataset import write_csv, write_json


def _read_gz_rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        return header, list(reader)


def _write_subset_dataset(dataset_dir, case_ids, dest_dir):
    """Write a temporary dataset directory containing only case_ids."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(case_ids)
    for name in ("cases.csv", "nodes.csv"):
        with (Path(dataset_dir) / name).open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            cid_idx = header.index("case_id")
            rows = [r for r in reader if r[cid_idx] in wanted]
        write_csv(dest_dir / name, header, rows)
    for name in ("cameras.csv", "dataset.json"):
        src = Path(dataset_dir) / name
        if src.is_file():
            shutil.copy2(src, dest_dir / name)


def _write_subset_samples(samples_dir, case_ids, dest_dir):
    """Write a temporary samples.csv.gz containing only the requested cases."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Copy dataset.json if present (needed by workflow metadata)
    meta = Path(samples_dir) / "dataset.json"
    if meta.is_file():
        shutil.copy2(meta, dest_dir / "dataset.json")
    wanted = set(case_ids)
    src = Path(samples_dir) / "samples.csv.gz"
    with gzip.open(src, "rt", encoding="utf-8", newline="") as fin:
        reader = csv.reader(fin)
        header = next(reader)
        cid_idx = header.index("case_id")
        rows = [r for r in reader if r[cid_idx] in wanted]
    write_csv(dest_dir / "samples.csv.gz", header, rows)
    return len(rows)


def merge_solver_runs(base_dir, delta_dir, out_dir):
    """Merge existing solver outputs (base_dir) with newly solved delta_dir."""
    base_dir = Path(base_dir)
    delta_dir = Path(delta_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sol_h, base_sols = _read_gz_rows(base_dir / "solutions.csv.gz")
    _, delta_sols = _read_gz_rows(delta_dir / "solutions.csv.gz")
    delta_cids = {r[1] for r in delta_sols}
    kept_sols = [r for r in base_sols if r[1] not in delta_cids]
    kept_sids = {r[0] for r in kept_sols}
    merged_sols = kept_sols + delta_sols
    merged_sols.sort(key=lambda r: (r[1], int(r[2])))

    rt_h, base_rts = _read_gz_rows(base_dir / "roots.csv.gz")
    _, delta_rts = _read_gz_rows(delta_dir / "roots.csv.gz")
    merged_rts = [r for r in base_rts if r[0] in kept_sids] + delta_rts

    iv_h, base_ivs = _read_gz_rows(base_dir / "root_intervals.csv.gz")
    _, delta_ivs = _read_gz_rows(delta_dir / "root_intervals.csv.gz")
    merged_ivs = [r for r in base_ivs if r[0] in kept_sids] + delta_ivs

    write_csv(out_dir / "solutions.csv.gz", sol_h, merged_sols)
    write_csv(out_dir / "roots.csv.gz", rt_h, merged_rts)
    write_csv(out_dir / "root_intervals.csv.gz", iv_h, merged_ivs)

    for extra in ("solvers.csv", "run.json"):
        src = delta_dir / extra
        if src.is_file():
            shutil.copy2(src, out_dir / extra)

    counts = dict(Counter(r[4] for r in merged_sols))
    write_json(
        out_dir / "incremental_merge.json",
        {
            "base_dir": str(base_dir),
            "delta_cases": len(delta_cids),
            "reused_cases": len({r[1] for r in kept_sols}),
            "total_queries": len(merged_sols),
            "status_counts": counts,
        },
    )
    return counts


def incremental_solve(
    solver,
    dataset,
    samples,
    base_run,
    out_dir,
    profile,
    native,
    timeout,
    workers,
):
    """Solve only cases missing from base_run and merge into out_dir."""
    base_run = Path(base_run)
    _, base_sols = _read_gz_rows(base_run / "solutions.csv.gz")
    solved_cids = {r[1] for r in base_sols if r[4] == "resolved"}

    with (Path(dataset) / "cases.csv").open(encoding="utf-8", newline="") as f:
        all_cids = [r["case_id"] for r in csv.DictReader(f)]
    missing = [cid for cid in all_cids if cid not in solved_cids]
    if not missing:
        return merge_solver_runs(base_run, base_run, out_dir)

    with tempfile.TemporaryDirectory(prefix="fe-fold-inc-") as tmp:
        tmp_path = Path(tmp)
        sub_dataset = tmp_path / "dataset"
        sub_samples = tmp_path / "samples"
        sub_out = tmp_path / "delta"
        _write_subset_dataset(dataset, missing, sub_dataset)
        _write_subset_samples(samples, missing, sub_samples)
        if solver == "cgal":
            from .workflow import solve_cgal

            solve_cgal(
                sub_dataset,
                sub_samples,
                sub_out,
                profile,
                native,
                timeout,
                workers=workers,
                benchmark=False,
                perf_dir=None,
            )
        elif solver == "msolve":
            from .msolve import solve_profile

            solve_profile(
                sub_dataset,
                sub_samples,
                sub_out,
                profile,
                native,
                timeout,
                workers,
            )
        else:
            from .workflow import solve_newton

            solve_newton(sub_dataset, sub_samples, sub_out, profile, workers)
        return merge_solver_runs(base_run, sub_out, out_dir)
