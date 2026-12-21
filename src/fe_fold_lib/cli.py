"""Command-line entry point for the standalone fold catalogue."""

import argparse
from pathlib import Path

from .build_v2 import build_v2_dataset
from .dataset import default_dataset, import_riley, resolve_dataset, sample
from .reconcile import reconcile_runs
from .workflow import solve_cgal, solve_newton, validate
from .report import adopt_reference, compare, package, topology_table


def main():
    parser = argparse.ArgumentParser(prog="fe-fold")
    commands = parser.add_subparsers(dest="command", required=True)
    migrate = commands.add_parser("import-riley", help="Export pinned Riley geometry")
    migrate.add_argument("--source", required=True, type=Path)
    migrate.add_argument("--out", required=True, type=Path)
    bundled = default_dataset()
    probes = commands.add_parser(
        "sample", help="Regenerate full probes from frozen geometry"
    )
    probes.add_argument("--dataset", default=bundled, type=Path)
    probes.add_argument("--out", required=True, type=Path)
    probes.add_argument("--workers", type=int, default=1)
    check = commands.add_parser(
        "validate", help="Verify exported geometry and regenerated samples"
    )
    check.add_argument("--dataset", default=bundled, type=Path)
    check.add_argument("--samples", type=Path)
    solve = commands.add_parser("solve", help="Run a standalone solver")
    solve.add_argument(
        "--solver", choices=("newton", "cgal", "msolve"), default="newton"
    )
    solve.add_argument("--workers", type=int, default=1)
    bench = commands.add_parser(
        "benchmark", help="Time the persistent CGAL worker"
    )
    bench.add_argument("--workers", type=int, default=1)
    bench.add_argument("--perf-tag", type=str)
    bench.add_argument("--perf-version", type=str)
    for run in (solve, bench):
        run.add_argument("--dataset", default=bundled, type=Path)
        run.add_argument("--samples", required=True, type=Path)
        run.add_argument("--out", required=True, type=Path)
        run.add_argument("--profile", required=True, type=Path)
        run.add_argument("--native", type=Path)
        run.add_argument("--timeout", type=float, default=30)
    reference = commands.add_parser(
        "reference", help="Adopt a CGAL run as reference"
    )
    reference.add_argument("--run", required=True, type=Path)
    reference.add_argument("--out", required=True, type=Path)
    comparison = commands.add_parser(
        "compare", help="Compare root counts over intersecting solver queries"
    )
    comparison.add_argument("--primary", required=True, type=Path)
    comparison.add_argument("--secondary", required=True, type=Path)
    comparison.add_argument("--out", required=True, type=Path)
    comparison.add_argument("--parent-tol", type=float, default=1e-7)
    comparison.add_argument("--depth-tol", type=float, default=1e-9)
    table = commands.add_parser(
        "table", help="Report the catalogue topology inputs"
    )
    table.add_argument("--dataset", default=bundled, type=Path)
    table.add_argument("--format", choices=("latex",), default="latex")
    archive = commands.add_parser(
        "package", help="Stage a local portable release"
    )
    archive.add_argument("--dataset", default=bundled, type=Path)
    for option in ("samples", "run", "out"):
        archive.add_argument(f"--{option}", required=True, type=Path)
    gen_v2 = commands.add_parser(
        "generate-v2", help="Generate the v2 catalogue with A0 validity screen"
    )
    gen_v2.add_argument("--v1", default=bundled, type=Path)
    gen_v2.add_argument(
        "--out", default=default_dataset("v2"), type=Path
    )
    rec = commands.add_parser(
        "reconcile", help="Reconcile CGAL and msolve runs and check admission"
    )
    rec.add_argument("--primary", required=True, type=Path)
    rec.add_argument("--secondary", required=True, type=Path)
    rec.add_argument("--out", required=True, type=Path)
    rec.add_argument("--parent-tol", type=float, default=1e-7)
    rec.add_argument("--depth-tol", type=float, default=1e-9)
    args = parser.parse_args()
    if getattr(args, "dataset", None) is not None:
        args.dataset = resolve_dataset(args.dataset)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    try:
        if args.command == "import-riley":
            import_riley(args.source, args.out)
            print(args.out)
        elif args.command == "generate-v2":
            meta = build_v2_dataset(args.out, args.v1)
            print(meta["counts"])
        elif args.command == "reconcile":
            summary = reconcile_runs(
                args.primary,
                args.secondary,
                args.out,
                parent_tol=args.parent_tol,
                depth_tol=args.depth_tol,
            )
            print(summary)
        elif args.command == "sample":
            print(sample(args.dataset, args.out, args.workers))
        elif args.command == "validate":
            print(validate(args.dataset, args.samples))
        elif args.command == "reference":
            adopt_reference(args.run, args.out)
        elif args.command == "compare":
            compare(
                args.primary,
                args.secondary,
                args.out,
                parent_tol=args.parent_tol,
                depth_tol=args.depth_tol,
            )
        elif args.command == "table":
            print(topology_table(args.dataset))
        elif args.command == "package":
            package(args.dataset, args.samples, args.run, args.out)
        elif args.command == "benchmark" or args.solver == "cgal":
            if not args.native or not args.native.is_file() or args.timeout <= 0:
                parser.error(
                    "CGAL requires an existing --native executable "
                    "and a positive --timeout"
                )
            perf_dir = None
            perf_tag = getattr(args, "perf_tag", None)
            perf_version = getattr(args, "perf_version", None)
            if perf_tag and perf_version:
                perf_dir = Path("out") / f"perf_{perf_tag}_{perf_version}"
            print(
                solve_cgal(
                    args.dataset,
                    args.samples,
                    args.out,
                    args.profile,
                    args.native.resolve(),
                    args.timeout,
                    workers=getattr(args, "workers", 1),
                    benchmark=(
                        args.command == "benchmark" or perf_dir is not None
                    ),
                    perf_dir=perf_dir,
                )
            )
        elif args.solver == "msolve":
            if not args.native or not args.native.is_file() or args.timeout <= 0:
                parser.error("msolve requires an existing --native executable and a positive --timeout")
            from .msolve import solve_profile
            print(solve_profile(args.dataset, args.samples, args.out, args.profile,
                                args.native.resolve(), args.timeout, args.workers))
        else:
            print(solve_newton(args.dataset, args.samples, args.out, args.profile, args.workers))
    except (ValueError, OSError) as error:
        parser.exit(1, f"fe-fold: {error}\n")


if __name__ == "__main__":
    main()
