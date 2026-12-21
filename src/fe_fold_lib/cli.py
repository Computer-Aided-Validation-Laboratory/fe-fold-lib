"""Command-line entry point for the standalone fold catalogue."""

import argparse
from pathlib import Path

from .build_v2 import build_v2_dataset
from .comproots import reconcile_runs
from .dataset import default_dataset, import_riley, resolve_dataset, sample
from .report import adopt_reference, compare, package, topology_table
from .workflow import solve_cgal, solve_newton, validate


def _resolve_profile(spec):
    path = Path(spec)
    if path.is_file():
        return path
    candidate = Path("profiles") / f"{spec}.toml"
    if candidate.is_file():
        return candidate
    return path


def _dataset_tag(dataset_path):
    name = Path(dataset_path).name
    return name if name in ("std_v1", "std_v2", "stress_v1") else "custom"


def _default_native(solver):
    if solver == "cgal":
        return Path("build/cgal/fe-fold-cgal")
    if solver == "msolve":
        return Path("build/msolve/bin/msolve")
    return None


def main():
    parser = argparse.ArgumentParser(prog="fefold")
    commands = parser.add_subparsers(dest="command", required=True)

    migrate = commands.add_parser("import-riley", help="Export pinned Riley geometry")
    migrate.add_argument("--source", required=True, type=Path)
    migrate.add_argument("--out", required=True, type=Path)

    probes = commands.add_parser(
        "sample", help="Generate frozen ray samples into out/samples_<dataset>/"
    )
    probes.add_argument("--dataset", default="std_v2")
    probes.add_argument("--out", default=Path("out"), type=Path)
    probes.add_argument("--workers", type=int, default=8)

    check = commands.add_parser(
        "validate", help="Verify exported geometry and regenerated samples"
    )
    check.add_argument("--dataset", default="std_v2")
    check.add_argument("--samples", type=Path, default=None)

    solve = commands.add_parser("solve", help="Run a standalone solver")
    solve.add_argument(
        "--solver", choices=("newton", "cgal", "msolve"), default="cgal"
    )
    solve.add_argument("--workers", type=int, default=8)
    solve.add_argument(
        "--incremental-from",
        type=Path,
        default=None,
        help="Reuse resolved cases from an existing run and solve only new cases",
    )

    bench = commands.add_parser(
        "benchmark", help="Time the persistent CGAL worker"
    )
    bench.add_argument("--workers", type=int, default=1)
    bench.add_argument("--perf-tag", type=str, default="cgal")
    bench.add_argument("--perf-version", type=str, default="v5.6.3")

    for run in (solve, bench):
        run.add_argument("--dataset", default="std_v2")
        run.add_argument("--samples", type=Path, default=None)
        run.add_argument("--out", type=Path, default=None)
        run.add_argument("--profile", default="full")
        run.add_argument("--native", type=Path, default=None)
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
    table.add_argument("--dataset", default="std_v2")
    table.add_argument("--format", choices=("latex",), default="latex")

    archive = commands.add_parser(
        "package", help="Stage a local portable release in out/release_<dataset>/"
    )
    archive.add_argument("--dataset", default="std_v2")
    archive.add_argument("--samples", type=Path, default=None)
    archive.add_argument("--run", type=Path, default=None)
    archive.add_argument("--out", type=Path, default=None)

    gen_v2 = commands.add_parser(
        "generate-std-v2", help="Generate std_v2 catalogue with A0 validity screen"
    )
    gen_v2.add_argument("--v1", default=default_dataset("std_v1"), type=Path)
    gen_v2.add_argument("--out", default=default_dataset("std_v2"), type=Path)

    gen_stress = commands.add_parser(
        "generate-stress-v1", help="Generate stress_v1 catalogue"
    )
    gen_stress.add_argument(
        "--out", default=default_dataset("stress_v1"), type=Path
    )
    gen_stress.add_argument("--aspect-cap", type=float, default=20.0)

    rec = commands.add_parser(
        "comproots", help="Compare CGAL and msolve root sets and check admission"
    )
    rec.add_argument("--dataset", default="std_v2")
    rec.add_argument("--profile", default="full")
    rec.add_argument("--primary", type=Path, default=None)
    rec.add_argument("--secondary", type=Path, default=None)
    rec.add_argument("--out", type=Path, default=None)
    rec.add_argument("--parent-tol", type=float, default=1e-7)
    rec.add_argument("--depth-tol", type=float, default=1e-9)

    args = parser.parse_args()
    if getattr(args, "dataset", None) is not None:
        args.dataset = resolve_dataset(args.dataset)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")

    ds_tag = _dataset_tag(args.dataset) if getattr(args, "dataset", None) else ""

    try:
        if args.command == "import-riley":
            import_riley(args.source, args.out)
            print(args.out)
        elif args.command == "generate-std-v2":
            meta = build_v2_dataset(args.out, args.v1)
            print(meta["counts"])
        elif args.command == "generate-stress-v1":
            from .stress_v1 import build_stress_v1_pilot

            meta = build_stress_v1_pilot(args.out, aspect_cap=args.aspect_cap)
            print(meta["counts"])
        elif args.command == "sample":
            print(sample(args.dataset, args.out, args.workers))
        elif args.command == "validate":
            samples_dir = args.samples or (Path("out") / f"samples_{ds_tag}")
            print(validate(args.dataset, samples_dir))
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
        elif args.command == "comproots":
            prof = _resolve_profile(args.profile)
            p_stem = prof.stem
            primary = args.primary or (Path("out") / f"solve_cgal_{ds_tag}_{p_stem}")
            secondary = args.secondary or (
                Path("out") / f"solve_msolve_{ds_tag}_{p_stem}"
            )
            out_dir = args.out or (
                Path("out") / f"comproots_cgal_msolve_{ds_tag}_{p_stem}"
            )
            summary = reconcile_runs(
                primary,
                secondary,
                out_dir,
                parent_tol=args.parent_tol,
                depth_tol=args.depth_tol,
            )
            print(summary)
        elif args.command == "table":
            print(topology_table(args.dataset))
        elif args.command == "package":
            samples_dir = args.samples or (Path("out") / f"samples_{ds_tag}")
            run_dir = args.run or (Path("out") / f"solve_cgal_{ds_tag}_full")
            out_dir = args.out or (Path("out") / f"release_{ds_tag}")
            package(args.dataset, samples_dir, run_dir, out_dir)
            print(out_dir)
        elif args.command in ("solve", "benchmark"):
            solver = "cgal" if args.command == "benchmark" else args.solver
            prof = _resolve_profile(args.profile)
            samples_dir = args.samples or (Path("out") / f"samples_{ds_tag}")
            if not (samples_dir / "samples.csv.gz").is_file():
                parser.error(
                    f"Samples not found at {samples_dir}. "
                    f"Run: fefold sample --dataset {ds_tag}"
                )
            out_dir = args.out or (
                Path("out") / f"solve_{solver}_{ds_tag}_{prof.stem}"
            )
            native = args.native or _default_native(solver)
            if args.command == "solve" and args.incremental_from is not None:
                from .incremental import incremental_solve

                print(
                    incremental_solve(
                        solver,
                        args.dataset,
                        samples_dir,
                        args.incremental_from,
                        out_dir,
                        prof,
                        native.resolve() if native else None,
                        args.timeout,
                        args.workers,
                    )
                )
            elif solver == "cgal":
                if not native or not native.is_file() or args.timeout <= 0:
                    parser.error(
                        f"CGAL binary not found at {native}; run ./scripts/build_native.sh"
                    )
                perf_dir = None
                if args.command == "benchmark":
                    perf_dir = (
                        Path("out")
                        / f"perf_{args.perf_tag}_{args.perf_version}_{ds_tag}_{prof.stem}"
                    )
                print(
                    solve_cgal(
                        args.dataset,
                        samples_dir,
                        out_dir,
                        prof,
                        native.resolve(),
                        args.timeout,
                        workers=args.workers,
                        benchmark=(args.command == "benchmark"),
                        perf_dir=perf_dir,
                    )
                )
            elif solver == "msolve":
                if not native or not native.is_file() or args.timeout <= 0:
                    parser.error(
                        f"msolve binary not found at {native}; run ./scripts/build_native.sh"
                    )
                from .msolve import solve_profile

                print(
                    solve_profile(
                        args.dataset,
                        samples_dir,
                        out_dir,
                        prof,
                        native.resolve(),
                        args.timeout,
                        args.workers,
                    )
                )
            else:
                print(
                    solve_newton(
                        args.dataset, samples_dir, out_dir, prof, args.workers
                    )
                )
    except (ValueError, OSError) as error:
        parser.exit(1, f"fefold: {error}\n")


if __name__ == "__main__":
    main()
