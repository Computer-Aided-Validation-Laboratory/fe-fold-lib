# Finite Element Fold Library
An open library of finite element projection fold topologies, reference
solutions and computational tools for verifying and benchmarking multiple
root classification and recovery algorithms in computer graphics.

## Setup from scratch

Use Python 3.13 or later.

### 1. Clone and pull pinned solver submodules

CGAL (`v5.6.3`) and msolve (`v0.9.5`) are tracked as pinned git submodules
under `third_party/`. Use `--depth 1` for a fast shallow checkout:

```sh
git clone <repo-url> fe-fold-lib
cd fe-fold-lib
git submodule update --init --depth 1
```

### 2. Install the Python package

```sh
uv pip install -e .
```

The frozen element geometry catalogue is bundled inside the package, so no
external geometry import is required.

### 3. Build CGAL and msolve (Ubuntu 24.04)

Install the system development libraries required by CGAL and msolve:

```sh
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake autoconf automake libtool pkg-config \
  libgmp-dev libmpfr-dev libmpfi-dev libflint-dev libboost-dev
```

Then build both native solvers from the pinned submodules:

```sh
./scripts/build_native.sh
```

This builds:
- `build/cgal/fe-fold-cgal` — persistent C++ CGAL exact algebraic solver.
- `build/msolve/bin/msolve` — pinned msolve binary.
- `build/cgal/native_build.json` — recorded submodule commit hashes and compiler version.

## Generate the dataset and run benchmarks

All generated outputs go under `./out/`.

### 1. Generate and validate ray samples

Three frozen datasets are bundled under `src/fe_fold_lib/data/`:

- **`std_v1`** — Legacy v1 catalogue (`3,734` cases, `1,135,616` rays).
- **`std_v2`** — Expanded v2 catalogue (`3,968` cases, `1,375,232` rays, all passing world-space embedding and A0 midside displacement limits, including `45` verified 3-root cases).
- **`stress_v1`** — Isolated-element stress catalogue (families `A`–`F`: near-degenerate geometry, clustered 3-root cusps, 4-root high-multiplicity folds, extreme interior folds, extreme perspective folds, and certified adversarial injective elements).

Select a dataset with `--dataset std_v1`, `--dataset std_v2` (default), or
`--dataset stress_v1`. All paths (`--samples`, `--native`, `--out`) and
`--workers 8` have sensible defaults:

```sh
# Optional: regenerate std_v2 or stress_v1 geometry (already bundled)
fefold generate-std-v2
fefold generate-stress-v1

# Generate frozen ray samples into out/samples_<dataset>/ (hash stored in dataset.json)
fefold sample --dataset std_v2
fefold validate --dataset std_v2
```

### 2. Run root finding (CGAL, msolve, Newton)

Profiles are dataset-agnostic (`smoke`, `pilot`, `small`, `full`):

```sh
# Standard v2 full solve (CGAL + msolve)
fefold solve --solver cgal --dataset std_v2 --profile full
fefold solve --solver msolve --dataset std_v2 --profile full

# Stress v1 full solve (CGAL + msolve)
fefold sample --dataset stress_v1
fefold solve --solver cgal --dataset stress_v1 --profile full
fefold solve --solver msolve --dataset stress_v1 --profile full
```

To solve only newly added cases and reuse already-resolved cases from a prior run,
pass `--incremental-from <existing_run_dir>`:

```sh
fefold solve --solver cgal --dataset std_v2 --profile full \
  --incremental-from out/solve_cgal_std_v2_full \
  --out out/solve_cgal_std_v2_updated
```

To record per-ray native wall-clock timings (`kernel_ns` and `native_ns`) into
`out/perf_cgal_v5.6.3_<dataset>_<profile>/`:

```sh
fefold benchmark --dataset std_v2 --profile full
```

### 3. Compare root sets (`comproots`) and package a release

Compare CGAL and msolve root sets one-to-one in parent coordinates and depth,
and generate case-level multiroot admission reports:

```sh
fefold comproots --dataset std_v2 --profile full
```

Stage a complete, hash-verified portable release in `out/release_<dataset>/`
(including `docs/README.md` copied to `README.md` as a standalone dataset map):

```sh
fefold package --dataset std_v2
```
## What is contained in the dataset

A packaged release (such as `out/fe-fold-dataset-v1/`) contains three
hash-verified subdirectories plus `package.json`, `CITATION.cff`,
`case_conventions.md`, `profiles/`, and `schemas/`:

- **`geometry/`** (bundled in `src/fe_fold_lib/data/v1/` and `src/fe_fold_lib/data/v2/`):
  - `v1`: 3,734 element cases (`tri3`, `quad4`, `tri6`, `quad8`, `quad9`) and 1,135,616 ray queries (`fe-fold-samples-v1`).
  - `v2`: 3,968 element cases (82 per family A–C, 25 per family D–F including 5 verified 3-root cases per family and type, 5 controls, 1,000 LHS per quadratic type) and 1,375,232 ray queries (`fe-fold-samples-v2`), all screened for world-space embedding and A0 midside displacement limits (`element_validity_limits_v2.json`), with `geometry_audit.csv` and `exceptions.csv`.
  - `cases.csv`, `nodes.csv`, `cameras.csv`, `case_metrics.csv`, `sampling_params.json.gz`, `dataset.json`.
- **`samples/`**:
  - `samples.csv.gz` — 1,135,616 deterministic ray queries `(qx, qy)` with probe classes.
  - `checkpoints/` & `dataset.json` — Per-case checkpoints and SHA-256 manifest.
- **`solutions/`**:
  - `solutions.csv.gz` — Per-ray status (`resolved`, `unresolved`, `unsupported`, `timeout`), certification, root count, and nearest root index.
  - `roots.csv.gz` — Recovered roots `(xi, eta, depth_m, facing, residual_px)`.
  - `root_intervals.csv.gz` — Exact rational isolating intervals `(num, den)` for `xi`, `eta`, and `depth`.
  - `solvers.csv`, `run.json`, `native_build.json` — Solver configuration and build provenance.

All CSV tables have headers. For example, load the small included sample
fixture with the standard library:

```python
import csv

with open("tests/fixtures/samples.csv", newline="", encoding="utf-8") as stream:
    for sample in csv.DictReader(stream):
        print(sample["sample_id"], float(sample["qx"]), float(sample["qy"]))
```

## Repository structure

- `src/fe_fold_lib/` — Standalone Python package providing the `fefold` CLI, world-space & A0 validity screening (`world_validity.py`), v2 geometry generators (`generators.py`, `build_v2.py`), deterministic ray sampling, polynomial system construction, numerical (Newton) and exact (CGAL / msolve) solver runners, reconciliation (`reconcile.py`), validation, comparison, and release packaging.
- `src/fe_fold_lib/data/` — Bundled frozen element geometry catalogues (`v1/` and `v2/`) and validity limit definitions (`element_validity_limits_v1.json`, `element_validity_limits_v2.json`).
- `native/` — CMake project for the persistent C++ CGAL exact algebraic solver (`fe-fold-cgal`).
- `third_party/` — Pinned git submodules for `cgal` (`v5.6.3`) and `msolve` (`v0.9.5`).
- `scripts/` — Build and maintenance scripts (including `scripts/build_native.sh`).
- `profiles/` — TOML solver run profiles (`smoke.toml`, `small.toml`, `full.toml`, etc.).
- `schemas/` — Schema definitions for dataset tables and metadata.
- `tests/` — Unit tests and small CSV fixtures (`tests/fixtures/samples.csv`).
- `benchmarks/` — Benchmarking utilities.
- `docs/` & `case_conventions.md` — Licensing notes and fold/element conventions.
- `out/` — Gitignored local output directory for generated samples, solver runs, per-ray timing runs (`out/perf_<TAG>_<VERSION>/`), and packaged releases (`out/fe-fold-dataset-v1/`).
