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
- `build/native/fe-fold-cgal` — persistent C++ CGAL exact algebraic solver.
- `build/msolve/bin/msolve` — pinned msolve binary.
- `build/native/native_build.json` — recorded submodule commit hashes and compiler version.

## Generate the dataset and run benchmarks

All generated outputs go under `./out/`.

### 1. Generate and validate ray samples

Both `v1` (3,734 cases, 1,135,616 rays) and `v2` (3,923 cases, 1,329,152 rays
passing world-space embedding and A0 midside displacement limits) are bundled
under `src/fe_fold_lib/data/`. Select a version with `--dataset v1` or
`--dataset v2`:

```sh
# Regenerate v2 geometry from v1 + A0 validity screen (optional; already bundled)
fe-fold generate-v2

# Generate ray samples for v2 (or pass --dataset v1 for exact v1 replay)
fe-fold sample --dataset v2 --out out/samples --workers 8
```

This prints the versioned sample directory containing `samples.csv.gz` and
the regenerated checkpoints. Set `SAMPLES` to that directory:

```sh
SAMPLES="out/samples/fe-fold-samples-v2/<signature>"
fe-fold validate --dataset v2 --samples "$SAMPLES"
```

### 2. Run root finding (CGAL, msolve, Newton)

Run the certified CGAL solver (use `profiles/smoke.toml` or
`profiles/pilot_v2.toml` for a quick check, or `profiles/full.toml` for the
full v1 or v2 catalogue):

```sh
fe-fold solve --solver cgal --dataset v2 --native build/native/fe-fold-cgal \
  --samples "$SAMPLES" --profile profiles/pilot_v2.toml \
  --out out/cgal-pilot-v2 --workers 8
```

To record per-ray native wall-clock timings (`kernel_ns` and `native_ns`) into
`./out/perf_<TAG>_<VERSION>/`:

```sh
fe-fold benchmark --dataset v2 --native build/native/fe-fold-cgal \
  --samples "$SAMPLES" --profile profiles/full.toml \
  --out out/cgal-v2-full --workers 1 \
  --perf-tag cgal --perf-version v5.6.3
```

Run msolve or the numerical Newton baseline:

```sh
fe-fold solve --solver msolve --dataset v2 --native build/msolve/bin/msolve \
  --samples "$SAMPLES" --profile profiles/pilot_v2.toml \
  --out out/msolve-pilot-v2 --workers 8

fe-fold solve --solver newton --dataset v2 \
  --samples "$SAMPLES" --profile profiles/smoke.toml \
  --out out/newton-smoke --workers 8
```

### 3. Reconcile solvers, check parity, and package the release

Reconcile CGAL and msolve root sets one-to-one in parent coordinates and
depth, and generate case-level multiroot admission reports:

```sh
fe-fold reconcile --primary out/cgal-pilot-v2 --secondary out/msolve-pilot-v2 \
  --parent-tol 1e-7 --depth-tol 1e-9 --out out/reconcile-pilot-v2
```

Compare root counts, parent coordinates `(xi, eta)`, depth `depth_m`, and
nearest-root agreement between two solver runs:

```sh
fe-fold compare --primary out/cgal-full --secondary out/msolve-smoke \
  --parent-tol 1e-7 --depth-tol 1e-9 --out out/compare-cgal-msolve.csv
```

Stage a complete, hash-verified portable release in `out/fe-fold-dataset-v2`:

```sh
fe-fold package --dataset v2 --samples "$SAMPLES" --run out/cgal-v2-full \
  --out out/fe-fold-dataset-v2
```

CGAL writes exact rational root bounds and certifies a result after
isolating the real roots, filtering the closed parent domain and positive
depth exactly, establishing depth order, and checking the output
approximations. Zero-equation and common-factor systems have an explicit
unsupported status; unresolved comparisons and timeouts are retained. The
Newton results are numerical. See [case conventions](case_conventions.md)
and [licensing](docs/licensing.md).

## What is contained in the dataset

A packaged release (such as `out/fe-fold-dataset-v1/`) contains three
hash-verified subdirectories plus `package.json`, `CITATION.cff`,
`case_conventions.md`, `profiles/`, and `schemas/`:

- **`geometry/`** (bundled in `src/fe_fold_lib/data/v1/` and `src/fe_fold_lib/data/v2/`):
  - `v1`: 3,734 element cases (`tri3`, `quad4`, `tri6`, `quad8`, `quad9`) and 1,135,616 ray queries (`fe-fold-samples-v1`).
  - `v2`: 3,923 element cases (82 per family A–C, 20 per family D–F, 5 controls, 1,000 LHS per quadratic type) and 1,329,152 ray queries (`fe-fold-samples-v2`), all screened for world-space embedding and A0 midside displacement limits (`element_validity_limits_v2.json`), with `geometry_audit.csv` and `exceptions.csv`.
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

- `src/fe_fold_lib/` — Standalone Python package providing the `fe-fold` CLI, world-space & A0 validity screening (`world_validity.py`), v2 geometry generators (`generators.py`, `build_v2.py`), deterministic ray sampling, polynomial system construction, numerical (Newton) and exact (CGAL / msolve) solver runners, reconciliation (`reconcile.py`), validation, comparison, and release packaging.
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
