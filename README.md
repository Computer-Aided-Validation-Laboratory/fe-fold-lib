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

```sh
fe-fold sample --out out/samples --workers 8
```

This prints the versioned sample directory containing `samples.csv.gz` and
the regenerated checkpoints. Set `SAMPLES` to that directory:

```sh
SAMPLES="out/samples/fe-fold-samples-v1/<signature>"
fe-fold validate --samples "$SAMPLES"
```

### 2. Run root finding (CGAL, msolve, Newton)

Run the certified CGAL solver (use `profiles/smoke.toml` for a quick check
or `profiles/full.toml` for the full 1.13M-ray catalogue):

```sh
fe-fold solve --solver cgal --native build/native/fe-fold-cgal \
  --samples "$SAMPLES" --profile profiles/full.toml \
  --out out/cgal-full --workers 8
```

To record per-ray native wall-clock timings (`kernel_ns` and `native_ns`) into
`./out/perf_<TAG>_<VERSION>/`:

```sh
fe-fold benchmark --native build/native/fe-fold-cgal \
  --samples "$SAMPLES" --profile profiles/full.toml \
  --out out/cgal-full --workers 1 \
  --perf-tag cgal --perf-version v5.6.3
```

Run msolve or the numerical Newton baseline:

```sh
fe-fold solve --solver msolve --native build/msolve/bin/msolve \
  --samples "$SAMPLES" --profile profiles/smoke.toml \
  --out out/msolve-smoke --workers 8

fe-fold solve --solver newton \
  --samples "$SAMPLES" --profile profiles/smoke.toml \
  --out out/newton-smoke --workers 8
```

### 3. Check solver parity and package the release

Compare root counts, parent coordinates `(xi, eta)`, depth `depth_m`, and
nearest-root agreement between two solver runs:

```sh
fe-fold compare --primary out/cgal-full --secondary out/msolve-smoke \
  --parent-tol 1e-7 --depth-tol 1e-9 --out out/compare-cgal-msolve.csv
```

Stage a complete, hash-verified portable release in `out/fe-fold-dataset-v1`:

```sh
fe-fold package --samples "$SAMPLES" --run out/cgal-full \
  --out out/fe-fold-dataset-v1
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

- **`geometry/`** (also bundled in `src/fe_fold_lib/data/geometry/`):
  - `cases.csv` — 3,734 element cases across `tri3`, `quad4`, `tri6`, `quad8`, `quad9` (fold families A–F, controls, and randomized elements).
  - `nodes.csv` — 3D element node coordinates for every case.
  - `cameras.csv` — Pinhole camera intrinsics and poses.
  - `case_metrics.csv` — Per-case fold overlap, projected size, and curvature metrics.
  - `sampling_params.json.gz` — Compact per-case sampling parameters and seeds.
  - `dataset.json` — Release metadata, counts, and SHA-256 checksums.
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

- `src/fe_fold_lib/` — Standalone Python package providing the `fe-fold` CLI, deterministic ray sampling, polynomial system construction, numerical (Newton) and exact (CGAL / msolve) solver runners, validation, comparison, and release packaging.
- `src/fe_fold_lib/data/geometry/` — Bundled frozen element geometry CSVs and metadata (`cases.csv`, `nodes.csv`, `cameras.csv`, `case_metrics.csv`, `sampling_params.json.gz`, `dataset.json`).
- `native/` — CMake project for the persistent C++ CGAL exact algebraic solver (`fe-fold-cgal`).
- `third_party/` — Pinned git submodules for `cgal` (`v5.6.3`) and `msolve` (`v0.9.5`).
- `scripts/` — Build and maintenance scripts (including `scripts/build_native.sh`).
- `profiles/` — TOML solver run profiles (`smoke.toml`, `small.toml`, `full.toml`, etc.).
- `schemas/` — Schema definitions for dataset tables and metadata.
- `tests/` — Unit tests and small CSV fixtures (`tests/fixtures/samples.csv`).
- `benchmarks/` — Benchmarking utilities.
- `docs/` & `case_conventions.md` — Licensing notes and fold/element conventions.
- `out/` — Gitignored local output directory for generated samples, solver runs, per-ray timing runs (`out/perf_<TAG>_<VERSION>/`), and packaged releases (`out/fe-fold-dataset-v1/`).
