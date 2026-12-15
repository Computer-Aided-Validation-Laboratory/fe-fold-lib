# fe-fold-lib
An open library of finite element projection fold topologies, reference solutions and computational tools for verifying and benchmarking multiple root classification and recovery algorithms.

## Licence

This project is licensed under GPL-3.0-or-later. See [LICENSE](LICENSE).
The initial release of the repository was available under the [MIT licence](LICENSE-MIT).

## Run locally

Use Python 3.13 or later.

```sh
uv pip install -e .
fe-fold import-riley --source /path/to/riley-raster --out datasets/geometry
fe-fold sample --dataset datasets/geometry --out datasets/samples --workers 8
```

The sample command prints the versioned directory containing
`samples.csv.gz` and the regenerated checkpoints. Set `SAMPLES` to
that directory for the remaining commands. Riley is required for the
initial frozen catalogue import. Sampling, validation and solving use
the standalone package and exported files.

```sh
fe-fold validate --dataset datasets/geometry --samples "$SAMPLES"
fe-fold solve --solver newton --dataset datasets/geometry --samples "$SAMPLES" \
  --profile profiles/smoke.toml --out datasets/newton-smoke
```

For the optional CGAL worker on Ubuntu 24.04, install CGAL 5.6, GMP,
MPFR and MPFI development packages, then build with CMake.

```sh
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
fe-fold solve --solver cgal --native build/native/fe-fold-cgal \
  --dataset datasets/geometry --samples "$SAMPLES" \
  --profile profiles/smoke.toml --out datasets/cgal-smoke
```

CGAL writes exact rational root bounds. It certifies a result after
isolating the real roots, filtering the closed parent domain and
positive depth exactly, establishing depth order, and checking the
output approximations. Zero-equation and common-factor systems have an
explicit unsupported status. Unresolved comparisons and timeouts are
retained. The Newton results are numerical. See [case conventions](case_conventions.md)
and [licensing](docs/licensing.md).

All CSV tables have headers. For example, load the small included
sample fixture with the standard library.

```python
import csv

with open("tests/fixtures/samples.csv", newline="", encoding="utf-8") as stream:
    for sample in csv.DictReader(stream):
        print(sample["sample_id"], float(sample["qx"]), float(sample["qy"]))
```
