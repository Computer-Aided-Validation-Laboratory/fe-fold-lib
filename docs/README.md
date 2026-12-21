# Finite Element Fold Dataset — Standalone Guide and Schema Map

This document is a self-contained map to a packaged `fe-fold-lib` release
directory (`release_std_v1/`, `release_std_v2/`, or `release_stress_v1/`).
It contains all conventions, file layouts, CSV schemas, and mathematical
definitions required to load, reconstruct, and verify the polynomial systems
and reference roots without access to the `fe-fold-lib` source repository.

## 1. Directory Layout

```text
release_<dataset>/
├── README.md                  # This standalone dataset map
├── package.json               # Release manifest and top-level SHA-256 hashes
├── CITATION.cff               # Citation metadata
├── case_conventions.md        # Compact reference of coordinate conventions
├── schemas/                   # Machine-readable JSON table schemas
├── profiles/                  # Solver execution profiles (TOML)
├── geometry/
│   ├── cases.csv              # One row per element case
│   ├── nodes.csv              # 3D world-space nodal coordinates (metres)
│   ├── cameras.csv            # Pinhole camera intrinsics and world-to-camera pose
│   ├── case_metrics.csv       # Per-case fold overlap and conditioning metrics
│   ├── geometry_audit.csv     # World-space admissibility & validity screen (v2/stress)
│   ├── exceptions.csv         # Rejected / excluded candidates & reason codes (v2/stress)
│   ├── sampling_params.json.gz# Per-case generator parameters and seeds
│   └── dataset.json           # Geometry counts and SHA-256 checksums
├── samples/
│   ├── samples.csv.gz         # Frozen normalised ray queries (qx, qy)
│   ├── checkpoints/           # Per-case gzipped ray checkpoints
│   └── dataset.json           # Sample counts and SHA-256 checksums
└── solutions/
    ├── solutions.csv.gz       # Per-ray solver status, root count, nearest root index
    ├── roots.csv.gz           # Recovered roots (xi, eta, depth_m, facing, residual)
    ├── root_intervals.csv.gz  # Exact rational isolating intervals (num, den)
    ├── solvers.csv            # Solver name, version, arithmetic and policy
    ├── run.json               # Run provenance and profile metadata
    └── native_build.json      # Native solver build hashes and compiler version
```

## 2. Coordinate, Camera and Element Conventions

### 2.1 World-to-Camera Transform
- World nodal coordinates `(x_m, y_m, z_m)` in `geometry/nodes.csv` are stored
  in **metres**, in native connectivity order (`node_index = 0 .. n-1`).
- `geometry/cameras.csv` stores a row-major $3\times 3$ rotation matrix $R$
  (`r00..r22`) and translation vector $\mathbf{t}$ (`tx_m, ty_m, tz_m`) in metres.
- Apply the camera transform to each world node $\mathbf{p}_{\text{world}}$:
  $$\mathbf{p}_{\text{cam}} = R\,\mathbf{p}_{\text{world}} + \mathbf{t}.$$
- The right-handed OpenGL camera looks along $-z_{\text{cam}}$ with $x_{\text{cam}}$
  right and $y_{\text{cam}}$ up. Convert to positive-depth camera coordinates:
  $$(X, Y, Z) = (x_{\text{cam}},\ -y_{\text{cam}},\ -z_{\text{cam}}).$$
- A normalised sensor ray query $(q_x, q_y)$ in `samples/samples.csv.gz`
  corresponds to the perspective projection:
  $$(q_x, q_y) = \left(\frac{X}{Z},\ \frac{Y}{Z}\right), \qquad Z > 0.$$
- Pixel coordinates (if needed) are $(c_x + q_x f / p_x,\ c_y + q_y f / p_y)$
  using `cx_px`, `cy_px`, `focal_length_m`, `pitch_x_m`, and `pitch_y_m` from
  `cameras.csv`. Off-sensor rays are admissible.

### 2.2 Native Parent Domains and Node Ordering
| Element | Closed Parent Domain $\hat{\Omega}$ | Native Parent Slots $(\xi_i, \eta_i)$ in Order `node_index = 0..n-1` |
|---|---|---|
| `tri3` | $\xi \ge 0,\ \eta \ge 0,\ \xi+\eta \le 1$ | $(0,0),\ (1,0),\ (0,1)$ |
| `tri6` | $\xi \ge 0,\ \eta \ge 0,\ \xi+\eta \le 1$ | `tri3` slots, then $(\tfrac{1}{2},0),\ (\tfrac{1}{2},\tfrac{1}{2}),\ (0,\tfrac{1}{2})$ |
| `quad4` | $\xi \in [-1,1],\ \eta \in [-1,1]$ | $(-1,-1),\ (1,-1),\ (1,1),\ (-1,1)$ |
| `quad8` | $\xi \in [-1,1],\ \eta \in [-1,1]$ | `quad4` slots, then $(0,-1),\ (1,0),\ (0,1),\ (-1,0)$ |
| `quad9` | $\xi \in [-1,1],\ \eta \in [-1,1]$ | `quad8` slots, then $(0,0)$ |

### 2.3 Reconstructing the Exact Polynomial System Without This Repo
1. Interpret each stored IEEE-754 `binary64` nodal coordinate, camera entry,
   and ray coordinate $(q_x, q_y)$ as its exact dyadic rational
   `float.as_integer_ratio()`.
2. Transform the nodes to $(X_i, Y_i, Z_i)$ using exact rational arithmetic.
3. Interpolate the unique nodal polynomial $\mathbf{P}(\xi, \eta) = (X(\xi,\eta), Y(\xi,\eta), Z(\xi,\eta))$
   in the monomial basis
   $$\{1,\ \xi,\ \eta,\ \xi^2,\ \xi\eta,\ \eta^2,\ \xi^2\eta,\ \xi\eta^2,\ \xi^2\eta^2\}$$
   (using the first 3 monomials for `tri3`, first 6 for `tri6`,
   $\{1,\xi,\eta,\xi\eta\}$ for `quad4`, first 8 for `quad8`, all 9 for `quad9`).
4. Form the bivariate polynomial system:
   $$F(\xi,\eta) = X(\xi,\eta) - q_x Z(\xi,\eta) = 0, \qquad G(\xi,\eta) = Y(\xi,\eta) - q_y Z(\xi,\eta) = 0.$$
5. Clear positive denominators and divide by positive integer content to obtain
   integer polynomials. Admissible roots are distinct real solutions
   $(\xi,\eta) \in \hat{\Omega}$ with strictly positive depth $Z(\xi,\eta) > 0$.
6. **Nearest root & facing**: The nearest root has the minimum positive depth
   $Z(\xi,\eta)$ regardless of facing. With $\mathbf{N} = \partial_\xi\mathbf{P} \times \partial_\eta\mathbf{P}$,
   $\mathbf{P}\cdot\mathbf{N} < 0$ is `front`, $> 0$ is `back`, and $= 0$ is `tangent`.

## 3. CSV Table Schemas

### `geometry/cases.csv`
| Column | Description |
|---|---|
| `case_id` | Unique stable case identifier |
| `element_type` | `tri3`, `quad4`, `tri6`, `quad8`, or `quad9` |
| `basis_id` | Interpolation basis identifier |
| `node_order_id` | Nodal ordering convention (`fe-fold-native-v1`) |
| `camera_id` | Foreign key into `geometry/cameras.csv` |
| `population` | `control`, `manufactured`, `randomized`, or `stress` |
| `target_family` / `observed_family` | Dataset-local family identifier (`A`–`F`, `control`, `unknown_or_mixed`) |
| `classification_method` / `classification_status` | Topology verification method and status |
| `sweep`, `parent_case_id`, `requested_direction`, `generation_seed` | Provenance and deterministic seed |

### `geometry/nodes.csv`
`case_id`, `node_index` (`0..n-1`), `x_m`, `y_m`, `z_m` (metres, round-trip `binary64`).

### `geometry/cameras.csv`
`camera_id`, `model` (`pinhole`), `width_px`, `height_px`, `cx_px`, `cy_px`,
`focal_length_m`, `pitch_x_m`, `pitch_y_m`, `r00..r22`, `tx_m`, `ty_m`, `tz_m`.

### `samples/samples.csv.gz`
`case_id`, `sample_index`, `sample_id`, `probe_class` (`near_fold`, `overlap_targeted`,
`forward`, `near_edge`, `projected_box`, `analytic_cusp`, `near_cusp`, etc.),
`qx`, `qy`, plus optional pixel/subsample columns.

### `solutions/solutions.csv.gz`
`solution_id`, `case_id`, `sample_index`, `solver_id`, `status`
(`resolved`, `unresolved`, `unsupported`, `timeout`), `certification`,
`root_count`, `nearest_root_index`, `issue_code`.

### `solutions/roots.csv.gz` & `solutions/root_intervals.csv.gz`
- `roots.csv.gz`: `solution_id`, `root_index`, `xi`, `eta`, `depth_m`, `facing`,
  `residual_px`, `multiplicity`.
- `root_intervals.csv.gz`: `solution_id`, `root_index`, and exact rational
  numerator/denominator bounds (`{xi,eta,depth}_{lo,hi}_{num,den}`).

## 4. Minimal Standalone Loader Example (Python Standard Library)

```python
import csv, gzip

with gzip.open("samples/samples.csv.gz", "rt", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        case_id, idx = row["case_id"], int(row["sample_index"])
        qx, qy = float(row["qx"]), float(row["qy"])
        break
```
