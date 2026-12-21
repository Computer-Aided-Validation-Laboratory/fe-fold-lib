"""Frozen Riley catalogue import and deterministic sample generation."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import gzip
import hashlib
import importlib.metadata
import importlib.resources
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .basis import NODES, swap_order
from .geometry import stream_seed, targets, targets_v2
from .sampling import enriched_rays, rare_measurements

SOURCE_REVISION = "6365df55cc515e84aa9982bd31359794de4c9887"
SOURCE_HASH = "07b61b83562ba91a9964fae514cd46629469c4e8e4de04c60e12a7817d36b522"
PROFILE = "fe-fold-samples-v1"
PROFILE_V2 = "fe-fold-samples-v2"
CASE_HEADER = "case_id element_type basis_id node_order_id camera_id population target_family observed_family classification_method classification_status sweep parent_case_id requested_direction generation_seed".split()
NODE_HEADER = "case_id node_index x_m y_m z_m".split()
CAMERA_HEADER = "camera_id model width_px height_px cx_px cy_px focal_length_m pitch_x_m pitch_y_m r00 r01 r02 r10 r11 r12 r20 r21 r22 tx_m ty_m tz_m".split()
SAMPLE_HEADER = "case_id sample_index sample_id probe_class qx qy pixel_col pixel_row subsample_x subsample_y source_probe_id".split()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path) as temporary:
        temporary.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, header, rows):
    with atomic_file(path) as temporary:
        if path.suffix == ".gz":
            with temporary.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
                from io import TextIOWrapper
                with TextIOWrapper(stream, encoding="utf-8", newline="") as output:
                    writer = csv.writer(output, lineterminator="\n")
                    writer.writerow(header)
                    writer.writerows(rows)
        else:
            with temporary.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output, lineterminator="\n")
                writer.writerow(header)
                writer.writerows(rows)


def write_json_gz(path, data):
    raw = json.dumps(
        data, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    with atomic_file(path) as temporary:
        with temporary.open("wb") as out:
            with gzip.GzipFile(
                filename="", fileobj=out, mode="wb", mtime=0
            ) as stream:
                stream.write(raw)


def read_sampling_params(dataset):
    gz_path = dataset / "sampling_params.json.gz"
    if gz_path.is_file():
        with gzip.open(gz_path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    json_path = dataset / "sampling_params.json"
    if json_path.is_file():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return None


def default_dataset(version="std_v1"):
    aliases = {"v1": "std_v1", "v2": "std_v2"}
    name = aliases.get(version, version)
    resource = importlib.resources.files("fe_fold_lib") / "data" / name
    return Path(str(resource))


def resolve_dataset(spec):
    aliases = {
        "v1": "std_v1",
        "v2": "std_v2",
        "std_v1": "std_v1",
        "std_v2": "std_v2",
        "stress_v1": "stress_v1",
    }
    key = str(spec)
    if key in aliases:
        return default_dataset(aliases[key])
    return Path(spec)


def read_manifest(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError("Riley catalogue differs from the pinned frozen manifest")
    return json.loads(raw)


def camera_fields(camera):
    pose = np.asarray(camera["camera_to_world"])
    if camera["lens"] or not np.array_equal(pose, np.eye(4)):
        raise ValueError("Frozen Riley import expects identity pinhole cameras")
    return ("pinhole", *camera["size"], *camera["principal"], camera["focal"],
            camera["pitch"], camera["pitch"], *pose[:3, :3].ravel(), *pose[:3, 3])


def import_riley(source, out):
    manifest_path = source / "verif/verif_f_cases.json"
    source_manifest = read_manifest(manifest_path)
    if (out / "dataset.json").exists():
        raise ValueError(f"Dataset already exists at {out}")
    cases = sorted(source_manifest["cases"], key=lambda case: case["case_id"])
    ids = {case["case_id"] for case in cases}
    if len(ids) != len(cases) or len(cases) != 3734 or len(source_manifest["rejection_summary"]) != 238:
        raise ValueError("Unexpected catalogue inventory")
    node_rows = []
    camera_ids = {}
    case_rows = []
    metric_rows = []
    sampling_params = {}
    for case in cases:
        case_id = case["case_id"]
        element = case["element_type"]
        nodes = np.asarray(case["nodes"])
        if (nodes.shape != (len(NODES[element]), 3) or not np.isfinite(nodes).all()
                or case["connectivity"] != list(range(len(nodes)))
                or (case["parent_case_id"] and case["parent_case_id"] not in ids)):
            raise ValueError(f"Invalid geometry for {case_id}")
        node_rows.extend((case_id, index, *node) for index, node in enumerate(nodes))
        camera = camera_fields(case["camera"])
        camera_id = camera_ids.setdefault(camera, f"camera-{len(camera_ids):03d}")
        classification = case["classification"]
        case_rows.append((case_id, element, element, "fe-fold-native-v1", camera_id,
                          case["population"], case["target_family"], case["projected_family"],
                          classification.get("method"), classification.get("status"), case["sweep"],
                          case["parent_case_id"], case["fold_direction"]["requested"], case["generation_seed"]))
        sampling_params[case_id] = {
            "generator_parameters": case["generator_parameters"],
            "ray_generation_seed": case["ray_set"]["generation_seed"],
            "probe_counts": case["ray_set"]["probe_counts"],
        }
        for group, names, unit in (
            ("fold_overlap", ("target", "achieved"), "fraction"),
            ("projected_size", ("target_px", "achieved_span_px"), "px"),
            ("fold_sharpness", ("curvature_per_m",), "m^-1"),
        ):
            evidence = case[group] or {}
            for name in names:
                if evidence.get(name) is not None:
                    metric_rows.append((case_id, f"{group}.{name}", evidence[name], unit,
                                        evidence.get("method") or ("target" if name.startswith("target") else "snapshot")))
    write_csv(out / "cases.csv", CASE_HEADER, case_rows)
    write_csv(out / "nodes.csv", NODE_HEADER, node_rows)
    write_csv(out / "cameras.csv", CAMERA_HEADER, ((key, *camera) for camera, key in camera_ids.items()))
    write_csv(out / "case_metrics.csv", "case_id metric_id value unit method".split(), sorted(metric_rows))
    write_json_gz(out / "sampling_params.json.gz", sampling_params)
    files = (
        "cases.csv",
        "nodes.csv",
        "cameras.csv",
        "case_metrics.csv",
        "sampling_params.json.gz",
    )
    write_json(out / "dataset.json", {
        "schema_version": 1,
        "release_id": "fe-fold-geometry-v1",
        "source_revision": SOURCE_REVISION,
        "source_manifest_sha256": SOURCE_HASH,
        "master_seed": source_manifest["master_seed"],
        "counts": {
            "cases": len(cases),
            "nodes": len(node_rows),
            "cameras": len(camera_ids),
        },
        "sha256": {name: digest(out / name) for name in files},
    })


def generate_case(task):
    case, checkpoint_dir, signature, is_v2 = task
    case_id = case["case_id"]
    path = checkpoint_dir / f"{case_id}.json.gz"
    if path.exists():
        try:
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                saved = json.load(stream)
            if saved["signature"] == signature and saved["case_id"] == case_id:
                rays = np.asarray(saved["rays"])
                if (rays.shape == (saved["budget"], 2) and np.isfinite(rays).all()
                        and len(saved["strategies"]) == saved["budget"]):
                    return path, Counter(saved["strategies"])
        except (OSError, ValueError, KeyError, EOFError):
            pass
    element = case["element_type"]
    nodes = np.asarray(case["nodes"])[swap_order(element)] * (1, -1, -1)
    info = dict(case["generator_parameters"])
    info["focal_px"] = case["camera"]["focal"] / case["camera"]["pitch"]
    budget = 128 if case["population"] == "randomized" else 1024
    seed = case["ray_set"]["generation_seed"]
    if seed is None:
        seed = stream_seed(element, stream_seed(case_id, "target-index"), "rays")
    if is_v2:
        points = targets_v2(element, nodes, info, budget, seed)
    else:
        points = targets(element, nodes, info, budget, seed)
    rays = np.asarray([q for q, _ in points])
    strategies = [tag for _, tag in points]
    if not is_v2 and info["family"] in ("D", "E", "F") and "fold_axis" not in info:
        info["overlap_probe_regions"] = rare_measurements(element, nodes, info)[2]
    if case["population"] == "manufactured":
        b_samples = 512 if is_v2 else 128
        rays, strategies = enriched_rays(
            element, nodes, info, rays, strategies, seed, boundary_samples=b_samples
        )
    if len(rays) != budget or not np.isfinite(rays).all():
        raise ValueError(f"Invalid regenerated probes for {case_id}")
    if not is_v2 and info["family"] == "D" and (strategies[0] != "analytic_cusp" or np.any(rays[0])):
        raise ValueError(f"Missing analytic cusp probe for {case_id}")
    with atomic_file(path) as temporary:
        with temporary.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
            payload = dict(case_id=case_id, signature=signature, budget=budget, seed=seed,
                           rays=rays.tolist(), strategies=strategies)
            stream.write(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
    return path, Counter(strategies)


def load_sampling_cases(dataset):
    params = read_sampling_params(dataset)
    if params is None:
        manifest = read_manifest(dataset / "source_manifest.json")
        return sorted(manifest["cases"], key=lambda case: case["case_id"])
    with (dataset / "cameras.csv").open(newline="", encoding="utf-8") as stream:
        cameras = {row["camera_id"]: row for row in csv.DictReader(stream)}
    nodes = defaultdict(list)
    with (dataset / "nodes.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            coords = [float(row[f"{axis}_m"]) for axis in "xyz"]
            nodes[row["case_id"]].append(coords)
    cases = []
    with (dataset / "cases.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            case_id = row["case_id"]
            camera = cameras[row["camera_id"]]
            entry = params[case_id]
            cases.append({
                "case_id": case_id,
                "element_type": row["element_type"],
                "population": row["population"],
                "nodes": nodes[case_id],
                "camera": {
                    "focal": float(camera["focal_length_m"]),
                    "pitch": float(camera["pitch_x_m"]),
                },
                "generator_parameters": entry["generator_parameters"],
                "ray_set": {
                    "generation_seed": entry["ray_generation_seed"],
                    "probe_counts": entry["probe_counts"],
                },
            })
    return sorted(cases, key=lambda case: case["case_id"])


def sample(dataset, out, workers):
    dataset = resolve_dataset(dataset)
    meta_path = dataset / "dataset.json"
    is_v2 = False
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        is_v2 = meta.get("schema_version", 1) >= 2
    profile_name = PROFILE_V2 if is_v2 else PROFILE
    cases = load_sampling_cases(dataset)
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "shapely", "contourpy")}
    source_hashes = {name: digest(Path(__file__).with_name(name)) for name in
                     ("dataset.py", "basis.py", "geometry.py", "newton.py", "sampling.py", "settings.py")}
    signature = hashlib.sha256(json.dumps([profile_name, SOURCE_HASH, versions, source_hashes],
                                         sort_keys=True).encode()).hexdigest()
    tag = dataset.name if dataset.name in ("std_v1", "std_v2", "stress_v1") else profile_name
    checkpoint_dir = out / f"samples_{tag}" / "checkpoints"
    profile_dir = checkpoint_dir.parent
    totals = Counter()
    checkpoints = {}
    differences = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = ((case, checkpoint_dir, signature, is_v2) for case in cases)
        for case, (path, counts) in zip(cases, pool.map(generate_case, tasks, chunksize=4), strict=True):
            totals.update(counts)
            checkpoints[case["case_id"]] = {"file": str(path.relative_to(profile_dir)), "sha256": digest(path)}
            if not is_v2 and counts != Counter(case["ray_set"]["probe_counts"]):
                differences[case["case_id"]] = dict(counts)
    expected_total = sum(128 if c["population"] == "randomized" else 1024 for c in cases)
    if sum(totals.values()) != expected_total:
        raise ValueError(f"Expected {expected_total} regenerated samples, got {sum(totals.values())}")

    def rows():
        for case_id, checkpoint in checkpoints.items():
            with gzip.open(profile_dir / checkpoint["file"], "rt", encoding="utf-8") as stream:
                saved = json.load(stream)
            for index, ((qx, qy), tag) in enumerate(zip(saved["rays"], saved["strategies"], strict=True)):
                yield (case_id, index, f"{profile_name}:{case_id}:{tag}:{index:04d}", tag, qx, qy, None, None, None, None, None)

    samples = profile_dir / "samples.csv.gz"
    write_csv(samples, SAMPLE_HEADER, rows())
    write_json(profile_dir / "dataset.json", dict(schema_version=1, profile=PROFILE, signature=signature,
               source_manifest_sha256=SOURCE_HASH, versions=versions, source_hashes=source_hashes,
               cases=len(cases), samples=sum(totals.values()), probe_counts=dict(totals),
               probe_count_differences=differences, checkpoints=checkpoints,
               sha256={"samples.csv.gz": digest(samples)}))
    return profile_dir
