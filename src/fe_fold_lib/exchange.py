"""Standard-library reader for joined public reference and root tables."""

import csv
import gzip
import itertools
from pathlib import Path


def _rows(directory, table):
    path = Path(directory) / f"{table}.csv"
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)
    else:
        with gzip.open(path.with_suffix(".csv.gz"), "rt", encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)


def reference_records(directory):
    """Yield each reference row with its root list and selected nearest root."""
    groups = itertools.groupby(_rows(directory, "roots"), key=lambda row: row["solution_id"])
    root_id, group = next(groups, (None, ()))
    for reference in _rows(directory, "reference"):
        roots = []
        if reference["solution_id"] == root_id:
            roots = list(group)
            root_id, group = next(groups, (None, ()))
        index = reference["nearest_root_index"]
        nearest = None
        if index:
            nearest = next(root for root in roots if root["root_index"] == index)
        yield reference, roots, nearest
    if root_id is not None:
        raise ValueError(f"Unreferenced root records beginning at {root_id}")
