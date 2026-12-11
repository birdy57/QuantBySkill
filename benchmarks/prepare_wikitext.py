"""Prepare the local WikiText-2 raw snapshots used by the CPU experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as parquet


def render(rows):
    return "".join(row if row.endswith("\n") else row + "\n" for row in rows)


def substantive_lines(rows):
    return {" ".join(row.split()) for row in rows if len(row.split()) >= 12}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with the three Parquet partitions")
    args = parser.parse_args()
    directory = args.directory
    rows = {
        group: parquet.read_table(directory / f"{group}.parquet", columns=["text"])["text"].to_pylist()
        for group in ("train", "validation", "test")
    }

    calibration_rows = 1200
    quarter = len(rows["train"]) // 4
    middle = len(rows["train"]) // 2
    probe_start = len(rows["train"]) * 3 // 4
    if min(quarter, middle - quarter, probe_start - middle, len(rows["train"]) - probe_start) < calibration_rows:
        raise ValueError("the train partition is too short for disjoint calibration and sensitivity samples")
    partitions = {
        "calibration-a": ("train", 0, calibration_rows),
        "calibration-b": ("train", middle, middle + calibration_rows),
        "sensitivity": ("train", probe_start, probe_start + calibration_rows),
        "sensitivity-b": ("train", quarter, quarter + calibration_rows),
        "validation": ("validation", 0, len(rows["validation"])),
        "test": ("test", 0, len(rows["test"])),
    }
    text = {}
    manifest = {}
    for name, (group, start, stop) in partitions.items():
        subset = rows[group][start:stop]
        data = render(subset).encode("utf-8")
        (directory / f"{name}.txt").write_bytes(data)
        manifest[name] = {
            "partition": group, "rows": [start, stop],
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        }
        text[name] = substantive_lines(subset)

    names = list(partitions)
    overlaps = {
        f"{first}/{second}": len(text[first] & text[second])
        for i, first in enumerate(names)
        for second in names[i + 1:]
    }
    print(json.dumps({"files": manifest, "exact_shared_lines_of_12_words_or_more": overlaps}, indent=2))


if __name__ == "__main__":
    main()
