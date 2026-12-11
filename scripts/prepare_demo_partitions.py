"""Generate disjoint general and example-domain splits from pinned WikiText-2."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as parquet


def prepare(directory):
    # Share this across splits so a repeated paragraph is kept only in the first one.
    seen = set()
    manifest = {}
    demo = directory / "quantbyskill-demo"
    for split, name in (("train", "calibration"), ("validation", "selection"), ("test", "holdout")):
        rows = parquet.read_table(directory / f"{split}.parquet", columns=["text"])["text"].to_pylist()
        midpoint = len(rows) // 2
        for group, start, stop in (("general", 0, midpoint), ("domain", midpoint, len(rows))):
            if split == "train":
                stop = min(start + 1200, stop)
            lines = []
            for line in rows[start:stop]:
                normalized = " ".join(line.casefold().split())
                if len(normalized.split()) >= 12:
                    if normalized in seen:
                        continue
                    seen.add(normalized)
                lines.append(line if line.endswith("\n") else line + "\n")

            data = "".join(lines).encode()
            filename = demo / group / f"{name}.txt"
            filename.parent.mkdir(parents=True, exist_ok=True)
            filename.write_bytes(data)
            manifest[str(filename.relative_to(demo))] = {
                "source_split": split,
                "row_range": [start, stop],
                "rows_written": len(lines),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    (demo / "partitions.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
