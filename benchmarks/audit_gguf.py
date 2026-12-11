"""Check CPU benchmark exports with the pinned upstream gguf-py reader."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np


def critical_metadata(reader):
    # The quantizer can add provenance fields. Model and tokenizer settings must survive.
    architecture = reader.fields["general.architecture"].contents()
    return {
        name: (field.types, field.contents())
        for name, field in reader.fields.items()
        if name == "general.architecture" or name.startswith(("tokenizer.", f"{architecture}."))
    }


def require_same_metadata(first, second, *, ignore_tensor_count=False):
    if first.fields.keys() != second.fields.keys():
        raise ValueError("pair has different GGUF metadata fields")
    for key, field in first.fields.items():
        if ignore_tensor_count and key == "GGUF.tensor_count":
            continue
        if [part.tobytes() for part in field.parts] != [part.tobytes() for part in second.fields[key].parts]:
            raise ValueError(f"pair differs in GGUF metadata field {key}")


def payload_sha256(tensor):
    return hashlib.sha256(tensor.data.view(np.uint8)).hexdigest()


def audit(base, reference_metadata, candidate_path):
    candidate = gguf.GGUFReader(candidate_path)
    output_metadata = critical_metadata(candidate)
    changed = sorted(
        name for name in reference_metadata.keys() | output_metadata.keys()
        if reference_metadata.get(name) != output_metadata.get(name)
    )
    if changed:
        raise ValueError(f"{candidate_path}: changed tokenizer or architecture metadata: {changed}")

    tensors = {tensor.name: tensor for tensor in candidate.tensors}
    if tensors.keys() != base.keys():
        raise ValueError(f"{candidate_path}: tensor names differ from the BF16 reference")

    types = Counter()
    dimensions = Counter()
    payload_bytes = 0
    unchanged = 0
    for name, tensor in tensors.items():
        original = base[name]
        if not np.array_equal(tensor.shape, original.shape):
            raise ValueError(f"{candidate_path}: changed shape for {name}")
        types[tensor.tensor_type.name] += 1
        dimensions[str(len(tensor.shape))] += 1
        payload_bytes += tensor.n_bytes
        if original.tensor_type == tensor.tensor_type:
            if not np.array_equal(tensor.data.view(np.uint8), original.data.view(np.uint8)):
                raise ValueError(f"{candidate_path}: changed bytes for same-type tensor {name}")
            unchanged += 1
        elif len(tensor.shape) == 1:
            raise ValueError(f"{candidate_path}: changed type for 1D tensor {name}")

    size = candidate_path.stat().st_size
    return {
        "file_bytes": size,
        "payload_bytes": payload_bytes,
        "metadata_and_padding_bytes": size - payload_bytes,
        "types": dict(sorted(types.items())),
        "ranks": dict(sorted(dimensions.items())),
        "unchanged_tensors": unchanged,
        "critical_metadata_fields": len(reference_metadata),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()

    reference = gguf.GGUFReader(args.reference)
    reference_metadata = critical_metadata(reference)
    base = {tensor.name: tensor for tensor in reference.tensors}
    print(json.dumps({
        path.name: audit(base, reference_metadata, path)
        for path in args.candidates
    }, indent=2))


if __name__ == "__main__":
    main()
