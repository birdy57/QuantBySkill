"""Compare diagonal activation-energy estimates for two dense iMatrix runs."""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np


def read_energy(path):
    imatrix = gguf.GGUFReader(path)
    if imatrix.fields["general.type"].contents() != "imatrix":
        raise ValueError(f"{path}: expected an iMatrix GGUF")
    tensors = {tensor.name: tensor for tensor in imatrix.tensors}
    result = {}
    for tensor_name, entry in tensors.items():
        if not tensor_name.endswith(".in_sum2"):
            continue
        name = tensor_name.removesuffix(".in_sum2")
        counts = tensors[f"{name}.counts"].data.astype(np.float64).ravel()
        if len(counts) != 1 or not np.isfinite(counts[0]) or counts[0] <= 0:
            raise ValueError(f"{path}: expected one positive count for {name}")
        energy = entry.data.astype(np.float64).ravel() / counts[0]
        if not np.all(np.isfinite(energy)) or np.any(energy < 0):
            raise ValueError(f"{path}: invalid activation energy for {name}")
        result[name] = counts[0], energy
    if not result:
        raise ValueError(f"{path}: no activation energies")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    first, second = read_energy(args.first), read_energy(args.second)
    if first.keys() != second.keys():
        raise ValueError("the iMatrix files cover different tensors")

    results = []
    for name in sorted(first):
        count_a, a = first[name]
        count_b, b = second[name]
        if a.shape != b.shape:
            raise ValueError(f"energy array shape mismatch for {name}")
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            raise ValueError(f"undefined comparison for zero energy at {name}")
        results.append({
            "name": name, "channels": a.size, "observations": [int(count_a), int(count_b)],
            "cosine": float(np.dot(a, b) / (norm_a * norm_b)),
            "relative_l2": float(np.linalg.norm(a - b) / norm_a),
        })
    print(json.dumps({
        "tensor_count": len(results),
        "cosine_p05": float(np.quantile([item["cosine"] for item in results], 0.05)),
        "cosine_median": float(np.median([item["cosine"] for item in results])),
        "relative_l2_median": float(np.median([item["relative_l2"] for item in results])),
        "tensors": results,
    }, indent=2))


if __name__ == "__main__":
    main()
