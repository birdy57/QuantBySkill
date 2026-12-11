"""Measure the output sensitivity to individual GGML tensor downgrades."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import gguf
import numpy as np

from audit_gguf import critical_metadata


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(command, log):
    with log.open("x") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluate_metric(log, label):
    text = log.read_text()
    match = re.search(rf"^{label}\s*:\s*([+-]?\d+\.\d+)\s+±\s+(\d+\.\d+)", text, re.MULTILINE)
    if not match:
        raise ValueError(f"{log}: missing metric {label}")
    return {"mean": float(match[1]), "stderr": float(match[2])}


def quality(log):
    return {
        "kl": evaluate_metric(log, r"Mean\s+KLD"),
        "delta_nll": evaluate_metric(log, r"Mean ln\(PPL\(Q\)/PPL\(base\)\)"),
        "top1_percent": evaluate_metric(log, r"Same top p"),
    }


def check_change(reference, baseline, candidate, target, codec):
    return check_changes(reference, baseline, candidate, {target: codec})[target]


def check_changes(reference, baseline, candidate, expected):
    reader = gguf.GGUFReader(candidate)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    if critical_metadata(reader) != critical_metadata(reference) or tensors.keys() != baseline.keys():
        raise ValueError("probe changed model metadata or tensor inventory")
    if not expected.keys() <= baseline.keys():
        raise ValueError("a requested tensor is missing from the baseline")
    savings = {}
    for name, old in baseline.items():
        new = tensors[name]
        if not np.array_equal(old.shape, new.shape):
            raise ValueError(f"probe changed {name} dimensions")
        if name in expected:
            if new.tensor_type.name != expected[name]:
                raise ValueError(f"probe type override was ignored for {name}")
            savings[name] = int(old.n_bytes - new.n_bytes)
        # A byte change outside the intervention would confound the quality measurement.
        elif old.tensor_type != new.tensor_type or not np.array_equal(old.data.view(np.uint8), new.data.view(np.uint8)):
            raise ValueError(f"probe unexpectedly changed {name}")
    return savings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("imatrix", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--probe", action="append", required=True, metavar="TENSOR=TYPE")
    parser.add_argument("--chunks", type=int, default=12)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")

    source_hash, imatrix_hash = sha(args.model), sha(args.imatrix)
    scores = json.loads(args.scores.read_text())
    if (scores["schema"] != 1 or scores["model_sha256"] != source_hash or scores["imatrix_sha256"] != imatrix_hash):
        raise ValueError("the scores belong to a different source or iMatrix")

    reference = gguf.GGUFReader(args.baseline)
    baseline = {tensor.name: tensor for tensor in reference.tensors}
    profiles = {
        row["name"]: {option["type"].upper(): option for option in row["candidates"]}
        for row in scores["tensors"]
    }
    probes = []
    for assignment in args.probe:
        name, sep, codec = assignment.partition("=")
        codec = codec.upper()
        if not sep or name not in baseline or codec not in profiles.get(name, {}):
            parser.error(f"not a scored tensor and type: {assignment}")
        old_type = baseline[name].tensor_type.name
        if codec == old_type or old_type not in profiles[name]:
            parser.error(f"the probe needs two scored types: {assignment}")
        probes.append((name, codec))
    if len(set(probes)) != len(probes):
        parser.error("each probe must be unique")

    args.directory.mkdir(parents=True, exist_ok=True)
    logits = args.directory / "baseline.kld"
    if logits.exists():
        raise ValueError(f"probe reference already exists: {logits}")

    ppl = [
        str(args.bin / "llama-perplexity"), "-ngl", "0", "-t", "4", "-tb", "4",
        "-c", "512", "-b", "512", "-ub", "512", "-fa", "off", "-ctk", "f16", "-ctv", "f16",
        "--chunks", str(args.chunks), "--kl-divergence-base", str(logits),
    ]
    run([*ppl, "-m", str(args.baseline), "-f", str(args.corpus)], args.directory / "baseline.log")
    control_log = args.directory / "control.log"
    run([*ppl, "-m", str(args.baseline), "--kl-divergence"], control_log)

    overrides = {}
    for name, tensor in baseline.items():
        if tensor.tensor_type.name == "F32" and len(tensor.shape) == 1:
            continue
        if re.fullmatch(r"[a-z0-9_.-]+", name) is None:
            raise ValueError(f"tensor name is incompatible with llama.cpp overrides: {name}")
        overrides[name] = tensor.tensor_type.name

    results = []
    for index, (name, codec) in enumerate(probes, 1):
        old_type = baseline[name].tensor_type.name
        tag = f"probe-{index:02d}"
        with tempfile.TemporaryDirectory(prefix=f".{tag}-", dir=args.directory) as directory:
            output = Path(directory) / "probe.gguf"
            recipe = Path(directory) / "types.txt"
            mapping = {**overrides, name: codec}
            recipe.write_text("\n".join(f"^{re.escape(k)}$={value}" for k, value in mapping.items()) + "\n")
            run([str(args.bin / "llama-quantize"), "--imatrix", str(args.imatrix),
                 "--tensor-type-file", str(recipe), str(args.model), str(output), "Q4_K_M", "4"],
                args.directory / f"{tag}-export.log")
            tensor_bytes = check_change(reference, baseline, output, name, codec)
            saved = args.baseline.stat().st_size - output.stat().st_size
            if saved <= 0 or saved != tensor_bytes:
                raise ValueError(f"unexpected file size difference for {name}: {saved} / {tensor_bytes}")
            log = args.directory / f"{tag}-quality.log"
            run([*ppl, "-m", str(output), "--kl-divergence"], log)
        metrics = quality(log)
        first, second = profiles[name][old_type], profiles[name][codec]
        result = {
            "tensor": name,
            "from": old_type,
            "to": codec,
            "saved_bytes": saved,
            "quality": metrics,
            "kl_per_mib_saved": metrics["kl"]["mean"] * (1024 ** 2) / saved,
            "proxy_delta": {
                key: second[key] ** 2 - first[key] ** 2
                for key in ("relative_l2", "relative_activation_l2")
            },
            "log": log.name,
        }
        results.append(result)

    print(json.dumps({
        "schema": 1,
        "method": "single_tensor_downgrade",
        "model_sha256": source_hash,
        "baseline_sha256": sha(args.baseline),
        "imatrix_sha256": imatrix_hash,
        "corpus_sha256": sha(args.corpus),
        "chunks": args.chunks,
        "context": 512,
        "control": quality(control_log),
        "probes": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
