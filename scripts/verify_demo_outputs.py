"""Validate the exported GGUF receipts and print the matched native comparison."""

import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(directory, budget, exact):
    summaries = {}
    for mode in ("universal", "specialized", "hybrid"):
        output = directory / mode
        model = output / "model.gguf"
        report = load(output / "report.json")
        require(report["status"] == "ok" and report["mode"] == mode, f"{mode}: no accepted export")
        require(0 < model.stat().st_size <= budget, f"{mode}: invalid file budget")
        require(sha256(model) == report["output_sha256"], f"{mode}: output digest mismatch")
        rows = {entry["name"]: entry for entry in report["candidates"]}
        selected = rows[report["selected"]]
        reference = rows[report["calibrated_reference"]]
        require(selected["file_bytes"] == model.stat().st_size, f"{mode}: incorrect recorded size")
        require("decision" in report and "holdout" in selected and "holdout" in reference, f"{mode}: missing evidence")
        require(len({info["sha256"] for key, info in report["inputs"].items() if key != "model"})
                == len(report["inputs"]) - 1, f"{mode}: non-distinct corpus partitions")
        summaries[mode] = {
            "decision": report["decision"],
            "selected": selected["name"],
            "selected_profile": report["selected_profile"],
            "bytes": selected["file_bytes"],
            "sha256": selected["sha256"],
            "holdout": selected["holdout"],
            "native_reference": reference["name"],
            "native_reference_bytes": reference["file_bytes"],
            "native_holdout": reference["holdout"],
        }
        if mode != "universal":
            require("priority_holdout" in selected, f"{mode}: missing domain measurement")
            summaries[mode]["domain_holdout"] = selected["priority_holdout"]

    exact_model = directory / "exact.gguf"
    plan = load(directory / "exact-plan.json")
    require(exact_model.stat().st_size == exact and plan["exact_budget"], "exact-byte export missed its budget")
    require(sha256(exact_model) == plan["output_sha256"], "exact-byte export digest mismatch")
    failure = load(directory / "impossible" / "report.json")
    require(failure["status"] == "failed" and failure["output"] is None
            and not (directory / "impossible" / "model.gguf").exists()
            and "within the physical budget" in failure["error"], "impossible budget did not fail cleanly")
    summaries["exact_bytes"] = exact
    summaries["impossible_ceiling_rejected"] = True
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("budget", type=int)
    parser.add_argument("exact", type=int)
    args = parser.parse_args()
    verify(args.directory, args.budget, args.exact)
