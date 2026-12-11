"""Rank tensor downgrades by measured loss per byte across matched corpora."""

import argparse
import json
import math
from pathlib import Path


def rank(candidates, profiles, max_kl):
    if candidates["schema"] != 1 or any(p["schema"] != 1 or p["method"] != "single_tensor_downgrade"
                                        for p in profiles):
        raise ValueError("unsupported candidate or sensitivity schema")
    first = profiles[0]
    identity_fields = ("model_sha256", "imatrix_sha256", "baseline_sha256", "chunks", "context")
    if any(first[key] != p[key] for p in profiles for key in identity_fields):
        raise ValueError("profiles use different models, recipes, calibration or evaluation settings")
    if any(first[key] != candidates[key] for key in ("model_sha256", "imatrix_sha256")):
        raise ValueError("profiles do not match the candidate scores")

    corpora = [p["corpus_sha256"] for p in profiles]
    if len(set(corpora)) != len(corpora):
        raise ValueError("the corpora must be distinct")

    available = {t["name"]: {q["type"].upper() for q in t["candidates"]} for t in candidates["tensors"]}
    groups = {}
    for p in profiles:
        corpus = p["corpus_sha256"]
        for trial in p["probes"]:
            name, original, target = trial["tensor"], trial["from"], trial["to"]
            key = (name, original, target)
            if not {original, target} <= available.get(name, set()) or original == target:
                raise ValueError(f"unknown scored transition: {key}")
            saved, loss = trial["saved_bytes"], trial["quality"]["kl"]["mean"]
            if saved <= 0 or loss < 0 or not math.isfinite(loss):
                raise ValueError(f"invalid saving or KL for {key}")
            measured = groups.setdefault(key, {"saved_bytes": saved, "kl_by_corpus": {}})
            if measured["saved_bytes"] != saved or corpus in measured["kl_by_corpus"]:
                raise ValueError(f"inconsistent or duplicate measurement: {key}")
            measured["kl_by_corpus"][corpus] = loss

    ranking = []
    for (name, original, target), measured in groups.items():
        worst = max(measured["kl_by_corpus"].values())
        complete = set(measured["kl_by_corpus"]) == set(corpora)
        ranking.append({
            "tensor": name, "from": original, "to": target, **measured,
            "measured_on_all_corpora": complete,
            "worst_kl": worst,
            "worst_kl_per_mib_saved": worst * 1024 ** 2 / measured["saved_bytes"],
            "meets_kl_limit": worst <= max_kl if complete and max_kl is not None else None,
        })
    ranking.sort(key=lambda t: (not t["measured_on_all_corpora"], t["worst_kl_per_mib_saved"], t["tensor"]))
    measured_names = {r["tensor"] for r in ranking}
    return {
        "schema": 1,
        **{key: first[key] for key in identity_fields},
        "corpora": corpora,
        "max_kl": max_kl,
        "tensors_with_local_scores": sum(bool(options) for options in available.values()),
        "tensors_probed": len(measured_names),
        "scored_without_probe": sorted(name for name, options in available.items() if options and name not in measured_names),
        "without_local_scores": sorted(name for name, options in available.items() if not options),
        "ranked_transitions": ranking,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("profiles", type=Path, nargs="+")
    parser.add_argument("--max-kl", type=float, help="optional mean KL ceiling across all supplied corpora")
    args = parser.parse_args()
    if args.max_kl is not None and (args.max_kl < 0 or not math.isfinite(args.max_kl)):
        parser.error("--max-kl must be finite and nonnegative")
    candidates = json.loads(args.candidates.read_text())
    profiles = [json.loads(path.read_text()) for path in args.profiles]
    print(json.dumps(rank(candidates, profiles, args.max_kl), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
