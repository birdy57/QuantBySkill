"""Allocate GGML precision under a byte budget and audit the llama.cpp export."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import gguf
import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array, vstack

from audit_gguf import audit, critical_metadata, payload_sha256, require_same_metadata
from rank_tensor_sensitivity import rank
from execution_profile import ExecutionProfile, SCOPE


@dataclass(frozen=True)
class Option:
    name: str
    tensor_type: str
    payload_bytes: int
    score: float
    extra_matvec_ns: int = 0


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def align(count, boundary):
    return ((count + boundary - 1) // boundary) * boundary


def read_gguf(path):
    reader = gguf.GGUFReader(path)
    shards = reader.fields.get("split.count")
    if shards is not None and shards.contents() > 1:
        raise ValueError(f"{path}: this experiment needs a single GGUF")
    return reader, {tensor.name: tensor for tensor in reader.tensors}


def normalized_shape(shape):
    # The score manifest drops trailing unit axes from the GGUF shape.
    dimensions = [int(size) for size in shape]
    while len(dimensions) > 1 and dimensions[-1] == 1:
        dimensions.pop()
    return dimensions


def permitted(option, baseline_option, measured):
    if (measured is None or option.tensor_type == baseline_option.tensor_type or
            option.payload_bytes > baseline_option.payload_bytes):
        return True
    # With a profile, swaps at or below baseline size need a measured transition.
    key = (option.name, baseline_option.tensor_type, option.tensor_type)
    trial = measured.get(key)
    if trial is None:
        return False
    if trial["saved_bytes"] != baseline_option.payload_bytes - option.payload_bytes:
        raise ValueError(f"measured saving does not match the candidate payload: {key}")
    return trial["meets_kl_limit"] is True


def collect_options(source, baseline, manifest, objective, alignment, measured=None, execution=None):
    rows = {row["name"]: row for row in manifest["tensors"]}
    if len(rows) != len(manifest["tensors"]) or rows.keys() != source.keys() or rows.keys() != baseline.keys():
        raise ValueError("the candidate manifest, model and baseline must cover the same tensors")

    metric = {"activation": "relative_activation_l2", "weight": "relative_l2"}[objective]
    groups = []
    fixed = []
    for name, tensor in source.items():
        row, baseline_tensor = rows[name], baseline[name]
        if (row["shape"] != normalized_shape(tensor.shape) or
                row["type"].upper() != tensor.tensor_type.name or
                row["bytes"] != int(tensor.n_bytes) or
                not np.array_equal(tensor.shape, baseline_tensor.shape)):
            raise ValueError(f"source tensor descriptor mismatch: {name}")

        same_type = tensor.tensor_type == baseline_tensor.tensor_type
        baseline_option = Option(name, baseline_tensor.tensor_type.name, int(baseline_tensor.n_bytes), 0.0)
        if same_type or not row["candidates"]:
            fixed.append(baseline_option)
            continue

        # Options with the same padded size compete on the proxy score alone.
        best_at_size = {}
        for candidate in row["candidates"]:
            relative = candidate[metric]
            if relative is None:
                continue
            if not math.isfinite(relative) or relative < 0:
                raise ValueError(f"invalid reconstruction error for {name}")
            codec = gguf.GGMLQuantizationType[candidate["type"].upper()]
            block, block_bytes = gguf.GGML_QUANT_SIZES[codec]
            size = int(tensor.n_elements) // block * block_bytes
            if int(tensor.shape[0]) % block or candidate["bytes"] != size:
                raise ValueError(f"invalid payload size for {name} in {codec.name}")
            option = Option(name, codec.name, size, relative * relative)
            if ((execution is not None and not execution.permits(name, codec.name)) or
                    not permitted(option, baseline_option, measured)):
                continue
            cost = align(size, alignment)
            if cost not in best_at_size or option.score < best_at_size[cost].score:
                best_at_size[cost] = option
        if best_at_size and (measured is None or any(option.tensor_type == baseline_option.tensor_type
                                                    for option in best_at_size.values())):
            groups.append([best_at_size[cost] for cost in sorted(best_at_size)])
        else:
            fixed.append(baseline_option)
    return groups, fixed


def collect_placement(baseline, manifest):
    corpora = [record["corpus_sha256"] for record in manifest["corpora"]]
    if len(corpora) < 2 or len(set(corpora)) != len(corpora):
        raise ValueError("placement requires two or more distinct fitting corpora")
    trials = {}
    options = {}
    for trial in manifest["trials"]:
        name, codec = trial["tensor"], trial["to"]
        key = (name, codec)
        if name not in baseline or key in trials:
            raise ValueError(f"unknown or duplicate placement trial: {key}")
        original = baseline[name]
        if trial["from"] != original.tensor_type.name or codec == trial["from"]:
            raise ValueError(f"invalid baseline type for placement: {key}")
        block, block_bytes = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[codec]]
        size = int(original.n_bytes)
        if (len(original.shape) != 2 or int(original.shape[0]) % block or trial["bytes"] != size or
                int(original.n_elements) // block * block_bytes != size):
            raise ValueError(f"placement must preserve tensor payload size: {key}")
        if not re.fullmatch(r"[a-f0-9]{64}", trial["payload_sha256"]):
            raise ValueError(f"invalid placement payload identity: {key}")
        if set(trial["quality"]) != set(corpora):
            raise ValueError(f"missing or unexpected quality observations for {key}")
        gains = []
        for quality in trial["quality"].values():
            before, after = quality["baseline_kl"], quality["candidate_kl"]
            if not all(math.isfinite(kl) and kl >= 0 for kl in (before, after)):
                raise ValueError(f"invalid quality observations for {key}")
            gains.append(before - after)
        before, after = trial["baseline_matvec_us"], trial["candidate_matvec_us"]
        if not all(math.isfinite(time) and time > 0 for time in (before, after)):
            raise ValueError(f"invalid matvec cost for {key}")
        extra = math.ceil(max(0, after - before) * 1000)
        trials[key] = {**trial, "min_kl_gain": min(gains), "extra_matvec_ns": extra}
        # A gain on one corpus cannot make up for a regression on another here.
        if min(gains) > 0:
            options.setdefault(name, []).append(Option(name, codec, size, -min(gains), extra))

    groups, fixed = [], []
    for name, tensor in baseline.items():
        option = Option(name, tensor.tensor_type.name, int(tensor.n_bytes), 0.0)
        if name in options:
            groups.append([option, *options[name]])
        else:
            fixed.append(option)
    return groups, fixed, trials


def solve(groups, variable_budget, alignment, exact, seconds, max_extra_matvec_ns=None, *, execution=None):
    if execution is not None:
        groups = [[option for option in group if execution.permits(option.name, option.tensor_type)] for group in groups]
        if any(not group for group in groups):
            raise ValueError("execution profile leaves a tensor without feasible options")
    sizes = [[align(option.payload_bytes, alignment) for option in group] for group in groups]
    minima = [min(group) for group in sizes]
    floor = sum(minima)
    spare = variable_budget - floor
    if spare < 0:
        raise ValueError(f"variable budget is {spare * -1} bytes below the minimum")
    if not groups:
        if exact and spare != 0:
            raise ValueError("the fixed tensors cannot reach the requested exact budget")
        return [], {"status": "fixed", "mip_gap": 0.0}

    # Charge each tensor its minimum up front, then solve in units of the common increment.
    increments = [size - low for group, low in zip(sizes, minima) for size in group]
    unit = math.gcd(*increments) or 1
    if exact and spare % unit:
        raise ValueError("the exact budget is incompatible with the increments between tensor types")
    bound = spare // unit
    options = [option for group in groups for option in group]
    variables = len(options)
    group_indices = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    cols = np.arange(variables)
    matrix = coo_array(
        (np.concatenate((np.ones(variables), np.asarray(increments) // unit)),
         (np.concatenate((group_indices, np.full(variables, len(groups)))), np.tile(cols, 2))),
        shape=(len(groups) + 1, variables),
    ).tocsc()
    lower = np.append(np.ones(len(groups)), bound if exact else -np.inf)
    upper = np.append(np.ones(len(groups)), bound)
    if max_extra_matvec_ns is not None:
        matrix = vstack((matrix, coo_array([[opt.extra_matvec_ns for opt in options]])), format="csc")
        lower = np.append(lower, -np.inf)
        upper = np.append(upper, max_extra_matvec_ns)
    result = milp(
        c=np.array([option.score for option in options]),
        integrality=np.ones(variables),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"time_limit": seconds, "mip_rel_gap": 0.001},
    )
    if result.status not in (0, 1) or result.x is None:
        raise ValueError(f"no feasible allocation returned: {result.message}")
    # A time-limited solve can return an incumbent. Check its byte cost in exact integers.
    rounded = np.rint(result.x).astype(int)
    if np.max(np.abs(rounded - result.x)) > 1e-6 or np.any((rounded < 0) | (rounded > 1)):
        raise ValueError("solver did not return a binary assignment")
    selected = [option for option, chosen in zip(options, rounded) if chosen == 1]
    cost = sum(align(option.payload_bytes, alignment) for option in selected)
    if (len(selected) != len(groups) or len({option.name for option in selected}) != len(groups) or
            cost > variable_budget or (exact and cost != variable_budget)):
        raise ValueError("solver assignment violates the integer byte budget or tensor coverage")
    if max_extra_matvec_ns is not None and sum(opt.extra_matvec_ns for opt in selected) > max_extra_matvec_ns:
        raise ValueError("solver assignment violates the integer matvec budget")

    return selected, {
        "status": int(result.status),
        "message": result.message,
        "mip_gap": result.mip_gap,
        "proxy_sum": math.fsum(option.score for option in selected),
        "options": variables,
        "scipy_version": scipy_version,
    }


def write_types(path, mapping):
    lines = []
    for name, codec in mapping.items():
        if re.fullmatch(r"[a-z0-9_.-]+", name) is None:
            raise ValueError(f"tensor name is incompatible with llama.cpp overrides: {name}")
        lines.append(f"^{re.escape(name)}$={codec}")
    path.write_text("\n".join(lines) + "\n")


def export(args, source, baseline_reader, baseline, metadata, allocation, fixed_names, budget, predicted,
           input_hashes, expected_payloads=None):
    if args.output.exists() or args.output.is_symlink():
        raise ValueError(f"output already exists: {args.output}")

    with tempfile.TemporaryDirectory(prefix=".quantbyskill-", dir=args.output.parent) as directory:
        staged = Path(directory) / "model.gguf"
        overrides = Path(directory) / "types.txt"
        write_types(overrides, {o.name: o.tensor_type for o in allocation
                                if source[o.name].tensor_type.name != o.tensor_type})

        with args.log.open("x") as log:
            subprocess.run(
                [str(args.quantizer), "--imatrix", str(args.imatrix), "--tensor-type-file", str(overrides),
                 str(args.model), str(staged), args.preset, str(args.threads)],
                stdout=log, stderr=subprocess.STDOUT, check=True,
            )

        info = audit(source, metadata, staged)
        actual = info["file_bytes"]
        if actual > budget or (args.exact_budget and actual != budget):
            raise ValueError(f"GGUF file size {actual} violates budget {budget} (predicted {predicted})")
        output_reader, output = read_gguf(staged)
        if expected_payloads is not None:
            require_same_metadata(baseline_reader, output_reader)
        for option in allocation:
            written = output[option.name]
            if written.tensor_type.name != option.tensor_type or written.n_bytes != option.payload_bytes:
                raise ValueError(f"requested type or byte count was not honored: {option.name}")
            original = baseline[option.name]
            same_type = option.tensor_type == original.tensor_type.name
            if option.name in fixed_names or (same_type and (args.sensitivity_profile or expected_payloads is not None)):
                if not np.array_equal(written.data.view(np.uint8), original.data.view(np.uint8)):
                    raise ValueError(f"preserved tensor differs from the baseline: {option.name}")
            if expected_payloads is not None and not same_type:
                if payload_sha256(written) != expected_payloads[option.name]:
                    raise ValueError(f"exported tensor differs from the profiled payload: {option.name}")

        for path, digest in input_hashes.items():
            if sha256(path) != digest:
                raise ValueError(f"input changed during allocation or export: {path}")
        digest = sha256(staged)
        # Publish only after the byte checks. The link fails if another writer claimed the path.
        os.link(staged, args.output)
        return info, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="candidate scores or measured equal-size placement profile")
    parser.add_argument("model", type=Path, help="original model used to compute the candidates")
    parser.add_argument("imatrix", type=Path, help="importance matrix used to compute the candidates")
    parser.add_argument("baseline", type=Path, help="standard GGUF made from the same model with --preset")
    parser.add_argument("output", type=Path)
    parser.add_argument("--quantizer", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--objective", choices=["weight", "activation"], help="local score objective, default activation")
    parser.add_argument("--preset", default="Q4_K_M")
    parser.add_argument("--budget-bytes", type=int, help="default: baseline file size")
    parser.add_argument("--exact-budget", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--sensitivity-profile", type=Path, action="append", default=[],
                        help="single-tensor inference profile, repeat for each evaluation corpus")
    parser.add_argument("--max-tensor-kl", type=float,
                        help="allow a cheaper alternative only if it meets this KL ceiling on every profile")
    parser.add_argument("--max-extra-matvec-us", type=float,
                        help="optional cap on total measured single-core matvec overhead for a placement profile")
    parser.add_argument("--execution-profile", type=Path, help="optional measured cost profile")
    parser.add_argument("--execution-scope", type=Path, help=f"runtime scope JSON with {', '.join(SCOPE)}")
    args = parser.parse_args()
    if bool(args.execution_profile) != bool(args.execution_scope):
        parser.error("--execution-profile and --execution-scope must be supplied together")
    if args.threads <= 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--threads and --seconds must be positive")

    if args.log.resolve() == args.output.resolve():
        parser.error("the log and output must use different paths")
    if bool(args.sensitivity_profile) != (args.max_tensor_kl is not None):
        parser.error("--sensitivity-profile and --max-tensor-kl must be used together")
    if args.max_tensor_kl is not None and (not math.isfinite(args.max_tensor_kl) or args.max_tensor_kl < 0):
        parser.error("--max-tensor-kl must be finite and nonnegative")

    input_hashes = {path: sha256(path) for path in (args.model, args.imatrix, args.baseline, args.candidates,
                                                  *args.sensitivity_profile)}
    execution = None
    if args.execution_profile:
        for path in (args.execution_profile, args.execution_scope):
            input_hashes[path] = sha256(path)
        execution = ExecutionProfile.load(args.execution_profile, json.loads(args.execution_scope.read_text()))
    manifest = json.loads(args.candidates.read_text())
    model_hash, imatrix_hash = input_hashes[args.model], input_hashes[args.imatrix]
    if (manifest["schema"] != 1 or manifest["model_sha256"] != model_hash or
            manifest["imatrix_sha256"] != imatrix_hash):
        raise ValueError("candidate scores do not match the model and importance matrix")

    placement = manifest.get("method") == "equal_size_placement"
    max_extra_ns = None
    if placement:
        if args.objective is not None or args.sensitivity_profile:
            parser.error("placement uses its measured KL objective and corpus evidence")
        input_hashes[args.quantizer] = sha256(args.quantizer)
        if (manifest["baseline_sha256"] != input_hashes[args.baseline] or
                manifest["quantizer_sha256"] != input_hashes[args.quantizer]):
            raise ValueError("placement profile belongs to a different baseline or quantizer")
    if args.max_extra_matvec_us is not None:
        budget_ns = args.max_extra_matvec_us * 1000
        if not placement or not 0 <= budget_ns <= 2**53:
            parser.error("--max-extra-matvec-us requires placement and a finite nonnegative limit")
        max_extra_ns = math.floor(budget_ns)

    ranking = None
    measured = None
    if args.sensitivity_profile:
        profiles = [json.loads(path.read_text()) for path in args.sensitivity_profile]
        ranking = rank(manifest, profiles, args.max_tensor_kl)
        if ranking["baseline_sha256"] != input_hashes[args.baseline]:
            raise ValueError("sensitivity profiles use a different baseline GGUF")
        measured = {(row["tensor"], row["from"], row["to"]): row for row in ranking["ranked_transitions"]}

    original, source = read_gguf(args.model)
    baseline_reader, baseline = read_gguf(args.baseline)
    metadata = critical_metadata(original)
    if execution is not None and execution.scope["architecture"] != original.fields["general.architecture"].contents():
        raise ValueError("execution profile belongs to a different model architecture")
    if metadata != critical_metadata(baseline_reader) or original.alignment != baseline_reader.alignment:
        raise ValueError("the baseline must preserve model metadata and GGUF alignment")

    baseline_size = args.baseline.stat().st_size
    alignment = baseline_reader.alignment
    # Metadata and its padding consume the same budget as the aligned tensor payloads.
    header = baseline_size - sum(align(t.n_bytes, alignment) for t in baseline.values())
    if header != baseline_reader.data_offset:
        raise ValueError("baseline layout does not use fully aligned tensor payloads")
    budget = baseline_size if args.budget_bytes is None else args.budget_bytes
    objective = "measured_kl" if placement else args.objective or "activation"
    placement_trials = None
    if placement:
        groups, fixed, placement_trials = collect_placement(baseline, manifest)
    else:
        groups, fixed = collect_options(source, baseline, manifest, objective, alignment, measured, execution)
    if execution is not None:
        execution.require_all(fixed)
    fixed_cost = sum(align(option.payload_bytes, alignment) for option in fixed)
    selected, solver = solve(groups, budget - header - fixed_cost, alignment, args.exact_budget, args.seconds,
                             max_extra_ns, execution=execution)
    allocation = sorted([*fixed, *selected], key=lambda option: option.name)
    fixed_names = {option.name for option in fixed}
    predicted = header + sum(align(option.payload_bytes, alignment) for option in allocation)
    expected_payloads = None
    placement_record = None
    if placement_trials is not None:
        selected_keys = {(option.name, option.tensor_type) for option in selected}
        evaluated = [{**trial, "selected": key in selected_keys} for key, trial in placement_trials.items()]
        expected_payloads = {row["tensor"]: row["payload_sha256"] for row in evaluated if row["selected"]}
        placement_record = {
            "profile_sha256": input_hashes[args.candidates],
            "max_extra_matvec_ns": max_extra_ns,
            "estimated_extra_matvec_ns": sum(option.extra_matvec_ns for option in selected),
            "host": manifest["host"],
            "corpora": manifest["corpora"],
            "trials": evaluated,
        }
    info, output_hash = export(
        args, source, baseline_reader, baseline, metadata, allocation, fixed_names, budget, predicted,
        input_hashes, expected_payloads
    )

    sensitivity = None
    if ranking is not None:
        sensitivity = {
            "max_tensor_kl": args.max_tensor_kl,
            "corpus_sha256": ranking["corpora"],
            "profile_sha256": [input_hashes[path] for path in args.sensitivity_profile],
            "selected_downgrades": [
                measured[(option.name, baseline[option.name].tensor_type.name, option.tensor_type)]
                for option in allocation if option.payload_bytes < baseline[option.name].n_bytes
            ],
        }

    print(json.dumps({
        "schema": 1,
        "model_sha256": model_hash,
        "imatrix_sha256": imatrix_hash,
        "baseline_sha256": input_hashes[args.baseline],
        "ggml_revision": manifest["ggml_revision"],
        "objective": objective,
        "preset": args.preset,
        "budget_bytes": budget,
        "exact_budget": args.exact_budget,
        "predicted_bytes": predicted,
        "output_sha256": output_hash,
        "export": info,
        "solver": solver,
        "sensitivity": sensitivity,
        "placement": placement_record,
        **({"execution": {
            "profile_sha256": input_hashes[args.execution_profile],
            "scope": execution.scope,
            "matched_tensors": {o.name: asdict(cost) for o in allocation
                                if (cost := execution.cost(o.name, o.tensor_type)) is not None},
            "native_confirmation_required": True,
        }} if execution is not None else {}),
        "tensors": [
            {"name": o.name, "type": o.tensor_type, "bytes": o.payload_bytes,
             "fixed": o.name in fixed_names, "score": o.score if o.name not in fixed_names else None}
            for o in allocation
        ],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
