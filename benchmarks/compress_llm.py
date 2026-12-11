"""Calibrate, select and validate a compressed GGUF under a physical byte ceiling."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

import numpy as np

from audit_gguf import audit, critical_metadata
from llama_workflow import read_metrics, run
from paired_smollm2_quality import DRAWS, GROUP_SIZE, SEED, group_means
from select_precision import read_gguf, sha256


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRESETS = ("IQ3_S", "IQ4_NL", "Q4_K_M", "Q8_0")
CORPUS_SPLITS = ("calibration", "selection", "holdout")
RECOVERABLE = (ValueError, KeyError, OSError, RuntimeError, subprocess.TimeoutExpired)


def write_json(path, record):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def paired_samples(reference, candidate, windows, seed=SEED):
    # Pair corresponding windows before resampling so both models see the same text.
    difference = group_means(candidate, chunks=windows) - group_means(reference, chunks=windows)
    groups = len(difference)
    draws = np.random.default_rng(seed).integers(0, groups, (DRAWS, groups))
    return difference[draws].mean(axis=1), groups


def upper_bounds(samples):
    upper = np.quantile(samples, 0.95, axis=0)
    return dict(kl_increase_upper_95=float(upper[1]),
                ppl_relative_increase_upper_95=float(np.expm1(upper[0])))


def paired_bounds(reference, candidate, windows):
    samples, groups = paired_samples(reference, candidate, windows)
    return dict(**upper_bounds(samples), groups=groups)


def quality_order(candidate, split="selection"):
    quality = candidate[split]
    return quality["kl"], quality["ppl"], candidate["file_bytes"], candidate["name"]


def evaluation_splits(args, split):
    return (split, f"priority_{split}") if args.priority_language or args.domain else (split,)


def quality_weights(args, split):
    if args.domain and args.mode == "hybrid":
        return {split: 1 - args.domain_weight, f"priority_{split}": args.domain_weight}
    return {evaluation_splits(args, split)[-1]: 1.0}


def configure_profile(parser, args):
    domain_options = (args.domain, args.domain_corpus_dir, args.domain_calibration_windows,
                      args.domain_windows, args.domain_weight)
    if args.priority_language:
        if args.mode is not None or any(value is not None for value in domain_options):
            parser.error("--priority-language uses its own profile; choose either language priority or --mode")
        args.mode = "hybrid"
        args.priority_language = args.priority_language.lower()
        if not re.fullmatch(r"[a-z]{2,3}(-[a-z0-9]{2,8})*", args.priority_language):
            parser.error("--priority-language expects a language tag such as fr or pt-BR")
        args.priority_corpus_dir = (args.priority_corpus_dir or ROOT / "corpora/language-priority"
                                    / args.priority_language).resolve()
        multiplier = 3
        prefix = "priority"
    else:
        args.mode = args.mode or "universal"
        if any(value is not None for value in (args.priority_corpus_dir, args.priority_calibration_windows,
                                               args.priority_windows)):
            parser.error("priority corpus and window options require --priority-language")
        if args.mode == "universal":
            if any(value is not None for value in domain_options):
                parser.error("domain options require --mode specialized or --mode hybrid")
            return
        if not args.domain or not args.domain.strip() or args.domain_corpus_dir is None:
            parser.error("--mode specialized and --mode hybrid require --domain and --domain-corpus-dir")
        if args.mode == "hybrid":
            if args.domain_weight is None:
                args.domain_weight = 0.5
            if not 0 < args.domain_weight < 1:
                parser.error("--domain-weight must be between 0 and 1, exclusive")
        elif args.domain_weight is not None:
            parser.error("--domain-weight requires --mode hybrid")
        args.domain = args.domain.strip()
        args.priority_corpus_dir = args.domain_corpus_dir.resolve()
        args.priority_calibration_windows = args.domain_calibration_windows
        args.priority_windows = args.domain_windows
        multiplier = 1
        prefix = "domain"
    if args.priority_calibration_windows is None:
        args.priority_calibration_windows = multiplier * args.calibration_windows
    if args.priority_windows is None:
        args.priority_windows = multiplier * args.windows
    if args.priority_calibration_windows < 1:
        parser.error(f"--{prefix}-calibration-windows must be positive")
    if args.priority_windows < 2 * GROUP_SIZE or args.priority_windows % GROUP_SIZE:
        parser.error(f"--{prefix}-windows must be a multiple of {GROUP_SIZE} and use at least two groups")


def profile_quality(row, weights):
    kl = sum(weight * row[split]["kl"] for split, weight in weights.items())
    # Log perplexity is mean token loss, which is the quantity to average across corpora.
    nll = sum(weight * math.log(row[split]["ppl"]) for split, weight in weights.items())
    return kl, nll


def within_margins(candidate, reference, args):
    return (candidate["kl"] <= reference["kl"] + args.kl_margin
            and candidate["ppl"] <= reference["ppl"] * (1 + args.ppl_margin))


def pick_reference(stock, args):
    measured = [row for row in stock if row["status"] == "measured"]
    anchor = min(measured, key=quality_order, default=None)
    if anchor is None or not args.priority_language:
        return anchor
    eligible = [row for row in measured if within_margins(row["selection"], anchor["selection"], args)]
    return min(eligible, key=lambda row: quality_order(row, "priority_selection"))


def pick_challenger(candidates, reference, args):
    splits = evaluation_splits(args, "selection")
    weights = quality_weights(args, "selection")
    control_kl, control_nll = profile_quality(reference, weights)
    eligible = []
    for row in candidates:
        if row["status"] != "measured" or not all(within_margins(row[split], reference[split], args) for split in splits):
            continue
        kl, nll = profile_quality(row, weights)
        if row["file_bytes"] < reference["file_bytes"] or kl < control_kl or nll < control_nll:
            eligible.append(row)

    def rank(row):
        kl, nll = profile_quality(row, weights)
        return kl, nll, row["file_bytes"], row["name"]

    if args.objective == "size":
        return min(eligible, key=lambda row: (row["file_bytes"], *rank(row)), default=None)
    return min(eligible, key=rank, default=None)


class Compression:
    def __init__(self, args):
        self.args = args
        self.out = args.output.resolve()
        self.imatrix = self.out / "imatrix.gguf"
        self.general_imatrix = self.out / "imatrix-general.gguf" if args.domain else self.imatrix
        self.quantizer = args.bin / "llama-quantize"
        self.perplexity = args.bin / "llama-perplexity"
        self.placement = ["-ngl", args.gpu_layers, "-fa", "off", "-ctk", "f16", "-ctv", "f16",
                          "-t", args.threads, "-tb", args.threads]
        if args.devices:
            self.placement += ["--device", args.devices, "--split-mode", "layer"]
        self.context = ["-c", args.context, "-b", args.context, "-ub", args.context]
        corpora = {split: getattr(args, split) for split in CORPUS_SPLITS}
        if args.priority_language or args.domain:
            corpora.update({f"priority_{split}": args.priority_corpus_dir / f"{split}.txt" for split in CORPUS_SPLITS})
        paths = {"model": args.model, **corpora}
        if args.official_model:
            paths["official_model"] = args.official_model
        self.inputs = {name: dict(path=str(path), sha256=sha256(path)) for name, path in paths.items()}
        # Reject a corpus reused under a different filename.
        if len({self.inputs[name]["sha256"] for name in corpora}) != len(corpora):
            raise ValueError("calibration, selection and holdout corpora must all have distinct contents")
        original, self.source = read_gguf(args.model)
        if any(t.tensor_type.name not in {"F32", "F16", "BF16"} for t in self.source.values()):
            raise ValueError("provide a single unquantized F32, F16 or BF16 GGUF")
        self.metadata = critical_metadata(original)
        if args.official_model:
            official, _ = read_gguf(args.official_model)
            for key in ("general.architecture", "tokenizer.ggml.tokens"):
                if original.fields[key].contents() != official.fields[key].contents():
                    raise ValueError(f"official model differs from the original in {key}")
        self.report = dict(
            schema=1, status="running", inputs=self.inputs, host=platform.node(),
            command=[sys.executable, *sys.argv],
            cuda_environment={name: os.environ.get(name) for name in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES")},
            source_bytes=args.model.stat().st_size, max_bytes=args.max_bytes, objective=args.objective, mode=args.mode,
            parameters=sum(int(t.n_elements) for t in self.source.values()),
            context=args.context, calibration_windows=args.calibration_windows, windows=args.windows,
            placement=self.placement, max_kl=args.max_kl,
            margins=dict(kl_absolute=args.kl_margin, ppl_relative=args.ppl_margin), candidates=[],
        )
        if args.priority_language:
            self.report["language_priority"] = dict(language=args.priority_language,
                calibration_windows=args.priority_calibration_windows, evaluation_windows=args.priority_windows)
        if args.domain:
            self.report["domain_profile"] = dict(
                name=args.domain, quality_weights=quality_weights(args, "selection"),
                domain_metrics=dict(selection="priority_selection", holdout="priority_holdout"),
                general_calibration_windows=args.calibration_windows if args.mode == "hybrid" else 0,
                domain_calibration_windows=args.priority_calibration_windows,
                evaluation_windows=args.priority_windows,
            )
        if args.official_model:
            self.report["official"] = dict(name="official", file_bytes=args.official_model.stat().st_size,
                                           sha256=self.inputs["official_model"]["sha256"])

    def execute(self, label, command, *, stdout=None, cwd=None):
        return run(command, self.out / f"{label}.log", self.args.timeout, stdout=stdout, cwd=cwd)

    def calibrate(self):
        args = self.args
        collector = args.bin / "llama-imatrix"
        tools = [collector, self.quantizer, self.perplexity, args.quantbyskill]
        self.report["tools"] = {tool.name: dict(path=str(tool), sha256=sha256(tool)) for tool in tools}
        self.execute("llama-version", [self.perplexity, "--version"])
        self.report["llama_version"] = (self.out / "llama-version.log").read_text().strip()
        # Keep the general calibration available as the control for domain runs.
        if args.priority_language or args.domain:
            general = self.out / "imatrix-general.gguf"
            priority = self.imatrix if args.mode == "specialized" else self.out / "imatrix-priority.gguf"
            self.collect(collector, "calibration", args.calibration_windows, general)
            self.collect(collector, "priority_calibration", args.priority_calibration_windows, priority)
            self.report["imatrix_components"] = {p.name: sha256(p) for p in (general, priority)}
            if args.mode == "hybrid":
                self.execute("merge-calibration", [collector, "-m", args.model, "--in-file",
                                                    f"{general.name},{priority.name}", *self.context, "-o", self.imatrix],
                             cwd=self.out)
        else:
            self.collect(collector, "calibration", args.calibration_windows, self.imatrix)
        self.report["imatrix_sha256"] = sha256(self.imatrix)

    def collect(self, collector, split, windows, output):
        args = self.args
        calibration = [collector, "-m", args.model, "-f", self.inputs[split]["path"], *self.placement, *self.context,
                       "--chunks", windows, "-o", output]
        if args.gpu_layers:
            calibration.append("--verbose")
        self.report[f"{split}_seconds"] = self.execute(split, calibration)
        log = (self.out / f"{split}.log").read_text()
        if f"computing over {windows} chunks," not in log:
            raise ValueError(f"{split} did not process {windows} windows; check {split}.log")
        if args.gpu_layers:
            offloaded = re.findall(r"offloaded ([1-9]\d*)/(\d+) layers to GPU", log)
            if not offloaded:
                raise ValueError(f"requested GPU layers were not offloaded; check {split}.log")
            self.report[f"{split}_gpu_layers"] = list(map(int, offloaded[-1]))

    def windows(self, split):
        return self.args.priority_windows if split.startswith("priority_") else self.args.windows

    def teacher(self, split, corpus=None):
        # Reuse the logits from the unquantized source for every candidate on this split.
        path = self.out / f"{split}.kld"
        self.execute(f"{split}-teacher", [self.perplexity, "-m", self.args.model, "-f",
                     corpus if corpus is not None else self.inputs[split]["path"], *self.placement, *self.context,
                     "--chunks", self.windows(split), "--kl-divergence-base", path])
        return path

    def measure(self, row, split, teacher):
        label = f"{split}-{row['name']}"
        model = self.args.official_model if row["name"] == "official" else self.out / row["file"]
        duration = self.execute(label, [self.perplexity, "-m", model, *self.placement, *self.context,
                                "--chunks", self.windows(split), "--kl-divergence-base", teacher,
                                "--kl-divergence", "--check-tensors"])
        log = self.out / f"{label}.log"
        group_means(log, chunks=self.windows(split))
        row[split] = dict(**read_metrics(log), seconds=duration, log=log.name)

    def candidate(self, name, family, make, teacher, ceiling):
        path = self.out / f"{name}.gguf"
        row = dict(name=name, family=family, file=path.name)
        self.report["candidates"].append(row)
        try:
            row["quant_seconds"] = make(path)
            row.update(audit(self.source, self.metadata, path))
            row["sha256"] = sha256(path)
            # Check the serialized budget before spending time on corpus evaluation.
            if row["file_bytes"] > ceiling or row["file_bytes"] >= self.report["source_bytes"]:
                row["status"] = "outside_budget"
            else:
                for split, logits in teacher.items():
                    self.measure(row, split, logits)
                row["status"] = "measured"
        except RECOVERABLE as error:
            row.update(status="failed", error=str(error))
        print(f"{name}: {row['status']}", file=sys.stderr, flush=True)
        return row

    def standard(self, preset, teacher, imatrix, prefix="stock"):
        name = f"{prefix}-{preset.lower()}" if preset else f"{prefix}-adaptive"
        state = "adaptive.state" if prefix == "stock" else f"{name}.state"
        switches = [] if preset else ["--target-size", f"{self.args.max_bytes}b", "--state-file",
                                      self.out / state]

        def make(path):
            return self.execute(f"export-{name}", [self.quantizer, "--imatrix", imatrix, *switches,
                                self.args.model, path, preset or "Q4_K_M", self.args.threads])

        return self.candidate(name, "llama.cpp", make, teacher, self.args.max_bytes)

    def mixed(self, reference, teacher):
        scores = self.out / "weights.json"
        args = self.args
        try:
            self.report["profiling_seconds"] = self.execute(
                "score-weights", [args.quantbyskill, "candidates", args.model, self.imatrix], stdout=scores)
            self.report["ggml_revision"] = json.loads(scores.read_text())["ggml_revision"]
        except RECOVERABLE as error:
            self.report["profiling_error"] = str(error)
            return []

        def try_objective(objective):
            name = f"quantbyskill-{objective}"

            def make(path):
                return self.execute(f"export-{name}", [sys.executable, ROOT / "benchmarks/select_precision.py",
                                    scores, args.model, self.imatrix, self.out / reference["file"], path,
                                    "--quantizer", self.quantizer, "--threads", args.threads,
                                    "--log", self.out / f"quantize-{name}.log", "--objective", objective,
                                    "--seconds", args.solver_seconds], stdout=self.out / f"plan-{name}.json")

            return self.candidate(name, "QuantBySkill", make, teacher, reference["file_bytes"])

        return [try_objective(objective) for objective in ("activation", "weight")]

    def confirm(self, reference, challenger):
        splits = evaluation_splits(self.args, "holdout")
        weights = quality_weights(self.args, "holdout")
        teachers = {split: self.teacher(split) for split in splits}
        for split, teacher in teachers.items():
            self.measure(reference, split, teacher)
            if self.args.official_model:
                self.measure(self.report["official"], split, teacher)
        self.report["selected"] = reference["name"]
        if challenger is None:
            self.report["decision"] = "no_challenger_on_selection"
            return reference
        try:
            weighted_samples = []
            for index, (split, teacher) in enumerate(teachers.items()):
                self.measure(challenger, split, teacher)
                logs = self.out / reference[split]["log"], self.out / challenger[split]["log"]
                if len(weights) == 1:
                    self.report[f"paired_{split}"] = paired_bounds(*logs, self.windows(split))
                else:
                    samples, groups = paired_samples(*logs, self.windows(split), seed=SEED + index)
                    self.report[f"paired_{split}"] = dict(**upper_bounds(samples), groups=groups)
                    weighted_samples.append(weights[split] * samples)
            if weighted_samples:
                self.report["paired_objective"] = upper_bounds(np.sum(weighted_samples, axis=0))
        except RECOVERABLE as error:
            self.report.update(decision="challenger_evaluation_failed", holdout_error=str(error))
            return reference
        # A gain in the weighted objective only counts if every holdout clears its margins.
        bounds = [self.report[f"paired_{split}"] for split in splits]
        eligible = all(bound["kl_increase_upper_95"] <= self.args.kl_margin
                       and bound["ppl_relative_increase_upper_95"] <= self.args.ppl_margin for bound in bounds)
        target = self.report.get("paired_objective", self.report[f"paired_{next(iter(weights))}"])
        improves = (challenger["file_bytes"] < reference["file_bytes"] or target["kl_increase_upper_95"] < 0
                    or target["ppl_relative_increase_upper_95"] < 0)
        within_limit = self.args.max_kl is None or all(challenger[split]["kl"] <= self.args.max_kl for split in splits)
        if eligible and improves and within_limit:
            self.report.update(decision="challenger_confirmed", selected=challenger["name"])
            return challenger
        self.report["decision"] = "calibrated_reference_retained"
        return reference

    def benchmark(self, winner):
        args = self.args
        binary = args.bin / "llama-bench"
        if binary.is_file():
            self.report["tools"][binary.name] = dict(path=str(binary), sha256=sha256(binary))
        placement = ["-ngl", args.gpu_layers, "-t", args.threads, "-fa", "off", "-ctk", "f16", "-ctv", "f16"]
        if args.devices:
            placement += ["--device", args.devices.replace(",", "/"), "--split-mode", "layer"]
        trials = {"original": args.model, "compressed": self.out / winner["file"]}
        if args.official_model:
            trials["official"] = args.official_model
        self.report["benchmark"] = results = {}
        for label, model in trials.items():
            output = self.out / f"bench-{label}.json"
            rss = self.out / f"bench-{label}.rss"
            command = ["/usr/bin/time", "-f", "%M", "-o", rss, binary, "-m", model, *placement,
                       "-p", args.context, "-n", "32", "-b", args.context, "-ub", args.context,
                       "-lm", "mmap", "-r", "3", "-o", "json"]
            try:
                self.execute(f"bench-{label}", command, stdout=output)
                rows = json.loads(output.read_text())
                prefill = next(row for row in rows if row["n_prompt"])
                decode = next(row for row in rows if row["n_gen"])
                results[label] = dict(
                    file_bytes=model.stat().st_size,
                    prefill_tokens_per_second=prefill["avg_ts"],
                    decode_tokens_per_second=decode["avg_ts"],
                    prefill_stddev_tokens_per_second=prefill.get("stddev_ts"),
                    decode_stddev_tokens_per_second=decode.get("stddev_ts"),
                    host_peak_rss_kib=int(rss.read_text()),
                )
            except (*RECOVERABLE, StopIteration, TypeError) as error:
                results[label] = dict(error=str(error) or "missing benchmark measurement")

    def audit_final(self, winner, decision_path, corpora):
        report = dict(status="ok", selected=winner["name"], output_sha256=winner["sha256"],
                      decision_sha256=sha256(decision_path), inputs={}, metrics={})
        used = {value["sha256"] for key, value in self.inputs.items()
                if key not in {"model", "official_model"}}
        try:
            for split, corpus in corpora.items():
                digest = sha256(corpus)
                if digest in used:
                    raise ValueError(f"{split} must differ from the compression and other final corpora")
                report["inputs"][split] = dict(path=str(corpus), sha256=digest, windows=self.windows(split))
                used.add(digest)
            for split, corpus in corpora.items():
                measured = dict(winner)
                self.measure(measured, split, self.teacher(split, corpus))
                if sha256(corpus) != report["inputs"][split]["sha256"]:
                    raise ValueError(f"{split} changed during final validation")
                report["metrics"][split] = measured[split]
        except RECOVERABLE as error:
            report.update(status="failed", error=str(error))
        return report

    def compress(self):
        self.calibrate()
        args = self.args
        teachers = {split: self.teacher(split) for split in evaluation_splits(args, "selection")}
        presets = (None, *args.presets)
        stock = [self.standard(preset, teachers, self.general_imatrix) for preset in presets]
        reference = pick_reference(stock, self.args)
        if reference is None:
            raise ValueError("no measured calibrated GGUF within the physical budget")
        self.report["calibrated_reference"] = reference["name"]
        candidates = []
        anchor = reference
        if args.domain:
            candidates = [self.standard(preset, teachers, self.imatrix, prefix="profile") for preset in presets]
            anchor = pick_challenger(candidates, reference, args) or reference
        self.report["allocation_anchor"] = anchor["name"]
        candidates += self.mixed(anchor, teachers)
        challenger = pick_challenger(candidates, reference, args)
        self.report["challenger"] = challenger["name"] if challenger else None
        winner = self.confirm(reference, challenger)
        self.report["selected_profile"] = "universal" if args.domain and winner is reference else args.mode
        if args.max_kl is not None and any(winner[split]["kl"] > args.max_kl
                                          for split in evaluation_splits(args, "holdout")):
            raise ValueError("the selected recipe exceeds the requested KL ceiling on holdout")
        for item in self.inputs.values():
            if sha256(Path(item["path"])) != item["sha256"]:
                raise ValueError(f"input changed during compression: {item['path']}")
        path = self.out / winner["file"]
        if sha256(path) != winner["sha256"]:
            raise ValueError(f"selected GGUF changed during evaluation: {path}")
        self.execute("validate-model", [self.args.quantbyskill, "validate", path])
        if self.args.bench:
            self.benchmark(winner)
        return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="single full-precision input GGUF")
    parser.add_argument("output", type=Path, help="new directory for model.gguf, report.json and logs")
    for split in CORPUS_SPLITS:
        parser.add_argument(f"--{split}", type=Path, required=True)
    parser.add_argument("--final-holdout", type=Path, help="independent general audit after publishing the decision")
    parser.add_argument("--priority-final-holdout", type=Path, help="independent focused audit after publishing the decision")
    parser.add_argument("--mode", choices=("universal", "specialized", "hybrid"), help="defaults to universal")
    parser.add_argument("--domain", help="domain or skill label for a specialized or hybrid profile")
    parser.add_argument("--domain-corpus-dir", type=Path, help="directory with calibration.txt, selection.txt and holdout.txt")
    parser.add_argument("--domain-calibration-windows", type=int, help="defaults to --calibration-windows")
    parser.add_argument("--domain-windows", type=int, help="defaults to --windows")
    parser.add_argument("--domain-weight", type=float, help="hybrid ranking weight on the domain; defaults to 0.5")
    parser.add_argument("--priority-language", help="language tag such as fr or pt-BR")
    parser.add_argument("--priority-corpus-dir", type=Path, help="directory with calibration.txt, selection.txt and holdout.txt")
    parser.add_argument("--priority-calibration-windows", type=int, help="defaults to three times --calibration-windows")
    parser.add_argument("--priority-windows", type=int, help="defaults to three times --windows")
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument("--bin", type=Path, required=True, help="directory containing the local llama.cpp tools")
    parser.add_argument("--quantbyskill", "--neural", type=Path, default=ROOT / "build/native/quantbyskill",
                        help="path to the QuantBySkill C++ executable")
    parser.add_argument("--presets", nargs="*", default=DEFAULT_PRESETS)
    parser.add_argument("--objective", choices=("quality", "size"), default="quality")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--calibration-windows", type=int, default=32)
    parser.add_argument("--windows", type=int, default=32, help="evaluation windows per corpus, multiple of 4")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--devices", help="llama.cpp device names, e.g. CUDA0,CUDA1")
    parser.add_argument("--bench", action="store_true", help="measure prefill, decode and host RSS")
    parser.add_argument("--official-model", type=Path,
                        help="compare a vendor GGUF of the same checkpoint on holdout and in the benchmark")
    parser.add_argument("--max-kl", type=float, help="optional absolute holdout KL ceiling versus the original")
    parser.add_argument("--kl-margin", type=float, default=0.005)
    parser.add_argument("--ppl-margin", type=float, default=0.005, help="relative; 0.005 means 0.5%%")
    parser.add_argument("--solver-seconds", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=900, help="limit per subprocess in seconds")
    args = parser.parse_args()
    if min(args.max_bytes, args.context, args.calibration_windows, args.threads, args.solver_seconds, args.timeout) < 1:
        parser.error("budgets, counts and timeouts must be positive")
    if args.windows < 2 * GROUP_SIZE or args.windows % GROUP_SIZE:
        parser.error(f"--windows must be a multiple of {GROUP_SIZE} and use at least two groups")
    configure_profile(parser, args)
    if args.priority_final_holdout and not (args.domain or args.priority_language):
        parser.error("--priority-final-holdout requires a focused profile")
    if args.gpu_layers < 0 or (args.devices and not args.gpu_layers):
        parser.error("--devices requires positive --gpu-layers")
    for value in (args.kl_margin, args.ppl_margin, args.max_kl):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error("quality limits must be finite and nonnegative")
    args.presets = tuple(dict.fromkeys(value.upper() for value in args.presets))
    if any(not re.fullmatch(r"[A-Z0-9_]+", preset) or preset == "ADAPTIVE" for preset in args.presets):
        parser.error("use preset names such as Q4_K_M or IQ3_S")
    for name in ("model", "calibration", "selection", "holdout", "bin", "quantbyskill"):
        setattr(args, name, getattr(args, name).resolve())
    if args.official_model:
        args.official_model = args.official_model.resolve()
        args.bench = True
    try:
        job = Compression(args)
        job.out.mkdir(parents=True, exist_ok=False)
    except RECOVERABLE as error:
        parser.exit(2, f"{error}\n")
    result = job.out / "model.gguf"
    report_path = job.out / "report.json"
    published = False
    try:
        winner = job.compress()
        os.link(job.out / winner["file"], result)
        published = True
        job.report.update(status="ok", output=result.name, output_sha256=winner["sha256"])
        write_json(report_path, job.report)
    except RECOVERABLE as error:
        if published:
            result.unlink(missing_ok=True)
        job.report.update(status="failed", output=None, selected=None, error=str(error))
        write_json(report_path, job.report)
        parser.exit(1, f"{error}\nReport: {report_path}\n")
    summary = dict(output=str(result), report=str(report_path), selected=winner["name"], mode=args.mode,
                   selected_profile=job.report["selected_profile"],
                   bytes=winner["file_bytes"], holdout=winner["holdout"])
    if args.priority_language:
        summary["priority_holdout"] = winner["priority_holdout"]
    if args.domain:
        summary.update(domain=args.domain, domain_holdout=winner["priority_holdout"])
    # The optional audit starts after the choice and its report are final.
    final_corpora = {name: path.resolve() for name, path in (("final_holdout", args.final_holdout),
                    ("priority_final_holdout", args.priority_final_holdout)) if path is not None}
    if final_corpora:
        final_path = job.out / "final-validation.json"
        final_report = job.audit_final(winner, report_path, final_corpora)
        write_json(final_path, final_report)
        summary.update(final_validation=str(final_path), final_validation_status=final_report["status"])
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
