"""Estimate paired variability by resampling contiguous groups of WikiText chunks."""

import argparse
import json
from pathlib import Path
import re

import numpy as np


CHUNKS = 32
GROUP_SIZE = 4
DRAWS = 10_000
SEED = 20_261_205
PROGRESS_ROW = re.compile(
    r"^\s*(\d+)\s+(\d+\.\d+)\s+±\s+\d+\.\d+"
    r"\s+[+-]?\d+\.\d+\s+±\s+\d+\.\d+\s+(\d+\.\d+)\s+±",
    re.MULTILINE,
)


def group_means(path, *, chunks=CHUNKS, group_size=GROUP_SIZE):
    rows = PROGRESS_ROW.findall(path.read_text())
    indices = np.array([int(index) for index, _, _ in rows])
    if not np.array_equal(indices, np.arange(1, chunks + 1)):
        raise ValueError(f"{path}: expected one progress row per chunk")
    # All chunks score the same number of token positions. Printed progress
    # averages are cumulative and slightly rounded, so the result is approximate.
    cumulative = np.array([[np.log(float(ppl)), float(kld)] for _, ppl, kld in rows])
    per_chunk = np.diff(cumulative * indices[:, None], axis=0, prepend=0)
    return per_chunk.reshape(-1, group_size, 2).mean(axis=1)


def paired(first, second):
    groups = len(first)
    draws = np.random.default_rng(SEED).integers(0, groups, (DRAWS, groups))
    delta_nll = np.mean((second - first)[draws, 0], axis=1)
    first_kl = np.mean(first[draws, 1], axis=1)
    second_kl = np.mean(second[draws, 1], axis=1)
    if np.any(first_kl <= 0):
        raise ValueError("the baseline must have positive KL in all resamples")

    return {
        "relative_ppl_change_percent": 100 * np.expm1(second[:, 0].mean() - first[:, 0].mean()),
        "relative_ppl_interval_percent": sorted(100 * np.expm1(np.quantile(delta_nll, [0.025, 0.975]))),
        "relative_kl_change_percent": 100 * (second[:, 1].mean() / first[:, 1].mean() - 1),
        "relative_kl_interval_percent": sorted(100 * np.quantile(second_kl / first_kl - 1, [0.025, 0.975])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--logs", nargs=2, type=Path, metavar=("STANDARD", "ADAPTIVE"))
    args = parser.parse_args()
    if (args.logs is None) == (args.directory is None):
        parser.error("provide a benchmark directory or --logs STANDARD ADAPTIVE")
    if args.logs:
        standard_log, adaptive_log = args.logs
        print(json.dumps(paired(group_means(standard_log), group_means(adaptive_log)), indent=2))
        return
    pairs = [("q4_0_imatrix", "auto-q4_0"), ("q4_k_m_imatrix", "auto-q4_k_m_imatrix")]
    result = {}
    for standard, adaptive in pairs:
        standard_log = args.directory / f"quality-{standard}.log"
        adaptive_log = args.directory / f"quality-{adaptive}.log"
        result[adaptive] = paired(group_means(standard_log), group_means(adaptive_log))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
