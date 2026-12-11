"""Successive halving over nested native evaluation blocks."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SearchRun:
    finalists: tuple[str, ...]
    visits: dict[str, int]
    rungs: tuple[dict, ...]

    @property
    def cost(self):
        return sum(self.visits.values())


def uniform(candidates, evaluate, blocks=4, budget=24):
    """Evaluate every candidate on the same prefix without exceeding the budget."""
    candidates = tuple(dict.fromkeys(candidates))
    if len(candidates) * blocks > budget:
        raise ValueError("the uniform allocation exceeds the block budget")
    for candidate in candidates:
        evaluate(candidate, blocks)
    return SearchRun(candidates, dict.fromkeys(candidates, blocks), ())


def successive_halving(candidates, reference, evaluate, rank, budget=24):
    """Call evaluate(name, total_blocks) for the frozen rungs and retain the reference."""
    active = tuple(dict.fromkeys(candidates))
    if reference not in active:
        raise ValueError("reference must be in the candidate bank")
    sizes = (len(active), math.ceil(len(active) / 2), math.ceil(len(active) / 4))
    # Count only new evaluation blocks at each rung.
    if sizes[0] + sizes[1] + 2 * sizes[2] > budget:
        raise ValueError("the halving bracket exceeds the block budget")
    trace = []
    visits = {}
    for index, blocks in enumerate((1,2,4)):
        for name in active:
            evaluate(name, blocks)
            visits[name] = blocks
        ordered = tuple(sorted(active, key=lambda name: rank(name, blocks)))
        trace.append(dict(blocks=blocks, candidates=list(active), ranking=list(ordered)))
        if index + 1 < len(sizes):
            remaining = (name for name in ordered if name != reference)
            active = (reference,) + tuple(remaining)[:sizes[index + 1] - 1]
    return SearchRun(ordered, visits, tuple(trace))


def guarded_rank(name, reference, values, baseline, mode):
    if mode not in {"universal","specialized","hybrid"}:
        raise ValueError(f"unknown search mode {mode}")
    if mode == "universal":
        primary = values["kl"]
    elif mode == "specialized":
        primary = -values["medical"]
    else:
        relative_kl = values["kl"] / max(baseline["kl"], 1e-12) - 1
        medical_gain = values["medical"] - baseline["medical"]
        primary = 0.5 * (relative_kl - medical_gain)
    outside = name != reference and (
        values["kl"] > baseline["kl"] + 0.020 or values["reading"] < baseline["reading"] - 0.05
    )
    return outside, primary, values["kl"], name


def short_adjustment_eligible(candidate, parent):
    if parent is None:
        return False, "parent_not_evaluated"
    lost = [metric for metric in ("reading", "medical", "math") if candidate[metric] < parent[metric] - 0.03]
    return not lost, ",".join(lost) if lost else "within_paired_parent_gates"
