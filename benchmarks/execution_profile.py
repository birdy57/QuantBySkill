"""Optional, workload-scoped representation costs for exact-budget selection."""

from dataclasses import dataclass
import json
import math
import re


SCOPE = ("backend", "device", "runtime_sha256", "architecture", "workload")


@dataclass(frozen=True)
class RepresentationCost:
    persistent_bytes: int | None = None
    temporary_peak_delta_bytes: int | None = None
    native_kernel: str | None = None
    prefill_tokens_per_second: float | None = None
    generation_tokens_per_second: float | None = None
    propose: bool = True

    def __post_init__(self):
        for value in (self.persistent_bytes, self.temporary_peak_delta_bytes):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("execution memory costs must be nonnegative integer bytes")
        for value in (self.prefill_tokens_per_second, self.generation_tokens_per_second):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
                raise ValueError("execution throughput must be positive and finite")
        if self.native_kernel is not None and (not isinstance(self.native_kernel, str) or not self.native_kernel):
            raise ValueError("execution kernel must be a nonempty string")
        if type(self.propose) is not bool:
            raise ValueError("execution proposal flag must be a boolean")


class ExecutionProfile:
    def __init__(self, record, scope):
        if (record.get("schema") != 1 or scope != record.get("scope") or set(scope) != set(SCOPE)
                or not all(isinstance(value, str) and value for value in scope.values())
                or not re.fullmatch(r"[a-f0-9]{64}", scope["runtime_sha256"])):
            raise ValueError("execution profile requires the exact backend, device, binary, architecture and workload")
        self.scope = dict(scope)
        self.max_temporary_delta = record.get("max_observed_temporary_peak_delta_bytes")
        if self.max_temporary_delta is not None and (type(self.max_temporary_delta) is not int
                                                     or self.max_temporary_delta < 0):
            raise ValueError("execution peak allowance must be a nonnegative integer")
        self.rules = {}
        for rule in record["rules"]:
            key = (rule.get("tensor"), rule["type"])
            if key in self.rules or not isinstance(key[1], str) or not key[1]:
                raise ValueError(f"duplicate or invalid execution profile rule: {key}")
            self.rules[key] = RepresentationCost(**rule["cost"])

    @classmethod
    def load(cls, path, scope):
        return cls(json.loads(path.read_text()), scope)

    def cost(self, name, tensor_type):
        # A per-tensor rule overrides the codec default.
        return self.rules.get((name, tensor_type), self.rules.get((None, tensor_type)))

    def permits(self, name, tensor_type):
        cost = self.cost(name, tensor_type)
        if cost is None:
            return True
        measured = cost.temporary_peak_delta_bytes
        return cost.propose and (measured is None or self.max_temporary_delta is None
                                 or measured <= self.max_temporary_delta)

    def require_all(self, options):
        for option in options:
            if not self.permits(option.name, option.tensor_type):
                raise ValueError(f"execution profile excludes {option.name} in {option.tensor_type}")
