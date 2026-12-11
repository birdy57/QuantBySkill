"""Tests for the experimental allocator, with the benchmark Python dependencies."""

import unittest

from execution_profile import ExecutionProfile
from select_precision import Option, permitted, solve


class ByteBudgetTest(unittest.TestCase):
    def setUp(self):
        self.groups = [
            [Option("a", "small", 32, 0.3), Option("a", "large", 64, 0.1)],
            [Option("b", "small", 32, 0.1), Option("b", "large", 64, 0.01)],
        ]

    def test_prefers_the_best_upgrade(self):
        choices, record = solve(self.groups, 96, 32, True, 5)
        self.assertEqual([(o.name, o.tensor_type) for o in choices], [("a", "large"), ("b", "small")])
        self.assertAlmostEqual(record["proxy_sum"], 0.2)

    def test_respects_ceiling_between_alignment_units(self):
        choices, _ = solve(self.groups, 97, 32, False, 5)
        self.assertEqual(sum(o.payload_bytes for o in choices), 96)

    def test_detects_invalid_budgets(self):
        with self.assertRaisesRegex(ValueError, "below the minimum"):
            solve(self.groups, 63, 32, False, 5)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            solve(self.groups, 97, 32, True, 5)
        with self.assertRaisesRegex(ValueError, "no feasible"):
            solve(self.groups, 160, 32, True, 5)

    def test_equal_size_choices_respect_the_matvec_budget(self):
        groups = [
            [Option("a", "original", 32, 0), Option("a", "mix", 32, -0.02, 12)],
            [Option("b", "original", 32, 0), Option("b", "mix", 32, -0.01, 7)],
            [Option("c", "original", 32, 0), Option("c", "mix", 32, -0.015, 10)],
        ]
        chosen, _ = solve(groups, 96, 32, True, 5, max_extra_matvec_ns=17)
        self.assertEqual([(o.name, o.tensor_type) for o in chosen],
                         [("a", "original"), ("b", "mix"), ("c", "mix")])
        chosen, _ = solve(groups, 96, 32, True, 5, max_extra_matvec_ns=0)
        self.assertTrue(all(o.tensor_type == "original" for o in chosen))


class ExecutionProfileTest(unittest.TestCase):
    def setUp(self):
        self.scope = dict(backend="CUDA", device="test-gpu", runtime_sha256="b" * 64, architecture="qwen3",
                          workload="8slots")
        self.profile = {"schema": 1, "scope": self.scope,
                        "rules": [{"type": "blocked", "cost": {"propose": False}},
                                  {"tensor": "a", "type": "blocked", "cost": {
                                      "native_kernel": "fallback", "persistent_bytes": 32,
                                      "temporary_peak_delta_bytes": 1024, "propose": False}}]}

    def test_keeps_the_byte_budget_and_filters_the_excluded_codec(self):
        options = [[Option("a", "allowed", 32, 1), Option("a", "blocked", 32, 0)]]
        profile = ExecutionProfile(self.profile, self.scope)
        unfiltered, _ = solve(options, 32, 32, True, 5)
        filtered, _ = solve(options, 32, 32, True, 5, execution=profile)
        self.assertEqual(unfiltered[0].tensor_type, "blocked")
        self.assertEqual(filtered[0].tensor_type, "allowed")
        self.assertEqual(profile.cost("a", "blocked").temporary_peak_delta_bytes, 1024)
        self.assertIsNone(profile.cost("b", "blocked").temporary_peak_delta_bytes)
        self.assertIsNone(profile.cost("a", "allowed"))
        with self.assertRaisesRegex(ValueError, "without feasible options"):
            solve([[unfiltered[0]]], 32, 32, True, 5, execution=profile)
        with self.assertRaisesRegex(ValueError, "excludes"):
            profile.require_all(unfiltered)

    def test_temporary_peak_limits_are_applied_to_measured_rules(self):
        record = {"schema": 1, "scope": self.scope, "max_observed_temporary_peak_delta_bytes": 2048,
                  "rules": [{"type": "x", "cost": {"temporary_peak_delta_bytes": 4096}}]}
        profile = ExecutionProfile(record, self.scope)
        self.assertFalse(profile.permits("a", "x"))
        self.assertTrue(profile.permits("a", "unmeasured"))

    def test_requires_the_measured_scope(self):
        with self.assertRaisesRegex(ValueError, "exact backend"):
            ExecutionProfile(self.profile, dict(self.scope, backend="CPU"))
        with self.assertRaisesRegex(ValueError, "exact backend"):
            ExecutionProfile(self.profile, dict(self.scope, workload="1slot"))


class SensitivityTest(unittest.TestCase):
    def test_requires_matching_measurement_for_a_downgrade(self):
        original = Option("a", "original", 64, 0.1)
        candidate = Option("a", "small", 32, 0.2)
        self.assertTrue(permitted(candidate, original, None))
        self.assertFalse(permitted(candidate, original, {}))
        for limit in (None, False, True):
            with self.subTest(meets_limit=limit):
                measured = {("a", "original", "small"): {"saved_bytes": 32, "meets_kl_limit": limit}}
                self.assertIs(permitted(candidate, original, measured), limit is True)
        with self.assertRaisesRegex(ValueError, "measured saving"):
            permitted(candidate, original, {("a", "original", "small"): {"saved_bytes": 16}})

    def test_keeps_baseline_and_upgrades_as_options(self):
        original = Option("a", "original", 64, 0.1)
        self.assertTrue(permitted(original, original, {}))
        self.assertTrue(permitted(Option("a", "large", 96, 0.06), original, {}))
        self.assertFalse(permitted(Option("a", "other", 64, 0.08), original, {}))


if __name__ == "__main__":
    unittest.main()
