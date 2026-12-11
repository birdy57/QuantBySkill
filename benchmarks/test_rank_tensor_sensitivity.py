"""Tests for ranking verified tensor downgrades across corpora."""

import unittest

from rank_tensor_sensitivity import rank


class SensitivityRankTest(unittest.TestCase):
    def setUp(self):
        bindings = {"schema": 1, "model_sha256": "source", "imatrix_sha256": "matrix"}
        self.candidates = {
            **bindings,
            "tensors": [
                {"name": name, "candidates": [{"type": "q5_0"}, {"type": "iq4_nl"}, {"type": "q4_0"}]}
                for name in ("layer.a", "layer.b", "layer.c")
            ],
        }
        self.header = {
            **bindings, "method": "single_tensor_downgrade", "baseline_sha256": "baseline",
            "context": 512, "chunks": 12,
        }

    def profile(self, name, entries):
        return {
            **self.header,
            "corpus_sha256": name,
            "probes": [
                {"tensor": tensor, "from": "Q5_0", "to": codec,
                 "saved_bytes": 64, "quality": {"kl": {"mean": loss}}}
                for tensor, codec, loss in entries
            ],
        }

    def test_partial_measurements_do_not_pass_a_limit(self):
        a = self.profile("A", [("layer.a", "IQ4_NL", 0.003), ("layer.b", "Q4_0", 0.001)])
        b = self.profile("B", [("layer.a", "IQ4_NL", 0.010)])
        result = rank(self.candidates, [a, b], 0.006)
        complete, partial = result["ranked_transitions"]
        self.assertEqual(complete["worst_kl"], 0.010)
        self.assertIs(complete["meets_kl_limit"], False)
        self.assertIsNone(partial["meets_kl_limit"])
        self.assertEqual(result["scored_without_probe"], ["layer.c"])

    def test_compares_cost_using_the_worst_measurement(self):
        a = self.profile("A", [("layer.a", "IQ4_NL", 0.005), ("layer.b", "IQ4_NL", 0.008)])
        b = self.profile("B", [("layer.a", "IQ4_NL", 0.008), ("layer.b", "IQ4_NL", 0.009)])
        first, second = rank(self.candidates, [a, b], 0.008)["ranked_transitions"]
        self.assertEqual((first["tensor"], second["tensor"]), ("layer.a", "layer.b"))
        self.assertIs(first["meets_kl_limit"], True)
        self.assertIs(second["meets_kl_limit"], False)

    def test_rejects_mixed_baselines(self):
        a = self.profile("A", [("layer.a", "IQ4_NL", 0.003)])
        b = {**self.profile("B", []), "baseline_sha256": "different"}
        with self.assertRaisesRegex(ValueError, "different models"):
            rank(self.candidates, [a, b], None)


if __name__ == "__main__":
    unittest.main()
