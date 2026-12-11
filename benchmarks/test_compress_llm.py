"""Regression tests for the separate selection and holdout decisions."""

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from compress_llm import Compression, pick_challenger, pick_reference


class CompressionDecisionTest(TestCase):
    def setUp(self):
        self.args = Namespace(kl_margin=0.005, ppl_margin=0.005, objective="size", windows=32, max_kl=None,
                              priority_language=None, priority_windows=96, official_model=None,
                              mode="universal", domain=None, domain_weight=None)
        self.reference = dict(name="ref", file_bytes=100, selection=dict(kl=0.1, ppl=20))
        self.challenger = dict(name="alt", file_bytes=90, status="measured", selection=dict(kl=0.104, ppl=20))

    def test_selection_rejects_small_but_out_of_margin_candidates(self):
        smaller = dict(name="bad", file_bytes=50, status="measured", selection=dict(kl=0.12, ppl=20))
        self.assertIs(pick_challenger([smaller, self.challenger], self.reference, self.args), self.challenger)

    def test_priority_language_breaks_ties_within_general_quality_margins(self):
        self.args.priority_language = "fr"
        self.reference.update(status="measured", priority_selection=dict(kl=0.20, ppl=24))
        self.challenger["priority_selection"] = dict(kl=0.10, ppl=21)
        worsening = dict(self.challenger, name="worse-general", selection=dict(kl=0.11, ppl=20),
                         priority_selection=dict(kl=0.05, ppl=20))
        self.assertIs(pick_reference([self.reference, self.challenger, worsening], self.args), self.challenger)
        self.assertIs(pick_challenger([self.challenger, worsening], self.reference, self.args), self.challenger)

    def test_domain_modes_rank_the_same_eligible_candidates_differently(self):
        self.args.domain = "medical"
        self.args.objective = "quality"
        self.reference.update(status="measured", priority_selection=dict(kl=0.2, ppl=24))
        specialized = dict(self.challenger, name="specialized", selection=dict(kl=0.104, ppl=20),
                           priority_selection=dict(kl=0.193, ppl=24))
        balanced = dict(self.challenger, name="balanced", selection=dict(kl=0.098, ppl=20),
                        priority_selection=dict(kl=0.195, ppl=24))
        candidates = [specialized, balanced]

        self.args.mode = "specialized"
        self.assertIs(pick_reference([self.reference, specialized], self.args), self.reference)
        self.assertIs(pick_challenger(candidates, self.reference, self.args), specialized)
        self.args.mode = "hybrid"
        self.args.domain_weight = 0.5
        self.assertIs(pick_challenger(candidates, self.reference, self.args), balanced)
        self.args.domain_weight = 0.9
        self.assertIs(pick_challenger(candidates, self.reference, self.args), specialized)

    def test_hybrid_confirmation_requires_improving_the_weighted_objective_at_equal_size(self):
        self.args.mode = "hybrid"
        self.args.domain = "medical"
        self.args.domain_weight = 0.25
        self.challenger["file_bytes"] = self.reference["file_bytes"]
        job = Compression.__new__(Compression)
        job.args = self.args
        job.out = Path("output")
        job.report = {}
        job.teacher = lambda split: Path(f"{split}.kld")

        def measure(row, split, _):
            row[split] = dict(log=f"{split}-{row['name']}.log", kl=0.1)

        job.measure = measure
        samples = [(np.array([[0, 0.004]]), 2), (np.array([[0, -0.004]]), 2)]
        with patch("compress_llm.paired_samples", side_effect=samples):
            self.assertIs(job.confirm(self.reference, self.challenger), self.reference)
        self.assertAlmostEqual(job.report["paired_objective"]["kl_increase_upper_95"], 0.002)
        self.args.domain_weight = 0.75
        with patch("compress_llm.paired_samples", side_effect=samples):
            self.assertIs(job.confirm(self.reference, self.challenger), self.challenger)
        self.assertAlmostEqual(job.report["paired_objective"]["kl_increase_upper_95"], -0.002)

    def test_only_the_sealed_challenger_is_compared_to_the_reference(self):
        job = Compression.__new__(Compression)
        job.args = self.args
        job.out = Path("output")
        job.report = {}
        job.teacher = lambda _: Path("holdout.kld")
        seen = []

        def measure(row, split, _):
            seen.append((row["name"], split))
            row[split] = dict(log=f"{row['name']}.log", kl=row["selection"]["kl"])

        job.measure = measure
        with patch("compress_llm.paired_bounds", return_value={
            "kl_increase_upper_95": 0.006, "ppl_relative_increase_upper_95": 0.0,
        }):
            self.assertIs(job.confirm(self.reference, self.challenger), self.reference)
        self.assertEqual(seen, [("ref", "holdout"), ("alt", "holdout")])
        self.assertEqual(job.report["decision"], "calibrated_reference_retained")

        with patch("compress_llm.paired_bounds", return_value={
            "kl_increase_upper_95": 0.004, "ppl_relative_increase_upper_95": 0.004,
        }):
            self.assertIs(job.confirm(self.reference, self.challenger), self.challenger)
        self.assertEqual(job.report["decision"], "challenger_confirmed")

    def test_priority_improvement_cannot_override_general_holdout_regression(self):
        self.args.priority_language = "fr"
        job = Compression.__new__(Compression)
        job.args = self.args
        job.out = Path("output")
        job.report = {}
        job.teacher = lambda split: Path(f"{split}.kld")

        def measure(row, split, _):
            row[split] = dict(log=f"{split}-{row['name']}.log", kl=0.1)

        job.measure = measure
        bounds = [dict(kl_increase_upper_95=0.006, ppl_relative_increase_upper_95=0.0),
                  dict(kl_increase_upper_95=-0.002, ppl_relative_increase_upper_95=0.0)]
        with patch("compress_llm.paired_bounds", side_effect=bounds):
            self.assertIs(job.confirm(self.reference, self.challenger), self.reference)
        self.assertEqual(job.report["paired_holdout"], bounds[0])
        self.assertEqual(job.report["paired_priority_holdout"], bounds[1])

    def test_final_audit_records_metrics_without_reopening_the_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "reserved.txt"
            path.write_text("held-out text")
            decision = root / "report.json"
            decision.write_text('{"selected": "alt"}\n')
            job = Compression.__new__(Compression)
            job.args = self.args
            job.inputs = {}
            job.teacher = lambda split, corpus: path
            job.measure = lambda row, split, teacher: row.update({split: {"kl": 10.0}})
            winner = dict(name="alt", sha256="identity")
            audit = job.audit_final(winner, decision, {"final_holdout": path})
            self.assertEqual(audit["status"], "ok")
            self.assertEqual(audit["metrics"]["final_holdout"]["kl"], 10.0)
            self.assertEqual(audit["selected"], "alt")
            self.assertNotIn("final_holdout", winner)
            self.assertEqual(decision.read_text(), '{"selected": "alt"}\n')

            job.inputs["holdout"] = audit["inputs"]["final_holdout"]
            rejected = job.audit_final(winner, decision, {"final_holdout": path})
            self.assertEqual(rejected["status"], "failed")
            self.assertEqual(rejected["selected"], "alt")
            self.assertEqual(rejected["metrics"], {})


if __name__ == "__main__":
    main()
