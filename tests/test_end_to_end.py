"""End-to-end ablation tests verifying Remember, Then Verify vs. all baselines."""

from __future__ import annotations

import unittest

from rtv.eval.run_suite import (
    run_benchmark_suite,
    run_hallucination_resilience_sweep,
    run_noise_robustness_sweep,
)


class TestEndToEndBenchmark(unittest.TestCase):
    def test_verimemo_outperforms_baselines_on_dynamic_benchmark(self) -> None:
        summaries, payload = run_benchmark_suite(
            dataset="synthetic_multihop",
            mode="offline",
            distractor_multiplier=1,
        )
        by_name = {s.system_name: s for s in summaries}

        vemo = by_name["VeriMeMo"]
        memo = by_name["Pure-MeMo"]
        arag = by_name["Agentic-RAG"]
        no_tomb = by_name["VeriMeMo (No Tomb.)"]

        # Core paper claims verified end-to-end across 56 multi-hop questions:
        self.assertEqual(vemo.overall_acc, 1.0)
        self.assertEqual(vemo.edit_freshness, 1.0)
        self.assertEqual(vemo.deletion_compliance, 1.0)
        self.assertEqual(vemo.citation_faithfulness, 1.0)

        # Pure MeMo fails on edits, deletions, and citations
        self.assertEqual(memo.edit_freshness, 0.0)
        self.assertEqual(memo.deletion_compliance, 0.0)
        self.assertEqual(memo.citation_faithfulness, 0.0)

        # Removing tombstones degrades deletion compliance
        self.assertLess(no_tomb.deletion_compliance, vemo.deletion_compliance)

        # VeriMeMo uses fewer retrieval hops and fewer tokens than blind Agentic RAG
        self.assertLess(vemo.avg_hops, arag.avg_hops)
        self.assertLess(vemo.avg_tokens, arag.avg_tokens)
        self.assertEqual(payload["num_questions"], 56)

    def test_hallucination_and_noise_sweeps(self) -> None:
        h_sweep = run_hallucination_resilience_sweep((0, 50))
        self.assertEqual(dict(h_sweep["VeriMeMo"])[50], 1.0)
        self.assertLess(dict(h_sweep["Pure-MeMo"])[50], 0.6)

        n_sweep = run_noise_robustness_sweep((0, 5))
        self.assertEqual(dict(n_sweep["VeriMeMo"])[5], 1.0)


if __name__ == "__main__":
    unittest.main()
