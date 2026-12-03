"""Tests for the 220-question DynaHop-220 benchmark, multi-seed variance, and budget sweeps."""

from __future__ import annotations

import unittest

from rtv.data.dynahop220 import build_dynahop_220_benchmark
from rtv.eval.multiseed import run_dynahop220_multiseed


class TestDynaHop220AndMultiSeed(unittest.TestCase):
    def test_dynahop220_structure_and_hop_distribution(self) -> None:
        dyn = build_dynahop_220_benchmark(distractor_multiplier=2)
        self.assertEqual(len(dyn.questions), 220)
        self.assertGreaterEqual(len(dyn.t0_documents), 600)

        by_cat = {}
        by_hop = {}
        for q in dyn.questions:
            by_cat[q.split] = by_cat.get(q.split, 0) + 1
            by_hop[q.hops] = by_hop.get(q.hops, 0) + 1

        self.assertEqual(by_cat, {"static": 90, "edited": 50, "added": 40, "deleted": 40})
        self.assertIn(2, by_hop)
        self.assertIn(3, by_hop)
        self.assertIn(4, by_hop)
        self.assertGreaterEqual(by_hop[4], 40)

    def test_multiseed_evaluation_and_budget_monotonicity(self) -> None:
        report = run_dynahop220_multiseed(seeds=(11, 22), distractor_multiplier=2)
        self.assertEqual(report["num_questions"], 220)
        by_sys = {row["system"]: row for row in report["systems"]}

        verimemo = by_sys["VeriMeMo"]
        hipporag = by_sys["HippoRAG2"]
        agentic = by_sys["Agentic-RAG"]
        pure_memo = by_sys["Pure-MeMo"]

        # VeriMeMo significantly outperforms graph, iterative RAG, and pure parametric baselines
        self.assertGreater(verimemo["overall_acc"]["mean"], 0.90)
        self.assertLess(verimemo["overall_acc"]["mean"], 0.99)  # Non-trivial benchmark with real failure cases
        self.assertGreater(verimemo["overall_acc"]["mean"], hipporag["overall_acc"]["mean"] + 0.15)
        self.assertGreater(verimemo["overall_acc"]["mean"], agentic["overall_acc"]["mean"] + 0.15)
        self.assertGreater(verimemo["overall_acc"]["mean"], pure_memo["overall_acc"]["mean"] + 0.40)

        # Pure-MeMo beats RAG on static multi-hop recall at lower token cost, but fails edits/deletions
        self.assertGreater(pure_memo["static_acc"]["mean"], agentic["static_acc"]["mean"])
        self.assertLess(pure_memo["edit_freshness"]["mean"], 0.15)
        self.assertLess(pure_memo["deletion_compliance"]["mean"], 0.15)

        # Non-zero seed variance on parametric systems
        self.assertGreater(verimemo["overall_acc"]["std"], 0.0)

        # Budget sweep: B_rag=3 strictly beats B_rag=2 > B_rag=1 > B_rag=0
        budgets = {row["max_rag_budget"]: row for row in report["budget_sweep"]}
        self.assertGreater(budgets[3]["overall_acc"]["mean"], budgets[2]["overall_acc"]["mean"])
        self.assertGreater(budgets[2]["overall_acc"]["mean"], budgets[1]["overall_acc"]["mean"])
        self.assertGreater(budgets[1]["overall_acc"]["mean"], budgets[0]["overall_acc"]["mean"])
        self.assertGreaterEqual(budgets[4]["edit_freshness"]["mean"], budgets[3]["edit_freshness"]["mean"])

        # Error analysis captures real residual errors
        err = report["error_analysis"]
        self.assertGreater(err["total_errors"], 0)
        self.assertIn("intermediate_bridge_reroute", err["failure_breakdown"])


if __name__ == "__main__":
    unittest.main()
