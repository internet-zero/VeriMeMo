"""Tests verifying canonical JSON artifacts, 7 vector TikZ figures, and 5 LaTeX tables."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from rtv.eval.charts import (
    write_all_latex_tables,
    write_architecture_figure,
    write_budget_and_pareto_figure,
    write_conflict_and_ablation_figure,
    write_continual_stream_figure,
    write_dynahop_split_figure,
    write_hop_and_live_llm_figure,
    write_stress_sweeps_figure,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPublicationArtifacts(unittest.TestCase):
    def test_committed_benchmark_and_live_json_schemas(self) -> None:
        summary_path = REPO_ROOT / "results" / "benchmark_summary.json"
        live_path = REPO_ROOT / "results" / "live_qwen27b_eval.json"
        self.assertTrue(summary_path.exists(), "Missing results/benchmark_summary.json")
        self.assertTrue(live_path.exists(), "Missing results/live_qwen27b_eval.json")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        live = json.loads(live_path.read_text(encoding="utf-8"))

        self.assertEqual(summary["dynahop220"]["num_questions"], 220)
        self.assertEqual(len(summary["dynahop220"]["systems"]), 8)
        self.assertEqual(len(summary["continual_stream"]["cycles"]), 5)
        self.assertEqual(live["num_questions"], 36)
        self.assertEqual(len(live["systems"]), 6)

    def test_all_seven_figures_and_five_tables_render_valid_latex(self) -> None:
        summary = json.loads((REPO_ROOT / "results" / "benchmark_summary.json").read_text(encoding="utf-8"))
        live = json.loads((REPO_ROOT / "results" / "live_qwen27b_eval.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp) / "figures"
            tdir = Path(tmp) / "tables"
            write_architecture_figure(fdir / "fig_architecture.tex")
            write_dynahop_split_figure(summary["dynahop220"], fdir / "fig_split_breakdown.tex")
            write_hop_and_live_llm_figure(summary["dynahop220"], live, fdir / "fig_hop_and_live.tex")
            write_continual_stream_figure(summary["continual_stream"], fdir / "fig_continual_stream.tex")
            write_budget_and_pareto_figure(summary["dynahop220"], fdir / "fig_budget_pareto.tex")
            write_stress_sweeps_figure(
                summary["stress_sweeps"]["noise_sweep"],
                summary["stress_sweeps"]["hallucination_sweep"],
                fdir / "fig_stress_sweeps.tex",
            )
            write_conflict_and_ablation_figure(summary["dynahop220"], fdir / "fig_conflict_ablation.tex")
            write_all_latex_tables(summary["dynahop220"], summary["continual_stream"], live, tdir)

            expected_figs = [
                "fig_architecture.tex",
                "fig_split_breakdown.tex",
                "fig_hop_and_live.tex",
                "fig_continual_stream.tex",
                "fig_budget_pareto.tex",
                "fig_stress_sweeps.tex",
                "fig_conflict_ablation.tex",
            ]
            for fname in expected_figs:
                tex = (fdir / fname).read_text(encoding="utf-8")
                self.assertIn(r"\begin{figure*}", tex)
                self.assertIn(r"\end{figure*}", tex)
                self.assertNotIn("amber!", tex)

            expected_tabs = [
                "tab_paradigm_matrix.tex",
                "tab_main_dynahop220.tex",
                "tab_continual_merging.tex",
                "tab_live_qwen27b.tex",
                "tab_ablations.tex",
            ]
            for tname in expected_tabs:
                tex = (tdir / tname).read_text(encoding="utf-8")
                self.assertIn(r"\toprule", tex)
                self.assertIn(r"\bottomrule", tex)
                self.assertIn("VeriMeMo", tex)


if __name__ == "__main__":
    unittest.main()
