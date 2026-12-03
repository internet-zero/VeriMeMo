"""End-to-end experiment runner for Remember, Then Verify and all baselines."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from rtv.agent.baselines import (
    AgenticRAGBaseline,
    AgenticRAGHyDEBaseline,
    BM25RAGBaseline,
    HippoRAG2Baseline,
    HybridRAGBaseline,
    PureMeMoBaseline,
)
from rtv.agent.orchestrator import RememberThenVerifyAgent
from rtv.data.dynamic_mutator import build_synthetic_dynamic_benchmark
from rtv.data.loaders import load_musique, load_synthetic_multihop
from rtv.eval.charts import (
    write_all_latex_tables,
    write_architecture_figure,
    write_budget_and_pareto_figure,
    write_conflict_and_ablation_figure,
    write_continual_stream_figure,
    write_dynahop_split_figure,
    write_hop_and_live_llm_figure,
    write_noise_sweep_figure,
    write_pareto_and_hallucination_figure,
    write_split_breakdown_figure,
    write_stress_sweeps_figure,
)
from rtv.eval.continual import run_continual_sleep_wake_experiment, serialize_continual_report
from rtv.eval.metrics import SystemSummary, evaluate_system
from rtv.eval.multiseed import run_dynahop220_multiseed, run_dynahop220_stress_sweeps
from rtv.llm.client import LLMClient, OfflineExecutiveClient, OpenAICompatibleClient
from rtv.memory_model.reflect_gen import ReflectionGenerator
from rtv.memory_model.shard_manager import ShardManager
from rtv.memory_model.train_lora import InMemoryParametricModel
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.retrieval.hot_delta import HotDeltaStore


def run_benchmark_suite(
    dataset: str = "synthetic_multihop",
    mode: str = "offline",
    distractor_multiplier: int = 1,
    limit: int = 200,
    model: str = "gpt-4o-mini",
) -> tuple[list[SystemSummary], dict[str, Any]]:
    """Run all baselines + Remember-Then-Verify (and ablations) on static + dynamic splits."""
    executive_llm: LLMClient = (
        OfflineExecutiveClient() if mode == "offline" else OpenAICompatibleClient(model=model)
    )

    if dataset == "musique":
        split = load_musique(limit=limit)
        t0_docs = split.documents
        questions = split.questions
        t0_watermark = 15
        t1_mutations = []
        t2_mutations = []
    else:
        split = load_synthetic_multihop(distractor_multiplier=distractor_multiplier)
        dyn = build_synthetic_dynamic_benchmark(split.documents + split.distractors, split.questions)
        t0_docs = dyn.t0_documents
        t0_watermark = dyn.t0_watermark
        t1_mutations = dyn.t1_mutations
        t2_mutations = dyn.t2_mutations
        questions = dyn.questions

    # Phase 1 (Offline): Build I_base at t0 and train initial parametric Memory Model shard at T_mem = t0_watermark
    base_index = HybridDocumentIndex()
    base_index.add_documents(t0_docs)

    memory_model = InMemoryParametricModel()
    refl_gen = ReflectionGenerator(llm=executive_llm)
    shard_mgr = ShardManager(memory_model=memory_model, reflection_gen=refl_gen)
    shard_mgr.build_initial_shard(t0_docs, watermark=t0_watermark)

    # Wake Phase: Apply t1 (edits + additions) and t2 (deletions) to I_base and I_hot
    hot_delta = HotDeltaStore(enabled=True, enable_tombstones=True)
    for mut in t1_mutations + t2_mutations:
        hot_delta.apply_mutation(mut, base_index)

    # Ablation Hot-Delta without tombstones
    hot_delta_no_tomb = HotDeltaStore(enabled=True, enable_tombstones=False)
    # Mirror live delta docs only (no tombstones)
    for doc in hot_delta.list_documents():
        hot_delta_no_tomb._index.upsert(doc)

    # Configure systems
    systems = [
        ("BM25-RAG", BM25RAGBaseline(executive_llm, base_index)),
        ("Hybrid-RAG", HybridRAGBaseline(executive_llm, base_index)),
        ("HippoRAG2", HippoRAG2Baseline(executive_llm, base_index)),
        ("Agentic-RAG", AgenticRAGBaseline(executive_llm, base_index, max_turns=3)),
        ("Agentic-RAG+HyDE", AgenticRAGHyDEBaseline(executive_llm, base_index, max_turns=3)),
        ("Pure-MeMo", PureMeMoBaseline(memory_model, executive_llm=executive_llm)),
        (
            "VeriMeMo (No Tomb.)",
            RememberThenVerifyAgent(
                executive_llm=executive_llm,
                memory_model=memory_model,
                base_index=base_index,
                hot_delta=hot_delta_no_tomb,
                memory_watermark=shard_mgr.watermark,
                strict_verification=False,
            ),
        ),
        (
            "VeriMeMo",
            RememberThenVerifyAgent(
                executive_llm=executive_llm,
                memory_model=memory_model,
                base_index=base_index,
                hot_delta=hot_delta,
                memory_watermark=shard_mgr.watermark,
                strict_verification=True,
            ),
        ),
    ]

    summaries: list[SystemSummary] = []
    raw_results: dict[str, list[dict[str, Any]]] = {}

    for label, sys_agent in systems:
        res_list = [sys_agent.answer(q.question_id, q.question) for q in questions]
        summary = evaluate_system(label, questions, res_list)
        summaries.append(summary)
        raw_results[label] = [dataclasses.asdict(r) for r in res_list]

    payload = {
        "dataset": dataset,
        "mode": mode,
        "distractor_multiplier": distractor_multiplier,
        "num_questions": len(questions),
        "t0_watermark": t0_watermark,
        "summaries": [dataclasses.asdict(s) for s in summaries],
        "results": raw_results,
    }
    return summaries, payload


def format_markdown_table(summaries: list[SystemSummary]) -> str:
    header = (
        "| System | Overall | Static | Added | Edit Freshness | Deletion Comp. | Citation Faith. | Avg Hops | Avg Tokens |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for s in summaries:
        rows.append(
            f"| {s.system_name} | {s.overall_acc*100:.1f}% | {s.static_acc*100:.1f}% | "
            f"{s.added_acc*100:.1f}% | {s.edit_freshness*100:.1f}% | {s.deletion_compliance*100:.1f}% | "
            f"{s.citation_faithfulness*100:.1f}% | {s.avg_hops:.2f} | {s.avg_tokens:.0f} |"
        )
    return "\n".join(rows)


def write_latex_table(summaries: list[SystemSummary], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Main evaluation results across static multi-hop QA and dynamic corpus mutations (additions, timestamped edits, and deletions).}",
        r"\label{tab:main-results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"System & Overall & Static & Added & Edit Fresh. & Del. Comp. & Cite Faith. & Hops & Tokens \\",
        r"\midrule",
    ]
    for s in summaries:
        name = s.system_name.replace("_", r"\_")
        row = (
            f"{name} & {s.overall_acc*100:.1f}\\% & {s.static_acc*100:.1f}\\% & "
            f"{s.added_acc*100:.1f}\\% & {s.edit_freshness*100:.1f}\\% & "
            f"{s.deletion_compliance*100:.1f}\\% & {s.citation_faithfulness*100:.1f}\\% & "
            f"{s.avg_hops:.2f} & {s.avg_tokens:.0f} \\\\"
        )
        if s.system_name == "VeriMeMo":
            lines.append(r"\midrule")
            row = r"\textbf{" + name + "} & " + " & ".join(
                [
                    rf"\textbf{{{s.overall_acc*100:.1f}\%}}",
                    rf"\textbf{{{s.static_acc*100:.1f}\%}}",
                    rf"\textbf{{{s.added_acc*100:.1f}\%}}",
                    rf"\textbf{{{s.edit_freshness*100:.1f}\%}}",
                    rf"\textbf{{{s.deletion_compliance*100:.1f}\%}}",
                    rf"\textbf{{{s.citation_faithfulness*100:.1f}\%}}",
                    rf"\textbf{{{s.avg_hops:.2f}}}",
                    rf"\textbf{{{s.avg_tokens:.0f}}}",
                ]
            ) + r" \\"
        lines.append(row)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_noise_robustness_sweep(
    multipliers: tuple[int, ...] = (0, 1, 3, 5),
) -> dict[str, list[tuple[int, float]]]:
    """Measure overall accuracy as distractor passages scale from 0x to 5x."""
    curves: dict[str, list[tuple[int, float]]] = {}
    for mult in multipliers:
        summaries, _ = run_benchmark_suite(
            dataset="synthetic_multihop",
            mode="offline",
            distractor_multiplier=mult,
        )
        for s in summaries:
            curves.setdefault(s.system_name, []).append((mult, s.overall_acc))
    return curves


def run_hallucination_resilience_sweep(
    rates: tuple[int, ...] = (0, 25, 50),
) -> dict[str, list[tuple[int, float]]]:
    """Inject parametric hallucinations into M_phi at 0%, 25%, and 50% of static entities."""
    split = load_synthetic_multihop(distractor_multiplier=1)
    dyn = build_synthetic_dynamic_benchmark(split.documents + split.distractors, split.questions)
    static_qs = [q for q in dyn.questions if q.split == "static"]

    base_index = HybridDocumentIndex()
    base_index.add_documents(dyn.t0_documents)
    hot_delta = HotDeltaStore(enabled=True, enable_tombstones=True)
    for mut in dyn.t1_mutations + dyn.t2_mutations:
        hot_delta.apply_mutation(mut, base_index)

    executive_llm = OfflineExecutiveClient()
    curves: dict[str, list[tuple[int, float]]] = {"Pure-MeMo": [], "VeriMeMo": []}

    for pct in rates:
        num_corrupt = round(len(static_qs) * (pct / 100.0))
        overrides = {
            q.entities[-1]: "999,999 hallucinated_units"
            for q in static_qs[:num_corrupt]
            if q.entities
        }
        mem_model = InMemoryParametricModel(hallucination_overrides=overrides)
        shard_mgr = ShardManager(mem_model, ReflectionGenerator(llm=executive_llm))
        shard_mgr.build_initial_shard(dyn.t0_documents, watermark=dyn.t0_watermark)

        memo_agent = PureMeMoBaseline(mem_model)
        vemo_agent = RememberThenVerifyAgent(
            executive_llm=executive_llm,
            memory_model=mem_model,
            base_index=base_index,
            hot_delta=hot_delta,
            memory_watermark=shard_mgr.watermark,
            strict_verification=True,
        )
        memo_sum = evaluate_system("Pure-MeMo", static_qs, [memo_agent.answer(q.question_id, q.question) for q in static_qs])
        vemo_sum = evaluate_system("VeriMeMo", static_qs, [vemo_agent.answer(q.question_id, q.question) for q in static_qs])
        curves["Pure-MeMo"].append((pct, memo_sum.static_acc))
        curves["VeriMeMo"].append((pct, vemo_sum.static_acc))

    return curves


def generate_all_publication_artifacts(
    summary_json_path: str | Path = "results/benchmark_summary.json",
    live_json_path: str | Path = "results/live_qwen27b_eval.json",
    figures_dir: str | Path = "paper/figures",
    tables_dir: str | Path = "paper/tables",
) -> dict[str, Any]:
    """Run DynaHop-220 multi-seed, 5-cycle continual stream, stress sweeps, and emit all 7 figures + 5 tables."""
    dynahop_report = run_dynahop220_multiseed(seeds=(11, 22, 33), distractor_multiplier=2)
    continual_hist = run_continual_sleep_wake_experiment(distractor_multiplier=1)
    continual_report = serialize_continual_report(continual_hist)
    stress_report = run_dynahop220_stress_sweeps(seed=11)

    live_path = Path(live_json_path)
    live_report: dict[str, Any] = (
        json.loads(live_path.read_text(encoding="utf-8")) if live_path.exists() else {"systems": []}
    )

    summary_payload: dict[str, Any] = {
        "dynahop220": dynahop_report,
        "continual_stream": continual_report,
        "stress_sweeps": stress_report,
        "live_qwen27b": {
            "benchmark": live_report.get("benchmark", "DynaHop-36-Live"),
            "executive_llm": live_report.get("executive_llm", "qwen3.8:27b"),
            "num_questions": live_report.get("num_questions", 0),
            "total_wall_clock_sec": live_report.get("total_wall_clock_sec", 0.0),
            "systems": live_report.get("systems", []),
        },
    }

    out_json = Path(summary_json_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    fdir = Path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    write_architecture_figure(fdir / "fig_architecture.tex")
    write_dynahop_split_figure(dynahop_report, fdir / "fig_split_breakdown.tex")
    write_hop_and_live_llm_figure(dynahop_report, live_report, fdir / "fig_hop_and_live.tex")
    write_continual_stream_figure(continual_report, fdir / "fig_continual_stream.tex")
    write_budget_and_pareto_figure(dynahop_report, fdir / "fig_budget_pareto.tex")
    write_stress_sweeps_figure(
        stress_report["noise_sweep"],
        stress_report["hallucination_sweep"],
        fdir / "fig_stress_sweeps.tex",
    )
    write_conflict_and_ablation_figure(dynahop_report, fdir / "fig_conflict_ablation.tex")

    write_all_latex_tables(dynahop_report, continual_report, live_report, tables_dir)
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeriMeMo (Remember, Then Verify) benchmark & ablation suite.")
    parser.add_argument("--dataset", default="synthetic_multihop", choices=["synthetic_multihop", "musique"])
    parser.add_argument("--mode", default="offline", choices=["offline", "live"])
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--distractors", type=int, default=1)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output", default="results/offline_ablation.json")
    parser.add_argument("--latex-table", default="paper/tables/main_results.tex")
    parser.add_argument("--figures-dir", default="paper/figures")
    parser.add_argument("--tables-dir", default="paper/tables")
    parser.add_argument(
        "--generate-publication-artifacts",
        action="store_true",
        help="Generate results/benchmark_summary.json plus all 7 vector figures and 5 LaTeX tables.",
    )
    args = parser.parse_args()

    if args.generate_publication_artifacts:
        summary = generate_all_publication_artifacts(
            summary_json_path="results/benchmark_summary.json",
            live_json_path="results/live_qwen27b_eval.json",
            figures_dir=args.figures_dir,
            tables_dir=args.tables_dir,
        )
        vm = next(r for r in summary["dynahop220"]["systems"] if r["system"] == "VeriMeMo")
        print(
            f"Generated results/benchmark_summary.json, 7 figures in {args.figures_dir}/, "
            f"and 5 tables in {args.tables_dir}/ | DynaHop-220 VeriMeMo: "
            f"{vm['overall_acc']['mean']*100:.1f}% +/- {vm['overall_acc']['std']*100:.1f}%"
        )
        return

    summaries, payload = run_benchmark_suite(
        dataset=args.dataset,
        mode=args.mode,
        distractor_multiplier=args.distractors,
        limit=args.limit,
        model=args.model,
    )

    noise_sweep = run_noise_robustness_sweep() if args.dataset == "synthetic_multihop" else {}
    hallucination_sweep = run_hallucination_resilience_sweep() if args.dataset == "synthetic_multihop" else {}
    payload["noise_sweep"] = noise_sweep
    payload["hallucination_sweep"] = hallucination_sweep

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_latex_table(summaries, args.latex_table)

    fig_dir = Path(args.figures_dir)
    write_architecture_figure(fig_dir / "fig_architecture.tex")
    write_split_breakdown_figure(summaries, fig_dir / "fig_split_breakdown.tex")
    if noise_sweep:
        write_noise_sweep_figure(noise_sweep, fig_dir / "fig_noise_sweep.tex")
    if hallucination_sweep:
        write_pareto_and_hallucination_figure(summaries, hallucination_sweep, fig_dir / "fig_pareto_hallucination.tex")

    print(format_markdown_table(summaries))
    print(f"\nSaved traces to {out_path}, LaTeX table to {args.latex_table}, and vector figures to {fig_dir}/")


if __name__ == "__main__":
    main()
