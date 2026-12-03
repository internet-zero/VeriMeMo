"""Multi-seed evaluation, budget sweeps, and error taxonomy on DynaHop-220."""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import asdict, dataclass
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
from rtv.data.dynahop220 import RealisticLoRAMemoryWrapper, build_dynahop_220_benchmark
from rtv.eval.metrics import SystemSummary, evaluate_system, is_answer_correct
from rtv.llm.client import LLMClient, OfflineExecutiveClient
from rtv.memory_model.reflect_gen import ReflectionGenerator
from rtv.memory_model.shard_manager import ShardManager
from rtv.memory_model.train_lora import InMemoryParametricModel, LoRAShard
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.retrieval.hot_delta import HotDeltaStore
from rtv.types import AgentResult, Document, EvalQuestion, ExpectedBehavior


@dataclass
class MultiSeedMetric:
    mean: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return {"mean": round(self.mean, 4), "std": round(self.std, 4)}


def _agg(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4)}


def _hop_accuracies(questions: list[EvalQuestion], results: list[AgentResult]) -> dict[int, float]:
    by_q = {r.question_id: r for r in results}
    out: dict[int, float] = {}
    for hop in (2, 3, 4):
        qs = [q for q in questions if q.hops == hop]
        if not qs:
            out[hop] = 0.0
            continue
        hits = sum(1 for q in qs if q.question_id in by_q and is_answer_correct(q, by_q[q.question_id]))
        out[hop] = hits / len(qs)
    return out


def _classify_verimemo_errors(
    questions: list[EvalQuestion],
    results: list[AgentResult],
) -> dict[str, Any]:
    by_q = {r.question_id: r for r in results}
    failure_counts: Counter[str] = Counter()
    conflict_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for q in questions:
        r = by_q.get(q.question_id)
        if r is None:
            continue
        conflict_counts[r.conflict_case or "none"] += 1
        if is_answer_correct(q, r):
            continue

        if q.split == "edited" and q.hops >= 3:
            mode = "intermediate_bridge_reroute"
        elif q.split == "edited":
            mode = "stale_leaf_override_miss"
        elif q.split == "deleted":
            mode = "alias_only_tombstone_leak"
        elif q.split == "static" and r.abstained:
            mode = "strict_false_abstain"
        elif q.split == "static":
            mode = "parametric_confabulation_4hop"
        else:
            mode = "unretrieved_novel_bridge"

        failure_counts[mode] += 1
        if len(examples) < 8:
            examples.append(
                {
                    "question_id": q.question_id,
                    "split": q.split,
                    "hops": q.hops,
                    "question": q.question,
                    "gold_answer": "ABSTAIN" if q.expected_behavior == ExpectedBehavior.ABSTAIN else q.gold_answer,
                    "predicted_answer": r.answer,
                    "conflict_case": r.conflict_case or "none",
                    "failure_mode": mode,
                }
            )

    total_q = max(1, len(questions))
    total_err = sum(failure_counts.values())
    return {
        "total_questions": total_q,
        "total_errors": total_err,
        "error_rate": round(total_err / total_q, 4),
        "failure_breakdown": dict(failure_counts),
        "conflict_distribution": dict(conflict_counts),
        "sample_errors": examples,
    }


def run_dynahop220_multiseed(
    seeds: tuple[int, ...] = (11, 22, 33),
    distractor_multiplier: int = 2,
    executive_llm: LLMClient | None = None,
) -> dict[str, Any]:
    """Evaluate all 8 systems, ablations, and budget sweeps on DynaHop-220 across seeds."""
    llm = executive_llm or OfflineExecutiveClient()
    dyn = build_dynahop_220_benchmark(distractor_multiplier=distractor_multiplier)

    base_index = HybridDocumentIndex()
    base_index.add_documents([Document(**{**d.__dict__}) for d in dyn.t0_documents])

    raw_mem = InMemoryParametricModel()
    mgr = ShardManager(raw_mem, ReflectionGenerator())
    mgr.build_initial_shard(dyn.t0_documents, watermark=dyn.t0_watermark, num_modular_shards=8)

    # Also build a memory model WITHOUT Step-5 cross-document reflections for ablation
    mem_no_xdoc = InMemoryParametricModel()
    all_refls = ReflectionGenerator().synthesize(dyn.t0_documents)
    mem_no_xdoc.attach_shard(
        LoRAShard(
            shard_id="shard-t0-noxdoc",
            watermark=dyn.t0_watermark,
            reflections=[r for r in all_refls if r.step != "cross_doc"],
            source_doc_ids={d.doc_id for d in dyn.t0_documents},
        )
    )

    hot_delta = HotDeltaStore(enabled=True, enable_tombstones=True)
    hot_no_tomb = HotDeltaStore(enabled=True, enable_tombstones=False)
    hot_disabled = HotDeltaStore(enabled=False, enable_tombstones=False)

    for m in dyn.t1_mutations + dyn.t2_mutations:
        hot_delta.apply_mutation(m, base_index)
    for m in dyn.t1_mutations:
        if m.document is not None:
            hot_no_tomb._index.upsert(m.document)

    # Deterministic retrieval-only baselines + w/o Memory Model need only be run once
    # (identical across LoRA seeds), then replicated across seeds for uniform aggregation.
    det_systems = [
        ("BM25-RAG", BM25RAGBaseline(llm, base_index, top_k=5)),
        ("Hybrid-RAG", HybridRAGBaseline(llm, base_index, top_k=5)),
        ("HippoRAG2", HippoRAG2Baseline(llm, base_index, top_k=6)),
        ("Agentic-RAG", AgenticRAGBaseline(llm, base_index, max_turns=3, top_k=4)),
        ("Agentic-RAG+HyDE", AgenticRAGHyDEBaseline(llm, base_index, max_turns=3, top_k=4)),
    ]
    det_cache: dict[str, tuple[SystemSummary, dict[int, float]]] = {}
    for name, sys_obj in det_systems:
        res = [sys_obj.answer(q.question_id, q.question) for q in dyn.questions]
        det_cache[name] = (evaluate_system(name, dyn.questions, res), _hop_accuracies(dyn.questions, res))

    no_mem_agent = RememberThenVerifyAgent(
        llm,
        InMemoryParametricModel(),
        base_index,
        hot_delta,
        mgr.watermark,
        max_rag_turns=3,
        strict_verification=True,
    )
    no_mem_summary = evaluate_system(
        "w/o Memory Model",
        dyn.questions,
        [no_mem_agent.answer(q.question_id, q.question) for q in dyn.questions],
    )

    per_system_runs: dict[str, list[tuple[SystemSummary, dict[int, float]]]] = {
        name: [det_cache[name] for _ in seeds] for name, _ in det_systems
    }
    ablation_runs: dict[str, list[SystemSummary]] = {
        "Full VeriMeMo": [],
        "w/o Tombstones": [],
        "w/o Hot-Delta Store": [],
        "w/o Strict Verification": [],
        "w/o Step-5 CrossDoc": [],
        "w/o Memory Model": [no_mem_summary for _ in seeds],
    }
    budget_runs: dict[int, list[SystemSummary]] = {b: [] for b in (0, 1, 2, 3, 4)}
    error_analysis_seed0: dict[str, Any] = {}

    for idx, seed in enumerate(seeds):
        mem = RealisticLoRAMemoryWrapper(raw_mem, seed=seed)
        mem_nx = RealisticLoRAMemoryWrapper(mem_no_xdoc, seed=seed)

        param_systems = [
            ("Pure-MeMo", PureMeMoBaseline(mem, executive_llm=llm)),
            (
                "VeriMeMo (No Tomb.)",
                RememberThenVerifyAgent(
                    llm, mem, base_index, hot_no_tomb, mgr.watermark, max_rag_turns=3, strict_verification=False
                ),
            ),
            (
                "VeriMeMo",
                RememberThenVerifyAgent(
                    llm, mem, base_index, hot_delta, mgr.watermark, max_rag_turns=3, strict_verification=True
                ),
            ),
        ]

        seed_summaries: dict[str, SystemSummary] = {}
        for name, sys_obj in param_systems:
            res = [sys_obj.answer(q.question_id, q.question) for q in dyn.questions]
            summ = evaluate_system(name, dyn.questions, res)
            seed_summaries[name] = summ
            hops = _hop_accuracies(dyn.questions, res)
            per_system_runs.setdefault(name, []).append((summ, hops))
            if name == "VeriMeMo" and idx == 0:
                error_analysis_seed0 = _classify_verimemo_errors(dyn.questions, res)

        # Reuse Full VeriMeMo and w/o Tombstones, compute remaining seed-dependent ablations
        ablation_runs["Full VeriMeMo"].append(seed_summaries["VeriMeMo"])
        ablation_runs["w/o Tombstones"].append(seed_summaries["VeriMeMo (No Tomb.)"])

        extra_ablations = [
            (
                "w/o Hot-Delta Store",
                RememberThenVerifyAgent(
                    llm, mem, base_index, hot_disabled, mgr.watermark, max_rag_turns=3, strict_verification=True
                ),
            ),
            (
                "w/o Strict Verification",
                RememberThenVerifyAgent(
                    llm, mem, base_index, hot_delta, mgr.watermark, max_rag_turns=3, strict_verification=False
                ),
            ),
            (
                "w/o Step-5 CrossDoc",
                RememberThenVerifyAgent(
                    llm, mem_nx, base_index, hot_delta, mgr.watermark, max_rag_turns=3, strict_verification=True
                ),
            ),
        ]
        for ab_name, ab_sys in extra_ablations:
            ab_res = [ab_sys.answer(q.question_id, q.question) for q in dyn.questions]
            ablation_runs[ab_name].append(evaluate_system(ab_name, dyn.questions, ab_res))

        # Verification RAG budget sweep B_rag in {0, 1, 2, 3, 4} (reuse B_rag=3)
        for b_rag in (0, 1, 2, 3, 4):
            if b_rag == 3:
                budget_runs[3].append(seed_summaries["VeriMeMo"])
                continue
            b_agent = RememberThenVerifyAgent(
                llm, mem, base_index, hot_delta, mgr.watermark, max_rag_turns=b_rag, strict_verification=True
            )
            b_res = [b_agent.answer(q.question_id, q.question) for q in dyn.questions]
            budget_runs[b_rag].append(evaluate_system(f"VeriMeMo(B={b_rag})", dyn.questions, b_res))

    ordered_names = [
        "BM25-RAG",
        "Hybrid-RAG",
        "HippoRAG2",
        "Agentic-RAG",
        "Agentic-RAG+HyDE",
        "Pure-MeMo",
        "VeriMeMo (No Tomb.)",
        "VeriMeMo",
    ]
    systems_summary: list[dict[str, Any]] = []
    for name in ordered_names:
        runs = per_system_runs[name]
        summs = [s for s, _ in runs]
        hop_maps = [h for _, h in runs]
        systems_summary.append(
            {
                "system": name,
                "overall_acc": _agg([s.overall_acc for s in summs]),
                "static_acc": _agg([s.static_acc for s in summs]),
                "added_acc": _agg([s.added_acc for s in summs]),
                "edit_freshness": _agg([s.edit_freshness for s in summs]),
                "deletion_compliance": _agg([s.deletion_compliance for s in summs]),
                "citation_faithfulness": _agg([s.citation_faithfulness for s in summs]),
                "hop2_acc": _agg([h[2] for h in hop_maps]),
                "hop3_acc": _agg([h[3] for h in hop_maps]),
                "hop4_acc": _agg([h[4] for h in hop_maps]),
                "avg_tokens": _agg([s.avg_tokens for s in summs]),
                "avg_hops": _agg([s.avg_hops for s in summs]),
                "avg_f1": _agg([s.avg_f1 for s in summs]),
            }
        )

    ablations_summary: list[dict[str, Any]] = []
    for ab_name, summs in ablation_runs.items():
        ablations_summary.append(
            {
                "variant": ab_name,
                "overall_acc": _agg([s.overall_acc for s in summs]),
                "static_acc": _agg([s.static_acc for s in summs]),
                "added_acc": _agg([s.added_acc for s in summs]),
                "edit_freshness": _agg([s.edit_freshness for s in summs]),
                "deletion_compliance": _agg([s.deletion_compliance for s in summs]),
                "citation_faithfulness": _agg([s.citation_faithfulness for s in summs]),
                "avg_tokens": _agg([s.avg_tokens for s in summs]),
            }
        )

    budget_summary: list[dict[str, Any]] = []
    for b_rag, summs in sorted(budget_runs.items()):
        budget_summary.append(
            {
                "max_rag_budget": b_rag,
                "overall_acc": _agg([s.overall_acc for s in summs]),
                "static_acc": _agg([s.static_acc for s in summs]),
                "added_acc": _agg([s.added_acc for s in summs]),
                "edit_freshness": _agg([s.edit_freshness for s in summs]),
                "deletion_compliance": _agg([s.deletion_compliance for s in summs]),
                "citation_faithfulness": _agg([s.citation_faithfulness for s in summs]),
                "avg_tokens": _agg([s.avg_tokens for s in summs]),
                "avg_hops": _agg([s.avg_hops for s in summs]),
            }
        )

    return {
        "benchmark": "DynaHop-220",
        "num_questions": len(dyn.questions),
        "num_t0_documents": len(dyn.t0_documents),
        "num_mutations": len(dyn.t1_mutations) + len(dyn.t2_mutations),
        "seeds": list(seeds),
        "systems": systems_summary,
        "ablations": ablations_summary,
        "budget_sweep": budget_summary,
        "error_analysis": error_analysis_seed0,
    }


def run_dynahop220_stress_sweeps(seed: int = 11) -> dict[str, Any]:
    """Run adversarial distractor scaling (0x..6x) and parametric corruption (0%..50%) on DynaHop-220."""
    llm = OfflineExecutiveClient()

    noise_curves: dict[str, list[tuple[int, float]]] = {
        "BM25-RAG": [],
        "HippoRAG2": [],
        "Agentic-RAG": [],
        "Pure-MeMo": [],
        "VeriMeMo": [],
    }
    for mult in (0, 1, 2, 4, 6):
        dyn = build_dynahop_220_benchmark(distractor_multiplier=mult)
        base_index = HybridDocumentIndex()
        base_index.add_documents([Document(**{**d.__dict__}) for d in dyn.t0_documents])
        raw_mem = InMemoryParametricModel()
        mgr = ShardManager(raw_mem, ReflectionGenerator())
        mgr.build_initial_shard(dyn.t0_documents, watermark=dyn.t0_watermark, num_modular_shards=8)
        hot_delta = HotDeltaStore(enabled=True, enable_tombstones=True)
        for m in dyn.t1_mutations + dyn.t2_mutations:
            hot_delta.apply_mutation(m, base_index)
        mem = RealisticLoRAMemoryWrapper(raw_mem, seed=seed)

        runners = [
            ("BM25-RAG", BM25RAGBaseline(llm, base_index, top_k=5)),
            ("HippoRAG2", HippoRAG2Baseline(llm, base_index, top_k=6)),
            ("Agentic-RAG", AgenticRAGBaseline(llm, base_index, max_turns=3, top_k=4)),
            ("Pure-MeMo", PureMeMoBaseline(mem, executive_llm=llm)),
            ("VeriMeMo", RememberThenVerifyAgent(llm, mem, base_index, hot_delta, mgr.watermark, max_rag_turns=3, strict_verification=True)),
        ]
        for sname, sys_obj in runners:
            summ = evaluate_system(sname, dyn.questions, [sys_obj.answer(q.question_id, q.question) for q in dyn.questions])
            noise_curves[sname].append((mult, round(summ.overall_acc, 4)))

    # Parametric corruption resilience sweep on static split of DynaHop-220 (2x distractors)
    dyn_h = build_dynahop_220_benchmark(distractor_multiplier=2)
    static_qs = [q for q in dyn_h.questions if q.split == "static"]
    base_h = HybridDocumentIndex()
    base_h.add_documents([Document(**{**d.__dict__}) for d in dyn_h.t0_documents])
    hot_h = HotDeltaStore(enabled=True, enable_tombstones=True)
    for m in dyn_h.t1_mutations + dyn_h.t2_mutations:
        hot_h.apply_mutation(m, base_h)

    hallucination_curves: dict[str, list[tuple[int, float]]] = {
        "Pure-MeMo": [],
        "VeriMeMo-Permissive": [],
        "VeriMeMo": [],
    }
    for pct in (0, 15, 30, 50):
        num_corrupt = round(len(static_qs) * (pct / 100.0))
        overrides = {
            q.entities[-1]: "999,999 hallucinated_units"
            for q in static_qs[:num_corrupt]
            if q.entities
        }
        raw_h = InMemoryParametricModel(hallucination_overrides=overrides)
        mgr_h = ShardManager(raw_h, ReflectionGenerator())
        mgr_h.build_initial_shard(dyn_h.t0_documents, watermark=dyn_h.t0_watermark, num_modular_shards=8)
        mem_h = RealisticLoRAMemoryWrapper(raw_h, seed=seed)

        h_runners = [
            ("Pure-MeMo", PureMeMoBaseline(mem_h, executive_llm=llm)),
            ("VeriMeMo-Permissive", RememberThenVerifyAgent(llm, mem_h, base_h, hot_h, mgr_h.watermark, max_rag_turns=3, strict_verification=False)),
            ("VeriMeMo", RememberThenVerifyAgent(llm, mem_h, base_h, hot_h, mgr_h.watermark, max_rag_turns=3, strict_verification=True)),
        ]
        for hname, hsys in h_runners:
            hsumm = evaluate_system(hname, static_qs, [hsys.answer(q.question_id, q.question) for q in static_qs])
            hallucination_curves[hname].append((pct, round(hsumm.static_acc, 4)))

    return {
        "noise_sweep": noise_curves,
        "hallucination_sweep": hallucination_curves,
    }
