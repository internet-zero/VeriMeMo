"""Live neural LLM evaluation runner on a stratified subset of DynaHop-220."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rtv.agent.baselines import (
    AgenticRAGBaseline,
    BM25RAGBaseline,
    HippoRAG2Baseline,
    PureMeMoBaseline,
)
from rtv.agent.orchestrator import RememberThenVerifyAgent
from rtv.data.dynahop220 import RealisticLoRAMemoryWrapper, build_dynahop_220_benchmark
from rtv.eval.metrics import evaluate_system, is_answer_correct
from rtv.llm.client import LLMClient, OllamaChatClient
from rtv.memory_model.reflect_gen import ReflectionGenerator
from rtv.memory_model.shard_manager import ShardManager
from rtv.memory_model.train_lora import InMemoryParametricModel
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.retrieval.hot_delta import HotDeltaStore
from rtv.types import Document, EvalQuestion


def select_stratified_dynahop_subset(
    questions: list[EvalQuestion],
    per_split: dict[str, int] | None = None,
) -> list[EvalQuestion]:
    """Select a deterministic hop-balanced stratified subset of DynaHop-220."""
    quotas = per_split or {"static": 12, "edited": 10, "added": 7, "deleted": 7}
    selected: list[EvalQuestion] = []
    for split_name, target_n in quotas.items():
        pool = [q for q in questions if q.split == split_name]
        by_hop: dict[int, list[EvalQuestion]] = {2: [], 3: [], 4: []}
        for q in pool:
            by_hop.setdefault(q.hops, []).append(q)
        picked: list[EvalQuestion] = []
        idx = 0
        while len(picked) < min(target_n, len(pool)):
            progressed = False
            for h in (2, 3, 4):
                bucket = by_hop.get(h, [])
                if idx < len(bucket) and len(picked) < target_n:
                    picked.append(bucket[idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        selected.extend(picked)
    return selected


def run_live_llm_benchmark(
    llm: LLMClient,
    model_label: str = "qwen3.8:27b",
    seed: int = 11,
    per_split: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate neural LLM executive synthesis & query rewriting on stratified DynaHop-220."""
    t_start = time.perf_counter()
    dyn = build_dynahop_220_benchmark(distractor_multiplier=2)
    subset = select_stratified_dynahop_subset(dyn.questions, per_split=per_split)

    base_index = HybridDocumentIndex()
    base_index.add_documents([Document(**{**d.__dict__}) for d in dyn.t0_documents])

    raw_mem = InMemoryParametricModel()
    mgr = ShardManager(raw_mem, ReflectionGenerator())
    mgr.build_initial_shard(dyn.t0_documents, watermark=dyn.t0_watermark, num_modular_shards=8)
    mem = RealisticLoRAMemoryWrapper(raw_mem, seed=seed)

    hot_delta = HotDeltaStore(enabled=True, enable_tombstones=True)
    hot_no_tomb = HotDeltaStore(enabled=True, enable_tombstones=False)
    for m in dyn.t1_mutations + dyn.t2_mutations:
        hot_delta.apply_mutation(m, base_index)
    for m in dyn.t1_mutations:
        if m.document is not None:
            hot_no_tomb._index.upsert(m.document)

    systems = [
        ("BM25-RAG", BM25RAGBaseline(llm, base_index, top_k=5)),
        ("HippoRAG2", HippoRAG2Baseline(llm, base_index, top_k=6)),
        ("Agentic-RAG", AgenticRAGBaseline(llm, base_index, max_turns=3, top_k=4)),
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

    rows: list[dict[str, Any]] = []
    sample_traces: list[dict[str, Any]] = []

    for name, sys_obj in systems:
        sys_t0 = time.perf_counter()
        res = [sys_obj.answer(q.question_id, q.question) for q in subset]
        summ = evaluate_system(name, subset, res)
        elapsed = round(time.perf_counter() - sys_t0, 2)

        by_q = {r.question_id: r for r in res}
        hop_acc: dict[str, float] = {}
        for h in (2, 3, 4):
            h_qs = [q for q in subset if q.hops == h]
            hop_acc[f"hop{h}_acc"] = (
                round(sum(1 for q in h_qs if is_answer_correct(q, by_q[q.question_id])) / len(h_qs), 4)
                if h_qs
                else 0.0
            )

        row = {
            **asdict(summ),
            **hop_acc,
            "wall_clock_sec": elapsed,
            "avg_latency_ms": round(sum(r.latency_ms for r in res) / max(1, len(res)), 1),
        }
        rows.append(row)

        if name == "VeriMeMo":
            for q, r in list(zip(subset, res))[:6]:
                sample_traces.append(
                    {
                        "question_id": q.question_id,
                        "split": q.split,
                        "hops": q.hops,
                        "question": q.question,
                        "gold": q.gold_answer,
                        "predicted": r.answer,
                        "abstained": r.abstained,
                        "conflict_case": r.conflict_case,
                        "tokens_used": r.tokens_used,
                        "latency_ms": r.latency_ms,
                    }
                )

    return {
        "benchmark": "DynaHop-36-Live",
        "executive_llm": model_label,
        "seed": seed,
        "num_questions": len(subset),
        "split_counts": {
            sp: sum(1 for q in subset if q.split == sp) for sp in ("static", "edited", "added", "deleted")
        },
        "hop_counts": {f"{h}-hop": sum(1 for q in subset if q.hops == h) for h in (2, 3, 4)},
        "total_wall_clock_sec": round(time.perf_counter() - t_start, 2),
        "systems": rows,
        "verimemo_sample_predictions": sample_traces,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live Ollama/OpenAI LLM benchmark for VeriMeMo.")
    parser.add_argument("--model", default="qwen3.8:27b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--output", default="results/live_qwen27b_eval.json")
    args = parser.parse_args()

    client = OllamaChatClient(model=args.model, base_url=args.base_url, max_tokens=48)
    report = run_live_llm_benchmark(client, model_label=args.model)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved live neural evaluation to {out_path} ({report['total_wall_clock_sec']}s)")
    for s in report["systems"]:
        print(
            f"{s['system_name']:20s}: All={s['overall_acc']*100:5.1f}% | "
            f"Stat={s['static_acc']*100:5.1f}% | Add={s['added_acc']*100:5.1f}% | "
            f"Edit={s['edit_freshness']*100:5.1f}% | Del={s['deletion_compliance']*100:5.1f}% | "
            f"Cite={s['citation_faithfulness']*100:5.1f}% | Tok={s['avg_tokens']:.0f} | {s['wall_clock_sec']}s"
        )


if __name__ == "__main__":
    main()
