# VeriMeMo: Verifiable Memory as a Model

***Remember, Then Verify* — Coupling Parametric Memory Models with Agentic RAG for Dynamic Knowledge**

This repository contains the end-to-end prototype, 56-question dynamic mutation benchmark harness, baseline implementations, evaluation & vector-chart suite, and LaTeX manuscript for **VeriMeMo** (extending *MeMo: Memory as a Model*, Quek et al., [arXiv:2605.15156](https://arxiv.org/abs/2605.15156), 2026).

## Architecture

- **Online Inference (*Remember, Then Verify*):**
  1. **Stage 1 (Memory Grounding):** Decompose complex query into atomic sub-questions and query the parametric Memory Model $\mathcal{M}_\varphi$ in parallel.
  2. **Stage 2 (Entity Identification):** Iteratively resolve cross-document entities and form candidate hypotheses (escalating to Agentic RAG on low confidence or post-watermark queries).
  3. **Stage 3 (Memory-Guided Agentic RAG Verification):** Query the real-time **Hot-Delta Store** (edits + deletion tombstones) and **Full Document Index** using entities surfaced by $\mathcal{M}_\varphi$, with a bounded $B_{\text{rag}}$ fallback loop.
  4. **Stage 4 (Conflict-Aware Synthesis):** Resolve disagreements via an explicit trust policy (recency overrides stale memory, tombstones suppress deleted facts, verbatim evidence overrides hallucinations) and emit inline citations.
- **Offline Continual Consolidation (*Sleep–Wake Loop*):**
  - **Wake Phase:** Real-time writes/edits/tombstones hit $\mathcal{I}_{\text{hot}}$ in milliseconds.
  - **Sleep Phase:** Runs MeMo's 5-step reflection synthesis on deltas, trains modular time-window LoRA shards, merges/routes adapters, retires shards containing deleted data for weight-level unlearning, and advances watermark $T_{\text{mem}}$.

## Quick Start

```bash
# 1. Run all unit & integration tests (zero external deps required)
make test

# 2. Run the full offline ablation suite (generates results JSON + LaTeX table)
make eval
```

## Running with Live LLMs & Real LoRA Training

```bash
# Install optional live LLM, dataset, and GPU training dependencies
pip install -e ".[llm,datasets,train]"

# Generate reflections & train a Qwen2.5-1.5B LoRA memory shard
PYTHONPATH=src python3 -m rtv.memory_model.train_lora \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --reflections results/reflections_t0.jsonl \
  --output-dir adapters/shard_t0

# Run live MuSiQue dynamic ablation (requires OPENAI_API_KEY or OPENAI_BASE_URL)
make eval-musique
```

## Layout

| Path | Purpose |
|---|---|
| `src/rtv/data/` | Multi-hop dataset loaders (`synthetic_multihop`, `musique`) and $t_0 \to t_1 \to t_2$ dynamic mutation harness |
| `src/rtv/memory_model/` | MeMo 5-step reflection generator, PyTorch/PEFT LoRA trainer, and modular shard manager |
| `src/rtv/retrieval/` | Hybrid BM25 + dense document index and real-time Hot-Delta + Tombstone store |
| `src/rtv/agent/` | 6-case Conflict Resolution policy, 4-stage *Remember, Then Verify* orchestrator, and 4 baselines |
| `src/rtv/eval/` | Metric suite (EM, F1, citation faithfulness, edit freshness, deletion compliance, efficiency) and CLI runner |
| `paper/` | LaTeX manuscript (`main.tex`), bibliography (`references.bib`), and auto-generated tables (`tables/`) |
| `tests/` | Unit & end-to-end integration tests |
