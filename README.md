# VeriMeMo: Verifiable Memory as a Model

***Remember, Then Verify*: Coupling Modular Parametric Memory with Live Non-Parametric Verification for Dynamic Multi-Hop Reasoning**

[![CI](https://github.com/internet-zero/VeriMeMo/actions/workflows/ci.yml/badge.svg)](https://github.com/internet-zero/VeriMeMo/actions/workflows/ci.yml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(19%20pp.)-b31b1b)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**VeriMeMo** resolves the *Dynamic Knowledge Trilemma*—simultaneously achieving deep 4-hop synthesis under high distractor noise, sub-second adaptation to zero-day additions and policy edits, and strict retrieved-only provenance with two-tier unlearning. Building upon [**MeMo: Memory as a Model**](https://arxiv.org/abs/2605.15156) (Quek et al., 2026), VeriMeMo pairs a frozen Executive LLM ($\mathcal{M}_\theta$) with modular parametric LoRA memory shards ($\mathcal{M}_\varphi$) as a distractor-immune associative bridge index (*Remember*), governed by bounded entity-steered retrieval against a real-time **Hot-Delta & Tombstone Store** ($\mathcal{I}_{\text{hot}}$) and hybrid **Base Index** ($\mathcal{I}_{\text{base}}$) (*Verify*).

📄 **Full Manuscript:** [`paper/main.pdf`](paper/main.pdf) (`paper/main.tex`, 19 pages including theoretical proofs, 7 programmatic TikZ/PGFPlots vector figures, 7 tables, and live `Qwen3.8-27B` case studies).

---

## Architecture: Sleep–Wake Dual-Memory Loop

```mermaid
flowchart LR
    subgraph Wake["Online Wake Phase (Remember, Then Verify)"]
        Q["Multi-Hop Query q"] --> S1["Stage 1: Atomic Clue Decomposition"]
        S1 --> S2["Stage 2 (Remember): Modular Memory Shards M_φ<br/>Surfaces Bridge Entities E* + Draft y_mem"]
        S2 --> S3["Stage 3 (Verify): Entity-Steered Retrieval<br/>Bounded Budget B_rag (avg 1.31 hops)"]
        S3 <--> HOT["Hot-Delta & Tombstone Store I_hot<br/>(Edits τ > T_mem + O(1) Tombstones K_del)"]
        S3 <--> BASE["Hybrid Base Index I_base<br/>(0.65 BM25 + 0.35 Dense TF-IDF)"]
        S3 --> S4["Stage 4: 6-Case Conflict Adjudicator Π<br/>Grounded Answer â + Retrieved Citations"]
    end

    subgraph Sleep["Asynchronous Sleep Phase (Consolidation & Unlearning)"]
        HOT -. "2-Hop Entity Closure N_2(Δ)" .-> R5["MeMo 5-Step Reflection Synthesis"]
        R5 -. "Train Affected Shards & Retire Dirty Shards" .-> S2
    end
```

1. **Online Wake Protocol (*Remember, Then Verify*):**
   - **Stage 1 — Atomic Clue Decomposition:** Isolates entry entities $\mathcal{E}_q$ and target terminal relation $r_H$.
   - **Stage 2 — Parametric Grounding (*Remember*):** Queries modular LoRA shards $\mathcal{M}_\varphi$ (stamped with watermark $T_{\text{mem}}$) to surface hidden multi-hop bridge entities $\mathcal{E}^\star$ and a draft hypothesis $\hat{y}_{\text{mem}}$.
   - **Stage 3 — Memory-Steered Verification (*Verify*):** Uses $\mathcal{E}_q \cup \mathcal{E}^\star$ to steer bounded retrieval ($B_{\text{rag}}=3$, early-stopping at **1.31 avg hops**) across $\mathcal{I}_{\text{hot}}$ and $\mathcal{I}_{\text{base}}$, short-circuiting immediately on entity-keyed tombstones $\mathcal{K}_{\text{del}}$.
   - **Stage 4 — 6-Case Conflict Adjudicator ($\Pi$):** Enforces strict precedence (*Tombstone Abstain > Hot-Delta Override > Verbatim Base Override > Verified Agreement*), guaranteeing every non-abstained claim cites strictly retrieved passages ($\mathcal{C}_{\text{cite}} \subseteq \mathcal{R}_q$).
2. **Asynchronous Sleep Protocol (*Modular Consolidation & Exact Unlearning*):**
   - Computes the 2-hop entity closure around post-watermark mutations, runs MeMo's 5-step single- and cross-document reflection generator, updates only affected shards (**-54.8% SFT cost** vs. full retraining), and retires tombstoned shards for **0.0% post-Sleep weight leakage** (vs. **90.0% leakage** under Task-Arithmetic, DARE, and TIES merging).

---

## Key Empirical Results

### 1. `DynaHop-220` Multi-Seed Benchmark (220 2/3/4-Hop Questions, 864 Document States, 3 Seeds)

| System | Overall (%) | Static | Added | Edit Fresh. | Del. Comp. | Cite Faith. | 2-Hop | 3-Hop | 4-Hop | Avg Hops | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BM25-RAG` ($k=5$) | 13.6 ± 0.0 | 1.1 | 12.5 | 4.0 | 55.0 | 10.9 | 1.4 | 23.0 | 12.0 | 1.00 | 128 |
| `Hybrid-RAG` (BM25+Dense) | 13.2 ± 0.0 | 3.3 | 5.0 | 2.0 | 57.5 | 10.4 | 2.9 | 20.0 | 14.0 | 1.00 | 128 |
| `HippoRAG2` (PPR Graph) | $\underline{70.0 \pm 0.0}$ | 63.3 | 95.0 | 60.0 | 72.5 | 69.1 | 74.3 | 89.0 | 26.0 | 1.00 | 152 |
| `Agentic-RAG` (3-Turn) | 69.5 ± 0.0 | 68.9 | 82.5 | 56.0 | 75.0 | 67.7 | 78.6 | 85.0 | 26.0 | 2.71 | 369 |
| `Agentic-RAG + HyDE` | 59.6 ± 0.0 | 72.2 | 60.0 | 64.0 | 25.0 | 55.0 | 78.6 | 71.0 | 10.0 | 2.76 | 441 |
| `Pure-MeMo` (Parametric) | 36.4 ± 0.9 | 84.4 | 0.0 | 3.3 | 5.8 | 1.1 | 32.9 | 34.3 | 45.3 | 0.00 | 74 |
| `VeriMeMo` (No Tomb.) | 77.0 ± 0.3 | 98.5 | 100.0 | 81.3 | 0.0 | 77.0 | 85.7 | 82.0 | 54.7 | 1.49 | 402 |
| **`VeriMeMo` (Ours)** | **94.8 ± 0.7** | **98.5** | **100.0** | **81.3** | **98.3** | **94.8** | **100.0** | **100.0** | **77.3** | **1.31** | **362** |

### 2. Live `Qwen3.8-27B` Neural Evaluation (`DynaHop-36-Live`, Greedy $T=0$)

| System (`Qwen3.8-27B`) | Overall (%) | Static | Added | Edit | Del. | Cite | 2H / 3H / 4H (%) | Neural Tok | Latency (ms/q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BM25-RAG` | 30.6 | 0.0 | 14.3 | 30.0 | 100.0 | 30.6 | 13 / 42 / 44 | 482 | 1,242 |
| `Pure-MeMo` | 19.4 | 58.3 | 0.0 | 0.0 | 0.0 | 0.0 | 20 / 17 / 22 | 82 | 497 |
| `HippoRAG2` (PPR) | 77.8 | 75.0 | 100.0 | 50.0 | 100.0 | 77.8 | 93 / 100 / 22 | 561 | 1,600 |
| `Agentic-RAG` (3-Turn) | 77.8 | 75.0 | 85.7 | 60.0 | 100.0 | 77.8 | 93 / 92 / 33 | 1,328 | 4,565 |
| `VeriMeMo` (No Tomb.) | 88.9 | 91.7 | 100.0 | 70.0 | 100.0 | 88.9 | 100 / 100 / 56 | 613 | 1,090 |
| **`VeriMeMo` (Ours)** | **88.9** | **91.7** | **100.0** | **70.0** | **100.0** | **88.9** | **100 / 100 / 56** | **527** | **647 (7.06× faster)** |

### 3. 5-Cycle Continual Sleep–Wake Stream ($t_1 \to t_5$): Shard Retirement vs. Weight Merging

| Consolidation Regime | Cycle-5 Acc (%) | Static | Added | Edit Fresh. | Del. Comp. | Post-Sleep Weight Leak (%) | Cumul. SFT Docs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Static-MeMo` (Frozen $t_0$) | 46.6 | 93.1 | 0.0 | 0.0 | 0.0 | 90.0 | 149 |
| `MeMo + Task-Arithmetic` | 72.4 | 93.1 | 80.0 | 66.7 | 0.0 | 90.0 | 207 |
| `MeMo + DARE-Linear` | 74.1 | 96.6 | 80.0 | 66.7 | 0.0 | 90.0 | 207 |
| `MeMo + TIES` ($\rho=0.3$) | 70.7 | 96.6 | 80.0 | 44.4 | 0.0 | 90.0 | 207 |
| `Full-Retrain` (Monolithic) | 75.9 | 96.6 | 80.0 | 88.9 | 0.0 | **0.0** | 949 |
| **`VeriMeMo` (Sleep–Wake)** | **98.3** | **96.6** | **100.0** | **100.0** | **100.0** | **0.0** | **429 (-54.8%)** |

---

## Quick Start & Full Reproduction

Core evaluation, multi-seed sweeps, weight-merging simulations, figure/table generation, and all 25 scientific-integrity unit tests run on **Python 3.10+ stdlib with zero external dependencies**:

```bash
# 1. Run all 25 unit & scientific-integrity tests (zero metadata leakage, retrieved-only citations)
make test

# 2. Regenerate results/benchmark_summary.json, all 7 TikZ/PGFPlots figures, and all 5 LaTeX tables (<30s on CPU)
make artifacts

# 3. Compile paper/main.pdf via Tectonic
make paper
```

### Live Neural LLM Evaluation & GPU LoRA Shard Training

```bash
# Run live neural evaluation against local Ollama (e.g., Qwen3.8-27B at T=0)
make eval-qwen27b

# Optional: install PyTorch/PEFT/HuggingFace extras for GPU LoRA shard training & MuSiQue loader
pip install -e ".[llm,datasets,train]"

PYTHONPATH=src python3 -m rtv.memory_model.train_lora \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --reflections results/reflections_t0.jsonl \
  --output-dir adapters/shard_t0
```

---

## Repository Structure

| Path | Description |
|---|---|
| `src/rtv/data/` | `DynaHop-220` (2/3/4-hop dynamic benchmark with bridge re-routes & alias tombstones), 56-question suite, and `MuSiQue` loader |
| `src/rtv/memory_model/` | MeMo 5-step reflection generator (`reflect_gen.py`), Task-Arithmetic / DARE / TIES merging (`merging.py`), modular 2-hop Sleep `ShardManager`, and PEFT LoRA trainer |
| `src/rtv/retrieval/` | Inverted-postings hybrid BM25 + dense TF-IDF Base Index (`doc_index.py`) and $O(1)$ Hot-Delta + Tombstone overlay (`hot_delta.py`) |
| `src/rtv/agent/` | 4-stage *Remember, Then Verify* orchestrator (`rtv_agent.py`), 6-case Conflict Adjudicator (`conflict_policy.py`), `HippoRAG2` PPR, `Hybrid-RAG`, `Agentic-RAG`, and `HyDE` baselines |
| `src/rtv/llm/` | Zero-dependency HTTP clients for local Ollama (`OllamaChatClient`) and OpenAI-compatible endpoints (`StdlibOpenAIHTTPClient`) |
| `src/rtv/eval/` | Multi-seed runner (`multiseed.py`), 5-cycle Sleep–Wake continual evaluator (`continual.py`), live 27B harness (`live_llm.py`), metrics, and TikZ/PGFPlots generator (`charts.py`) |
| `results/` | Committed empirical artifacts: `benchmark_summary.json` and `live_qwen27b_eval.json` |
| `paper/` | Full 19-page manuscript (`main.tex`, `main.pdf`), 32-entry bibliography (`references.bib`), `figures/fig_*.tex`, and `tables/tab_*.tex` |
| `tests/` | 25 unit & anti-leakage tests (`test_scientific_integrity.py`, `test_merging_and_continual.py`, `test_dynahop220.py`, `test_publication_artifacts.py`, etc.) |

## Citation

```bibtex
@article{reddy2026verimemo,
  title   = {VeriMeMo: Verifiable Memory as a Model --- Remember, Then Verify for Dynamic Multi-Hop Reasoning},
  author  = {Reddy, Akshay},
  year    = {2026},
  url     = {https://github.com/internet-zero/VeriMeMo}
}
```

