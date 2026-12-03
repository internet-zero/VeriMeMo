"""Apples-to-apples baselines: BM25-RAG, Hybrid-RAG, HippoRAG2 (PPR), Agentic-RAG, Agentic-RAG+HyDE, Pure-MeMo."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

from rtv.llm.client import LLMClient, OfflineExecutiveClient
from rtv.memory_model.train_lora import ParametricMemoryModel
from rtv.retrieval.base_index import HybridDocumentIndex, tokenize
from rtv.types import AgentResult, Citation, RetrievedChunk


def _chunk_tokens(chunks: list[RetrievedChunk]) -> int:
    return sum(max(20, int(len(c.text.split()) * 1.4)) for c in chunks)


def _synthesize_from_chunks(
    executive_llm: LLMClient,
    question: str,
    chunks: list[RetrievedChunk],
    preferred_entities: list[str] | None = None,
) -> tuple[str, bool, list[Citation], int]:
    """Synthesize an answer from retrieved passages using either live LLM or deterministic extractor."""
    if not chunks:
        return "ABSTAIN", True, [], 16

    if not isinstance(executive_llm, OfflineExecutiveClient):
        ent_set_live = {e.lower() for e in (preferred_entities or [])}
        ordered_chunks = sorted(
            chunks,
            key=lambda c: (
                sum(1 for e in c.entities if e.lower() in ent_set_live),
                c.timestamp,
                c.score,
            ),
            reverse=True,
        )[:10]
        context = "\n".join(f"[{c.doc_id} | t={c.timestamp}] {c.title}: {c.text}" for c in ordered_chunks)
        out = executive_llm.complete(
            (
                "Answer the user question using ONLY the provided passages. "
                "When multiple passages update a policy or bridge, prefer higher timestamp t. "
                "Reply with ONLY the concise exact value + unit (e.g. '2,500 req/min', '15 seconds', 'AES-256-GCM', '14 shards'). "
                "If the passages do not contain enough evidence to answer the specific entity chain, reply ABSTAIN."
            ),
            f"Passages:\n{context}\n\nQuestion: {question}",
        )
        ans = out.text.strip().strip(".").strip('"').strip("'")
        if not ans or ans.upper().startswith("ABSTAIN"):
            return "ABSTAIN", True, [], out.tokens_used
        # Match supporting citation containing the predicted answer if possible
        ans_low = ans.lower()
        cits: list[Citation] = []
        for c in ordered_chunks:
            if ans_low in c.text.lower():
                cits.append(Citation(doc_id=c.doc_id, title=c.title, timestamp=c.timestamp, span=c.text))
        if not cits:
            top = ordered_chunks[0]
            cits.append(Citation(doc_id=top.doc_id, title=top.title, timestamp=top.timestamp, span=top.text))
        return ans, False, cits, out.tokens_used

    # Deterministic offline reader: rank fact-bearing chunks by entity alignment with discovered chain,
    # then timestamp recency, then retrieval score (fairer than naive first-chunk selection).
    ent_set = {e.lower() for e in (preferred_entities or [])}
    q_low = question.lower()
    candidates: list[tuple[int, int, float, RetrievedChunk, str]] = []
    for c in chunks:
        val = OfflineExecutiveClient.extract_fact_value(c.text)
        if not val:
            continue
        ent_hits = sum(1 for e in c.entities if e.lower() in ent_set or e.lower() in q_low)
        candidates.append((ent_hits, c.timestamp, c.score, c, val))

    if not candidates:
        return "ABSTAIN", True, [], 24

    candidates.sort(key=lambda item: (item[0], item[2], item[1]), reverse=True)
    _, _, _, best_c, best_val = candidates[0]
    cit = Citation(doc_id=best_c.doc_id, title=best_c.title, timestamp=best_c.timestamp, span=best_c.text)
    return best_val, False, [cit], 32


class BM25RAGBaseline:
    """Single-hop pure BM25 lexical RAG baseline (Robertson & Walker, 1994)."""

    name = "BM25-RAG"

    def __init__(self, executive_llm: LLMClient, base_index: HybridDocumentIndex, top_k: int = 5) -> None:
        self.executive_llm = executive_llm
        self.base_index = base_index
        self.top_k = top_k

    def answer(self, question_id: str, question: str) -> AgentResult:
        t0 = time.perf_counter()
        chunks = self.base_index.search(question, top_k=self.top_k, bm25_weight=1.0, dense_weight=0.0)
        ans, abstained, cits, llm_toks = _synthesize_from_chunks(self.executive_llm, question, chunks)
        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer=ans,
            abstained=abstained,
            citations=cits,
            retrieval_hops=1,
            tokens_used=_chunk_tokens(chunks) + llm_toks,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


class HybridRAGBaseline:
    """Single-pass Hybrid BM25 + Dense TF-IDF cosine RAG baseline."""

    name = "Hybrid-RAG"

    def __init__(self, executive_llm: LLMClient, base_index: HybridDocumentIndex, top_k: int = 5) -> None:
        self.executive_llm = executive_llm
        self.base_index = base_index
        self.top_k = top_k

    def answer(self, question_id: str, question: str) -> AgentResult:
        t0 = time.perf_counter()
        chunks = self.base_index.search(question, top_k=self.top_k, bm25_weight=0.5, dense_weight=0.5)
        ans, abstained, cits, llm_toks = _synthesize_from_chunks(self.executive_llm, question, chunks)
        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer=ans,
            abstained=abstained,
            citations=cits,
            retrieval_hops=1,
            tokens_used=_chunk_tokens(chunks) + llm_toks,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


class HippoRAG2Baseline:
    """Graph-based Personalized PageRank (PPR) RAG baseline inspired by HippoRAG2 (Gutiérrez et al., 2025).

    Constructs a bipartite Entity-Passage graph over all non-superseded documents in I_base,
    seeds personalization probabilities from lexical/entity query matches, runs power-iteration
    Personalized PageRank to propagate multi-hop relevance across shared entities, and passes
    the top-k PPR passages to the Executive LLM.
    """

    name = "HippoRAG2"

    def __init__(
        self,
        executive_llm: LLMClient,
        base_index: HybridDocumentIndex,
        top_k: int = 6,
        damping: float = 0.85,
        ppr_iters: int = 15,
    ) -> None:
        self.executive_llm = executive_llm
        self.base_index = base_index
        self.top_k = top_k
        self.damping = damping
        self.ppr_iters = ppr_iters
        self._cached_ver: int = -1
        self._neighbors: dict[str, list[str]] = {}
        self._docs_by_node: dict[str, Any] = {}
        self._entity_surface_map: dict[str, str] = {}

    def _ensure_graph(self) -> None:
        ver = getattr(self.base_index, "_version_counter", -1)
        if ver == self._cached_ver and self._docs_by_node:
            return
        neighbors: dict[str, list[str]] = defaultdict(list)
        docs_by_node: dict[str, Any] = {}
        entity_surface_map: dict[str, str] = {}
        for d in self.base_index.all_documents():
            if d.superseded:
                continue
            d_node = f"doc:{d.doc_id}"
            docs_by_node[d_node] = d
            for ent in d.entities:
                # Only link proper-noun / codename entities in the KG (avoid generic attribute super-hubs)
                if not ent or not (ent[0].isupper() or any(ch.isdigit() for ch in ent)):
                    continue
                e_node = f"ent:{ent.lower()}"
                entity_surface_map[e_node] = ent
                neighbors[d_node].append(e_node)
                neighbors[e_node].append(d_node)
        self._neighbors = neighbors
        self._docs_by_node = docs_by_node
        self._entity_surface_map = entity_surface_map
        self._cached_ver = ver

    def answer(self, question_id: str, question: str) -> AgentResult:
        t0 = time.perf_counter()
        self._ensure_graph()
        docs_by_node = self._docs_by_node
        neighbors = self._neighbors
        entity_surface_map = self._entity_surface_map
        if not docs_by_node:
            return AgentResult(
                system_name=self.name,
                question_id=question_id,
                answer="ABSTAIN",
                abstained=True,
                citations=[],
                retrieval_hops=1,
                tokens_used=20,
            )

        # Seed personalization distribution from top seed search hits + entity mentions in query
        seed_hits = self.base_index.search(question, top_k=4)
        q_low = question.lower()
        q_toks = set(tokenize(question))

        personalization: dict[str, float] = defaultdict(float)
        for rank, hit in enumerate(seed_hits):
            personalization[f"doc:{hit.doc_id}"] += 1.0 / (rank + 1.0)
        for e_node, raw_ent in entity_surface_map.items():
            if raw_ent.lower() in q_low:
                personalization[e_node] += 3.0
            else:
                ent_toks = set(tokenize(raw_ent))
                overlap = len(ent_toks & q_toks)
                if overlap >= 2 or (overlap == 1 and len(ent_toks) == 1):
                    personalization[e_node] += 0.8 * overlap

        total_seed = sum(personalization.values())
        if total_seed <= 0.0:
            for d_node in docs_by_node:
                personalization[d_node] = 1.0 / len(docs_by_node)
        else:
            for k in list(personalization.keys()):
                personalization[k] /= total_seed

        # Power-iteration Personalized PageRank
        scores: dict[str, float] = dict(personalization)
        all_nodes = set(neighbors.keys()) | set(personalization.keys())
        for _ in range(self.ppr_iters):
            nxt: dict[str, float] = defaultdict(float)
            for node, p_val in personalization.items():
                nxt[node] += (1.0 - self.damping) * p_val
            for u in all_nodes:
                u_score = scores.get(u, 0.0)
                if u_score <= 0.0:
                    continue
                nbrs = neighbors.get(u, [])
                if nbrs:
                    share = self.damping * (u_score / len(nbrs))
                    for v in nbrs:
                        nxt[v] += share
                else:
                    nxt[u] += self.damping * u_score
            scores = nxt

        # Rank passage nodes and collect top activated entities
        ranked_docs = sorted(
            ((scores.get(d_node, 0.0), d) for d_node, d in docs_by_node.items()),
            key=lambda pair: (pair[0], pair[1].timestamp),
            reverse=True,
        )[: self.top_k]

        top_entities = [
            entity_surface_map[e_node]
            for e_node, _ in sorted(
                ((n, s) for n, s in scores.items() if n.startswith("ent:")),
                key=lambda item: item[1],
                reverse=True,
            )[:4]
        ]

        chunks = [
            RetrievedChunk(
                doc_id=d.doc_id,
                title=d.title,
                text=d.text,
                score=round(sc * 100.0, 4),
                timestamp=d.timestamp,
                from_hot_delta=False,
                superseded=d.superseded,
                entities=list(d.entities),
            )
            for sc, d in ranked_docs
            if sc > 0.0
        ]

        ans, abstained, cits, llm_toks = _synthesize_from_chunks(
            self.executive_llm, question, chunks, preferred_entities=top_entities
        )
        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer=ans,
            abstained=abstained,
            citations=cits,
            retrieval_hops=1,
            tokens_used=_chunk_tokens(chunks) + llm_toks,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


class AgenticRAGBaseline:
    """Iterative blind multi-hop Agentic RAG (no parametric Memory Model)."""

    name = "Agentic-RAG"

    def __init__(
        self,
        executive_llm: LLMClient,
        base_index: HybridDocumentIndex,
        max_turns: int = 3,
        top_k: int = 5,
    ) -> None:
        self.executive_llm = executive_llm
        self.base_index = base_index
        self.max_turns = max_turns
        self.top_k = top_k

    def answer(self, question_id: str, question: str) -> AgentResult:
        t0 = time.perf_counter()
        query = question
        discovered_entities: list[str] = []
        latest_bridge_entities: list[str] = []
        collected: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        tokens = 0
        hops = 0
        trace: list[dict[str, Any]] = []

        for turn in range(self.max_turns):
            hops += 1
            chunks = self.base_index.search(query, top_k=self.top_k)
            tokens += _chunk_tokens(chunks) + 45
            trace.append({"turn": turn + 1, "query": query, "hits": [c.doc_id for c in chunks]})

            new_ents: list[str] = []
            for c in chunks:
                if c.doc_id not in seen_ids:
                    collected.append(c)
                    seen_ids.add(c.doc_id)
                for e in c.entities:
                    if e not in discovered_entities:
                        discovered_entities.append(e)
                        new_ents.append(e)

            if new_ents:
                latest_bridge_entities = new_ents[:3]
                if not isinstance(self.executive_llm, OfflineExecutiveClient) and turn < self.max_turns - 1:
                    snippets = "; ".join(f"{c.title}: {c.text}" for c in chunks[:3])
                    sub_out = self.executive_llm.complete(
                        "Write a concise 6-to-12 word search query to find the missing hop for the question.",
                        f"Question: {question}\nObserved snippets: {snippets}",
                    )
                    tokens += sub_out.tokens_used
                    query = sub_out.text.strip() or f"{' '.join(latest_bridge_entities)} {question}"
                else:
                    query = f"{' '.join(latest_bridge_entities)} {question}"
            else:
                break

        ans, abstained, cits, llm_toks = _synthesize_from_chunks(
            self.executive_llm,
            question,
            collected,
            preferred_entities=latest_bridge_entities or discovered_entities[-3:],
        )
        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer=ans,
            abstained=abstained,
            citations=cits,
            retrieval_hops=hops,
            tokens_used=tokens + llm_toks,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            trace=trace,
        )


class AgenticRAGHyDEBaseline(AgenticRAGBaseline):
    """Agentic RAG + Hypothetical Document Embeddings (HyDE; Gao et al., 2023) expansion.

    Tests Reviewer Question #1: generic pretrained HyDE cannot guess private
    corpus entity bridges (e.g., PayBridge v1 -> Project Orion) and adds extra
    generation tokens.
    """

    name = "Agentic-RAG+HyDE"

    def answer(self, question_id: str, question: str) -> AgentResult:
        extra_toks = 64
        if not isinstance(self.executive_llm, OfflineExecutiveClient):
            hyde_out = self.executive_llm.complete(
                "Write a 1-sentence hypothetical enterprise documentation snippet that might answer this question.",
                question,
            )
            hypothetical = f"{question} {hyde_out.text}"
            extra_toks = hyde_out.tokens_used
        else:
            hypothetical = f"{question} internal service policy specification rate limit SLA retention"
        res = super().answer(question_id, hypothetical)
        res.system_name = self.name
        res.tokens_used += extra_toks
        return res


class PureMeMoBaseline:
    """Pure MeMo (Memory as a Model; Quek et al., 2026) without RAG verification or citations."""

    name = "Pure-MeMo"

    def __init__(self, memory_model: ParametricMemoryModel, executive_llm: LLMClient | None = None) -> None:
        self.memory_model = memory_model
        self.executive_llm = executive_llm

    def answer(self, question_id: str, question: str) -> AgentResult:
        t0 = time.perf_counter()
        resp1 = self.memory_model.query(question)
        tokens = resp1.tokens_used
        mem_queries = 1

        final_resp = resp1
        if resp1.entities:
            resp2 = self.memory_model.query(
                f"What is the exact value for {resp1.entities[-1]} regarding: {question}",
                hint_entities=resp1.entities,
            )
            tokens += resp2.tokens_used
            mem_queries += 1
            if resp2.confidence >= resp1.confidence and resp2.answer:
                final_resp = resp2

        raw_ans = final_resp.answer.strip()
        if raw_ans and self.executive_llm is not None and not isinstance(self.executive_llm, OfflineExecutiveClient):
            out = self.executive_llm.complete(
                "Synthesize ONLY the concise exact fact value from the Memory Model response below.",
                f"Question: {question}\nMemory Model response: {raw_ans} (entities: {', '.join(final_resp.entities)})",
            )
            tokens += out.tokens_used
            raw_ans = out.text.strip().strip(".").strip('"').strip("'")

        abstained = not bool(raw_ans) or raw_ans.upper().startswith("ABSTAIN")
        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer=raw_ans if not abstained else "ABSTAIN",
            abstained=abstained,
            citations=[],  # Pure MeMo has no verifiable source provenance
            retrieval_hops=0,
            memory_queries=mem_queries,
            tokens_used=tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
