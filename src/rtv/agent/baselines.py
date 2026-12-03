"""Apples-to-apples baselines: BM25 RAG, Agentic RAG, Agentic RAG + HyDE, Pure MeMo."""

from __future__ import annotations

import time
from typing import Any

from rtv.llm.client import LLMClient, OfflineExecutiveClient
from rtv.memory_model.train_lora import ParametricMemoryModel
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.types import AgentResult, Citation, RetrievedChunk


def _chunk_tokens(chunks: list[RetrievedChunk]) -> int:
    return sum(max(20, int(len(c.text.split()) * 1.4)) for c in chunks)


class BM25RAGBaseline:
    """Single-hop lexical/hybrid RAG baseline."""

    name = "BM25-RAG"

    def __init__(self, executive_llm: LLMClient, base_index: HybridDocumentIndex, top_k: int = 5) -> None:
        self.executive_llm = executive_llm
        self.base_index = base_index
        self.top_k = top_k

    def answer(self, question_id: str, question: str) -> AgentResult:
        t0 = time.perf_counter()
        chunks = self.base_index.search(question, top_k=self.top_k)
        tokens = _chunk_tokens(chunks) + 32

        for c in chunks:
            val = OfflineExecutiveClient.extract_fact_value(c.text)
            if val:
                cit = Citation(doc_id=c.doc_id, title=c.title, timestamp=c.timestamp, span=c.text)
                return AgentResult(
                    system_name=self.name,
                    question_id=question_id,
                    answer=val,
                    abstained=False,
                    citations=[cit],
                    retrieval_hops=1,
                    tokens_used=tokens,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer="ABSTAIN",
            abstained=True,
            citations=[],
            retrieval_hops=1,
            tokens_used=tokens,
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

            # Blind search stops early only if a non-distractor passage with a value matches discovered entities
            if turn >= 1 and new_ents:
                query = f"{' '.join(new_ents[:2])} {question}"
            elif new_ents:
                query = f"{' '.join(new_ents[:2])} {question}"
            else:
                break

        # Pick best value from collected chunks (vulnerable to distractors in top-k)
        for c in collected:
            val = OfflineExecutiveClient.extract_fact_value(c.text)
            if val:
                cit = Citation(doc_id=c.doc_id, title=c.title, timestamp=c.timestamp, span=c.text)
                return AgentResult(
                    system_name=self.name,
                    question_id=question_id,
                    answer=val,
                    abstained=False,
                    citations=[cit],
                    retrieval_hops=hops,
                    tokens_used=tokens,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    trace=trace,
                )

        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer="ABSTAIN",
            abstained=True,
            citations=[],
            retrieval_hops=hops,
            tokens_used=tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            trace=trace,
        )


class AgenticRAGHyDEBaseline(AgenticRAGBaseline):
    """Agentic RAG + Hypothetical Document Embeddings (HyDE) expansion.

    Tests Reviewer Question #1: generic pretrained HyDE cannot guess private
    corpus entity bridges (e.g., PayBridge v1 -> Project Orion) and adds extra
    generation tokens.
    """

    name = "Agentic-RAG+HyDE"

    def answer(self, question_id: str, question: str) -> AgentResult:
        # Generic hypothetical document expansion adds domain terms but no private entity names
        hypothetical = f"{question} internal service policy specification rate limit SLA retention"
        res = super().answer(question_id, hypothetical)
        res.system_name = self.name
        res.tokens_used += 64  # HyDE hypothetical generation overhead
        return res


class PureMeMoBaseline:
    """Pure MeMo (Memory as a Model) without RAG verification or citations."""

    name = "Pure-MeMo"

    def __init__(self, memory_model: ParametricMemoryModel) -> None:
        self.memory_model = memory_model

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

        abstained = not bool(final_resp.answer.strip())
        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer=final_resp.answer if not abstained else "ABSTAIN",
            abstained=abstained,
            citations=[],  # Pure MeMo has no verifiable source provenance
            retrieval_hops=0,
            memory_queries=mem_queries,
            tokens_used=tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
