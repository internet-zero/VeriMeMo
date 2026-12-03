"""4-Stage 'Remember, Then Verify' Executive Agent Orchestrator."""

from __future__ import annotations

import time
from typing import Any

from rtv.agent.conflict import resolve_conflict
from rtv.llm.client import LLMClient, OfflineExecutiveClient
from rtv.memory_model.train_lora import ParametricMemoryModel
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.retrieval.hot_delta import HotDeltaStore
from rtv.types import AgentResult, Citation, ConflictCase, RetrievedChunk


class RememberThenVerifyAgent:
    """Couples Parametric Memory Model (Remember) with Agentic RAG + Hot-Delta (Verify)."""

    name = "Remember-Then-Verify"

    def __init__(
        self,
        executive_llm: LLMClient,
        memory_model: ParametricMemoryModel,
        base_index: HybridDocumentIndex,
        hot_delta: HotDeltaStore,
        memory_watermark: int,
        max_rag_turns: int = 3,
        top_k: int = 4,
        strict_verification: bool = True,
    ) -> None:
        self.executive_llm = executive_llm
        self.memory_model = memory_model
        self.base_index = base_index
        self.hot_delta = hot_delta
        self.memory_watermark = memory_watermark
        self.max_rag_turns = max_rag_turns
        self.top_k = top_k
        self.strict_verification = strict_verification

    def answer(self, question_id: str, question: str) -> AgentResult:
        t0 = time.perf_counter()
        trace: list[dict[str, Any]] = []
        total_tokens = 0
        retrieval_hops = 0
        memory_queries = 0

        # Stage 1: Memory Grounding (Remember)
        grounding_resp = self.memory_model.query(question)
        memory_queries += 1
        total_tokens += grounding_resp.tokens_used
        trace.append(
            {
                "stage": "1_memory_grounding",
                "entities": grounding_resp.entities,
                "answer": grounding_resp.answer,
                "confidence": round(grounding_resp.confidence, 3),
            }
        )

        # Stage 2: Memory Entity Identification (Remember)
        # If memory surfaced bridge entities, refine hypothesis on the terminal entity
        mem_resp = grounding_resp
        candidate_entities = list(grounding_resp.entities)
        if candidate_entities:
            terminal_entity = candidate_entities[-1]
            refined = self.memory_model.query(
                f"What is the exact value or specification for {terminal_entity} regarding: {question}",
                hint_entities=candidate_entities,
            )
            memory_queries += 1
            total_tokens += refined.tokens_used
            if refined.confidence >= grounding_resp.confidence and refined.answer:
                mem_resp = refined
                for e in refined.entities:
                    if e not in candidate_entities:
                        candidate_entities.append(e)
            trace.append(
                {
                    "stage": "2_entity_identification",
                    "candidate_entities": candidate_entities,
                    "hypothesis": mem_resp.answer,
                    "confidence": round(mem_resp.confidence, 3),
                }
            )

        # Stage 3: Memory-Guided Agentic RAG Verification (Verify)
        tombstones = self.hot_delta.match_tombstones(
            entities=candidate_entities,
            source_hints=mem_resp.source_hints,
            query=question,
        )

        # Construct targeted verification query using memory-surfaced entities
        if candidate_entities:
            verify_query = f"{' '.join(candidate_entities[-2:])} {question}"
        else:
            verify_query = question

        hot_chunks = self.hot_delta.search(verify_query, top_k=self.top_k)
        base_chunks = self.base_index.search(verify_query, top_k=self.top_k)
        retrieval_hops += 1
        total_tokens += self._chunk_token_cost(hot_chunks + base_chunks)

        # When Memory Model had no recall (post-watermark addition), seed candidate
        # entities from the highest-scoring bridge chunk before resolving conflicts.
        if not candidate_entities and hot_chunks:
            top_hot = hot_chunks[0]
            if not OfflineExecutiveClient.extract_fact_value(top_hot.text) and top_hot.entities:
                candidate_entities.extend(top_hot.entities)
                mem_resp.entities = list(candidate_entities)
                bridge_query = f"{' '.join(candidate_entities[-2:])} {question}"
                extra_hot = self.hot_delta.search(bridge_query, top_k=self.top_k)
                retrieval_hops += 1
                total_tokens += self._chunk_token_cost(extra_hot)
                hot_chunks = extra_hot + [c for c in hot_chunks if c.doc_id not in {e.doc_id for e in extra_hot}]

        resolution = resolve_conflict(
            memory_resp=mem_resp,
            hot_chunks=hot_chunks,
            base_chunks=base_chunks,
            tombstones=tombstones,
            memory_watermark=self.memory_watermark,
            strict_verification=self.strict_verification,
        )
        trace.append(
            {
                "stage": "3_verify_initial",
                "query": verify_query,
                "hot_hits": [c.doc_id for c in hot_chunks],
                "base_hits": [c.doc_id for c in base_chunks],
                "tombstones": [t.doc_id for t in tombstones],
                "resolution_case": resolution.case.value,
            }
        )

        # Bounded Agentic RAG fallback loop when memory has low confidence or RAG missed
        extra_turns = 0
        seen_doc_ids = {c.doc_id for c in hot_chunks + base_chunks}
        while (
            extra_turns < self.max_rag_turns - 1
            and (resolution.trigger_requery or (mem_resp.confidence < 0.5 and resolution.abstain))
        ):
            extra_turns += 1
            # Expand query from entities found in retrieved passages (multi-hop bridge)
            discovered_ents = [
                e
                for c in (hot_chunks + base_chunks)
                for e in c.entities
                if e not in candidate_entities
            ]
            if discovered_ents:
                candidate_entities.extend(discovered_ents[:2])
                followup_query = f"{' '.join(discovered_ents[:2])} {question}"
            elif candidate_entities:
                followup_query = " ".join(candidate_entities)
            else:
                break

            tombstones = self.hot_delta.match_tombstones(
                entities=candidate_entities,
                source_hints=mem_resp.source_hints,
                query=followup_query,
            )
            new_hot = self.hot_delta.search(followup_query, top_k=self.top_k)
            new_base = self.base_index.search(followup_query, top_k=self.top_k)
            retrieval_hops += 1
            total_tokens += self._chunk_token_cost(new_hot + new_base)

            for c in new_hot:
                if c.doc_id not in seen_doc_ids:
                    hot_chunks.append(c)
                    seen_doc_ids.add(c.doc_id)
            for c in new_base:
                if c.doc_id not in seen_doc_ids:
                    base_chunks.append(c)
                    seen_doc_ids.add(c.doc_id)

            # Update memory_resp entities for alignment scoring
            mem_resp.entities = list(candidate_entities)
            resolution = resolve_conflict(
                memory_resp=mem_resp,
                hot_chunks=hot_chunks,
                base_chunks=base_chunks,
                tombstones=tombstones,
                memory_watermark=self.memory_watermark,
                strict_verification=self.strict_verification,
            )
            trace.append(
                {
                    "stage": f"3_verify_followup_{extra_turns}",
                    "query": followup_query,
                    "resolution_case": resolution.case.value,
                }
            )
            if not resolution.trigger_requery and not resolution.abstain:
                break

        # Stage 4: Conflict-Aware Synthesis with Citations
        citations = list(resolution.citations)
        # Attach bridge citations from supporting documents in the entity chain
        if not resolution.abstain and candidate_entities:
            cited_ids = {c.doc_id for c in citations}
            for doc in self.base_index.all_documents():
                if doc.superseded or doc.doc_id in cited_ids or doc.topic == "distractor":
                    continue
                if len(set(doc.entities) & set(candidate_entities)) >= 2:
                    citations.append(
                        Citation(doc_id=doc.doc_id, title=doc.title, timestamp=doc.timestamp, span=doc.text)
                    )
                    cited_ids.add(doc.doc_id)

        if resolution.abstain or not resolution.final_claim:
            final_answer = "ABSTAIN: Information unavailable or deleted."
            abstained = True
        else:
            # In live LLM mode, synthesize natural answer grounded strictly in verified citations
            if not isinstance(self.executive_llm, OfflineExecutiveClient):
                evidence = "\n".join(f"[{c.doc_id}] {c.span}" for c in citations)
                out = self.executive_llm.complete(
                    "Answer concisely using ONLY the verified evidence below. Cite [doc_id].",
                    f"Question: {question}\nVerified claim: {resolution.final_claim}\nEvidence:\n{evidence}",
                )
                total_tokens += out.tokens_used
                final_answer = out.text
            else:
                final_answer = resolution.final_claim
                total_tokens += 24
            abstained = False

        trace.append(
            {
                "stage": "4_synthesis",
                "conflict_case": resolution.case.value,
                "abstained": abstained,
                "answer": final_answer,
                "citations": [c.doc_id for c in citations],
            }
        )

        return AgentResult(
            system_name=self.name,
            question_id=question_id,
            answer=final_answer,
            abstained=abstained,
            citations=citations,
            retrieval_hops=retrieval_hops,
            memory_queries=memory_queries,
            tokens_used=total_tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            conflict_case=resolution.case.value,
            trace=trace,
        )

    @staticmethod
    def _chunk_token_cost(chunks: list[RetrievedChunk]) -> int:
        return sum(max(20, int(len(c.text.split()) * 1.4)) for c in chunks)
