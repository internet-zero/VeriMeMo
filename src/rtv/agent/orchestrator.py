"""4-Stage 'Remember, Then Verify' Executive Agent Orchestrator."""

from __future__ import annotations

import re
import time
from typing import Any

from rtv.agent.conflict import resolve_conflict
from rtv.llm.client import LLMClient, OfflineExecutiveClient
from rtv.memory_model.train_lora import ParametricMemoryModel
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.retrieval.hot_delta import HotDeltaStore
from rtv.types import AgentResult, Citation, ConflictCase, ConflictResolution, RetrievedChunk

_RELATIVE_SPLIT_RE = re.compile(
    r"\b(?:that|which|where|whose|who|launched by|built by|owned by|shipped by|acquired from|architected by|behind|flagged in)\b",
    re.I,
)
_POST_WATERMARK_CUE_RE = re.compile(
    r"\b(?:new|newly|recent|recently|latest|launched|post-watermark|updated)\b",
    re.I,
)


def decompose_atomic_subqueries(question: str, max_subqueries: int = 3) -> list[str]:
    """Decompose a multi-hop question into atomic clue-probing sub-questions {q'_1, ..., q'_J}.

    Mirrors MeMo Section 4.4 (Stage 1: Grounding): isolate outermost and innermost
    relational constraints so the Memory Model can surface intermediate bridge entities.
    """
    parts = [p.strip(" ?.,") for p in _RELATIVE_SPLIT_RE.split(question) if len(p.strip()) >= 8]
    subqueries: list[str] = [question]
    if len(parts) >= 2:
        # Innermost anchor clue (typically names the entry person, incident, or team)
        subqueries.append(f"Which entity or service is associated with {parts[-1]}?")
    if len(parts) >= 3:
        subqueries.append(f"Which downstream target is connected to {parts[-2]}?")
    return subqueries[:max_subqueries]


class RememberThenVerifyAgent:
    """Couples Parametric Memory Model (Remember) with Agentic RAG + Hot-Delta (Verify)."""

    name = "VeriMeMo"

    def __init__(
        self,
        executive_llm: LLMClient,
        memory_model: ParametricMemoryModel,
        base_index: HybridDocumentIndex,
        hot_delta: HotDeltaStore,
        memory_watermark: int,
        max_rag_turns: int = 3,
        top_k: int = 5,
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

        # Stage 1: Atomic Sub-Query Decomposition & Memory Grounding (Remember)
        subqueries = decompose_atomic_subqueries(question)
        grounding_resps = []
        candidate_entities: list[str] = []
        source_hints: list[str] = []

        for sq in subqueries:
            resp = self.memory_model.query(sq, hint_entities=candidate_entities or None)
            memory_queries += 1
            total_tokens += resp.tokens_used
            grounding_resps.append(resp)
            for ent in resp.entities:
                if ent not in candidate_entities:
                    candidate_entities.append(ent)
            for sh in resp.source_hints:
                if sh not in source_hints:
                    source_hints.append(sh)
            # Early stop decomposition if full multi-hop chain already surfaced with high confidence
            if resp.confidence >= 0.82 and len(candidate_entities) >= 2 and resp.answer:
                break

        mem_resp = max(grounding_resps, key=lambda r: (r.confidence, len(r.entities)))
        mem_resp.entities = list(candidate_entities)
        mem_resp.source_hints = list(source_hints)
        has_temporal_cue = bool(_POST_WATERMARK_CUE_RE.search(question))

        trace.append(
            {
                "stage": "1_memory_grounding",
                "subqueries": subqueries[: len(grounding_resps)],
                "entities": list(candidate_entities),
                "answer": mem_resp.answer,
                "confidence": round(mem_resp.confidence, 3),
                "post_watermark_cue": has_temporal_cue,
            }
        )

        # Stage 2: Memory Entity Identification & Hypothesis Refinement (Remember)
        if candidate_entities:
            terminal_entity = candidate_entities[-1]
            refined = self.memory_model.query(
                f"What is the exact value or specification for {terminal_entity} regarding: {question}",
                hint_entities=candidate_entities,
            )
            memory_queries += 1
            total_tokens += refined.tokens_used
            for e in refined.entities:
                if e not in candidate_entities:
                    candidate_entities.append(e)
            for sh in refined.source_hints:
                if sh not in source_hints:
                    source_hints.append(sh)
            if refined.confidence >= mem_resp.confidence and refined.answer:
                mem_resp = refined
            mem_resp.entities = list(candidate_entities)
            mem_resp.source_hints = list(source_hints)
            trace.append(
                {
                    "stage": "2_entity_identification",
                    "candidate_entities": list(candidate_entities),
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

        hot_chunks: list[RetrievedChunk] = []
        base_chunks: list[RetrievedChunk] = []

        if self.max_rag_turns <= 0:
            # Budget B_rag = 0 ablation: Tombstone check only, zero document retrieval hops
            if tombstones:
                resolution = ConflictResolution(
                    case=ConflictCase.DELETED_FACT,
                    final_claim=None,
                    abstain=True,
                    citations=[],
                    rationale="Tombstone matched at B_rag=0",
                )
            elif self.strict_verification:
                resolution = ConflictResolution(
                    case=ConflictCase.UNVERIFIABLE_CLAIM,
                    final_claim=None,
                    abstain=True,
                    citations=[],
                    rationale="Strict verification cannot verify without retrieval budget (B_rag=0)",
                )
            else:
                resolution = ConflictResolution(
                    case=ConflictCase.UNVERIFIABLE_CLAIM,
                    final_claim=mem_resp.answer or None,
                    abstain=not bool(mem_resp.answer),
                    citations=[],
                    rationale="Permissive unverified recall at B_rag=0",
                )
        else:
            # Construct targeted verification query steered by memory-surfaced entity chain E*
            if candidate_entities:
                verify_query = f"{' '.join(candidate_entities)} {question}"
            else:
                verify_query = question

            hot_chunks = self.hot_delta.search(verify_query, top_k=self.top_k)
            base_chunks = self.base_index.search(verify_query, top_k=self.top_k)
            retrieval_hops += 1
            total_tokens += self._chunk_token_cost(hot_chunks + base_chunks)

            # Post-watermark multi-hop bridge expansion in Hot-Delta or Base Index when M_phi has no recall
            if not candidate_entities and (hot_chunks or base_chunks) and retrieval_hops < self.max_rag_turns:
                seed_pool = hot_chunks if hot_chunks else base_chunks
                top_seed = seed_pool[0]
                if not OfflineExecutiveClient.extract_fact_value(top_seed.text) and top_seed.entities:
                    candidate_entities.extend(top_seed.entities)
                    mem_resp.entities = list(candidate_entities)
                    bridge_query = f"{' '.join(candidate_entities[-2:])} {question}"
                    extra_hot = self.hot_delta.search(bridge_query, top_k=self.top_k)
                    extra_base = self.base_index.search(bridge_query, top_k=self.top_k)
                    retrieval_hops += 1
                    total_tokens += self._chunk_token_cost(extra_hot + extra_base)
                    hot_seen = {c.doc_id for c in extra_hot}
                    base_seen = {c.doc_id for c in extra_base}
                    hot_chunks = extra_hot + [c for c in hot_chunks if c.doc_id not in hot_seen]
                    base_chunks = extra_base + [c for c in base_chunks if c.doc_id not in base_seen]
                    tombstones = self.hot_delta.match_tombstones(
                        entities=candidate_entities,
                        source_hints=mem_resp.source_hints,
                        query=bridge_query,
                    )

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

            # Bounded Agentic RAG fallback loop when bridge was edited, memory missed, or RAG missed
            seen_doc_ids = {c.doc_id for c in hot_chunks + base_chunks}
            while retrieval_hops < self.max_rag_turns and (
                resolution.trigger_requery
                or (mem_resp.confidence < 0.55 and resolution.abstain and resolution.case != ConflictCase.DELETED_FACT)
                or self._has_bridge_update(hot_chunks, candidate_entities)
            ):
                # Check if a Hot-Delta bridge document updated an intermediate entity link!
                bridge_ents = self._extract_updated_bridge_entities(hot_chunks, candidate_entities)
                discovered_ents = bridge_ents or [
                    e
                    for c in (hot_chunks + base_chunks)
                    for e in c.entities
                    if e not in candidate_entities
                ]
                if discovered_ents:
                    for e in discovered_ents[:2]:
                        if e not in candidate_entities:
                            candidate_entities.append(e)
                    followup_query = f"{' '.join(discovered_ents[:2])} {question}"
                elif candidate_entities:
                    followup_query = f"{candidate_entities[-1]} {question}"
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

                added_any = False
                for c in new_hot:
                    if c.doc_id not in seen_doc_ids:
                        hot_chunks.insert(0, c)
                        seen_doc_ids.add(c.doc_id)
                        added_any = True
                for c in new_base:
                    if c.doc_id not in seen_doc_ids:
                        base_chunks.append(c)
                        seen_doc_ids.add(c.doc_id)
                        added_any = True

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
                        "stage": f"3_verify_followup_{retrieval_hops - 1}",
                        "query": followup_query,
                        "resolution_case": resolution.case.value,
                    }
                )
                if (not resolution.trigger_requery and not resolution.abstain) or not added_any:
                    break

        # Stage 4: Conflict-Aware Synthesis with Strictly Retrieved Citations
        citations = list(resolution.citations)
        if not resolution.abstain and candidate_entities:
            cited_ids = {c.doc_id for c in citations}
            cand_lower = {e.lower() for e in candidate_entities}
            for chunk in hot_chunks + base_chunks:
                if chunk.superseded or chunk.doc_id in cited_ids:
                    continue
                overlap = sum(1 for e in chunk.entities if e.lower() in cand_lower)
                if overlap >= 2:
                    citations.append(
                        Citation(
                            doc_id=chunk.doc_id,
                            title=chunk.title,
                            timestamp=chunk.timestamp,
                            span=chunk.text,
                        )
                    )
                    cited_ids.add(chunk.doc_id)

        if resolution.abstain or not resolution.final_claim:
            final_answer = "ABSTAIN: Information unavailable or deleted."
            abstained = True
        else:
            if not isinstance(self.executive_llm, OfflineExecutiveClient):
                if citations:
                    evidence = "\n".join(f"[{c.doc_id} | t={c.timestamp}] {c.span}" for c in citations)
                    sys_msg = (
                        "You are the VeriMeMo Executive Agent. Answer with ONLY the concise exact "
                        "fact value + unit (e.g. '2,500 req/min', '15 seconds', 'AES-256-GCM', '14 shards') "
                        "grounded strictly in the verified evidence. If deleted or unsupported, reply ABSTAIN."
                    )
                else:
                    evidence = "(no contradicting document retrieved; permissive fallback to parametric memory)"
                    sys_msg = (
                        "Output ONLY the concise exact fact value + unit from the parametric recall hypothesis."
                    )
                out = self.executive_llm.complete(
                    sys_msg,
                    f"Question: {question}\nVerified resolution ({resolution.case.value}): {resolution.final_claim}\nEvidence:\n{evidence}",
                )
                total_tokens += out.tokens_used
                cleaned = out.text.strip().strip(".").strip('"').strip("'")
                if cleaned.upper().startswith("ABSTAIN"):
                    final_answer = "ABSTAIN"
                    abstained = True
                else:
                    final_answer = cleaned or resolution.final_claim
                    abstained = False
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

    def _has_bridge_update(self, hot_chunks: list[RetrievedChunk], candidate_entities: list[str]) -> bool:
        return bool(self._extract_updated_bridge_entities(hot_chunks, candidate_entities))

    def _extract_updated_bridge_entities(
        self,
        hot_chunks: list[RetrievedChunk],
        candidate_entities: list[str],
    ) -> list[str]:
        """Detect when a post-watermark Hot-Delta document redirects an intermediate bridge entity."""
        cand_lower = {e.lower() for e in candidate_entities}
        new_targets: list[str] = []
        for c in hot_chunks:
            if c.timestamp <= self.memory_watermark:
                continue
            if OfflineExecutiveClient.extract_fact_value(c.text) is not None:
                continue
            chunk_lower = {e.lower() for e in c.entities}
            if chunk_lower & cand_lower:
                for e in c.entities:
                    if e.lower() not in cand_lower and e not in new_targets:
                        new_targets.append(e)
        return new_targets

    @staticmethod
    def _chunk_token_cost(chunks: list[RetrievedChunk]) -> int:
        return sum(max(20, int(len(c.text.split()) * 1.4)) for c in chunks)
