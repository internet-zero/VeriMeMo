"""Formal 6-case Conflict Resolution & Trust Policy (Section 5)."""

from __future__ import annotations

from rtv.llm.client import OfflineExecutiveClient
from rtv.types import (
    Citation,
    ConflictCase,
    ConflictResolution,
    MemoryResponse,
    RetrievedChunk,
    Tombstone,
)


def _norm(text: str) -> str:
    return " ".join(text.lower().strip().split())


def resolve_conflict(
    memory_resp: MemoryResponse,
    hot_chunks: list[RetrievedChunk],
    base_chunks: list[RetrievedChunk],
    tombstones: list[Tombstone],
    memory_watermark: int,
    strict_verification: bool = True,
) -> ConflictResolution:
    """Resolve disagreements between Parametric Memory (M_phi) and Retrieved Evidence (R).

    Priority order:
    1. Deleted Fact (Tombstone present) -> Suppress & abstain.
    2. Stale Memory (Hot-delta / newer doc t > T_mem contradicts M_phi) -> Override with newer fact.
    3. Agreement (Retrieved passage confirms M_phi) -> Accept with citation.
    4. Hallucinated Memory (Retrieved source passage explicitly states different value) -> Override with verbatim text.
    5. Retrieval Noise / Miss (M_phi has strong support but top chunks lack entity overlap) -> Signal re-query.
    6. Unverifiable Claim (No supporting passage) -> Abstain in strict mode, hedge in permissive mode.
    """
    mem_claim = memory_resp.answer.strip()

    # Case 3: Deleted Fact (Tombstones suppress stale parametric recall immediately)
    if tombstones:
        return ConflictResolution(
            case=ConflictCase.DELETED_FACT,
            final_claim=None,
            abstain=True,
            citations=[],
            rationale=f"Suppressed by tombstone(s): {[t.doc_id for t in tombstones]}",
        )

    # Filter chunks that actually carry an extractable fact value and align with target entities
    mem_entities_lower = {e.lower() for e in memory_resp.entities}

    def _chunk_fact(chunk: RetrievedChunk) -> tuple[str | None, bool]:
        val = OfflineExecutiveClient.extract_fact_value(chunk.text)
        chunk_ents = {e.lower() for e in chunk.entities}
        ent_match = bool(mem_entities_lower & chunk_ents) if mem_entities_lower else True
        return val, ent_match

    # Case 2: Stale Memory — Hot-delta or newer document (t > T_mem)
    for chunk in hot_chunks:
        val, ent_match = _chunk_fact(chunk)
        if val and ent_match and chunk.timestamp > memory_watermark:
            cit = Citation(doc_id=chunk.doc_id, title=chunk.title, timestamp=chunk.timestamp, span=chunk.text)
            if not mem_claim or _norm(val) != _norm(mem_claim):
                return ConflictResolution(
                    case=ConflictCase.STALE_MEMORY,
                    final_claim=val,
                    abstain=False,
                    citations=[cit],
                    rationale=f"Recency override (t={chunk.timestamp} > T_mem={memory_watermark}) from {chunk.doc_id}",
                )
            return ConflictResolution(
                case=ConflictCase.AGREEMENT,
                final_claim=val,
                abstain=False,
                citations=[cit],
                rationale=f"Confirmed by hot-delta {chunk.doc_id}",
            )

    # Check full document index (I_base)
    aligned_base: list[tuple[RetrievedChunk, str]] = []
    for chunk in base_chunks:
        val, ent_match = _chunk_fact(chunk)
        if val and ent_match:
            aligned_base.append((chunk, val))

    if aligned_base:
        # Prefer newest non-superseded chunk
        aligned_base.sort(key=lambda pair: (pair[0].timestamp, pair[0].score), reverse=True)
        best_chunk, best_val = aligned_base[0]
        cit = Citation(
            doc_id=best_chunk.doc_id,
            title=best_chunk.title,
            timestamp=best_chunk.timestamp,
            span=best_chunk.text,
        )
        # Case 1: Agreement
        if mem_claim and _norm(best_val) == _norm(mem_claim):
            return ConflictResolution(
                case=ConflictCase.AGREEMENT,
                final_claim=best_val,
                abstain=False,
                citations=[cit],
                rationale=f"Memory claim verified by {best_chunk.doc_id}",
            )
        # Case 2 (via base index newer doc) or Case 4 (Hallucinated Memory)
        if best_chunk.timestamp > memory_watermark:
            return ConflictResolution(
                case=ConflictCase.STALE_MEMORY,
                final_claim=best_val,
                abstain=False,
                citations=[cit],
                rationale=f"Newer base passage {best_chunk.doc_id} overrides stale memory",
            )
        return ConflictResolution(
            case=ConflictCase.HALLUCINATED_MEMORY,
            final_claim=best_val,
            abstain=False,
            citations=[cit],
            rationale=f"Verbatim evidence in {best_chunk.doc_id} overrides parametric claim '{mem_claim}'",
        )

    # Case 5: Retrieval Noise / Miss — memory has strong cross-doc support but RAG missed
    if mem_claim and memory_resp.confidence >= 0.65 and not aligned_base:
        return ConflictResolution(
            case=ConflictCase.RETRIEVAL_NOISE_MISS,
            final_claim=None if strict_verification else mem_claim,
            abstain=strict_verification,
            citations=[],
            rationale="Initial retrieval missed entity-aligned evidence; trigger targeted re-query",
            trigger_requery=True,
        )

    # Case 6: Unverifiable Claim
    if strict_verification:
        return ConflictResolution(
            case=ConflictCase.UNVERIFIABLE_CLAIM,
            final_claim=None,
            abstain=True,
            citations=[],
            rationale="No supporting passage found under strict verification policy",
        )
    return ConflictResolution(
        case=ConflictCase.UNVERIFIABLE_CLAIM,
        final_claim=mem_claim or None,
        abstain=not bool(mem_claim),
        citations=[],
        rationale="Permissive fallback to unverified parametric claim",
    )
