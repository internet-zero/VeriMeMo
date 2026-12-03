"""Unit tests for the 6-case Conflict Resolution & Trust Policy."""

from __future__ import annotations

import unittest

from rtv.agent.conflict import resolve_conflict
from rtv.types import ConflictCase, MemoryResponse, RetrievedChunk, Tombstone


class TestConflictPolicy(unittest.TestCase):
    def test_agreement(self) -> None:
        mem = MemoryResponse(query="q", answer="1,000 req/min", entities=["Project Orion"], confidence=0.9)
        base = [
            RetrievedChunk(
                doc_id="pol-101",
                title="Policy",
                text="Project Orion enforces a default API rate limit of 1,000 req/min.",
                score=5.0,
                timestamp=15,
                entities=["Project Orion"],
            )
        ]
        res = resolve_conflict(mem, [], base, [], memory_watermark=15)
        self.assertEqual(res.case, ConflictCase.AGREEMENT)
        self.assertEqual(res.final_claim, "1,000 req/min")
        self.assertFalse(res.abstain)
        self.assertEqual(len(res.citations), 1)

    def test_stale_memory_overridden_by_hot_delta(self) -> None:
        mem = MemoryResponse(query="q", answer="1,000 req/min", entities=["Project Orion"], confidence=0.9)
        hot = [
            RetrievedChunk(
                doc_id="pol-101-v2",
                title="Policy Update",
                text="Project Orion API rate limit increased from 1,000 req/min to 2,500 req/min.",
                score=6.0,
                timestamp=30,
                from_hot_delta=True,
                entities=["Project Orion"],
            )
        ]
        res = resolve_conflict(mem, hot, [], [], memory_watermark=15)
        self.assertEqual(res.case, ConflictCase.STALE_MEMORY)
        self.assertEqual(res.final_claim, "2,500 req/min")
        self.assertFalse(res.abstain)

    def test_deleted_fact_suppressed_by_tombstone(self) -> None:
        mem = MemoryResponse(query="q", answer="8 MB", entities=["Atlas-Legacy"], confidence=0.9)
        tombstones = [Tombstone(doc_id="cfg-901", deleted_at=50, entity_keys=["Atlas-Legacy"])]
        res = resolve_conflict(mem, [], [], tombstones, memory_watermark=15)
        self.assertEqual(res.case, ConflictCase.DELETED_FACT)
        self.assertTrue(res.abstain)
        self.assertIsNone(res.final_claim)

    def test_hallucinated_memory_overridden_by_verbatim_base(self) -> None:
        mem = MemoryResponse(query="q", answer="999 shards", entities=["CanaryGate"], confidence=0.85)
        base = [
            RetrievedChunk(
                doc_id="cfg-219",
                title="Runtime Limits",
                text="CanaryGate caps parallel region rollouts at a maximum concurrency of 4 shards.",
                score=4.5,
                timestamp=15,
                entities=["CanaryGate"],
            )
        ]
        res = resolve_conflict(mem, [], base, [], memory_watermark=15)
        self.assertEqual(res.case, ConflictCase.HALLUCINATED_MEMORY)
        self.assertEqual(res.final_claim, "4 shards")
        self.assertFalse(res.abstain)

    def test_retrieval_noise_miss_triggers_requery(self) -> None:
        mem = MemoryResponse(query="q", answer="4 shards", entities=["CanaryGate"], confidence=0.85)
        res = resolve_conflict(mem, [], [], [], memory_watermark=15, strict_verification=True)
        self.assertEqual(res.case, ConflictCase.RETRIEVAL_NOISE_MISS)
        self.assertTrue(res.trigger_requery)
        self.assertTrue(res.abstain)

    def test_unverifiable_claim_strict_vs_permissive(self) -> None:
        mem = MemoryResponse(query="q", answer="4 shards", entities=["CanaryGate"], confidence=0.4)
        strict_res = resolve_conflict(mem, [], [], [], memory_watermark=15, strict_verification=True)
        self.assertEqual(strict_res.case, ConflictCase.UNVERIFIABLE_CLAIM)
        self.assertTrue(strict_res.abstain)

        perm_res = resolve_conflict(mem, [], [], [], memory_watermark=15, strict_verification=False)
        self.assertEqual(perm_res.case, ConflictCase.UNVERIFIABLE_CLAIM)
        self.assertFalse(perm_res.abstain)
        self.assertEqual(perm_res.final_claim, "4 shards")


if __name__ == "__main__":
    unittest.main()
