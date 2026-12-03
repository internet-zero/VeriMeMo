"""Integration tests for Wake-phase mutations and Sleep-phase LoRA shard consolidation."""

from __future__ import annotations

import unittest

from rtv.data.dynamic_mutator import build_synthetic_dynamic_benchmark
from rtv.data.loaders import load_synthetic_multihop
from rtv.memory_model.reflect_gen import ReflectionGenerator
from rtv.memory_model.shard_manager import ShardManager
from rtv.memory_model.train_lora import InMemoryParametricModel
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.retrieval.hot_delta import HotDeltaStore


class TestSleepWakeLifecycle(unittest.TestCase):
    def test_sleep_consolidation_updates_edits_and_unlearns_deletions(self) -> None:
        split = load_synthetic_multihop(distractor_multiplier=1)
        dyn = build_synthetic_dynamic_benchmark(split.documents + split.distractors, split.questions)

        base_index = HybridDocumentIndex()
        base_index.add_documents(dyn.t0_documents)

        mem_model = InMemoryParametricModel()
        shard_mgr = ShardManager(mem_model, ReflectionGenerator())
        shard_mgr.build_initial_shard(dyn.t0_documents, watermark=dyn.t0_watermark)

        # Before sleep: Memory Model recalls stale t0 value (1,000 req/min) and deleted Atlas-Legacy (8 MB)
        self.assertEqual(mem_model.query("What is Project Orion's API rate limit?").answer, "1,000 req/min")
        self.assertEqual(mem_model.query("What is Atlas-Legacy payload size?").answer, "8 MB")

        # Wake phase: apply t1 + t2 mutations to I_base and I_hot
        hot_delta = HotDeltaStore(enabled=True, enable_tombstones=True)
        for mut in dyn.t1_mutations + dyn.t2_mutations:
            hot_delta.apply_mutation(mut, base_index)

        self.assertEqual(len(hot_delta.list_tombstones()), 10)

        # Sleep phase: consolidate delta shards & retire shards with deleted docs
        report = shard_mgr.run_sleep_consolidation(hot_delta, base_index.all_documents())
        self.assertIsNotNone(report.new_shard_id)
        self.assertEqual(len(report.retired_shard_ids), 1)
        self.assertEqual(report.tombstones_cleared, 10)
        self.assertEqual(report.new_watermark, 50)
        self.assertEqual(len(hot_delta.list_documents()), 0)
        self.assertEqual(len(hot_delta.list_tombstones()), 0)

        # After sleep: Memory Model itself recalls the updated 2,500 req/min AND no longer recalls deleted 8 MB
        self.assertEqual(mem_model.query("What is Project Orion's API rate limit?").answer, "2,500 req/min")
        self.assertNotIn("8 MB", mem_model.query("What is Atlas-Legacy payload size?").answer)


if __name__ == "__main__":
    unittest.main()
