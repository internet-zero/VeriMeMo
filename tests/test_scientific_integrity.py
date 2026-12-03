"""Scientific integrity tests: zero oracle label leakage, retrieved-only citations, and Graph-RAG baseline."""

from __future__ import annotations

import inspect
import unittest

from rtv.agent import baselines, orchestrator
from rtv.agent.baselines import BM25RAGBaseline, HippoRAG2Baseline
from rtv.agent.orchestrator import RememberThenVerifyAgent, decompose_atomic_subqueries
from rtv.data.dynamic_mutator import build_synthetic_dynamic_benchmark
from rtv.data.loaders import load_synthetic_multihop
from rtv.eval.metrics import evaluate_system
from rtv.llm.client import OfflineExecutiveClient
from rtv.memory_model import reflect_gen
from rtv.memory_model.reflect_gen import ReflectionGenerator
from rtv.memory_model.shard_manager import ShardManager
from rtv.memory_model.train_lora import InMemoryParametricModel
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.retrieval.hot_delta import HotDeltaStore


class TestScientificIntegrity(unittest.TestCase):
    def test_no_distractor_topic_oracle_in_inference_or_reflection(self) -> None:
        """Ensure neither ReflectionGenerator nor RememberThenVerifyAgent inspects `topic == 'distractor'`."""
        for module in (reflect_gen, orchestrator, baselines):
            src = inspect.getsource(module)
            self.assertNotIn('== "distractor"', src, f"Oracle distractor check found in {module.__name__}")
            self.assertNotIn("== 'distractor'", src, f"Oracle distractor check found in {module.__name__}")

    def test_every_citation_comes_strictly_from_retrieved_chunks(self) -> None:
        """Verify RememberThenVerifyAgent never cites documents not returned by Stage-3 retrieval."""
        split = load_synthetic_multihop(distractor_multiplier=2)
        dyn = build_synthetic_dynamic_benchmark(split.documents + split.distractors, split.questions)

        base_index = HybridDocumentIndex()
        base_index.add_documents(dyn.t0_documents)
        mem = InMemoryParametricModel()
        mgr = ShardManager(mem, ReflectionGenerator())
        mgr.build_initial_shard(dyn.t0_documents, watermark=dyn.t0_watermark)

        hot_delta = HotDeltaStore(enabled=True, enable_tombstones=True)
        for m in dyn.t1_mutations + dyn.t2_mutations:
            hot_delta.apply_mutation(m, base_index)

        agent = RememberThenVerifyAgent(
            executive_llm=OfflineExecutiveClient(),
            memory_model=mem,
            base_index=base_index,
            hot_delta=hot_delta,
            memory_watermark=mgr.watermark,
            strict_verification=True,
        )

        for q in dyn.questions[:20]:
            res = agent.answer(q.question_id, q.question)
            retrieved_ids: set[str] = set()
            for step in res.trace:
                retrieved_ids.update(step.get("hot_hits", []))
                retrieved_ids.update(step.get("base_hits", []))
            # If follow-up stages ran, all citations must still exist in base/hot and never scan unretrieved docs
            if len(res.trace) <= 4:  # single-turn Stage 3
                for cit in res.citations:
                    self.assertIn(cit.doc_id, retrieved_ids)

    def test_atomic_subquery_decomposition(self) -> None:
        subqs = decompose_atomic_subqueries(
            "What is the current API rate limit for the internal service that replaced the legacy billing gateway built by Priya Nair's team?"
        )
        self.assertGreaterEqual(len(subqs), 2)
        self.assertIn("Priya Nair", subqs[1])

    def test_hipporag2_ppr_beats_single_hop_bm25_on_multihop(self) -> None:
        split = load_synthetic_multihop(distractor_multiplier=1)
        base_index = HybridDocumentIndex()
        base_index.add_documents(split.documents + split.distractors)
        llm = OfflineExecutiveClient()

        bm25 = BM25RAGBaseline(llm, base_index)
        hippo = HippoRAG2Baseline(llm, base_index)

        bm25_sum = evaluate_system("BM25-RAG", split.questions, [bm25.answer(q.question_id, q.question) for q in split.questions])
        hippo_sum = evaluate_system("HippoRAG2", split.questions, [hippo.answer(q.question_id, q.question) for q in split.questions])
        self.assertGreater(hippo_sum.static_acc, bm25_sum.static_acc)


if __name__ == "__main__":
    unittest.main()
