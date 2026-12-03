"""Modular LoRA Shard Manager & Sleep-Phase Consolidation Controller."""

from __future__ import annotations

from dataclasses import dataclass

from rtv.memory_model.reflect_gen import ReflectionGenerator
from rtv.memory_model.train_lora import InMemoryParametricModel, LoRAShard
from rtv.retrieval.hot_delta import HotDeltaStore
from rtv.types import Document


@dataclass
class ConsolidationReport:
    new_shard_id: str | None
    retired_shard_ids: list[str]
    new_watermark: int
    reflections_added: int
    tombstones_cleared: int


class ShardManager:
    """Manages time-window LoRA shards, watermark T_mem, and Sleep-phase consolidation."""

    def __init__(
        self,
        memory_model: InMemoryParametricModel,
        reflection_gen: ReflectionGenerator,
        initial_watermark: int = 0,
    ) -> None:
        self.memory_model = memory_model
        self.reflection_gen = reflection_gen
        self.watermark = initial_watermark
        self._shard_counter = 0

    def build_initial_shard(self, documents: list[Document], watermark: int) -> LoRAShard:
        reflections = self.reflection_gen.synthesize(documents)
        shard = LoRAShard(
            shard_id=f"shard-{self._shard_counter:03d}-t{watermark}",
            watermark=watermark,
            reflections=reflections,
            source_doc_ids={d.doc_id for d in documents},
        )
        self._shard_counter += 1
        self.memory_model.attach_shard(shard)
        self.watermark = max(self.watermark, watermark)
        return shard

    def run_sleep_consolidation(
        self,
        hot_delta: HotDeltaStore,
        all_live_docs: list[Document],
    ) -> ConsolidationReport:
        """Offline Sleep Phase:
        1. Synthesize reflections for delta documents (+ connected existing docs).
        2. Attach a new time-window LoRA shard.
        3. For any deleted doc_ids in tombstones, retire affected shards and
           retrain a clean replacement shard without the deleted documents
           (true weight-level unlearning).
        4. Advance watermark T_mem and flush consolidated items from I_hot.
        """
        delta_docs = hot_delta.list_documents()
        tombstones = hot_delta.list_tombstones()
        deleted_doc_ids = {t.doc_id for t in tombstones}

        retired_ids: list[str] = []
        retrain_doc_ids: set[str] = set()

        if deleted_doc_ids:
            for shard_id, shard in list(self.memory_model.shards.items()):
                if shard.active and (shard.source_doc_ids & deleted_doc_ids):
                    self.memory_model.retire_shard(shard_id)
                    retired_ids.append(shard_id)
                    retrain_doc_ids |= (shard.source_doc_ids - deleted_doc_ids)

        live_by_id = {d.doc_id: d for d in all_live_docs if not d.superseded and d.doc_id not in deleted_doc_ids}
        docs_to_consolidate: list[Document] = []
        seen_ids: set[str] = set()

        for d in delta_docs:
            if d.doc_id not in deleted_doc_ids and d.doc_id not in seen_ids:
                docs_to_consolidate.append(d)
                seen_ids.add(d.doc_id)

        for doc_id in retrain_doc_ids:
            if doc_id in live_by_id and doc_id not in seen_ids:
                docs_to_consolidate.append(live_by_id[doc_id])
                seen_ids.add(doc_id)

        # Also include existing docs sharing entities with delta docs for cross-doc Step 5 edges
        delta_entities = {e for d in delta_docs for e in d.entities}
        for d in live_by_id.values():
            if d.doc_id not in seen_ids and (set(d.entities) & delta_entities):
                docs_to_consolidate.append(d)
                seen_ids.add(d.doc_id)

        new_shard_id: str | None = None
        reflections_added = 0
        new_watermark = max(
            [self.watermark]
            + [d.timestamp for d in delta_docs]
            + [t.deleted_at for t in tombstones]
        )

        if docs_to_consolidate:
            reflections = self.reflection_gen.synthesize(docs_to_consolidate)
            shard = LoRAShard(
                shard_id=f"shard-{self._shard_counter:03d}-t{new_watermark}",
                watermark=new_watermark,
                reflections=reflections,
                source_doc_ids={d.doc_id for d in docs_to_consolidate},
            )
            self._shard_counter += 1
            self.memory_model.attach_shard(shard)
            new_shard_id = shard.shard_id
            reflections_added = len(reflections)

        self.watermark = new_watermark
        tombstones_cleared = len(tombstones)
        hot_delta.flush()

        return ConsolidationReport(
            new_shard_id=new_shard_id,
            retired_shard_ids=retired_ids,
            new_watermark=new_watermark,
            reflections_added=reflections_added,
            tombstones_cleared=tombstones_cleared,
        )
