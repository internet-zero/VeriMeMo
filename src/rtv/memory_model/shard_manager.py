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

    def build_initial_shard(
        self,
        documents: list[Document],
        watermark: int,
        num_modular_shards: int = 1,
    ) -> LoRAShard:
        """Build initial t_0 shard(s). When `num_modular_shards > 1`, partitions
        connected entity components into modular shards so future GDPR deletions
        retire only the affected shard (~1/S of corpus) rather than the entire corpus.
        """
        self.watermark = max(self.watermark, watermark)
        if num_modular_shards <= 1 or len(documents) <= num_modular_shards:
            reflections = self.reflection_gen.synthesize(documents)
            shard = LoRAShard(
                shard_id=f"shard-{self._shard_counter:03d}-t{watermark}",
                watermark=watermark,
                reflections=reflections,
                source_doc_ids={d.doc_id for d in documents},
            )
            self._shard_counter += 1
            self.memory_model.attach_shard(shard)
            return shard

        # Group connected entity chains together so cross-doc chains stay co-located
        parent: dict[int, int] = {i: i for i in range(len(documents))}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        ent_owner: dict[str, int] = {}
        for idx, doc in enumerate(documents):
            for ent in doc.entities:
                if ent and ent[0].isupper():
                    key = ent.lower()
                    if key in ent_owner:
                        union(idx, ent_owner[key])
                    else:
                        ent_owner[key] = idx

        comp_groups: dict[int, list[Document]] = {}
        for idx, doc in enumerate(documents):
            comp_groups.setdefault(find(idx), []).append(doc)

        buckets: list[list[Document]] = [[] for _ in range(num_modular_shards)]
        for comp_idx, group in enumerate(sorted(comp_groups.values(), key=lambda g: g[0].doc_id)):
            target_bucket = min(range(num_modular_shards), key=lambda b: len(buckets[b]))
            buckets[target_bucket].extend(group)

        last_shard: LoRAShard | None = None
        for bucket in buckets:
            if not bucket:
                continue
            reflections = self.reflection_gen.synthesize(bucket)
            shard = LoRAShard(
                shard_id=f"shard-{self._shard_counter:03d}-t{watermark}",
                watermark=watermark,
                reflections=reflections,
                source_doc_ids={d.doc_id for d in bucket},
            )
            self._shard_counter += 1
            self.memory_model.attach_shard(shard)
            last_shard = shard
        assert last_shard is not None
        return last_shard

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

        # Expand up to 2 entity-bridge hops across live docs so 3-hop and 4-hop
        # Step-5 cross-document reflections are synthesized cleanly for updated leaves
        frontier_entities = {e for d in docs_to_consolidate for e in d.entities if e and e[0].isupper()}
        for _hop in range(2):
            newly_added: list[Document] = []
            for d in live_by_id.values():
                if d.doc_id not in seen_ids:
                    doc_named = {e for e in d.entities if e and e[0].isupper()}
                    if doc_named & frontier_entities:
                        docs_to_consolidate.append(d)
                        seen_ids.add(d.doc_id)
                        newly_added.append(d)
            for nd in newly_added:
                frontier_entities.update(e for e in nd.entities if e and e[0].isupper())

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
