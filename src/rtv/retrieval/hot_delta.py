"""Real-time Hot-Delta Store and Tombstone Registry (I_hot)."""

from __future__ import annotations

from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.types import Document, Mutation, MutationType, RetrievedChunk, Tombstone


class HotDeltaStore:
    """Stores recent additions, timestamped edits, and deletion tombstones (Wake Phase)."""

    def __init__(self, enabled: bool = True, enable_tombstones: bool = True) -> None:
        self.enabled = enabled
        self.enable_tombstones = enable_tombstones
        self._index = HybridDocumentIndex()
        self._tombstones: dict[str, Tombstone] = {}
        self._archived_tombstones: dict[str, Tombstone] = {}

    def apply_mutation(self, mutation: Mutation, base_index: HybridDocumentIndex) -> None:
        """Apply a Wake-phase mutation immediately to I_base and I_hot."""
        if mutation.mutation_type == MutationType.ADD:
            assert mutation.document is not None
            base_index.upsert(mutation.document)
            if self.enabled:
                self._index.upsert(mutation.document)

        elif mutation.mutation_type == MutationType.EDIT:
            assert mutation.document is not None
            base_index.mark_superseded(mutation.doc_id)
            base_index.upsert(mutation.document)
            if self.enabled:
                self._index.upsert(mutation.document)

        elif mutation.mutation_type == MutationType.DELETE:
            base_index.delete(mutation.doc_id)
            self._index.delete(mutation.doc_id)
            if self.enabled and self.enable_tombstones:
                self._tombstones[mutation.doc_id] = Tombstone(
                    doc_id=mutation.doc_id,
                    deleted_at=mutation.timestamp,
                    entity_keys=list(mutation.entity_keys),
                )

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self.enabled:
            return []
        chunks = self._index.search(query, top_k=top_k)
        for c in chunks:
            c.from_hot_delta = True
        return chunks

    def match_tombstones(
        self,
        entities: list[str] | None = None,
        source_hints: list[str] | None = None,
        query: str = "",
    ) -> list[Tombstone]:
        if not (self.enabled and self.enable_tombstones):
            return []

        ent_lower = {e.lower() for e in (entities or [])}
        hint_set = set(source_hints or [])
        q_lower = query.lower()

        matched: list[Tombstone] = []
        seen_doc_ids: set[str] = set()
        for registry in (self._tombstones, self._archived_tombstones):
            for ts in registry.values():
                if ts.doc_id in seen_doc_ids:
                    continue
                if ts.doc_id in hint_set or any(
                    k.lower() in ent_lower or k.lower() in q_lower for k in ts.entity_keys
                ):
                    matched.append(ts)
                    seen_doc_ids.add(ts.doc_id)
        return matched

    def list_documents(self) -> list[Document]:
        return self._index.all_documents()

    def list_tombstones(self) -> list[Tombstone]:
        return list(self._tombstones.values())

    def flush(self, clear_archived: bool = False) -> None:
        """Flush consolidated delta documents and move pending tombstones to the
        lightweight audit ledger so future Sleep cycles do not re-retire shards.
        """
        self._index = HybridDocumentIndex()
        if clear_archived:
            self._archived_tombstones.clear()
        else:
            self._archived_tombstones.update(self._tombstones)
        self._tombstones.clear()
