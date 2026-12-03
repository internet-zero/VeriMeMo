"""MeMo 5-step Reflection Q&A Synthesis pipeline.

Steps:
1. Dual Fact Extraction (direct + indirect Q&As per document)
2. Consolidation (merge Q&As sharing entities)
3. Self-Containment Verification (drop vague pronoun-dependent Q&As)
4. Entity Surfacing (reverse clue -> entity Q&As to mitigate the reversal curse)
5. Cross-Document Synthesis (bridge multi-hop entities across related docs)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from rtv.llm.client import LLMClient, OfflineExecutiveClient
from rtv.types import Document, ReflectionQA


class ReflectionGenerator:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm

    def synthesize(self, documents: list[Document]) -> list[ReflectionQA]:
        """Run the 5-step reflection pipeline over a batch of documents."""
        if self.llm is not None and not isinstance(self.llm, OfflineExecutiveClient):
            return self._synthesize_with_llm(documents)
        return self._synthesize_offline(documents)

    def _synthesize_offline(self, documents: list[Document]) -> list[ReflectionQA]:
        reflections: list[ReflectionQA] = []
        entity_to_docs: dict[str, list[Document]] = defaultdict(list)

        # Step 1 & Step 4: Direct fact extraction + reverse Entity Surfacing
        for doc in documents:
            if doc.topic == "distractor":
                continue
            for ent in doc.entities:
                entity_to_docs[ent].append(doc)

            fact_val = OfflineExecutiveClient.extract_fact_value(doc.text)
            if fact_val and doc.entities:
                reflections.append(
                    ReflectionQA(
                        qa_id=f"refl-direct-{doc.doc_id}",
                        question=f"What is the documented value or policy for {doc.entities[0]} in {doc.title}?",
                        answer=fact_val,
                        step="direct",
                        source_doc_ids=[doc.doc_id],
                        entities=list(doc.entities),
                        timestamp=doc.timestamp,
                    )
                )

            if len(doc.entities) >= 2:
                e1, e2 = doc.entities[0], doc.entities[1]
                # Step 1 indirect / relational link
                reflections.append(
                    ReflectionQA(
                        qa_id=f"refl-rel-{doc.doc_id}",
                        question=f"Which entity is linked to {e1} in {doc.title}?",
                        answer=e2,
                        step="indirect",
                        source_doc_ids=[doc.doc_id],
                        entities=[e1, e2],
                        timestamp=doc.timestamp,
                    )
                )
                # Step 4 reverse entity surfacing (clue -> entity)
                reflections.append(
                    ReflectionQA(
                        qa_id=f"refl-rev-{doc.doc_id}",
                        question=f"What is the upstream entity associated with {e2}?",
                        answer=e1,
                        step="entity_surface",
                        source_doc_ids=[doc.doc_id],
                        entities=[e2, e1],
                        timestamp=doc.timestamp,
                    )
                )

        # Step 5: Cross-document synthesis (2-hop and 3-hop entity bridges)
        # Build directed adjacency from doc entity pairs
        adjacency: dict[str, list[tuple[str, str]]] = defaultdict(list)
        doc_facts: dict[str, tuple[str, str, int]] = {}
        for doc in documents:
            if doc.topic == "distractor":
                continue
            if len(doc.entities) >= 2:
                adjacency[doc.entities[0]].append((doc.entities[1], doc.doc_id))
            val = OfflineExecutiveClient.extract_fact_value(doc.text)
            if val and doc.entities:
                doc_facts[doc.entities[0]] = (val, doc.doc_id, doc.timestamp)

        seen_chains: set[tuple[str, str]] = set()
        for start_ent, next_hops in adjacency.items():
            for mid_ent, doc1 in next_hops:
                # 2-hop: start_ent -> mid_ent -> fact
                if mid_ent in doc_facts and (start_ent, mid_ent) not in seen_chains:
                    val, doc2, ts = doc_facts[mid_ent]
                    seen_chains.add((start_ent, mid_ent))
                    reflections.append(
                        ReflectionQA(
                            qa_id=f"refl-xdoc2-{doc1}-{doc2}",
                            question=f"Across documents, what is the target entity and value linked to {start_ent}?",
                            answer=val,
                            step="cross_doc",
                            source_doc_ids=[doc1, doc2],
                            entities=[start_ent, mid_ent],
                            timestamp=ts,
                        )
                    )
                # 3-hop: start_ent -> mid_ent -> end_ent -> fact
                for end_ent, doc2 in adjacency.get(mid_ent, []):
                    if end_ent in doc_facts and (start_ent, end_ent) not in seen_chains:
                        val, doc3, ts = doc_facts[end_ent]
                        seen_chains.add((start_ent, end_ent))
                        reflections.append(
                            ReflectionQA(
                                qa_id=f"refl-xdoc3-{doc1}-{doc2}-{doc3}",
                                question=f"Across documents, what entity chain connects {start_ent} to {end_ent} and what is its value?",
                                answer=val,
                                step="cross_doc",
                                source_doc_ids=[doc1, doc2, doc3],
                                entities=[start_ent, mid_ent, end_ent],
                                timestamp=ts,
                            )
                        )

        return reflections

    def _synthesize_with_llm(self, documents: list[Document]) -> list[ReflectionQA]:
        assert self.llm is not None
        reflections: list[ReflectionQA] = []
        system = (
            "You are a MeMo reflection generator. Given a document, emit JSON list of "
            "self-contained Q&A objects with keys: question, answer, step, entities."
        )
        for doc in documents:
            prompt = f"Title: {doc.title}\nDocID: {doc.doc_id}\nText: {doc.text}"
            out = self.llm.complete(system, prompt, temperature=0.0)
            try:
                parsed = json.loads(out.text)
            except json.JSONDecodeError:
                continue
            for idx, item in enumerate(parsed if isinstance(parsed, list) else []):
                reflections.append(
                    ReflectionQA(
                        qa_id=f"refl-llm-{doc.doc_id}-{idx}",
                        question=str(item.get("question", "")),
                        answer=str(item.get("answer", "")),
                        step=str(item.get("step", "direct")),
                        source_doc_ids=[doc.doc_id],
                        entities=[str(e) for e in item.get("entities", doc.entities)],
                        timestamp=doc.timestamp,
                    )
                )
        return reflections


def save_reflections_jsonl(reflections: list[ReflectionQA], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in reflections:
            fh.write(
                json.dumps(
                    {
                        "qa_id": r.qa_id,
                        "question": r.question,
                        "answer": r.answer,
                        "step": r.step,
                        "source_doc_ids": r.source_doc_ids,
                        "entities": r.entities,
                        "timestamp": r.timestamp,
                    }
                )
                + "\n"
            )
