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
        """Execute all 5 steps of MeMo Algorithm 1 without inspecting ground-truth topic labels.

        Distractor documents are processed identically to evidence documents, matching
        Quek et al. (2026) Section 5.2 where the Memory Model is trained over the full
        target corpus including negative/distractor passages.
        """
        raw_reflections: list[ReflectionQA] = []
        entity_to_docs: dict[str, list[Document]] = defaultdict(list)

        # Step 1 (Direct + Indirect Extraction) & Step 4 (Reverse Entity Surfacing)
        for doc in documents:
            if doc.superseded:
                continue
            for ent in doc.entities:
                entity_to_docs[ent].append(doc)

            fact_val = OfflineExecutiveClient.extract_fact_value(doc.text)
            if fact_val and doc.entities:
                raw_reflections.append(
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
                raw_reflections.append(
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
                raw_reflections.append(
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

        # Step 2: Consolidation (merge single-doc facts sharing primary entity)
        consolidated: list[ReflectionQA] = list(raw_reflections)
        by_primary: dict[str, list[ReflectionQA]] = defaultdict(list)
        for r in raw_reflections:
            if r.entities:
                by_primary[r.entities[0]].append(r)
        for ent, group in by_primary.items():
            directs = [g for g in group if g.step == "direct"]
            rels = [g for g in group if g.step == "indirect"]
            if directs and rels:
                d_qa, r_qa = directs[0], rels[0]
                merged_docs = list(dict.fromkeys(d_qa.source_doc_ids + r_qa.source_doc_ids))
                merged_ents = list(dict.fromkeys(d_qa.entities + r_qa.entities))
                consolidated.append(
                    ReflectionQA(
                        qa_id=f"refl-cons-{ent.lower().replace(' ', '-')}",
                        question=f"What linked entity and specification apply to {ent}?",
                        answer=d_qa.answer,
                        step="consolidated",
                        source_doc_ids=merged_docs,
                        entities=merged_ents,
                        timestamp=max(d_qa.timestamp, r_qa.timestamp),
                    )
                )

        # Step 3: Self-Containment Verification (filter ambiguous/empty or pronoun-only Q&As)
        ambiguous_pronouns = {"it", "they", "them", "this", "that", "these", "those"}
        reflections: list[ReflectionQA] = [
            r
            for r in consolidated
            if r.answer.strip()
            and r.entities
            and not all(e.lower().strip() in ambiguous_pronouns for e in r.entities)
        ]

        # Step 5: Cross-document synthesis (2-hop, 3-hop, and 4-hop entity bridges)
        adjacency: dict[str, list[tuple[str, str]]] = defaultdict(list)
        doc_facts: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
        for doc in documents:
            if doc.superseded:
                continue
            if len(doc.entities) >= 2:
                adjacency[doc.entities[0]].append((doc.entities[1], doc.doc_id))
            val = OfflineExecutiveClient.extract_fact_value(doc.text)
            if val and doc.entities:
                doc_facts[doc.entities[0]].append((val, doc.doc_id, doc.timestamp))

        def _best_fact(ent: str) -> tuple[str, str, int] | None:
            candidates = doc_facts.get(ent)
            if not candidates:
                return None
            # Prefer highest timestamp (latest known version at consolidation time)
            return max(candidates, key=lambda item: item[2])

        seen_chains: set[tuple[str, ...]] = set()
        for start_ent, next_hops in adjacency.items():
            for mid1, doc1 in next_hops:
                # 2-hop: start_ent -> mid1 -> fact
                f2 = _best_fact(mid1)
                chain2 = (start_ent, mid1)
                if f2 and chain2 not in seen_chains:
                    val, doc2, ts = f2
                    seen_chains.add(chain2)
                    reflections.append(
                        ReflectionQA(
                            qa_id=f"refl-xdoc2-{doc1}-{doc2}",
                            question=f"Across documents, what is the target entity and value linked to {start_ent}?",
                            answer=val,
                            step="cross_doc",
                            source_doc_ids=list(dict.fromkeys([doc1, doc2])),
                            entities=[start_ent, mid1],
                            timestamp=ts,
                        )
                    )
                for mid2, doc2 in adjacency.get(mid1, []):
                    if mid2 == start_ent:
                        continue
                    # 3-hop: start_ent -> mid1 -> mid2 -> fact
                    f3 = _best_fact(mid2)
                    chain3 = (start_ent, mid1, mid2)
                    if f3 and chain3 not in seen_chains:
                        val, doc3, ts = f3
                        seen_chains.add(chain3)
                        reflections.append(
                            ReflectionQA(
                                qa_id=f"refl-xdoc3-{doc1}-{doc2}-{doc3}",
                                question=f"Across documents, what entity chain connects {start_ent} to {mid2} and what is its value?",
                                answer=val,
                                step="cross_doc",
                                source_doc_ids=list(dict.fromkeys([doc1, doc2, doc3])),
                                entities=[start_ent, mid1, mid2],
                                timestamp=ts,
                            )
                        )
                    # 4-hop: start_ent -> mid1 -> mid2 -> end_ent -> fact
                    for end_ent, doc3 in adjacency.get(mid2, []):
                        if end_ent in {start_ent, mid1}:
                            continue
                        f4 = _best_fact(end_ent)
                        chain4 = (start_ent, mid1, mid2, end_ent)
                        if f4 and chain4 not in seen_chains:
                            val, doc4, ts = f4
                            seen_chains.add(chain4)
                            reflections.append(
                                ReflectionQA(
                                    qa_id=f"refl-xdoc4-{doc1}-{doc2}-{doc3}-{doc4}",
                                    question=f"Across documents, what 4-hop entity chain connects {start_ent} to {end_ent} and what is its value?",
                                    answer=val,
                                    step="cross_doc",
                                    source_doc_ids=list(dict.fromkeys([doc1, doc2, doc3, doc4])),
                                    entities=[start_ent, mid1, mid2, end_ent],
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
