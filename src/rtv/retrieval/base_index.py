"""Hybrid BM25 + TF-IDF cosine verbatim document index (I_base)."""

from __future__ import annotations

import math
import re
from collections import Counter

from rtv.types import Document, RetrievedChunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-/]*", text.lower())


class HybridDocumentIndex:
    """Zero-dependency hybrid BM25 + TF-IDF cosine index with version/timestamp metadata."""

    def __init__(self, bm25_weight: float = 0.6, dense_weight: float = 0.4) -> None:
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self._docs: dict[str, Document] = {}
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_tf: dict[str, Counter[str]] = {}
        self._df: Counter[str] = Counter()

    def add_documents(self, docs: list[Document]) -> None:
        for doc in docs:
            self.upsert(doc)

    def upsert(self, doc: Document) -> None:
        if doc.doc_id in self._docs:
            self._remove_stats(doc.doc_id)
        self._docs[doc.doc_id] = doc
        toks = tokenize(f"{doc.title} {doc.text} {' '.join(doc.entities)}")
        self._doc_tokens[doc.doc_id] = toks
        tf = Counter(toks)
        self._doc_tf[doc.doc_id] = tf
        for term in tf:
            self._df[term] += 1

    def mark_superseded(self, doc_id: str) -> None:
        if doc_id in self._docs:
            self._docs[doc_id].superseded = True

    def delete(self, doc_id: str) -> None:
        if doc_id in self._docs:
            self._remove_stats(doc_id)
            del self._docs[doc_id]

    def get(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def all_documents(self) -> list[Document]:
        return list(self._docs.values())

    def _remove_stats(self, doc_id: str) -> None:
        old_tf = self._doc_tf.pop(doc_id, None)
        self._doc_tokens.pop(doc_id, None)
        if old_tf:
            for term in old_tf:
                self._df[term] = max(0, self._df[term] - 1)
                if self._df[term] == 0:
                    del self._df[term]

    def search(
        self,
        query: str,
        top_k: int = 5,
        include_superseded: bool = False,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
    ) -> list[RetrievedChunk]:
        q_tokens = tokenize(query)
        if not q_tokens or not self._docs:
            return []

        w_bm25 = self.bm25_weight if bm25_weight is None else bm25_weight
        w_dense = self.dense_weight if dense_weight is None else dense_weight
        n_docs = len(self._docs)
        avg_dl = sum(len(t) for t in self._doc_tokens.values()) / max(1, n_docs)
        q_tf = Counter(q_tokens)

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, Document]] = []

        for doc_id, doc in self._docs.items():
            if doc.superseded and not include_superseded:
                continue
            tf = self._doc_tf[doc_id]
            dl = len(self._doc_tokens[doc_id]) or 1

            # BM25 score
            bm25 = 0.0
            for term in q_tf:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                bm25 += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avg_dl)))

            # TF-IDF cosine score (lightweight dense proxy)
            dot = 0.0
            q_norm = 0.0
            d_norm = 0.0
            for term, q_cnt in q_tf.items():
                idf = math.log((n_docs + 1.0) / (self._df.get(term, 0) + 1.0)) + 1.0
                qw = q_cnt * idf
                q_norm += qw * qw
                dw = tf.get(term, 0) * idf
                dot += qw * dw
            for term, d_cnt in tf.items():
                idf = math.log((n_docs + 1.0) / (self._df.get(term, 0) + 1.0)) + 1.0
                dw = d_cnt * idf
                d_norm += dw * dw
            cosine = dot / (math.sqrt(q_norm) * math.sqrt(d_norm)) if (q_norm > 0 and d_norm > 0) else 0.0

            combined = w_bm25 * bm25 + w_dense * (cosine * 10.0)
            if combined > 0.0:
                scored.append((combined, doc))

        scored.sort(key=lambda pair: (pair[0], pair[1].timestamp), reverse=True)
        return [
            RetrievedChunk(
                doc_id=doc.doc_id,
                title=doc.title,
                text=doc.text,
                score=round(score, 4),
                timestamp=doc.timestamp,
                from_hot_delta=False,
                superseded=doc.superseded,
                entities=list(doc.entities),
            )
            for score, doc in scored[:top_k]
        ]
