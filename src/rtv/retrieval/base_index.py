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
        self._postings: dict[str, set[str]] = {}
        self._total_dl: int = 0
        self._version_counter: int = 0

    def add_documents(self, docs: list[Document]) -> None:
        for doc in docs:
            self.upsert(doc)

    def upsert(self, doc: Document) -> None:
        if doc.doc_id in self._docs:
            self._remove_stats(doc.doc_id)
        self._docs[doc.doc_id] = doc
        toks = tokenize(f"{doc.title} {doc.text} {' '.join(doc.entities)}")
        self._doc_tokens[doc.doc_id] = toks
        self._total_dl += len(toks)
        tf = Counter(toks)
        self._doc_tf[doc.doc_id] = tf
        for term in tf:
            self._df[term] += 1
            self._postings.setdefault(term, set()).add(doc.doc_id)
        self._version_counter += 1

    def mark_superseded(self, doc_id: str) -> None:
        if doc_id in self._docs:
            self._docs[doc_id].superseded = True
            self._version_counter += 1

    def delete(self, doc_id: str) -> None:
        if doc_id in self._docs:
            self._remove_stats(doc_id)
            del self._docs[doc_id]
            self._version_counter += 1

    def get(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def all_documents(self) -> list[Document]:
        return list(self._docs.values())

    def _remove_stats(self, doc_id: str) -> None:
        old_toks = self._doc_tokens.pop(doc_id, None)
        if old_toks is not None:
            self._total_dl -= len(old_toks)
        old_tf = self._doc_tf.pop(doc_id, None)
        if old_tf:
            for term in old_tf:
                bucket = self._postings.get(term)
                if bucket is not None:
                    bucket.discard(doc_id)
                    if not bucket:
                        del self._postings[term]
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
        avg_dl = self._total_dl / max(1, n_docs)
        q_tf = Counter(q_tokens)

        # Gather candidate doc_ids sharing at least one token with query via inverted postings
        candidate_ids: set[str] = set()
        for term in q_tf:
            bucket = self._postings.get(term)
            if bucket:
                candidate_ids.update(bucket)
        if not candidate_ids:
            return []

        q_idf_dense = {
            term: math.log((n_docs + 1.0) / (self._df.get(term, 0) + 1.0)) + 1.0
            for term in q_tf
        }
        q_norm_sq = sum((q_cnt * q_idf_dense[term]) ** 2 for term, q_cnt in q_tf.items())
        q_norm = math.sqrt(q_norm_sq) if q_norm_sq > 0 else 0.0

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, Document]] = []

        for doc_id in candidate_ids:
            doc = self._docs[doc_id]
            if doc.superseded and not include_superseded:
                continue
            tf = self._doc_tf[doc_id]
            dl = len(self._doc_tokens[doc_id]) or 1

            bm25 = 0.0
            dot = 0.0
            for term, q_cnt in q_tf.items():
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df.get(term, 0)
                idf_bm = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                bm25 += idf_bm * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avg_dl)))
                if w_dense > 0.0:
                    idf_d = q_idf_dense[term]
                    dot += (q_cnt * idf_d) * (f * idf_d)

            cosine = 0.0
            if w_dense > 0.0 and dot > 0.0 and q_norm > 0.0:
                d_norm_sq = 0.0
                for term, d_cnt in tf.items():
                    idf_d = math.log((n_docs + 1.0) / (self._df.get(term, 0) + 1.0)) + 1.0
                    dw = d_cnt * idf_d
                    d_norm_sq += dw * dw
                if d_norm_sq > 0.0:
                    cosine = dot / (q_norm * math.sqrt(d_norm_sq))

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
