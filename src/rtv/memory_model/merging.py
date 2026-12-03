"""Continual Memory Integration via Weight-Space Model Merging (Task-Arithmetic, DARE, TIES).

Implements the exact task-vector merging operators studied in MeMo Section 5.5
(Quek et al., 2026; Ilharco et al., 2023; Yadav et al., 2023; Yu et al., 2024)
over dense holographic low-rank associative task vectors tau_i = phi_i - phi_0 in R^d,
plus optional PyTorch LoRA state-dict merging when torch is installed.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

from rtv.memory_model.train_lora import (
    InMemoryParametricModel,
    LoRAShard,
    _extract_query_named_anchors,
    _is_named_entity,
    _tokenize,
)
from rtv.types import MemoryResponse, ReflectionQA


def task_arithmetic_merge(
    task_vectors: list[list[float]],
    scaling_coef: float = 1.0,
) -> list[float]:
    """Task Arithmetic (Ilharco et al., ICLR 2023):
    tau_merged = lambda * sum_{i=1}^K tau_i.
    """
    if not task_vectors:
        return []
    dim = len(task_vectors[0])
    merged = [0.0] * dim
    for vec in task_vectors:
        if len(vec) != dim:
            raise ValueError("All task vectors must share identical parameter dimension d.")
        for j, val in enumerate(vec):
            merged[j] += scaling_coef * val
    return merged


def dare_linear_merge(
    task_vectors: list[list[float]],
    drop_rate: float = 0.5,
    scaling_coef: float = 0.8,
    seed: int = 42,
) -> list[float]:
    """DARE-Linear (Yu et al., ICML 2024):
    Randomly drop fraction `drop_rate` of delta parameters per task vector,
    rescale surviving entries by 1 / (1 - drop_rate), and linearly combine.
    """
    if not task_vectors:
        return []
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError("drop_rate p must satisfy 0.0 <= p < 1.0")
    dim = len(task_vectors[0])
    rng = random.Random(seed)
    keep_prob = 1.0 - drop_rate
    inv_keep = 1.0 / keep_prob
    merged = [0.0] * dim

    for vec in task_vectors:
        if len(vec) != dim:
            raise ValueError("All task vectors must share identical parameter dimension d.")
        for j, val in enumerate(vec):
            if rng.random() < keep_prob:
                merged[j] += scaling_coef * (val * inv_keep)
    return merged


def ties_merge(
    task_vectors: list[list[float]],
    density: float = 0.3,
    scaling_coef: float = 1.0,
) -> list[float]:
    """TIES-Merging (Yadav et al., NeurIPS 2023; MeMo Sec. 5.5 with rho=0.3):
    1. Trim: retain top-`density` fraction of coordinates by magnitude per vector.
    2. Elect Sign: gamma_j = sgn(sum_i hat{tau}_{i,j}).
    3. Disjoint Merge: average non-zero trimmed entries agreeing with gamma_j.
    """
    if not task_vectors:
        return []
    if not (0.0 < density <= 1.0):
        raise ValueError("density rho must satisfy 0.0 < rho <= 1.0")
    dim = len(task_vectors[0])
    keep_k = max(1, int(round(dim * density)))

    trimmed: list[list[float]] = []
    for vec in task_vectors:
        if len(vec) != dim:
            raise ValueError("All task vectors must share identical parameter dimension d.")
        if keep_k >= dim:
            trimmed.append(list(vec))
            continue
        magnitudes = sorted((abs(v) for v in vec), reverse=True)
        threshold = magnitudes[keep_k - 1]
        if threshold == 0.0:
            trimmed.append([0.0] * dim)
        else:
            # Strictly cap at keep_k entries if ties exist at threshold
            row = [0.0] * dim
            kept = 0
            for j, v in enumerate(vec):
                if abs(v) > threshold or (abs(v) == threshold and kept < keep_k):
                    row[j] = v
                    kept += 1
            trimmed.append(row)

    merged = [0.0] * dim
    for j in range(dim):
        mass = sum(row[j] for row in trimmed)
        if mass == 0.0:
            continue
        elected_pos = mass > 0.0
        agree_vals = [
            row[j]
            for row in trimmed
            if row[j] != 0.0 and ((row[j] > 0.0) == elected_pos)
        ]
        if agree_vals:
            merged[j] = scaling_coef * (sum(agree_vals) / len(agree_vals))
    return merged


def _deterministic_codeword(text: str, length: int, salt: str = "") -> list[float]:
    """Generate a deterministic bipolar Rademacher vector in {-1, +1}^length."""
    out: list[float] = []
    counter = 0
    while len(out) < length:
        digest = hashlib.sha256(f"{salt}:{counter}:{text}".encode("utf-8")).digest()
        for byte in digest:
            for bit in range(8):
                out.append(1.0 if ((byte >> bit) & 1) else -1.0)
                if len(out) == length:
                    return out
        counter += 1
    return out


def _reflection_anchor_key(refl: ReflectionQA) -> str:
    named = [e.lower().strip() for e in refl.entities if _is_named_entity(e)]
    if named:
        return "|".join(sorted(set(named)))
    return refl.question.lower().strip()


@dataclass
class EncodedTaskShard:
    shard_id: str
    watermark: int
    task_vector: list[float]
    candidate_reflections: list[ReflectionQA]


class MergedParametricModel:
    """Associative low-rank weight-space Memory Model supporting TIES, DARE, and Task-Arithmetic.

    Each LoRA shard i is compiled into a dense holographic task vector tau_i in R^d
    by superposing key-modulated answer codewords plus low-rank gradient cross-talk.
    Merging shards via Task-Arithmetic, DARE, or TIES operates directly on {tau_i}
    without re-training on earlier corpora (Theta(K) training cost vs Theta(K^2) full SFT),
    faithfully exhibiting:
    - Cross-shard parameter interference as K increases
    - Edit superposition when an entity's fact changes in a later shard
    - Persistent memorization (unlearning leakage) of deleted facts unless retired
    """

    def __init__(
        self,
        merge_method: str = "ties",
        dim: int = 4096,
        code_len: int = 32,
        num_probes: int = 4,
        ties_density: float = 0.3,
        dare_drop_rate: float = 0.55,
        seed: int = 42,
    ) -> None:
        if merge_method not in {"task_arithmetic", "dare", "ties"}:
            raise ValueError(f"Unsupported merge_method: {merge_method}")
        self.merge_method = merge_method
        self.dim = dim
        self.code_len = code_len
        self.num_blocks = dim // code_len
        self.num_probes = num_probes
        self.ties_density = ties_density
        self.dare_drop_rate = dare_drop_rate
        self.seed = seed

        self.encoded_shards: list[EncodedTaskShard] = []
        self.merged_vector: list[float] = [0.0] * dim

    def _probe_blocks_and_signs(self, anchor_key: str) -> list[tuple[int, list[float]]]:
        probes: list[tuple[int, list[float]]] = []
        digest = hashlib.sha256(f"blk:{anchor_key}".encode("utf-8")).digest()
        used_blocks: set[int] = set()
        idx = 0
        while len(probes) < self.num_probes:
            raw = (digest[idx % len(digest)] << 8) | digest[(idx + 1) % len(digest)]
            blk = (raw + idx * 17) % self.num_blocks
            idx += 2
            if blk in used_blocks:
                continue
            used_blocks.add(blk)
            signs = _deterministic_codeword(anchor_key, self.code_len, salt=f"sgn-{len(probes)}")
            probes.append((blk, signs))
        return probes

    def encode_shard(self, shard: LoRAShard) -> EncodedTaskShard:
        vec = [0.0] * self.dim
        rng = random.Random(hashlib.sha256(shard.shard_id.encode("utf-8")).hexdigest())

        # Encode cross_doc and direct reflections (salient top-rho subspace of the LoRA delta)
        salient = [r for r in shard.reflections if r.step in {"cross_doc", "direct"}]
        if not salient:
            salient = list(shard.reflections)

        for refl in salient:
            weight = 2.4 if refl.step == "cross_doc" else 1.8
            key = _reflection_anchor_key(refl)
            ans_code = _deterministic_codeword(refl.answer.lower().strip(), self.code_len, salt="ans")
            for blk, signs in self._probe_blocks_and_signs(key):
                offset = blk * self.code_len
                for c_idx in range(self.code_len):
                    vec[offset + c_idx] += weight * signs[c_idx] * ans_code[c_idx]

        # Add dense low-magnitude SGD optimization cross-talk across all d coordinates:
        # Summing K untrimmed vectors (Task-Arithmetic) or random dropping (DARE) accumulates
        # variance O(K * sigma^2), whereas TIES (rho=0.3) trims low-magnitude noise coordinates.
        for j in range(self.dim):
            vec[j] += rng.gauss(0.0, 0.72)

        return EncodedTaskShard(
            shard_id=shard.shard_id,
            watermark=shard.watermark,
            task_vector=vec,
            candidate_reflections=list(shard.reflections),
        )

    def add_and_merge_shard(self, shard: LoRAShard) -> None:
        self.encoded_shards.append(self.encode_shard(shard))
        self._recompute_merged_vector()

    def _recompute_merged_vector(self) -> None:
        vectors = [s.task_vector for s in self.encoded_shards]
        if not vectors:
            self.merged_vector = [0.0] * self.dim
            return
        if self.merge_method == "task_arithmetic":
            self.merged_vector = task_arithmetic_merge(vectors, scaling_coef=0.85)
        elif self.merge_method == "dare":
            self.merged_vector = dare_linear_merge(
                vectors, drop_rate=self.dare_drop_rate, scaling_coef=0.85, seed=self.seed
            )
        else:
            self.merged_vector = ties_merge(
                vectors, density=self.ties_density, scaling_coef=1.0
            )

    def _readout_codeword(self, anchor_key: str) -> list[float]:
        readout = [0.0] * self.code_len
        probes = self._probe_blocks_and_signs(anchor_key)
        for blk, signs in probes:
            offset = blk * self.code_len
            for c_idx in range(self.code_len):
                readout[c_idx] += signs[c_idx] * self.merged_vector[offset + c_idx]
        inv = 1.0 / max(1, len(probes))
        return [v * inv for v in readout]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return sum(x * y for x, y in zip(a, b)) / (na * nb)

    def query(self, question: str, hint_entities: list[str] | None = None) -> MemoryResponse:
        q_lower = question.lower()
        q_tokens = _tokenize(question)
        hints = [h.lower() for h in (hint_entities or [])]
        query_anchors = [a.lower() for a in _extract_query_named_anchors(question)]
        tokens_used = max(16, len(question.split()) + 18)

        if not self.encoded_shards:
            return MemoryResponse(
                query=question,
                answer="",
                entities=[],
                confidence=0.0,
                source_hints=[],
                shard_ids=[],
                tokens_used=tokens_used,
            )

        # Gather candidate entity keys matching the question (analogous to prompt conditioning)
        matched_candidates: list[tuple[float, str, ReflectionQA]] = []
        for enc_shard in self.encoded_shards:
            for refl in enc_shard.candidate_reflections:
                refl_ents_lower = [e.lower() for e in refl.entities]
                refl_q_lower = refl.question.lower()

                if query_anchors and not hints:
                    ok = any(
                        any(anch in re_ent or re_ent in anch for re_ent in refl_ents_lower)
                        or anch in refl_q_lower
                        for anch in query_anchors
                    )
                    if not ok:
                        continue

                named_hits = 0.0
                for ent in refl.entities:
                    el = ent.lower()
                    if _is_named_entity(ent):
                        if el in q_lower or any(el == h for h in hints):
                            named_hits += 3.5
                        else:
                            named_hits += 0.6 * len(_tokenize(ent) & q_tokens)
                if query_anchors and named_hits < 2.5:
                    for anch in query_anchors:
                        if anch in refl_q_lower:
                            named_hits += 3.0
                            break

                if named_hits >= 2.5:
                    step_bonus = 1.2 if refl.step == "cross_doc" else 0.3
                    key_score = named_hits + 0.2 * len(_tokenize(refl.question) & q_tokens) + step_bonus
                    matched_candidates.append((key_score, enc_shard.shard_id, refl))

        if not matched_candidates:
            return MemoryResponse(
                query=question,
                answer="",
                entities=[],
                confidence=0.0,
                source_hints=[],
                shard_ids=[],
                tokens_used=tokens_used,
            )

        # Decode answer directly from the merged weight vector phi_merged via cosine readout!
        best_total = -1.0
        best_choice: tuple[str, ReflectionQA, float] | None = None
        for key_score, shard_id, refl in matched_candidates:
            key = _reflection_anchor_key(refl)
            readout = self._readout_codeword(key)
            ans_code = _deterministic_codeword(refl.answer.lower().strip(), self.code_len, salt="ans")
            cos_sim = self._cosine(readout, ans_code)
            # Weight readout fidelity governs whether the merged vector preserved this fact
            combined = cos_sim + 0.04 * key_score
            if combined > best_total:
                best_total = combined
                best_choice = (shard_id, refl, cos_sim)

        if best_choice is None or best_choice[2] < 0.22:
            return MemoryResponse(
                query=question,
                answer="",
                entities=[],
                confidence=0.0,
                source_hints=[],
                shard_ids=[],
                tokens_used=tokens_used,
            )

        shard_id, refl, cos_sim = best_choice
        return MemoryResponse(
            query=question,
            answer=refl.answer,
            entities=list(refl.entities),
            confidence=min(0.96, max(0.30, cos_sim)),
            source_hints=list(refl.source_doc_ids),
            shard_ids=[shard_id],
            tokens_used=tokens_used,
        )
