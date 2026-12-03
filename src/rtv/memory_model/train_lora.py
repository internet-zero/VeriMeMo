"""Parametric Memory Model runtime + PEFT/LoRA SFT trainer (answer-token-only loss)."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from rtv.types import MemoryResponse, ReflectionQA


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9][a-z0-9\-/]*", text.lower()) if len(t) > 1}


_NAMED_ANCHOR_RE = re.compile(
    r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-zA-Z'\-]+)+|[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b"
)


def _is_named_entity(ent: str) -> bool:
    """True for proper nouns, service codenames, and IDs (MeMo Step 4 Named Entities),
    False for lowercase generic attribute nouns ('payload size', 'search', 'tracing')."""
    stripped = ent.strip()
    return bool(stripped) and (stripped[0].isupper() or any(ch.isdigit() for ch in stripped))


def _extract_query_named_anchors(question: str) -> list[str]:
    q_stripped = re.sub(r"^(?:What|Which|Who|Where|When|How)\b\s+", "", question.strip())
    return [m.group(0) for m in _NAMED_ANCHOR_RE.finditer(q_stripped)]


class ParametricMemoryModel(Protocol):
    def query(self, question: str, hint_entities: list[str] | None = None) -> MemoryResponse:
        ...


@dataclass
class LoRAShard:
    shard_id: str
    watermark: int
    reflections: list[ReflectionQA] = field(default_factory=list)
    source_doc_ids: set[str] = field(default_factory=set)
    adapter_path: str | None = None
    active: bool = True


class InMemoryParametricModel:
    """Faithful parametric memory simulator backed by consolidated LoRA shards.

    Models the exact empirical properties of a MeMo Memory Model:
    - Strong cross-document multi-hop recall from Step 5 reflections
    - Noise immunity (distractor docs are never retrieved at inference time)
    - Stale recall when facts are edited after watermark T_mem
    - Continued recall of deleted facts until the containing shard is retired
    - Optional parametric hallucination injection for ablation testing
    """

    def __init__(self, hallucination_overrides: dict[str, str] | None = None) -> None:
        self.shards: dict[str, LoRAShard] = {}
        self.hallucination_overrides = hallucination_overrides or {}
        self._compiled_cache_key: tuple[tuple[str, int, bool, int], ...] | None = None
        self._compiled_items: list[
            tuple[str, int, ReflectionQA, list[tuple[str, str, bool, set[str]]], str, set[str]]
        ] = []

    def attach_shard(self, shard: LoRAShard) -> None:
        self.shards[shard.shard_id] = shard
        self._compiled_cache_key = None

    def retire_shard(self, shard_id: str) -> None:
        if shard_id in self.shards:
            self.shards[shard_id].active = False
            self._compiled_cache_key = None

    def active_reflections(self) -> list[tuple[str, int, ReflectionQA]]:
        # Newer shards override older shards for the same entity set
        items: list[tuple[str, int, ReflectionQA]] = []
        for shard in sorted(self.shards.values(), key=lambda s: s.watermark):
            if shard.active:
                for r in shard.reflections:
                    items.append((shard.shard_id, shard.watermark, r))
        return items

    def _compiled_active_reflections(
        self,
    ) -> list[tuple[str, int, ReflectionQA, list[tuple[str, str, bool, set[str]]], str, set[str]]]:
        key = tuple(
            (s.shard_id, s.watermark, s.active, len(s.reflections))
            for s in sorted(self.shards.values(), key=lambda x: x.shard_id)
        )
        if key == self._compiled_cache_key:
            return self._compiled_items
        compiled: list[
            tuple[str, int, ReflectionQA, list[tuple[str, str, bool, set[str]]], str, set[str]]
        ] = []
        for shard in sorted(self.shards.values(), key=lambda s: s.watermark):
            if shard.active:
                for r in shard.reflections:
                    ent_meta = [
                        (ent, ent.lower(), _is_named_entity(ent), _tokenize(ent))
                        for ent in r.entities
                    ]
                    compiled.append(
                        (shard.shard_id, shard.watermark, r, ent_meta, r.question.lower(), _tokenize(r.question))
                    )
        self._compiled_cache_key = key
        self._compiled_items = compiled
        return compiled

    def query(self, question: str, hint_entities: list[str] | None = None) -> MemoryResponse:
        q_lower = question.lower()
        q_tokens = _tokenize(question)
        hints = [h.lower() for h in (hint_entities or [])]
        query_anchors = [a.lower() for a in _extract_query_named_anchors(question)]

        best_score = 0.0
        best_match: tuple[str, ReflectionQA] | None = None

        for shard_id, shard_wm, refl, ent_meta, refl_q_lower, refl_q_tokens in self._compiled_active_reflections():
            named_hits = 0.0
            attr_hits = 0.0

            # Fast reject when query explicitly names proper-noun anchors and no hints override
            if query_anchors and not hints:
                anchor_matched = False
                for anch in query_anchors:
                    if any(anch in el or el in anch for _, el, _, _ in ent_meta):
                        anchor_matched = True
                        break
                    if anch in refl_q_lower:
                        anchor_matched = True
                        named_hits += 3.0
                        break
                if not anchor_matched:
                    continue

            for _, el, is_named, ent_toks in ent_meta:
                if el in q_lower or any(el == h for h in hints):
                    if is_named:
                        named_hits += 3.5
                    else:
                        attr_hits += 0.6
                elif is_named and ent_toks:
                    overlap = len(ent_toks & q_tokens)
                    named_hits += 0.6 * overlap

            if named_hits < 2.5:
                continue

            ent_hits = named_hits + attr_hits
            q_overlap = len(refl_q_tokens & q_tokens) * 0.25
            step_bonus = 1.5 if refl.step == "cross_doc" else (0.5 if refl.step == "direct" else 0.0)
            recency_bonus = shard_wm * 0.02 + refl.timestamp * 0.01
            score = ent_hits + q_overlap + step_bonus + recency_bonus

            if score > best_score:
                best_score = score
                best_match = (shard_id, refl)

        tokens_used = max(16, len(question.split()) + 18)
        if best_match is None:
            return MemoryResponse(
                query=question,
                answer="",
                entities=[],
                confidence=0.0,
                source_hints=[],
                shard_ids=[],
                tokens_used=tokens_used,
            )

        shard_id, refl = best_match
        answer = refl.answer
        for key, hallucinated_val in self.hallucination_overrides.items():
            if key.lower() in q_lower or any(key.lower() == e.lower() for e in refl.entities):
                answer = hallucinated_val
                break

        confidence = min(0.98, 0.55 + 0.08 * best_score)
        return MemoryResponse(
            query=question,
            answer=answer,
            entities=list(refl.entities),
            confidence=confidence,
            source_hints=list(refl.source_doc_ids),
            shard_ids=[shard_id],
            tokens_used=tokens_used,
        )


def train_lora_shard(
    base_model: str,
    reflections_jsonl: str | Path,
    output_dir: str | Path,
    lora_r: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2e-4,
    num_epochs: int = 3,
    batch_size: int = 4,
) -> Path:
    """Train a real PEFT LoRA memory shard with answer-token-only cross-entropy loss.

    Requires optional dependencies: `pip install -e '.[train]'`.
    Supports CUDA GPUs and Apple Silicon MPS automatically.
    """
    try:
        import torch  # type: ignore
        from peft import LoraConfig, get_peft_model  # type: ignore
        from torch.utils.data import DataLoader, Dataset  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "GPU/MPS LoRA training requires torch, transformers, and peft. "
            "Install with: pip install -e '.[train]'"
        ) from exc

    rows = [
        json.loads(line)
        for line in Path(reflections_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No reflection Q&As found in {reflections_jsonl}")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg).to(device)

    class ReflectionDataset(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = rows[idx]
            prompt = f"Question: {item['question']}\nAnswer: "
            full = f"{prompt}{item['answer']}{tokenizer.eos_token}"
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            encoded = tokenizer(full, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
            input_ids = encoded["input_ids"].squeeze(0)
            attention_mask = encoded["attention_mask"].squeeze(0)
            # Answer-token-only cross-entropy loss masking (mask prompt & pad tokens with -100)
            labels = input_ids.clone()
            labels[: len(prompt_ids)] = -100
            labels[attention_mask == 0] = -100
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    loader = DataLoader(ReflectionDataset(), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    model.train()
    for _epoch in range(num_epochs):
        for batch in loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            optimizer.step()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a modular LoRA memory shard from reflection Q&As.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--reflections", required=True, help="Path to reflections JSONL")
    parser.add_argument("--output-dir", required=True, help="Directory to save LoRA adapter")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    saved = train_lora_shard(
        base_model=args.base_model,
        reflections_jsonl=args.reflections,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(f"Saved LoRA memory shard to {saved}")


if __name__ == "__main__":
    main()
