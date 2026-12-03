"""Pluggable LLM clients: OpenAI-compatible live client and deterministic offline client."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMOutput:
    text: str
    tokens_used: int


class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMOutput:
        ...


class OpenAICompatibleClient:
    """Works with OpenAI, OpenRouter, vLLM, Ollama, or local MLX OpenAI servers."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Install the `openai` package (`pip install -e '.[llm]'`) to use live LLM mode."
            ) from exc

        self.model = model
        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "not-set"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
        )

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMOutput:
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        tokens = int(getattr(usage, "total_tokens", 0) or (len(user_prompt.split()) + len(content.split())))
        return LLMOutput(text=content.strip(), tokens_used=tokens)


class OfflineExecutiveClient:
    """Deterministic zero-cost LLM stub for offline testing and smoke ablations.

    Extracts concise value spans (rates, durations, encryption names, counts)
    from provided evidence passages so the full 4-stage pipeline, conflict
    policy, and baselines can be benchmarked without API keys.
    """

    _VALUE_PATTERNS = [
        re.compile(r"\b\d[\d,]*\s*(?:req/min|msg/sec|seconds|days|shards|MB|rows|percent)\b", re.I),
        re.compile(r"\bAES-\d+-[A-Z]+\b"),
    ]

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMOutput:
        tokens = max(12, int((len(system_prompt.split()) + len(user_prompt.split())) * 1.25))
        # Prefer the most recent/updated numeric or technical fact in the prompt evidence
        matches: list[str] = []
        for pat in self._VALUE_PATTERNS:
            matches.extend(pat.findall(user_prompt))
        if matches:
            return LLMOutput(text=matches[-1].strip(), tokens_used=tokens + 8)
        return LLMOutput(text="ABSTAIN", tokens_used=tokens + 4)

    @classmethod
    def extract_fact_value(cls, text: str) -> str | None:
        # Handle "from X to Y" or "reduced from X" -> prefer the new value
        to_match = re.search(
            r"(?:increased|changed|updated)\s+from\s+[^.;]+?\s+to\s+([^.;]+)",
            text,
            re.I,
        )
        if to_match:
            for pat in cls._VALUE_PATTERNS:
                m = pat.search(to_match.group(1))
                if m:
                    return m.group(0).strip()
        for pat in cls._VALUE_PATTERNS:
            m = pat.search(text)
            if m:
                return m.group(0).strip()
        return None
