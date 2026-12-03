"""Pluggable LLM clients: OpenAI-compatible live client and deterministic offline client."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> blocks if emitted by reasoning models."""
    return _THINK_TAG_RE.sub("", text).strip()


@dataclass
class LLMOutput:
    text: str
    tokens_used: int


class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMOutput:
        ...


class OllamaChatClient:
    """Zero-dependency stdlib HTTP client for local or remote Ollama (/api/chat).

    Supports non-thinking deterministic decoding (`think: False` on Qwen3-family models)
    and returns exact prompt + completion token counts from Ollama metadata.
    """

    def __init__(
        self,
        model: str = "qwen3.8:27b",
        base_url: str = "http://localhost:11434",
        max_tokens: int = 48,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self._supports_think_flag = True

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMOutput:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": self.max_tokens,
            },
        }
        if self._supports_think_flag and ("qwen3" in self.model.lower() or "deepseek" in self.model.lower()):
            payload["think"] = False

        try:
            data = self._post_json(payload)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and "think" in payload:
                self._supports_think_flag = False
                payload.pop("think", None)
                data = self._post_json(payload)
            else:
                raise

        msg = data.get("message") or {}
        content = strip_reasoning_tags(str(msg.get("content", "")))
        prompt_toks = int(data.get("prompt_eval_count") or 0)
        eval_toks = int(data.get("eval_count") or 0)
        tokens = (prompt_toks + eval_toks) or max(
            12, len(system_prompt.split()) + len(user_prompt.split()) + len(content.split())
        )
        return LLMOutput(text=content, tokens_used=tokens)


class StdlibOpenAIHTTPClient:
    """Zero-dependency stdlib HTTP client for any OpenAI-compatible /v1/chat/completions server."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        max_tokens: int = 64,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "not-set")
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMOutput:
        payload = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or [{}]
        content = strip_reasoning_tags(str((choices[0].get("message") or {}).get("content", "")))
        usage = data.get("usage") or {}
        tokens = int(usage.get("total_tokens") or (len(user_prompt.split()) + len(content.split())))
        return LLMOutput(text=content, tokens_used=tokens)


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
