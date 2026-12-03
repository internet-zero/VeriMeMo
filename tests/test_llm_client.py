"""Deterministic mock HTTP tests for OllamaChatClient and StdlibOpenAIHTTPClient."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from rtv.eval.live_llm import select_stratified_dynahop_subset
from rtv.data.dynahop220 import build_dynahop_220_benchmark
from rtv.llm.client import OllamaChatClient, StdlibOpenAIHTTPClient, strip_reasoning_tags


class _MockLLMHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/chat":
            resp = {
                "model": body.get("model", "qwen3.8:27b"),
                "message": {"role": "assistant", "content": "<think>reasoning</think>2,500 req/min"},
                "prompt_eval_count": 85,
                "eval_count": 7,
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/v1/chat/completions":
            resp = {
                "choices": [{"message": {"content": "15 seconds"}}],
                "usage": {"total_tokens": 64},
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class TestStdlibHTTPClients(unittest.TestCase):
    def setUp(self) -> None:
        self.server = HTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_ollama_chat_client_parses_tokens_and_strips_think_tags(self) -> None:
        client = OllamaChatClient(model="qwen3.8:27b", base_url=f"http://127.0.0.1:{self.port}")
        out = client.complete("System", "What is the rate limit?")
        self.assertEqual(out.text, "2,500 req/min")
        self.assertEqual(out.tokens_used, 92)

    def test_stdlib_openai_http_client(self) -> None:
        client = StdlibOpenAIHTTPClient(
            model="qwen3.8:27b",
            base_url=f"http://127.0.0.1:{self.port}/v1",
            api_key="test-key",
        )
        out = client.complete("System", "What is the timeout?")
        self.assertEqual(out.text, "15 seconds")
        self.assertEqual(out.tokens_used, 64)

    def test_stratified_subset_balance(self) -> None:
        dyn = build_dynahop_220_benchmark(distractor_multiplier=1)
        sub = select_stratified_dynahop_subset(dyn.questions)
        self.assertEqual(len(sub), 36)
        splits = {sp: sum(1 for q in sub if q.split == sp) for sp in ("static", "edited", "added", "deleted")}
        self.assertEqual(splits, {"static": 12, "edited": 10, "added": 7, "deleted": 7})
        self.assertEqual(strip_reasoning_tags("<think>abc\ndef</think> 42 MB "), "42 MB")


if __name__ == "__main__":
    unittest.main()
