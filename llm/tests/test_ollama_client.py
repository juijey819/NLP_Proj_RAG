"""Deterministic unit tests for OllamaSettings and OllamaClient."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

import httpx

from llm.config import OllamaSettings
from llm.ollama_client import (
    ChatMessage,
    ChatRequest,
    MockLLMProvider,
    OllamaClient,
    OllamaConnectionError,
    OllamaModelMissingError,
)


class OllamaSettingsTests(unittest.TestCase):
    def test_from_env_file_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "# comment",
                        "OLLAMA_BASE_URL=https://demo.trycloudflare.com/",
                        "OLLAMA_CHAT_MODEL='qwen3:8b'",
                        "OLLAMA_REASONING_MODEL=gemma4:26b",
                        "OLLAMA_EMBED_MODEL=bge-m3:567m",
                        "OLLAMA_EMBED_DIMENSIONS=1024",
                        "OLLAMA_NUM_CTX=16384",
                    ]
                ),
                encoding="utf-8",
            )
            settings = OllamaSettings.from_env(env_file)
            self.assertEqual(settings.base_url, "https://demo.trycloudflare.com")
            self.assertEqual(settings.chat_model, "qwen3:8b")
            self.assertEqual(settings.reasoning_model, "gemma4:26b")
            self.assertEqual(settings.embed_model, "bge-m3:567m")
            self.assertEqual(settings.embed_dimensions, 1024)
            self.assertEqual(settings.num_ctx, 16384)

    def test_default_settings_locked_to_qwen3_8b(self) -> None:
        settings = OllamaSettings()
        self.assertEqual(settings.chat_model, "qwen3:8b")
        self.assertEqual(settings.reasoning_model, "qwen3:8b")
        self.assertEqual(settings.embed_model, "qwen3-embedding:0.6b")

    def test_invalid_url_rejected(self) -> None:
        with self.assertRaises(ValueError):
            OllamaSettings(base_url="ftp://localhost:11434")


class OllamaClientTests(unittest.TestCase):
    def test_chat_json_and_usage(self) -> None:
        captured: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "model": "gemma4:26b",
                    "done_reason": "stop",
                    "load_duration": 500_000_000,
                    "prompt_eval_count": 200,
                    "prompt_eval_duration": 2_000_000_000,
                    "eval_count": 50,
                    "eval_duration": 1_000_000_000,
                    "total_duration": 3_500_000_000,
                    "message": {
                        "role": "assistant",
                        "content": '{"total_aset": 1533763445}',
                        "thinking": "",
                    },
                },
            )

        settings = OllamaSettings(base_url="http://localhost:11434", chat_model="gemma4:26b")
        with OllamaClient(settings, transport=httpx.MockTransport(handler)) as client:
            resp = client.chat(
                ChatRequest(
                    messages=[ChatMessage(role="user", content="Ambil total aset")],
                    response_format="json",
                    think=False,
                )
            )
        self.assertEqual(resp.model, "gemma4:26b")
        self.assertEqual(captured[0]["keep_alive"], -1)
        self.assertEqual(json.loads(resp.content)["total_aset"], 1533763445)
        self.assertEqual(resp.usage.eval_tok_s, 50.0)
        self.assertEqual(resp.usage.prompt_tok_s, 100.0)
        self.assertEqual(captured[0]["options"]["num_ctx"], 16384)
        self.assertIs(captured[0]["think"], False)

    def test_think_unsupported_retries_without_think(self) -> None:
        attempts: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            attempts.append(body)
            if "think" in body:
                return httpx.Response(400, json={"error": "model does not support thinking"})
            return httpx.Response(200, json={"model": "qwen2.5:7b", "message": {"content": "ok"}})

        settings = OllamaSettings(chat_model="qwen2.5:7b")
        with OllamaClient(settings, transport=httpx.MockTransport(handler)) as client:
            resp = client.chat(ChatRequest(messages=[ChatMessage(role="user", content="hi")], think=False))
        self.assertEqual(len(attempts), 2)
        self.assertNotIn("think", attempts[1])
        self.assertFalse(resp.thinking_supported)
        self.assertEqual(resp.content, "ok")

    def test_tool_calls_parsing_dict_and_json_str(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:8b",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "get_metric", "arguments": {"ticker": "BBCA"}}},
                            {"function": {"name": "get_calk", "arguments": '{"note": 14}'}},
                        ],
                    },
                },
            )

        with OllamaClient(OllamaSettings(), transport=httpx.MockTransport(handler)) as client:
            resp = client.chat(ChatRequest(messages=[ChatMessage(role="user", content="cek")]))
        self.assertEqual(len(resp.tool_calls), 2)
        self.assertEqual(resp.tool_calls[0].arguments, {"ticker": "BBCA"})
        self.assertEqual(resp.tool_calls[1].arguments, {"note": 14})

    def test_missing_model_raises_explicit_error_no_silent_fallback(self) -> None:
        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"error": "model 'qwen3:99b' not found"})

        with OllamaClient(OllamaSettings(), transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(OllamaModelMissingError):
                client.chat(ChatRequest(model="qwen3:99b", messages=[ChatMessage(role="user", content="hi")]))

    def test_transient_503_retry_succeeds(self) -> None:
        calls = {"n": 0}

        def handler(_: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503, text="tunnel temporarily unavailable")
            return httpx.Response(200, json={"model": "qwen3:8b", "message": {"content": "ready"}})

        settings = OllamaSettings(max_retries=2)
        with OllamaClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
            resp = client.chat(ChatRequest(messages=[ChatMessage(role="user", content="ping")]))
        self.assertEqual(calls["n"], 2)
        self.assertEqual(resp.content, "ready")

    def test_connection_error_exhausts_retries(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        settings = OllamaSettings(max_retries=1)
        with OllamaClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
            with self.assertRaises(OllamaConnectionError):
                client.chat(ChatRequest(messages=[ChatMessage(role="user", content="ping")]))

    def test_stream_chat_events(self) -> None:
        ndjson = "\n".join(
            [
                json.dumps({"model": "qwen3:8b", "message": {"thinking": "cek"}, "done": False}),
                json.dumps({"model": "qwen3:8b", "message": {"content": "Laba "}, "done": False}),
                json.dumps({"model": "qwen3:8b", "message": {"content": "naik"}, "done": False}),
                json.dumps({"model": "qwen3:8b", "message": {}, "done": True, "eval_count": 2, "eval_duration": 1_000_000_000}),
            ]
        ).encode("utf-8")

        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=ndjson)

        with OllamaClient(OllamaSettings(), transport=httpx.MockTransport(handler)) as client:
            events = list(client.stream_chat(ChatRequest(messages=[ChatMessage(role="user", content="hi")], think=True)))
        self.assertEqual([(e.kind, e.delta) for e in events[:3]], [("thinking", "cek"), ("content", "Laba "), ("content", "naik")])
        self.assertEqual(events[-1].kind, "done")
        self.assertEqual(events[-1].usage.eval_tok_s, 2.0)

        cancel = threading.Event()
        collected = []
        with OllamaClient(OllamaSettings(), transport=httpx.MockTransport(handler)) as client:
            for ev in client.stream_chat(
                ChatRequest(messages=[ChatMessage(role="user", content="hi")], think=True),
                cancel_event=cancel,
            ):
                collected.append(ev.delta)
                if ev.delta == "Laba ":
                    cancel.set()
        self.assertEqual(collected, ["cek", "Laba "])

    def test_embed_and_health_check(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/embed":
                body = json.loads(request.content.decode("utf-8"))
                return httpx.Response(200, json={"embeddings": [[0.1, 0.2] for _ in body["input"]]})
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200, json={"models": [{"name": "qwen3:8b"}, {"name": "qwen3-embedding:0.6b"}]}
                )
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": [{"name": "qwen3:8b", "size": 5200000000, "size_vram": 5200000000, "context_length": 16384}]})
            return httpx.Response(404)

        with OllamaClient(OllamaSettings(), transport=httpx.MockTransport(handler)) as client:
            vecs = client.embed(["doc1", "doc2"])
            health = client.health_check()
        self.assertEqual(len(vecs), 2)
        self.assertTrue(health["chat_model_ready"])
        self.assertTrue(health["embed_model_ready"])

    def test_mock_provider(self) -> None:
        mock = MockLLMProvider()
        resp = mock.chat(ChatRequest(messages=[ChatMessage(role="user", content="test")]))
        self.assertIn("TIDAK TERSEDIA", resp.content)
        self.assertEqual(len(mock.embed(["a", "b"])[0]), 8)


if __name__ == "__main__":
    unittest.main()
