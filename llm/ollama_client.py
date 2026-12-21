"""Provider-neutral Ollama HTTP client and deterministic mock provider."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import threading
import time
from typing import Any, Callable, Iterator, Protocol, Sequence

import httpx

from llm.config import OllamaSettings


class OllamaError(RuntimeError):
    """Base error for Ollama inference or embedding failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the Ollama endpoint cannot be reached or times out."""


class OllamaModelMissingError(OllamaError):
    """Raised when the requested model is not pulled on the Ollama server."""


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    tool_calls: list["ToolCall"] = field(default_factory=list)
    tool_name: str | None = None

    def to_payload(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_name:
            data["tool_name"] = self.tool_name
        if self.tool_calls:
            data["tool_calls"] = [
                {"function": {"name": tc.name, "arguments": tc.arguments}}
                for tc in self.tool_calls
            ]
        return data


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    load_ms: float = 0.0
    prompt_eval_ms: float = 0.0
    eval_ms: float = 0.0
    total_ms: float = 0.0
    eval_tok_s: float | None = None
    prompt_tok_s: float | None = None


@dataclass(frozen=True)
class ChatRequest:
    messages: Sequence[ChatMessage]
    model: str | None = None
    temperature: float = 0.0
    num_ctx: int | None = None
    max_tokens: int | None = 1024
    seed: int | None = None
    think: bool | None = False
    response_format: str | dict[str, Any] | None = None
    tools: Sequence[dict[str, Any]] | None = None
    keep_alive: str | None = None


@dataclass(frozen=True)
class ChatResponse:
    model: str
    content: str
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    done_reason: str = ""
    usage: UsageStats = field(default_factory=UsageStats)
    thinking_supported: bool = True


@dataclass(frozen=True)
class StreamEvent:
    kind: str  # "thinking" | "content" | "tool_calls" | "done"
    delta: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: UsageStats | None = None
    model: str = ""


class LLMProvider(Protocol):
    """Provider-neutral contract consumed by research orchestration."""

    def chat(self, request: ChatRequest) -> ChatResponse: ...
    def stream_chat(self, request: ChatRequest) -> Iterator[StreamEvent]: ...
    def embed(
        self,
        texts: str | Sequence[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> list[list[float]]: ...
    def health_check(self) -> dict[str, Any]: ...


def _parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
    if not raw_calls:
        return []
    parsed: list[ToolCall] = []
    for item in raw_calls:
        fn = item.get("function", {}) if isinstance(item, dict) else {}
        name = str(fn.get("name", ""))
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if name:
            parsed.append(ToolCall(name=name, arguments=args))
    return parsed


def _usage_from_payload(data: dict[str, Any]) -> UsageStats:
    prompt_tokens = int(data.get("prompt_eval_count") or 0)
    completion_tokens = int(data.get("eval_count") or 0)
    load_ns = int(data.get("load_duration") or 0)
    prompt_ns = int(data.get("prompt_eval_duration") or 0)
    eval_ns = int(data.get("eval_duration") or 0)
    total_ns = int(data.get("total_duration") or 0)
    return UsageStats(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        load_ms=round(load_ns / 1e6, 2),
        prompt_eval_ms=round(prompt_ns / 1e6, 2),
        eval_ms=round(eval_ns / 1e6, 2),
        total_ms=round(total_ns / 1e6, 2),
        eval_tok_s=round(completion_tokens / (eval_ns / 1e9), 2) if eval_ns > 0 else None,
        prompt_tok_s=round(prompt_tokens / (prompt_ns / 1e9), 2) if prompt_ns > 0 else None,
    )


_RETRYABLE_STATUS_CODES = {429, 502, 503, 504}


def _normalize_keep_alive(value: str | int) -> str | int:
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("-") and s[1:].isdigit() or s.isdigit():
            return int(s)
    return value


class OllamaClient:
    """Synchronous HTTP client for local or Kaggle-tunneled Ollama instances."""

    def __init__(
        self,
        settings: OllamaSettings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or OllamaSettings.from_env()
        self._sleep = sleep_fn
        self._transport = transport
        self._lock = threading.Lock()
        self._client = self._make_client(self.settings)

    def _make_client(self, settings: OllamaSettings) -> httpx.Client:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if settings.api_key:
            headers["Authorization"] = f"Bearer {settings.api_key}"
        return httpx.Client(
            base_url=settings.base_url,
            headers=headers,
            timeout=httpx.Timeout(settings.timeout_seconds, connect=15.0),
            transport=self._transport,
        )

    def update_base_url(self, new_base_url: str) -> None:
        """Hot-swap the backing Ollama endpoint URL safely without restarting callers."""
        clean = new_base_url.strip().rstrip("/")
        if not clean:
            return
        with self._lock:
            if self.settings.base_url == clean:
                return
            next_settings = replace(self.settings, base_url=clean)
            next_client = self._make_client(next_settings)
            old_client = self._client
            self.settings = next_settings
            self._client = next_client
            old_client.close()

    def close(self) -> None:
        with self._lock:
            self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _build_chat_payload(self, request: ChatRequest, *, stream: bool, include_think: bool) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": request.temperature,
            "num_ctx": request.num_ctx or self.settings.num_ctx,
        }
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.seed is not None:
            options["seed"] = request.seed

        payload: dict[str, Any] = {
            "model": request.model or self.settings.chat_model,
            "messages": [m.to_payload() for m in request.messages],
            "stream": stream,
            "options": options,
            "keep_alive": _normalize_keep_alive(
                request.keep_alive if request.keep_alive is not None else self.settings.keep_alive
            ),
        }
        if include_think and request.think is not None:
            payload["think"] = request.think
        if request.response_format is not None:
            payload["format"] = request.response_format
        if request.tools:
            payload["tools"] = list(request.tools)
        return payload

    def _request_with_retry(self, method: str, path: str, json_body: dict[str, Any] | None = None) -> httpx.Response:
        last_exc: Exception | None = None
        attempts = self.settings.max_retries + 1
        for attempt in range(attempts):
            try:
                resp = self._client.request(method, path, json=json_body)
            except httpx.RequestError as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    self._sleep(min(2.0 ** attempt * 0.5, 4.0))
                    continue
                raise OllamaConnectionError(
                    f"Cannot reach Ollama at {self.settings.base_url}{path}: {exc}"
                ) from exc

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                self._sleep(min(2.0 ** attempt * 0.5, 4.0))
                continue
            return resp
        raise OllamaConnectionError(f"Ollama request failed after retries: {last_exc}")

    def _raise_for_status(self, resp: httpx.Response, model: str) -> None:
        if resp.is_success:
            return
        body = resp.text
        if resp.status_code == 404 or "not found" in body.lower():
            raise OllamaModelMissingError(
                f"Model {model!r} is not installed on {self.settings.base_url}. Run `ollama pull {model}` first."
            )
        raise OllamaError(f"Ollama HTTP {resp.status_code} for {model!r}: {body}")

    def chat(self, request: ChatRequest) -> ChatResponse:
        model = request.model or self.settings.chat_model
        payload = self._build_chat_payload(request, stream=False, include_think=True)
        resp = self._request_with_retry("POST", "/api/chat", payload)
        thinking_supported = True

        if resp.status_code == 400 and "does not support thinking" in resp.text.lower() and "think" in payload:
            thinking_supported = False
            payload = self._build_chat_payload(request, stream=False, include_think=False)
            resp = self._request_with_retry("POST", "/api/chat", payload)

        self._raise_for_status(resp, model)
        data = resp.json()
        msg = data.get("message") or {}
        return ChatResponse(
            model=str(data.get("model") or model),
            content=str(msg.get("content") or ""),
            thinking=str(msg.get("thinking") or ""),
            tool_calls=_parse_tool_calls(msg.get("tool_calls")),
            done_reason=str(data.get("done_reason") or ""),
            usage=_usage_from_payload(data),
            thinking_supported=thinking_supported,
        )

    def stream_chat(
        self,
        request: ChatRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamEvent]:
        model = request.model or self.settings.chat_model
        payload = self._build_chat_payload(request, stream=True, include_think=True)

        def _open_and_stream(body: dict[str, Any]) -> Iterator[StreamEvent]:
            try:
                with self._client.stream("POST", "/api/chat", json=body) as resp:
                    if resp.status_code == 400 and "think" in body:
                        err_txt = resp.read().decode("utf-8", errors="replace")
                        if "does not support thinking" in err_txt.lower():
                            raise _UnsupportedThinkError()
                        raise OllamaError(f"Ollama HTTP 400 for {model!r}: {err_txt}")
                    if not resp.is_success:
                        err_txt = resp.read().decode("utf-8", errors="replace")
                        if resp.status_code == 404 or "not found" in err_txt.lower():
                            raise OllamaModelMissingError(
                                f"Model {model!r} is not installed on {self.settings.base_url}."
                            )
                        raise OllamaError(f"Ollama HTTP {resp.status_code} for {model!r}: {err_txt}")

                    for line in resp.iter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        if not line:
                            continue
                        chunk = json.loads(line)
                        msg = chunk.get("message") or {}
                        if msg.get("thinking"):
                            yield StreamEvent(kind="thinking", delta=str(msg["thinking"]), model=model)
                        if msg.get("content"):
                            yield StreamEvent(kind="content", delta=str(msg["content"]), model=model)
                        tcalls = _parse_tool_calls(msg.get("tool_calls"))
                        if tcalls:
                            yield StreamEvent(kind="tool_calls", tool_calls=tcalls, model=model)
                        if chunk.get("done"):
                            yield StreamEvent(
                                kind="done",
                                usage=_usage_from_payload(chunk),
                                model=str(chunk.get("model") or model),
                            )
            except httpx.RequestError as exc:
                raise OllamaConnectionError(
                    f"Stream connection failed for {self.settings.base_url}: {exc}"
                ) from exc

        try:
            yield from _open_and_stream(payload)
        except _UnsupportedThinkError:
            fallback_payload = self._build_chat_payload(request, stream=True, include_think=False)
            yield from _open_and_stream(fallback_payload)

    def embed(
        self,
        texts: str | Sequence[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> list[list[float]]:
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            return []
        target_model = model or self.settings.embed_model
        payload: dict[str, Any] = {
            "model": target_model,
            "input": items,
            "keep_alive": _normalize_keep_alive(self.settings.keep_alive),
        }
        effective_dim = dimensions if dimensions is not None else self.settings.embed_dimensions
        if effective_dim is not None and "qwen3-embedding" in target_model:
            payload["dimensions"] = effective_dim

        resp = self._request_with_retry("POST", "/api/embed", payload)
        self._raise_for_status(resp, target_model)
        embeddings = resp.json().get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(items):
            raise OllamaError(
                f"Expected {len(items)} embeddings from {target_model!r}, got {type(embeddings).__name__}"
            )
        return embeddings

    def health_check(self) -> dict[str, Any]:
        tags_resp = self._request_with_retry("GET", "/api/tags")
        self._raise_for_status(tags_resp, self.settings.chat_model)
        ps_resp = self._request_with_retry("GET", "/api/ps")
        ps_data = ps_resp.json() if ps_resp.is_success else {"models": []}
        installed = [m.get("name") for m in tags_resp.json().get("models", []) if isinstance(m, dict)]
        loaded = [
            {
                "name": m.get("name"),
                "size_bytes": m.get("size"),
                "size_vram_bytes": m.get("size_vram"),
                "context_length": m.get("context_length"),
            }
            for m in ps_data.get("models", [])
            if isinstance(m, dict)
        ]
        return {
            "ok": True,
            "base_url": self.settings.base_url,
            "installed_models": installed,
            "loaded_models": loaded,
            "chat_model_ready": self.settings.chat_model in installed,
            "embed_model_ready": self.settings.embed_model in installed,
        }


class _UnsupportedThinkError(Exception):
    """Internal control-flow signal when a model rejects Ollama's `think` field."""


class MockLLMProvider:
    """Deterministic offline provider for unit and evaluation-harness tests."""

    def __init__(
        self,
        responses: Sequence[ChatResponse] | None = None,
        embed_dim: int = 8,
    ) -> None:
        self._responses = list(responses or [])
        self._idx = 0
        self._embed_dim = embed_dim
        self.recorded_requests: list[ChatRequest] = []

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.recorded_requests.append(request)
        if self._idx < len(self._responses):
            resp = self._responses[self._idx]
            self._idx += 1
            return resp
        return ChatResponse(
            model=request.model or "mock-qwen3",
            content="TIDAK TERSEDIA (mock response)",
            done_reason="stop",
        )

    def stream_chat(self, request: ChatRequest) -> Iterator[StreamEvent]:
        resp = self.chat(request)
        if resp.thinking:
            yield StreamEvent(kind="thinking", delta=resp.thinking, model=resp.model)
        if resp.content:
            yield StreamEvent(kind="content", delta=resp.content, model=resp.model)
        if resp.tool_calls:
            yield StreamEvent(kind="tool_calls", tool_calls=resp.tool_calls, model=resp.model)
        yield StreamEvent(kind="done", usage=resp.usage, model=resp.model)

    def embed(
        self,
        texts: str | Sequence[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> list[list[float]]:
        items = [texts] if isinstance(texts, str) else list(texts)
        dim = dimensions or self._embed_dim
        return [[float((i + j) % 7) / 10.0 for j in range(dim)] for i, _ in enumerate(items)]

    def health_check(self) -> dict[str, Any]:
        return {"ok": True, "base_url": "mock://local", "installed_models": ["mock-qwen3"], "loaded_models": []}
