"""Environment configuration for local or Kaggle-hosted Ollama endpoints."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


def load_dotenv_file(dotenv_path: Path | str) -> dict[str, str]:
    """Parse key=value pairs from a .env file without mutating process env."""
    path = Path(dotenv_path)
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def _parse_int(value: str, name: str, minimum: int) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _parse_float(value: str, name: str, minimum: float) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


@dataclass(frozen=True)
class OllamaSettings:
    """Validated runtime settings separating generation and embedding models."""

    base_url: str = "http://127.0.0.1:11434"
    api_key: str = ""
    chat_model: str = "qwen3:8b"
    reasoning_model: str = "qwen3:8b"
    embed_model: str = "qwen3-embedding:0.6b"
    embed_dimensions: int | None = 1024
    num_ctx: int = 16384
    keep_alive: str = "-1"
    timeout_seconds: float = 120.0
    max_retries: int = 2

    def __post_init__(self) -> None:
        normalized = self.base_url.strip().rstrip("/")
        parsed = urlparse(normalized)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid OLLAMA_BASE_URL: {self.base_url!r}")
        object.__setattr__(self, "base_url", normalized)
        if self.num_ctx < 512:
            raise ValueError(f"num_ctx must be >= 512, got {self.num_ctx}")
        if self.timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {self.timeout_seconds}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.embed_dimensions is not None and self.embed_dimensions <= 0:
            raise ValueError(f"embed_dimensions must be > 0, got {self.embed_dimensions}")
        if not self.chat_model.strip():
            raise ValueError("chat_model must be non-empty")
        if not self.embed_model.strip():
            raise ValueError("embed_model must be non-empty")

    @classmethod
    def from_env(cls, dotenv_path: Path | str | None = ".env") -> "OllamaSettings":
        """Build settings from process env, falling back to an optional .env file."""
        file_env = load_dotenv_file(dotenv_path) if dotenv_path else {}

        def get(key: str, default: str = "") -> str:
            if key in os.environ and os.environ[key] != "":
                return os.environ[key]
            return file_env.get(key, default)

        dim_raw = get("OLLAMA_EMBED_DIMENSIONS", "1024").strip()
        embed_dim = _parse_int(dim_raw, "OLLAMA_EMBED_DIMENSIONS", 1) if dim_raw else None

        return cls(
            base_url=get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            api_key=get("OLLAMA_API_KEY", ""),
            chat_model=get("OLLAMA_CHAT_MODEL", "qwen3:8b"),
            reasoning_model=get("OLLAMA_REASONING_MODEL", "qwen3:8b"),
            embed_model=get("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b"),
            embed_dimensions=embed_dim,
            num_ctx=_parse_int(get("OLLAMA_NUM_CTX", "16384"), "OLLAMA_NUM_CTX", 512),
            keep_alive=get("OLLAMA_KEEP_ALIVE", "-1"),
            timeout_seconds=_parse_float(get("OLLAMA_TIMEOUT_SECONDS", "120"), "OLLAMA_TIMEOUT_SECONDS", 1.0),
            max_retries=_parse_int(get("OLLAMA_MAX_RETRIES", "2"), "OLLAMA_MAX_RETRIES", 0),
        )
