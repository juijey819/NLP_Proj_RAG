"""Security helpers for rate limiting, concurrency caps, proxy auth, signed PDF links, and env checks."""

from __future__ import annotations

from collections import deque
import hashlib
import hmac
import os
from pathlib import Path
import threading
import time
from typing import Callable

from fastapi import Request

from llm import load_dotenv_file


def read_config_value(name: str, default: str = "", *, dotenv_path: Path | None = None) -> str:
    """Read config value from process env first, falling back to optional .env file."""
    env_val = os.getenv(name)
    if env_val is not None and env_val != "":
        return env_val.strip()
    if dotenv_path is not None and dotenv_path.is_file():
        val = load_dotenv_file(dotenv_path).get(name, "")
        if val != "":
            return val.strip()
    return default


def read_bool_config(name: str, default: bool = False, *, dotenv_path: Path | None = None) -> bool:
    raw = read_config_value(name, "1" if default else "0", dotenv_path=dotenv_path).lower()
    return raw in ("1", "true", "yes", "on")


def read_int_config(
    name: str,
    default: int,
    *,
    minimum: int = 0,
    maximum: int = 100_000,
    dotenv_path: Path | None = None,
) -> int:
    raw = read_config_value(name, str(default), dotenv_path=dotenv_path)
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, parsed))


def parse_cors_origins(*, dotenv_path: Path | None = None) -> list[str]:
    """Build explicit non-wildcard CORS origin list from env config."""
    origins: list[str] = ["http://127.0.0.1:3000", "http://localhost:3000"]
    pub_url = read_config_value("IDX_PUBLIC_FRONTEND_URL", "", dotenv_path=dotenv_path).rstrip("/")
    if pub_url.startswith(("http://", "https://")) and pub_url not in origins:
        origins.append(pub_url)
    extra = read_config_value("IDX_CORS_ORIGINS", "", dotenv_path=dotenv_path)
    for item in extra.split(","):
        cand = item.strip().rstrip("/")
        if cand and cand != "*" and cand.startswith(("http://", "https://")) and cand not in origins:
            origins.append(cand)
    return origins


def verify_secret_header(provided: str | None, expected: str) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.strip(), expected)


def sign_pdf_token(filing_id: str, expires_at: int, secret: str) -> str:
    msg = f"{filing_id.upper()}:{expires_at}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_pdf_token(
    filing_id: str,
    exp_raw: str | None,
    sig_raw: str | None,
    secret: str,
    *,
    now: int | None = None,
) -> bool:
    if not secret:
        return True
    if not exp_raw or not sig_raw:
        return False
    try:
        exp = int(exp_raw)
    except ValueError:
        return False
    cur = int(time.time()) if now is None else now
    if exp < cur or exp > cur + 3600:
        return False
    expected = sign_pdf_token(filing_id, exp, secret)
    return hmac.compare_digest(sig_raw.strip().lower(), expected)


def extract_client_ip(request: Request, *, trust_forwarded: bool) -> str:
    """Resolve client IP without trusting spoofable X-Forwarded-For on untrusted hops."""
    if trust_forwarded:
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            first = xff.split(",")[0].strip()[:64]
            if first:
                return first
        xri = request.headers.get("x-real-ip", "").strip()[:64]
        if xri:
            return xri
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


class SlidingWindowRateLimiter:
    """Thread-safe bounded-memory sliding-window rate limiter per client key."""

    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        max_buckets: int = 4096,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window_seconds = float(window_seconds)
        self.max_buckets = max(16, int(max_buckets))
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str, limit: int) -> tuple[bool, int]:
        """Record a hit if below limit; return (allowed, retry_after_seconds)."""
        if limit <= 0:
            return True, 0
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.get(key)
            if bucket is None:
                if len(self._hits) >= self.max_buckets:
                    self._prune_expired(cutoff)
                    if len(self._hits) >= self.max_buckets:
                        oldest_key = next(iter(self._hits))
                        del self._hits[oldest_key]
                bucket = deque()
                self._hits[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, int((bucket[0] + self.window_seconds) - now) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def _prune_expired(self, cutoff: float) -> None:
        stale = [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]
        for k in stale:
            del self._hits[k]
