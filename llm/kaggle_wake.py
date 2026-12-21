"""On-demand Kaggle notebook wake, encrypted URL auto-sync, heartbeat lease, and shutdown."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, Callable

import httpx

DEFAULT_KERNEL_USER = "ahnafsega"
DEFAULT_KERNEL_SLUG = "indofundamental-ollama-runtime"
LEASE_TTL_SECONDS = 0  # Disabled by default; stopped manually via Web UI / /_idx/shutdown
HEARTBEAT_INTERVAL_SECONDS = 45.0

logger = logging.getLogger("idxfundamental.kaggle")


def read_kaggle_config(env_path: Path | None = None) -> dict[str, str]:
    """Read Kaggle token & kernel target from environment / .env without hardcoding secrets."""
    cfg = {
        "token": os.getenv("KAGGLE_API_TOKEN", "").strip(),
        "user": os.getenv("KAGGLE_KERNEL_USER", DEFAULT_KERNEL_USER).strip() or DEFAULT_KERNEL_USER,
        "slug": os.getenv("KAGGLE_KERNEL_SLUG", DEFAULT_KERNEL_SLUG).strip() or DEFAULT_KERNEL_SLUG,
        "static_url": os.getenv("OLLAMA_STATIC_TUNNEL", "").strip(),
        "chat_model": os.getenv("OLLAMA_CHAT_MODEL", "qwen3:8b").strip() or "qwen3:8b",
        "num_ctx": os.getenv("OLLAMA_NUM_CTX", "16384").strip() or "16384",
    }
    if env_path and env_path.is_file():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == "KAGGLE_API_TOKEN" and not cfg["token"]:
                cfg["token"] = v
            elif k == "KAGGLE_KERNEL_USER" and v:
                cfg["user"] = v
            elif k == "KAGGLE_KERNEL_SLUG" and v:
                cfg["slug"] = v
            elif k == "OLLAMA_STATIC_TUNNEL" and v:
                cfg["static_url"] = v
            elif k == "OLLAMA_CHAT_MODEL" and v:
                cfg["chat_model"] = v
            elif k == "OLLAMA_NUM_CTX" and v:
                cfg["num_ctx"] = v
    return cfg


def update_dotenv_value(env_path: Path, key: str, value: str | None) -> None:
    """Persist or clear a single key=value entry in .env while preserving unrelated lines."""
    clean = (value or "").strip()
    if not env_path.exists():
        if clean:
            env_path.write_text(f"{key}={clean}\n", encoding="utf-8")
        return
    lines = env_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    replaced = False
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for line in lines:
        if pattern.match(line):
            if clean:
                out.append(f"{key}={clean}")
            replaced = True
        else:
            out.append(line)
    if clean and not replaced:
        out.insert(0, f"{key}={clean}")
    env_path.write_text(("\n".join(out) + "\n") if out else "", encoding="utf-8")


def update_dotenv_base_url(env_path: Path, new_url: str) -> None:
    """Persist updated OLLAMA_BASE_URL to .env safely while preserving unrelated lines."""
    clean = new_url.strip().rstrip("/")
    if not clean:
        return
    update_dotenv_value(env_path, "OLLAMA_BASE_URL", clean)


def _keystream(secret_hex: str, nonce_hex: str, nbytes: int) -> bytes:
    buf = bytearray()
    counter = 0
    while len(buf) < nbytes:
        digest = hashlib.sha256(f"{secret_hex}|{nonce_hex}|{counter}".encode("utf-8")).digest()
        buf.extend(digest)
        counter += 1
    return bytes(buf[:nbytes])


def seal_url(url: str, secret_hex: str, session_id: str) -> dict[str, str]:
    """Encrypt & HMAC-authenticate a tunnel URL with a single-use session secret (stdlib only)."""
    nonce_hex = secrets.token_hex(16)
    pt = url.strip().encode("utf-8")
    ks = _keystream(secret_hex, nonce_hex, len(pt))
    ct = bytes(a ^ b for a, b in zip(pt, ks))
    ct_b64 = base64.urlsafe_b64encode(ct).decode("ascii")
    sig = hmac.new(
        secret_hex.encode("utf-8"),
        f"{session_id}|{nonce_hex}|{ct_b64}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return {"sid": session_id, "nonce": nonce_hex, "ct": ct_b64, "sig": sig}


def open_url(payload: dict[str, Any], secret_hex: str, expected_session_id: str) -> str:
    """Verify HMAC & decrypt sealed tunnel URL payload."""
    if not isinstance(payload, dict) or payload.get("sid") != expected_session_id:
        raise ValueError("Session ID mismatch")
    nonce_hex = str(payload.get("nonce") or "")
    ct_b64 = str(payload.get("ct") or "")
    sig = str(payload.get("sig") or "")
    expected_sig = hmac.new(
        secret_hex.encode("utf-8"),
        f"{expected_session_id}|{nonce_hex}|{ct_b64}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise ValueError("HMAC signature invalid")
    ct = base64.urlsafe_b64decode(ct_b64.encode("ascii"))
    ks = _keystream(secret_hex, nonce_hex, len(ct))
    return bytes(a ^ b for a, b in zip(ct, ks)).decode("utf-8")


# Standalone lease proxy helper also embedded inside Kaggle batch runtime
KAGGLE_PROXY_TEMPLATE = r'''
import base64
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.request

SESSION_ID = __SESSION_ID__
DROP_TOPIC = __DROP_TOPIC__
LEASE_SECRET = __LEASE_SECRET__
CHAT_MODEL = __CHAT_MODEL__
PREWARM_NUM_CTX = __NUM_CTX__
LEASE_TTL_SECONDS = __LEASE_TTL__

STOP_EVENT = threading.Event()
STATE_LOCK = threading.Lock()
LAST_SEEN = time.monotonic()
ACTIVE_REQUESTS = 0


def _touch():
    global LAST_SEEN
    with STATE_LOCK:
        LAST_SEEN = time.monotonic()


def _seal_url(url: str) -> dict:
    nonce = secrets.token_hex(16)
    pt = url.strip().encode("utf-8")
    buf = bytearray()
    ctr = 0
    while len(buf) < len(pt):
        buf.extend(hashlib.sha256(f"{LEASE_SECRET}|{nonce}|{ctr}".encode("utf-8")).digest())
        ctr += 1
    ct = bytes(a ^ b for a, b in zip(pt, bytes(buf[: len(pt)])))
    ct_b64 = base64.urlsafe_b64encode(ct).decode("ascii")
    sig = hmac.new(
        LEASE_SECRET.encode("utf-8"),
        f"{SESSION_ID}|{nonce}|{ct_b64}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return {"sid": SESSION_ID, "nonce": nonce, "ct": ct_b64, "sig": sig}


class LeaseProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _authorized(self) -> bool:
        tok = self.headers.get("X-Idx-Lease", "")
        return bool(tok) and hmac.compare_digest(tok, LEASE_SECRET)

    def _handle_control(self) -> bool:
        self.close_connection = True
        if self.path == "/_idx/ping":
            if not self._authorized():
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True
            _touch()
            body = json.dumps({"ok": True, "sid": SESSION_ID, "model": CHAT_MODEL}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True

        if self.path == "/_idx/heartbeat":
            if not self._authorized():
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True
            _touch()
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True

        if self.path == "/_idx/shutdown":
            if not self._authorized():
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True
            _touch()
            STOP_EVENT.set()
            body = json.dumps({"stopping": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return True
        return False

    def _proxy(self):
        global ACTIVE_REQUESTS
        self.close_connection = True
        if self._handle_control():
            return
        _touch()
        with STATE_LOCK:
            ACTIVE_REQUESTS += 1
        try:
            length = int(self.headers.get("Content-Length") or 0)
            req_body = self.rfile.read(length) if length > 0 else None
            fwd_headers = {}
            for k, v in self.headers.items():
                if k.lower() not in ("host", "content-length", "connection"):
                    fwd_headers[k] = v
            if req_body is not None:
                fwd_headers["Content-Length"] = str(len(req_body))

            conn = http.client.HTTPConnection("127.0.0.1", 11435, timeout=300)
            conn.request(self.command, self.path, body=req_body, headers=fwd_headers)
            resp = conn.getresponse()

            self.send_response(resp.status)
            for k, v in resp.getheaders():
                lk = k.lower()
                if lk in ("transfer-encoding", "connection", "keep-alive"):
                    continue
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()

            while True:
                chunk = resp.read1(1024) if hasattr(resp, "read1") else resp.read(1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
                _touch()
            conn.close()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode("utf-8")
            try:
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            except OSError:
                pass
        finally:
            with STATE_LOCK:
                ACTIVE_REQUESTS = max(0, ACTIVE_REQUESTS - 1)
            _touch()

    def do_GET(self):
        self._proxy()

    def do_POST(self):
        self._proxy()

    def do_HEAD(self):
        self._proxy()

    def do_DELETE(self):
        self._proxy()


def main():
    try:
        gpu_info = subprocess.check_output(
            "nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv",
            shell=True, text=True, stderr=subprocess.STDOUT
        )
        print("GPU_INFO:\n" + gpu_info, flush=True)
    except Exception as exc:
        print("GPU_CHECK_ERR:", exc, flush=True)

    if not shutil.which("ollama"):
        subprocess.run("apt-get update -qq && apt-get install -y -qq zstd pciutils", shell=True, check=True)
        subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)

    os.makedirs("/tmp/ollama_models", exist_ok=True)
    env = os.environ.copy()
    env.update({
        "OLLAMA_HOST": "127.0.0.1:11435",
        "OLLAMA_ORIGINS": "*",
        "OLLAMA_MODELS": "/tmp/ollama_models",
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "q8_0",
        "OLLAMA_KEEP_ALIVE": "-1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_NUM_PARALLEL": "2",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    })
    ollama_log = open("/tmp/ollama_serve.log", "w", encoding="utf-8")
    ollama_proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=ollama_log, stderr=subprocess.STDOUT)

    _local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(30):
        try:
            with _local_opener.open("http://127.0.0.1:11435/api/tags", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(1)
    else:
        raise RuntimeError("Ollama failed to start: " + open("/tmp/ollama_serve.log", errors="replace").read()[-2000:])

    print(f"Pulling {CHAT_MODEL}...", flush=True)
    subprocess.run(["ollama", "pull", CHAT_MODEL], env=env, check=True)

    prewarm_body = json.dumps({
        "model": CHAT_MODEL,
        "stream": False,
        "think": False,
        "keep_alive": -1,
        "options": {"num_ctx": PREWARM_NUM_CTX, "num_predict": 8, "temperature": 0},
        "messages": [{"role": "user", "content": "Balas OK"}],
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11435/api/chat",
        data=prewarm_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _local_opener.open(req, timeout=240) as _:
            pass
    except Exception as exc:
        log_tail = open("/tmp/ollama_serve.log", errors="replace").read()[-3000:]
        print("OLLAMA_LOG_TAIL:\n" + log_tail, flush=True)
        raise RuntimeError(f"Prewarm failed: {exc}") from exc
    print("Model prewarmed cleanly.", flush=True)

    proxy_srv = ThreadingHTTPServer(("127.0.0.1", 11434), LeaseProxyHandler)
    proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    proxy_thread.start()

    if not shutil.which("cloudflared"):
        subprocess.run(
            "curl -fsSL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared",
            shell=True,
            check=True,
        )

    cf_log = open("/tmp/cloudflared.log", "w", encoding="utf-8")
    tunnel_proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", "http://127.0.0.1:11434", "--http-host-header", "127.0.0.1:11434", "--no-autoupdate"],
        stdout=cf_log,
        stderr=subprocess.STDOUT,
    )

    public_url = None
    for _ in range(30):
        time.sleep(1)
        txt = open("/tmp/cloudflared.log", encoding="utf-8", errors="replace").read()
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
        if m:
            public_url = m.group(0)
            break
    if not public_url:
        raise RuntimeError("Failed to extract trycloudflare URL")

    # Wait briefly for Cloudflare edge route propagation before announcing
    for _ in range(12):
        try:
            ping_req = urllib.request.Request(f"{public_url}/_idx/ping", headers={"X-Idx-Lease": LEASE_SECRET})
            with urllib.request.urlopen(ping_req, timeout=4) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(1)

    sealed = json.dumps(_seal_url(public_url)).encode("utf-8")
    for _ in range(3):
        try:
            drop_req = urllib.request.Request(
                f"https://ntfy.sh/{DROP_TOPIC}",
                data=sealed,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(drop_req, timeout=8) as r:
                if 200 <= r.status < 300:
                    break
        except Exception:
            time.sleep(1)

    status_mode = (
        f"idle auto-off {LEASE_TTL_SECONDS}s"
        if LEASE_TTL_SECONDS > 0
        else "manual shutdown via Web UI"
    )
    print(f"Auto-sync tunnel published ({status_mode}).", flush=True)
    _touch()

    try:
        while not STOP_EVENT.is_set():
            time.sleep(2)
            if LEASE_TTL_SECONDS > 0:
                with STATE_LOCK:
                    idle_sec = time.monotonic() - LAST_SEEN
                    busy = ACTIVE_REQUESTS > 0
                if not busy and idle_sec > LEASE_TTL_SECONDS:
                    print(f"Lease expired after {idle_sec:.1f}s idle. Shutting down...", flush=True)
                    break
            if ollama_proc.poll() is not None:
                print("Ollama exited unexpectedly.", flush=True)
                break
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        for proc in (tunnel_proc, ollama_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("Kaggle Ollama server stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
'''


def build_kaggle_notebook_source(
    *,
    session_id: str,
    drop_topic: str,
    lease_secret: str,
    chat_model: str = "qwen3:8b",
    num_ctx: int = 16384,
    lease_ttl_seconds: int = LEASE_TTL_SECONDS,
) -> str:
    """Render an .ipynb JSON document with an embedded heartbeat-leased Ollama server."""
    py_code = (
        KAGGLE_PROXY_TEMPLATE
        .replace("__SESSION_ID__", json.dumps(session_id))
        .replace("__DROP_TOPIC__", json.dumps(drop_topic))
        .replace("__LEASE_SECRET__", json.dumps(lease_secret))
        .replace("__CHAT_MODEL__", json.dumps(chat_model))
        .replace("__NUM_CTX__", str(int(num_ctx)))
        .replace("__LEASE_TTL__", str(int(lease_ttl_seconds)))
    )
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": "# IndoFundamental Managed Ollama Server (Auto-Sync & Lease Shutdown)",
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": py_code,
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    return json.dumps(nb, ensure_ascii=False)


def get_kaggle_status(env_path: Path | None = None) -> dict[str, Any]:
    """Query current Kaggle batch kernel run state via official REST API."""
    cfg = read_kaggle_config(env_path)
    if not cfg["token"]:
        return {
            "configured": False,
            "status": "unconfigured",
            "kernel": f"{cfg['user']}/{cfg['slug']}",
            "static_tunnel": bool(cfg["static_url"]),
        }
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                "https://www.kaggle.com/api/v1/kernels/status",
                params={"userName": cfg["user"], "kernelSlug": cfg["slug"]},
                headers={"Authorization": f"Bearer {cfg['token']}"},
            )
            resp.raise_for_status()
            data = resp.json()
            return {
                "configured": True,
                "status": str(data.get("status") or "unknown").lower(),
                "failure_message": str(data.get("failureMessage") or ""),
                "kernel": f"{cfg['user']}/{cfg['slug']}",
                "static_tunnel": bool(cfg["static_url"]),
            }
    except Exception as exc:
        return {
            "configured": True,
            "status": "error",
            "error": str(exc),
            "kernel": f"{cfg['user']}/{cfg['slug']}",
            "static_tunnel": bool(cfg["static_url"]),
        }


class KaggleSessionManager:
    """Manages on-demand Kaggle startup, encrypted tunnel URL sync, heartbeat keep-alive, and Ctrl+C shutdown."""

    def __init__(
        self,
        *,
        env_path: Path,
        on_url_ready: Callable[[str], None] | None = None,
        persist_env: bool = True,
    ) -> None:
        self.env_path = env_path
        self.on_url_ready = on_url_ready
        self.persist_env = persist_env

        self._lock = threading.Lock()
        self._ready_event = threading.Event()
        self._stop_event = threading.Event()

        self.state: str = "idle"  # idle | checking | waking | ready | stopping | error
        self.detail: str = ""
        self.tunnel_url: str | None = None
        self.session_id: str | None = None
        self.drop_topic: str | None = None
        self.lease_secret: str | None = None
        self.started_at: float | None = None

        self._wake_thread: threading.Thread | None = None
        self._hb_thread: threading.Thread | None = None
        self._last_probe_at: float = 0.0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "detail": self.detail,
                "ready": self.state == "ready",
                "tunnel_url": self.tunnel_url,
                "managed_lease": bool(self.lease_secret),
                "elapsed_sec": round(time.monotonic() - self.started_at, 1) if self.started_at else 0.0,
            }

    def mark_disconnected(self, reason: str = "Sesi GPU Kaggle tidak merespons.") -> None:
        with self._lock:
            if self.state == "ready":
                self.state = "idle"
                self.tunnel_url = None
                self.detail = reason
                self._ready_event.clear()

    def refresh_liveness(self, *, min_interval: float = 15.0) -> dict[str, Any]:
        with self._lock:
            cur_state = self.state
            url = self.tunnel_url
            since_probe = time.monotonic() - self._last_probe_at
        if cur_state != "ready" or not url or since_probe < min_interval:
            return self.snapshot()
        alive = False
        try:
            with httpx.Client(timeout=2.5) as client:
                r = client.get(f"{url}/api/tags")
                alive = r.status_code == 200
        except Exception:
            alive = False
        with self._lock:
            self._last_probe_at = time.monotonic()
            if not alive and self.state == "ready" and self.tunnel_url == url:
                self.state = "idle"
                self.tunnel_url = None
                self.detail = "Sesi Kaggle sebelumnya sudah berhenti."
                self._ready_event.clear()
        return self.snapshot()

    def is_ready(self) -> bool:
        with self._lock:
            return self.state == "ready"

    def _probe_existing_ollama(self, base_url: str, chat_model: str) -> bool:
        clean = base_url.strip().rstrip("/")
        if not clean or "example." in clean:
            return False
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{clean}/api/tags")
                if r.status_code != 200:
                    return False
                names = [m.get("name", "") for m in r.json().get("models", []) if isinstance(m, dict)]
                return not chat_model or any(chat_model == n or n.startswith(chat_model.split(":")[0]) for n in names)
        except Exception:
            return False

    def ensure_started_async(self, *, force_push: bool = False) -> dict[str, Any]:
        with self._lock:
            if (
                self._wake_thread is not None
                and self._wake_thread.is_alive()
                and self.state in ("checking", "waking")
            ):
                return self.snapshot()
            if self.state == "ready" and not force_push:
                return self.snapshot()
            self._stop_event.clear()
            self._ready_event.clear()
            self.state = "checking"
            self.detail = "Memeriksa koneksi LLM…"
            self.started_at = time.monotonic()

            t = threading.Thread(
                target=self._run_lifecycle,
                kwargs={"force_push": force_push},
                daemon=True,
                name="kaggle-wake",
            )
            self._wake_thread = t
            t.start()
        return self.snapshot()

    def _run_lifecycle(self, *, force_push: bool = False) -> None:
        cfg = read_kaggle_config(self.env_path)
        current_url = ""
        saved_secret = os.getenv("KAGGLE_LEASE_SECRET", "").strip()
        if self.env_path.is_file():
            for line in self.env_path.read_text(encoding="utf-8").splitlines():
                if re.match(r"^\s*OLLAMA_BASE_URL\s*=", line):
                    current_url = line.split("=", 1)[1].strip().strip('"').strip("'")
                elif re.match(r"^\s*KAGGLE_LEASE_SECRET\s*=", line) and not saved_secret:
                    saved_secret = line.split("=", 1)[1].strip().strip('"').strip("'")
        if not current_url:
            current_url = os.getenv("OLLAMA_BASE_URL", "").strip()

        if not force_push and current_url and self._probe_existing_ollama(current_url, cfg["chat_model"]):
            with self._lock:
                self.state = "ready"
                self.tunnel_url = current_url
                if saved_secret:
                    self.lease_secret = saved_secret
                self.detail = "Server Ollama sudah aktif."
            if self.on_url_ready:
                self.on_url_ready(current_url)
            self._ready_event.set()
            logger.info("[KAGGLE] Memakai endpoint Ollama aktif: %s", current_url)
            return

        if not cfg["token"]:
            with self._lock:
                self.state = "error"
                self.detail = "KAGGLE_API_TOKEN belum diatur di .env dan Ollama lokal/tunnel tidak aktif."
            self._ready_event.set()
            return

        session_id = secrets.token_hex(8)
        drop_topic = "idxsync-" + secrets.token_hex(16)
        lease_secret = secrets.token_hex(32)
        with self._lock:
            self.state = "waking"
            self.session_id = session_id
            self.drop_topic = drop_topic
            self.lease_secret = lease_secret
            self.tunnel_url = None
            self.detail = "Menyalakan GPU T4x2 di Kaggle dan memuat Qwen3:8b…"

        headers = {"Authorization": f"Bearer {cfg['token']}"}
        try:
            with httpx.Client(timeout=20.0) as client:
                pull_r = client.get(
                    "https://www.kaggle.com/api/v1/kernels/pull",
                    params={"userName": cfg["user"], "kernelSlug": cfg["slug"]},
                    headers=headers,
                )
                meta = dict(pull_r.json().get("metadata") or {}) if pull_r.status_code == 200 else {}

                nb_source = build_kaggle_notebook_source(
                    session_id=session_id,
                    drop_topic=drop_topic,
                    lease_secret=lease_secret,
                    chat_model=cfg["chat_model"],
                    num_ctx=int(cfg["num_ctx"]),
                    lease_ttl_seconds=LEASE_TTL_SECONDS,
                )
                push_payload: dict[str, Any] = {
                    "slug": f"{cfg['user']}/{cfg['slug']}",
                    "newTitle": meta.get("title") or "IndoFundamental Ollama Runtime",
                    "text": nb_source,
                    "language": "python",
                    "kernelType": "notebook",
                    "isPrivate": True,
                    "enableGpu": True,
                    "enableTpu": False,
                    "enableInternet": True,
                    "machineShape": meta.get("machineShape") or "NvidiaTeslaT4",
                    "dockerImagePinningType": "original",
                    "datasetDataSources": meta.get("datasetDataSources") or [],
                    "competitionDataSources": meta.get("competitionDataSources") or [],
                    "kernelDataSources": meta.get("kernelDataSources") or [],
                    "modelDataSources": meta.get("modelDataSources") or [],
                    "categoryIds": meta.get("categoryIds") or [],
                }
                if isinstance(meta.get("id"), int) and meta["id"] > 0:
                    push_payload["id"] = meta["id"]
                logger.info("[KAGGLE] Memicu kernel batch %s/%s (session=%s)…", cfg["user"], cfg["slug"], session_id)
                push_r = client.post("https://www.kaggle.com/api/v1/kernels/push", json=push_payload, headers=headers)
                push_r.raise_for_status()
        except Exception as exc:
            with self._lock:
                self.state = "error"
                self.detail = f"Gagal memicu Kaggle kernel: {exc}"
            self._ready_event.set()
            logger.error("[KAGGLE] Push gagal: %s", exc)
            return

        # Poll rendezvous drop + kernel status until synced or stopped (up to 450s)
        deadline = time.monotonic() + 450.0
        discovered_url: str | None = None
        last_status_poll = 0.0

        with httpx.Client(timeout=10.0) as client:
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                try:
                    poll_r = client.get(
                        f"https://ntfy.sh/{drop_topic}/json",
                        params={"poll": "1", "since": "all"},
                    )
                    if poll_r.status_code == 200 and poll_r.text.strip():
                        for line in reversed(poll_r.text.strip().splitlines()):
                            try:
                                evt = json.loads(line)
                                if evt.get("event") != "message":
                                    continue
                                inner = json.loads(evt.get("message", "{}"))
                                discovered_url = open_url(inner, lease_secret, session_id)
                                break
                            except Exception:
                                continue
                        if discovered_url:
                            break
                except Exception:
                    pass

                now = time.monotonic()
                if now - last_status_poll >= 10.0:
                    last_status_poll = now
                    try:
                        st = client.get(
                            "https://www.kaggle.com/api/v1/kernels/status",
                            params={"userName": cfg["user"], "kernelSlug": cfg["slug"]},
                            headers=headers,
                        ).json()
                        kstate = str(st.get("status") or "").lower()
                        with self._lock:
                            self.detail = f"Menyalakan GPU Kaggle ({kstate or 'booting'}) & menarik Qwen3:8b…"
                        if kstate == "error":
                            msg = st.get("failureMessage") or "Kernel Kaggle berhenti dengan error."
                            with self._lock:
                                self.state = "error"
                                self.detail = str(msg)
                            self._ready_event.set()
                            return
                    except Exception:
                        pass
                self._stop_event.wait(3.0)

        if self._stop_event.is_set():
            with self._lock:
                self.state = "idle"
            self._ready_event.set()
            return

        if not discovered_url:
            with self._lock:
                self.state = "error"
                self.detail = "Waktu tunggu startup Kaggle habis sebelum URL tunnel tersinkron."
            self._ready_event.set()
            return

        # Verify reachable via /_idx/ping (handling short Cloudflare edge propagation)
        ping_ok = False
        with httpx.Client(timeout=6.0) as client:
            for _ in range(15):
                if self._stop_event.is_set():
                    break
                try:
                    pr = client.get(f"{discovered_url}/_idx/ping", headers={"X-Idx-Lease": lease_secret})
                    if pr.status_code == 200:
                        ping_ok = True
                        break
                except Exception:
                    pass
                self._stop_event.wait(1.5)

        if not ping_ok:
            with self._lock:
                self.state = "error"
                self.detail = f"Tunnel {discovered_url} belum merespons verifikasi lease."
            self._ready_event.set()
            return

        if self.persist_env:
            update_dotenv_base_url(self.env_path, discovered_url)
            update_dotenv_value(self.env_path, "KAGGLE_LEASE_SECRET", lease_secret)
        os.environ["OLLAMA_BASE_URL"] = discovered_url
        os.environ["KAGGLE_LEASE_SECRET"] = lease_secret

        if self.on_url_ready:
            self.on_url_ready(discovered_url)

        with self._lock:
            self.tunnel_url = discovered_url
            self.state = "ready"
            self.detail = "Qwen3:8b aktif di Kaggle GPU dan tersinkron otomatis."
        self._ready_event.set()
        logger.info("[KAGGLE] Sinkronisasi sukses: %s", discovered_url)

        if LEASE_TTL_SECONDS > 0:
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True, name="kaggle-heartbeat")
            self._hb_thread.start()

    def _heartbeat_loop(self) -> None:
        with httpx.Client(timeout=6.0) as client:
            while not self._stop_event.wait(HEARTBEAT_INTERVAL_SECONDS):
                with self._lock:
                    url = self.tunnel_url
                    secret = self.lease_secret
                    active = self.state == "ready"
                if not active or not url or not secret:
                    break
                try:
                    client.post(f"{url}/_idx/heartbeat", headers={"X-Idx-Lease": secret})
                except Exception as exc:
                    logger.warning("[KAGGLE] Heartbeat gagal (%s)", exc)

    def wait_until_ready(self, timeout: float = 240.0) -> dict[str, Any]:
        snap = self.snapshot()
        if snap["state"] == "idle":
            self.ensure_started_async()
        self._ready_event.wait(timeout=timeout)
        return self.snapshot()

    def stop_local(self) -> None:
        """Stop local background wait/heartbeat threads without terminating remote Kaggle GPU."""
        self._stop_event.set()
        self._ready_event.set()

    def shutdown(self) -> dict[str, Any]:
        with self._lock:
            url = self.tunnel_url
            secret = self.lease_secret
            prev_state = self.state
            self.state = "stopping"
            self._stop_event.set()
            self._ready_event.set()

        if not url and self.env_path.is_file():
            for line in self.env_path.read_text(encoding="utf-8").splitlines():
                if re.match(r"^\s*OLLAMA_BASE_URL\s*=", line):
                    url = line.split("=", 1)[1].strip().strip('"').strip("'")
                elif re.match(r"^\s*KAGGLE_LEASE_SECRET\s*=", line) and not secret:
                    secret = line.split("=", 1)[1].strip().strip('"').strip("'")

        remote_stopped = False
        if url and secret:
            try:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.post(f"{url}/_idx/shutdown", headers={"X-Idx-Lease": secret})
                    remote_stopped = resp.status_code == 200
            except Exception as exc:
                logger.warning("[KAGGLE] Sinyal /_idx/shutdown gagal (%s).", exc)

        if self.persist_env and remote_stopped:
            update_dotenv_value(self.env_path, "KAGGLE_LEASE_SECRET", None)
        os.environ.pop("KAGGLE_LEASE_SECRET", None)

        with self._lock:
            self.state = "idle"
            self.tunnel_url = None
            self.lease_secret = None
            self.detail = (
                "Sesi Kaggle dimatikan secara manual."
                if remote_stopped
                else "Sinkronisasi dihentikan (matikan kernel di Kaggle jika masih booting)."
            )
        if remote_stopped:
            logger.info("[KAGGLE] Sinyal shutdown manual diterima Kaggle server (GPU akan berhenti segera).")
        return {"stopped": True, "remote_acknowledged": remote_stopped, "previous_state": prev_state, "detail": self.detail}


def wake_kaggle_kernel(env_path: Path | None = None) -> dict[str, Any]:
    """Compatibility helper to inspect/push one-shot batch run cleanly."""
    st = get_kaggle_status(env_path)
    if st["status"] in ("running", "queued"):
        return {"triggered": False, "status": st["status"], "message": f"Sesi Kaggle sudah {st['status']}."}
    mgr = KaggleSessionManager(env_path=env_path or Path(".env"), persist_env=True)
    snap = mgr.ensure_started_async(force_push=True)
    return {"triggered": True, "status": snap["state"], "message": "Sesi GPU Kaggle dipicu (~1,5-2,5 menit startup + sinkronisasi URL otomatis)."}
