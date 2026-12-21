"""Single-terminal launcher for IdxFundamental (FastAPI backend + Next.js frontend)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
BACKEND_PORT = 8000
FRONTEND_PORT = 3000
QDRANT_PORT = 6341
QDRANT_EXE = ROOT / "rag" / "qdrant_runtime" / "v1.20.4" / ("qdrant.exe" if os.name == "nt" else "qdrant")
QDRANT_CFG = ROOT / "rag" / "calk_335" / "qdrant.yaml"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.config import load_dotenv_file  # noqa: E402


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _find_npm() -> str:
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm:
        raise RuntimeError("npm tidak ditemukan di PATH. Install Node.js terlebih dahulu.")
    return npm


def _stop_process_tree(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _wait_ready(procs: list[subprocess.Popen[bytes]], urls: list[str], timeout: float = 40.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"Proses berhenti lebih awal (exit code {p.returncode}).")
        all_ok = True
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=5.0) as resp:
                    if resp.status != 200:
                        all_ok = False
                        break
            except Exception:
                all_ok = False
                break
        if all_ok:
            return
        time.sleep(0.35)
    raise TimeoutError("Server melewati batas waktu startup (40 detik).")


def _find_cloudflared() -> str | None:
    found = shutil.which("cloudflared")
    if found:
        return found
    for posix_cand in (Path("/usr/local/bin/cloudflared"), Path("/tmp/cloudflared")):
        if posix_cand.is_file():
            return str(posix_cand)
    for env_key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(env_key)
        if not base:
            continue
        cand = Path(base) / "cloudflared" / "cloudflared.exe"
        if cand.is_file():
            return str(cand)
    return None


def _read_vercel_token() -> str | None:
    if env_tok := os.getenv("VERCEL_TOKEN", "").strip():
        return env_tok
    candidates: list[Path] = []
    if appdata := os.environ.get("APPDATA"):
        base = Path(appdata) / "com.vercel.cli"
        candidates.extend([base / "Data" / "auth.json", base / "auth.json"])
    candidates.append(Path.home() / ".local" / "share" / "com.vercel.cli" / "auth.json")
    for auth_file in candidates:
        if not auth_file.is_file():
            continue
        try:
            data = json.loads(auth_file.read_text(encoding="utf-8"))
            tok = data.get("token")
            if isinstance(tok, str) and tok.strip():
                return tok.strip()
        except Exception:
            continue
    return None


def _sync_vercel_backend(tunnel_url: str, dotenv: dict[str, str] | None = None) -> bool:
    token = _read_vercel_token()
    env_map = dotenv or {}
    cfg_id = (os.getenv("VERCEL_EDGE_CONFIG_ID") or env_map.get("VERCEL_EDGE_CONFIG_ID", "")).strip()
    team_id = (os.getenv("VERCEL_TEAM_ID") or env_map.get("VERCEL_TEAM_ID", "")).strip()
    if not token or not cfg_id:
        return False
    query = f"?teamId={urllib.parse.quote(team_id)}" if team_id else ""
    api_url = f"https://api.vercel.com/v1/edge-config/{cfg_id}/items{query}"
    payload = json.dumps({"items": [{"operation": "upsert", "key": "backend_url", "value": tunnel_url}]}).encode()
    req = urllib.request.Request(
        api_url,
        data=payload,
        method="PATCH",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _start_public_tunnel(port: int, timeout: float = 25.0) -> tuple[subprocess.Popen[bytes], str]:
    cf_bin = _find_cloudflared()
    if not cf_bin:
        raise RuntimeError("cloudflared tidak ditemukan. Install terlebih dahulu untuk mode --public.")
    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    pattern = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
    url_found: str | None = None
    deadline = time.monotonic() + timeout
    assert proc.stdout is not None
    while time.monotonic() < deadline and proc.poll() is None:
        line = proc.stdout.readline().decode("utf-8", errors="replace")
        if not line:
            time.sleep(0.1)
            continue
        m = pattern.search(line)
        if m:
            url_found = m.group(0)
            break

    def _drain(pipe: object) -> None:
        if hasattr(pipe, "readline"):
            for _ in iter(pipe.readline, b""):  # type: ignore[attr-defined]
                pass

    threading.Thread(target=_drain, args=(proc.stdout,), daemon=True).start()
    if not url_found:
        _stop_process_tree(proc)
        raise RuntimeError("Tunnel cloudflared gagal mendapatkan URL publik dalam 25 detik.")
    return proc, url_found


def _handle_sigterm(_signum: int, _frame: object) -> None:
    raise SystemExit(0)


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGTERM, _handle_sigterm)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_sigterm)
    parser = argparse.ArgumentParser(description="Jalankan IdxFundamental backend + frontend dalam satu terminal.")
    parser.add_argument("--dev", action="store_true", help="Jalankan Next.js + uvicorn dalam mode reload pengembangan.")
    parser.add_argument("--public", action="store_true", help="Buka tunnel backend HTTPS dan sinkronkan ke frontend Vercel.")
    args = parser.parse_args(argv)

    if _port_in_use(BACKEND_PORT):
        print(f"Port {BACKEND_PORT} sudah dipakai. Tutup proses lain lalu jalankan ulang.", file=sys.stderr)
        return 1
    if not args.public and _port_in_use(FRONTEND_PORT):
        print(f"Port {FRONTEND_PORT} sudah dipakai. Tutup proses lain lalu jalankan ulang.", file=sys.stderr)
        return 1

    if not args.public:
        npm_bin = _find_npm()
        if not (FRONTEND_DIR / "node_modules").exists():
            print("Menginstall dependensi frontend...")
            subprocess.run([npm_bin, "install", "--no-audit", "--no-fund"], cwd=FRONTEND_DIR, check=True)

        if not args.dev and not (FRONTEND_DIR / ".next" / "BUILD_ID").exists():
            print("Membangun bundle produksi Next.js...")
            subprocess.run([npm_bin, "run", "build"], cwd=FRONTEND_DIR, check=True)

        frontend_cmd = [
            npm_bin,
            "run",
            "dev" if args.dev else "start",
        ]
    else:
        frontend_cmd = []

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.api:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(BACKEND_PORT),
    ]
    if args.dev:
        backend_cmd.append("--reload")

    backend_proc: subprocess.Popen[bytes] | None = None
    frontend_proc: subprocess.Popen[bytes] | None = None
    qdrant_proc: subprocess.Popen[bytes] | None = None
    tunnel_proc: subprocess.Popen[bytes] | None = None

    dotenv = load_dotenv_file(ROOT / ".env")
    backend_env = os.environ.copy()
    no_wake = (os.getenv("IDX_NO_AUTO_WAKE") or dotenv.get("IDX_NO_AUTO_WAKE", "")).strip() == "1"
    auto_kg = (os.getenv("IDX_AUTO_KAGGLE") or dotenv.get("IDX_AUTO_KAGGLE", "")).strip() == "0"
    if not no_wake and not auto_kg:
        backend_env.setdefault("IDX_AUTO_KAGGLE", "1")
    else:
        backend_env.setdefault("IDX_NO_AUTO_WAKE", "1")

    try:
        qdrant_url = (backend_env.get("QDRANT_URL") or dotenv.get("QDRANT_URL", "")).strip() or f"http://127.0.0.1:{QDRANT_PORT}"
        parsed_q = urllib.parse.urlparse(qdrant_url)
        q_host = (parsed_q.hostname or "127.0.0.1").lower()
        q_port = parsed_q.port or QDRANT_PORT
        local_qdrant_bin: Path | None = QDRANT_EXE if QDRANT_EXE.is_file() else (Path(found_q) if (found_q := shutil.which("qdrant")) else None)
        if q_host in ("127.0.0.1", "localhost") and not _port_in_use(q_port):
            if local_qdrant_bin is not None and QDRANT_CFG.is_file():
                print(f"Menjalankan Qdrant vektor lokal (port {q_port})...")
                qdrant_proc = subprocess.Popen(
                    [str(local_qdrant_bin), "--config-path", "qdrant.yaml"],
                    cwd=QDRANT_CFG.parent,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                q_deadline = time.monotonic() + 8.0
                while time.monotonic() < q_deadline and not _port_in_use(q_port):
                    if qdrant_proc.poll() is not None:
                        qdrant_proc = None
                        break
                    time.sleep(0.25)
            else:
                print(
                    f"[INFO] Qdrant di port {q_port} belum aktif dan biner lokal tidak ditemukan. "
                    "Jalankan `docker compose up -d qdrant` untuk mengaktifkan pencarian CALK."
                )

        active_model = backend_env.get("OLLAMA_CHAT_MODEL") or dotenv.get("OLLAMA_CHAT_MODEL", "qwen3:8b")
        active_url = backend_env.get("OLLAMA_BASE_URL") or dotenv.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        print(f"Menjalankan backend FastAPI (model: {active_model} @ {active_url})...")
        backend_proc = subprocess.Popen(backend_cmd, cwd=ROOT, env=backend_env)
        procs = [backend_proc]
        health_urls = [f"http://127.0.0.1:{BACKEND_PORT}/api/overview"]

        if not args.public:
            frontend_proc = subprocess.Popen(frontend_cmd, cwd=FRONTEND_DIR)
            procs.append(frontend_proc)
            health_urls.append(f"http://127.0.0.1:{FRONTEND_PORT}/")

        _wait_ready(procs, health_urls)

        if args.public:
            print("Membuka tunnel HTTPS backend untuk frontend Vercel...")
            tunnel_proc, tunnel_url = _start_public_tunnel(BACKEND_PORT)
            procs.append(tunnel_proc)
            synced = _sync_vercel_backend(tunnel_url, dotenv)
            sync_note = "tersinkron otomatis ke Vercel" if synced else "PERLU set manual ke Global Config Vercel"
            public_ui = (os.getenv("IDX_PUBLIC_FRONTEND_URL") or dotenv.get("IDX_PUBLIC_FRONTEND_URL", "")).strip() or "https://idxfundamental.vercel.app"
            print(f"\nBackend tunnel: {tunnel_url} ({sync_note})")
            print(f"IdxFundamental online di {public_ui} (Tekan Ctrl+C untuk berhenti)\n", flush=True)
        else:
            print(f"\nIdxFundamental aktif di http://127.0.0.1:{FRONTEND_PORT} (Tekan Ctrl+C untuk berhenti)\n", flush=True)

        while True:
            for p in procs:
                code = p.poll()
                if code is not None:
                    print(f"Salah satu layanan berhenti (exit code {code}). Menghentikan semua proses...", file=sys.stderr)
                    return code or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nMenghentikan IdxFundamental...")
        return 0
    except Exception as exc:
        print(f"Gagal menjalankan aplikasi: {exc}", file=sys.stderr)
        return 1
    finally:
        if (
            os.getenv("IDX_SHUTDOWN_KAGGLE_ON_EXIT") == "1"
            and backend_proc is not None
            and backend_proc.poll() is None
        ):
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{BACKEND_PORT}/api/kaggle/shutdown",
                    data=b"{}",
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=6.0):
                    pass
            except Exception:
                pass
        _stop_process_tree(tunnel_proc)
        _stop_process_tree(frontend_proc)
        _stop_process_tree(backend_proc)
        _stop_process_tree(qdrant_proc)


if __name__ == "__main__":
    raise SystemExit(main())
