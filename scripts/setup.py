"""All-in-one setup script for IndoFundamental (Python, Frontend, Data Pack, Qdrant, Ollama, .env)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import setup_data  # noqa: E402


def _run(cmd: list[str], cwd: Path = ROOT, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, check=check, text=True)


def _step(num: int, total: int, title: str) -> None:
    print(f"\n[{num}/{total}] {title}", flush=True)


def _ensure_env_file() -> None:
    env_path = ROOT / ".env"
    example_path = ROOT / ".env.example"
    if env_path.is_file():
        print("  -> .env sudah ada, dilewati.")
        return
    if example_path.is_file():
        shutil.copy2(example_path, env_path)
        print("  -> .env dibuat dari .env.example (default Ollama lokal 127.0.0.1:11434).")


def _install_python_deps() -> None:
    _run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


def _build_frontend() -> None:
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm:
        print("  -> [PERINGATAN] npm tidak ditemukan. Install Node.js 18+ lalu build folder frontend/.")
        return
    fe_dir = ROOT / "frontend"
    lock_file = fe_dir / "package-lock.json"
    _run([npm, "ci" if lock_file.is_file() else "install"], cwd=fe_dir)
    _run([npm, "run", "build"], cwd=fe_dir)


def _ensure_qdrant_ready(qdrant_url: str) -> bool:
    if setup_data.qdrant_alive(qdrant_url):
        return True
    docker = shutil.which("docker")
    if docker:
        info = subprocess.run([docker, "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if info.returncode == 0:
            print("  -> Menyalakan Qdrant via Docker Compose...")
            _run([docker, "compose", "up", "-d", "qdrant"])
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if setup_data.qdrant_alive(qdrant_url):
                    return True
                time.sleep(0.5)
            return setup_data.qdrant_alive(qdrant_url)
    if platform.system() in setup_data.QDRANT_BIN_ASSETS:
        setup_data.install_qdrant_binary()
    return False


def _pull_ollama_model(model: str) -> None:
    ollama = shutil.which("ollama")
    if not ollama:
        print(f"  -> [PERINGATAN] Ollama belum terpasang. Unduh dari https://ollama.com lalu jalankan: ollama pull {model}")
        return
    listed = subprocess.run([ollama, "list"], capture_output=True, text=True)
    if listed.returncode == 0 and model in listed.stdout:
        print(f"  -> Model {model} sudah tersedia di Ollama.")
        return
    res = subprocess.run([ollama, "pull", model])
    if res.returncode != 0:
        print(f"  -> [PERINGATAN] Gagal menarik {model}. Pastikan aplikasi Ollama menyala lalu jalankan: ollama pull {model}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Setup lengkap IndoFundamental dalam satu perintah.")
    parser.add_argument(
        "--profile",
        choices=("runtime", "qlora", "ablations", "all"),
        default="runtime",
        help="Profil Data Pack yang diunduh (default: runtime).",
    )
    parser.add_argument("--ollama-model", default="qwen3:8b", help="Nama model Ollama yang ditarik (default: qwen3:8b).")
    parser.add_argument("--skip-pip", action="store_true", help="Lewati pip install -r requirements.txt.")
    parser.add_argument("--skip-frontend", action="store_true", help="Lewati npm ci dan npm run build.")
    parser.add_argument("--skip-data", action="store_true", help="Lewati unduh Data Pack GitHub Releases.")
    parser.add_argument("--skip-ollama", action="store_true", help="Lewati ollama pull.")
    parser.add_argument("--keep-zips", action="store_true", help="Simpan arsip ZIP setelah ekstraksi.")
    parser.add_argument("--dry-run", action="store_true", help="Tampilkan rencana langkah tanpa mengeksekusi.")
    args = parser.parse_args(argv)

    if args.dry_run:
        print(
            f"Rencana setup (profile={args.profile}, ollama_model={args.ollama_model}):\n"
            f"  1. Buat .env dari .env.example (jika belum ada)\n"
            f"  2. Install dependensi Python ({'skip' if args.skip_pip else 'pip install -r requirements.txt'})\n"
            f"  3. Build frontend Next.js ({'skip' if args.skip_frontend else 'npm ci && npm run build'})\n"
            f"  4. Siapkan Qdrant + unduh Data Pack '{args.profile}' ({'skip' if args.skip_data else 'GitHub Release v1.0-data'})\n"
            f"  5. Tarik model Ollama ({'skip' if args.skip_ollama else f'ollama pull {args.ollama_model}'})"
        )
        return 0

    total = 5
    _step(1, total, "Menyiapkan berkas konfigurasi (.env)")
    _ensure_env_file()

    _step(2, total, "Memasang dependensi Python")
    if args.skip_pip:
        print("  -> Dilewati (--skip-pip).")
    else:
        _install_python_deps()

    _step(3, total, "Memasang dependensi & membuild frontend")
    if args.skip_frontend:
        print("  -> Dilewati (--skip-frontend).")
    else:
        _build_frontend()

    _step(4, total, f"Mengunduh Data Pack ({args.profile}) & memulihkan indeks Qdrant")
    if args.skip_data:
        print("  -> Dilewati (--skip-data).")
    else:
        _ensure_qdrant_ready(setup_data.DEFAULT_QDRANT_URL)
        data_args = ["--profile", args.profile]
        if args.keep_zips:
            data_args.append("--keep-zips")
        rc = setup_data.main(data_args)
        if rc != 0:
            return rc

    _step(5, total, f"Menyiapkan model LLM lokal ({args.ollama_model})")
    if args.skip_ollama:
        print("  -> Dilewati (--skip-ollama).")
    else:
        _pull_ollama_model(args.ollama_model)

    print("\nSetup selesai. Jalankan aplikasi dengan: python run.py", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
