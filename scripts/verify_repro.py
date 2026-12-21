"""Quick reproducibility verification script for IdxFundamental cloners."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
TEST_DIRS = [
    "calc_engine/tests",
    "backend/tests",
    "llm/tests",
    "training/tests",
    "rag_pipeline/tests",
    "eval/tests",
]
REQUIRED_MODULES = [
    "fastapi",
    "uvicorn",
    "duckdb",
    "qdrant_client",
    "openvino",
    "tokenizers",
    "numpy",
    "httpx",
    "lxml",
    "sklearn",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verifikasi lingkungan & reproduksi proyek IndoFundamental.")
    parser.add_argument("--code-only", action="store_true", help="Hanya cek paket Python & unit test tanpa wajib Data Pack.")
    args = parser.parse_args(argv)

    print(f"Python: {sys.version.split()[0]}")
    missing = []
    for mod in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(mod)
    if missing:
        print(f"[GAGAL] Paket Python belum terpasang: {', '.join(missing)}")
        print("Jalankan: pip install -r requirements.txt")
        return 1
    print(f"[OK] Semua {len(REQUIRED_MODULES)} modul inti Python tersedia.")

    for tdir in TEST_DIRS:
        print(f"\n=== Menjalankan unittest {tdir} ===", flush=True)
        res = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", tdir], cwd=ROOT)
        if res.returncode != 0:
            print(f"[GAGAL] Unit test gagal pada {tdir}")
            return res.returncode

    for mock_dir in (ROOT / "eval" / "results").glob("*_mock"):
        shutil.rmtree(mock_dir, ignore_errors=True)

    if args.code_only:
        print("\n[OK] Verifikasi kode & unit test selesai.")
        return 0

    print("\n=== Verifikasi Data Pack & Qdrant ===", flush=True)
    data_res = subprocess.run([sys.executable, str(ROOT / "scripts" / "setup_data.py"), "--verify"], cwd=ROOT)
    if data_res.returncode != 0:
        print("\n[INFO] Data Pack belum lengkap. Unduh dengan: python scripts/setup_data.py --profile runtime")
        return data_res.returncode

    print("\n[OK] Verifikasi penuh selesai. Aplikasi siap dijalankan dengan `python run.py`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
