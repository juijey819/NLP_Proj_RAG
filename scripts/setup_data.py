"""Automated Data Pack installer & SHA-256 verifier for IdxFundamental reproducibility."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().with_name("data_manifest.json")
DEFAULT_CACHE_DIR = ROOT / "dist_packs"
DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6341").rstrip("/")
COLLECTION = "calk_2023_2025"

QDRANT_VERSION = "v1.20.4"
QDRANT_BIN_ASSETS = {
    "Windows": (
        f"https://github.com/qdrant/qdrant/releases/download/{QDRANT_VERSION}/qdrant-x86_64-pc-windows-msvc.zip",
        "qdrant.exe",
    ),
    "Linux": (
        f"https://github.com/qdrant/qdrant/releases/download/{QDRANT_VERSION}/qdrant-x86_64-unknown-linux-gnu.tar.gz",
        "qdrant",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if expected_sha256:
            print(f"[CEK] Memverifikasi cache lokal {dest.name}...", flush=True)
            if sha256_file(dest) == expected_sha256:
                print(f"[OK] Menggunakan cache terverifikasi {dest.name}", flush=True)
                return dest
            print(f"[ULANG] Hash {dest.name} tidak cocok; mengunduh ulang...", flush=True)
        else:
            return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "IdxFundamental-Setup/1.0"})
    print(f"[UNDUH] {url}", flush=True)
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        read = 0
        last_print = time.monotonic()
        while chunk := resp.read(2 * 1024 * 1024):
            out.write(chunk)
            read += len(chunk)
            now = time.monotonic()
            if now - last_print >= 1.5 or (total and read == total):
                pct = f" ({100.0 * read / total:.1f}%)" if total else ""
                print(f"  -> {read / 1024 / 1024:.1f} MB{pct}", flush=True)
                last_print = now
    tmp.replace(dest)

    if expected_sha256:
        actual = sha256_file(dest)
        if actual != expected_sha256:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum SHA-256 tidak cocok untuk {dest.name}: {actual} != {expected_sha256}")
    return dest


def extract_zip(archive: Path, target_root: Path) -> None:
    print(f"[EKSTRAK] {archive.name} -> {target_root}", flush=True)
    target_resolved = target_root.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            dest = (target_resolved / member.filename).resolve()
            if not str(dest).startswith(str(target_resolved)):
                raise RuntimeError(f"Zip path traversal ditolak: {member.filename}")
        zf.extractall(target_resolved)


def install_qdrant_binary() -> Path:
    sys_name = platform.system()
    if sys_name not in QDRANT_BIN_ASSETS:
        raise RuntimeError(
            f"Auto-install biner Qdrant belum mendukung {sys_name}. Jalankan `docker compose up -d qdrant`."
        )
    url, exe_name = QDRANT_BIN_ASSETS[sys_name]
    out_dir = ROOT / "rag" / "qdrant_runtime" / QDRANT_VERSION
    exe_path = out_dir / exe_name
    if exe_path.is_file():
        print(f"[OK] Qdrant biner sudah ada di {exe_path}", flush=True)
        return exe_path

    out_dir.mkdir(parents=True, exist_ok=True)
    archive = DEFAULT_CACHE_DIR / Path(url).name
    download_file(url, archive)
    if archive.name.endswith(".zip"):
        extract_zip(archive, out_dir)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(out_dir, filter="data")
    if os.name != "nt" and exe_path.is_file():
        exe_path.chmod(0o755)
    print(f"[OK] Qdrant {QDRANT_VERSION} terpasang di {exe_path}", flush=True)
    return exe_path


def qdrant_points_count(qdrant_url: str) -> int | None:
    try:
        with urllib.request.urlopen(f"{qdrant_url}/collections/{COLLECTION}", timeout=3) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            return int(data.get("result", {}).get("points_count", 0))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return 0
        return None
    except Exception:
        return None


def qdrant_alive(qdrant_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{qdrant_url}/collections", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def upload_qdrant_snapshot(qdrant_url: str, snapshot_path: Path) -> None:
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Snapshot Qdrant tidak ditemukan: {snapshot_path}")
    existing = qdrant_points_count(qdrant_url)
    if existing is not None and existing >= 400_000:
        print(f"[OK] Koleksi Qdrant '{COLLECTION}' sudah aktif dengan {existing:,} vektor; lewati restore.", flush=True)
        return

    parsed = urllib.parse.urlparse(qdrant_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 6341)
    boundary = "----IdxFundamentalSnapshotBoundary7f9c2a"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="snapshot"; filename="{snapshot_path.name}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    total_len = len(head) + snapshot_path.stat().st_size + len(tail)

    print(
        f"[RESTORE] Mengunggah snapshot Qdrant ({snapshot_path.stat().st_size / 1024 / 1024:.1f} MB) ke {qdrant_url}...",
        flush=True,
    )
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=600)
    try:
        conn.putrequest("POST", f"/collections/{COLLECTION}/snapshots/upload?priority=snapshot")
        conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
        conn.putheader("Content-Length", str(total_len))
        conn.endheaders()
        conn.send(head)
        sent = 0
        last_log = time.monotonic()
        with snapshot_path.open("rb") as f:
            while chunk := f.read(4 * 1024 * 1024):
                conn.send(chunk)
                sent += len(chunk)
                now = time.monotonic()
                if now - last_log >= 2.5:
                    print(f"  -> uploaded {sent / 1024 / 1024:.1f} MB...", flush=True)
                    last_log = now
        conn.send(tail)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if not (200 <= resp.status < 300):
            raise RuntimeError(f"Qdrant snapshot upload gagal ({resp.status}): {body}")
    finally:
        conn.close()

    count = qdrant_points_count(qdrant_url)
    print(f"[OK] Koleksi Qdrant '{COLLECTION}' siap ({count:,} vektor).", flush=True)


def verify_environment(qdrant_url: str) -> bool:
    checks = [
        ("CalcEngine DuckDB", ROOT / "storage" / "xbrl_facts.duckdb"),
        ("Corpus DuckDB", ROOT / "indofundamental.duckdb"),
        ("Lexical BM25 Vocab", ROOT / "rag" / "calk_335" / "lexical_vocab.json"),
        (
            "OpenVINO MiniLM XML",
            ROOT / "rag" / "models" / "paraphrase-multilingual-minilm-l12-v2-e8f8c21" / "minilm_mean_pool_verified.xml",
        ),
        (
            "OpenVINO MiniLM BIN",
            ROOT / "rag" / "models" / "paraphrase-multilingual-minilm-l12-v2-e8f8c21" / "minilm_mean_pool_verified.bin",
        ),
    ]
    all_ok = True
    for label, path in checks:
        ok = path.is_file()
        size_mb = f"{path.stat().st_size / 1024 / 1024:.2f} MB" if ok else "HILANG"
        print(f"[{'OK' if ok else 'MISSING'}] {label:22s}: {size_mb} ({path.relative_to(ROOT)})")
        if not ok:
            all_ok = False

    pts = qdrant_points_count(qdrant_url)
    if pts is not None and pts >= 400_000:
        print(f"[OK] Qdrant '{COLLECTION}'    : {pts:,} poin aktif di {qdrant_url}")
    else:
        print(f"[INFO] Qdrant '{COLLECTION}' belum aktif/kosong di {qdrant_url} (status={pts})")
        all_ok = False
    return all_ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unduh & verifikasi Data Pack IndoFundamental dari GitHub Releases.")
    parser.add_argument(
        "--profile",
        choices=("runtime", "qlora", "ablations", "all"),
        default="runtime",
        help="Paket data yang diunduh: runtime (default), qlora, ablations, atau all.",
    )
    parser.add_argument("--install-qdrant", action="store_true", help="Unduh biner resmi Qdrant v1.20.4 untuk OS lokal.")
    parser.add_argument("--restore-qdrant", action="store_true", help="Restore snapshot Qdrant yang sudah diekstrak.")
    parser.add_argument("--verify", action="store_true", help="Cek kelengkapan artefak lokal & Qdrant tanpa mengunduh.")
    parser.add_argument("--keep-zips", action="store_true", help="Simpan arsip ZIP hasil unduhan di dist_packs/.")
    parser.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL, help="Endpoint HTTP Qdrant target.")
    args = parser.parse_args(argv)

    if args.verify:
        return 0 if verify_environment(args.qdrant_url.rstrip("/")) else 1

    if args.install_qdrant:
        install_qdrant_binary()

    snap_file = ROOT / "rag" / "calk_335" / "snapshots" / "calk_2023_2025.snapshot"
    if args.restore_qdrant:
        upload_qdrant_snapshot(args.qdrant_url.rstrip("/"), snap_file)
        return 0

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    base_url = manifest["base_download_url"].rstrip("/")
    packs = manifest["packs"]
    selected = manifest["profiles"][args.profile]

    for key in selected:
        meta = packs[key]
        fname = meta["filename"]
        zip_path = DEFAULT_CACHE_DIR / fname
        download_file(f"{base_url}/{fname}", zip_path, expected_sha256=meta["sha256"])
        extract_zip(zip_path, ROOT)
        if not args.keep_zips:
            zip_path.unlink(missing_ok=True)

    if "qdrant" in selected and snap_file.is_file():
        qurl = args.qdrant_url.rstrip("/")
        if qdrant_alive(qurl):
            upload_qdrant_snapshot(qurl, snap_file)
            if not args.keep_zips:
                snap_file.unlink(missing_ok=True)
        else:
            q_exe = ROOT / "rag" / "qdrant_runtime" / QDRANT_VERSION / ("qdrant.exe" if os.name == "nt" else "qdrant")
            if q_exe.is_file() and (ROOT / "rag" / "calk_335" / "qdrant.yaml").is_file():
                print("[INFO] Menyalakan Qdrant sementara untuk restore snapshot...", flush=True)
                proc = subprocess.Popen(
                    [str(q_exe), "--config-path", "qdrant.yaml"],
                    cwd=ROOT / "rag" / "calk_335",
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                try:
                    for _ in range(30):
                        if qdrant_alive(qurl):
                            break
                        time.sleep(0.3)
                    upload_qdrant_snapshot(qurl, snap_file)
                    if not args.keep_zips:
                        snap_file.unlink(missing_ok=True)
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
            else:
                print(
                    "\n[LANGKAH LANJUTAN QDRANT]\n"
                    "1. Jalankan Qdrant terlebih dahulu: `docker compose up -d qdrant` "
                    "(atau tambahkan flag `--install-qdrant` di Windows/Linux).\n"
                    "2. Lalu pulihkan indeks vektornya dengan: `python scripts/setup_data.py --restore-qdrant`\n"
                )

    print("\nSetup Data Pack selesai!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
