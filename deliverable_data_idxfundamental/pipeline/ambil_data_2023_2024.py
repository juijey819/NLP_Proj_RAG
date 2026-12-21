"""Salin berkas dataset lokal untuk 41 emiten dan buat manifes per kuartal."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
from zipfile import BadZipFile, ZipFile, ZipInfo


# Dibekukan dari audit/ringkasan.json agar skrip dapat dikirim sebagai satu file.
TICKERS = """
BBCA BBRI BMRI BBNI BBTN BRIS ITMG ANTM INCO MDKA TLKM EXCL TOWR TBIG ICBP
MYOR INDF UNVR KLBF SIDO MIKA HEAL BSDE CTRA SMRA ASII UNTR AMRT GEMS GOTO
BUKA SILO MTEL ADRO AMMN MAPI ACES PWON AUTO BTPS MIDI
""".split()
YEARS = (2023, 2024)
QUARTERS = ("Q1", "Q2", "Q3", "Q4")
SLOT = re.compile(r"(?:^|/)([A-Z0-9]{4,8})/(202[34])/(Q[1-4])(?=/|$)", re.I)
ADMIN = re.compile(
    r"surat[ _.-]+(?:pengantar|pernyataan|penyampaian)|cover[ _.-]+letter"
    r"|check[ _.-]*list|bod[ _.-]+statement", re.I,
)
XBRL_NAME = re.compile(r"instance|xbrl", re.I)
FORMATS = {"pdf", "xlsx", "xbrl"}
FILE_FIELDS = (
    "ticker", "tahun", "kuartal", "format", "peran_pdf", "sumber",
    "jalur_sumber", "jalur_salinan", "byte", "sha256", "status", "catatan",
)


def walk_folder(folder):
    def on_error(error):
        raise error

    for base, dirs, names in os.walk(folder, followlinks=False, onerror=on_error):
        dirs.sort()
        for name in dirs + sorted(names):
            entry = Path(base) / name
            yield entry.relative_to(folder).as_posix(), entry, name in dirs


def index_source(source, year, stack):
    if source.is_dir():
        entries = walk_folder(source)
        archive = None
    else:
        archive = stack.enter_context(ZipFile(source))
        entries = ((info.filename, info, info.is_dir()) for info in archive.infolist())

    folders = set()
    files = []
    found_layout = False
    for raw_path, entry, is_dir in entries:
        path = raw_path.replace("\\", "/")
        # Jalur di ZIP hanya dipakai untuk inventaris. Lokasi keluaran dirakit
        # dari kode, tahun, kuartal, dan nama dasar yang disanitasi.
        parts = PurePosixPath(path).parts
        if ".." in parts or PurePosixPath(path).is_absolute():
            continue
        match = SLOT.search(path)
        if not match:
            continue
        ticker, entry_year, quarter = match.groups()
        if int(entry_year) != year:
            continue
        found_layout = True
        key = (ticker.upper(), year, quarter.upper())
        if key[0] in TICKERS:
            folders.add(key)
            if not is_dir:
                files.append((key, path, entry))
    if not found_layout:
        raise ValueError(f"Sumber {year} tidak memuat susunan TICKER/{year}/Q1 sampai Q4: {source}")
    return folders, sorted(files, key=lambda row: (row[0], row[1])), archive


def file_format(name):
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in (".pdf", ".xlsx"):
        return suffix[1:]
    if suffix == ".xbrl" or (suffix in (".zip", ".xml") and XBRL_NAME.search(name)):
        return "xbrl"
    if suffix in (".crdownload", ".part", ".tmp", ".download"):
        return "unduhan_parsial"
    return ""


def safe_name(name):
    result = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not result:
        raise ValueError("Nama berkas kosong setelah disanitasi")
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", result.split(".")[0], re.I):
        result = "_" + result
    return result


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(source, entry, archive, target_dir, name):
    if isinstance(entry, ZipInfo):
        if stat.S_ISLNK(entry.external_attr >> 16):
            raise ValueError("Tautan simbolik dalam ZIP")
        expected_bytes = entry.file_size
        input_stream = archive.open(entry)
    else:
        if entry.is_symlink() or not entry.is_file() or not entry.resolve().is_relative_to(source):
            raise ValueError("Entri sumber bukan berkas biasa di dalam folder")
        expected_bytes = entry.stat().st_size
        input_stream = entry.open("rb")

    digest = hashlib.sha256()
    copied = 0
    temporary = None
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        with input_stream, tempfile.NamedTemporaryFile(dir=target_dir, delete=False) as output:
            temporary = Path(output.name)
            for block in iter(lambda: input_stream.read(1024 * 1024), b""):
                output.write(block)
                digest.update(block)
                copied += len(block)
        if copied == 0:
            raise ValueError("Berkas berukuran nol")
        if copied != expected_bytes:
            raise ValueError(f"Ukuran sumber berubah: {expected_bytes} menjadi {copied} byte")

        sha = digest.hexdigest()
        target = target_dir / safe_name(name)
        if target.exists() and file_digest(target) != sha:
            target = target.with_name(f"{target.stem}__{sha[:16]}{target.suffix}")
        if target.exists():
            if file_digest(target) != sha:
                raise ValueError("Nama tujuan sudah dipakai berkas dengan isi berbeda")
            return target, copied, sha, "salinan_sama"
        temporary.rename(target)
        return target, copied, sha, "disalin"
    finally:
        input_stream.close()
        if temporary:
            temporary.unlink(missing_ok=True)


def collect(source, files, archive, output):
    rows = []
    for key, relative, entry in files:
        ticker, year, quarter = key
        filename = PurePosixPath(relative).name
        kind = file_format(filename)
        if not kind:
            continue
        role = ("indikasi_administratif" if ADMIN.search(filename) else "kandidat_laporan") if kind == "pdf" else ""
        row = dict.fromkeys(FILE_FIELDS, "")
        row.update(ticker=ticker, tahun=year, kuartal=quarter, format=kind, peran_pdf=role,
                   sumber=source.name, jalur_sumber=relative)
        if kind == "unduhan_parsial":
            row.update(status="dilewati", catatan="Ekstensi menunjukkan unduhan belum selesai")
        else:
            try:
                folder = output / "berkas" / ticker / str(year) / quarter
                target, size, sha, status = copy_file(source, entry, archive, folder, filename)
                row.update(jalur_salinan=target.relative_to(output).as_posix(),
                           byte=size, sha256=sha, status=status)
            except (OSError, ValueError, BadZipFile, RuntimeError, NotImplementedError) as error:
                row.update(status="gagal", catatan=f"{type(error).__name__}: {error}")
        rows.append(row)
    return rows


def summarize(rows, folders):
    formats = {}
    events = Counter()
    for row in rows:
        key = (row["ticker"], row["tahun"], row["kuartal"])
        if row["status"] in {"dilewati", "gagal"}:
            events[key, row["status"]] += 1
            continue
        kind = row["format"]
        if row["peran_pdf"] == "indikasi_administratif":
            kind = "pdf_administratif"
        formats.setdefault((key, kind), set()).add(row["sha256"])

    for ticker in TICKERS:
        for year in YEARS:
            for quarter in QUARTERS:
                key = (ticker, year, quarter)
                counts = {kind: len(formats.get((key, kind), ()))
                          for kind in ("pdf", "xlsx", "xbrl", "pdf_administratif")}
                missing = sorted(kind for kind in FORMATS if not counts[kind])
                failed = events[key, "gagal"]
                if failed:
                    status = "perlu_review"
                elif not missing:
                    status = "lengkap_format"
                elif len(missing) < len(FORMATS):
                    status = "sebagian"
                elif counts["pdf_administratif"] or events[key, "dilewati"]:
                    status = "perlu_review"
                else:
                    status = "kosong"
                yield dict(ticker=ticker, tahun=year, kuartal=quarter, folder_ditemukan=int(key in folders),
                           pdf_kandidat=counts["pdf"], pdf_indikasi_administratif=counts["pdf_administratif"],
                           xlsx=counts["xlsx"], xbrl=counts["xbrl"], format_kurang="|".join(missing),
                           unduhan_parsial=events[key, "dilewati"], gagal_salin=failed,
                           status_ketersediaan=status)


def write_manifest(path, fieldnames, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for year in YEARS:
        parser.add_argument(f"--sumber-{year}", type=Path, required=True,
                            help=f"Arsip ZIP asli {year} atau folder hasil ekstraknya")
    parser.add_argument("--out", type=Path, default=Path("hasil_41_emiten_2023_2024"),
                        help="Folder keluaran baru, default: %(default)s")
    args = parser.parse_args()
    sources = {year: getattr(args, f"sumber_{year}").resolve() for year in YEARS}
    output = args.out.resolve()

    try:
        for year, source in sources.items():
            if not (source.is_dir() or (source.is_file() and source.suffix.lower() == ".zip")):
                raise ValueError(f"Sumber {year} harus berupa folder atau file ZIP yang tersedia: {source}")
            if output.is_relative_to(source) or source.is_relative_to(output):
                raise ValueError(f"Folder keluaran harus terpisah dari sumber {year}")
        if output.exists():
            raise ValueError(f"Folder hasil sudah ada. Gunakan --out dengan nama baru: {output}")

        with ExitStack() as stack:
            inputs = {year: index_source(source, year, stack) for year, source in sources.items()}
            output.mkdir(parents=True)
            rows = []
            folders = set()
            for year, (year_folders, files, archive) in inputs.items():
                folders.update(year_folders)
                print(f"{year}: memeriksa {len(files)} berkas pada {len(year_folders)} slot.", flush=True)
                rows.extend(collect(sources[year], files, archive, output))

        slots = list(summarize(rows, folders))
        write_manifest(output / "manifest_berkas.csv", FILE_FIELDS, rows)
        write_manifest(output / "manifest_periode.csv", list(slots[0]), slots)
    except (OSError, ValueError, BadZipFile) as error:
        print(f"Pengambilan gagal: {error}", file=sys.stderr)
        return 1

    counts = Counter(row["status_ketersediaan"] for row in slots)
    print(f"{len(TICKERS)} emiten, {len(slots)} slot. Hasil: {output}")
    print(" | ".join(f"{status}={counts[status]}" for status in
                     ("lengkap_format", "sebagian", "kosong", "perlu_review")))
    return int(any(row["status"] == "gagal" for row in rows))


if __name__ == "__main__":
    sys.exit(main())
