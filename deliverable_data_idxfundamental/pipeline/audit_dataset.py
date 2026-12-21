"""Inventory IDX ZIPs and inspect financial-statement PDFs without writing to sources."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import struct
import threading
import time
import unicodedata
import zipfile
import zlib

import pymupdf
import requests


REVISION = "326709b4f505115214c8f3748c7e3f5e6550e3fa"
DATASET = f"https://huggingface.co/datasets/Azzindani/IDX_Financial_Statements/resolve/{REVISION}"
ARCHIVES = {
    2023: ("Financial_Statement_2023.zip", 24720204437),
    2024: ("Financial_Statement_2024.zip", 26379623009),
    2025: ("Financial_Statement_2025_Q2.zip", 3698904101),
}
PERIOD = re.compile(r"(?:^|/)([A-Z0-9]{4,8})/(202[345])/(Q[1-4])(?:/|$)")
WORKER = threading.local()
ADMIN = re.compile(r"chec?k.?list|bod\s*statement|pernyataan|statement letter|direksi|disclosure|pengantar|cover letter|submission|penyampaian|public expose", re.I)
SUMMARY = re.compile(r"^FinancialStatement[-_]|publikasi|ikhtisar|highlights", re.I)
ANNUAL = re.compile(r"annual report|laporan tahunan|sustainab", re.I)
FILING_NAME = re.compile(r"\b(?:lkfs|fs|lk)\b|lap.?keu|laporan keuangan|financial statements?|\baudited\b", re.I)
SECTIONS = {
    "neraca": r"(?:laporan\s+)?posisi\s+keuangan|balance sheets?|statements?\s+of\s+(?:consolidated\s+)?financial position|\bneraca\b",
    "laba_rugi": r"laporan.{0,85}laba\s*[-–]?\s*rugi|statements?\s+of.{0,45}(?:profit\s+or\s+loss|income|operations)|income statements?",
    "arus_kas": r"laporan.{0,65}arus\s+kas|statements?\s+of.{0,45}cash flows?|cash flow statements?",
    "calk": r"catatan\s+atas\s+laporan\s+keuangan|notes\s+to\s+(?:the\s+)?(?:consolidated\s+|interim\s+|condensed\s+|financial\s+)*financial statements",
}
PERIOD_END = {
    "Q1": r"31\s*(?:maret|march|mar)|march\s*31|03[-/]31|31[-/]03",
    "Q2": r"30\s*(?:juni|june|jun)|june\s*30|06[-/]30|30[-/]06",
    "Q3": r"30\s*(?:september|sept|sep)|september\s*30|09[-/]30|30[-/]09",
    "Q4": r"31\s*(?:desember|december|des|dec)|december\s*31|12[-/]31|31[-/]12",
}


def range_bytes(url, start, stop, size):
    """Verify HTTP 206 and refuse a full archive response."""
    if not hasattr(WORKER, "session"):
        WORKER.session = requests.Session()
        WORKER.redirects = {}
    for attempt in range(3):
        try:
            target = WORKER.redirects.get(url, url)
            with WORKER.session.get(target, headers={"Range": f"bytes={start}-{stop - 1}"},
                                    timeout=(12, 30), stream=True) as response:
                expected = f"bytes {start}-{stop - 1}/{size}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"HTTP {response.status_code}, unexpected Content-Range")
                data = response.content
                if len(data) != stop - start:
                    raise OSError("Incomplete range")
                if response.url != url:
                    WORKER.redirects[url] = response.url
                return data
        except (requests.RequestException, OSError):
            WORKER.redirects.pop(url, None)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


class RemoteDirectory(io.RawIOBase):
    """Give zipfile the ZIP tail containing the central directory."""

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.offset = 0
        tail = range_bytes(url, size - 65536, size, size)
        eocd = tail.rfind(b"PK\x05\x06")
        locator = tail[eocd - 20:eocd]
        if locator.startswith(b"PK\x06\x07"):
            zip64_at = struct.unpack_from("<Q", locator, 8)[0]
            zip64 = range_bytes(url, zip64_at, zip64_at + 56, size)
            self.start = struct.unpack_from("<Q", zip64, 48)[0]
        else:
            self.start = struct.unpack_from("<I", tail, eocd + 16)[0]
        if not 0 <= self.start < size or size - self.start > 50_000_000:
            raise ValueError("Unexpected ZIP central-directory location")
        self.data = range_bytes(url, self.start, size, size)

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.size)[whence] + offset
        return self.offset

    def tell(self):
        return self.offset

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.offset + n)
        if self.offset < self.start:
            raise ValueError("Reading member via directory-only interface")
        result = self.data[self.offset - self.start:end - self.start]
        self.offset = end
        return result


def remote_member(url, size, info):
    start = info.header_offset
    head = range_bytes(url, start, min(start + info.compress_size + 4096, size), size)
    if not head.startswith(b"PK\x03\x04") or info.flag_bits & 1:
        raise ValueError("Unsupported ZIP member")
    name_len, extra_len = struct.unpack_from("<HH", head, 26)
    data_start = 30 + name_len + extra_len
    data_size = info.compress_size
    if data_start + data_size <= len(head):
        compressed = head[data_start:data_start + data_size]
    else:
        compressed = range_bytes(url, start + data_start, start + data_start + data_size, size)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(compressed, -15)
    elif info.compress_type == zipfile.ZIP_STORED:
        data = compressed
    else:
        raise ValueError(f"Unsupported compression {info.compress_type}")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError("ZIP size or CRC mismatch")
    return data


def archive_entries(year, local_zip):
    name, size = ARCHIVES[year]
    if local_zip:
        source = local_zip
        if source.stat().st_size != size:
            raise ValueError(f"Unexpected local archive size for {name}")
    else:
        source = RemoteDirectory(f"{DATASET}/{name}", size)
    with zipfile.ZipFile(source) as archive:
        return archive.infolist()


def write_csv(path, records):
    if not records:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def archive_catalog(entries):
    records = []
    for archive_year, infos in sorted(entries.items()):
        for info in infos:
            match = PERIOD.search(info.filename)
            if not match:
                continue
            ticker, year, quarter = match.groups()
            suffix = PurePosixPath(info.filename).suffix.lower().lstrip(".")
            records.append(dict(arsip=ARCHIVES[archive_year][0], ticker=ticker, tahun=int(year),
                                kuartal=quarter, jenis="folder" if info.is_dir() else suffix,
                                byte=info.file_size, crc32=f"{info.CRC:08x}", path=info.filename))
    return records


def normalize(value):
    value = unicodedata.normalize("NFKC", value).lower()
    return re.sub(r"\s+", " ", value).strip()


def compact(value):
    return re.sub(r"[^a-z0-9]", "", normalize(value))


def has_period(value, year, quarter):
    date = PERIOD_END[quarter]
    return bool(re.search(rf"(?:{date})\D{{0,7}}{year}|{year}\D{{0,7}}(?:{date})", value))


def inspect_pdf(data, ticker, year, quarter, aliases):
    digest = hashlib.sha256(data).hexdigest()
    with pymupdf.open(stream=data, filetype="pdf") as document:
        if document.needs_pass:
            return {"sha256": digest, "status": "locked"}
        pages = [normalize(page.get_text()) for page in document]
    evidence = {name: [] for name in SECTIONS}
    for page_number, page in enumerate(pages, start=1):
        for name, pattern in SECTIONS.items():
            if re.search(pattern, page):
                evidence[name].append(page_number)
    head = " ".join(pages[:12])
    identity = compact(" ".join(pages[:8]))
    entity = any(compact(alias) in identity for alias in aliases if len(compact(alias)) >= 6)
    if not entity:
        entity = bool(re.search(rf"(?:kode (?:emiten|saham)|ticker(?: symbol)?|stock code)\s*[:\-]?\s*{ticker.lower()}\b", head))
    period = has_period(head, year, quarter)
    chars = sum(len(page) for page in pages)
    # A one-page checklist or summary may mention all four headings. Require
    # section markers in the body, across multiple pages with extractable text.
    section_pages = {n for matches in evidence.values() for n in matches}
    full = (
        all(evidence.values()) and len(section_pages) >= 4 and len(pages) >= 8
        and any(n >= 5 for n in evidence["calk"]) and chars >= 6000
    )
    notes_body = [
        n for n in evidence["calk"] if n >= 5 and re.search(
            r"\b(?:umum|pendirian|kebijakan akuntansi|general information|establishment|accounting policies)\b",
            pages[n - 1],
        )
    ]
    previous_year = has_period(head, year - 1, quarter)
    prior_dec = has_period(head, year - 1, "Q4")
    if entity and period and full:
        status = "lolos"
    elif chars < 1000:
        status = "ocr"
    else:
        status = "review"
    return dict(sha256=digest, sha256_teks=hashlib.sha256(compact(" ".join(pages)).encode()).hexdigest(),
                halaman=len(pages), karakter=chars, identitas=int(entity), periode_isi=int(period),
                tanggal_komparatif_seperiode=int(previous_year), tanggal_komparatif_desember=int(prior_dec),
                **{key: "|".join(map(str, matches[:6])) for key, matches in evidence.items()},
                calk_indikasi_isi="|".join(map(str, notes_body[:8])),
                petikan_awal=head[:400], status=status)


def pdf_rank(name):
    return int(bool(SUMMARY.search(name))), int(bool(ANNUAL.search(name))), int(not FILING_NAME.search(name))


def inspect_group(key, options, aliases, zip_paths, local_roots, collector):
    ticker, year, quarter = key
    results = []
    archive_name, size = ARCHIVES[year]
    local_files = sorted(collector.glob(f"{ticker}/{year}/{ticker}_{year}_{quarter}_*.pdf"))
    jobs = [(path.name, path, None) for path in local_files]
    jobs += [(PurePosixPath(info.filename).name.split(f"{ticker}_{year}_{quarter}_", 1)[-1],
              None, info) for info in options]
    jobs.sort(key=lambda row: (pdf_rank(row[0]), row[1] is None, -(row[2].file_size if row[2] else 0)))
    for name, local_file, info in jobs:
        generated = bool(SUMMARY.search(name))
        if ADMIN.search(name):
            continue
        path = info.filename if info else str(local_file)
        origin = "kolektor_lokal" if local_file else archive_name
        if info and year in local_roots:
            candidate = local_roots[year].joinpath(*PurePosixPath(info.filename).parts[1:])
            if candidate.is_file() and candidate.stat().st_size == info.file_size:
                local_file = candidate
        try:
            if local_file:
                data = local_file.read_bytes()
                if info and zlib.crc32(data) != info.CRC:
                    raise ValueError("CRC extracted file differs from archive")
            elif year in zip_paths:
                with zipfile.ZipFile(zip_paths[year]) as archive:
                    data = archive.read(info)
            else:
                data = remote_member(f"{DATASET}/{archive_name}", size, info)
            result = inspect_pdf(data, ticker, year, quarter, aliases)
        except requests.RequestException as error:
            result = dict(status="error", error=f"{type(error).__name__}: HTTP range transfer failed")
        except Exception as error:
            result = dict(status="error", error=f"{type(error).__name__}: {error}")
        results.append(dict(ticker=ticker, tahun=year, kuartal=quarter, sumber=origin,
                            path=path, pdf_ringkasan=int(generated), **result))
        if result["status"] == "lolos":
            break
    if not results:
        results.append(dict(ticker=ticker, tahun=year, kuartal=quarter, status="tanpa_pdf"))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zip2023", type=Path)
    parser.add_argument("--zip2024", type=Path)
    parser.add_argument("--zip2025", type=Path)
    parser.add_argument("--root2023", type=Path)
    parser.add_argument("--root2024", type=Path)
    parser.add_argument("--root2025", type=Path)
    parser.add_argument("--collector", type=Path, default=Path("__collector_unavailable__"))
    parser.add_argument("--issuers", type=Path, help="CSV with ticker and pipe-separated alias")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true", help="Resume the same sources, candidates and audit version")
    parser.add_argument("--only", nargs="+", help="Inspect a subset of tickers in a separate output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archives = {year: path for year, path in [(2023, args.zip2023), (2024, args.zip2024),
                                               (2025, args.zip2025)] if path}
    local_roots = {year: path for year, path in [(2023, args.root2023), (2024, args.root2024),
                                                  (2025, args.root2025)] if path}
    with ThreadPoolExecutor(max_workers=3) as pool:
        entries = dict(zip(ARCHIVES, pool.map(lambda y: archive_entries(y, archives.get(y)), ARCHIVES)))
    catalog = archive_catalog(entries)
    write_csv(args.out / "inventaris_arsip.csv", catalog)
    for year, records in entries.items():
        print(year, len(records), "entries", flush=True)
    if not args.issuers:
        return
    with args.issuers.open(encoding="utf-8-sig", newline="") as handle:
        issuers = {row["ticker"]: row["alias"].split("|") for row in csv.DictReader(handle)}
    if args.only:
        issuers = {ticker: issuers[ticker] for ticker in args.only}
    pdfs = defaultdict(list)
    for year, members in entries.items():
        for info in members:
            match = PERIOD.search(info.filename)
            if match and info.filename.lower().endswith(".pdf"):
                ticker, content_year, quarter = match.groups()
                if int(content_year) == year:
                    pdfs[ticker, year, quarter].append(info)
    keys = [(ticker, year, f"Q{quarter}") for ticker in issuers for year in ARCHIVES
            for quarter in range(1, 3 if year == 2025 else 5)]
    fields = ["ticker", "tahun", "kuartal", "sumber", "path", "pdf_ringkasan", "sha256", "sha256_teks",
              "halaman", "karakter", "identitas", "periode_isi", "tanggal_komparatif_seperiode",
              "tanggal_komparatif_desember", *SECTIONS, "calk_indikasi_isi", "petikan_awal", "status", "error"]
    output = args.out / "pemeriksaan_pdf.csv"
    completed = set()
    if args.resume and output.is_file() and output.stat().st_size:
        with output.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ValueError("Cannot resume a different inspection schema")
            for row in reader:
                if None in row.values():
                    raise ValueError("Cannot resume an incomplete CSV row")
                completed.add((row["ticker"], int(row["tahun"]), row["kuartal"]))
    with output.open("a" if completed else "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not completed:
            writer.writeheader()
        # PyMuPDF document extraction must use separate processes.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            work = [pool.submit(inspect_group, key, pdfs[key], issuers[key[0]], archives, local_roots,
                                args.collector) for key in keys if key not in completed]
            for index, future in enumerate(as_completed(work), start=len(completed) + 1):
                writer.writerows(future.result())
                handle.flush()
                if index % 50 == 0:
                    print(f"{index}/{len(keys)} slots inspected", flush=True)


if __name__ == "__main__":
    main()
