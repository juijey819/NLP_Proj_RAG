"""Bangun kembali korpus IdxFundamental dari berkas yang cocok dengan manifest audit."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from zipfile import ZipFile

PACKAGE = Path(__file__).resolve().parent
DATA = PACKAGE / "data"
sys.path.insert(0, str(PACKAGE / "pipeline"))
COLLECTION = "idxfundamental_calk_2023_2025"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump_json(path, info):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def by_size(specs):
    grouped = defaultdict(dict)
    for spec in specs:
        grouped[spec["ukuran"]][spec["sha256"]] = spec
    return grouped


def cache_path(cache, spec):
    name = spec["nama"]
    if Path(name).name != name or "/" in name or "\\" in name or name in {"", ".", ".."}:
        raise ValueError("Nama berkas dalam manifest tidak valid")
    return cache / spec["sha256"] / name


def cache_bytes(cache, spec, raw):
    path = cache_path(cache, spec)
    if len(raw) != spec["ukuran"] or sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError("Isi berkas tidak cocok dengan manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return path


def find_local(inputs, specs, cache):
    resolved = {}
    mapping = by_size(specs)
    for spec in specs:
        path = cache_path(cache, spec)
        if path.is_file() and path.stat().st_size == spec["ukuran"] and digest(path) == spec["sha256"]:
            resolved[spec["sha256"]] = path
    for input_path in inputs:
        if input_path.is_dir():
            for file in input_path.rglob("*"):
                if not file.is_file() or file.suffix.lower() not in {".pdf", ".xlsx", ".zip", ".xbrl", ".xml", ".crdownload"}:
                    continue
                candidates = mapping.get(file.stat().st_size)
                if not candidates or all(key in resolved for key in candidates):
                    continue
                file_hash = digest(file)
                if file_hash in candidates and file_hash not in resolved:
                    spec = candidates[file_hash]
                    if file.name != spec["nama"]:
                        resolved[file_hash] = cache_bytes(cache, spec, file.read_bytes())
                    else:
                        resolved[file_hash] = file.resolve()
        elif input_path.is_file() and input_path.suffix.lower() == ".zip":
            with ZipFile(input_path) as archive:
                for entry in archive.infolist():
                    candidates = mapping.get(entry.file_size)
                    if entry.is_dir() or not candidates or all(key in resolved for key in candidates):
                        continue
                    raw = archive.read(entry)
                    key = sha256(raw).hexdigest()
                    if key in candidates and key not in resolved:
                        resolved[key] = cache_bytes(cache, candidates[key], raw)
        else:
            raise ValueError(f"Gunakan folder hasil ekstrak atau berkas ZIP: {input_path}")
    return resolved


def remote_catalog(year):
    from audit_dataset import ARCHIVES, DATASET, RemoteDirectory, PERIOD

    name, size = ARCHIVES[year]
    url = f"{DATASET}/{name}"
    with ZipFile(RemoteDirectory(url, size)) as archive:
        members = defaultdict(list)
        for entry in archive.infolist():
            match = PERIOD.search(entry.filename)
            if match and not entry.is_dir():
                ticker, y, quarter = match.groups()
                members[(f"{ticker}-{y}-{quarter}", entry.file_size)].append(entry)
    return url, size, members


def fetch_remote(specs, cache):
    from audit_dataset import remote_member

    by_year = defaultdict(list)
    for spec in specs:
        year = int(spec["filing_id"].split("-")[1])
        by_year[year].append(spec)
    result = {}
    for year, group in sorted(by_year.items()):
        print(f"Hugging Face {year}: mencari {len(group)} berkas yang belum tersedia", flush=True)
        try:
            url, size, catalog = remote_catalog(year)
        except (ValueError, OSError) as exc:
            print(f"Daftar anggota ZIP {year} tidak dapat dibaca ({type(exc).__name__}).", file=sys.stderr)
            continue

        def fetch(spec):
            options = catalog.get((spec["filing_id"], spec["ukuran"]), ())
            ranked = sorted(options, key=lambda entry: PurePosixPath(entry.filename).name.casefold() != spec["nama"].casefold())
            for entry in ranked:
                try:
                    raw = remote_member(url, size, entry)
                except (OSError, ValueError):
                    continue
                if sha256(raw).hexdigest() == spec["sha256"]:
                    return spec["sha256"], cache_bytes(cache, spec, raw)
            return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            for position, match in enumerate(pool.map(fetch, group), 1):
                if match:
                    result[match[0]] = match[1]
                if position % 50 == 0 or position == len(group):
                    print(f"  {year}: {position}/{len(group)} berkas diperiksa", flush=True)
    return result


def prepare_sources(args):
    specs = json.loads((DATA / "sumber.json").read_text(encoding="utf-8"))
    cache = args.output / "sumber_terverifikasi"
    resolved = find_local(args.input, specs, cache)
    if args.dari_hf:
        resolved.update(fetch_remote([s for s in specs if s["sha256"] not in resolved], cache))
    rows = [dict(spec, ditemukan=str(resolved.get(spec["sha256"], ""))) for spec in specs]
    write_csv(args.output / "pemeriksaan_sumber.csv", rows)
    missing = [spec for spec in specs if spec["sha256"] not in resolved]
    write_csv(args.output / "sumber_belum_tersedia.csv", missing, list(specs[0]))
    if missing:
        raise ValueError(f"{len(missing)} dari {len(specs)} berkas belum ditemukan dengan SHA-256 yang sesuai. Lihat sumber_belum_tersedia.csv.")
    print(f"{len(resolved)} berkas cocok dengan manifest audit", flush=True)
    return resolved


def extract_and_load(args, resolved):
    import bangun_duckdb
    import ekstrak_335

    work = args.output / "manifest_lokal"
    work.mkdir(exist_ok=True)
    audited = read_csv(DATA / "manifest_335.csv")
    for row in audited:
        row["pdf_utama"] = str(resolved[row["sha256_pdf"]])
    refs = read_csv(DATA / "pendamping.csv")
    for row in refs:
        row["path"] = str(resolved[row["sha256"]])
    conflicts = read_csv(DATA / "konflik_arus_kas.csv")
    for row in conflicts:
        row["main_pdf"] = str(resolved[row["main_sha256"]])
        row["electronic_pdf"] = str(resolved[row["electronic_sha256"]])
    write_csv(work / "filings.csv", audited)
    write_csv(work / "references.csv", refs)
    write_csv(work / "rekonsiliasi_ulang_arus_kas.csv", conflicts)
    ekstrak_335.MANIFEST = work / "filings.csv"
    ekstrak_335.INVENTORY = work / "references.csv"
    ekstrak_335.AUDIT_Q1 = DATA / "bukti_q1_2025.csv"
    jobs = ekstrak_335.select_jobs(work)
    parquet = args.output / "parquet"
    database = args.output / "idxfundamental.duckdb"
    ekstrak_335.run(jobs, parquet, args.workers)
    bangun_duckdb.build(parquet, database, args.output / "verifikasi_duckdb")
    dump_json(args.output / "status_duckdb.json", {
        "status": "verified",
        "manifest_sha256": digest(DATA / "manifest_335.csv"),
        "file": database.name,
    })


def model_folder(model_dir, pilot):
    if model_dir:
        return model_dir
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=pilot.MODEL,
        revision=pilot.REVISION,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "sentence_bert_config.json"],
    ))


def index_calk(args):
    import duckdb
    import index_calk_335 as builder
    from qdrant_client import QdrantClient
    from tokenizers import Tokenizer

    ready_file = args.output / "status_duckdb.json"
    if not ready_file.is_file():
        raise ValueError("Jalankan tahap duckdb atau semua terlebih dahulu")
    ready = json.loads(ready_file.read_text(encoding="utf-8"))
    if ready["manifest_sha256"] != digest(DATA / "manifest_335.csv"):
        raise ValueError("Manifest DuckDB berbeda dari manifest paket")
    database = args.output / ready["file"]
    out = args.output / "indeks_qdrant"
    out.mkdir(exist_ok=True)
    builder.COLLECTION = builder.pilot.COLLECTION = args.collection
    builder.read_manifest = lambda: {f"{r['ticker']}-{r['periode']}":r for r in read_csv(DATA / "manifest_335.csv")}
    binding_path = out / "tujuan_qdrant.json"
    binding = {"url": args.qdrant_url.rstrip("/"), "collection": args.collection,
               "manifest_sha256": ready["manifest_sha256"]}
    with closing(QdrantClient(url=binding["url"], timeout=90)) as client:
        exists = client.collection_exists(args.collection)
        if binding_path.is_file():
            if json.loads(binding_path.read_text(encoding="utf-8")) != binding:
                raise ValueError("Folder hasil terikat pada server atau koleksi Qdrant lain")
            if not exists and (out / "index_checkpoint.sqlite").exists():
                raise ValueError("Koleksi yang dirujuk checkpoint hilang. Gunakan folder hasil baru untuk membangun ulang.")
        elif exists:
            raise ValueError("Koleksi Qdrant sudah ada. Pilih nama koleksi baru agar data lama tidak berubah.")
        else:
            dump_json(binding_path, binding)

        model = model_folder(args.model_dir, builder.pilot)
        tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
        tokenizer.no_truncation()
        with closing(builder.staging(out / "index_checkpoint.sqlite")) as state, \
                duckdb.connect(str(database), read_only=True) as db:
            builder.plan(db, state, tokenizer, database, model / "tokenizer.json")
            lexical = builder.fit_lexical(state, out / "lexical_vocab.json")
            encoder = builder.load_encoder(model, "torch")
            builder.embed_pending(state, encoder)
            builder.upload(state, client, lexical, follow=False)
            builder.apply_reviewed_appendices(state, client, DATA / "lampiran_dikecualikan.json")
            total = builder.check_qdrant(state, client)
            coverage = [json.loads(data) for data, in state.execute("SELECT info FROM coverage ORDER BY filing")]
            builder.write_coverage(out, coverage)
            if len(coverage) != 335 or any(row["chunk_count"] <= 0 for row in coverage) or total <= 0:
                raise ValueError("Indeks CALK belum mencakup seluruh laporan")
            tests = builder.pilot.evaluate(db, client, encoder, lexical, negative_ticker="NO_SUCH_ISSUER", negative_period="2022-Q4")
            numeric = builder.pilot.verify_numeric(db)
            summary = dict(collection=args.collection, url=binding["url"], filings=len(coverage),
                           indexed_filings=len(coverage), chunks=total, verified_citations=total, coverage=coverage,
                           cases=len(builder.pilot.CASES), additional_cases=len(builder.pilot.ADDITIONAL_CASES),
                           top1=sum(t["first_relevant_rank"] == 1 for t in tests if t["case_set"] == "awal"),
                           top5=sum(t["first_relevant_rank"] is not None for t in tests if t["case_set"] == "awal"),
                           additional_top5=sum(t["first_relevant_rank"] is not None for t in tests if t["case_set"] == "tambahan"))
            builder.pilot.save_results(out, summary, tests, numeric)
    print(f"Qdrant: {total} potongan dengan sitasi terverifikasi", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, default=[], help="Folder hasil ekstrak atau ZIP. Boleh diulang.")
    parser.add_argument("--dari-hf", action="store_true", help="Coba ambil anggota ZIP terpilih dari Hugging Face dengan HTTP Range.")
    parser.add_argument("--output", required=True, type=Path, help="Folder hasil, di luar folder input.")
    parser.add_argument("--tahap", choices=("cek", "duckdb", "qdrant", "semua"), default="semua")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--collection", default=COLLECTION)
    parser.add_argument("--model-dir", type=Path, help="Folder model MiniLM lokal. Default mengunduh revisi yang dipakai proyek.")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.input = [path.resolve() for path in args.input]
    if args.workers < 1:
        parser.error("--workers minimal 1")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", args.collection):
        parser.error("--collection hanya boleh memuat huruf, angka, garis bawah, atau tanda hubung")
    if any(args.output.is_relative_to(path) for path in args.input if path.is_dir()):
        parser.error("--output harus berada di luar folder input")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        if args.tahap != "qdrant":
            if not args.input and not args.dari_hf and not (args.output / "sumber_terverifikasi").is_dir():
                parser.error("Masukkan --input atau --dari-hf")
            if args.tahap != "cek" and any((args.output / name).exists() for name in ("parquet", "idxfundamental.duckdb", "verifikasi_duckdb")):
                raise ValueError("Folder hasil sudah memuat ekstraksi atau database. Pilih folder baru atau tahap qdrant.")
            found = prepare_sources(args)
            if args.tahap != "cek":
                extract_and_load(args, found)
        if args.tahap in {"qdrant", "semua"}:
            index_calk(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

