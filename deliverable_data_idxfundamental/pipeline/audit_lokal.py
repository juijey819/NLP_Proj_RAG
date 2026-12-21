"""Audit local issuer filings, preserving earlier page-reviewed decisions by hash."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

from lxml import etree
from openpyxl import load_workbook

from ambil_data_2023_2024 import file_format
from audit_dataset import ADMIN, ANNUAL, SUMMARY, inspect_pdf, normalize


HERE = Path(__file__).resolve().parent
PERIODS = [(year, f"Q{quarter}") for year in (2023, 2024, 2025) for quarter in range(1, 5)]
ENDS = {"Q1": "03-31", "Q2": "06-30", "Q3": "09-30", "Q4": "12-31"}
SECTIONS = ("neraca", "laba_rugi", "arus_kas", "calk")
REVIEW_PAGES = dict(zip(SECTIONS, ("halaman_posisi_keuangan", "halaman_laba_rugi",
                                  "halaman_arus_kas", "halaman_awal_calk")))
PDF_FIELDS = ("sha256_teks", "halaman", "karakter", "identitas", "periode_isi", "tanggal_komparatif_seperiode",
              "tanggal_komparatif_desember", *SECTIONS, "calk_indikasi_isi", "status")
MONTHS = {name: month for month, names in enumerate(("january januari jan", "february februari feb",
    "march maret mar", "april apr", "may mei", "june juni jun", "july juli jul", "august agustus aug agu",
    "september sept sep", "october oktober oct okt", "november nov", "december desember dec des"), 1)
          for name in names.split()}
CONCEPTS = {"Assets": "aset", "ProfitLoss": "laba", "NetCashFlowsReceivedFromUsedInOperatingActivities": "cfo"}
SHEET_METRICS = {
    "2": ("aset", r"(?:jumlah|total) aset|total assets"),
    "3": ("laba", r"(?:jumlah|total) laba(?:\s*\(rugi\))?|laba \(rugi\) (?:periode|tahun) berjalan|total profit(?: or loss)?|profit \(loss\)"),
    "5": ("cfo", r"(?:jumlah )?(?:arus )?kas (?:bersih|neto).*aktivitas operasi|net cash flows?.*operating activities"),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def parse_date(value):
    if isinstance(value, date):
        return value.isoformat()[:10]
    value = normalize(str(value or ""))
    match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(?:[t ]\d{2}:\d{2}:\d{2})?", value)
    if match:
        return match[1]
    match = re.fullmatch(r"(\d{1,2}) ([a-z]+) (\d{4})", value)
    if match and match[2] in MONTHS:
        try:
            return date(int(match[3]), MONTHS[match[2]], int(match[1])).isoformat()
        except ValueError:
            return ""
    return ""


def amount(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def currency(value):
    value = str(value or "").upper()
    return next((code for code in ("IDR", "USD", "SGD", "EUR", "JPY", "AUD", "CNY", "HKD", "MYR", "GBP")
                 if re.search(rf"\b{code}\b", value)), "")


def money_scale(value):
    value = normalize(str(value or ""))
    for factor, pattern in ((10**9, "miliar|billion"), (10**6, "juta|million"), (1000, "ribu|thousand"),
                            (1, "satuan penuh|full amount|unit penuh|^satuan(?: / unit)?$")):
        if re.search(pattern, value):
            return factor
    return None


def xlsx_details(data):
    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        if "1000000" not in workbook:
            return {"struktur": "xlsx_tanpa_informasi_umum"}
        info = {normalize(str(label)): value for label, value in workbook["1000000"].iter_rows(
            max_row=100, max_col=2, values_only=True) if label and value is not None}
        entity = str(info.get("kode entitas", info.get("entity code", ""))).strip().upper()
        end = parse_date(next((v for k, v in info.items() if k in (
            "tanggal akhir periode berjalan", "current period end date", "date of end of current period")), None))
        start = parse_date(info.get("tanggal awal periode berjalan"))
        scope = str(next((v for k, v in info.items() if k.startswith("apakah merupakan laporan keuangan")), ""))
        unit = currency(info.get("mata uang pelaporan"))
        scale = money_scale(next((v for k, v in info.items() if k.startswith("pembulatan yang digunakan")), None))
        result = dict(struktur="xlsx", kode_isi=entity, akhir_isi=end, awal_isi=start, mata_uang=unit,
                      skala=scale, cakupan=scope)
        candidates = defaultdict(dict)
        if unit and scale:
            for sheet in workbook:
                # The leading digit varies by industry taxonomy. The second identifies the statement family.
                spec = SHEET_METRICS.get(sheet.title[1:2])
                if not spec or not re.fullmatch(r"\d{7}", sheet.title):
                    continue
                metric, pattern = spec
                current = False
                for number, (label, value) in enumerate(sheet.iter_rows(max_row=500, max_col=2, values_only=True), 1):
                    if number <= 12 and (re.fullmatch(r"CurrentYear(?:Instant|Duration)", str(value).strip()) or
                                         (end and parse_date(value) == end)):
                        current = True
                    if current and label and re.fullmatch(pattern, normalize(str(label))):
                        val = amount(value)
                        if val is not None:
                            candidates[metric][f"{sheet.title}!B{number}"] = val
        for metric, matches in candidates.items():
            if len(set(matches.values())) == 1:
                raw = next(iter(matches.values()))
                result[metric] = str(raw * scale)
                result[f"{metric}_mentah"] = str(raw)
                result[f"{metric}_bukti"] = "|".join(matches)
        return result
    finally:
        workbook.close()


def tag_name(element):
    return element.tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1] if isinstance(element.tag, str) else ""


def instance_details(data, name):
    root = etree.fromstring(data, parser=etree.XMLParser(resolve_entities=False, no_network=True))
    if tag_name(root) != "xbrl":
        return {"struktur": "xml_bukan_instance"}
    elements = defaultdict(list)
    for node in root:
        elements[tag_name(node)].append(node)
    codes = {(n.text or "").strip().upper() for n in elements["EntityCode"] if (n.text or "").strip()}
    contexts = {}
    for node in elements["context"]:
        dates = {tag_name(child): parse_date(child.text) for child in node.iter()
                 if tag_name(child) in ("instant", "startDate", "endDate")}
        if not any(tag_name(child) in ("segment", "scenario") and len(child) for child in node.iter()):
            contexts[node.get("id")] = dates
    instant = contexts.get("CurrentYearInstant", {})
    duration = contexts.get("CurrentYearDuration", {})
    end = instant.get("instant") or duration.get("endDate", "")
    start = duration.get("startDate", "")
    unit_map = {}
    for node in elements["unit"]:
        measures = [currency(child.text) for child in node if tag_name(child) == "measure"]
        if len(measures) == 1 and measures[0]:
            unit_map[node.get("id")] = measures[0]
    result = dict(struktur="xbrl_instance", anggota=name, kode_isi=next(iter(codes)) if len(codes) == 1 else "",
                  akhir_isi=end, awal_isi=start)
    for concept, metric in CONCEPTS.items():
        expected_context = "CurrentYearInstant" if metric == "aset" else "CurrentYearDuration"
        if expected_context not in contexts:
            continue
        if metric != "aset" and (not start or end != duration.get("endDate")):
            continue
        matches = {(amount(n.text), unit_map.get(n.get("unitRef"))) for n in elements[concept]
                   if n.get("contextRef") == expected_context}
        if len(matches) == 1:
            value, unit = matches.pop()
            if value is not None and unit:
                result[metric] = str(value)
                result[f"{metric}_unit"] = unit
                result[f"{metric}_bukti"] = f"{name}:{concept}@{expected_context}"
    result["cakupan"] = next(((n.text or "").strip() for n in
                              elements["WhetherTheFinancialStatementsAreOfAnIndividualEntityOrAGroupOfEntities"]), "")
    return result


def xbrl_details(data, path):
    if path.suffix.lower() != ".zip":
        return instance_details(data, path.name)
    with ZipFile(io.BytesIO(data)) as package:
        files = package.namelist()
        candidates = [name for name in files if name.lower().endswith(".xbrl") or
                      (name.lower().endswith(".xml") and "instance" in name.lower())]
        if len(candidates) == 1:
            return instance_details(package.read(candidates[0]), candidates[0])
        if candidates:
            return {"struktur": "xbrl_beberapa_instance"}
        kind = "xbrl_paket_html" if any(name.lower().endswith((".html", ".htm", ".xhtml")) for name in files) else "xbrl_zip_lain"
        return {"struktur": kind, "jumlah_anggota": len(files)}


def file_details(job):
    ticker, year, quarter, path, expected, aliases, cached = job
    period = f"{year}-{quarter}"
    fmt = file_format(path.name) or "lain"
    recovered = path.name.lower().endswith(".xlsx.crdownload")
    original_name = path.name.removeprefix(f"{ticker}_{year}_{quarter}_")
    row = dict(ticker=ticker, periode=period, path=str(path), format=fmt, ukuran=path.stat().st_size,
               kelas_nama="elektronik_ringkas" if SUMMARY.search(original_name) else
               "administratif" if ADMIN.search(original_name) else
               "laporan_tahunan" if ANNUAL.search(original_name) else "kandidat")
    try:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        row.update(sha256=digest, manifest_hash="cocok" if expected == digest else "berbeda" if expected else "tanpa_hash")
        if fmt == "pdf":
            if cached and cached["sha256"] == digest and cached["status"] != "error":
                row.update({field: cached.get(field, "") for field in PDF_FIELDS}, pdf_cache="hash_cocok")
            else:
                result = inspect_pdf(data, ticker, year, quarter, aliases)
                row.update({field: result.get(field, "") for field in PDF_FIELDS})
        elif fmt == "xlsx" or recovered:
            if recovered:
                with ZipFile(io.BytesIO(data)) as work:
                    bad_member = work.testzip()
                    if bad_member:
                        raise ValueError(f"CRC XLSX berbeda: {bad_member}")
            row.update(xlsx_details(data), format="xlsx", pulih_unduhan=int(recovered))
        elif fmt == "xbrl":
            row.update(xbrl_details(data, path))
        if fmt in ("xlsx", "xbrl") or row["format"] == "xlsx":
            code, end = row.get("kode_isi"), row.get("akhir_isi")
            if code and end:
                row["status_pendamping"] = "cocok" if code == ticker and end == f"{year}-{ENDS[quarter]}" else "beda_identitas_periode"
            else:
                row["status_pendamping"] = "identitas_periode_belum_terverifikasi"
    except Exception as error:
        row.update(error=f"{type(error).__name__}: {error}", status="error")
        if fmt in ("xlsx", "xbrl") or recovered:
            row["status_pendamping"] = "gagal_dibuka"
    return row


def select_slot(pdf_rows, prior, reviewed):
    if reviewed:
        if reviewed["status_filing"] == "lolos":
            chosen = next((r for r in pdf_rows if r.get("sha256") == reviewed["sha256_pdf_utama"]), None)
            return ("lolos_review", chosen, "hash_dan_halaman_audit_Q1_2025") if chosen else (
                "ditahan", None, "PDF_audit_Q1_2025_tidak_cocok_hash")
        return "ditahan" if pdf_rows else "kosong", None, reviewed["keputusan"]
    if not pdf_rows:
        return "kosong", None, "tanpa_PDF_lokal"
    eligible = [r for r in pdf_rows if r.get("status") == "lolos" and r.get("calk_indikasi_isi") and
                r["kelas_nama"] not in ("administratif",) and r.get("manifest_hash") != "berbeda"]
    preferred = next((r for r in eligible if prior and r["sha256"] == prior["sha256_pdf"]), None)
    if not eligible:
        return "ditahan", None, "tidak_ada_PDF_lolos_isi_dan_indikasi_CALK"
    main = [r for r in eligible if r["kelas_nama"] == "kandidat"]
    choices = main or eligible
    distinct = {r.get("sha256_teks") or r["sha256"] for r in choices}
    if len(distinct) > 1:
        return "ditahan", None, "beberapa_kandidat_dengan_teks_berbeda"
    chosen = preferred if preferred in choices else choices[0]
    if not main:
        return "ditahan", None, "hanya_PDF_elektronik_ringkas_atau_laporan_tahunan"
    return "lolos_otomatis", chosen, "isi_dan_hash_audit_awal" if chosen is preferred else "isi_lokal_dan_indikasi_CALK"


def confirmed_companion(row):
    return row.get("status_pendamping") == "cocok" and row.get("manifest_hash") != "berbeda"


def reconcile_companions(slot_rows):
    for metric in CONCEPTS.values():
        xlsx = [r for r in slot_rows if r["format"] == "xlsx" and confirmed_companion(r) and r.get(metric)]
        xbrl = [r for r in slot_rows if r["format"] == "xbrl" and confirmed_companion(r) and r.get(metric)]
        if len(xlsx) != 1 or len(xbrl) != 1:
            continue
        a, b = xlsx[0], xbrl[0]
        scope_match = a.get("cakupan") and b.get("cakupan") and normalize(a["cakupan"]) == normalize(b["cakupan"])
        period_match = metric == "aset" or (a.get("awal_isi") and a["awal_isi"] == b.get("awal_isi"))
        if not (scope_match and period_match and a["mata_uang"] == b.get(f"{metric}_unit")):
            continue
        delta = Decimal(a[metric]) - Decimal(b[metric])
        raw = Decimal(a[f"{metric}_mentah"])
        if not delta:
            status = "cocok"
        elif raw == Decimal(b[metric]) and a.get("skala") != 1:
            status = "indikasi_label_skala_xlsx"
        else:
            status = "selisih"
        yield dict(ticker=a["ticker"], periode=a["periode"], metrik=metric, mata_uang=a["mata_uang"],
                   awal="" if metric == "aset" else a["awal_isi"], akhir=a["akhir_isi"], cakupan=a["cakupan"],
                   xlsx_mentah=str(raw), xlsx_skala_dideklarasikan=a["skala"], xlsx_nilai=a[metric],
                   xlsx_path=a["path"], xlsx_bukti=a[f"{metric}_bukti"],
                   xbrl_nilai=b[metric], xbrl_path=b["path"], xbrl_bukti=b[f"{metric}_bukti"],
                   selisih_xlsx_minus_xbrl=str(delta), status=status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kiriman", required=True, type=Path)
    parser.add_argument("--root2025", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--reuse-pdf", type=Path, help="Inventaris dari parser dan aturan PDF yang sama. SHA-256 diverifikasi ulang.")
    args = parser.parse_args()
    if not args.root2025.is_dir():
        parser.error("--root2025 harus berupa direktori data lokal")
    audit = HERE / "audit"
    selected = [r for r in read_csv(audit / "seleksi_emiten.csv") if r["masuk_usulan"] == "1"]
    aliases = {r["ticker"]: r["alias"].split("|") for r in read_csv(HERE / "kandidat.csv")}
    tickers = [r["ticker"] for r in selected]
    ticker_set = set(tickers)
    metadata = {r["ticker"]: r for r in selected}
    shipped = [r for r in read_csv(args.kiriman / "manifest_berkas.csv")
               if r["tahun"] in ("2023", "2024") and r["ticker"] in ticker_set]
    expected = {(args.kiriman / r["jalur_salinan"]).resolve(): r for r in shipped if r["status"] == "disalin"}
    prior = {(r["ticker"], r["periode"]): r for r in read_csv(audit / "manifest_filing.csv")}
    reviewed = {(r["ticker"], r["periode"]): r for r in read_csv(audit / "validasi_filing_q1_2025.csv")}
    reviewed_pdf = {r["sha256"]: r for r in read_csv(audit / "validasi_pdf_q1_2025.csv") if r["sha256"]}
    cached_pdf = {(r["ticker"], r["periode"], r["path"]): r for r in read_csv(args.reuse_pdf)
                  if r["format"] == "pdf"} if args.reuse_pdf else {}
    roots = {2023: args.kiriman / "berkas", 2024: args.kiriman / "berkas", 2025: args.root2025}
    jobs = []
    for ticker in tickers:
        for year, quarter in PERIODS:
            slot_path = roots[year] / ticker / str(year) / quarter
            for path in sorted(p.resolve() for p in slot_path.rglob("*") if p.is_file()):
                job_aliases = aliases[ticker] + [metadata[ticker]["nama_BEI"]]
                jobs.append((ticker, year, quarter, path, expected.get(path, {}).get("sha256"), job_aliases,
                             cached_pdf.get((ticker, f"{year}-{quarter}", str(path)))))
    print(f"{len(tickers)} emiten, {len(jobs)} berkas lokal ditemukan", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(file_details, jobs, chunksize=4), 1):
            old = reviewed_pdf.get(result.get("sha256")) if result["periode"] == "2025-Q1" else None
            if old and result["ticker"] == old["ticker"]:
                result.update(keputusan_review_q1=old["status_pdf"], alasan_review_q1=old["alasan"])
            rows.append(result)
            if index % 200 == 0:
                print(f"{index}/{len(jobs)} berkas", flush=True)

    by_slot = defaultdict(list)
    by_hash = defaultdict(set)
    by_text_hash = defaultdict(set)
    for row in rows:
        key = (row["ticker"], row["periode"])
        by_slot[key].append(row)
        if row["format"] == "pdf" and row.get("sha256"):
            by_hash[row["sha256"]].add(key)
            if row.get("sha256_teks"):
                by_text_hash[row["sha256_teks"]].add(key)
    missing = [r | {"masalah": "berkas_manifest_tidak_ditemukan"} for path, r in expected.items() if not path.is_file()]
    skipped = [r | {"masalah": "manifes_tidak_menyalin"} for r in shipped if r["status"] != "disalin"]
    slots = []
    numeric = []
    for ticker in tickers:
        for year, quarter in PERIODS:
            period = f"{year}-{quarter}"
            key = (ticker, period)
            matches = by_slot[key]
            pdfs = [r for r in matches if r["format"] == "pdf"]
            old = reviewed.get(key)
            status, chosen, note = select_slot(pdfs, prior.get(key), old)
            if not matches and year == 2025 and quarter != "Q1":
                status, note = "di_luar_cakupan_lokal", "tidak_ada_berkas_untuk_41_emiten_pada_periode_ini"
            if chosen and status == "lolos_otomatis" and (len(by_hash[chosen["sha256"]]) > 1 or
                                                          len(by_text_hash[chosen["sha256_teks"]]) > 1):
                status, chosen, note = "ditahan", None, "PDF_atau_teks_identik_lintas_slot"
            row = dict(ticker=ticker, periode=period, sektor=metadata[ticker]["sektor_BEI"],
                       status=status, dasar=note, pdf=len(pdfs), pdf_lolos_parser=sum(r.get("status") == "lolos" for r in pdfs),
                       xlsx=sum(r["format"] == "xlsx" for r in matches), xbrl=sum(r["format"] == "xbrl" for r in matches),
                       xlsx_cocok=sum(r["format"] == "xlsx" and confirmed_companion(r) for r in matches),
                       xbrl_cocok=sum(r["format"] == "xbrl" and confirmed_companion(r) for r in matches),
                       pdf_utama=chosen["path"] if chosen else "", sha256_pdf=chosen["sha256"] if chosen else "",
                       pernah_lolos_audit_awal=int(key in prior), halaman_pdf=chosen.get("halaman") if chosen else "")
            for name in SECTIONS:
                row[f"halaman_{name}"] = (old[REVIEW_PAGES[name]] if old and chosen else
                    chosen.get("calk_indikasi_isi" if name == "calk" else name, "") if chosen else "")
            slots.append(row)
            numeric.extend(reconcile_companions(matches))

    counts = Counter((r["periode"], r["status"]) for r in slots)
    parser_status = Counter((r["format"], r.get("status_pendamping", r.get("status", ""))) for r in rows)
    raw = dict(sumber_kiriman=str(args.kiriman.resolve()), sumber_2025=str(args.root2025.resolve()),
               jumlah_emiten=len(tickers), jumlah_berkas=len(rows), jumlah_byte=sum(r["ukuran"] for r in rows),
               per_periode={f"{year}-{quarter}": {status: n for (period, status), n in counts.items()
                            if period == f"{year}-{quarter}"} for year, quarter in PERIODS},
               format_status={f"{fmt}:{status}": n for (fmt, status), n in sorted(parser_status.items())},
               hash_kiriman=dict(Counter(r["manifest_hash"] for r in rows if r.get("manifest_hash") != "tanpa_hash")),
               kiriman_hilang=len(missing), kiriman_tidak_disalin=len(skipped),
               hash_pdf_lintas_slot=sum(len(keys) > 1 for keys in by_hash.values()),
               teks_pdf_lintas_slot=sum(len(keys) > 1 for keys in by_text_hash.values()),
               rekonsiliasi_pendamping=dict(Counter(r["status"] for r in numeric)))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "manifest_filing_lokal.csv", slots)
    write_csv(args.out / "antrian_tinjau_filing.csv", [r for r in slots if r["status"] in ("ditahan", "kosong")])
    write_csv(args.out / "inventaris_berkas_lokal.csv", rows)
    write_csv(args.out / "anomali_kiriman.csv", missing + skipped)
    write_csv(args.out / "rekonsiliasi_xlsx_xbrl.csv", numeric)
    collisions = [{"jenis": kind, "hash": digest, "slot": "|".join(f"{ticker}/{period}" for ticker, period in sorted(keys))}
                  for kind, groups in (("sha256", by_hash), ("sha256_teks", by_text_hash))
                  for digest, keys in sorted(groups.items()) if len(keys) > 1]
    write_csv(args.out / "duplikat_lintas_slot.csv", collisions)
    (args.out / "ringkasan.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(raw, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
