"""Extract two validated bilingual filings into page-anchored Parquet tables."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

import duckdb
import pymupdf

from audit_dataset import has_period
from audit_lokal import HERE, read_csv, xbrl_details, xlsx_details


PERIOD = "2025-Q1"
CURRENT_END = date(2025, 3, 31)
AMOUNT = re.compile(r"(?:\(?[+−-]?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?\)?|[-–—])\Z")
DASHES = {"-", "–", "—"}
MONETARY_UNIT = re.compile(r"(?:jutaan|juta)\s+rupiah|millions?\s+of\s+rupiah", re.I)
NOTE_REF = re.compile(r"\d{1,2}[a-z]*(?:[,;]\d{1,2}[a-z]*)*\Z", re.I)
METRICS = {
    "total_aset": ("neraca", r"^(?:jumlah|total) aset$", "aset"),
    "laba_rugi_bersih_periode_berjalan": ("laba_rugi", r"^laba (?:bersih|periode berjalan)(?: \(dipindahkan\))?$", "laba"),
    "arus_kas_neto_aktivitas_operasi": ("arus_kas", r"(?:kas.*(?:diperoleh|digunakan).*aktivitas operasi|net cash.*operating activities)", "cfo"),
}


@dataclass(frozen=True)
class Layout:
    pages: tuple[int, ...]
    label_edge: float
    value_windows: tuple[tuple[float, float], tuple[float, float]]
    header_y: tuple[float, float]


LAYOUTS = {
    "BBCA": {
        "neraca": Layout((4, 5, 6, 7), 237, ((321, 353), (390, 426)), (120, 168)),
        "laba_rugi": Layout((8, 9), 231, ((316, 349), (385, 420)), (130, 167)),
        "arus_kas": Layout((12, 13), 230, ((314, 350), (384, 422)), (118, 155)),
    },
    "ICBP": {
        "neraca": Layout((4, 5, 6), 209, ((302, 342), (391, 430)), (149, 179)),
        "laba_rugi": Layout((7, 8), 217, ((303, 344), (386, 426)), (198, 233)),
        "arus_kas": Layout((10,), 222, ((302, 335), (372, 404)), (173, 199)),
    },
}
GUTTERS = {"BBCA": 321, "ICBP": 300}


@dataclass(frozen=True)
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def bbox(self):
        return self.x0, self.y0, self.x1, self.y1


def clean(text):
    return " ".join(text.split())


def pdf_words(page):
    return [Word(*w[:5]) for w in page.get_text("words")]


def bbox(words):
    return [round(value, 2) for value in (min(w.x0 for w in words), min(w.y0 for w in words),
                                          max(w.x1 for w in words), max(w.y1 for w in words))]


def visible_lines(words):
    lines = []
    for word in sorted(words, key=lambda item: ((item.y0 + item.y1) / 2, item.x0)):
        y = (word.y0 + word.y1) / 2
        if lines and abs(lines[-1][0] - y) <= 2.8:
            lines[-1][1].append(word)
        else:
            lines.append((y, [word]))
    return [(y, sorted(line, key=lambda word: word.x0)) for y, line in lines]


def join_words(words):
    return clean(" ".join(w.text for w in words))


def numeric_words(words):
    result = []
    for i, w in enumerate(words):
        if not AMOUNT.fullmatch(w.text):
            continue
        before = words[i - 1] if i else None
        after = words[i + 1] if i + 1 < len(words) else None
        separated_open = before and before.text == "(" and 0 <= w.x0 - before.x1 <= 4
        separated_close = after and after.text == ")" and 0 <= after.x0 - w.x1 <= 4
        if separated_open and not w.text.startswith("(") and (w.text.endswith(")") or separated_close):
            w = Word(before.x0, min(before.y0, w.y0), w.x1, max(before.y1, w.y1), f"({w.text}")
        if separated_close and w.text.startswith("(") and not w.text.endswith(")"):
            w = Word(w.x0, min(w.y0, after.y0), after.x1, max(w.y1, after.y1), f"{w.text})")
        if w.text.count("(") == w.text.count(")"):
            result.append(w)
    return result


def decimal_id(text):
    if text in DASHES or not AMOUNT.fullmatch(text) or text.count("(") != text.count(")"):
        return None
    cleaned = text.replace(".", "").replace(",", ".").replace("−", "-")
    return -Decimal(cleaned[1:-1]) if cleaned.startswith("(") else Decimal(cleaned)


def infer_endpoints(lines, layout):
    words = [w for y, line in lines if y > layout.header_y[1] for w in numeric_words(line) if w.text not in DASHES]
    endpoints = []
    for low, high in layout.value_windows:
        values = [w.x1 for w in words if low <= w.x1 <= high]
        if not values:
            raise ValueError("Kolom numerik tidak ditemukan dalam zona pilot")
        best = max(Counter(round(x, 1) for x in values), key=lambda x: sum(abs(x-y) <= 3 for y in values))
        if sum(abs(best-y) <= 3 for y in values) < 4:
            raise ValueError("Terlalu sedikit nilai yang sejajar untuk mengunci kolom tabel")
        endpoints.append(best)
    return tuple(endpoints)


def local_header(words, layout, endpoints):
    band = [w for w in words if layout.header_y[0] <= w.y0 <= layout.header_y[1]]
    markers = []
    for year, endpoint in zip(("2025", "2024"), endpoints):
        matches = [w for w in band if w.text.strip("/(),") == year and endpoint - 58 <= w.x1 <= endpoint + 7]
        if not matches:
            return None
        markers.append(max(matches, key=lambda w: (w.y0, w.x0)))
    if abs(markers[0].y0 - markers[1].y0) > 13 or markers[0].x1 >= markers[1].x0:
        return None
    return markers


def find_unit(page):
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks", flags=pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_IMAGES):
        if y0 < 190 and MONETARY_UNIT.search(clean(text)):
            return dict(unit_text=clean(text), unit_bbox=[round(v, 2) for v in (x0, y0, x1, y1)])
    return None


def extract_cells(doc_id, page_number, words, statement, layout, previous):
    lines = visible_lines(words)
    endpoints = infer_endpoints(lines, layout)
    anchors = local_header(words, layout, endpoints)
    if not anchors and (previous is None or any(abs(a-b) > 18 for a,b in zip(endpoints, previous["endpoints"]))):
        raise ValueError(f"{doc_id} hlm. {page_number}: header periode tidak terbukti")
    header_page = page_number if anchors else previous["header_page"]
    header = dict(filing_id=doc_id, statement=statement, page_pdf=page_number,
                  header_page=header_page, header_mode="printed" if anchors else "inherited",
                  current_year_bbox=bbox([anchors[0]]) if anchors else None,
                  comparative_year_bbox=bbox([anchors[1]]) if anchors else None,
                  endpoints=[round(x, 2) for x in endpoints])
    start_y = max(w.y1 for w in anchors) + 3 if anchors else layout.header_y[1] + 2
    cells = []
    pending_label = []
    for y, line in lines:
        if y < start_y:
            continue
        label_left = [w for w in line if w.x0 < layout.label_edge and w.x1 < endpoints[0] - 55]
        if len(label_left) >= 2 and NOTE_REF.fullmatch(label_left[-1].text) and label_left[-1].x0 - label_left[-2].x1 >= 12:
            label_left.pop()
        numeric = numeric_words(line)
        columns = [[w for w in numeric if low <= w.x1 <= high and (abs(w.x1 - endpoint) <= 7 or
                    (w.text in DASHES and abs(w.x1 - endpoint) <= 12))]
                   for endpoint, (low, high) in zip(endpoints, layout.value_windows)]
        has_numbers = any(columns)
        if not has_numbers:
            if label_left and not re.fullmatch(r"arus kas dari aktivitas (?:operasi|investasi|pendanaan)",
                                               join_words(label_left), re.I):
                if pending_label and not 4 <= y - pending_label[-1][0] <= 14:
                    pending_label.clear()
                pending_label.append((y, label_left))
            else:
                pending_label.clear()
            continue
        if label_left and pending_label and 4 <= y - pending_label[-1][0] <= 14:
            label_left = [word for _, group in pending_label[-4:] for word in group] + label_left
        pending_label.clear()
        english = [w for w in line if w.x0 > endpoints[1] + 12]
        label = join_words(label_left)
        unit_context = "table_default"
        if re.search(r"per saham|per share", f"{label} {join_words(english)}", re.I):
            unit_context = "per_share"
        row_id = f"{doc_id}:{statement}:{page_number}:{round(y, 1)}"
        for slot, matches in zip(("current", "comparative"), columns):
            raw = join_words(matches)
            state = "ambiguous" if len(matches) > 1 else ("missing" if not matches else
                    "dash" if raw in DASHES else "parsed")
            value = decimal_id(raw) if state == "parsed" else None
            value_bbox = bbox(matches) if matches else None
            cells.append(dict(evidence_id=f"{row_id}:{slot}", filing_id=doc_id, row_id=row_id, statement=statement,
                              page_pdf=page_number, header_page=header_page, column_role=slot,
                              label_id=label, label_en=join_words(english), value_raw=raw or None, value_printed=value,
                              parse_status=state, row_status="labeled" if label else "unlabeled", unit_context=unit_context,
                              label_bbox=bbox(label_left) if label_left else None, value_bbox=value_bbox))
    if not cells:
        raise ValueError(f"{doc_id} hlm. {page_number}: tidak ada baris tabel terikat ke kolom")
    return header, cells


def page_printed(page):
    y_min = page.rect.height - 65
    matches = [line[0].text for y, line in visible_lines(pdf_words(page)) if y >= y_min and
               len(line) == 1 and re.fullmatch(r"\d{1,3}", line[0].text)]
    return matches[0] if len(matches) == 1 else None


def extract_page(doc_id, ticker, page, section):
    items = []
    flags = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_IMAGES
    for x0, y0, x1, y1, text, index, _ in page.get_text("blocks", flags=flags):
        tidy = clean(text)
        if not tidy:
            continue
        lane = None
        if section == "calk":
            gutter = GUTTERS[ticker]
            lane = "id" if x1 <= gutter - 2 else "en" if x0 >= gutter + 2 else "mixed"
        items.append(dict(evidence_id=f"{doc_id}:p{page.number+1:03d}:b{index:03d}", filing_id=doc_id,
                          page_pdf=page.number+1, section=section, language_lane=lane, raw_text=text.rstrip(), text=tidy,
                          bbox_pt=[round(v, 2) for v in (x0, y0, x1, y1)]))
    info = dict(filing_id=doc_id, page_pdf=page.number+1, page_printed=page_printed(page), section=section,
                width_pt=round(page.rect.width, 2), height_pt=round(page.rect.height, 2), rotation=page.rotation,
                text_chars=sum(len(row["text"]) for row in items), block_count=len(items),
                layout_status="ocr_candidate" if not items else "wide_layout" if page.rect.width > 750 else "text")
    return info, items


def period_bounds(statement, slot):
    if statement == "neraca":
        return None, CURRENT_END if slot == "current" else date(2024, 12, 31)
    year = 2025 if slot == "current" else 2024
    return date(year, 1, 1), date(year, 3, 31)


def period_heading(page, statement, layout):
    clip = pymupdf.Rect(0, 0, page.rect.width, layout.header_y[1] + 8)
    heading = clean(page.get_text(clip=clip, sort=True))
    lower = heading.casefold()
    expected = has_period(lower, 2025, "Q1") and (has_period(lower, 2024, "Q4") if statement == "neraca"
                else bool(re.search(r"tiga bulan|three[- ]month", lower)))
    if not expected:
        raise ValueError(f"Judul periode tidak terverifikasi pada PDF hlm. {page.number + 1}")
    return heading


def statement_metrics(doc_id, cells, audit_rows, xlsx, xbrl):
    checks = []
    for expected in audit_rows:
        name = expected["metrik"]
        statement, pattern, key = METRICS[name]
        candidates = [r for r in cells if r["statement"] == statement and r["column_role"] == "current" and
                      r["parse_status"] == "parsed" and re.search(pattern, r["label_id"].casefold())]
        if name == "arus_kas_neto_aktivitas_operasi":
            candidates = [r for r in candidates if not re.search(r"sebelum|before", r["label_id"], re.I)]
        if len(candidates) != 1:
            raise ValueError(f"{doc_id} {name}: {len(candidates)} kandidat jelas: "
                             f"{[(r['page_pdf'], r['label_id']) for r in candidates]}")
        row = candidates[0]
        assert row["unit_context"] == "table_default"
        normalized = row["value_printed"] * row["table_unit_scale"]
        workbook, instance = Decimal(xlsx[key]), Decimal(xbrl[key])
        assert row["page_pdf"] == int(expected["halaman_pdf"]), (doc_id, name, row["page_pdf"])
        assert row["unit_page"] == int(expected["halaman_satuan_pdf"]), (doc_id, name, row["unit_page"])
        assert normalized == Decimal(expected["nilai_pdf_satuan_penuh"]) == workbook == instance, (doc_id, name, normalized)
        checks.append(dict(filing_id=doc_id, metric=name, evidence_id=row["evidence_id"], row_label=row["label_id"],
                           page_pdf=row["page_pdf"], header_page=row["header_page"], unit_page=row["unit_page"],
                           period_start=row["period_start"], period_end=row["period_end"], pdf_printed=row["value_raw"],
                           scale=row["table_unit_scale"], pdf_value_idr=normalized, xlsx_value_idr=workbook,
                           xbrl_value_idr=instance, xlsx_cell=xlsx[f"{key}_bukti"], xbrl_fact=xbrl[f"{key}_bukti"],
                           xlsx_diff_idr=workbook-normalized, xbrl_diff_idr=instance-normalized, status="cocok"))
    return checks


def run_filing(row, audit_rows, source):
    ticker = row["ticker"]
    doc_id = f"{ticker}-{PERIOD}"
    source_pdf = source / row["pdf_utama"]
    digest = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    if digest != row["sha256_pdf_utama"]:
        raise ValueError(f"Hash PDF berubah: {source_pdf}")
    xlsx_path = source_pdf.parent / row["berkas_xlsx"]
    xbrl_path = source_pdf.parent / row["berkas_xbrl"].split("!")[0]
    xlsx, xbrl = xlsx_details(xlsx_path.read_bytes()), xbrl_details(xbrl_path.read_bytes(), xbrl_path)
    for companion in (xlsx, xbrl):
        if companion["kode_isi"] != ticker or companion["akhir_isi"] != CURRENT_END.isoformat() or companion["awal_isi"] != "2025-01-01":
            raise ValueError(f"Identitas atau periode pendamping tidak cocok: {ticker}")
    if xlsx["cakupan"] != xbrl["cakupan"] or xlsx["mata_uang"] != "IDR" or any(xbrl[f"{key}_unit"] != "IDR" for _,_,key in METRICS.values()):
        raise ValueError(f"Cakupan atau mata uang pendamping berbeda: {ticker}")
    pages, blocks, headers, cells, header_tests = [], [], [], [], []
    with pymupdf.open(source_pdf) as pdf:
        chapter = {n: key for key, layout in LAYOUTS[ticker].items() for n in layout.pages}
        notes_start = int(row["halaman_awal_calk"])
        for page in pdf:
            n = page.number + 1
            section = "calk" if n >= notes_start else chapter.get(n, "ekuitas" if n > 3 else "pendahuluan")
            info, chunks = extract_page(doc_id, ticker, page, section)
            pages.append(info)
            blocks.extend(chunks)
        for statement, layout in LAYOUTS[ticker].items():
            prev, unit = None, None
            for n in layout.pages:
                page = pdf[n-1]
                local_unit = find_unit(page)
                if unit is None and local_unit:
                    unit = dict(unit_page=n, **local_unit)
                if unit is None:
                    raise ValueError(f"{doc_id} {statement}: satuan tidak ditemukan pada halaman awal")
                words = pdf_words(page)
                header, parsed = extract_cells(doc_id, n, words, statement, layout, prev)
                headers.append(header | unit | {"local_unit_present": bool(local_unit),
                                                "period_heading": period_heading(page, statement, layout)})
                if prev:
                    # Audit the inherited-header path by removing actual year markers from a copy of the input words.
                    stripped = [w for w in words if not (layout.header_y[0] <= w.y0 <= layout.header_y[1]
                                and w.text.strip("/(),") in {"2024", "2025"})]
                    inherited, test_cells = extract_cells(doc_id, n, stripped, statement, layout, prev)
                    observed = [(r["column_role"], r["value_raw"], r["value_bbox"]) for r in parsed]
                    replay = [(r["column_role"], r["value_raw"], r["value_bbox"]) for r in test_cells]
                    assert inherited["header_mode"] == "inherited" and inherited["header_page"] == prev["header_page"] and observed == replay, (doc_id, statement, n)
                    header_tests.append(dict(filing_id=doc_id, statement=statement, page_pdf=n,
                                             printed_header_page=header["header_page"], inherited_header_page=inherited["header_page"],
                                             compared_cells=len(observed), status="cocok"))
                prev = header
                for entry in parsed:
                    start, end = period_bounds(statement, entry["column_role"])
                    cells.append(entry | dict(period_start=start, period_end=end, unit_page=unit["unit_page"],
                                              table_unit_scale=10**6, table_currency="IDR", consolidation="consolidated"))
    return dict(filings=[dict(filing_id=doc_id, ticker=ticker, period=PERIOD, pdf_path=str(source_pdf.resolve()), sha256=digest,
                              page_count=len(pages), xlsx_path=str(xlsx_path.resolve()), xbrl_path=str(xbrl_path.resolve()))],
                pages=pages, text_blocks=blocks, table_headers=headers, table_cells=cells,
                header_tests=header_tests, reconciliation=statement_metrics(doc_id, cells, audit_rows, xlsx, xbrl))


SCHEMA = {
    "filings": "filing_id VARCHAR, ticker VARCHAR, period VARCHAR, pdf_path VARCHAR, sha256 VARCHAR, page_count INTEGER, xlsx_path VARCHAR, xbrl_path VARCHAR",
    "pages": "filing_id VARCHAR, page_pdf INTEGER, page_printed VARCHAR, section VARCHAR, width_pt DOUBLE, height_pt DOUBLE, rotation INTEGER, text_chars INTEGER, block_count INTEGER, layout_status VARCHAR",
    "text_blocks": "evidence_id VARCHAR, filing_id VARCHAR, page_pdf INTEGER, section VARCHAR, language_lane VARCHAR, raw_text VARCHAR, text VARCHAR, bbox_pt DOUBLE[]",
    "table_headers": "filing_id VARCHAR, statement VARCHAR, page_pdf INTEGER, header_page INTEGER, header_mode VARCHAR, current_year_bbox DOUBLE[], comparative_year_bbox DOUBLE[], endpoints DOUBLE[], unit_page INTEGER, unit_text VARCHAR, unit_bbox DOUBLE[], local_unit_present BOOLEAN, period_heading VARCHAR",
    "table_cells": "evidence_id VARCHAR, filing_id VARCHAR, row_id VARCHAR, statement VARCHAR, page_pdf INTEGER, header_page INTEGER, column_role VARCHAR, label_id VARCHAR, label_en VARCHAR, value_raw VARCHAR, value_printed DECIMAL(38,8), parse_status VARCHAR, row_status VARCHAR, unit_context VARCHAR, label_bbox DOUBLE[], value_bbox DOUBLE[], period_start DATE, period_end DATE, unit_page INTEGER, table_unit_scale BIGINT, table_currency VARCHAR, consolidation VARCHAR",
    "header_tests": "filing_id VARCHAR, statement VARCHAR, page_pdf INTEGER, printed_header_page INTEGER, inherited_header_page INTEGER, compared_cells INTEGER, status VARCHAR",
    "reconciliation": "filing_id VARCHAR, metric VARCHAR, evidence_id VARCHAR, row_label VARCHAR, page_pdf INTEGER, header_page INTEGER, unit_page INTEGER, period_start DATE, period_end DATE, pdf_printed VARCHAR, scale BIGINT, pdf_value_idr DECIMAL(38,0), xlsx_value_idr DECIMAL(38,0), xbrl_value_idr DECIMAL(38,0), xlsx_cell VARCHAR, xbrl_fact VARCHAR, xlsx_diff_idr DECIMAL(38,0), xbrl_diff_idr DECIMAL(38,0), status VARCHAR",
}


def write_parquets(out, results):
    out.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection:
        for table, schema in SCHEMA.items():
            columns = [column.split()[0] for column in schema.split(", ")]
            records = [row for result in results for row in result[table]]
            connection.execute(f"CREATE TABLE {table} ({schema})")
            connection.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' for _ in columns)})",
                                   [[row[name] for name in columns] for row in records])
            path = str((out / f"{table}.parquet").resolve()).replace("'", "''")
            connection.execute(f"COPY {table} TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    return {table: sum(len(result[table]) for result in results) for table in SCHEMA}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    audit = HERE / "audit"
    filings = {r["ticker"]: r for r in read_csv(audit / "validasi_filing_q1_2025.csv") if r["status_filing"] == "lolos"}
    checks = read_csv(audit / "rekonsiliasi_angka_q1_2025.csv")
    results = [run_filing(filings[ticker], [r for r in checks if r["ticker"] == ticker], args.source) for ticker in LAYOUTS]
    sizes = write_parquets(args.out, results)
    print(json.dumps(sizes, indent=2))


if __name__ == "__main__":
    main()
