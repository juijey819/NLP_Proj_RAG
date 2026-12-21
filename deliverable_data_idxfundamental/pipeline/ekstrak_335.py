"""Extract the audited PDF corpus into typed Parquet and keep unverified facts out of calculations."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
import re
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import pymupdf

from audit_lokal import HERE, read_csv
from cek_ulang_batch import (NATIVE_CASH, electronic_label, electronic_metadata, electronic_section,
                             extract_pdf_rows, verify_hash)
from pilot_ekstraksi import Word, bbox, clean, join_words, pdf_words, visible_lines
from uji_batch_ekstraksi import (AUDIT_METRICS, NOTES_TITLE, TITLES, amount_tokens, extract_page_facts,
                                statement_amount, unit_from_heading)


MANIFEST = HERE / "audit/tinjau_49_filing/manifest_filing_ditambah.csv"
INVENTORY = HERE / "audit/lokal_2023_2025/inventaris_berkas_lokal.csv"
AUDIT_Q1 = HERE / "audit/rekonsiliasi_angka_q1_2025.csv"
METRICS = {"aset": "neraca", "laba": "laba_rugi", "cfo": "arus_kas"}
AMRT_HASH = "6c3546359754f1305c204c061dbd87f768a180d9abddad039c5b5c13f3080423"
NUMBER = re.compile(r"(?:\(?[+−-]?\d+(?:[.,]\d+)*(?:[%*])?\)?|[-–—])\Z")
YEAR = re.compile(r"(?<!\d)20[0123]\d(?!\d)")
TEXT_FLAGS = pymupdf.TEXTFLAGS_WORDS & ~pymupdf.TEXT_PRESERVE_IMAGES
Q_END = {"Q1": (3, 31), "Q2": (6, 30), "Q3": (9, 30), "Q4": (12, 31)}

STR, INT, BIG, BOOL = pa.string(), pa.int32(), pa.int64(), pa.bool_()
FLOAT, DATE, MONEY = pa.float64(), pa.date32(), pa.decimal128(38, 8)
BOX = pa.list_(FLOAT)
CELL = pa.struct([("raw", STR), ("bbox_pt", BOX)])
SCHEMAS = {
    "filings": pa.schema([("filing_id", STR), ("ticker", STR), ("period", STR), ("sector", STR),
                          ("period_end", DATE), ("pdf_path", STR), ("sha256", STR), ("source_bytes", BIG),
                          ("expected_pages", INT), ("extracted_pages", INT), ("native_text_pages", INT),
                          ("scan_review_pages", INT), ("table_candidate_rows", INT),
                          ("xlsx_path", STR), ("xbrl_path", STR), ("status", STR), ("runtime_s", FLOAT)]),
    "pages": pa.schema([("filing_id", STR), ("page_pdf", INT), ("pdf_page_label", STR), ("section", STR),
                        ("width_pt", FLOAT), ("height_pt", FLOAT), ("rotation", INT), ("text_chars", INT),
                        ("block_count", INT), ("image_coverage_hint", FLOAT), ("table_rows", INT),
                        ("page_status", STR)]),
    "text_blocks": pa.schema([("evidence_id", STR), ("filing_id", STR), ("page_pdf", INT), ("section", STR),
                              ("order_on_page", INT), ("text", STR), ("raw_text", STR), ("bbox_pt", BOX)]),
    "table_rows": pa.schema([("evidence_id", STR), ("filing_id", STR), ("page_pdf", INT), ("section", STR),
                             ("row_bbox_pt", BOX), ("row_text", STR), ("label_hint", STR),
                             ("header_page_hint", INT), ("header_text_hint", STR), ("header_bbox_hint", BOX),
                             ("cells", pa.list_(CELL))]),
    "fact_evidence": pa.schema([("evidence_id", STR), ("filing_id", STR), ("metric", STR), ("method", STR),
                                ("page_pdf", INT), ("row_label", STR), ("value_raw", STR), ("value_bbox_pt", BOX),
                                ("header_page", INT), ("header_bbox_pt", BOX), ("unit_page", INT), ("unit_text", STR),
                                ("currency", STR), ("scale", BIG), ("period_start", DATE), ("period_end", DATE),
                                ("pdf_value", MONEY), ("xlsx_value", MONEY), ("xlsx_evidence", STR),
                                ("xbrl_value", MONEY), ("xbrl_evidence", STR), ("status", STR),
                                ("calculator_eligible", BOOL), ("reason", STR), ("candidate_count", INT),
                                ("alternative_pdf", STR), ("alternative_sha256", STR), ("alternative_page", INT),
                                ("alternative_bbox_pt", BOX), ("alternative_value_raw", STR), ("alternative_value", MONEY)]),
    "calculator_facts": pa.schema([("filing_id", STR), ("metric", STR), ("evidence_id", STR),
                                    ("value", MONEY), ("currency", STR), ("period_start", DATE), ("period_end", DATE)]),
}


def log_event(events, key, stage, status, message, *, page=None, metric=None):
    events.append(dict(filing_id=key, stage=stage, status=status, page_pdf=page, metric=metric, detail=message))


def period_bounds(period):
    year, quarter = period.split("-")
    month, day = Q_END[quarter]
    return date(int(year), 1, 1), date(int(year), month, day)


def select_jobs(prior_dir):
    rows = read_csv(MANIFEST)
    keys = {(r["ticker"], r["periode"]) for r in rows}
    if len(rows) != len(keys) or len(keys) != 335 or len({r["sha256_pdf"] for r in rows}) != 335:
        raise ValueError("Manifest must contain 335 distinct filing slots and 335 distinct PDF hashes")
    amrt = next(r for r in rows if (r["ticker"], r["periode"]) == ("AMRT", "2023-Q4"))
    if amrt["sha256_pdf"] != AMRT_HASH:
        raise ValueError("The reviewed digital AMRT revision is missing from the manifest")

    companions, anchors = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for item in read_csv(INVENTORY):
        if item["format"] in ("xlsx", "xbrl") and item["status_pendamping"] == "cocok":
            companions[item["ticker"], item["periode"]][item["format"]].append(item)
    reverse = {full: short for short, full in AUDIT_METRICS.items()}
    for row in read_csv(AUDIT_Q1):
        if row["halaman_pdf"] and row["angka_pdf_tercetak"] and row["nilai_pdf_satuan_penuh"]:
            anchors[row["ticker"], row["periode"]][reverse[row["metrik"]]] = row
    holds = {r["filing_id"]: r for r in read_csv(prior_dir / "rekonsiliasi_ulang_arus_kas.csv") if r["metric"] == "operasi"}
    if set(holds) != set(NATIVE_CASH) or any(r["status"] != "selisih_sumber" for r in holds.values()):
        raise ValueError("Expected four reviewed source conflicts")

    jobs = []
    for row in rows:
        slot = row["ticker"], row["periode"]
        job = dict(row, filing_id="-".join(slot), companions=dict(companions[slot]), q1_audits=anchors[slot])
        job["hints"] = {name: [int(n) for n in row[f"halaman_{field}"].split("|") if n.isdigit()]
                        for name, field in METRICS.items()}
        job["notes"] = [int(n) for n in row["halaman_calk"].split("|") if n.isdigit()]
        job["hold"] = holds.get(job["filing_id"])
        jobs.append(job)
    return jobs


def rows_on_page(lines, width, height, filing_id, page, section, inherited_header):
    """Keep amount-like cells as printed, using repeated column alignment on nearby rows."""
    prepared = []
    for y, line in lines:
        if len(line) < 2 or y <= 15 or height-y <= 18:
            continue
        numbers = []
        for i, word in enumerate(line):
            if word.x1 < .17*width or not NUMBER.fullmatch(word.text):
                continue
            left = line[i-1] if i else None
            right = line[i+1] if i+1 < len(line) else None
            if left and left.text == "(" and word.x0-left.x1 <= 4:
                word = Word(left.x0, min(word.y0, left.y0), word.x1, max(word.y1, left.y1), "("+word.text)
            if right and right.text == ")" and word.text.startswith("(") and right.x0-word.x1 <= 4:
                word = Word(word.x0, min(word.y0, right.y0), right.x1, max(word.y1, right.y1), word.text+")")
            if word.text.count("(") == word.text.count(")"):
                numbers.append(word)
        if numbers:
            prepared.append((y, line, numbers))

    rows = []
    headers = [(y, line, [w for w in line if YEAR.search(w.text)]) for y, line in lines]
    headers = [(y, line, years) for y, line, years in headers if len(years) >= 2 and len(line) < 20]
    for i, (y, line, nums) in enumerate(prepared):
        if len(nums)==1 and (nums[0].text in {"-", "–", "—"} or len(line)<3):
            continue
        nearby = [other for oy, _, other in prepared[max(0, i-9):i+10] if 0 < abs(oy-y) <= 95]
        cells = [w for w in nums if sum(any(abs(v.x1-w.x1) <= 5 for v in other) for other in nearby) >= 2]
        if not cells:
            continue
        first = cells[0]
        left = [w for w in line if w.x1 <= first.x0-2 and re.search(r"[^\W\d_]", w.text)]
        if len(cells)==1 and (not left or first.x0-left[-1].x1 < 14):
            continue
        if all(YEAR.fullmatch(cell.text) for cell in cells):
            continue
        header = next(((page, join_words(hline), bbox(years)) for hy, hline, years in reversed(headers)
                       if 5 < y-hy < 230 and sum(any(abs(w.x1-year.x1) <= 45 for w in cells) for year in years) >= 2),
                      inherited_header)
        header_page, header_text, header_box = header if header else (None, None, None)
        rows.append(dict(evidence_id=f"{filing_id}:p{page:04}:r{len(rows)+1:03}", filing_id=filing_id,
                         page_pdf=page, section=section, row_bbox_pt=bbox(line), row_text=join_words(line),
                         label_hint=join_words(left), header_page_hint=header_page, header_text_hint=header_text,
                         header_bbox_hint=header_box, cells=[dict(raw=w.text, bbox_pt=bbox([w])) for w in cells]))
    return rows


def page_labeling(job, document):
    anchors = {min(ns): METRICS[name] for name, ns in job["hints"].items() if ns} if job["status"] != "lolos_otomatis" else {}
    if anchors and job["notes"]:
        anchors[min(job["notes"])] = "calk"
    elif job["notes"]:
        last_statement = max(min(ns) for ns in job["hints"].values() if ns)
        probable = [n for n in job["notes"] if n > last_statement]
        if probable:
            for n in probable:
                page = document[n-1]
                clip = pymupdf.Rect(0, 0, page.rect.width, page.rect.height*.26)
                if NOTES_TITLE.search(page.get_text(clip=clip)):
                    anchors[n] = "calk_hint"
                    break
    return anchors


def read_references(job, events):
    valid = {}
    _, end = period_bounds(job["periode"])
    for fmt, items in job["companions"].items():
        if len(items) != 1:
            log_event(events, job["filing_id"], "source", "ambiguous_companion", f"{fmt}: {len(items)} audited files")
            continue
        row = items[0]
        try:
            verify_hash(row["path"], row["sha256"])
        except (OSError, ValueError) as err:
            log_event(events, job["filing_id"], "source", "companion_integrity_error", str(err))
            continue
        if row["kode_isi"] == job["ticker"] and row["akhir_isi"] == end.isoformat():
            valid[fmt] = row
    return valid


def anchored_value(page, raw, anchor_y=None, anchor_box=None, positive_padding=False):
    target = re.sub(r"\s+", "", raw).replace("−", "-")
    hits = []
    for y, line in visible_lines(pdf_words(page)):
        if anchor_y is not None and abs(y-anchor_y) > 8:
            continue
        for word, _ in amount_tokens(line):
            if re.sub(r"\s+", "", word.text).replace("−", "-") != target:
                continue
            if anchor_box and max(abs(a-b) for a,b in zip(word.bbox, anchor_box))>2:
                continue
            hits.append((bbox([word]), join_words(line)))
        if positive_padding and anchor_y is not None and re.fullmatch(r"\d{1,3}(?:,\d{3})+|\d+", target):
            # This audited BTPS PDF adds a closing parenthesis to positive values in its text layer.
            for i, word in enumerate(line):
                if word.text == target+")" and (i==0 or line[i-1].text!="("):
                    hits.append((bbox([word]), join_words(line)))
    if len(hits) != 1:
        raise ValueError(f"Expected one PDF anchor for {raw} on page {page.number+1}, found {len(hits)}")
    return hits[0]


def reviewed_candidate(document, job, metric):
    audit = job["q1_audits"].get(metric)
    if not audit or audit["sha256_pdf"] != job["sha256_pdf"]:
        return None
    page = int(audit["halaman_pdf"])
    raw = audit["angka_pdf_tercetak"]
    y = float(audit["posisi_y_pdf"]) if audit["posisi_y_pdf"] else None
    btps_padding = job["filing_id"]=="BTPS-2025-Q1"
    value_box, label = anchored_value(document[page-1], raw, anchor_y=y, positive_padding=btps_padding)
    if btps_padding:
        label = audit["bukti_baris_pdf"] or label
    factor = int(audit["faktor_skala_pdf"])
    amount = Decimal(audit["nilai_pdf_satuan_penuh"])
    if statement_amount(raw)*factor != amount:
        raise ValueError("Reviewed PDF numeral and normalized value disagree")
    return dict(method="audited_pdf_anchor", page_pdf=page, row_label=label, value_raw=raw, value_bbox_pt=value_box,
                unit_page=int(audit["halaman_satuan_pdf"]), unit_text=audit["satuan_tercetak_pdf"],
                currency=audit["mata_uang_pembanding"], scale=factor, pdf_value=amount)


def special_cash(document, job):
    hold = job["hold"]
    if hold["main_sha256"] != job["sha256_pdf"]:
        raise ValueError("Reviewed cash-flow main PDF differs from the manifest")
    page = int(hold["main_page"])
    box, label = anchored_value(document[page-1], hold["main_raw"], anchor_box=json.loads(hold["main_bbox"]))
    verify_hash(hold["electronic_pdf"], hold["electronic_sha256"])
    alternative_page = int(hold["electronic_page"])
    with pymupdf.open(hold["electronic_pdf"]) as alt:
        alt_box, _ = anchored_value(alt[alternative_page-1], hold["electronic_raw"],
                                    anchor_box=json.loads(hold["electronic_bbox"]))
    scale = int(hold["scale_printed"])
    values = Decimal(hold["main_value"]), Decimal(hold["electronic_value"])
    if values != (statement_amount(hold["main_raw"])*scale, statement_amount(hold["electronic_raw"])*scale):
        raise ValueError("Reviewed source amounts no longer match the printed cash-flow figures")
    return dict(method="reviewed_pdf_conflict", page_pdf=page, row_label=label,
                value_raw=hold["main_raw"], value_bbox_pt=box, header_page=int(hold["main_header_page"]),
                header_bbox_pt=json.loads(hold["main_header_bbox"]), unit_page=int(hold["main_unit_page"]),
                unit_text=hold["main_unit_text"], currency=hold["currency"], scale=scale, pdf_value=values[0],
                alternative_pdf=hold["electronic_pdf"], alternative_sha256=hold["electronic_sha256"],
                alternative_page=alternative_page, alternative_bbox_pt=alt_box,
                alternative_value_raw=hold["electronic_raw"], alternative_value=values[1])


def electronic_candidates(document, job, references):
    begin, end = period_bounds(job["periode"])
    info = references.get("xlsx", {})
    curr, scale = ("IDR", 1) if job["filing_id"]=="KLBF-2025-Q1" else (info.get("mata_uang"), int(info.get("skala") or 0))
    if not curr or not scale or end.month not in (3, 12):
        return {}, {}
    meta = electronic_metadata(document, job["ticker"], begin, end, curr, scale)
    parsed, headers = {}, {}
    for metric, family, label in (("aset", "2", "total_aset"), ("laba", "3", "laba_bersih"), ("cfo", "5", "operasi")):
        prior = date(end.year-1, 12, 31) if metric=="aset" else end.replace(year=end.year-1)
        _, pages, header = electronic_section(document, family, end, prior)
        for page in pages:
            headers[page] = (header.page, header.date_caption, header.date_bbox)
        observations = extract_pdf_rows(document, pages, header, electronic_label).get(label, [])
        parsed[metric] = [dict(method="electronic_section_header", page_pdf=r["page"], row_label=r["label"],
                               value_raw=r["raw"], value_bbox_pt=json.loads(r["value_bbox"]), header_page=r["header_page"],
                               header_bbox_pt=header.date_bbox, unit_page=meta["metadata_page"], unit_text=meta["scale_label"],
                               currency=curr, scale=scale, pdf_value=Decimal(r["value"])*scale) for r in observations]
    return parsed, headers


def native_candidates(document, job, page_heads):
    found = defaultdict(list)
    first = min(n for numbers in job["hints"].values() for n in numbers)
    last = min(first+37, len(document))
    if job["status"] != "lolos_otomatis" and job["notes"]:
        last = min(last, min(job["notes"])-1)
    unit = None
    item = {"sample_id": job["filing_id"], "periode": job["periode"]}
    for n in range(max(1, first-2), last+1):
        head = page_heads.get(n, "")
        if not head or NOTES_TITLE.search(head[:425]):
            continue
        if local := unit_from_heading(head):
            unit = (*local, n)
        if unit and n-unit[3]>4:
            unit = None
        metrics = [m for m,p in TITLES.items() if n in job["hints"][m] or re.search(p, head, re.I)]
        if not metrics or not unit:
            continue
        for r in extract_page_facts(document[n-1], {"page_pdf": n}, item, unit, metrics):
            if r["status"] != "candidate":
                continue
            found[r["metric"]].append(dict(method="native_pdf_geometry", page_pdf=n, row_label=r["label"],
                                           value_raw=r["raw_value"], value_bbox_pt=json.loads(r["value_bbox"]),
                                           header_page=n, header_bbox_pt=json.loads(r["header_current_bbox"]),
                                           unit_page=r["unit_page"], unit_text=r["unit_phrase"], currency=r["currency"],
                                           scale=r["scale"], pdf_value=Decimal(r["value_normalized"])))
    return found


def grade_fact(job, metric, candidates, references, events):
    begin, end = period_bounds(job["periode"])
    full = AUDIT_METRICS[metric]
    key = job["filing_id"]
    row = dict(filing_id=key, metric=full, evidence_id=f"{key}:fact:{metric}",
               candidate_count=len(candidates), calculator_eligible=False,
               period_start=None if metric=="aset" else begin, period_end=end)
    distinct = {(r["pdf_value"], r["currency"]) for r in candidates}
    chosen = min(candidates, key=lambda r:r["page_pdf"]) if len(distinct)==1 else None
    if chosen:
        row.update(chosen)
    checks = []
    for fmt, ref in references.items():
        if not ref.get(metric):
            continue
        value = Decimal(ref[metric])
        row[f"{fmt}_value"] = value
        row[f"{fmt}_evidence"] = ref.get(f"{metric}_bukti")
        unit = ref.get(f"{metric}_unit") if fmt=="xbrl" else ref.get("mata_uang")
        comparable = (chosen and chosen["currency"] == unit and "group entity" in ref["cakupan"].casefold()
                      and (metric=="aset" or ref["awal_isi"] == begin.isoformat()))
        checks.append(bool(comparable and row["pdf_value"]==value))

    if metric=="cfo" and job["hold"]:
        status, reason = "held_source_conflict", "Reviewed main PDF and electronic filing report different values"
    elif not chosen:
        status, reason = ("ambiguous_pdf_values", "Multiple distinct PDF observations") if distinct else (
            "pdf_value_unresolved", "No PDF subtotal with strong label, period column and unit evidence")
    elif not checks:
        status, reason = "no_reference", "No verified companion value available"
    elif not all(checks):
        status, reason = "needs_reconciliation", "A companion disagrees on value, currency, period, or scope"
    elif len(checks)==1:
        status, reason = "single_reference_match", "One comparable reference matched; held pending another source check"
    else:
        status, reason = "verified", "PDF, XLSX and XBRL agree"
        row["calculator_eligible"] = True
    row.update(status=status, reason=reason)
    if not row["calculator_eligible"]:
        log_event(events, key, "fact", status, reason, page=row.get("page_pdf"), metric=full)
    return row


def extract_filing(job):
    started = perf_counter()
    out = {name: [] for name in SCHEMAS}
    events = []
    key = job["filing_id"]
    path = Path(job["pdf_utama"])
    _, end = period_bounds(job["periode"])
    filing = dict(filing_id=key, ticker=job["ticker"], period=job["periode"], sector=job["sektor"], period_end=end,
                  pdf_path=str(path), sha256=job["sha256_pdf"], expected_pages=int(job["halaman_pdf"]), status="extracted")
    refs, candidates = {}, defaultdict(list)
    try:
        verify_hash(path, filing["sha256"])
        filing["source_bytes"] = path.stat().st_size
        refs = read_references(job, events)
        for fmt, ref in refs.items():
            filing[f"{fmt}_path"] = ref["path"]
        with pymupdf.open(path) as document:
            if document.needs_pass or len(document) != filing["expected_pages"]:
                raise ValueError("PDF is locked or page count differs from the audited manifest")
            headers = {}
            if "FinancialStatement-" in path.name:
                try:
                    parsed, headers = electronic_candidates(document, job, refs)
                    candidates.update(parsed)
                except (ValueError, LookupError) as err:
                    log_event(events, key, "table_header", "electronic_layout_unresolved", str(err))
            section = "other"
            heads = {}
            anchors = page_labeling(job, document)
            for page in document:
                n = page.number+1
                section = anchors.get(n, section)
                try:
                    textpage = page.get_textpage(flags=TEXT_FLAGS)
                    blocks = [(b, clean(b[4])) for b in textpage.extractBLOCKS() if b[6]==0 and clean(b[4])]
                    count = sum(len(t) for _,t in blocks)
                    width, height = page.cropbox.width, page.cropbox.height
                    head = clean(" ".join(b[4] for b,_ in sorted(blocks, key=lambda bt:(bt[0][1], bt[0][0]))
                                          if b[1] < min(180, .27*height)))[:2600]
                    heads[n] = head
                    page_blocks = [dict(evidence_id=f"{key}:p{n:04}:b{i:03}", filing_id=key, page_pdf=n,
                                        section=section, order_on_page=i, text=t, raw_text=b[4].rstrip(),
                                        bbox_pt=[round(coord,2) for coord in b[:4]]) for i,(b,t) in enumerate(blocks,1)]
                    image_ratio = None
                    if count < 70:
                        image_ratio = max(((pymupdf.Rect(i["bbox"]) & pymupdf.Rect(0,0,width,height)).get_area()/(width*height)
                                           for i in page.get_image_info()), default=0.0)
                    state = "ocr_review" if image_ratio is not None and image_ratio >= .35 else (
                        "native_text" if count >= 70 else "sparse_text" if count else "no_native_text")
                    page_tables = []
                    if state in ("native_text", "sparse_text"):
                        try:
                            words = [Word(*w[:5]) for w in textpage.extractWORDS()]
                            page_tables = rows_on_page(visible_lines(words),width,height,key,n,section,headers.get(n))
                        except (RuntimeError, ValueError, TypeError) as err:
                            log_event(events,key,"table_page","extract_failed",str(err),page=n)
                    if state in ("ocr_review", "no_native_text"):
                        log_event(events,key,"text_page",state,"Image-only or no native text available",page=n)
                    out["pages"].append(dict(filing_id=key,page_pdf=n,pdf_page_label=page.get_label() or None,
                                             section=section,width_pt=round(width,2),height_pt=round(height,2),
                                             rotation=page.rotation,text_chars=count,block_count=len(page_blocks),
                                             image_coverage_hint=image_ratio,table_rows=len(page_tables),page_status=state))
                    out["text_blocks"].extend(page_blocks)
                    out["table_rows"].extend(page_tables)
                except (RuntimeError, ValueError, TypeError, ZeroDivisionError) as err:
                    log_event(events,key,"text_page","extract_failed",str(err),page=n)
            if job["filing_id"] != "KLBF-2025-Q1":
                for metric, values in native_candidates(document, job, heads).items():
                    if not candidates.get(metric):
                        candidates[metric].extend(values)
            for metric in METRICS:
                try:
                    val = special_cash(document,job) if metric=="cfo" and job["hold"] else (
                        reviewed_candidate(document,job,metric) if job["filing_id"]!="KLBF-2025-Q1" else None)
                    if val:
                        candidates[metric] = [val]
                except (RuntimeError, OSError, ValueError, TypeError, IndexError) as err:
                    log_event(events,key,"fact_anchor","anchor_failed",str(err),metric=AUDIT_METRICS[metric])
                    if job["hold"] and metric=="cfo":
                        candidates[metric].clear()
    except Exception as err:
        filing["status"] = "extract_failed"
        log_event(events,key,"filing","extract_failed",f"{type(err).__name__}: {err}")
        candidates.clear()

    filing.update(extracted_pages=len(out["pages"]), native_text_pages=sum(r["text_chars"]>0 for r in out["pages"]),
                  scan_review_pages=sum(r["page_status"]=="ocr_review" for r in out["pages"]),
                  table_candidate_rows=len(out["table_rows"]),runtime_s=round(perf_counter()-started,3))
    if filing["status"]=="extracted" and filing["extracted_pages"]!=filing["expected_pages"]:
        filing["status"]="pages_missing"
    out["filings"].append(filing)
    for metric in METRICS:
        observation = grade_fact(job,metric,candidates[metric],refs,events)
        out["fact_evidence"].append(observation)
        if observation["calculator_eligible"]:
            out["calculator_facts"].append({col:observation["pdf_value"] if col=="value" else observation[col]
                                            for col in SCHEMAS["calculator_facts"].names})
    return out, events


def run(jobs, out, workers):
    # Exclusive directory creation prevents overlapping runs from mixing artifact sets.
    out.mkdir(parents=True)
    writers = {name: pq.ParquetWriter(out/f"{name}.parquet", schema, compression="zstd") for name,schema in SCHEMAS.items()}
    row_counts, fact_status, filing_status, page_status, event_status = (Counter() for _ in range(5))
    started = perf_counter()
    try:
        with (out/"log_gagal.csv").open("w",encoding="utf-8-sig",newline="") as stream, ProcessPoolExecutor(max_workers=workers) as pool:
            writer=csv.DictWriter(stream,fieldnames=("filing_id","stage","status","page_pdf","metric","detail"))
            writer.writeheader()
            queue=[pool.submit(extract_filing,job) for job in jobs]
            for i,future in enumerate(as_completed(queue),1):
                result, events=future.result()
                for name, rows in result.items():
                    if rows:
                        writers[name].write_table(pa.Table.from_pylist(rows,schema=SCHEMAS[name]))
                    row_counts[name]+=len(rows)
                writer.writerows(events)
                fact_status.update(r["status"] for r in result["fact_evidence"])
                filing_status.update(r["status"] for r in result["filings"])
                page_status.update(r["page_status"] for r in result["pages"])
                event_status.update((e["stage"],e["status"]) for e in events)
                # Futures own large results. Release the completed result from the submitted list.
                queue.remove(future)
                if i%20==0 or i==len(jobs):
                    stream.flush()
                    print(f"{i}/{len(jobs)} filings | {row_counts['pages']} pages | {perf_counter()-started:.1f}s",flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    stats = dict(filings=dict(filing_status),pages=dict(page_status),facts=dict(fact_status),rows=dict(row_counts),
                 seconds=round(perf_counter()-started,2),workers=workers,
                 log={f"{stage}.{status}":count for (stage,status),count in event_status.items()})
    (out/"ringkasan_run.json").write_text(json.dumps(stats,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(stats,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--prior-dir",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=min(5,os.cpu_count() or 1))
    parser.add_argument("--filing",action="append",help="Restrict a smoke test to an exact ticker-period ID")
    args=parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    jobs=select_jobs(args.prior_dir)
    if args.filing:
        selected=set(args.filing)
        jobs=[job for job in jobs if job["filing_id"] in selected]
        if len(jobs)!=len(selected):
            parser.error("Unknown filing ID")
    run(jobs,args.out,args.workers)


if __name__=="__main__":
    main()
