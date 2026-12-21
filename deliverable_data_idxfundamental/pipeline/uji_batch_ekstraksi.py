"""Stress the PDF extraction on 23 canonical filings and a scanned revision control."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter

import pymupdf

from audit_dataset import has_period
from audit_lokal import HERE, read_csv, write_csv, xbrl_details, xlsx_details
from pilot_ekstraksi import Word, bbox, clean, join_words, pdf_words, visible_lines


SAMPLE = (
    ("BBCA", "2025-Q1", "kontrol_pilot_dan_CALK_empat_kolom"),
    ("ICBP", "2025-Q1", "kontrol_pilot_dan_pemisahan_tahun_CALK"),
    ("BMRI", "2025-Q1", "konflik_PDF_pendamping"),
    ("BRIS", "2025-Q1", "bank_syariah"),
    ("BBRI", "2024-Q4", "bank_Q4_bilingual_panjang"),
    ("BBTN", "2023-Q4", "laporan_keuangan_tertanam_705_halaman"),
    ("AMRT", "2024-Q4", "ritel_Q4"),
    ("ASII", "2025-Q1", "IDR_miliar_dan_grup_multisektor"),
    ("TLKM", "2024-Q4", "IDR_miliar_Bahasa_Indonesia_Q4"),
    ("GOTO", "2024-Q4", "rugi_Q4"),
    ("GEMS", "2024-Q4", "USD_penuh_Q4"),
    ("ITMG", "2024-Q4", "USD_ribu_Q4"),
    ("AMMN", "2024-Q4", "USD_ribu_dan_kolom_beragam"),
    ("INCO", "2025-Q1", "USD_dan_XLSX_rusak"),
    ("MDKA", "2023-Q4", "USD_penuh_dan_Q4"),
    ("SMRA", "2023-Q4", "IDR_ribu_Q4"),
    ("PWON", "2025-Q1", "IDR_ribu_Q1"),
    ("MYOR", "2024-Q4", "IDR_penuh_Q4"),
    ("KLBF", "2025-Q1", "PDF_penyampaian_elektronik_IDR_penuh"),
    ("SILO", "2023-Q4", "laporan_keuangan_tertanam"),
    ("EXCL", "2024-Q4", "telko_Q4"),
    ("MAPI", "2024-Q4", "ritel_Q4"),
    ("MTEL", "2024-Q4", "header_generik_dan_tiga_tanggal"),
)

TITLES = {
    "aset": r"laporan (?:interim )?posisi keuangan|balance sheets?|financial position",
    "laba": r"laporan laba rugi|statements? of (?:interim |consolidated )*(?:profit or loss|income)|income statements?",
    "cfo": r"laporan arus kas|cash flows?|arus kas",
}
LABELS = {
    "aset": re.compile(r"^(?:jumlah aset|total aset|total assets)(?:\s+\d{1,2})?$", re.I),
    "laba": re.compile(r"^(?:laba|rugi|laba \(rugi\)|rugi \(laba\)) (?:bersih |neto )?(?:periode|tahun) berjalan(?: setelah pajak)?$|^(?:laba|rugi) (?:bersih|neto)(?: \((?:dipindahkan|pindahan)\))?$|^(?:net )?(?:income|profit|loss|profit \(loss\)|loss \(profit\)) for the (?:period|year)$|^net (?:income|profit|loss)(?: \((?:carried|brought) forward\))?$", re.I),
    "cfo": re.compile(r"\b(?:arus )?kas(?: (?:bersih|neto))\b.*(?:aktivitas|kegiatan) operasi|\bnet cash\b.*operating activities", re.I),
}
AUDIT_METRICS = dict(aset="total_aset", laba="laba_rugi_bersih_periode_berjalan", cfo="arus_kas_neto_aktivitas_operasi")
NOTES_TITLE = re.compile(r"catatan atas laporan keuangan|notes to the (?:interim |consolidated )*financial statements", re.I)
DECIMALS = re.compile(r"[\d.,]+\Z")
DASHES = {"-", "–", "—"}
UNIT = (
    ("USD", re.compile(r"(?:dolar|dollar)(?: amerika serikat| as| a\.s\.)?|u\.?s\.?\s*\$|\busd\b|united states dollars?", re.I)),
    ("IDR", re.compile(r"\brupiah\b|\bidr\b", re.I)),
)
SCALES = ((10**9, r"miliar|billion"), (10**6, r"juta|million"), (10**3, r"ribu|thousand"))


def duration_ms(start):
    return round((perf_counter() - start) * 1000, 2)


def statement_amount(raw):
    token = raw.strip().replace("−", "-")
    negative = token.startswith(("(", "-"))
    if token.count("(") != token.count(")"):
        return None
    token = token.strip("()+-")
    if not token or not DECIMALS.fullmatch(token):
        return None
    if not re.fullmatch(r"\d+|\d{1,3}(?:[.,]\d{3})+", token):
        return None
    if "," in token and "." in token:
        return None
    return (-1 if negative else 1) * int(re.sub(r"\D", "", token))


def amount_tokens(line):
    result = []
    for index, word in enumerate(line):
        text = word.text
        before = line[index - 1] if index else None
        after = line[index+1] if index+1 < len(line) else None
        if before and before.text == "(" and 0 <= word.x0-before.x1 <= 4 and not text.startswith("("):
            word = Word(before.x0, min(before.y0, word.y0), word.x1, max(before.y1, word.y1), "("+text)
        if after and after.text == ")" and 0 <= after.x0-word.x1 <= 4 and word.text.startswith("(") and not word.text.endswith(")"):
            word = Word(word.x0, min(word.y0, after.y0), after.x1, max(word.y1, after.y1), word.text+")")
        amount = statement_amount(word.text)
        if amount is not None or word.text in DASHES:
            result.append((word, amount))
    return result


def unit_from_heading(head):
    abbreviated = re.search(r"\brp\s*(?:juta|million|ribu|thousand|[’']000|miliar|billion)\b", head, re.I)
    if abbreviated:
        text=abbreviated[0]
        factor=next((value for value,pattern in SCALES if re.search(pattern,text,re.I)), 1000)
        return "IDR",factor,text
    marker = re.search(r"disajikan dalam|dinyatakan dalam|ditampilkan dalam|dalam (?:jutaan|ribuan|miliar|rupiah|dolar)|expressed in|presented in|stated in|in thousands of|in millions of|in billions of", head, re.I)
    if not marker:
        return None
    # One clause at a time avoids taking an unrelated currency from the translated column.
    fragment = head[marker.start():marker.start()+100]
    seen = [(match.start(), code) for code, pattern in UNIT if (match := pattern.search(fragment)) and
            (code != "USD" or not re.match(r"(?:disajikan|dalam|dinyatakan).*?rupiah", fragment, re.I))]
    if not seen:
        return None
    factor = next((value for value, pattern in SCALES if re.search(pattern, fragment, re.I)), 1)
    return min(seen)[1], factor, fragment


def profile_pages(document, item):
    pages = []
    flags = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_IMAGES
    for page in document:
        blocks = page.get_text("blocks", flags=flags)
        fragments = [clean(block[4]) for block in blocks if clean(block[4])]
        chars = sum(len(text) for text in fragments)
        head = clean(" ".join(block[4] for block in sorted(blocks, key=lambda b:(b[1],b[0]))
                              if block[1] < min(180, .27*page.rect.height)))[:2600]
        image_area = 0.0
        if chars < 70:
            image_area = max((pymupdf.Rect(x["bbox"]).get_area()/page.rect.get_area()
                              for x in page.get_image_info()), default=0.0)
        state = "scan_candidate" if chars < 70 and image_area >= .35 else "empty_or_sparse" if chars < 70 else "text"
        pages.append(dict(sample_id=item["sample_id"], page_pdf=page.number+1, text_characters=chars,
                          blocks=len(fragments), width_pt=round(page.rect.width,2), height_pt=round(page.rect.height,2),
                          rotation=page.rotation, image_ratio=round(image_area,3), status=state, head=head))
    return pages


def layout_labels(line, width):
    left = [w for w in line if w.x0 < width*.42]
    # Move separately aligned note numbers out of the label lane.
    while len(left)>1 and re.fullmatch(r"\d{1,2}[a-z]*(?:[,;]\d{1,2}[a-z]*)*", left[-1].text, re.I) and left[-1].x0-left[-2].x1 >= 12:
        left.pop()
    right = [w for w in line if w.x0 > width*.62 and not re.fullmatch(r"[\d.,()+−-]+", w.text)]
    return join_words(left), join_words(right)


def year_words(words, year, center, width, end_y):
    marker=re.compile(rf"(?:\d{{1,2}}[/.-]\d{{1,2}}[/.-])?{year}[/,()*]*\Z")
    return [w for w in words if 75 < w.y0 < min(260, end_y-9) and marker.fullmatch(w.text) and
            width*.30 < w.x0 < width*.93 and -.034*width <= center-w.x1 <= .095*width]


def two_current_columns(words, values, year, width, end_y):
    candidates = []
    for i, (left, number) in enumerate(values):
        if number is None:
            continue
        for right, _ in values[i+1:]:
            if not .035*width <= right.x1-left.x1 <= .26*width:
                continue
            for cy in year_words(words, year, left.x1, width, end_y):
                for py in year_words(words, year-1, right.x1, width, end_y):
                    if cy.x1 < py.x1 and abs(cy.y0-py.y0) <= 44:
                        score = abs(left.x1-cy.x1)+abs(right.x1-py.x1)+2*abs(cy.y0-py.y0)
                        candidates.append((score,left,right,cy,py))
    if not candidates:
        return None
    candidates.sort(key=lambda row:row[0])
    best = candidates[0]
    if any(abs(option[1].x1-best[1].x1)>10 and option[0]-best[0]<4 for option in candidates[1:]):
        return None
    return best[1:]


def extract_page_facts(page, page_info, item, unit, metrics):
    words = pdf_words(page)
    width = page.rect.width
    year = int(item["periode"][:4])
    infos = []
    prior_labels = []
    lines=visible_lines(words)
    for index,(y, line) in enumerate(lines):
        if y < 140 or y > page.rect.height-20:
            continue
        numbers = [(w,v) for w,v in amount_tokens(line) if width*.31 < w.x1 < width*.93 and
                   (v is None or abs(v) >= 1000)]
        left, right = layout_labels(line, width)
        if len(numbers)<2:
            if left or right:
                if prior_labels and y-prior_labels[-1][0]>15:
                    prior_labels.clear()
                prior_labels.append((y,left,right))
            continue
        prior = prior_labels[-3:] if prior_labels and 4 <= y-prior_labels[-1][0] <= 15 else []
        prior_labels.clear()
        long_left = clean(" ".join([x[1] for x in prior]+[left]))
        next_left=""
        if index+1 < len(lines) and 4 <= lines[index+1][0] - y <= 14:
            candidate = layout_labels(lines[index+1][1],width)[0]
            if re.match(r"^(?:aktivitas|kegiatan) operasi\b|^operating activities\b",candidate,re.I):
                next_left=candidate
        # Some printed rows share the baseline with their numeric value in the label strip.
        cutoff = min(w.x0 for w,_ in numbers)
        short_left = join_words([w for w in line if w.x1 < cutoff-1 and w.x0 < width*.42])
        for metric in metrics:
            patt=LABELS[metric]
            # CFO is frequently split between two neighboring text rows.
            options = (clean(f"{left} {next_left}"), long_left, short_left, left) if metric=="cfo" else (short_left,left,long_left)
            label = next((txt for txt in options if patt.search(txt) and
                          (metric!="cfo" or not re.search(r"sebelum|before|cash flows from operating activities$",txt,re.I))), None)
            if not label:
                continue
            selected = two_current_columns(words, numbers, year, width, y)
            status = "candidate" if selected and unit else "header_not_proven" if not selected else "unit_not_proven"
            ref = dict(sample_id=item["sample_id"], metric=metric, page_pdf=page_info["page_pdf"], label=label,
                       raw_value="", value_normalized="", raw_comparative="", currency="", scale="",
                       value_bbox="", header_current_bbox="", header_comparative_bbox="", unit_page="",
                       unit_phrase="", status=status)
            if selected:
                curr, comp, cy, py = selected
                ref.update(raw_value=curr.text, raw_comparative=comp.text, value_bbox=json.dumps(bbox([curr])),
                           header_current_bbox=json.dumps(bbox([cy])), header_comparative_bbox=json.dumps(bbox([py])))
            if unit:
                curr_code,scale,phrase,unit_page=unit
                ref.update(currency=curr_code,scale=scale,unit_page=unit_page,unit_phrase=phrase)
                if selected:
                    ref["value_normalized"] = str(statement_amount(selected[0].text)*scale)
            infos.append(ref)
    return infos


def compare_calk(document, item):
    if (item["ticker"],item["periode"]) == ("BBCA","2025-Q1"):
        # Verified coordinates for the real four-column mutual-fund continuation.
        rows=[]
        reference = {94: ("bri proteksi 90", ["500","507.016","-","-"]),
                     95: ("danareksa proteksi 85", ["-","-","500","505.896"])}
        for n,(label,expected) in reference.items():
            lines = visible_lines(pdf_words(document[n-1]))
            marker = next((y for y,line in lines if y > 100 and "maret/march 2025" in join_words(line).casefold()
                           and "desember/december 2024" in join_words(line).casefold() and
                           any(label in join_words(row).casefold() and ry > y for ry,row in lines)),None)
            if marker is None:
                raise ValueError("Pasangan header CALK BBCA tidak ditemukan")
            header = [join_words(line).casefold() for y,line in lines if marker<y<marker+45]
            assert sum(s.count("nilai tercatat") for s in header)>=2 and sum(s.count("jumlah unit") for s in header)>=2, (n,header)
            line = next(line for y,line in lines if y>marker and label in join_words(line).casefold())
            cells = [w for w,_ in amount_tokens(line) if w.x1>340]
            actual=[w.text for w in cells]
            assert actual==expected,(n,actual)
            for w,field in zip(cells,("qty_2025-03-31","carrying_value_idr_million_2025-03-31",
                                      "qty_2024-12-31","carrying_value_idr_million_2024-12-31")):
                rows.append(dict(sample_id=item["sample_id"], case="continued_four_columns", table_id="BBCA-C14-mutual-funds",
                                 page_pdf=n, header_pdf=n, row_label=label, column=field, value_raw=w.text,
                                 value_bbox=json.dumps(bbox([w])),status="cocok"))
        return rows
    if (item["ticker"],item["periode"]) == ("ICBP","2025-Q1"):
        # The same note continues, but the investment tables represent different intervals.
        detected=[]
        for n,year,quarter in ((54,2025,"Q1"),(55,2024,"Q4")):
            lines = visible_lines(pdf_words(document[n-1]))
            note = next(y for y,line in lines if re.match(r"^9\.\s+investasi jangka panjang",join_words(line),re.I))
            pattern = r"^periode tiga bulan yang berakhir" if quarter=="Q1" else r"^tahun yang berakhir"
            date_y,date_line = next((y,line) for y,line in lines if y>note and re.match(pattern,join_words(line),re.I))
            clause=join_words(date_line)
            assert has_period(clause.casefold(),year,quarter), (n,clause)
            detected.append(dict(sample_id=item["sample_id"],case="period_changes_within_same_note",table_id=f"ICBP-C9-{year}-{quarter}",
                                 page_pdf=n,header_pdf=n,row_label="investasi jangka panjang",column="reporting_period",
                                 value_raw=clause,value_bbox=json.dumps(bbox(date_line)),status="tetap_terpisah"))
        return detected
    return []


def read_companions(item):
    results={}
    for fmt, parser in (("xlsx",xlsx_details),("xbrl",xbrl_details)):
        entry=item.get(fmt)
        if not entry:
            continue
        path=Path(entry["path"])
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=entry["sha256"]:
            raise ValueError(f"Hash {fmt} berubah")
        result=parser(data,path) if fmt=="xbrl" else parser(data)
        end={"Q1":"03-31","Q4":"12-31"}[item["periode"][-2:]]
        if result.get("kode_isi")==item["ticker"] and result.get("akhir_isi")==f"{item['periode'][:4]}-{end}":
            results[fmt]=result
    return results


def grade(item, extracted, references):
    rows=[]
    for metric in LABELS:
        candidates=[r for r in extracted if r["metric"]==metric and r["status"]=="candidate"]
        paired=defaultdict(list)
        for r in candidates:
            paired[(r["currency"],r["value_normalized"])].append(r)
        status="not_found" if not candidates else "multiple_pdf_values" if len(paired)!=1 else "matched"
        if status=="not_found" and any(r["metric"]==metric for r in extracted):
            status="header_or_unit_unproven"
        chosen = min(candidates,key=lambda row:row["page_pdf"]) if status=="matched" else None
        row=dict(sample_id=item["sample_id"],ticker=item["ticker"],periode=item["periode"],metric=metric,
                 status=status,pdf_page="",pdf_raw="",pdf_full="",pdf_currency="",pdf_scale="",xref="",xlsx="",
                 reference_count=0,candidate_count=len(candidates),reason="")
        for fmt,field in (("xbrl","xref"),("xlsx","xlsx")):
            data=references.get(fmt,{})
            row[field]=data.get(metric,"")
        if chosen:
            row.update(pdf_page=chosen["page_pdf"],pdf_raw=chosen["raw_value"],pdf_full=chosen["value_normalized"],
                       pdf_currency=chosen["currency"],pdf_scale=chosen["scale"])
            actual=Decimal(chosen["value_normalized"])
            compared=[]
            for fmt,field in (("xbrl","xref"),("xlsx","xlsx")):
                data=references.get(fmt,{})
                if not row[field]:
                    continue
                unit=data.get(f"{metric}_unit") if fmt=="xbrl" else data.get("mata_uang")
                if unit!=chosen["currency"]:
                    row["reason"]+=f"{fmt}_currency;"
                    continue
                if metric!="aset" and data.get("awal_isi")!=f"{item['periode'][:4]}-01-01":
                    row["reason"]+=f"{fmt}_period_start;"
                    continue
                compared.append(actual==Decimal(row[field]))
            row["reference_count"]=len(compared)
            if not compared:
                row["status"]="no_comparable_reference"
            elif not all(compared):
                row["status"]="source_or_extraction_difference"
            elif len(compared)==1:
                row["status"]="matched_one_reference"
            audit=item.get("page_audit",{}).get(metric)
            if audit:
                if chosen["page_pdf"]!=int(audit["halaman_pdf"]) or actual!=Decimal(audit["nilai_pdf_satuan_penuh"]):
                    row["status"]="pdf_anchor_needs_review"
                else:
                    row["pdf_audit_status"]="match"
        if item.get("control_scan"):
            row.update(status="blocked_requires_ocr",reason="scan_control")
        rows.append(row)
    return rows


def run_item(item):
    start=perf_counter()
    input_path=Path(item["pdf_path"])
    data=input_path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=item["sha256"]:
        raise ValueError(f"PDF changed: {input_path}")
    hash_ms=duration_ms(start)
    pages,extracted,calk,issues=[],[],[],[]
    with pymupdf.open(stream=data,filetype="pdf") as doc:
        phase=perf_counter()
        pages=profile_pages(doc,item)
        text_ms=duration_ms(phase)
        phase=perf_counter()
        if not item.get("control_scan"):
            # Evidence from manifest marks the report block inside an annual-report container.
            lower,upper=item["window"]
            last_unit=None
            for profile in pages:
                n=profile["page_pdf"]
                if not lower<=n<=upper or profile["status"]!="text":
                    continue
                head=profile["head"]
                if NOTES_TITLE.search(head[:425]):
                    continue
                local_unit=unit_from_heading(head)
                if local_unit:
                    last_unit=(*local_unit,n)
                if last_unit and n-last_unit[3]>4:
                    last_unit=None
                metrics=[metric for metric,title in TITLES.items() if re.search(title,head,re.I) or n in item["hints"][metric]]
                if not metrics:
                    continue
                extracted.extend(extract_page_facts(doc[n-1],profile,item,last_unit,metrics))
            try:
                calk=compare_calk(doc,item)
            except (AssertionError, ValueError, StopIteration) as err:
                issues.append(f"calk_check_failed: {err}")
        table_ms=duration_ms(phase)
    phase=perf_counter()
    references=read_companions(item) if not item.get("control_scan") else {}
    metrics=grade(item,extracted,references)
    compare_ms=duration_ms(phase)
    scan=[r["page_pdf"] for r in pages if r["status"]=="scan_candidate"]
    pass_count=sum(r["status"] in ("matched","matched_one_reference") for r in metrics)
    summary={k:item[k] for k in ("sample_id","ticker","periode","reason","pdf_path","sha256")}
    summary.update(pages=len(pages),text_pages=sum(r["status"]=="text" for r in pages),
                   scan_pages=len(scan),sample_scan_pages="|".join(map(str,scan[:20])),
                   text_characters=sum(r["text_characters"] for r in pages),text_blocks=sum(r["blocks"] for r in pages),
                   pdf_size=len(data),hash_ms=hash_ms,text_ms=text_ms,table_ms=table_ms,compare_ms=compare_ms,
                   total_ms=duration_ms(start),matched_positions=pass_count,
                   status="requires_ocr" if item.get("control_scan") else "three_positions_match" if pass_count==3 else "needs_review",
                   companion_scales="|".join(str(d.get("skala")) for d in references.values() if d.get("skala")),
                   issues=" | ".join(issues))
    return summary, [{k:v for k,v in p.items() if k!="head"} for p in pages], metrics,extracted,calk


def read_jobs():
    files=read_csv(HERE/"audit/lokal_2023_2025/inventaris_berkas_lokal.csv")
    canonical={(r["ticker"],r["periode"]):r for r in read_csv(HERE/"audit/tinjau_49_filing/manifest_filing_ditambah.csv")}
    prior=defaultdict(dict)
    name_map={name:key for key,name in AUDIT_METRICS.items()}
    for row in read_csv(HERE/"audit/rekonsiliasi_angka_q1_2025.csv"):
        prior[row["ticker"],row["periode"]][name_map[row["metrik"]]]=row
    companions=defaultdict(list)
    for row in files:
        if row["format"] in ("xlsx","xbrl") and row["status_pendamping"]=="cocok":
            companions[(row["ticker"],row["periode"],row["format"])].append(row)
    jobs=[]
    for ticker,period,reason in SAMPLE:
        row=canonical[ticker,period]
        keys={"aset":"neraca","laba":"laba_rugi","cfo":"arus_kas"}
        hints={name:[int(n) for n in row[f"halaman_{field}"].split("|") if n.isdigit()] for name,field in keys.items()}
        evidence=[n for p in hints.values() for n in p]
        # The old automated manifest can include notes pages among hints. Only the early report block is searched.
        lower=max(1,min(evidence)-2)
        upper=min(int(row["halaman_pdf"]),lower+37)
        job=dict(sample_id=f"{ticker}-{period}",ticker=ticker,periode=period,reason=reason,pdf_path=row["pdf_utama"],
                 sha256=row["sha256_pdf"],window=(lower,upper),hints=hints,page_audit=prior[ticker,period])
        for fmt in ("xlsx","xbrl"):
            sub=companions[ticker,period,fmt]
            if len(sub)==1:
                job[fmt]=sub[0]
        jobs.append(job)
    control=next(r for r in files if Path(r["path"]).name=="AMRT_2023_Q4_AMRT LKT 2023 Revisi.pdf")
    jobs.append(dict(sample_id="AMRT-2023-Q4-scan",ticker="AMRT",periode="2023-Q4",reason="kontrol_revisi_berupa_pindai",
                     pdf_path=control["path"],sha256=control["sha256"],control_scan=True))
    return jobs


def probe_ocr(item, tessdata):
    """Check OCR text recovery on physical pages of the scan against the revised digital copy."""
    rows=[]
    known={14:(334,"34.246.183","total_aset"),17:(337,"3.484.025","laba_bersih"),
           20:(340,"6.817.021","arus_kas_operasi"),84:(404,"1.624.290","umur_piutang_direvisi"),
           134:(454,"1.625.586","risiko_kredit_direvisi")}
    number=re.compile(r"(?<!\d)\d{1,3}(?:\s*[.,]\s*\d{3})+(?!\d)|(?<!\d)\d{5,}(?!\d)")
    with pymupdf.open(item["pdf_path"]) as document:
        for n,(digital_page,expected,field) in known.items():
            page=document[n-1]
            phase=perf_counter()
            native=page.get_text().strip()
            try:
                layer=page.get_textpage_ocr(language="ind+eng",dpi=200,full=True,tessdata=str(tessdata))
                ocr=page.get_text(textpage=layer).strip()
                observed=next((m[0] for m in number.finditer(ocr) if re.sub(r"\D","",m[0])==expected.replace(".","")),"")
                status="angka_ditemukan" if observed else "angka_perlu_cek"
                error=""
            except (RuntimeError, ValueError) as failure:
                ocr,observed,status,error="","","ocr_error",str(failure)
            rows.append(dict(sample_id=item["sample_id"],page_pdf=n,digital_reference_page=digital_page,
                             metric=field,native_characters=len(native),ocr_characters=len(ocr),ocr_ms=duration_ms(phase),
                             expected_printed=expected,observed_token=observed,status=status,error=error))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--tessdata",type=Path,help="Optional Tesseract language data directory for the five-page scan check.")
    args=parser.parse_args()
    jobs=read_jobs()
    start=perf_counter()
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for k,result in enumerate(workers.map(run_item,jobs),1):
            results.append(result)
            print(f"{k}/{len(jobs)} {result[0]['sample_id']} {result[0]['status']} {result[0]['total_ms']:.0f}ms",flush=True)
    elapsed=duration_ms(start)
    summaries=[r[0] for r in results]
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/"waktu_dan_status_filing.csv",summaries)
    write_csv(args.out/"profil_halaman.csv",[row for r in results for row in r[1]])
    write_csv(args.out/"hasil_cek_pos.csv",[row for r in results for row in r[2]])
    write_csv(args.out/"bukti_kandidat_pdf.csv",[row for r in results for row in r[3]])
    write_csv(args.out/"hasil_uji_calk.csv",[row for r in results for row in r[4]])
    summary=dict(files=len(jobs),pages=sum(r["pages"] for r in summaries),
                 text_blocks=sum(r["text_blocks"] for r in summaries),workers=args.workers,wall_ms=elapsed,
                 median_text_ms=median(r["text_ms"] for r in summaries),
                 median_table_ms=median(r["table_ms"] for r in summaries),
                 filing_status=dict(Counter(r["status"] for r in summaries)),
                 position_status=dict(Counter(row["status"] for r in results for row in r[2])))
    if args.tessdata:
        ocr=probe_ocr(next(job for job in jobs if job.get("control_scan")),args.tessdata)
        write_csv(args.out/"uji_ocr_scan.csv",ocr)
        summary["ocr_status"]=dict(Counter(r["status"] for r in ocr))
        summary["median_ocr_ms"]=median(r["ocr_ms"] for r in ocr)
    (args.out/"ringkasan.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
