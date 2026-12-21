"""Retest the stalled KLBF, AMRT OCR, and cash flow observations from the audit batch."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from tempfile import gettempdir
from time import perf_counter
from zipfile import ZipFile

import cv2
from lxml import etree
import numpy as np
from openpyxl import load_workbook
from PIL import Image, ImageDraw
import pymupdf

from audit_lokal import HERE, currency, parse_date, read_csv, write_csv, xbrl_details, xlsx_details
from pilot_ekstraksi import bbox, clean, join_words, pdf_words, visible_lines
from uji_batch_ekstraksi import amount_tokens, read_jobs


OCR_FIXTURES = (
    (14, 334, "total_aset", "34.246.183"),
    (17, 337, "laba_bersih", "3.484.025"),
    (20, 340, "arus_kas_operasi", "6.817.021"),
    (84, 404, "umur_piutang_revisi", "1.624.290"),
    (134, 454, "risiko_kredit_revisi", "1.625.586"),
)
CASH_KEYS = ("operasi", "investasi", "pendanaan", "perubahan_neto", "kurs", "saldo_awal", "saldo_akhir")
XBRL_CASH = {
    "operasi": ("NetCashFlowsReceivedFromUsedInOperatingActivities", "CurrentYearDuration"),
    "investasi": ("NetCashFlowsReceivedFromUsedInInvestingActivities", "CurrentYearDuration"),
    "pendanaan": ("NetCashFlowsReceivedFromUsedInFinancingActivities", "CurrentYearDuration"),
    "perubahan_neto": ("NetIncreaseDecreaseInCashAndCashEquivalents", "CurrentYearDuration"),
    "kurs": ("EffectOfExchangeRateChangesOnCashAndCashEquivalents", "CurrentYearDuration"),
    "saldo_awal": ("CashAndCashEquivalentsCashFlows", "PriorEndYearInstant"),
    "saldo_akhir": ("CashAndCashEquivalentsCashFlows", "CurrentYearInstant"),
}
NATIVE_CASH = {
    "BMRI-2025-Q1": ((19,20), (342,420), "IDR", 10**6),
    "BBRI-2024-Q4": ((23,24), (269,407), "IDR", 10**6),
    "GEMS-2024-Q4": ((15,), (280,351), "USD", 1),
    "EXCL-2024-Q4": ((18,), (313,363), "IDR", 10**6),
}
MARKER = re.compile(r"\[(\d{7})\]")


def elapsed_ms(start):
    return round((perf_counter() - start) * 1000, 2)


def file_sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_hash(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Berkas berubah sejak audit: {path}")


def coordinates(rect):
    return [round(coord, 2) for coord in rect]


def gray_page(page, dpi, clip=None):
    px = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False, clip=clip)
    return np.frombuffer(px.samples, dtype=np.uint8).reshape(px.height, px.width).copy()


def register_pages(digital, scan, reference_box):
    dpi = 120
    sift = cv2.SIFT_create(nfeatures=3800)
    first, desc1 = sift.detectAndCompute(gray_page(digital, dpi), None)
    second, desc2 = sift.detectAndCompute(gray_page(scan, dpi), None)
    if desc1 is None or desc2 is None:
        raise ValueError("Fitur gambar kurang untuk mendaftarkan dua halaman")
    matches = [a for pair in cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc1, desc2, k=2)
               if len(pair) == 2 for a, b in [pair] if a.distance < .71 * b.distance]
    if len(matches) < 35:
        raise ValueError("Terlalu sedikit fitur yang cocok")
    points1 = np.float32([first[m.queryIdx].pt for m in matches])
    points2 = np.float32([second[m.trainIdx].pt for m in matches])
    affine, mask = cv2.estimateAffinePartial2D(points1, points2, method=cv2.RANSAC, ransacReprojThreshold=3.2)
    if affine is None or mask is None:
        raise ValueError("Pemetaan geometris tidak ditemukan")
    inside = mask.ravel().astype(bool)
    factor = dpi / 72
    extent = np.ptp(points1[inside], axis=0) / factor
    residual = np.linalg.norm(cv2.transform(points1[:, None, :], affine)[:, 0, :] - points2, axis=1)
    support = inside & (np.linalg.norm(points1 - np.array([(reference_box.x0+reference_box.x1)*factor/2,
                                                           (reference_box.y0+reference_box.y1)*factor/2]), axis=1) <= 170)
    if inside.sum() < 40 or inside.mean() < .48 or min(extent) < 125 or support.sum() < 5:
        raise ValueError("Registrasi lemah atau kurang didukung di sekitar sel rujukan")
    corners = np.float32([(reference_box.x0, reference_box.y0), (reference_box.x0, reference_box.y1),
                          (reference_box.x1, reference_box.y0), (reference_box.x1, reference_box.y1)]) * factor
    mapped = cv2.transform(corners[:, None, :], affine)[:, 0, :] / factor
    rect = pymupdf.Rect(*mapped.min(axis=0), *mapped.max(axis=0))
    return rect, int(inside.sum()), int(support.sum()), round(float(np.median(residual[inside])/factor), 3)


def cell_token(words, box):
    selected = [w for w in words if box.contains(pymupdf.Point((w[0]+w[2])/2, (w[1]+w[3])/2))]
    token = " ".join(w[4] for w in sorted(selected, key=lambda w: w[0]))
    compact = re.sub(r"\s+", "", token)
    digits = re.sub(r"[.,]", "", compact) if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+|\d{6,}", compact) else ""
    return token, digits


def ocr_cell(image, cell_ratio, tessdata, binary, dpi):
    if binary:
        _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    padded = cv2.copyMakeBorder(image, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    rgb = cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, rgb.shape[1], rgb.shape[0], rgb.tobytes(), False)
    pixmap.set_dpi(dpi, dpi)
    with pymupdf.open(stream=pixmap.pdfocr_tobytes(language="ind+eng", tessdata=str(tessdata)), filetype="pdf") as doc:
        page = doc[0]
        width = page.rect.width / padded.shape[1]
        height = page.rect.height / padded.shape[0]
        box = pymupdf.Rect((cell_ratio[0]*image.shape[1]+16)*width, (cell_ratio[1]*image.shape[0]+16)*height,
                           (cell_ratio[2]*image.shape[1]+16)*width, (cell_ratio[3]*image.shape[0]+16)*height)
        return cell_token(page.get_text("words"), box)


def ocr_one(task):
    scan_path, digital_path, tessdata, fixture = task
    scan_page, reference_page, metric, expected = fixture
    started = perf_counter()
    with pymupdf.open(scan_path) as scan, pymupdf.open(digital_path) as digital:
        image_page = scan[scan_page-1]
        matches = digital[reference_page-1].search_for(expected)
        if len(matches) != 1 or image_page.get_text().strip():
            raise ValueError(f"Rujukan OCR tidak unik atau PDF sudah memiliki teks: {metric}")
        mapped, inliers, nearby, residual = register_pages(digital[reference_page-1], image_page, matches[0])
        crop = (mapped + (-4, -3, 4, 3)) & image_page.rect
        gray = gray_page(image_page, 420, crop)
        surrounding = (mapped + (-170, -55, 152, 55)) & image_page.rect
        context = gray_page(image_page, 320, surrounding)
        ratio = ((crop.x0-surrounding.x0)/surrounding.width, (crop.y0-surrounding.y0)/surrounding.height,
                 (crop.x1-surrounding.x0)/surrounding.width, (crop.y1-surrounding.y0)/surrounding.height)
        gray_text, gray_digits = ocr_cell(context, ratio, tessdata, False, 320)
        bw_text, bw_digits = ocr_cell(context, ratio, tessdata, True, 320)
        full_ocr = image_page.get_textpage_ocr(language="ind+eng", dpi=200, full=True, tessdata=str(tessdata))
        full_text, full_digits = cell_token(image_page.get_text("words", textpage=full_ocr), crop)
    expected_digits = expected.replace(".", "")
    matches_count = (gray_digits, bw_digits, full_digits).count(expected_digits)
    status = "all_profiles_match" if matches_count == 3 else "needs_visual_review"
    return dict(metric=metric, scan_pdf=scan_path, scan_page=scan_page, reference_pdf=digital_path,
                reference_page=reference_page, expected_raw=expected, grayscale_ocr=gray_text, binary_ocr=bw_text,
                full_page_ocr_200_dpi=full_text, matching_profiles=matches_count,
                scan_bbox=json.dumps(coordinates(crop)), reference_bbox=json.dumps(coordinates(matches[0])),
                registration_inliers=inliers, nearby_inliers=nearby, median_residual_pt=residual,
                runtime_ms=elapsed_ms(started),status=status), gray


def run_ocr(jobs, output, tessdata):
    if not all((tessdata / f"{language}.traineddata").is_file() for language in ("ind", "eng")):
        raise ValueError(f"Data bahasa ind dan eng belum ada: {tessdata}")
    control = next(r for r in jobs if r.get("control_scan"))
    canonical = next(r for r in read_csv(HERE/"audit/tinjau_49_filing/manifest_filing_ditambah.csv")
                     if (r["ticker"],r["periode"]) == ("AMRT","2023-Q4"))
    verify_hash(control["pdf_path"],control["sha256"])
    verify_hash(canonical["pdf_utama"],canonical["sha256_pdf"])
    tasks = [(control["pdf_path"],canonical["pdf_utama"],tessdata,fixture) for fixture in OCR_FIXTURES]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(ocr_one, tasks))
    rows = [row for row, _ in results]
    wall_ms = elapsed_ms(started)
    for row in rows:
        row.update(scan_sha256=control["sha256"], reference_sha256=canonical["sha256_pdf"], batch_wall_ms=wall_ms)
    write_csv(output/"uji_ulang_ocr_amrt.csv", rows)
    width = max(array.shape[1] for _,array in results)+28
    sheet = Image.new("RGB", (max(420,width), sum(array.shape[0]+42 for _,array in results)), "white")
    draw = ImageDraw.Draw(sheet)
    y = 0
    for row,image in results:
        draw.text((12,y+7),f"PDF {row['scan_page']} | {row['metric']} | OCR: {row['grayscale_ocr'] or '-'}",fill="black")
        sheet.paste(Image.fromarray(image).convert("RGB"),(12,y+24))
        y+=image.shape[0]+42
    sheet.save(output/"bukti_ocr_amrt.png")
    print("OCR",[(r["scan_page"],r["grayscale_ocr"],r["binary_ocr"],r["full_page_ocr_200_dpi"],r["matching_profiles"]) for r in rows], flush=True)


@dataclass(frozen=True)
class TableHeader:
    page: int
    current: tuple[float, float]
    comparative: tuple[float, float]
    date_bbox: list[float]
    label_edge: float
    date_caption: str


def date_in_line(value, day):
    month_en = {1: "January", 3: "March", 12: "December"}[day.month]
    month_id = {1: "Januari", 3: "Maret", 12: "Desember"}[day.month]
    return bool(re.search(rf"\b0?{day.day}\s+(?:{month_en}|{month_id})\s+{day.year}\b|"
                          rf"\b{month_en}\s+0?{day.day},?\s+{day.year}\b", value, re.I))


def dates_for(period):
    year, quarter = period.split("-")
    month = {"Q1": 3, "Q4": 12}[quarter]
    return date(int(year),1,1), date(int(year),month,31)


def electronic_section(document, family, end, previous):
    markers=[]
    for page in document:
        marker=MARKER.search(page.get_text()[:300])
        if marker:
            markers.append((page.number+1,marker[1]))
    anchors=[(page,tag) for page,tag in markers if tag[1]==family]
    if len(anchors)!=1:
        raise ValueError(f"Lembar elektronik: perlu satu penanda untuk keluarga {family}, ditemukan {anchors}")
    first,code=anchors[0]
    after=next((page for page,_ in markers if page>first),len(document)+1)
    for _,line in visible_lines(pdf_words(document[first-1])):
        text=join_words(line)
        if not (date_in_line(text,end) and date_in_line(text,previous)):
            continue
        current=[w for w in line if w.text.strip("/(),")==str(end.year)]
        comparative=[w for w in line if w.text.strip("/(),")==str(previous.year)]
        if len(current)!=1 or len(comparative)!=1 or current[0].x1>=comparative[0].x0:
            continue
        a,b=current[0],comparative[0]
        return code,range(first,after),TableHeader(first,(a.x1-12,a.x1+45),(b.x1-10,b.x1+44),
                                                   bbox(line),a.x0-69,text)
    raise ValueError(f"Kepala tanggal bagian elektronik {code} tidak terikat pada kolom")


def electronic_metadata(document, ticker, begin, end, expected_currency, scale):
    pages=[page for page in document if "[1000000]" in page.get_text()[:300]]
    if len(pages)!=1:
        raise ValueError(f"Bagian informasi umum {ticker} tidak unik")
    page=pages[0]
    lines=visible_lines(pdf_words(page))
    rows=[(join_words(line),line) for _,line in lines]
    entity=next((line for text,line in rows if re.search(rf"Kode entitas\s+{ticker}\b",text,re.I)),None)
    start=next((line for text,line in rows if "current period start date" in text.casefold() and date_in_line(text,begin)),None)
    period=next((line for text,line in rows if "current period end date" in text.casefold() and date_in_line(text,end)),None)
    scope=next((line for text,line in rows if "group entity" in text.casefold() and "entitas grup" in text.casefold()),None)
    unit=next((line for text,line in rows if "mata uang pelaporan" in text.casefold() and currency(text)==expected_currency),None)
    scale_word={1:r"satuan penuh|full amount|satuan / unit",10**3:r"ribu|thousand",10**6:r"juta|million",10**9:r"miliar|billion"}[scale]
    scale_line=next((line for text,line in rows if ("pembulatan" in text.casefold() or "rounding" in text.casefold()) and
                     re.search(scale_word,text,re.I)),None)
    if not all((entity,start,period,scope,unit,scale_line)):
        raise ValueError(f"Informasi umum {ticker} tidak membuktikan emiten, periode, cakupan, mata uang dan skala")
    return dict(metadata_page=page.number+1,identity_bbox=json.dumps(bbox(entity)),period_bbox=json.dumps(bbox(period)),
                period_start_bbox=json.dumps(bbox(start)),scope_bbox=json.dumps(bbox(scope)),
                unit_bbox=json.dumps(bbox(unit)),scale_bbox=json.dumps(bbox(scale_line)),
                unit_label=join_words(unit),scale_label=join_words(scale_line))


def cash_label(text):
    text=text.casefold()
    if "terdiri dari" in text or "consist of" in text:
        return None
    cash="kas dan setara kas" in text
    if cash and "kurs" in text and re.search(r"efek|pengaruh|dampak",text):
        return "kurs"
    if cash and re.search(r"\bawal (?:periode|tahun)\b",text):
        return "saldo_awal"
    if cash and re.search(r"\bakhir (?:periode|tahun)\b",text):
        return "saldo_akhir"
    if cash and re.search(r"kenaikan|penurunan",text) and re.search(r"bersih|neto",text):
        return "perubahan_neto"
    if re.search(r"\b(?:arus )?kas (?:bersih|neto)\b",text) and not re.search(r"\bsebelum\b",text):
        for pattern,key in ((r"(?:aktivitas|kegiatan) operas", "operasi"),
                            (r"(?:aktivitas|kegiatan) investasi", "investasi"),
                            (r"(?:aktivitas|kegiatan) pendanaan", "pendanaan")):
            if re.search(pattern,text):
                return key
    if "kurs" in text and ("mata uang asing" in text or "perubahan nilai" in text) and re.search(r"efek|pengaruh|dampak",text):
        return "kurs"
    return None


def electronic_label(text):
    simple=text.casefold()
    if simple == "jumlah aset":
        return "total_aset"
    if simple == "jumlah laba (rugi)":
        return "laba_bersih"
    return cash_label(simple)


def extract_pdf_rows(document, pages, header, classify):
    output={}
    for n in pages:
        lines=[]
        for y,words in visible_lines(pdf_words(document[n-1])):
            values=amount_tokens(words)
            current=[(w,v) for w,v in values if header.current[0]<=w.x1<=header.current[1]]
            comparative=[(w,v) for w,v in values if header.comparative[0]<=w.x1<=header.comparative[1]]
            label=join_words([w for w in words if w.x0<header.label_edge and w.x1<header.current[0]-7])
            lines.append((y,current,comparative,label))
        for index,(y,current,comparative,label) in enumerate(lines):
            if len(current)!=1 or len(comparative)!=1 or current[0][1] is None:
                continue
            if y<40 or (n==header.page and header.date_bbox and y<=header.date_bbox[3]+3):
                continue
            # Include only immediately adjacent label lines, ending at the next amount-bearing row.
            prefix=[]
            suffix=[]
            for direction, fragments in ((-1,prefix),(1,suffix)):
                last=y
                for step in range(1,5):
                    target=index+direction*step
                    if not 0<=target<len(lines):
                        break
                    at,c,p,t=lines[target]
                    if abs(at-last)>15 or len(c)==len(p)==1 or not t:
                        break
                    fragments.append(t)
                    last=at
            options=(label,clean(" ".join([label,*suffix])),clean(" ".join([*reversed(prefix),label])),
                     clean(" ".join([*reversed(prefix),label,*suffix])))
            match=next(((metric,text) for text in options if (metric:=classify(text))),None)
            if not match:
                continue
            metric,text=match
            val,amount=current[0]
            observed=dict(page=n,raw=val.text,value=amount,label=text,value_bbox=json.dumps(bbox([val])),
                          header_page=header.page,header_bbox=json.dumps(header.date_bbox),header_text=header.date_caption,
                          comparative_raw=comparative[0][0].text)
            output.setdefault(metric,[]).append(observed)
    return output


def unique_metric(rows, name):
    if name not in rows or len({r["value"] for r in rows[name]})!=1:
        raise ValueError(f"Baris {name} belum terikat secara unik: {rows.get(name, [])}")
    return rows[name][0]


def run_klbf(jobs, output):
    start=perf_counter()
    job=next(r for r in jobs if r["sample_id"]=="KLBF-2025-Q1")
    verify_hash(job["pdf_path"],job["sha256"])
    for fmt in ("xlsx","xbrl"):
        verify_hash(job[fmt]["path"],job[fmt]["sha256"])
    workbook=xlsx_details(Path(job["xlsx"]["path"]).read_bytes())
    instance=xbrl_details(Path(job["xbrl"]["path"]).read_bytes(),Path(job["xbrl"]["path"]))
    begin,end=dates_for(job["periode"])
    assert workbook["awal_isi"]==instance["awal_isi"]==begin.isoformat()
    assert workbook["akhir_isi"]==instance["akhir_isi"]==end.isoformat()
    assert workbook["cakupan"]==instance["cakupan"] and "Group entity" in workbook["cakupan"]
    assert workbook["kode_isi"]==instance["kode_isi"]=="KLBF"
    assert workbook["skala"]==1 and workbook["mata_uang"]=="IDR"
    rows=[]
    with pymupdf.open(job["pdf_path"]) as doc:
        metadata=electronic_metadata(doc,"KLBF",begin,end,"IDR",1)
        for family,metric,key in (("2","total_aset","aset"),("3","laba_bersih","laba"),("5","operasi","cfo")):
            prior=date(2024,12,31) if family=="2" else date(2024,3,31)
            tag,pages,header=electronic_section(doc,family,end,prior)
            actual=unique_metric(extract_pdf_rows(doc,pages,header,electronic_label),metric)
            assert instance[f"{key}_unit"]=="IDR"
            assert Decimal(actual["value"])==Decimal(workbook[key])==Decimal(instance[key]),(metric,actual)
            rows.append(dict(filing_id=job["sample_id"],metric=metric,section=tag,pdf=job["pdf_path"],hash_pdf=job["sha256"],
                             period_start=begin if family!="2" else "",period_end=end,unit="IDR",scale=1,
                             xlsx_file=job["xlsx"]["path"],xlsx_cell=workbook[f"{key}_bukti"],xlsx_value=workbook[key],
                             xbrl_file=job["xbrl"]["path"],xbrl_fact=instance[f"{key}_bukti"],xbrl_value=instance[key],
                             status="cocok_tiga_sumber",
                             **actual,**metadata))
    write_csv(output/"klbf_ekstraksi_ulang.csv",rows)
    print("KLBF",[(r["metric"],r["page"],r["header_page"],r["raw"]) for r in rows],elapsed_ms(start),flush=True)


def main_cash_header(document, pages, endpoints, end):
    first=pages[0]
    current,prior=endpoints
    for _,line in visible_lines(pdf_words(document[first-1])):
        years=[w for w in line if re.fullmatch(r"\d{4}[/,()*]*",w.text)]
        a=next((w for w in years if w.text.startswith(str(end.year)) and 3<=current-w.x1<=45),None)
        b=next((w for w in years if w.text.startswith(str(end.year-1)) and 3<=prior-w.x1<=45),None)
        if a and b and a.x1<b.x1:
            return TableHeader(first,(current-14,current+12),(prior-14,prior+12),bbox([a,b]),a.x0-31,join_words(line))
    raise ValueError(f"Tahun kolom kas PDF fisik {first} tidak terikat")


def main_cash_metadata(page, end, unit, scale):
    lines = [(join_words(words), words) for _, words in visible_lines(pdf_words(page))]
    title = [(text, words) for text, words in lines if words[0].y0 < 165]
    assert any(date_in_line(text, end) for text, _ in title), f"Tanggal kas PDF fisik {page.number+1}"
    assert any("konsolidasian" in text.casefold() for text, _ in title), f"Cakupan kas PDF fisik {page.number+1}"
    signature = {("IDR", 10**6): r"jutaan rupiah|millions of rupiah", ("USD", 1): r"dolar amerika serikat|united states dollar"}[unit, scale]
    text, words = next((text, words) for text, words in title if re.search(signature, text, re.I))
    return dict(main_unit_text=text, main_unit_page=page.number+1, main_unit_bbox=json.dumps(bbox(words)))


def workbook_cash(job):
    path=Path(job["xlsx"]["path"])
    values=xlsx_details(path.read_bytes())
    workbook=load_workbook(path,read_only=True,data_only=True)
    observations={}
    try:
        for sheet in workbook:
            if not re.fullmatch(r"\d5\d{5}",sheet.title):
                continue
            for row,(label,value) in enumerate(sheet.iter_rows(max_col=2,values_only=True),1):
                metric=cash_label(str(label or ""))
                if metric in CASH_KEYS and value is not None:
                    if metric in observations:
                        raise ValueError(f"Dua nilai workbook untuk {metric}")
                    observations[metric]=(Decimal(str(value))*values["skala"],f"{sheet.title}!B{row}")
    finally:
        workbook.close()
    return values,observations


def instance_cash(job, begin, end):
    path=Path(job["xbrl"]["path"])
    values=xbrl_details(path.read_bytes(),path)
    with ZipFile(path) as file:
        xml=etree.fromstring(file.read(values["anggota"]),parser=etree.XMLParser(resolve_entities=False,no_network=True))
    facts={}
    expected = {
        "CurrentYearDuration": {"startDate": begin, "endDate": end},
        "PriorEndYearInstant": {"instant": date(end.year-1, 12, 31)},
        "CurrentYearInstant": {"instant": end},
    }
    for metric,(name,context_id) in XBRL_CASH.items():
        context=xml.xpath("./*[local-name()='context' and @id=$id]",id=context_id)
        assert len(context)==1 and not context[0].xpath(".//*[local-name()='explicitMember' or local-name()='typedMember']")
        period={etree.QName(el).localname: parse_date(el.text) for el in context[0].xpath("./*[local-name()='period']/*")}
        assert period=={field: day.isoformat() for field, day in expected[context_id].items()}
        matches=[f for f in xml if isinstance(f.tag,str) and etree.QName(f).localname==name and f.get("contextRef")==context_id]
        assert len(matches)==1,(metric,name,context_id)
        unit=xml.xpath("./*[local-name()='unit' and @id=$id]/*[local-name()='measure']/text()",id=matches[0].get("unitRef"))
        assert len(unit)==1 and currency(unit[0])==values["cfo_unit"]
        facts[metric]=(Decimal(matches[0].text),f"{values['anggota']}:{name}@{context_id}")
    return values,facts


def run_cash(jobs, output):
    started=perf_counter()
    rows,summary=[],[]
    comparison=read_csv(HERE/"audit/uji_batch_ekstraksi/hasil_cek_pos.csv")
    for key,(pages,endpoints,unit,scale) in NATIVE_CASH.items():
        job=next(r for r in jobs if r["sample_id"]==key)
        main_path=Path(job["pdf_path"])
        verify_hash(main_path,job["sha256"])
        for fmt in ("xlsx","xbrl"):
            verify_hash(job[fmt]["path"],job[fmt]["sha256"])
        begin,end=dates_for(job["periode"])
        previous=end.replace(year=end.year-1)
        wm,book=workbook_cash(job)
        xm,xbrl=instance_cash(job,begin,end)
        assert wm["kode_isi"]==xm["kode_isi"]==job["ticker"] and wm["awal_isi"]==xm["awal_isi"]==begin.isoformat()
        assert wm["akhir_isi"]==xm["akhir_isi"]==end.isoformat() and wm["cakupan"]==xm["cakupan"] and "Group entity" in wm["cakupan"]
        assert wm["mata_uang"]==xm["cfo_unit"]==unit and wm["skala"]==scale
        electronic_path,=main_path.parent.glob("*_FinancialStatement-*.pdf")
        electronic_hash=file_sha256(electronic_path)
        with pymupdf.open(main_path) as native, pymupdf.open(electronic_path) as electronic:
            main_meta=main_cash_metadata(native[pages[0]-1],end,unit,scale)
            native_header=main_cash_header(native,pages,endpoints,end)
            native_rows=extract_pdf_rows(native,pages,native_header,cash_label)
            form_meta=electronic_metadata(electronic,job["ticker"],begin,end,unit,scale)
            form_section,form_pages,form_header=electronic_section(electronic,"5",end,previous)
            electronic_rows=extract_pdf_rows(electronic,form_pages,form_header,cash_label)
        audited=next(r for r in comparison if r["sample_id"]==key and r["metric"]=="cfo")
        native_values,form_values={},{}
        for metric in CASH_KEYS:
            a=unique_metric(native_rows,metric)
            b=unique_metric(electronic_rows,metric)
            av,bv=Decimal(a["value"])*scale,Decimal(b["value"])*scale
            assert bv==book[metric][0]==xbrl[metric][0],(key,metric,bv,book[metric],xbrl[metric])
            if metric=="operasi":
                assert av==Decimal(audited["pdf_full"]) and a["page"]==int(audited["pdf_page"])
            native_values[metric],form_values[metric]=av,bv
            rows.append(dict(filing_id=key,metric=metric,currency=unit,scale_printed=scale,main_pdf=str(main_path),
                             period_start=begin,period_end=end,scope=wm["cakupan"],
                             main_sha256=job["sha256"],main_page=a["page"],main_label=a["label"],main_bbox=a["value_bbox"],
                             main_raw=a["raw"],main_value=av,main_header_page=a["header_page"],main_header_bbox=a["header_bbox"],
                             electronic_pdf=str(electronic_path),electronic_sha256=electronic_hash,electronic_section=form_section,
                             electronic_page=b["page"],electronic_label=b["label"],electronic_bbox=b["value_bbox"],
                             electronic_raw=b["raw"],electronic_value=bv,electronic_header_page=b["header_page"],
                             electronic_header_bbox=b["header_bbox"],xlsx_file=job["xlsx"]["path"],xlsx_cell=book[metric][1],
                             xlsx_value=book[metric][0],xbrl_file=job["xbrl"]["path"],xbrl_fact=xbrl[metric][1],xbrl_value=xbrl[metric][0],
                             electronic_minus_main=bv-av,status="cocok" if bv==av else "selisih_sumber",**main_meta,**form_meta))
        for side in (native_values,form_values):
            assert sum(side[k] for k in CASH_KEYS[:3])==side["perubahan_neto"],(key,side)
            assert side["saldo_awal"]+side["perubahan_neto"]+side["kurs"]==side["saldo_akhir"],(key,side)
        diff={k:form_values[k]-native_values[k] for k in CASH_KEYS}
        summary.append(dict(filing_id=key,currency=unit,**{k:str(v) for k,v in diff.items()},
                            status="hold_for_calculator", reason="PDF utama dan penyampaian elektronik berbeda pada arus kas operasi"))
    write_csv(output/"rekonsiliasi_ulang_arus_kas.csv",rows)
    write_csv(output/"ringkasan_selisih_arus_kas.csv",summary)
    print("Cash",summary,elapsed_ms(started),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--tessdata",type=Path,default=Path(gettempdir())/"indofundamental-tessdata-fast-4.1.0")
    parser.add_argument("--only",choices=("ocr","klbf","cash"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=read_jobs()
    if args.only in (None,"klbf"):
        run_klbf(jobs,args.out)
    if args.only in (None,"cash"):
        run_cash(jobs,args.out)
    if args.only in (None,"ocr"):
        run_ocr(jobs,args.out,args.tessdata)


if __name__=="__main__":
    main()
