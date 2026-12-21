"""Load audited Parquet into DuckDB and verify the calculation and PDF citation paths."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import file_digest
from html import escape
import json
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4

import duckdb
import pymupdf
from PIL import Image, ImageDraw, ImageFont


TABLES = {
    "filings": "corpus.filings",
    "pages": "corpus.pages",
    "text_blocks": "corpus.text_blocks",
    "table_rows": "corpus.table_rows",
    "fact_evidence": "audit.fact_evidence",
    "calculator_facts": "kalkulasi.input_parquet",
}
METRICS = {
    "total_aset": "Total aset",
    "laba_rugi_bersih_periode_berjalan": "Laba bersih",
    "arus_kas_neto_aktivitas_operasi": "Arus kas operasi",
}
CFO = "arus_kas_neto_aktivitas_operasi"
HOLDS = {
    "BMRI-2025-Q1": (19, 25, -45_763_500_000_000),
    "BBRI-2024-Q4": (23, 25, -182_210_000_000),
    "GEMS-2024-Q4": (15, 28, -486_846),
    "EXCL-2024-Q4": (18, 21, 320_161_000_000),
}
CONTROLS = {
    ("KLBF", "2025-Q1"): ((30_579_056_120_481, 8), (1_110_457_824_400, 18), (344_563_868_884, 26)),
    ("AMRT", "2023-Q4"): ((34_246_183_000_000, 334), (3_484_025_000_000, 337), (6_817_021_000_000, 340)),
    ("BBCA", "2025-Q1"): ((1_533_763_445_000_000, 5), (14_146_990_000_000, 8), (35_183_351_000_000, 12)),
}

CALC_SELECT = """
CREATE VIEW kalkulasi.fakta AS
SELECT c.filing_id, f.ticker, f.period, c.metric, c.value, c.currency, c.period_start, c.period_end,
       c.evidence_id, f.pdf_path, u.pdf_uri || '#page=' || e.page_pdf AS pdf_uri,
       f.sha256 AS pdf_sha256, e.page_pdf, e.header_page, e.unit_page,
       e.value_raw, e.value_bbox_pt, e.row_label, e.scale
FROM kalkulasi.input_parquet AS c
JOIN audit.fact_evidence AS e ON e.evidence_id = c.evidence_id
  AND e.filing_id = c.filing_id AND e.metric = c.metric
JOIN corpus.filings AS f ON f.filing_id = c.filing_id
JOIN corpus.pages AS p ON p.filing_id = e.filing_id AND p.page_pdf = e.page_pdf
JOIN corpus.pdf_links AS u ON u.filing_id = f.filing_id
WHERE e.status = 'verified' AND e.calculator_eligible IS TRUE
  AND c.value = e.pdf_value AND c.value = e.xlsx_value AND c.value = e.xbrl_value
  AND c.currency = e.currency AND c.period_start IS NOT DISTINCT FROM e.period_start
  AND c.period_end = e.period_end AND c.period_end = f.period_end
  AND e.value_bbox_pt IS NOT NULL AND length(e.value_bbox_pt) = 4
  AND NOT EXISTS (
      SELECT 1 FROM audit.karantina_arus_kas AS k
      WHERE k.filing_id = c.filing_id AND k.metric = c.metric
  );

CREATE MACRO kalkulasi.fakta_filing(param_ticker, param_period) AS TABLE
    SELECT * FROM kalkulasi.fakta
    WHERE ticker = upper(trim(param_ticker)) AND period = upper(trim(param_period));

CREATE VIEW audit.bukti_arus_kas_ditahan AS
SELECT e.filing_id, e.metric, e.status, e.reason, e.currency, f.pdf_path, f.sha256 AS pdf_sha256,
       e.page_pdf, u.pdf_uri || '#page=' || e.page_pdf AS pdf_uri,
       e.pdf_value, e.value_raw, e.value_bbox_pt, e.scale,
       e.alternative_pdf, q.pdf_uri || '#page=' || e.alternative_page AS alternative_uri,
       e.alternative_sha256, e.alternative_page, e.alternative_value, e.alternative_value_raw,
       e.alternative_bbox_pt, e.alternative_value - e.pdf_value AS electronic_minus_main
FROM audit.karantina_arus_kas AS k
JOIN audit.fact_evidence AS e USING (filing_id, metric)
JOIN corpus.filings AS f USING (filing_id)
JOIN corpus.pdf_links AS u USING (filing_id)
JOIN audit.pdf_alternatif AS q USING (filing_id);
"""

QUERY_FILING = """
SELECT filing_id, metric, value, currency, period_start, period_end, pdf_path, pdf_uri,
       pdf_sha256, page_pdf, header_page, value_raw, value_bbox_pt, scale, evidence_id
FROM kalkulasi.fakta_filing(?, ?)
ORDER BY metric
"""

EXAMPLES = """-- Fakta kalkulasi dan halaman PDF sumber, satu baris per metrik.
SELECT metric, value, currency, period_start, period_end, page_pdf, header_page, pdf_path, pdf_uri
FROM kalkulasi.fakta_filing('KLBF', '2025-Q1')
ORDER BY CASE metric WHEN 'total_aset' THEN 1 WHEN 'laba_rugi_bersih_periode_berjalan' THEN 2 ELSE 3 END;

-- PDF digital AMRT Q4 2023.
SELECT metric, value, currency, page_pdf, pdf_uri
FROM kalkulasi.fakta_filing('AMRT', '2023-Q4');

-- Empat konflik CFO. COUNT bernilai 0 dan SUM bernilai NULL untuk setiap filing.
SELECT k.filing_id, count(c.evidence_id) AS cfo_count, sum(c.value) AS cfo_sum
FROM audit.karantina_arus_kas AS k
LEFT JOIN kalkulasi.fakta AS c USING (filing_id, metric)
GROUP BY k.filing_id ORDER BY k.filing_id;

-- Buka kedua versi PDF untuk peninjauan sumber.
SELECT filing_id, currency, pdf_value, page_pdf, pdf_uri, alternative_value,
       alternative_page, alternative_uri, electronic_minus_main
FROM audit.bukti_arus_kas_ditahan ORDER BY filing_id;
"""


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def records(connection, sql, args=()):
    result = connection.execute(sql, args)
    names = [column[0] for column in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


def scalar(connection, sql):
    return connection.execute(sql).fetchone()[0]


def load_parquet(connection, folder):
    manifest = json.loads((folder/"ringkasan_run.json").read_text(encoding="utf-8"))["rows"]
    for schema in ("corpus", "audit", "kalkulasi"):
        connection.execute(f"CREATE SCHEMA {schema}")
    counts = {}
    for stem, table in TABLES.items():
        connection.execute(f"CREATE TABLE {table} AS SELECT * FROM read_parquet(?)", [str(folder/f"{stem}.parquet")])
        counts[stem] = scalar(connection, f"SELECT count(*) FROM {table}")
        require(counts[stem] == manifest[stem], f"Parquet count mismatch: {stem}")
    require(counts["filings"] == 335 and counts["pages"] == 53_266 and counts["fact_evidence"] == 335*3,
            "Input does not match the audited filing cohort")
    for table, columns in (("corpus.filings", "filing_id"), ("corpus.pages", "filing_id, page_pdf"),
                           ("audit.fact_evidence", "filing_id, metric"), ("kalkulasi.input_parquet", "filing_id, metric")):
        collisions = scalar(connection, f"SELECT count(*) FROM (SELECT {columns} FROM {table} GROUP BY ALL HAVING count(*) > 1)")
        require(collisions == 0, f"Duplicate filing or fact key in {table}")

    connection.execute("CREATE TABLE corpus.pdf_links (filing_id VARCHAR PRIMARY KEY, pdf_uri VARCHAR NOT NULL)")
    files = connection.execute("SELECT filing_id,pdf_path FROM corpus.filings").fetchall()
    for filing_id, path in files:
        require(Path(path).is_file(), f"Missing canonical PDF: {filing_id}")
    connection.executemany("INSERT INTO corpus.pdf_links VALUES (?, ?)", [(key, Path(path).as_uri()) for key,path in files])

    connection.execute("""CREATE TABLE audit.karantina_arus_kas (
        filing_id VARCHAR NOT NULL, metric VARCHAR NOT NULL, PRIMARY KEY (filing_id, metric))""")
    connection.executemany("INSERT INTO audit.karantina_arus_kas VALUES (?, ?)", [(key, CFO) for key in HOLDS])
    connection.execute("CREATE TABLE audit.pdf_alternatif (filing_id VARCHAR PRIMARY KEY, pdf_uri VARCHAR NOT NULL)")
    alternate = connection.execute("""
        SELECT filing_id,alternative_pdf FROM audit.fact_evidence JOIN audit.karantina_arus_kas USING (filing_id,metric)
    """).fetchall()
    require(len(alternate)==len(HOLDS) and all(path and Path(path).is_file() for _,path in alternate),
            "Alternate PDFs from the cash-flow audit could not be resolved")
    connection.executemany("INSERT INTO audit.pdf_alternatif VALUES (?, ?)", [(key,Path(path).as_uri()) for key,path in alternate])
    connection.execute(CALC_SELECT)
    return counts


def require_blocked(connection):
    rows = connection.execute("""
        SELECT k.filing_id,count(c.evidence_id),sum(c.value)
        FROM audit.karantina_arus_kas k LEFT JOIN kalkulasi.fakta c USING (filing_id,metric)
        GROUP BY k.filing_id ORDER BY k.filing_id
    """).fetchall()
    require(rows == [(key,0,None) for key in sorted(HOLDS)], "A quarantined cash-flow value entered a calculation")
    return rows


def simulate_bad_import(connection):
    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute("""
            INSERT INTO kalkulasi.input_parquet (filing_id, metric, evidence_id, value, currency, period_start, period_end)
            SELECT filing_id,metric,evidence_id,pdf_value,currency,period_start,period_end
            FROM audit.fact_evidence JOIN audit.karantina_arus_kas USING (filing_id,metric)
        """)
        connection.execute("""
            UPDATE audit.fact_evidence e SET status='verified',calculator_eligible=TRUE,xlsx_value=pdf_value,xbrl_value=pdf_value
            FROM audit.karantina_arus_kas k WHERE e.filing_id=k.filing_id AND e.metric=k.metric
        """)
        require(scalar(connection,"SELECT count(*) FROM kalkulasi.input_parquet JOIN audit.karantina_arus_kas USING(filing_id,metric)")==4,
                "The guard test did not inject all four rows")
        require_blocked(connection)
        connection.execute("DELETE FROM audit.karantina_arus_kas")
        permitted = connection.execute("""
            SELECT filing_id FROM kalkulasi.fakta WHERE metric = ? AND filing_id IN (SELECT unnest(?))
        """, [CFO,list(HOLDS)]).fetchall()
        require({key for key, in permitted}==set(HOLDS),"The injected values would not have reached calculations without the guard")
    finally:
        connection.execute("ROLLBACK")


def check_calculations(connection, counts):
    require(scalar(connection,"SELECT count(*) FROM kalkulasi.fakta")==counts["calculator_facts"],"Calculation view lost or added facts")
    require(scalar(connection,"SELECT count(*) FROM kalkulasi.input_parquet JOIN audit.karantina_arus_kas USING(filing_id,metric)")==0,
            "The calculation Parquet already contains a quarantined row")
    require(scalar(connection,"SELECT count(*) FROM kalkulasi.fakta JOIN audit.fact_evidence USING(evidence_id) WHERE NOT calculator_eligible OR status<>'verified'")==0,
            "An unverified fact reached the calculation view")
    baseline = require_blocked(connection)
    simulate_bad_import(connection)
    require(require_blocked(connection)==baseline,"Quarantine changed after rolling back the simulation")

    controls = []
    for (ticker, period), expected in CONTROLS.items():
        rows = records(connection, QUERY_FILING, (ticker,period))
        by_metric = {row["metric"]:row for row in rows}
        require(set(by_metric)==set(METRICS), f"Missing fact for {ticker} {period}")
        for metric,(value,page) in zip(METRICS,expected):
            row = by_metric[metric]
            require((row["value"],row["page_pdf"],row["currency"])==(value,page,"IDR"), f"Control mismatch: {ticker} {metric}")
            controls.append(row)
    held = records(connection, "SELECT * FROM audit.bukti_arus_kas_ditahan ORDER BY filing_id")
    actual = {r["filing_id"]:(r["page_pdf"],r["alternative_page"],r["electronic_minus_main"]) for r in held}
    require(actual==HOLDS and all(r["status"]=="held_source_conflict" for r in held), "The four source differences do not match the audit")
    for key in HOLDS:
        ticker, period = key.split("-",1)
        available = records(connection, QUERY_FILING, (ticker,period))
        require({row["metric"] for row in available}==set(METRICS)-{CFO}, f"Quarantine unexpectedly changed other values for {key}")
    return controls, held, baseline


def numeral(text):
    compact = re.sub(r"\s+", "", text).replace("−", "-")
    require(re.fullmatch(r"\(?[+\-]?\d+(?:[,.]\d+)*\)?", compact) is not None, f"Not a PDF numeral: {text!r}")
    require(compact.count("(")==compact.count(")"), f"Unbalanced sign in PDF numeral: {text!r}")
    sign = -1 if compact.startswith(("-","(")) else 1
    return sign*int(re.sub(r"\D", "", compact))


def inspect_pdf_sources(controls, held):
    sources = defaultdict(list)
    for row in [*controls,*held]:
        filename = row["pdf_path"]
        raw_amount = row.get("value", row.get("pdf_value"))
        sources[filename].append(dict(digest=row["pdf_sha256"], page=row["page_pdf"], uri=row["pdf_uri"], raw=row["value_raw"],
                                      bbox=row["value_bbox_pt"], full_amount=raw_amount, scale=row.get("scale"),
                                      render=row["filing_id"]=="KLBF-2025-Q1", label=METRICS[row["metric"]]))
        if "alternative_pdf" in row:
            sources[row["alternative_pdf"]].append(dict(digest=row["alternative_sha256"],page=row["alternative_page"],
                                                        uri=row["alternative_uri"],raw=row["alternative_value_raw"],
                                                        bbox=row["alternative_bbox_pt"],scale=row["scale"],
                                                        full_amount=row["alternative_value"],render=False))
    proofs = []
    for filename, requests in sources.items():
        path=Path(filename)
        with path.open("rb") as file:
            digest=file_digest(file,"sha256").hexdigest()
        with pymupdf.open(path) as pdf:
            for item in requests:
                require(digest==item["digest"], f"PDF changed on disk: {path.name}")
                require(item["uri"]==f"{path.as_uri()}#page={item['page']}","PDF link points to the wrong document or physical page")
                page=pdf.load_page(item["page"]-1)
                box=pymupdf.Rect(item["bbox"])
                require(not box.is_empty and box in page.rect, f"Invalid citation box at {path.name}, p{page.number+1}")
                words=page.get_text("words",clip=box+(-2,-2,2,2),sort=True)
                observed=" ".join(p[4] for p in words)
                require(numeral(observed)==numeral(item["raw"]), f"PDF value differs at {path.name}, p{page.number+1}: {observed}")
                if item.get("scale") is not None:
                    require(Decimal(numeral(observed))*item["scale"]==item["full_amount"],"Source scale does not reproduce the queried value")
                if item["render"]:
                    clip=pymupdf.Rect(24,max(0,box.y0-23),page.rect.width-24,min(page.rect.height,box.y1+25))
                    zoom=1000/clip.width
                    pix=page.get_pixmap(matrix=pymupdf.Matrix(zoom,zoom),clip=clip,colorspace=pymupdf.csRGB,alpha=False)
                    image=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
                    draw=ImageDraw.Draw(image)
                    draw.rectangle((box.x0*zoom-pix.x-2,box.y0*zoom-pix.y-2,box.x1*zoom-pix.x+2,box.y1*zoom-pix.y+2),
                                   outline="#176297",width=2)
                    proofs.append((item["label"],item["page"],image))
    return sum(map(len,sources.values())), proofs


def write_csv(path, rows, fields):
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def format_value(value):
    digits, _, fraction = format(abs(value), "f").partition(".")
    fraction = fraction.rstrip("0")
    sign = "-" if value < 0 else ""
    return sign+f"{int(digits):,}".replace(",", ".")+(f",{fraction}" if fraction else "")


def source_link(uri, page):
    return f'<a href="{escape(uri,quote=True)}" target="_blank" rel="noopener">Buka PDF hlm. {int(page)}</a>'


def write_evidence(out, controls, held, aggregate, counts, pdf_checks, seconds, proofs):
    out.mkdir(exist_ok=False,parents=True)
    (out/"contoh_query.sql").write_text(EXAMPLES,encoding="utf-8")
    write_csv(out/"hasil_kueri.csv",controls,
              ("filing_id","metric","value","currency","period_start","period_end","page_pdf","header_page",
               "value_raw","pdf_path","pdf_uri","evidence_id"))
    write_csv(out/"uji_karantina.csv",[{**row,"calculator_count":n,"calculator_sum":total}
              for row,(_,n,total) in zip(held,aggregate)],
              ("filing_id","metric","status","currency","pdf_value","pdf_uri","alternative_value","alternative_uri",
               "electronic_minus_main","calculator_count","calculator_sum"))
    lines=[]
    for row in controls:
        lines.append(f"<tr><td>{escape(row['filing_id'])}</td><td>{METRICS[row['metric']]}</td>"
                     f"<td class=num>{format_value(row['value'])} {escape(row['currency'])}</td>"
                     f"<td>{source_link(row['pdf_uri'],row['page_pdf'])}</td></tr>")
    holds=[]
    for row in held:
        holds.append(f"<tr><td>{escape(row['filing_id'])}</td>"
                     f"<td>{source_link(row['pdf_uri'],row['page_pdf'])}</td>"
                     f"<td>{source_link(row['alternative_uri'],row['alternative_page'])}</td>"
                     f"<td class=num>{format_value(row['electronic_minus_main'])} {escape(row['currency'])}</td>"
                     "<td>0</td><td>NULL</td></tr>")
    try:
        title = ImageFont.truetype("arial.ttf",21)
    except OSError:
        title = ImageFont.load_default(size=21)
    canvas=Image.new("RGB",(1032,sum(image.height+52 for _,_,image in proofs)+58),"#e9f1f7")
    draw=ImageDraw.Draw(canvas)
    draw.text((16,14),"KLBF Q1 2025 — Bukti halaman dari hasil kueri DuckDB",fill="#17374d",font=title)
    y=54
    for label,page,image in proofs:
        draw.text((16,y),f"{label} · PDF hlm. {page}",fill="#17374d",font=title)
        canvas.paste(image,(16,y+30))
        y+=image.height+52
    canvas.save(out/"bukti_kueri_klbf.png",optimize=True)
    html=f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Uji kueri DuckDB dan bukti PDF</title>
<style>
body {{font:16px/1.55 system-ui,sans-serif;color:#142c3d;background:#f6f9fc;margin:0}}
main {{max-width:1000px;margin:3rem auto;padding:0 1.5rem}} table {{border-collapse:collapse;width:100%;margin:1rem 0 2rem;background:#fff}}
th,td {{padding:.6rem .8rem;border-bottom:1px solid #dae5ec;text-align:left}} th {{background:#e5edf4}}
a {{color:#055d8d}} a:hover {{text-decoration-thickness:2px}} .num {{text-align:right;font-variant-numeric:tabular-nums}}
img {{max-width:100%;height:auto}} code {{font-size:.95em}}
</style></head><body><main>
<h1>Uji kueri DuckDB dan bukti PDF</h1>
<p>Enam Parquet dimuat ke database. {counts['filings']} filing, {format_value(counts['pages'])} halaman, dan {counts['calculator_facts']} fakta layak kalkulasi.</p>
<p>Buka laporan HTML ini dari disk dengan browser untuk mengikuti tautan ke halaman PDF asli. Angka di tabel memakai satuan mata uang penuh.</p>
<table><thead><tr><th>Filing</th><th>Metrik</th><th>Nilai</th><th>Bukti sumber</th></tr></thead><tbody>{''.join(lines)}</tbody></table>
<img src="bukti_kueri_klbf.png" width="{canvas.width}" height="{canvas.height}" alt="Tiga angka KLBF pada halaman PDF yang dirujuk oleh kueri DuckDB">
<h2>Arus kas operasi yang ditahan</h2>
<p>Selisih dihitung dari PDF elektronik dikurangi PDF utama untuk keperluan audit. Empat nilai ini dikecualikan dari skema kalkulasi.</p>
<table><thead><tr><th>Filing</th><th>PDF utama</th><th>PDF elektronik</th><th>Selisih</th><th>COUNT</th><th>SUM</th></tr></thead><tbody>{''.join(holds)}</tbody></table>
<p>Dalam transaksi pengujian, empat baris dimasukkan kembali ke input kalkulasi dan ditandai cocok. Aturan karantina tetap menghasilkan <code>COUNT = 0</code> dan <code>SUM = NULL</code>. Transaksi uji dikembalikan.</p>
<p><a href="contoh_query.sql">SQL untuk mengulang kueri</a> · <a href="hasil_kueri.csv">Hasil kueri</a> · <a href="uji_karantina.csv">Hasil uji karantina</a></p>
</main></body></html>
"""
    (out/"UJI_KUERI_DAN_BUKTI.html").write_text(html,encoding="utf-8")
    summary=dict(imported_rows=counts,query_results=len(controls),pdf_cells_reopened=pdf_checks,
                 quarantined={key:dict(count=n,sum=total) for key,n,total in aggregate},
                 quarantine_simulation_passed=True, runtime_seconds=round(seconds,2))
    (out/"hasil_verifikasi.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary


def build(parquet, database, evidence):
    require(not database.exists() and not evidence.exists(), "The database or evidence output path already exists")
    database.parent.mkdir(parents=True,exist_ok=True)
    staging=database.with_name(f".{database.stem}-{uuid4().hex}.duckdb")
    started=perf_counter()
    try:
        with duckdb.connect(str(staging)) as connection:
            counts=load_parquet(connection,parquet)
            controls,held,aggregate=check_calculations(connection,counts)
            connection.execute("CHECKPOINT")
        pdf_checks,proofs=inspect_pdf_sources(controls,held)
        summary=write_evidence(evidence,controls,held,aggregate,counts,pdf_checks,perf_counter()-started,proofs)
        staging.rename(database)
        with duckdb.connect(str(database),read_only=True) as connection:
            require(require_blocked(connection)==aggregate,"Published database failed the quarantine test")
            require(records(connection,QUERY_FILING,("KLBF","2025-Q1"))==sorted(controls[:3],key=lambda row:row["metric"]),
                    "Published database failed to return the verified KLBF evidence")
        print(json.dumps(summary,ensure_ascii=False))
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet",type=Path,required=True)
    parser.add_argument("--database",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,required=True)
    args=parser.parse_args()
    build(args.parquet.resolve(),args.database.resolve(),args.evidence.resolve())


if __name__=="__main__":
    main()
