"""Build and evaluate the local BBCA/KLBF CALK retrieval pilot."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from hashlib import file_digest
from html import escape
import json
from math import log1p
from pathlib import Path
import re
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

import duckdb
import numpy as np
import pymupdf
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer


COLLECTION = "calk_q1_2025_pilot"
PERIOD = "2025-Q1"
ISSUERS = ("BBCA", "KLBF")
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
VECTOR_SIZE = 384
MODEL_TOKENS = 128
CHUNK_TOKENS = 96
OVERLAP = 24
POLICY_CODE = "1610000"
DISCLOSURE_CODES = {"1611100", "1632000", "1671000", "1691100", "1693100"}
MARKER = re.compile(r"^\[(\d{7}[a-z]?)(?:_[A-Z]+)?\]\s*(.*)")
WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
TERM = re.compile(r"[^\W_]+", re.UNICODE)
STOP_TERMS = set("yang dan pada dari dengan atau untuk dalam apa bagaimana apakah mana oleh sebagai antara "
                 "yang ini itu tersebut telah adalah can is are was were a an and or in for to of each the what which how "
                 "bca bbca kalbe klbf".split())
PT_TOP = 117
FINANCIAL_METRICS = {"aset": "total_aset", "laba": "laba_rugi_bersih_periode_berjalan", "cfo": "arus_kas_neto_aktivitas_operasi"}
EXPECTED_HELD = (("BMRI","2025-Q1"),("BBRI","2024-Q4"),("GEMS","2024-Q4"),("EXCL","2024-Q4"))


@dataclass(frozen=True)
class SearchCase:
    ticker: str
    question: str
    pages: tuple[int, ...]
    anchor: str


CASES = (
    SearchCase("BBCA", "Bagaimana BCA menentukan stage 1, stage 2, dan stage 3 untuk penurunan nilai aset keuangan?",
               (47,48), r"stage 2|peningkatan risiko kredit yang signifikan|significant increase in credit risk"),
    SearchCase("BBCA", "Kapan program pembelian kembali saham BCA yang diumumkan 25 Maret 2025 dimulai dan berakhir?",
               (21,), r"26 (?:maret|march) 2025|24 (?:juni|june) 2025"),
    SearchCase("BBCA", "Apa tanggung jawab ALCO dalam mengelola risiko likuiditas dan pendanaan BCA?",
               (153,), r"alco"),
    SearchCase("BBCA", "How are financial assets at amortised cost initially and subsequently measured?",
               (38,39), r"effective interest|suku bunga efektif"),
    SearchCase("KLBF", "Dalam pengukuran biaya persediaan Kalbe, kapan metode biaya rata-rata dan FIFO dipakai?",
               (33,), r"fifo|rata-rata bergerak"),
    SearchCase("KLBF", "Bagaimana kebijakan penurunan nilai untuk goodwill dan aset takberwujud Kalbe?",
               (34,37), r"goodwill|takberwujud"),
    SearchCase("KLBF", "Apakah persediaan Kalbe dilindungi dari risiko kebakaran dan kebanjiran?",
               (60,), r"kebakaran|kebanjiran"),
    SearchCase("KLBF", "Metode apa yang dipakai Kalbe untuk menghitung penyusutan aset tetap?",
               (34,37,46), r"garis lurus"),
    SearchCase("KLBF", "Kurs mana yang digunakan Kalbe untuk menyesuaikan aset dan kewajiban moneter valuta asing pada akhir periode?",
               (37,), r"bank indonesia"),
    SearchCase("KLBF", "Apa pengungkapan Kalbe mengenai pembelian dari pihak berelasi dan konsentrasi satu pemasok?",
               (65,), r"pihak berelasi|satu pihak pemasok"),
)
ADDITIONAL_CASES = (
    SearchCase("BBCA", "Berdasarkan akta siapa Bank Central Asia didirikan di Semarang?",
               (14,), r"soeprapto|10 agustus 1955"),
    SearchCase("KLBF", "Kapan kewajiban kini yang timbul dari peristiwa masa lalu diakui sebagai provisi?",
               (35,), r"kewajiban kini|provisi"),
    SearchCase("KLBF", "Komponen apa saja yang diperhitungkan dalam biaya perolehan aset hak guna?",
               (37,), r"biaya langsung awal|liabilitas sewa"),
)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def db_rows(db, sql, params=()):
    result=db.execute(sql,params)
    fields=[c[0] for c in result.description]
    return [dict(zip(fields,row)) for row in result.fetchall()]


def tidy(text):
    return " ".join(text.split())


def lexical_terms(text):
    words=TERM.findall(text.casefold())
    terms=[word for word in words if word not in STOP_TERMS]
    terms.extend(f"{a} {b}" for a,b in zip(words,words[1:]) if a not in STOP_TERMS and b not in STOP_TERMS)
    return Counter(terms)


class BM25:
    def __init__(self, vocabulary, avg_length):
        self.vocabulary=vocabulary
        self.avg_length=avg_length

    @classmethod
    def fit(cls,payloads):
        counts=Counter()
        lengths=[]
        for p in payloads:
            terms=lexical_terms(p["text"])
            counts.update(terms.keys())
            lengths.append(terms.total())
        n=len(payloads)
        vocabulary={term:(i,log1p((n-frequency+.5)/(frequency+.5)))
                    for i,(term,frequency) in enumerate(sorted(counts.items()))}
        return cls(vocabulary,sum(lengths)/n)

    @classmethod
    def read(cls,path):
        data=json.loads(path.read_text(encoding="utf-8"))
        return cls(data["vocabulary"],data["avg_length"])

    def save(self,path):
        path.write_text(json.dumps(dict(vocabulary=self.vocabulary,avg_length=self.avg_length),ensure_ascii=False),encoding="utf-8")

    def document(self,text):
        terms=lexical_terms(text)
        k1,b=1.2,.75
        normalization=k1*(1-b+b*terms.total()/self.avg_length)
        keys=[self.vocabulary[t][0] for t in terms]
        return models.SparseVector(indices=keys,values=[(k1+1)*tf/(tf+normalization) for tf in terms.values()])

    def query(self,text):
        weights=[self.vocabulary[t] for t in lexical_terms(text) if t in self.vocabulary]
        return models.SparseVector(indices=[i for i,_ in weights],values=[weight for _,weight in weights]) if weights else None


class MultilingualEncoder:
    def __init__(self, model_dir):
        import torch
        from transformers import AutoModel

        self.torch=torch
        torch.set_num_threads(4)
        self.tokenizer=Tokenizer.from_file(str(model_dir/"tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"),pad_token="<pad>")
        self.model=AutoModel.from_pretrained(str(model_dir),local_files_only=True,use_safetensors=True).float().eval()

    def encode(self, texts):
        torch=self.torch
        encoded=self.tokenizer.encode_batch(texts)
        ids=torch.tensor([x.ids for x in encoded])
        mask=torch.tensor([x.attention_mask for x in encoded])
        require(ids.shape[1] <= MODEL_TOKENS,f"Embedding input exceeds {MODEL_TOKENS} model tokens")
        with torch.inference_mode():
            hidden=self.model(input_ids=ids,attention_mask=mask).last_hidden_state
            active=mask.unsqueeze(-1).float()
            pooled=(hidden*active).sum(dim=1)/active.sum(dim=1)
            vectors=torch.nn.functional.normalize(pooled,dim=1).numpy()
        require(vectors.shape==(len(texts),VECTOR_SIZE) and np.isfinite(vectors).all(),"Invalid embedding output")
        return vectors


def note_pages(pages, ticker):
    if ticker=="BBCA":
        appendix = [n for n,blocks in pages.items() if any(
            r["order_on_page"]<=4 and r["text"].startswith("INFORMASI TAMBAHAN") and "ENTITAS INDUK SAJA" in r["text"]
            for r in blocks)]
        require(min(pages)==14 and appendix and min(appendix)==206,"Unexpected BBCA CALK or appendix boundary")
        return {n:"" for n in pages if n<min(appendix)}

    selected={}
    active,title=None,""
    starts={}
    for n, blocks in pages.items():
        marker=next((match for r in blocks[:3] if (match:=MARKER.match(r["text"]))),None)
        if marker:
            active,title=marker.groups()
            starts.setdefault(active,n)
        if active==POLICY_CODE or active in DISCLOSURE_CODES:
            selected[n]=title
    require(starts.get(POLICY_CODE)==33 and DISCLOSURE_CODES <= starts.keys(),"Unexpected KLBF CALK disclosure layout")
    return selected


def useful_block(row, ticker, width, height):
    x,y,x1,y1=row["bbox_pt"]
    text=row["text"]
    if y>height-30 or text.isdecimal() or MARKER.match(text):
        return None
    words=WORD.findall(text)
    if ticker=="BBCA":
        if y1 <= PT_TOP or len(words)<10 or len(text)<65 or len(re.findall(r"\d",text))>len(text)*.23:
            return None
        return "id" if x1<=322 else "en" if x>=322 else "mixed"
    # Text inside the electronic disclosure field is usually split into several short physical lines.
    if len(words)<5 or x>=width*.775 or re.search(r"\bn\.a(?:\s|$)",text,re.I):
        return None
    if text.casefold().strip(" .") in {"pengungkapan disclosure","kebijakan akuntansi signifikan significant accounting policies"}:
        return None
    return "disclosure"


def payloads_for_lane(rows, lane, meta, title, tokenizer):
    joined=" ".join(r["text"] for r in rows)
    offsets=tokenizer.encode(joined,add_special_tokens=False).offsets
    if len(offsets)<12:
        return
    spans=[]
    position=0
    for row in rows:
        end=position+len(row["text"])
        spans.append((position,end,row))
        position=end+1

    token_start=0
    while token_start<len(offsets):
        token_end=min(token_start+CHUNK_TOKENS,len(offsets))
        # Prefer a paragraph boundary in the latter part of the window.
        if token_end<len(offsets):
            last_block=max((end for _,end,_ in spans if offsets[token_end-24][0]<end<=offsets[token_end-1][1]),default=0)
            if last_block:
                token_end=max(i+1 for i in range(token_start,token_end) if offsets[i][1]<=last_block)
        left,right=offsets[token_start][0],offsets[token_end-1][1]
        refs=[]
        for start,end,row in spans:
            low,high=max(left,start),min(right,end)
            if low<high and row["text"][low-start:high-start].strip():
                refs.append(dict(block_id=row["evidence_id"],start=low-start,end=high-start,bbox_pt=row["bbox_pt"]))
        text=joined[left:right].strip()
        if refs and len(WORD.findall(text))>=9:
            yield dict(meta,text=text,lane=lane,heading=title,source_spans=refs,role="calk_text_evidence")
        if token_end==len(offsets):
            break
        token_start=token_end-OVERLAP


def build_payloads(db, tokenizer):
    payloads=[]
    coverage={}
    for ticker in ISSUERS:
        rows=db_rows(db,"""SELECT b.*,p.width_pt,p.height_pt,f.ticker,f.period,f.sha256
            FROM corpus.text_blocks b JOIN corpus.pages p USING(filing_id,page_pdf)
            JOIN corpus.filings f USING(filing_id)
            WHERE f.ticker=? AND f.period=? AND p.section='calk' AND p.page_status IN ('native_text','sparse_text')
            ORDER BY b.page_pdf,b.order_on_page""",(ticker,PERIOD))
        grouped=defaultdict(list)
        for row in rows:
            grouped[row["page_pdf"]].append(row)
        selection=note_pages(grouped,ticker)
        from_ticker=[]
        for page,title in selection.items():
            blocks=grouped[page]
            first=blocks[0]
            meta={k:first[k] for k in ("filing_id","ticker","period","sha256","page_pdf")}
            meta["section"]="calk"
            by_lane=defaultdict(list)
            for row in blocks:
                lane=useful_block(row,ticker,row["width_pt"],row["height_pt"])
                if lane:
                    by_lane[lane].append(row)
            for lane, group in by_lane.items():
                group.sort(key=lambda r:(r["bbox_pt"][1],r["order_on_page"]))
                from_ticker.extend(payloads_for_lane(group,lane,meta,title,tokenizer))
        require(from_ticker, f"No indexable CALK narrative for {ticker}")
        indexed=sorted({r["page_pdf"] for r in from_ticker})
        coverage[ticker] = dict(notes_pages_loaded=len(grouped),candidate_pages=list(selection),
                                indexed_pages=indexed,chunk_count=len(from_ticker))
        payloads.extend(from_ticker)
    for payload in payloads:
        identity=json.dumps([payload["sha256"],payload["page_pdf"],payload["lane"],payload["source_spans"]],sort_keys=True)
        payload["chunk_id"]=str(uuid5(NAMESPACE_URL,f"indofundamental:{COLLECTION}:{identity}"))
    require(len({p["chunk_id"] for p in payloads})==len(payloads),"Duplicate chunks")
    return payloads,coverage


def take_existing_vectors(index_dir):
    source=json.loads((index_dir.parent/"ringkasan_pilot.json").read_text(encoding="utf-8"))
    require((source["model"],source["revision"],source["vectors"],source["collection"])==(MODEL,REVISION,VECTOR_SIZE,COLLECTION),
            "Cached semantic index belongs to another encoder or collection")
    with closing(QdrantClient(path=str(index_dir))) as client:
        vectors={}
        for point in all_points(client,with_vectors=True):
            vector=point.vector["semantic"] if isinstance(point.vector,dict) else point.vector
            require(len(vector)==VECTOR_SIZE,"Cached semantic vector has the wrong dimension")
            vectors[str(point.id)]=(point.payload,vector)
        return vectors


def index_payloads(index_dir, encoder, lexical, payloads, reuse_index=None):
    reused=take_existing_vectors(reuse_index) if reuse_index else None
    if reused is not None:
        require(len(reused)==len(payloads),"Cached semantic index has a different point count")
        require(all(reused.get(p["chunk_id"],(None,))[0]==p for p in payloads),"Cached semantic vectors have different source payloads")
    with closing(QdrantClient(path=str(index_dir))) as client:
        require(not client.collection_exists(COLLECTION),"Pilot collection already exists")
        client.create_collection(COLLECTION,vectors_config={"semantic":models.VectorParams(size=VECTOR_SIZE,distance=models.Distance.COSINE)},
                                 sparse_vectors_config={"lexical":models.SparseVectorParams()})
        # Group by passage length so padding does not dominate CPU inference.
        payloads=sorted(payloads,key=lambda payload:len(payload["text"]))
        for offset in range(0,len(payloads),16):
            group=payloads[offset:offset+16]
            vectors=([reused[p["chunk_id"]][1] for p in group] if reused is not None else
                     encoder.encode([f"{p['ticker']} {p['heading'][:78]} {p['text']}" for p in group]).tolist())
            client.upsert(COLLECTION,[models.PointStruct(id=p["chunk_id"],vector={"semantic":v,"lexical":lexical.document(p["text"])},payload=p)
                                      for p,v in zip(group,vectors)],wait=True)
            if offset%160==0 or offset+16>=len(payloads):
                print(f"Qdrant {min(offset+16,len(payloads))}/{len(payloads)} chunks",flush=True)
        require(client.count(COLLECTION,exact=True).count==len(payloads),"Qdrant point count differs from the source chunks")


def resolve_citation(db, payload):
    rows=db_rows(db,"""SELECT f.pdf_path,f.sha256,p.page_pdf
        FROM corpus.filings f JOIN corpus.pages p USING(filing_id)
        WHERE f.filing_id=? AND p.page_pdf=? AND (p.section='calk' OR ?)""",
        (payload["filing_id"],payload["page_pdf"],"pdf_uri" in payload))
    require(len(rows)==1 and rows[0]["sha256"]==payload["sha256"],"CALK citation does not match the warehouse source")
    source=rows[0]
    path=Path(source["pdf_path"])
    require(path.is_file(),f"Cited PDF missing: {path.name}")
    uri=f"{path.as_uri()}#page={source['page_pdf']}"
    require(payload.get("pdf_uri",uri)==uri,"Stored citation URI differs from the canonical PDF")
    return dict(pdf_path=str(path),pdf_uri=uri,
                page_pdf=source["page_pdf"],sha256=source["sha256"],source_spans=payload["source_spans"])


def all_points(client,with_vectors=False):
    offset=None
    while True:
        points,offset=client.scroll(COLLECTION,limit=128,offset=offset,with_payload=True,with_vectors=with_vectors)
        yield from points
        if offset is None:
            break


def verify_all_citations(db, client):
    grouped=defaultdict(list)
    for point in all_points(client):
        p=point.payload
        require(str(point.id)==p["chunk_id"] and p["role"]=="calk_text_evidence","Unexpected Qdrant payload identity")
        grouped[p["filing_id"]].append(p)
    require(set(grouped)=={f"{t}-{PERIOD}" for t in ISSUERS},"Qdrant collection contains another issuer or period")
    verified=0
    for filing, payloads in grouped.items():
        pages=db_rows(db,"""SELECT b.evidence_id,b.page_pdf,b.order_on_page,b.text,b.bbox_pt
            FROM corpus.text_blocks b JOIN corpus.pages p USING(filing_id,page_pdf)
            WHERE b.filing_id=? AND p.section='calk'""",(filing,))
        stored={b["evidence_id"]:b for b in pages}
        source=resolve_citation(db,payloads[0])
        path=Path(source["pdf_path"])
        with path.open("rb") as file:
            digest=file_digest(file,"sha256").hexdigest()
        require(digest==source["sha256"],f"PDF fingerprint differs: {path.name}")
        pdf_blocks={}
        with pymupdf.open(path) as pdf:
            for p in payloads:
                n=p["page_pdf"]
                citation=resolve_citation(db,p)
                require(citation["pdf_path"]==str(path) and citation["pdf_uri"]==f"{path.as_uri()}#page={n}","PDF URI drift")
                if n not in pdf_blocks:
                    native=pdf[n-1].get_textpage(flags=pymupdf.TEXTFLAGS_WORDS & ~pymupdf.TEXT_PRESERVE_IMAGES)
                    pdf_blocks[n]=[(tidy(b[4]),[round(x,2) for x in b[:4]]) for b in native.extractBLOCKS() if b[6]==0 and tidy(b[4])]
                reconstructed=[]
                for span in p["source_spans"]:
                    row=stored[span["block_id"]]
                    require(row["page_pdf"]==n and row["bbox_pt"]==span["bbox_pt"],"Chunk span points at another page or box")
                    actual,box=pdf_blocks[n][row["order_on_page"]-1]
                    require(actual==row["text"] and box==span["bbox_pt"],f"Native source block differs at {filing} p{n}")
                    require(0<=span["start"]<span["end"]<=len(actual),"Invalid chunk span offsets")
                    reconstructed.append(actual[span["start"]:span["end"]])
                require(tidy(" ".join(reconstructed))==tidy(p["text"]),f"Chunk text differs at {filing} p{n}")
                verified+=1
    return verified


def retrieve(db, client, encoder, lexical, question, ticker, period=PERIOD, limit=5):
    require(0<limit<=20,"Retrieval limit must be 1–20")
    ticker,period=ticker.strip().upper(),period.strip().upper()
    vector=encoder.encode([question])[0]
    criteria={"ticker":ticker,"period":period,"section":"calk","role":"calk_text_evidence"}
    condition=models.Filter(must=[models.FieldCondition(key=k,match=models.MatchValue(value=v)) for k,v in criteria.items()])
    sparse=lexical.query(question)
    if sparse:
        prefetch=[models.Prefetch(query=v,using=name,filter=condition,limit=max(32,limit*8))
                  for v,name in ((vector.tolist(),"semantic"),(sparse,"lexical"))]
        results=client.query_points(COLLECTION,prefetch=prefetch,query=models.RrfQuery(rrf=models.Rrf(k=10)),
                                    query_filter=condition,limit=limit*5,with_payload=True).points
    else:
        results=client.query_points(COLLECTION,query=vector.tolist(),using="semantic",limit=limit*5,
                                    query_filter=condition,with_payload=True).points
    seen=set()
    hits=[]
    for result in results:
        p=result.payload
        require(all(p[k]==v for k,v in criteria.items()),"Retrieval returned a chunk outside the requested filters")
        if p["page_pdf"] in seen:
            continue
        seen.add(p["page_pdf"])
        hits.append(dict(chunk_id=p["chunk_id"],filing_id=p["filing_id"],lane=p["lane"],score=round(result.score,6),
                         text=p["text"],citation=resolve_citation(db,p),role=p["role"],
                         ranking="rrf" if sparse else "cosine"))
        if len(hits)==limit:
            break
    return hits


def numeric_metric(db, ticker, period, metric):
    """Read only the calculation view. This path does not instantiate Qdrant or the encoder."""
    ticker,period=ticker.strip().upper(),period.strip().upper()
    name=FINANCIAL_METRICS[metric]
    rows=db_rows(db,"""SELECT filing_id,metric,value,currency,period_start,period_end,evidence_id,page_pdf,pdf_uri
        FROM kalkulasi.fakta_filing(?,?) WHERE metric=?""",(ticker,period,name))
    require(len(rows)<=1,"Unexpected duplicate calculator fact")
    if rows:
        return dict(source="duckdb",status="verified",**rows[0])
    holds=db_rows(db,"SELECT filing_id FROM audit.karantina_arus_kas WHERE filing_id=? AND metric=?",(f"{ticker}-{period}",name))
    return dict(source="duckdb",status="held" if holds else "unavailable",filing_id=f"{ticker}-{period}",metric=name,value=None)


def verify_numeric(db):
    expected={"BBCA":(1_533_763_445_000_000,14_146_990_000_000,35_183_351_000_000),
              "KLBF":(30_579_056_120_481,1_110_457_824_400,344_563_868_884)}
    checked=[]
    for ticker,values in expected.items():
        for metric,value in zip(FINANCIAL_METRICS,values):
            result=numeric_metric(db,ticker,PERIOD,metric)
            require(result["value"]==value and result["source"]=="duckdb" and result["currency"]=="IDR","Numeric result differs from the DuckDB control")
            checked.append(result)
    for ticker,period in EXPECTED_HELD:
        result=numeric_metric(db,ticker,period,"cfo")
        require(result["value"] is None and result["status"]=="held","Held cash-flow value leaked into the numeric path")
        checked.append(result)
    return checked


def evaluate(db, client, encoder, lexical, negative_ticker="GEMS", negative_period="2024-Q4"):
    tests=[]
    for label,cases in (("awal",CASES),("tambahan",ADDITIONAL_CASES)):
        for case in cases:
            started=perf_counter()
            hits=retrieve(db,client,encoder,lexical,case.question,case.ticker,limit=5)
            rank=next((i for i,hit in enumerate(hits,1) if hit["citation"]["page_pdf"] in case.pages and
                       re.search(case.anchor,hit["text"],re.I)),None)
            tests.append(dict(case_set=label,ticker=case.ticker,question=case.question,expected_pages=case.pages,required_anchor=case.anchor,
                              first_relevant_rank=rank,runtime_ms=round((perf_counter()-started)*1000,2),hits=hits))
    require(not retrieve(db,client,encoder,lexical,"metode penyusutan aset tetap",negative_ticker),"Issuer filter leaked another filing")
    require(not retrieve(db,client,encoder,lexical,"metode penyusutan aset tetap","KLBF",negative_period),"Period filter leaked another period")
    return tests


def render_report(out, summary, tests, numeric):
    report_title=summary.get("title","Pilot pencarian CALK BBCA dan KLBF")
    scope=summary.get("scope","Q1 2025")
    paragraphs=[]
    for i,test in enumerate(tests,1):
        rank=test["first_relevant_rank"]
        hits=[]
        for j,hit in enumerate(test["hits"],1):
            cite=hit["citation"]
            hits.append(f"""<details{' open' if j==rank else ''}><summary>Peringkat {j} · hlm. {cite['page_pdf']} · skor {hit['score']:.4f}{' · sesuai bukti uji' if j==rank else ''}</summary>
<p>{escape(hit['text'])}</p><p><a href="{escape(cite['pdf_uri'],quote=True)}" target="_blank" rel="noopener">Buka halaman PDF asli</a> · <code>{hit['chunk_id']}</code></p></details>""")
        paragraphs.append(f"<section><h2>{i}. {test['ticker']} · {escape(test['question'])}</h2>"
                          f"<p>Halaman rujukan yang ditetapkan untuk uji {', '.join(map(str,test['expected_pages']))}. "
                          f"{'Bukti pertama cocok pada peringkat '+str(rank)+'.' if rank else 'Bukti yang dicari belum muncul pada lima hasil teratas.'}"
                          f"{' Uji tambahan.' if test['case_set']=='tambahan' else ''}</p>"
                          f"{''.join(hits)}</section>")
    checks=[]
    for r in numeric:
        if r["value"] is None:
            amount="Ditahan"
        else:
            whole, _, fraction=f"{Decimal(r['value']):,f}".partition(".")
            fraction=fraction.rstrip("0")
            amount=whole.replace(",",".")+(f",{fraction}" if fraction else "")+" "+r["currency"]
        link=(f'<a href="{escape(r["pdf_uri"],quote=True)}" target="_blank" rel="noopener">Hlm. {r["page_pdf"]}</a>'
              if "pdf_uri" in r else str(r["status"]))
        checks.append(f"<tr><td>{r['filing_id']}</td><td>{r['metric'].replace('_',' ')}</td><td>{amount}</td><td>{link}</td></tr>")
    html=f"""<!doctype html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(report_title)}</title><style>
body {{font:16px/1.55 system-ui,sans-serif;background:#f6f8fb;color:#172f43;margin:0}}
main {{max-width:1050px;margin:2.5rem auto;padding:0 1.4rem}} section {{margin:1.5rem 0;padding:1rem 1.25rem;background:white;border:1px solid #dbe6ee}}
h2 {{font-size:1.1rem}} details {{padding:.4rem .6rem;border-top:1px solid #e8edf2}} summary {{cursor:pointer;font-weight:600}}
a {{color:#075b8a}} table {{border-collapse:collapse;width:100%;background:white}} td,th {{text-align:left;padding:.5rem;border-bottom:1px solid #dee7ee}}
code {{font-size:.85em;overflow-wrap:anywhere}}
</style></head><body><main><h1>{escape(report_title)}</h1>
<p>{summary['chunks']} chunk {escape(scope)}, dengan {summary['verified_citations']} sitasi diverifikasi sampai blok teks PDF. Bukti yang dicari muncul pada {summary['top1']}/{summary['cases']} hasil teratas dan {summary['top5']}/{summary['cases']} hasil top-5 pada sampel awal. Pada sampel tambahan, hasil top-5 cocok untuk {summary['additional_top5']}/{summary['additional_cases']} pertanyaan.</p>
<p>Buka laporan ini dari disk menggunakan browser untuk mengikuti tautan ke halaman fisik PDF asli. Peringkat memadukan pencarian vektor dan BM25 melalui Reciprocal Rank Fusion.</p>
{''.join(paragraphs)}<h2>Angka dari DuckDB</h2><table><thead><tr><th>Filing</th><th>Metrik</th><th>Nilai</th><th>Bukti atau status</th></tr></thead><tbody>{''.join(checks)}</tbody></table>
</main></body></html>"""
    (out/"UJI_RETRIEVAL_DAN_SITASI.html").write_text(html,encoding="utf-8")


def save_results(out, summary, tests, numeric):
    for name,data in (("ringkasan_pilot",summary),("hasil_retrieval",tests),("uji_kalkulasi_duckdb",numeric)):
        (out/f"{name}.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    render_report(out,summary,tests,numeric)


def build(database, model_dir, out, reuse_index=None):
    require(not out.exists(),"Pilot output directory already exists")
    started=perf_counter()
    encoder=MultilingualEncoder(model_dir)
    with duckdb.connect(str(database),read_only=True) as db:
        payloads,coverage=build_payloads(db,encoder.tokenizer)
        print("Indexing",{k:v["chunk_count"] for k,v in coverage.items()},flush=True)
        out.mkdir(parents=True)
        lexical=BM25.fit(payloads)
        lexical.save(out/"lexical_vocab.json")
        index_payloads(out/"qdrant",encoder,lexical,payloads,reuse_index=reuse_index)
        # Reopen storage to test actual persistence, not the indexer's in-process state.
        with closing(QdrantClient(path=str(out/"qdrant"))) as client:
            verified=verify_all_citations(db,client)
            require(verified==len(payloads),"The persisted index has incomplete citation coverage")
            tests=evaluate(db,client,encoder,lexical)
        numeric=verify_numeric(db)
    initial=[t for t in tests if t["case_set"]=="awal"]
    additional=[t for t in tests if t["case_set"]=="tambahan"]
    summary=dict(model=MODEL,revision=REVISION,vectors=VECTOR_SIZE,collection=COLLECTION,mode="persistent_local",
                 ranking="Qdrant dense cosine and sparse BM25 with RRF",
                 chunk_limit_tokens=CHUNK_TOKENS,overlap_tokens=OVERLAP,chunks=len(payloads),verified_citations=verified,
                 coverage=coverage,cases=len(initial),top1=sum(t["first_relevant_rank"]==1 for t in initial),
                 top5=sum(t["first_relevant_rank"] is not None for t in initial),additional_cases=len(additional),
                 additional_top5=sum(t["first_relevant_rank"] is not None for t in additional),
                 filters_tested=["wrong ticker","wrong period"],numeric_verified=6,numeric_held=4,
                 elapsed_s=round(perf_counter()-started,2))
    save_results(out,summary,tests,numeric)
    print(json.dumps({k:v for k,v in summary.items() if k!="coverage"},ensure_ascii=False),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--database",type=Path,required=True)
    sub=cli.add_subparsers(dest="command",required=True)
    for command in ("build","search"):
        parser=sub.add_parser(command)
        parser.add_argument("--model",type=Path,required=True)
        parser.add_argument("--out",type=Path,required=True)
        if command=="build":
            parser.add_argument("--reuse-vectors",type=Path)
        if command=="search":
            parser.add_argument("--ticker",required=True)
            parser.add_argument("--period",default=PERIOD)
            parser.add_argument("--question",required=True)
            parser.add_argument("--limit",type=int,default=5)
    metric=sub.add_parser("metric")
    metric.add_argument("--ticker",required=True)
    metric.add_argument("--period",default=PERIOD)
    metric.add_argument("--metric",choices=FINANCIAL_METRICS,required=True)
    args=cli.parse_args()
    if args.command=="build":
        build(args.database,args.model,args.out,reuse_index=args.reuse_vectors)
        return
    with duckdb.connect(str(args.database),read_only=True) as db:
        if args.command=="metric":
            result=numeric_metric(db,args.ticker,args.period,args.metric)
        else:
            encoder=MultilingualEncoder(args.model)
            require((args.out/"qdrant"/"meta.json").exists(),"Pilot index is missing")
            lexical=BM25.read(args.out/"lexical_vocab.json")
            with closing(QdrantClient(path=str(args.out/"qdrant"))) as client:
                result=retrieve(db,client,encoder,lexical,args.question,args.ticker,args.period,args.limit)
        print(json.dumps(result,ensure_ascii=False,indent=2,default=str))


if __name__=="__main__":
    main()
