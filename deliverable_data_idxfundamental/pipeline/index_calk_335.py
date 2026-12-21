"""Build the audited CALK corpus with persistent source and embedding checkpoints."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
import csv
from hashlib import file_digest, sha256
import json
from math import log1p
from pathlib import Path
import re
import sqlite3
from time import perf_counter, sleep

import duckdb
import numpy as np
import pymupdf
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer

import pilot_qdrant_calk as pilot


COLLECTION = "calk_2023_2025"
URL = "http://127.0.0.1:6341"
GRPC_PORT = 6342
NOTES = re.compile(r"(?:catatan\s+atas\s+(?:interim\s+)?laporan\s+keuangan|notes\s+to\s+(?:the\s+)?(?:(?:interim|consolidated|condensed|financial)\s+){0,5}(?:financial\s+)?statements)", re.I)
GENERAL = re.compile(r"\b1\s*[.\\)]?\s*(?:umum|general|informasi umum|general information|pendirian)\b", re.I)
APPENDIX = re.compile(r"(?:entitas\s+induk\s+saja|parent\s+entit(?:y|iy)\s+only|parent.company.only|informasi tambahan|supplementary information|additional information)", re.I)
FINANCIAL_APPENDIX = re.compile(r"informasi keuangan (?:tambahan|entitas induk)|supplementary financial infor|catatan atas investasi pada entitas anak|parent entity financial information",re.I)
STATEMENT = re.compile(r"laporan (?:posisi keuangan|arus kas|laba rugi|perubahan ekuitas)|balance sheet|statements? of (?:financial position|cash flows|profit|changes in equity|income)", re.I)
DOC_MARKER = re.compile(r"^\[(\d{7}[a-z]?(?:_[A-Z]+)?)\]\s*(.+)")
WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


def read_manifest():
    path=Path(__file__).parent/"audit/tinjau_49_filing/manifest_filing_ditambah.csv"
    with path.open(encoding="utf-8-sig",newline="") as file:
        return {f"{r['ticker']}-{r['periode']}":r for r in csv.DictReader(file)}


def page_range(filing, manifest, pages):
    key=filing["filing_id"]
    if key in ("BBCA-2025-Q1","KLBF-2025-Q1"):
        noted={n:rows for n,rows in pages.items() if rows[0]["section"]=="calk"}
        return pilot.note_pages(noted,filing["ticker"]), "pilot_reviewed"
    heads={n:pilot.tidy(" ".join(r["text"] for r in rows if r["bbox_pt"][1]<rows[0]["height_pt"]*.24))[:1800]
           for n,rows in pages.items()}
    markers={n:match.groups() for n,rows in pages.items() for row in rows[:1] if (match:=DOC_MARKER.match(row["text"]))}
    if any(code.startswith("1610000") for code,_ in markers.values()):
        title=""
        active=False
        selected={}
        for n in pages:
            if n in markers:
                code,title=markers[n]
                active=code.startswith("1610000") or (code.startswith("16") and "disclosure" in title.casefold() and "_BD" not in code)
            if active:
                selected[n]=title
        return selected,"electronic_disclosure"

    hints=[int(x) for x in manifest["halaman_calk"].split("|") if x.isdigit()]
    cash=[int(x) for x in manifest["halaman_arus_kas"].split("|") if x.isdigit()]
    marked=[n for n,rows in pages.items() if rows[0]["section"] in {"calk","calk_hint"}]
    if manifest["status"]!="lolos_otomatis" and len(hints)==1:
        start=hints[0]
        method="audit_page"
    else:
        lower=min(cash,default=1)+1
        search_upper=min(hints[2] if len(hints)>2 else min(marked,default=lower+15),filing["expected_pages"])
        candidates=[]
        for n,h in heads.items():
            if n<lower or not NOTES.search(h):
                continue
            body=" ".join(r["text"] for r in pages[n])
            if GENERAL.search(body) and any(NOTES.search(heads.get(n+i,"")) for i in (1,2,3)):
                candidates.append(n)
        early=[n for n in candidates if n<=search_upper+8]
        if early:
            start=min(early)
            method="calk_heading_and_general_note"
        elif marked:
            start=min(marked)
            method="warehouse_calk_boundary"
        else:
            candidates=[n for n in hints if n>=lower and any(NOTES.search(heads.get(n+i,"")) for i in (0,1,2))]
            start=min(candidates,default=0)
            method="audit_hint_with_heading"
    if not start:
        return {}, "boundary_unresolved"
    end=filing["expected_pages"]
    for n,h in heads.items():
        ordinary=APPENDIX.search(h[:510]) and STATEMENT.search(h[:710]) and not NOTES.search(h[:510])
        financial=(FINANCIAL_APPENDIX.search(h[:540]) and not NOTES.search(h[:330])
                   and (STATEMENT.search(h[:800]) or "ENTITAS INDUK" in h[:380].upper()))
        if n>start+3 and (ordinary or financial):
            end=n-1
            break
    return {n:"" for n in range(start,end+1)},method


def narrative_groups(pages, selected, ticker):
    repeated=Counter(r["text"] for n in selected for r in pages.get(n,[]) if r["bbox_pt"][1]<r["height_pt"]*.21)
    boilerplate={t for t,n in repeated.items() if n>=3 and n>=len(selected)*.18}
    for n,title in selected.items():
        blocks=pages.get(n,[])
        if not blocks:
            continue
        lanes=defaultdict(list)
        for row in blocks:
            if ticker=="BBCA" and row["period"]==pilot.PERIOD or ticker=="KLBF" and row["period"]==pilot.PERIOD:
                lane=pilot.useful_block(row,ticker,row["width_pt"],row["height_pt"])
            else:
                s=row["text"]
                x,y,x1,y1=row["bbox_pt"]
                width,height=row["width_pt"],row["height_pt"]
                if (s in boilerplate or y>height-26 or DOC_MARKER.match(s) or len(s)<43 or len(WORD.findall(s))<6
                    or len(re.findall(r"\d",s))>len(s)*.21 or (y<height*.23 and NOTES.search(s) and len(s)<250)):
                    continue
                lane="left" if x1<=width*.52 else "right" if x>=width*.515 else "shared"
            if lane:
                lanes[lane].append(row)
        for lane,rows in lanes.items():
            rows.sort(key=lambda r:(r["bbox_pt"][1],r["order_on_page"]))
            yield n,title,lane,rows


def plan_filing(db,filing,manifest,tokenizer):
    key=filing["filing_id"]
    source=Path(filing["pdf_path"])
    with source.open("rb") as file:
        pilot.require(file_digest(file,"sha256").hexdigest()==filing["sha256"],f"PDF changed: {key}")
    rows=pilot.db_rows(db,"""select b.*,p.width_pt,p.height_pt,p.page_status from corpus.text_blocks b
        join corpus.pages p using(filing_id,page_pdf) where b.filing_id=? order by b.page_pdf,b.order_on_page""",(key,))
    pages=defaultdict(list)
    for row in rows:
        pages[row["page_pdf"]].append(dict(row,period=filing["period"]))
    selected,method=page_range(filing,manifest,pages)
    payloads=[]
    meta={k:filing[k] for k in ("filing_id","ticker","period","sha256")}
    for n,title,lane,group in narrative_groups(pages,selected,filing["ticker"]):
        payloads.extend(pilot.payloads_for_lane(group,lane,dict(meta,page_pdf=n,section="calk"),title,tokenizer))
    by_page=defaultdict(list)
    for p in payloads:
        by_page[p["page_pdf"]].append(p)
    with pymupdf.open(source) as doc:
        for n,group in by_page.items():
            page=doc.load_page(n-1)
            text=page.get_textpage(flags=pymupdf.TEXTFLAGS_WORDS & ~pymupdf.TEXT_PRESERVE_IMAGES)
            blocks=[(pilot.tidy(b[4]),[round(c,2) for c in b[:4]]) for b in text.extractBLOCKS() if b[6]==0 and pilot.tidy(b[4])]
            refs={r["evidence_id"]:r for r in pages[n]}
            for p in group:
                pieces=[]
                for s in p["source_spans"]:
                    r=refs[s["block_id"]]
                    original,box=blocks[r["order_on_page"]-1]
                    pilot.require((r["text"],s["bbox_pt"])==(original,box),f"PDF span changed: {key} p{n}")
                    pieces.append(original[s["start"]:s["end"]])
                pilot.require(pilot.tidy(" ".join(pieces))==pilot.tidy(p["text"]),f"PDF text mismatch: {key} p{n}")
                p["pdf_uri"]=f"{source.as_uri()}#page={n}"
    scan=[n for n,status in db.execute("select page_pdf,page_status from corpus.pages where filing_id=? and page_status in ('ocr_review','no_native_text')",[key]).fetchall() if n in selected]
    stats=dict(filing_id=key,method=method,first_page=min(selected,default=None),last_page=max(selected,default=None),
               candidate_pages=len(selected),pages_with_chunks=len(by_page),chunk_count=len(payloads),page_review=scan)
    return payloads,stats


def staging(path):
    conn=sqlite3.connect(path,timeout=90)
    conn.execute("pragma journal_mode=wal")
    conn.executescript("""create table if not exists coverage(filing text primary key, info text not null);
      create table if not exists chunks(id text primary key, vec_key text not null, body text not null);
      create index if not exists chunks_vector_lookup on chunks(vec_key);
      create table if not exists embeddings(k text primary key, input text not null, size int not null, vector blob);
      create index if not exists pending_embeddings on embeddings(size,k) where vector is null;
      create table if not exists uploaded(id text primary key);
      create table if not exists config(k text primary key,v text);""")
    return conn


def plan_worker(file, manifest, database, tokenizer_path):
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    with duckdb.connect(str(database),read_only=True,config={"threads":"1"}) as db:
        return plan_filing(db,file,manifest,tokenizer)


def parallel_filing_plans(filings, manifest, database, tokenizer_path):
    jobs=iter(filings)
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending=set()
        for _ in range(8):
            job=next(jobs,None)
            if job:
                pending.add(pool.submit(plan_worker,job,manifest[job["filing_id"]],database,tokenizer_path))
        while pending:
            ready,pending=wait(pending,return_when=FIRST_COMPLETED)
            for future in ready:
                yield future.result()
                job=next(jobs,None)
                if job:
                    pending.add(pool.submit(plan_worker,job,manifest[job["filing_id"]],database,tokenizer_path))


def plan(db, conn, tokenizer, database, tokenizer_path):
    manifest=read_manifest()
    filings=pilot.db_rows(db,"select * from corpus.filings order by filing_id")
    pilot.require(len(filings)==len(manifest)==335,"Expected 335 audited filings")
    done={r[0] for r in conn.execute("select filing from coverage")}
    remaining=[f for f in filings if f["filing_id"] not in done]
    for i,(payloads,stats) in enumerate(parallel_filing_plans(remaining,manifest,database,tokenizer_path),len(done)+1):
        key=stats["filing_id"]
        with conn:
            for p in payloads:
                body=json.dumps(p,ensure_ascii=False,sort_keys=True,separators=(",",":"))
                ident=str(pilot.uuid5(pilot.NAMESPACE_URL,f"{COLLECTION}:{sha256(body.encode()).hexdigest()}"))
                p["chunk_id"]=ident
                embed=f"{p['ticker']} {p['heading'][:78]} {p['text']}"
                n=len(tokenizer.encode(embed).ids)
                if n>pilot.MODEL_TOKENS:
                    embed=f"{p['ticker']} {p['text']}"
                    n=len(tokenizer.encode(embed).ids)
                pilot.require(n<=pilot.MODEL_TOKENS,f"Long vector input: {key}")
                vector_key=sha256(embed.encode()).hexdigest()
                conn.execute("insert or ignore into embeddings(k,input,size) values (?,?,?)",(vector_key,embed,n))
                conn.execute("insert into chunks values (?,?,?)",(ident,vector_key,json.dumps(p,ensure_ascii=False,sort_keys=True)))
            conn.execute("insert into coverage values (?,?)",(key,json.dumps(stats)))
        if i%20==0 or i==335 or not payloads:
            print("Plan",i,key,stats["chunk_count"],"total",conn.execute("select count(*) from chunks").fetchone()[0],flush=True)


def fit_lexical(conn,path):
    if path.exists():
        return pilot.BM25.read(path)
    n,total=0,0
    counts=Counter()
    for body, in conn.execute("select body from chunks"):
        terms=pilot.lexical_terms(json.loads(body)["text"])
        n+=1
        total+=terms.total()
        counts.update(terms.keys())
    vocab={term:(i,log1p((n-f+.5)/(f+.5))) for i,(term,f) in enumerate(sorted(counts.items()))}
    bm=pilot.BM25(vocab,total/n)
    temp=path.with_suffix(".tmp")
    bm.save(temp)
    temp.replace(path)
    return bm


def embed_pending(conn, encoder, follow=False, partition="all"):
    clause={"all":"1=1","cpu":"substr(k,1,1) in ('0','1','2','3')",
            "gpu":"substr(k,1,1) not in ('0','1','2','3')"}[partition]
    total=conn.execute(f"select count(*) from embeddings where {clause}").fetchone()[0]
    done=conn.execute(f"select count(*) from embeddings where vector is not null and {clause}").fetchone()[0]
    start=perf_counter()
    initial=done
    last=start-30
    while True:
        batch=conn.execute(f"select k,input from embeddings where vector is null and {clause} order by size,k limit 96").fetchall()
        if not batch:
            if follow and conn.execute("select count(*) from coverage").fetchone()[0]<335:
                sleep(5)
                continue
            break
        vectors=encoder.encode([txt for _,txt in batch])
        with conn:
            conn.executemany("update embeddings set vector=? where k=?",((v.astype('<f4',copy=False).tobytes(),row[0]) for row,v in zip(batch,vectors)))
        done+=len(batch)
        now=perf_counter()
        if now-last>=30 or done==total:
            if follow:
                total=conn.execute(f"select count(*) from embeddings where {clause}").fetchone()[0]
            speed=(done-initial)/max(.01,now-start)
            print(f"Embeddings {partition} {done}/{total} | {speed:.1f}/s | ETA {(total-done)/max(.1,speed)/60:.1f} min",flush=True)
            last=now


def collection(client):
    if not client.collection_exists(COLLECTION):
        client.create_collection(COLLECTION,vectors_config={"semantic":models.VectorParams(size=384,distance=models.Distance.COSINE,on_disk=True)},
                                 sparse_vectors_config={"lexical":models.SparseVectorParams(index=models.SparseIndexParams(on_disk=True))},
                                 on_disk_payload=True, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0))
    info=client.get_collection(COLLECTION)
    for k in ("ticker","period","filing_id","role","section"):
        if k not in info.payload_schema:
            client.create_payload_index(COLLECTION,k,field_schema=models.PayloadSchemaType.KEYWORD,wait=True)


def upload(conn,client,bm,follow=False):
    collection(client)
    with conn:
        conn.execute("create table if not exists ready_vectors(seq integer primary key,k text unique not null)")
        conn.execute("""create trigger if not exists enqueue_embedding after update of vector on embeddings
            when NEW.vector is not null and OLD.vector is null begin
            insert or ignore into ready_vectors(k) values (NEW.k); end""")
        conn.execute("insert or ignore into ready_vectors(k) select k from embeddings where vector is not null")
    resume=conn.execute("select v from config where k='qdrant_ready_cursor'").fetchone()
    after=int(resume[0]) if resume else 0
    prepared=conn.execute("select count(*) from uploaded").fetchone()[0]
    total=conn.execute("select count(*) from chunks").fetchone()[0]
    last=perf_counter()-30
    while prepared<total:
        until=conn.execute("select max(seq) from (select seq from ready_vectors where seq>? order by seq limit 512)",(after,)).fetchone()[0]
        if until is None:
            if not follow:
                raise ValueError(f"Missing embeddings for {total-prepared} chunks")
            sleep(5)
            continue
        ready=conn.execute("""select c.id,c.body,e.vector from ready_vectors r cross join embeddings e on e.k=r.k
            cross join chunks c on c.vec_key=r.k where r.seq>? and r.seq<=?
            and not exists (select 1 from uploaded u where u.id=c.id)""",(after,until)).fetchall()
        for offset in range(0,len(ready),512):
            rows=ready[offset:offset+512]
            points=[]
            for ident,body,vec in rows:
                p=json.loads(body)
                points.append(models.PointStruct(id=ident,payload=p,vector={"semantic":np.frombuffer(vec,dtype='<f4').tolist(),
                                                                           "lexical":bm.document(p["text"])}))
            client.upsert(COLLECTION,points,wait=True)
            with conn:
                conn.executemany("insert into uploaded values (?)",((r[0],) for r in rows))
            prepared+=len(rows)
            if perf_counter()-last>=30 or prepared==total:
                print(f"Qdrant {prepared}/{total}",flush=True)
                last=perf_counter()
        with conn:
            conn.execute("insert or replace into config(k,v) values ('qdrant_ready_cursor',?)",(str(until),))
        after=until
    pilot.require(client.count(COLLECTION,exact=True).count==total,"Qdrant count mismatch")
    client.update_collection(COLLECTION,optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10000))


def check_qdrant(conn,client):
    offset=None
    n=0
    while True:
        points,offset=client.scroll(COLLECTION,limit=256,offset=offset,with_vectors=False)
        for point in points:
            ref=conn.execute("select body from chunks where id=?",(str(point.id),)).fetchone()
            pilot.require(ref is not None and json.loads(ref[0])==point.payload,f"Persisted chunk mismatch: {point.id}")
            n+=1
        if n%8192==0 or offset is None:
            print(f"Persisted source citations checked: {n}",flush=True)
        if offset is None:
            break
    pilot.require(n==conn.execute("select count(*) from chunks").fetchone()[0],"Incomplete citation verification")
    return n


def apply_reviewed_appendices(conn,client,path):
    cuts=json.loads(path.read_text(encoding="utf-8"))
    adjusted=0
    for filing,cut in cuts.items():
        page=cut["first_excluded_page"]
        coverage=json.loads(conn.execute("select info from coverage where filing=?",(filing,)).fetchone()[0])
        if coverage["last_page"]<page:
            continue
        pilot.require(coverage["last_page"]==cut["old_last_page"] and coverage["first_page"]<page,
                      f"Reviewed appendix does not match the source range for {filing}")
        client.delete(COLLECTION,models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="filing_id", match=models.MatchValue(value=filing)),
            models.FieldCondition(key="page_pdf", range=models.Range(gte=page)),
        ])),wait=True)
        records=conn.execute("select id,body from chunks where json_extract(body,'$.filing_id')=?",(filing,)).fetchall()
        removed=[]
        pages=set()
        for ident,body in records:
            n=json.loads(body)["page_pdf"]
            if n>=page:
                removed.append((ident,))
            else:
                pages.add(n)
        coverage.update(last_page=page-1,candidate_pages=page-coverage["first_page"],
                        pages_with_chunks=len(pages),chunk_count=len(records)-len(removed),
                        page_review=[n for n in coverage["page_review"] if n<page])
        with conn:
            conn.executemany("delete from uploaded where id=?",removed)
            conn.executemany("delete from chunks where id=?",removed)
            conn.execute("update coverage set info=? where filing=?",(json.dumps(coverage),filing))
        adjusted+=len(removed)
    print(f"Removed {adjusted} chunks from reviewed parent-company appendices",flush=True)


def write_coverage(out,coverage):
    (out/"cakupan_filing.json").write_text(json.dumps(coverage,indent=2)+"\n",encoding="utf-8")
    with (out/"cakupan_filing.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows(dict(r,page_review="|".join(map(str,r["page_review"]))) for r in coverage)


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if args.question:
        pilot.require((args.out/"ringkasan_pilot.json").is_file(),"The complete corpus is still being verified")
        pilot.require(args.ticker is not None,"A ticker is required for CALK search")
        pilot.COLLECTION=COLLECTION
        with duckdb.connect(str(args.database),read_only=True) as db, closing(QdrantClient(url=URL,grpc_port=GRPC_PORT,timeout=90,prefer_grpc=True)) as client:
            hits=pilot.retrieve(db,client,load_encoder(args.model,args.engine),
                                pilot.BM25.read(args.out/"lexical_vocab.json"),args.question,args.ticker,args.period,args.limit)
        print(json.dumps(hits,ensure_ascii=False,indent=2))
        return
    if args.embed_only:
        with closing(staging(args.out/"index_checkpoint.sqlite")) as conn:
            encoder=load_encoder(args.model,args.engine)
            if args.engine=="torch" and args.partition=="cpu":
                encoder.torch.set_num_threads(2)
            embed_pending(conn,encoder,follow=True,partition=args.partition)
        return
    with closing(staging(args.out/"index_checkpoint.sqlite")) as conn, duckdb.connect(str(args.database),read_only=True) as db:
        if args.follow_ready:
            while conn.execute("select count(*) from coverage").fetchone()[0]<335:
                sleep(10)
        else:
            tokenizer=Tokenizer.from_file(str(args.model/"tokenizer.json"))
            tokenizer.no_truncation()
            plan(db,conn,tokenizer,args.database,args.model/"tokenizer.json")
        if args.apply_reviewed_appendices:
            conn.execute("create index if not exists filing_payload on chunks(json_extract(body,'$.filing_id'))")
            with closing(QdrantClient(url=URL,grpc_port=GRPC_PORT,timeout=90,prefer_grpc=True)) as client:
                apply_reviewed_appendices(conn,client,args.out/"lampiran_dikecualikan.json")
        coverage=[json.loads(s) for s, in conn.execute("select info from coverage order by filing")]
        write_coverage(args.out,coverage)
        print("Coverage",len(coverage),"zero",[r["filing_id"] for r in coverage if not r["chunk_count"]],
              "chunks",sum(r["chunk_count"] for r in coverage),"unique",conn.execute("select count(*) from embeddings").fetchone()[0],flush=True)
        if args.plan_only:
            return
        bm=fit_lexical(conn,args.out/"lexical_vocab.json")
        if not args.follow_ready:
            encoder=load_encoder(args.model,args.engine)
            embed_pending(conn,encoder)
        with closing(QdrantClient(url=URL,grpc_port=GRPC_PORT,timeout=90,prefer_grpc=True)) as client:
            upload(conn,client,bm,follow=args.follow_ready)
            verified=check_qdrant(conn,client)
            if args.follow_ready:
                encoder=load_encoder(args.model,args.engine)
            pilot.COLLECTION=COLLECTION
            tests=pilot.evaluate(db,client,encoder,bm,negative_ticker="NO_SUCH_ISSUER",negative_period="2022-Q4")
            history=[]
            for ticker,period,question in (("AMRT","2023-Q4","Kebijakan pengukuran dan penyisihan persediaan"),
                                            ("GEMS","2024-Q4","Bagaimana kebijakan penyusutan aset tetap")):
                hits=pilot.retrieve(db,client,encoder,bm,question,ticker,period)
                pilot.require(hits and all(h["filing_id"]==f"{ticker}-{period}" for h in hits),"Missing historical CALK search results")
                history.append(dict(ticker=ticker,period=period,question=question,hits=hits))
        numeric=pilot.verify_numeric(db)
        summary=dict(collection=COLLECTION,url=URL,filings=len(coverage),indexed_filings=sum(r["chunk_count"]>0 for r in coverage),
                     chunks=verified,verified_citations=verified,coverage=coverage,cases=len(pilot.CASES),
                     top1=sum(t["first_relevant_rank"]==1 for t in tests if t["case_set"]=="awal"),
                     top5=sum(t["first_relevant_rank"] is not None for t in tests if t["case_set"]=="awal"),
                     additional_cases=len(pilot.ADDITIONAL_CASES),
                     additional_top5=sum(t["first_relevant_rank"] is not None for t in tests if t["case_set"]=="tambahan"))
        pilot.save_results(args.out,summary,tests,numeric)
        (args.out/"uji_periode_historis.json").write_text(json.dumps(history,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({k:v for k,v in summary.items() if k!="coverage"}),flush=True)


def load_encoder(model,engine):
    if engine=="torch":
        return pilot.MultilingualEncoder(model)
    from calk_openvino import OpenVinoEncoder
    return OpenVinoEncoder(model,engine)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("database","model","out"):
        cli.add_argument(f"--{name}",required=True,type=Path)
    cli.add_argument("--plan-only",action="store_true")
    cli.add_argument("--embed-only",action="store_true")
    cli.add_argument("--engine",choices=("torch","GPU","CPU"),default="torch")
    cli.add_argument("--partition",choices=("all","cpu","gpu"),default="all")
    cli.add_argument("--follow-ready",action="store_true")
    cli.add_argument("--apply-reviewed-appendices",action="store_true")
    cli.add_argument("--question")
    cli.add_argument("--ticker")
    cli.add_argument("--period",default=pilot.PERIOD)
    cli.add_argument("--limit",type=int,default=5)
    args=cli.parse_args()
    run(args)


if __name__=="__main__":
    main()
