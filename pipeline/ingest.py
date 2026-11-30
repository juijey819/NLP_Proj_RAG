"""Integrated ingestion M1. Provisional development only; no approval or embeddings."""
import argparse, csv, hashlib, json, warnings
from pathlib import Path, PurePosixPath
from itertools import zip_longest
import build_financial_warehouse as wh

VERSION='1.0.0'
PRIORITY={'strong_candidate_review','cross_format_candidate_review'}

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def j(x): return json.dumps(x,ensure_ascii=False,default=str,allow_nan=False)
def key(r): return (r['ticker'],r['year'],r['period'])
def resolve(root,r):
    parts=PurePosixPath(r['relative_path'].replace('\\','/')).parts
    if '..' in parts: raise ValueError('unsafe path')
    hits=[i for i in range(len(parts)-3) if tuple(parts[i:i+3])==key(r)]
    if len(hits)!=1: raise ValueError('ambiguous ticker/year/period path')
    suffix=parts[hits[0]:]
    roots=[root]
    for p in root.iterdir():
        if p.is_dir() and p.name.lower().startswith('financial_statement'):
            roots.append(p)
            roots.extend(q for q in p.iterdir() if q.is_dir() and q.name.lower().startswith('financial_statement'))
    matches={p.joinpath(*suffix).resolve() for p in roots if p.joinpath(*suffix).is_file()}
    if len(matches)!=1: raise ValueError(f'Expected one source path, found {len(matches)}: {r["relative_path"]}')
    p=matches.pop()
    if not p.is_relative_to(root.resolve()): raise ValueError('path escapes dataset root')
    return p

def pdf_rows(path,doc_id):
    import pymupdf
    pages=[]; tables=[]; issues=[]
    pymupdf.TOOLS.mupdf_warnings(reset=True)
    with pymupdf.open(path) as d:
        if d.needs_pass: raise ValueError('encrypted PDF requires password')
        if len(d)==0: raise ValueError('empty PDF')
        for i,page in enumerate(d,1):
            try:
                text=page.get_text('text',sort=True)
            except Exception as e:
                text=''; issues.append((doc_id,str(i),'pdf_text_error',str(e)))
            if not text.strip(): issues.append((doc_id,str(i),'empty_text','OCR or visual inspection required'))
            pages.append((doc_id,i,text,len(text.strip())))
            try:
                for n,t in enumerate(page.find_tables().tables,1):
                    tables.append((doc_id,i,n,j(list(t.bbox)),j(t.extract()),j(t.header.names if t.header else [])))
            except Exception as e: issues.append((doc_id,str(i),'pdf_table_error',str(e)))
    parser_warnings=pymupdf.TOOLS.mupdf_warnings(reset=True)
    if parser_warnings.strip(): issues.append((doc_id,"","mupdf_warning",parser_warnings))
    return pages,tables,issues

def xlsx_rows(path,doc_id):
    import openpyxl
    out=[]; sheets=[]; issues=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        wb=openpyxl.load_workbook(path,read_only=True,data_only=False,keep_links=False)
        try:
            cached=openpyxl.load_workbook(path,read_only=True,data_only=True,keep_links=False)
            try:
                for ws in wb.worksheets:
                    cs=cached[ws.title]; ws.reset_dimensions(); cs.reset_dimensions()
                    n=0; formulas=0; missing_cache=0
                    for i,(a,b) in enumerate(zip_longest(ws.iter_rows(),cs.iter_rows(),fillvalue=()),1):
                        cells=[]
                        for col,(c,v) in enumerate(zip_longest(a,b),1):
                            if c is None or c.value is None: continue
                            item={'column':col,'type':c.data_type,'value':str(c.value),'number_format':getattr(c,'number_format',None)}
                            if c.data_type=='f':
                                formulas+=1; val=v.value if v is not None else None
                                item['cached_value']=None if val is None else str(val)
                                if val is None: missing_cache+=1
                            cells.append(item)
                        if cells: out.append((doc_id,ws.title,i,j(cells))); n+=1
                    sheets.append((doc_id,ws.title,ws.sheet_state,n,formulas,missing_cache))
                    if missing_cache: issues.append((doc_id,ws.title,'formula_cache_missing',str(missing_cache)))
            finally: cached.close()
        finally: wb.close()
        for w in caught: issues.append((doc_id,'','xlsx_warning',str(w.message)))
    return out,sheets,issues

DDL=[
'''CREATE TABLE IF NOT EXISTS ingestion_snapshot (name VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)''',
'''CREATE TABLE IF NOT EXISTS document_catalog (document_id VARCHAR PRIMARY KEY, relative_path VARCHAR UNIQUE, ticker VARCHAR, report_year VARCHAR, report_period VARCHAR, extension VARCHAR, sha256 VARCHAR, category VARCHAR, audit_flags VARCHAR, source_url VARCHAR, dataset_source VARCHAR, publication_date VARCHAR, group_status VARCHAR, eligibility VARCHAR, parse_status VARCHAR, error VARCHAR)''',
'''CREATE TABLE IF NOT EXISTS pdf_pages (document_id VARCHAR, page_no INTEGER, text VARCHAR, text_chars INTEGER, PRIMARY KEY(document_id,page_no))''',
'''CREATE TABLE IF NOT EXISTS pdf_tables (document_id VARCHAR,page_no INTEGER,table_no INTEGER,bbox_json VARCHAR,cells_json VARCHAR,header_json VARCHAR,PRIMARY KEY(document_id,page_no,table_no))''',
'''CREATE TABLE IF NOT EXISTS xlsx_rows (document_id VARCHAR,sheet_name VARCHAR,row_no INTEGER,cells_json VARCHAR,PRIMARY KEY(document_id,sheet_name,row_no))''',
'''CREATE TABLE IF NOT EXISTS xlsx_sheets (document_id VARCHAR,sheet_name VARCHAR,sheet_state VARCHAR,nonempty_rows INTEGER,formula_cells INTEGER,missing_formula_cache INTEGER,PRIMARY KEY(document_id,sheet_name))''',
'''CREATE TABLE IF NOT EXISTS ingestion_issues (document_id VARCHAR, location VARCHAR, issue VARCHAR, detail VARCHAR)''',
'''CREATE VIEW IF NOT EXISTS dev_pdf_pages AS SELECT p.*,d.ticker,d.report_year,d.report_period,d.sha256,d.relative_path FROM pdf_pages p JOIN document_catalog d USING(document_id) WHERE d.eligibility='priority_provisional' AND d.parse_status IN ('parsed','parsed_with_issues') AND p.text_chars>0''',
'''CREATE VIEW IF NOT EXISTS approved_documents AS SELECT * FROM document_catalog WHERE eligibility='approved' AND parse_status='parsed' ''',
]

def insert(db,table,rows):
    if rows:
        db.executemany('INSERT INTO '+table+' VALUES ('+','.join('?' for _ in rows[0])+')',rows)
def main(project,audit,backend='duckdb',limit=None,retry=False):
    project=project.resolve(); audit=audit.resolve(); root=project/'Financial_Statement_2025_Q2'
    repaired=audit/'indofundamental_audit_repaired'; eda=audit/'indofundamental_xbrl_eda'; norm=audit/'indofundamental_normalized_v2'
    inputs=[repaired/'file_manifest.csv',repaired/'review_queue.csv',eda/'entity_period_review.csv',eda/'file_evidence.csv']+[norm/n for n in wh.FILES.values()]
    for p in [root,*inputs]:
        if not p.exists(): raise FileNotFoundError(f'Missing required input: {p}')
    snapshot={p.name+':'+p.parent.name:sha(p) for p in inputs}; snapshot['pipeline_version']=VERSION
    manifest,queue,groups,evidence=map(read,inputs[:4]); bypath={r['relative_path']:r for r in manifest}
    if len(bypath)!=len(manifest): raise ValueError('duplicate manifest path')
    selected={r['relative_path'] for r in queue}; group={key(r):r for r in groups}; ev={r['relative_path']:r for r in evidence}
    for r in queue:
        if r['relative_path'] not in bypath or r['sha256']!=bypath[r['relative_path']]['sha256']: raise ValueError('Queue and manifest disagree')
    for r in read(norm/'normalized_facts.csv'):
        m=bypath.get(r['relative_path'])
        if not m or m['sha256']!=r['sha256'] or m['ticker']!=r['ticker'] or m['audit_flags']: raise ValueError('Financial fact lineage disagrees with manifest')
    storage=project/'storage'; storage.mkdir(parents=True,exist_ok=True)
    config=project/'config'; config.mkdir(exist_ok=True)
    out=storage/('financial.duckdb' if backend=='duckdb' else 'financial_test.sqlite')
    if not out.exists(): wh.build(norm,out,backend)
    if backend=='duckdb':
        import duckdb
        db=duckdb.connect(str(out))
    else:
        import sqlite3
        db=sqlite3.connect(out)
    try:
        # Check exact warehouse input hashes even when resuming after a crash.
        actual=dict(db.execute('SELECT filename,sha256 FROM input_manifest').fetchall())
        if actual!={n:sha(norm/n) for n in wh.FILES.values()}: raise ValueError('Existing warehouse uses different normalization inputs; do not overwrite')
        db.execute('BEGIN TRANSACTION')
        try:
            for sql in DDL: db.execute(sql)
            db.commit()
        except BaseException: db.rollback(); raise
        prev=dict(db.execute('SELECT name,value FROM ingestion_snapshot').fetchall())
        if prev and prev!=snapshot: raise ValueError('Input snapshot changed. Existing database left intact. New-version ingestion not implemented in M1.')
        if not prev:
            db.execute('BEGIN TRANSACTION')
            try:
                insert(db,'ingestion_snapshot',list(snapshot.items()))
                rows=[]
                for r in manifest:
                    path=r['relative_path']; g=group.get(key(r),{}).get('status',''); e=ev.get(path,{})
                    doc=hashlib.sha256((path+'\0'+r['sha256']).encode()).hexdigest()
                    allowed=not r['audit_flags'] and bool(r['sha256']) and e.get('sha256')==r['sha256']
                    wanted=allowed and ((path in selected and e.get('screen_status')=='sampled_unverified' and r['extension']=='.pdf') or (r['category']=='xlsx_workbook' and e.get('screen_status')=='parsed_unverified' and r['extension']=='.xlsx'))
                    tier='quarantined' if r['audit_flags'] else 'priority_provisional' if wanted and g in PRIORITY and r['extension']=='.pdf' else 'provisional_review' if wanted else 'catalog_only'
                    if g=='review_conflict_or_error' and not r['audit_flags']: tier='held_group_conflict'
                    rows.append((doc,path,r['ticker'],r['year'],r['period'],r['extension'],r['sha256'],r['category'],r['audit_flags'],r['original_source_url'],r['dataset_source'],r['publication_date'],g,tier,'pending' if wanted and tier!='held_group_conflict' else 'excluded', ''))
                insert(db,'document_catalog',rows);db.commit()
            except BaseException: db.rollback();raise
        settings={'dataset_root':str(root),'audit_root':str(audit),'database':str(out),'pipeline_version':VERSION,'snapshot':snapshot}
        (config/'ingestion_snapshot.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
        states="('pending','error')" if retry else "('pending')"
        todo=db.execute(f'SELECT document_id,relative_path,extension FROM document_catalog WHERE parse_status IN {states} ORDER BY ticker,extension,relative_path').fetchall()
        if limit is not None: todo=todo[:limit]
        for i,(doc,path,ext) in enumerate(todo,1):
            try:
                r=bypath[path]; p=resolve(root,r)
                if sha(p)!=r['sha256']: raise ValueError('Source hash mismatch: rerun catalog verification before processing')
                if ext=='.pdf': a,b,issues=pdf_rows(p,doc); tables=('pdf_pages','pdf_tables')
                else: a,b,issues=xlsx_rows(p,doc); tables=('xlsx_rows','xlsx_sheets')
                if sha(p)!=r['sha256']: raise ValueError('Source changed during parsing')
                state='parsed_with_issues' if issues else 'parsed'
                if ext=='.pdf' and not any(row[3] for row in a): state='needs_ocr'
                db.execute('BEGIN TRANSACTION')
                try:
                    for t in (*tables,'ingestion_issues'): db.execute('DELETE FROM '+t+' WHERE document_id=?',[doc])
                    insert(db,tables[0],a);insert(db,tables[1],b);insert(db,'ingestion_issues',issues)
                    db.execute('UPDATE document_catalog SET parse_status=?,error=? WHERE document_id=?',[state,'',doc]);db.commit()
                except BaseException: db.rollback();raise
            except Exception as e:
                db.execute('BEGIN TRANSACTION'); db.execute('UPDATE document_catalog SET parse_status=?,error=? WHERE document_id=?',['error',str(e),doc]);db.commit()
                print(f'ERROR {path}: {e}',flush=True)
            if i%10==0 or i==len(todo): print(f'{i}/{len(todo)} documents processed',flush=True)
        summary={'database':str(out),'backend':backend,'catalog':db.execute('SELECT count(*) FROM document_catalog').fetchone()[0], 'status_by_format':db.execute('SELECT extension,parse_status,count(*) FROM document_catalog GROUP BY extension,parse_status ORDER BY extension,parse_status').fetchall(),'counts':{t:db.execute('SELECT count(*) FROM '+t).fetchone()[0] for t in ['companies','facts','metrics','approved_facts','approved_metrics','pdf_pages','pdf_tables','xlsx_rows','xlsx_sheets','ingestion_issues','approved_documents']},'dev_searchable_pdf_candidates':db.execute('SELECT count(DISTINCT document_id) FROM dev_pdf_pages').fetchone()[0],'issue_counts':db.execute('SELECT issue,count(*) FROM ingestion_issues GROUP BY issue ORDER BY issue').fetchall(),'errors':db.execute("SELECT relative_path,error FROM document_catalog WHERE parse_status='error'").fetchall(),'limitations':['Provisional only: no independent source authentication or numeric reconciliation.','PDF tables are heuristic candidates, not verified table values; blank pages require inspection or OCR.','XLSX rows preserve cells, not normalized financial statements.','No Qdrant, embeddings, hybrid retrieval or add/replace/delete across snapshots yet.','Resume same snapshot only. Existing parsed records are not rehashed on resume.']}
        (storage/'ingestion_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(summary,indent=2,ensure_ascii=False));return summary
    finally: db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=Path.cwd());p.add_argument('--audit',type=Path);p.add_argument('--backend',choices=['duckdb','sqlite'],default='duckdb');p.add_argument('--limit',type=int);p.add_argument('--retry-errors',action='store_true');a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('--limit must be positive')
    main(a.project,a.audit or a.project.resolve().with_name(a.project.resolve().name+'_audit'),a.backend,a.limit,a.retry_errors)
