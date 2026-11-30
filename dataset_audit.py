#!/usr/bin/env python3
"""Read-only audit of IDX report archives arranged ticker/year/period/file.
Run inside the extracted dataset: python dataset_audit.py
Optional: python dataset_audit.py --root PATH --out PATH --pages 8
Requires pypdf. Results are candidates for human review, not certified filings.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

TARGET = 'BBCA BBRI BMRI BBNI ICBP MYOR ROTI ULTJ PTBA ITMG GEMS BUMI TLKM ISAT EXCL MTEL MIKA HEAL SILO SRAJ AMRT MAPI ACES RALS'.split()
SOURCE = 'https://huggingface.co/datasets/Azzindani/IDX_Financial_Statements'
PATTERNS = {
    'position': r'laporan\s+posisi\s+keuangan|neraca\b|statements?\s+of\s+financial\s+position|balance\s+sheets?',
    'income': r'laporan\s+laba\s+rugi|statements?\s+of\s+(?:profit\s+or\s+loss|income|comprehensive\s+income)|income\s+statements?',
    'cashflow': r'laporan\s+arus\s+kas|statements?\s+of\s+cash\s+flows?',
    'equity': r'laporan\s+perubahan\s+ekuitas|statements?\s+of\s+changes\s+in\s+equity',
    'notes': r'catatan\s+atas\s+laporan\s+keuangan|notes\s+to\s+(?:the\s+)?(?:consolidated\s+)?financial\s+statements',
}
# Include optional words common in bilingual consolidated reports.
PATTERNS = {k:v.replace(r'laporan\s+', r'laporan\s+(?:konsolidasian\s+)?').replace(r'of\s+', r'of\s+(?:consolidated\s+)?') for k,v in PATTERNS.items()}
ANC = re.compile(r'check\s*list|daftar\s+pengungkapan|surat[ _-]*(?:pernyataan|pengantar)|bod[ _-]*statement|management[ _-]*statement|cover[ _-]*letter|director[s\']*[ _-]*statement', re.I)
REPORT = re.compile(r'financial[ _-]*statements?|laporan[ _-]*keuangan|lapkeu|(?:^|[ _-])(?:fs|lk)(?:[ _.-]|$)|annual[ _-]*report|laporan[ _-]*tahunan', re.I)
ANNUAL = re.compile(r'annual[ _-]*report|laporan[ _-]*tahunan', re.I)

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def norm(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).lower()).strip()

def parse_path(path, root):
    parts = path.relative_to(root).parts
    if len(parts)>=4 and re.fullmatch('[A-Z0-9]{4,6}',parts[0].upper()) and re.fullmatch(r'20\d{2}',parts[1]):
        p=parts[2].upper()
        if p in {'Q1','Q2','Q3','Q4','FY','H1','H2','ANNUAL'}: return parts[0].upper(), parts[1], p
    return '', '', ''

def inspect_pdf(path, row, max_pages):
    from pypdf import PdfReader
    reader = PdfReader(path, strict=False)
    if reader.is_encrypted and not reader.decrypt(''):
        raise ValueError('Encrypted PDF; cannot inspect')
    n=len(reader.pages)
    if not n: raise ValueError('Zero-page PDF')
    row['pages']=n
    # Early pages often contain financial statements and a table of contents.
    indices = list(range(min(n,max_pages)))
    if n>max_pages: indices = sorted(set(indices+[n//2,n-1]))
    texts=[]; errors=[]
    for i in indices:
        try: texts.append(reader.pages[i].extract_text() or '')
        except Exception as e: errors.append(f'page {i+1}: {str(e)[:150]}')
    text=norm(' '.join(texts))
    row.update(sample_pages=len(indices), sample_chars=len(text), sample_errors='; '.join(errors),
               sample_text_sha256=hashlib.sha256(text.encode()).hexdigest() if len(text)>=200 and not errors else '')
    hits=[k for k,p in PATTERNS.items() if re.search(p,text,re.I)]
    row['statement_signals']='|'.join(hits)
    name=path.stem
    core=sum(k in hits for k in ('position','income','cashflow','equity'))
    if ANNUAL.search(name) and not ANC.search(name):
        category='annual_report_candidate'
    elif core>=2 and not ANC.search(name):
        category='main_report_candidate'
    elif ANC.search(name) and core<2:
        category='administrative_candidate'
    elif len(text)<200 or errors:
        category='needs_ocr_or_review'
    elif ANC.search(name):
        category='ambiguous_review'
    elif REPORT.search(name) or core or 'notes' in hits:
        category='possible_report_review'
    else: category='other_review'
    row['category']=category
    row['status']='sample_readable' if len(text)>=200 and not errors else 'review'

def inspect_archive(path,row):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        row['archive_members']=len(names)
        if path.suffix.lower()=='.xlsx':
            if not {'[Content_Types].xml','xl/workbook.xml'}.issubset(names): raise ValueError('Not a standard XLSX workbook')
            info=z.getinfo('xl/workbook.xml')
            if info.file_size>10_000_000: raise ValueError('Workbook metadata unexpectedly large')
            tree=ET.fromstring(z.read(info))
            row['sheet_names']='|'.join(e.attrib.get('name','') for e in tree.iter() if e.tag.split('}')[-1]=='sheet')
            row['category']='xlsx_workbook'; row['status']='metadata_readable'
        else:
            xbrl=[n for n in names if n.lower().endswith('.xbrl')]
            xml=[n for n in names if n.lower().endswith('.xml')]
            instances=[]
            # Inspect XML prefix only; do not extract or follow external references.
            for name in xbrl+xml:
                with z.open(name) as f: prefix=f.read(65536)
                if re.search(rb'<(?:[\w.-]+:)?xbrl(?:\s|>)',prefix,re.I): instances.append(name)
            row['xbrl_instances']='|'.join(instances)
            row['taxonomy_members']=sum(n.lower().endswith('.xsd') for n in names)
            row['category']='xbrl_instance_archive' if instances else ('xbrl_related_archive' if xbrl or row['taxonomy_members'] or 'xbrl' in path.name.lower() else 'other_zip')
            row['status']='metadata_readable'

def write_csv(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

FIELDS='relative_path ticker year period extension bytes sha256 exact_duplicate_of pages sample_pages sample_chars sample_errors sample_text_sha256 statement_signals category status archive_members taxonomy_members xbrl_instances sheet_names error dataset_source original_source_url publication_date review_status'.split()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.cwd()); ap.add_argument('--out',type=Path)
    ap.add_argument('--pages',type=int,default=8,help='Number of early PDF pages to sample (plus middle and last)')
    args=ap.parse_args(); root=args.root.resolve(); out=(args.out or root.parent/(root.name+'_audit')).resolve()
    if not root.is_dir() or args.pages<1: ap.error('Invalid root or --pages')
    if root==out: ap.error('Output directory must differ from dataset root')
    try: import pypdf
    except ImportError: sys.exit('Install dependency: python -m pip install pypdf')
    out.mkdir(parents=True,exist_ok=True)
    paths=sorted(p for p in root.rglob('*') if p.is_file() and not p.is_relative_to(out))
    rows=[]; seen={}; cache={}; groups=defaultdict(list)
    print(f'Auditing {len(paths):,} files from {root}',flush=True)
    for i,path in enumerate(paths,1):
        t,y,q=parse_path(path,root); ext=path.suffix.lower()
        row=dict(relative_path=path.relative_to(root).as_posix(),ticker=t,year=y,period=q,extension=ext,
                 dataset_source=SOURCE,review_status='pending',original_source_url='',publication_date='')
        try:
            row['bytes']=path.stat().st_size
            if ext=='.crdownload': row.update(category='incomplete_download',status='excluded')
            elif ext not in {'.pdf','.xlsx','.zip'}: row.update(category='other_file',status='excluded')
            else:
                h=sha256(path); row['sha256']=h; key=(ext,h)
                if key in seen:
                    row['exact_duplicate_of']=seen[key]
                    row.update(cache[key])
                    # Filename-based categories may differ; do not reuse classification blindly for PDF.
                    if ext=='.pdf' and path.stem != Path(seen[key]).stem:
                        inspect_pdf(path,row,args.pages)
                else:
                    seen[key]=row['relative_path']
                    if ext=='.pdf': inspect_pdf(path,row,args.pages)
                    else: inspect_archive(path,row)
                    cache[key]={k:v for k,v in row.items() if k in FIELDS and k not in {'relative_path','ticker','year','period','extension','bytes','sha256','exact_duplicate_of','dataset_source','review_status','original_source_url','publication_date'}}
        except Exception as e:
            row.update(status='error',error=f'{type(e).__name__}: {e}',category='unreadable_review')
            # Do not cache failures; a different path may still be inspectable.
            if 'sha256' in row and (ext,row['sha256']) not in cache: seen.pop((ext,row['sha256']),None)
        rows.append(row)
        if t: groups[(t,y,q)].append(row)
        if i%100==0 or i==len(paths): print(f'  {i:,}/{len(paths):,} files',flush=True)
    coverage=[]; review=[]; used_hashes=set(); used_text=set()
    for (t,y,q),rs in sorted(groups.items()):
        pdf=[r for r in rs if r['extension']=='.pdf']
        main=[r for r in pdf if r.get('category')=='main_report_candidate' and r.get('status')=='sample_readable']
        # One provisional representative per ticker-period, prioritizing notes and page coverage.
        main.sort(key=lambda r:(bool(ANC.search(r['relative_path'])), 'notes' not in r.get('statement_signals','').split('|'), -int(r.get('pages',0)), r['relative_path']))
        pick=next((r for r in main if r['sha256'] not in used_hashes and (not r.get('sample_text_sha256') or r['sample_text_sha256'] not in used_text)),None)
        if pick:
            used_hashes.add(pick['sha256']); used_text.add(pick.get('sample_text_sha256',''))
            review.append(pick)
        xlsx=sum(r.get('category')=='xlsx_workbook' and r.get('status')=='metadata_readable' for r in rs)
        xbrl=sum(r.get('category')=='xbrl_instance_archive' and r.get('status')=='metadata_readable' for r in rs)
        coverage.append(dict(ticker=t,year=y,period=q,pdf_files=len(pdf),main_report_candidates=len(main),xlsx_workbooks=xlsx,xbrl_instance_archives=xbrl,selected_pdf=pick['relative_path'] if pick else '',dual_engine_candidate=bool(pick and (xlsx or xbrl)),target_24=t in TARGET))
    cf='ticker year period pdf_files main_report_candidates xlsx_workbooks xbrl_instance_archives selected_pdf dual_engine_candidate target_24'.split()
    write_csv(out/'file_manifest.csv',rows,FIELDS); write_csv(out/'coverage.csv',coverage,cf)
    write_csv(out/'review_queue.csv',review,FIELDS)
    write_csv(out/'errors.csv',[r for r in rows if r.get('status')=='error'],FIELDS)
    write_csv(out/'review_other_pdfs.csv',[r for r in rows if r['extension']=='.pdf' and r.get('category') not in {'main_report_candidate','administrative_candidate'}],FIELDS)
    target_cov=[r for r in coverage if r['target_24']]
    stats=dict(total_files=len(rows),files_by_extension=dict(Counter(r['extension'] for r in rows)),categories=dict(Counter(r.get('category','') for r in rows)),statuses=dict(Counter(r.get('status','') for r in rows)),total_bytes=sum(r.get('bytes',0) for r in rows),exact_unique_pdf_hashes=len({r['sha256'] for r in rows if r['extension']=='.pdf' and r.get('sha256')}),tickers=len({r['ticker'] for r in coverage}),ticker_period_groups=len(coverage),groups_by_period=dict(Counter(f"{r['year']}_{r['period']}" for r in coverage)),unmapped_files=sum(not r['ticker'] for r in rows),provisional_main_reports=len(review),dual_engine_groups=sum(r['dual_engine_candidate'] for r in coverage),target_24_main_reports=sum(bool(r['selected_pdf']) for r in target_cov),target_24_dual_engine_groups=sum(r['dual_engine_candidate'] for r in target_cov),target_24_missing_tickers=sorted(set(TARGET)-{r['ticker'] for r in target_cov}),minimum_300_candidate_gap=max(0,300-len(review)),human_verified_reports=0)
    (out/'summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(stats,indent=2,ensure_ascii=False)); print(f'Results: {out}\nProvisional count only; original source, period, content and near-duplicates require review.',flush=True)
if __name__=='__main__': main()
