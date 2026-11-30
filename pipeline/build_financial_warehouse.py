"""Build a provisional financial warehouse; never promotes data to approved.
SQLite tested backend; optional DuckDB backend uses the same portable DDL.
Input is the output directory of financial_normalizer.py V2.
"""
import argparse, csv, json, hashlib, sqlite3, os, math
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

FILES={'companies':'companies.csv','facts':'normalized_facts.csv','metrics':'metrics_preview.csv','accounting_checks':'accounting_checks.csv','review_issues':'review_issues.csv'}
SPECS={
 'liabilities_to_assets': [('liabilities','current'),('assets','current')],
 'liabilities_to_equity':[('liabilities','current'),('equity','current')],
 'roa_period':[('net_profit','current'),('assets','current'),('assets','opening')],
 'roe_parent_period':[('parent_profit','current'),('parent_equity','current'),('parent_equity','opening')],
 'net_profit_margin':[('net_profit','current'),('revenue','current')],
 'gross_profit_margin':[('gross_profit','current'),('revenue','current')],
 'current_ratio':[('current_assets','current'),('current_liabilities','current')],
 'profit_yoy':[('net_profit','current'),('net_profit','prior_comparable')],
 'revenue_yoy':[('revenue','current'),('revenue','prior_comparable')],
}
PASS={'pass_basic','pass_extended'}
PRIORITY={'strong_candidate_review','cross_format_candidate_review'}

def require(condition,message):
    if not condition: raise ValueError(message)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f); return r.fieldnames, list(r)

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def link_key(r): return tuple(r[k] for k in ('source_id','fact_no','context_id','sha256'))

def unique(rows, keys):
    idx={tuple(r[k] for k in keys):r for r in rows}
    require(len(idx)==len(rows),f'Duplicate key: {keys}')
    return idx

def calc(metric, v):
    with localcontext() as ctx:
        ctx.prec=120
        if metric in ('roa_period','roe_parent_period'):
            return v[0]/((v[1]+v[2])/2)
        if metric.endswith('_yoy'): return (v[0]-v[1])/v[1]
        return v[0]/v[1]

def audit(t):
    companies=unique(t['companies'],['source_id'])
    unique(t['facts'],['source_id','account','slot'])
    unique(t['metrics'],['source_id','metric'])
    links=unique(t['facts'],['source_id','fact_no','context_id','sha256'])
    fact_sources={r['source_id'] for r in t['facts']}
    metric_sources={r['source_id'] for r in t['metrics']}
    for table in ('facts','metrics','accounting_checks','review_issues'):
        for r in t[table]:
            c=companies[(r['source_id'],)]
            require(c['ticker']==r['ticker'],f'Ticker mismatch {table} {r}')
    for r in t['facts']:
        require(r['status']=='provisional_unreconciled','Unexpected fact approval status')
        require(Decimal(r['value']).is_finite(),'Non-finite fact')
        require(r['group_status']==companies[(r['source_id'],)]['group_status'],'Group status mismatch')
    metric_links=[]
    for r in t['metrics']:
        require(r['status']=='provisional_unreconciled','Unexpected metric approval status')
        require(r['balance_current_status'] in PASS and r['balance_opening_status'] in PASS,'Metric failed balance gate')
        l=json.loads(r['lineage']); rr=[links[link_key(x)] for x in l]
        # A prior-period denominator can be referenced twice in the original lineage.
        rr=list({link_key(x):x for x in rr}.values())
        require([(x['account'],x['slot']) for x in rr]==SPECS[r['metric']],f'Incorrect metric dependencies {r["ticker"]} {r["metric"]}')
        for x in rr:
            require(all(x[k]==r[k] for k in ('source_id','ticker','scope','currency')),'Metric lineage metadata mismatch')
            require(x['balance_current_status'] in PASS and x['balance_opening_status'] in PASS,'Dependency failed balance gate')
        actual=Decimal(r['value']); expected=calc(r['metric'],[Decimal(x['value']) for x in rr])
        require(actual.is_finite() and abs(expected-actual)<=Decimal('1e-85')*max(Decimal(1),abs(expected)),f'Metric calculation mismatch: {r["ticker"]} {r["metric"]}')
        for i,x in enumerate(rr):
            metric_links.append({'source_id':r['source_id'],'metric':r['metric'],'dependency_order':str(i+1),**{k:x[k] for k in ('fact_no','context_id','sha256','account','slot')}})
    gate=[]
    for c in t['companies']:
        s=c['source_id']; group=c['group_status']
        tier=('held_identity_or_period' if s not in fact_sources else 'held_accounting' if s not in metric_sources else 'priority_provisional' if group in PRIORITY else 'additional_evidence_required')
        gate.append({'source_id':s,'ticker':c['ticker'],'review_tier':tier,'approval_status':'not_approved','source_authentication':'not_performed','cross_format_reconciliation':'not_performed','has_normalized_facts':str(int(s in fact_sources)),'has_metrics':str(int(s in metric_sources))})
    return metric_links,gate

def build(root,out,backend):
    root=root.resolve(); out=out.resolve(); require(not out.exists(),f'Output already exists: {out}')
    fields={}; t={}; hashes={}
    for table,name in FILES.items():
        fields[table],t[table]=read(root/name); hashes[name]=sha(root/name)
    links,gates=audit(t)
    t['metric_dependencies']=links; fields['metric_dependencies']=list(links[0])
    t['source_review']=gates; fields['source_review']=list(gates[0])
    t['input_manifest']=[{'filename':k,'sha256':v} for k,v in hashes.items()]; fields['input_manifest']=['filename','sha256']
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(out.name+'.building'); require(not tmp.exists(),f'Temporary output already exists: {tmp}')
    if backend=='duckdb':
        import duckdb
        db=duckdb.connect(str(tmp))
    else: db=sqlite3.connect(tmp)
    def q(s): return '"'+s.replace('"','""')+'"'
    try:
        db.execute("BEGIN TRANSACTION")
        for table,rows in t.items():
            cols=fields[table]
            db.execute(f'CREATE TABLE {q(table)} ('+', '.join(q(k)+' TEXT NOT NULL' for k in cols)+')')
            # Exact decimal strings preserved: avoid binary float truncation on ingestion.
            if rows: db.executemany(f'INSERT INTO {q(table)} VALUES ('+','.join('?' for _ in cols)+')', [[r[k] for k in cols] for r in rows])
            require(db.execute(f'SELECT COUNT(*) FROM {q(table)}').fetchone()[0]==len(rows),'Row count mismatch')
        for name,table,columns in [('company_source','companies','source_id'),('fact_key','facts','source_id, account, slot'),('fact_lineage','facts','source_id, fact_no, context_id, sha256'),('metric_key','metrics','source_id, metric'),('review_source','source_review','source_id')]:
            db.execute(f'CREATE UNIQUE INDEX {name} ON {table} ({columns})')
        db.execute('CREATE INDEX fact_ticker ON facts (ticker, account, slot)')
        db.execute('CREATE INDEX metric_ticker ON metrics (ticker, metric)')
        db.execute('CREATE VIEW provisional_metrics AS SELECT m.*, c.Sector AS sector, c.EntityName AS entity_name, s.review_tier, s.approval_status FROM metrics m JOIN companies c ON m.source_id=c.source_id JOIN source_review s ON s.source_id=m.source_id')
        db.execute("CREATE VIEW priority_preview_metrics AS SELECT * FROM provisional_metrics WHERE review_tier='priority_provisional'")
        db.execute("CREATE VIEW approved_metrics AS SELECT * FROM provisional_metrics WHERE approval_status='approved' AND status='approved'")
        db.execute("CREATE VIEW approved_facts AS SELECT f.* FROM facts f JOIN source_review s ON f.source_id=s.source_id WHERE s.approval_status='approved' AND f.status='approved'")
        require(db.execute('SELECT COUNT(*) FROM approved_metrics').fetchone()[0]==0,'Unexpected approved metrics')
        require(db.execute('SELECT COUNT(*) FROM approved_facts').fetchone()[0]==0,'Unexpected approved facts')
        require(db.execute('SELECT COUNT(*) FROM provisional_metrics').fetchone()[0]==len(t['metrics']),'Join loss or duplication')
        db.commit()
    except BaseException:
        db.close(); tmp.unlink(missing_ok=True); raise
    db.close(); os.replace(tmp,out)
    result={'backend':backend,'tables':{k:len(v) for k,v in t.items()},'review_tiers':dict(Counter(x['review_tier'] for x in gates)),'metric_calculations_verified':len(t['metrics']),'approved_facts':0,'approved_metrics':0,'input_hashes':hashes,'limitations':['Internal arithmetic and lineage checks only; not independent source verification.','All numeric values stored as exact decimal text; cast explicitly for approximate SQL analytics or use Decimal for calculations.','Single-period dataset; no historical prices or final sector metric validation.']}
    report=out.with_suffix(out.suffix+'.summary.json'); report.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2)); return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,default=Path('indofundamental_normalized_v2')); p.add_argument('--backend',choices=['sqlite','duckdb'],default='sqlite'); p.add_argument('--out',type=Path); a=p.parse_args()
    build(a.input,a.out or Path('indofundamental_financial_preview.'+('duckdb' if a.backend=='duckdb' else 'sqlite')),a.backend)
