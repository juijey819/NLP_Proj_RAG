# IndoFundamental — integrated ingestion M1

Extract the ZIP into the existing `NLP RAG Proj` project directory (the ZIP contains `pipeline/`). Do not move the raw dataset or existing audit directory.

From PowerShell, in the project root:

```powershell
python -m pip install -r .\pipeline\requirements.txt
python .\pipeline\ingest.py --limit 4
python .\pipeline\ingest.py
```

The first run builds DuckDB and ingests only four pending PDF/XLSX candidates to smoke-test dependencies and paths. The second run ingests all remaining pending candidates in this snapshot; it does not reprocess completed documents. If any files fail, inspect `storage/ingestion_summary.json`; after resolving errors, run `python .\pipeline\ingest.py --retry-errors`. Do not change inputs mid-run. No raw file is moved/deleted. One writer only. The pipeline will reject changed input snapshots; multi-year incremental replacement is not implemented yet. A failed backend build can leave a `.building` file after hard termination; inspect before removing it.

Inputs are the existing dataset and sibling `NLP RAG Proj_audit` directories (repaired manifest, review queue, XBRL evidence and normalized V2 CSVs). `--project` and `--audit` can specify alternate root paths, while the dataset subfolder name remains fixed for this milestone. Output: `storage/financial.duckdb`, `storage/ingestion_summary.json`, `config/ingestion_snapshot.json`. All original CSVs remain untouched.

PDF pages and heuristic table candidates, XLSX worksheet rows and formula cache, financial facts and metrics are persisted in the same database. The catalog keeps excluded/held source records. No approvals are inferred. `dev_pdf_pages` is an explicitly provisional view. Full OCR, formal table validation, source authentication, cross-format numerical reconciliation, Qdrant and add/replace/delete across snapshots are not implemented. XLSX rows are not canonical financial facts. The pipeline uses per-document transactions and checks source hashes for newly parsed PDF/XLSX; it does not rehash previously parsed files or original XBRL archives on resume. No concurrent writers supported.

## Verification performed
- Python syntax and actual 5,403-row catalog / 38,765 facts / 6,149 metrics using SQLite, with existing uploaded CSVs.
- PDF table extraction and blank-page handling on synthetic PDF; XLSX column locations and missing formula cache on synthetic workbook.
- Full pipeline insertion and resume on two synthetic raw files substituted into test copies of the actual manifests, not real financial reports.
- Missing raw file produces an error record; changed snapshot rejected; no approved records.
- DuckDB not installed in test environment, therefore DuckDB backend and full raw dataset ingestion still require local smoke test. Performance not benchmarked.
