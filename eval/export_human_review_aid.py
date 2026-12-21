"""Generate human_review_evidence_pack.csv so 2 real human annotators can verify blind items quickly."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calc_engine import DEFAULT_TARGET_DB, FinancialCalculator
from rag_pipeline.calk_retriever import CalkRetriever

DATA_DIR = Path(__file__).resolve().parent / "data"


def export_evidence_pack() -> Path:
    queries = {
        row["query_id"]: row
        for line in (DATA_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and (row := json.loads(line))
    }
    blind_rows = list(csv.DictReader((DATA_DIR / "human_review_blind.csv").open("r", encoding="utf-8")))
    calc = FinancialCalculator(DEFAULT_TARGET_DB)
    retriever = CalkRetriever(use_reranker=False)

    out_path = DATA_DIR / "human_review_evidence_pack.csv"
    try:
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "query_id", "split", "slice", "question", "tickers", "period",
                "duckdb_status_note", "calk_candidate_pages", "calk_excerpt_preview",
            ])
            for brow in blind_rows:
                qid = brow["query_id"]
                q = queries[qid]
                tickers = q.get("tickers") or []
                per = q.get("period")
                db_note = "Tidak ada emiten/periode terpetakan di DB korpus."
                if tickers and per:
                    try:
                        if len(tickers) == 1:
                            b = calc.build_fact_bundle(tickers[0], per, include_peers=False, include_history=False)
                            quarantined = b["filing"].get("cfo_quarantined")
                            mid = (q.get("gold_numeric") or {}).get("metric_id")
                            m = next((x for x in b["metrics"] if x["metric_id"] == mid), None) if mid else None
                            db_note = (
                                f"filing={b['filing']['filing_id']} | cfo_quarantined={quarantined}"
                                + (f" | {mid}: status={m['status']} val={m['value']}" if m else "")
                            )
                        else:
                            cb = calc.compare_issuers(tickers, per)
                            q_list = [tk for tk, inf in cb["issuers"].items() if inf.get("cfo_quarantined")]
                            db_note = f"compare({tickers}) @ {per} | quarantined_cfo={q_list}"
                    except Exception as exc:
                        db_note = f"DB note: {exc}"

                calk_pages = "-"
                excerpt = "-"
                if tickers:
                    try:
                        hits = retriever.search(q["question"], ticker=tickers[0], period=per, limit=2)
                        if not hits and per is not None:
                            hits = retriever.search(q["question"], ticker=tickers[0], period=None, limit=2)
                        if hits:
                            calk_pages = "; ".join(f"{h.filing_id}:p{h.page_pdf}" for h in hits)
                            excerpt = hits[0].text[:240].replace("\n", " ")
                    except Exception as exc:
                        excerpt = f"CALK lookup skipped ({exc})"

                writer.writerow([
                    qid, q["split"], q["slice"], q["question"], ",".join(tickers), per or "",
                    db_note, calk_pages, excerpt,
                ])
    finally:
        retriever.close()
    return out_path


if __name__ == "__main__":
    p = export_evidence_pack()
    print("Exported:", p)
