"""Ablation A2: Dense vs BM25 vs Hybrid RRF vs Hybrid + Cross-Encoder Reranker on identical Qrels."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from qdrant_client import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import evaluate_retrieval_run
from eval.run_baseline_suite import load_benchmark
from rag_pipeline.calk_retriever import CalkHit, CalkRetriever

RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def _search_variant(
    ret: CalkRetriever,
    variant: str,
    query: str,
    *,
    ticker: str | None,
    period: str | None,
    limit: int = 10,
) -> list[str]:
    ret._ensure_loaded()
    assert ret._client is not None

    must = [
        models.FieldCondition(key="section", match=models.MatchValue(value="calk")),
        models.FieldCondition(key="role", match=models.MatchValue(value="calk_text_evidence")),
    ]
    if ticker:
        must.append(models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker.upper())))
    if variant != "dense_only" and period:
        must.append(models.FieldCondition(key="period", match=models.MatchValue(value=period.upper())))
    filt = models.Filter(must=must)

    def _to_deduped_hits(pts: list[Any], ranking_lbl: str, cap: int) -> list[CalkHit]:
        seen: set[str] = set()
        out: list[CalkHit] = []
        for pt in pts:
            p = pt.payload or {}
            fid = str(p.get("filing_id", ""))
            pg = int(p.get("page_pdf", 0))
            dpid = f"{fid}:p{pg}"
            if dpid in seen:
                continue
            seen.add(dpid)
            out.append(
                CalkHit(
                    chunk_id=str(p.get("chunk_id", pt.id)),
                    filing_id=fid,
                    ticker=str(p.get("ticker", "")),
                    period=str(p.get("period", "")),
                    page_pdf=pg,
                    pdf_uri=str(p.get("pdf_uri", "")),
                    sha256=str(p.get("sha256", "")),
                    score=float(pt.score),
                    ranking=ranking_lbl,
                    text=str(p.get("text", "")),
                    source_spans=list(p.get("source_spans") or []),
                )
            )
            if len(out) >= cap:
                break
        return out

    if variant == "dense_only":
        dense = ret._encode_dense(query)
        pts = ret._client.query_points(
            ret.collection, query=dense, using="semantic", query_filter=filt, limit=limit * 4, with_payload=True
        ).points
        return [f"{h.filing_id}:p{h.page_pdf}" for h in _to_deduped_hits(pts, "cosine", limit)]

    if variant == "bm25_only":
        sparse = ret._encode_sparse(query)
        if sparse is None:
            return []
        pts = ret._client.query_points(
            ret.collection, query=sparse, using="lexical", query_filter=filt, limit=limit * 4, with_payload=True
        ).points
        return [f"{h.filing_id}:p{h.page_pdf}" for h in _to_deduped_hits(pts, "bm25", limit)]

    if variant == "hybrid_rrf_equal":
        dense = ret._encode_dense(query)
        sparse = ret._encode_sparse(query)
        if sparse is None:
            return _search_variant(ret, "dense_only", query, ticker=ticker, period=period, limit=limit)
        prefetch = [
            models.Prefetch(query=dense, using="semantic", filter=filt, limit=max(32, limit * 8)),
            models.Prefetch(query=sparse, using="lexical", filter=filt, limit=max(32, limit * 8)),
        ]
        pts = ret._client.query_points(
            ret.collection, prefetch=prefetch, query=models.RrfQuery(rrf=models.Rrf(k=10)), query_filter=filt, limit=limit * 5, with_payload=True
        ).points
        return [f"{h.filing_id}:p{h.page_pdf}" for h in _to_deduped_hits(pts, "rrf", limit)]

    if variant == "hybrid_weighted":
        hits = ret.search(query, ticker=ticker, period=period, limit=limit, use_reranker=False)
        return [f"{h.filing_id}:p{h.page_pdf}" for h in hits]

    if variant == "hybrid_rerank":
        hits = ret.search(query, ticker=ticker, period=period, limit=limit, use_reranker=True, candidate_limit=24)
        return [f"{h.filing_id}:p{h.page_pdf}" for h in hits]

    raise ValueError(f"Unknown retrieval variant: {variant}")


def run_ablation_a2(split: str = "dev") -> dict[str, Any]:
    queries, qrels_all, manifest = load_benchmark(split)
    ret_queries = [q for q in queries if any(g > 0 for g in qrels_all.get(q["query_id"], {}).values())]
    scoped_qrels = {q["query_id"]: qrels_all[q["query_id"]] for q in ret_queries}

    variants = ("dense_only", "bm25_only", "hybrid_rrf_equal", "hybrid_weighted", "hybrid_rerank")
    ret = CalkRetriever(use_reranker=True)
    results: dict[str, Any] = {}
    try:
        ret._ensure_loaded()
        ret._ensure_reranker()
        for var in variants:
            rankings: dict[str, list[str]] = {}
            latencies_ms: list[float] = []
            for q in ret_queries:
                qid = q["query_id"]
                tk = q["tickers"][0] if q["tickers"] else None
                per = q.get("period")
                t0 = time.monotonic()
                ranked = _search_variant(ret, var, q["question"], ticker=tk, period=per, limit=10)
                if not ranked and per is not None:
                    ranked = _search_variant(ret, var, q["question"], ticker=tk, period=None, limit=10)
                latencies_ms.append((time.monotonic() - t0) * 1000.0)
                rankings[qid] = ranked

            metrics = evaluate_retrieval_run(rankings, scoped_qrels)
            metrics["mean_latency_ms"] = round(float(np.mean(latencies_ms)), 1)
            metrics["p95_latency_ms"] = round(float(np.percentile(latencies_ms, 95)), 1)
            results[var] = metrics
    finally:
        ret.close()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    payload = {
        "ablation": "A2_retrieval_variants",
        "split": split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "qrels_sha256": manifest["files"]["qrels.jsonl"]["sha256"],
        "variants": results,
    }
    json_path = RESULTS_ROOT / f"ablation_a2_{split}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = RESULTS_ROOT / f"ablation_a2_{split}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "n_queries", "recall_at_5", "recall_at_10", "ndcg_at_10", "mrr_at_10", "mean_latency_ms", "p95_latency_ms"])
        for var, m in results.items():
            w.writerow([var, m["n_retrieval_queries"], m["recall_at_5"], m["recall_at_10"], m["ndcg_at_10"], m["mrr_at_10"], m["mean_latency_ms"], m["p95_latency_ms"]])
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jalankan Ablasi A2 (Dense vs BM25 vs Hybrid vs Hybrid+Rerank).")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    args = parser.parse_args()
    out = run_ablation_a2(args.split)
    print(json.dumps(out, indent=2, ensure_ascii=False))
