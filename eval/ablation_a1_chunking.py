"""Ablation A1: fixed vs heading-aware vs hierarchical chunking on identical dev CALK pages & Qrels."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import numpy as np
from qdrant_client import QdrantClient, models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import evaluate_retrieval_run
from eval.run_baseline_suite import load_benchmark
from rag_pipeline.calk_retriever import CalkRetriever, _sparse_terms

TEXT_BLOCKS_PARQUET = PROJECT_ROOT / "audit" / "ekstraksi_335" / "text_blocks.parquet"
RESULTS_ROOT = Path(__file__).resolve().parent / "results"
_HEADING_RE = re.compile(
    r"^(?:\d{1,2}\.\s+[A-Z][A-Z\s,/&-]{3,}|[a-z]\.\s+[A-Z].{3,}|CATATAN\s+ATAS\s+LAPORAN|NOTES\s+TO\s+THE)",
)


def _fetch_calk_pages_per_filing(filing_ids: set[str]) -> dict[str, set[int]]:
    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://127.0.0.1:6341"), timeout=20)
    out: dict[str, set[int]] = {}
    try:
        for fid in sorted(filing_ids):
            filt = models.Filter(must=[
                models.FieldCondition(key="section", match=models.MatchValue(value="calk")),
                models.FieldCondition(key="role", match=models.MatchValue(value="calk_text_evidence")),
                models.FieldCondition(key="filing_id", match=models.MatchValue(value=fid)),
            ])
            pages: set[int] = set()
            offset = None
            while True:
                pts, offset = client.scroll("calk_2023_2025", scroll_filter=filt, limit=500, offset=offset, with_payload=True)
                for pt in pts:
                    pg = (pt.payload or {}).get("page_pdf")
                    if pg:
                        pages.add(int(pg))
                if offset is None:
                    break
            out[fid] = pages
    finally:
        client.close()
    return out


def _load_filing_blocks(filing_ids: set[str], allowed_pages: dict[str, set[int]]) -> dict[str, list[dict[str, Any]]]:
    con = duckdb.connect()
    placeholders = ", ".join(f"'{fid}'" for fid in sorted(filing_ids))
    rows = con.execute(
        f"""
        SELECT filing_id, page_pdf, order_on_page, COALESCE(text, raw_text, '') AS txt
        FROM '{TEXT_BLOCKS_PARQUET.as_posix()}'
        WHERE filing_id IN ({placeholders})
        ORDER BY filing_id, page_pdf, order_on_page
        """
    ).fetchall()
    con.close()

    by_filing: dict[str, list[dict[str, Any]]] = {fid: [] for fid in filing_ids}
    for fid, pg, _ord, txt in rows:
        if pg in allowed_pages.get(fid, set()):
            clean = " ".join(str(txt).split())
            if clean:
                by_filing[fid].append({"page_pdf": int(pg), "text": clean})
    return by_filing


def _build_chunks_for_strategy(filing_id: str, blocks: list[dict[str, Any]], strategy: str) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    if strategy == "fixed":
        # Group blocks sequentially ignoring heading transitions up to ~950 chars
        buf: list[str] = []
        buf_len = 0
        start_pg = blocks[0]["page_pdf"] if blocks else 1
        for b in blocks:
            if buf_len + len(b["text"]) > 950 and buf:
                txt = " ".join(buf)
                chunks.append({"filing_id": filing_id, "page_pdf": start_pg, "text": txt})
                # Keep trailing ~150 chars overlap
                overlap = txt[-150:]
                buf = [overlap, b["text"]]
                buf_len = len(overlap) + len(b["text"])
                start_pg = b["page_pdf"]
            else:
                if not buf:
                    start_pg = b["page_pdf"]
                buf.append(b["text"])
                buf_len += len(b["text"])
        if buf:
            chunks.append({"filing_id": filing_id, "page_pdf": start_pg, "text": " ".join(buf)})
        return chunks

    if strategy == "heading_aware":
        buf = []
        buf_len = 0
        cur_pg = blocks[0]["page_pdf"] if blocks else 1
        for b in blocks:
            is_heading = bool(_HEADING_RE.match(b["text"]))
            if ((is_heading and buf_len >= 250) or (buf_len + len(b["text"]) > 1100)) and buf:
                chunks.append({"filing_id": filing_id, "page_pdf": cur_pg, "text": " ".join(buf)})
                buf = [b["text"]]
                buf_len = len(b["text"])
                cur_pg = b["page_pdf"]
            else:
                if not buf or b["page_pdf"] != cur_pg and buf_len < 120:
                    cur_pg = b["page_pdf"]
                buf.append(b["text"])
                buf_len += len(b["text"])
        if buf:
            chunks.append({"filing_id": filing_id, "page_pdf": cur_pg, "text": " ".join(buf)})
        return chunks

    if strategy == "hierarchical":
        # Child chunks (~550 chars) prefixed with their active parent section heading
        cur_heading = "Catatan atas Laporan Keuangan"
        buf = []
        buf_len = 0
        cur_pg = blocks[0]["page_pdf"] if blocks else 1
        for b in blocks:
            if _HEADING_RE.match(b["text"]):
                if buf:
                    chunks.append({"filing_id": filing_id, "page_pdf": cur_pg, "text": f"[{cur_heading}] " + " ".join(buf)})
                    buf = []
                    buf_len = 0
                cur_heading = b["text"][:100]
                cur_pg = b["page_pdf"]
            if buf_len + len(b["text"]) > 550 and buf:
                chunks.append({"filing_id": filing_id, "page_pdf": cur_pg, "text": f"[{cur_heading}] " + " ".join(buf)})
                buf = [b["text"]]
                buf_len = len(b["text"])
                cur_pg = b["page_pdf"]
            else:
                if not buf:
                    cur_pg = b["page_pdf"]
                buf.append(b["text"])
                buf_len += len(b["text"])
        if buf:
            chunks.append({"filing_id": filing_id, "page_pdf": cur_pg, "text": f"[{cur_heading}] " + " ".join(buf)})
        return chunks

    raise ValueError(f"Unknown chunking strategy: {strategy}")


def _bm25_rank_chunks(query: str, chunks: list[dict[str, Any]], top_k: int = 10) -> list[tuple[dict[str, Any], float]]:
    q_terms = _sparse_terms(query)
    if not q_terms or not chunks:
        return []
    doc_tfs: list[Counter[str]] = []
    df: Counter[str] = Counter()
    lengths: list[int] = []
    for ch in chunks:
        tf = _sparse_terms(ch["text"])
        doc_tfs.append(tf)
        lengths.append(sum(tf.values()) or 1)
        for t in tf:
            if t in q_terms:
                df[t] += 1
    avgdl = sum(lengths) / len(lengths)
    n_docs = len(chunks)
    k1, b_param = 1.5, 0.75
    scored: list[tuple[int, float]] = []
    for idx, tf in enumerate(doc_tfs):
        s = 0.0
        dl = lengths[idx]
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b_param + b_param * dl / avgdl)))
        if s > 0:
            scored.append((idx, s))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [(chunks[i], sc) for i, sc in scored[:top_k]]


def run_ablation_a1(split: str = "dev") -> dict[str, Any]:
    queries, qrels_all, manifest = load_benchmark(split)
    ret_queries = [q for q in queries if any(g > 0 for g in qrels_all.get(q["query_id"], {}).values())]
    scoped_qrels = {q["query_id"]: qrels_all[q["query_id"]] for q in ret_queries}

    target_filings: set[str] = set()
    for q in ret_queries:
        for dpid in scoped_qrels[q["query_id"]]:
            target_filings.add(dpid.split(":p", 1)[0])

    allowed_pages = _fetch_calk_pages_per_filing(target_filings)
    blocks_by_filing = _load_filing_blocks(target_filings, allowed_pages)

    ret = CalkRetriever(use_reranker=False)
    ret._ensure_loaded()
    import torch
    from transformers import AutoModel, AutoTokenizer

    pt_tok = AutoTokenizer.from_pretrained(str(ret.model_dir), local_files_only=True)
    pt_mdl = AutoModel.from_pretrained(str(ret.model_dir), local_files_only=True)
    pt_mdl.eval()

    def _encode_batch(texts: list[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        all_vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            enc = pt_tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt")
            with torch.inference_mode():
                out = pt_mdl(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1).numpy().astype(np.float32)
                all_vecs.append(normed)
        return np.vstack(all_vecs)

    strategies = ("fixed", "heading_aware", "hierarchical")
    out_summary: dict[str, Any] = {}

    try:
        for strat in strategies:
            chunks_by_filing: dict[str, list[dict[str, Any]]] = {}
            embs_by_filing: dict[str, np.ndarray] = {}
            total_chunks = 0
            total_chars = 0

            for fid in sorted(target_filings):
                chs = _build_chunks_for_strategy(fid, blocks_by_filing[fid], strat)
                chunks_by_filing[fid] = chs
                total_chunks += len(chs)
                total_chars += sum(len(c["text"]) for c in chs)
                embs_by_filing[fid] = _encode_batch([c["text"][:600] for c in chs])

            rankings: dict[str, list[str]] = {}
            grounded_term_hits: list[float] = []
            for q in ret_queries:
                qid = q["query_id"]
                fid = next(iter(scoped_qrels[qid])).split(":p", 1)[0]
                chs = chunks_by_filing[fid]
                mat = embs_by_filing[fid]
                q_vec = np.asarray(ret._encode_dense(q["question"]), dtype=np.float32)
                dense_scores = mat @ q_vec if len(mat) else np.zeros((0,), dtype=np.float32)
                dense_rank = {i: r for r, i in enumerate(np.argsort(-dense_scores)[:48], start=1)}

                bm25_top = _bm25_rank_chunks(q["question"], chs, top_k=48)
                idx_by_obj = {id(c): idx for idx, c in enumerate(chs)}
                bm25_rank = {idx_by_obj[id(c)]: r for r, (c, _) in enumerate(bm25_top, start=1)}

                rrf_scores: dict[int, float] = {}
                for idx in set(dense_rank) | set(bm25_rank):
                    rrf_scores[idx] = (0.20 / (10 + dense_rank[idx]) if idx in dense_rank else 0.0) + (
                        0.80 / (10 + bm25_rank[idx]) if idx in bm25_rank else 0.0
                    )
                ordered_idx = [i for i, _ in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)]

                seen_pages: set[str] = set()
                ranked_pages: list[str] = []
                top_texts: list[str] = []
                for idx in ordered_idx:
                    dpid = f"{chs[idx]['filing_id']}:p{chs[idx]['page_pdf']}"
                    if dpid not in seen_pages:
                        seen_pages.add(dpid)
                        ranked_pages.append(dpid)
                        if len(top_texts) < 4:
                            top_texts.append(chs[idx]["text"].lower())
                    if len(ranked_pages) >= 10:
                        break
                rankings[qid] = ranked_pages
                # Groundedness proxy: fraction of query key content terms preserved in top-4 retrieved chunks
                q_kw = [t for t in _sparse_terms(q["question"]) if len(t) >= 4 and " " not in t]
                joined = " ".join(top_texts)
                cov = (sum(1 for t in q_kw if t in joined) / len(q_kw)) if q_kw else 1.0
                grounded_term_hits.append(cov)

            metrics = evaluate_retrieval_run(rankings, scoped_qrels)
            avg_ctx = round(total_chars / max(total_chunks, 1), 1)
            out_summary[strat] = {
                "passage_recall_at_5": metrics["recall_at_5"],
                "passage_recall_at_10": metrics["recall_at_10"],
                "ndcg_at_10": metrics["ndcg_at_10"],
                "mrr_at_10": metrics["mrr_at_10"],
                "index_size_chunks": total_chunks,
                "index_size_chars": total_chars,
                "avg_chunk_length_chars": avg_ctx,
                "context_length_top4_chars": round(avg_ctx * 4, 1),
                "query_term_groundedness_proxy": round(float(np.mean(grounded_term_hits)), 4),
            }
    finally:
        ret.close()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    payload = {
        "ablation": "A1_chunking_strategies",
        "split": split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "qrels_sha256": manifest["files"]["qrels.jsonl"]["sha256"],
        "n_filings": len(target_filings),
        "strategies": out_summary,
    }
    (RESULTS_ROOT / f"ablation_a1_{split}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with (RESULTS_ROOT / f"ablation_a1_{split}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "passage_recall_at_5", "passage_recall_at_10", "ndcg_at_10", "mrr_at_10", "index_size_chunks", "avg_chunk_length_chars", "context_length_top4_chars", "query_term_groundedness_proxy"])
        for st, m in out_summary.items():
            w.writerow([st, m["passage_recall_at_5"], m["passage_recall_at_10"], m["ndcg_at_10"], m["mrr_at_10"], m["index_size_chunks"], m["avg_chunk_length_chars"], m["context_length_top4_chars"], m["query_term_groundedness_proxy"]])
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jalankan Ablasi A1 (Fixed vs Heading-Aware vs Hierarchical Chunking).")
    parser.add_argument("--split", default="dev", choices=["train", "dev"])
    args = parser.parse_args()
    out = run_ablation_a1(args.split)
    print(json.dumps(out, indent=2, ensure_ascii=False))
