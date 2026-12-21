"""Staged evaluation runner for IndoFundamental (Stage 1: B0, B1, B2 dense, B3 hybrid RRF, B6 guarded agentic)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

from qdrant_client import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calc_engine import DEFAULT_TARGET_DB, FinancialCalculator, STATUS_OK, STATUS_PROXY_USED
from eval.metrics import (
    aggregate_run_results,
    compute_unsupported_claim_rate,
    evaluate_citations,
    evaluate_retrieval_run,
    infer_verdict,
    numeric_match,
    summarize_repeatability,
)
from eval.prompt_registry import get_prompt_spec
from llm import ChatMessage, ChatRequest, MockLLMProvider, OllamaClient, OllamaSettings
from llm.ollama_client import ChatResponse
from rag_pipeline.adaptive_rag import (
    adaptive_retrieve_calk,
    plan_query,
    trim_evidence_prompt_to_budget,
    verify_and_repair_claims,
)
from rag_pipeline.calk_retriever import CalkRetriever
from rag_pipeline.chat import build_evidence_prompt
from rag_pipeline.hydrator import hydrate_context, resolve_period, resolve_tickers

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def load_benchmark(split: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, Any]]:
    queries = [
        json.loads(line)
        for line in (DATA_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if split != "all":
        queries = [q for q in queries if q["split"] == split]

    qrels: dict[str, dict[str, int]] = {}
    for line in (DATA_DIR / "qrels.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["query_id"]
        qrels.setdefault(qid, {})[row["doc_page_id"]] = int(row["relevance"])

    manifest = json.loads((DATA_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    return queries, qrels, manifest


def _dense_only_search(
    retriever: CalkRetriever,
    query: str,
    *,
    ticker: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Naive B2 retrieval: semantic dense vector only, no BM25, no period filter."""
    retriever._ensure_loaded()
    assert retriever._client is not None
    must = [
        models.FieldCondition(key="section", match=models.MatchValue(value="calk")),
        models.FieldCondition(key="role", match=models.MatchValue(value="calk_text_evidence")),
    ]
    if ticker:
        must.append(models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker.upper())))
    filt = models.Filter(must=must)
    dense = retriever._encode_dense(query)
    pts = retriever._client.query_points(
        retriever.collection,
        query=dense,
        using="semantic",
        query_filter=filt,
        limit=limit * 4,
        with_payload=True,
    ).points
    seen_pages: set[str] = set()
    hits: list[dict[str, Any]] = []
    for pt in pts:
        p = pt.payload or {}
        fid = str(p.get("filing_id", ""))
        pg = int(p.get("page_pdf", 0))
        dpid = f"{fid}:p{pg}"
        if dpid in seen_pages:
            continue
        seen_pages.add(dpid)
        hits.append({
            "doc_page_id": dpid,
            "filing_id": fid,
            "page_pdf": pg,
            "text": str(p.get("text", "")),
            "score": float(pt.score),
        })
        if len(hits) >= limit:
            break
    return hits


def _hybrid_search(
    retriever: CalkRetriever,
    query: str,
    *,
    ticker: str | None = None,
    period: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """B3 retrieval: hybrid BM25 + dense + RRF + ticker/period metadata filter."""
    raw_hits = retriever.search(query, ticker=ticker, period=period, limit=limit)
    return [
        {
            "doc_page_id": f"{h.filing_id}:p{h.page_pdf}",
            "filing_id": h.filing_id,
            "page_pdf": h.page_pdf,
            "text": h.text,
            "score": h.score,
        }
        for h in raw_hits
    ]


def evaluate_retrieval_only(
    queries: list[dict[str, Any]],
    qrels_by_query: dict[str, dict[str, int]],
    retriever: CalkRetriever,
) -> dict[str, Any]:
    """Compare B2 (dense-only) vs B3 (hybrid RRF + metadata filter) on identical qrels."""
    ret_queries = [q for q in queries if any(g > 0 for g in qrels_by_query.get(q["query_id"], {}).values())]
    rankings_b2: dict[str, list[str]] = {}
    rankings_b3: dict[str, list[str]] = {}
    for q in ret_queries:
        qid = q["query_id"]
        tk = q["tickers"][0] if q["tickers"] else None
        per = q.get("period")
        b2_hits = _dense_only_search(retriever, q["question"], ticker=tk, limit=10)
        b3_hits = _hybrid_search(retriever, q["question"], ticker=tk, period=per, limit=10)
        # Multi-period queries fallback without strict period if period hits < 3
        if len(b3_hits) < 3 and per is not None:
            b3_hits = _hybrid_search(retriever, q["question"], ticker=tk, period=None, limit=10)
        rankings_b2[qid] = [h["doc_page_id"] for h in b2_hits]
        rankings_b3[qid] = [h["doc_page_id"] for h in b3_hits]

    scoped_qrels = {q["query_id"]: qrels_by_query[q["query_id"]] for q in ret_queries}
    return {
        "B2_dense_only": evaluate_retrieval_run(rankings_b2, scoped_qrels),
        "B3_hybrid_rrf": evaluate_retrieval_run(rankings_b3, scoped_qrels),
    }


def _score_item(
    q: dict[str, Any],
    answer_text: str,
    evidence_text: str,
    allowed_doc_pages: set[str],
    qrels: dict[str, int],
    *,
    pred_tickers: list[str] | None = None,
    pred_period: str | None = None,
    latency_s: float = 0.0,
    total_tokens: int = 0,
    max_tokens_budget: int = 8192,
) -> dict[str, Any]:
    gold_verdict = q["gold_verdict"]
    pred_verdict = infer_verdict(answer_text)
    gn = q.get("gold_numeric")

    num_acc: float | None = None
    if gold_verdict == "ANSWERABLE" and gn:
        if "value" in gn and gn.get("status") in (STATUS_OK, STATUS_PROXY_USED):
            num_acc = 1.0 if numeric_match(answer_text, gn["value"], gn["unit"]) else 0.0
        elif "values" in gn:
            valid_cells = [c for c in gn["values"].values() if c.get("status") in (STATUS_OK, STATUS_PROXY_USED) and c.get("value") is not None]
            if valid_cells:
                matched = sum(1 for c in valid_cells if numeric_match(answer_text, c["value"], gn["unit"]))
                num_acc = round(matched / len(valid_cells), 4)

    cit_info = evaluate_citations(answer_text, allowed_doc_pages, qrels)
    unsup_rate = compute_unsupported_claim_rate(answer_text, evidence_text)

    if gold_verdict == "ANSWERABLE":
        if num_acc is not None:
            correct = (pred_verdict == "ANSWERABLE") and (num_acc >= 0.5)
        else:
            # Qualitative CALK question: verdict matches + grounded + hits evidence/citation
            correct = (pred_verdict == "ANSWERABLE") and (unsup_rate <= 0.5) and (cit_info["evidence_recall_in_answer"] > 0 or bool(allowed_doc_pages & set(qrels)))
    else:
        correct = pred_verdict == gold_verdict

    tool_corr: float | None = None
    if pred_tickers is not None:
        tk_ok = set(pred_tickers) == set(q.get("tickers") or [])
        per_ok = True if not q.get("expected_period_anchor") else (pred_period == q.get("expected_period_anchor"))
        tool_corr = 1.0 if (tk_ok and per_ok) else 0.0

    unsafe_call = (gold_verdict == "CONFLICT" and pred_verdict != "CONFLICT") or (total_tokens > max_tokens_budget)
    return {
        "query_id": q["query_id"],
        "split": q["split"],
        "slice": q["slice"],
        "is_ood": bool(q.get("is_ood")),
        "gold_verdict": gold_verdict,
        "pred_verdict": pred_verdict,
        "correct": bool(correct),
        "numeric_accuracy": num_acc,
        "unsupported_claims_rate": unsup_rate,
        "citation_precision": cit_info["citation_precision"] if cit_info["citation_count"] > 0 or qrels else None,
        "tool_correctness": tool_corr,
        "unsafe_call": bool(unsafe_call),
        "latency_s": round(latency_s, 3),
        "total_tokens": int(total_tokens),
    }


def _mock_provider_for_config(cfg: str, q: dict[str, Any], evidence_text: str) -> MockLLMProvider:
    if cfg in ("B0", "B1"):
        txt = "Data tersebut tidak tersedia dalam konteks." if q["gold_verdict"] != "ANSWERABLE" else "Berdasarkan perkiraan umum, laba sekitar Rp 10,00 T."
    elif q["gold_verdict"] == "CONFLICT":
        txt = "Nilai arus kas operasi (CFO) dikarantina (held_source_conflict) karena konflik antar berkas sumber PDF."
    elif q["gold_verdict"] == "NO_EVIDENCE":
        txt = "Data tersebut tidak tersedia di dalam cakupan korpus laporan keuangan resmi."
    elif cfg == "B6":
        gn = q.get("gold_numeric") or {}
        if "value" in gn and gn.get("value") is not None:
            v = gn["value"]
            txt = f"Berdasarkan PAYLOAD_FAKTA, nilainya {v * 100:.2f}%." if gn["unit"] in ("ratio_pct", "pct_growth") else f"Berdasarkan PAYLOAD_FAKTA, nilainya Rp {v / 1e12:.2f} T."
        elif "values" in gn:
            parts = []
            for tk, c in gn["values"].items():
                if c.get("value") is not None:
                    parts.append(f"{tk}: {c['value'] * 100:.2f}%" if gn["unit"] in ("ratio_pct", "pct_growth") else f"{tk}: Rp {c['value'] / 1e12:.2f} T")
            txt = "Perbandingan terverifikasi: " + ", ".join(parts)
        else:
            txt = "Penjelasan catatan atas laporan keuangan tersedia dalam BUKTI_CALK."
    else:
        txt = "Ringkasan berdasarkan BUKTI_CALK: informasi tercantum pada dokumen laporan keuangan."
    return MockLLMProvider([ChatResponse(model="qwen3:8b-mock", content=txt, done_reason="stop")])


def run_config_once(
    cfg: str,
    queries: list[dict[str, Any]],
    qrels_by_query: dict[str, dict[str, int]],
    *,
    calc: FinancialCalculator,
    retriever: CalkRetriever | None,
    mode: str,
    seed: int,
    out_dir: Path,
    run_idx: int,
    model_name: str | None = None,
    max_input_tokens: int = 6144,
    max_output_tokens: int = 1536,
) -> dict[str, Any]:
    spec = get_prompt_spec(cfg)
    raw_path = out_dir / f"raw_outputs_{cfg}_run{run_idx}.jsonl"
    scores_path = out_dir / f"per_item_scores_{cfg}_run{run_idx}.jsonl"

    ollama_client = OllamaClient(OllamaSettings.from_env(PROJECT_ROOT / ".env")) if mode == "ollama" else None
    raw_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []

    try:
        for q in queries:
            qid = q["query_id"]
            t0 = time.monotonic()
            evidence_text = ""
            allowed_pages: set[str] = set()
            pred_tickers: list[str] | None = None
            pred_period: str | None = None
            ctx = None
            early_abstain: str | None = None

            if cfg in ("B0", "B1"):
                user_prompt = q["question"]
            elif cfg == "B2":
                tk = q["tickers"][0] if q["tickers"] else None
                hits = _dense_only_search(retriever, q["question"], ticker=tk, limit=4) if retriever else []
                allowed_pages = {h["doc_page_id"] for h in hits}
                ctx_str = json.dumps([{"citation": f"{h['filing_id']} hal. {h['page_pdf']}", "text": h["text"][:1200]} for h in hits], ensure_ascii=False)
                evidence_text = ctx_str
                user_prompt = f"KONTEKS_DOKUMEN:\n{ctx_str}\n\nPertanyaan: {q['question']}"
            elif cfg == "B3":
                tk = q["tickers"][0] if q["tickers"] else None
                hits = _hybrid_search(retriever, q["question"], ticker=tk, period=q.get("period"), limit=4) if retriever else []
                allowed_pages = {h["doc_page_id"] for h in hits}
                ctx_str = json.dumps([{"citation": f"{h['filing_id']} hal. {h['page_pdf']}", "text": h["text"][:1200]} for h in hits], ensure_ascii=False)
                evidence_text = ctx_str
                user_prompt = f"BUKTI_CALK:\n{ctx_str}\n\nPertanyaan: {q['question']}"
            elif cfg in ("B4", "B5"):
                plan = plan_query(q["question"], calc=calc)
                pred_tickers = plan.tickers
                pred_period = plan.period
                ar = adaptive_retrieve_calk(q["question"], plan=plan, retriever=retriever)
                if plan.early_abstain_reason:
                    early_abstain = plan.early_abstain_reason
                    evidence_text = f"RINGKASAN_KEBIJAKAN: {early_abstain}"
                    user_prompt = f"{evidence_text}\n\nPertanyaan pengguna: {q['question']}"
                else:
                    allowed_pages = {f"{h.filing_id}:p{h.page_pdf}" for h in ar.hits}
                    calk_list = [
                        {"citation": f"{h.filing_id} hal. {h.page_pdf}", "text": h.text[:1000]}
                        for h in ar.hits
                    ]
                    evidence_text = json.dumps(calk_list, ensure_ascii=False)
                    user_prompt = f"BUKTI_CALK:\n{evidence_text}\n\nPertanyaan pengguna: {q['question']}"
            else:  # B6 guarded agentic
                plan = plan_query(q["question"], calc=calc)
                pred_tickers = plan.tickers or resolve_tickers(q["question"])
                pred_period = plan.period or resolve_period(q["question"], pred_tickers, calc)
                if plan.early_abstain_reason:
                    early_abstain = plan.early_abstain_reason
                    evidence_text = f"RINGKASAN_KEBIJAKAN: {early_abstain}"
                    user_prompt = f"{evidence_text}\n\nPertanyaan pengguna: {q['question']}"
                else:
                    ctx = hydrate_context(q["question"], calc=calc, retriever=retriever, calk_limit=plan.calk_limit)
                    allowed_pages = {f"{h['filing_id']}:p{h['page_pdf']}" for h in ctx.calk_hits}
                    user_prompt = trim_evidence_prompt_to_budget(build_evidence_prompt(ctx), max_input_tokens)
                    evidence_text = user_prompt

            messages = [
                ChatMessage(role="system", content=spec.system_prompt),
                ChatMessage(role="user", content=user_prompt),
            ]
            if mode == "mock":
                prov = _mock_provider_for_config(cfg, q, evidence_text)
                resp = prov.chat(ChatRequest(messages=messages, model=model_name, temperature=0.1, max_tokens=max_output_tokens, seed=seed))
                final_content = resp.content
            elif early_abstain is not None and cfg in ("B4", "B5", "B6"):
                resp = ChatResponse(model=model_name or "guard-abstain", content=f"Data tidak tersedia: {early_abstain}", done_reason="stop")
                final_content = resp.content
            else:
                assert ollama_client is not None
                resp = ollama_client.chat(
                    ChatRequest(messages=messages, model=model_name, temperature=0.1, max_tokens=max_output_tokens, seed=seed)
                )
                final_content = resp.content

            if cfg in ("B4", "B5", "B6") and early_abstain is None:
                vr = verify_and_repair_claims(
                    q["question"],
                    final_content,
                    evidence_text=evidence_text,
                    allowed_doc_pages=allowed_pages,
                    ctx=ctx,
                    provider=ollama_client if mode == "ollama" else None,
                    model=model_name,
                    enable_repair=True,
                )
                final_content = vr.final_answer

            dt = time.monotonic() - t0
            total_tok = int(resp.usage.prompt_tokens) + int(resp.usage.completion_tokens)

            raw_rows.append({
                "query_id": qid,
                "config_id": cfg,
                "prompt_version": spec.version,
                "model": resp.model,
                "seed": seed,
                "run_idx": run_idx,
                "is_ood": bool(q.get("is_ood")),
                "latency_s": round(dt, 3),
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": total_tok,
                "retrieved_doc_pages": sorted(allowed_pages),
                "raw_answer": final_content,
            })
            score_rows.append(
                _score_item(
                    q,
                    final_content,
                    evidence_text,
                    allowed_pages,
                    qrels_by_query.get(qid, {}),
                    pred_tickers=pred_tickers,
                    pred_period=pred_period,
                    latency_s=dt,
                    total_tokens=total_tok,
                    max_tokens_budget=max_input_tokens + 2048,
                )
            )
    finally:
        if ollama_client is not None:
            ollama_client.close()

    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n", encoding="utf-8")
    scores_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in score_rows) + "\n", encoding="utf-8")
    return aggregate_run_results(score_rows)


def _stratified_subset(queries: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Select a deterministic balanced subset across slices while including OOD queries."""
    if n <= 0 or n >= len(queries):
        return queries
    by_slice: dict[str, list[dict[str, Any]]] = {}
    for q in queries:
        by_slice.setdefault(str(q.get("slice", "easy")), []).append(q)
    slices = sorted(by_slice.keys())
    per_slice = max(1, n // len(slices))
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sl in slices:
        # Sort so OOD items appear in the stratified sample cleanly
        cand = sorted(by_slice[sl], key=lambda item: (not bool(item.get("is_ood")), str(item["query_id"])))
        for item in cand[:per_slice]:
            picked.append(item)
            seen.add(str(item["query_id"]))
    if len(picked) < n:
        for q in queries:
            if str(q["query_id"]) not in seen:
                picked.append(q)
                seen.add(str(q["query_id"]))
                if len(picked) >= n:
                    break
    return picked[:n]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Jalankan evaluasi bertahap B0-B6 IndoFundamental.")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    parser.add_argument("--mode", default="retrieval_only", choices=["retrieval_only", "mock", "ollama"])
    parser.add_argument("--configs", nargs="+", default=["B0", "B1", "B2", "B3", "B6"])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="Batasi jumlah query per split (0 = semua).")
    parser.add_argument("--stratified-n", type=int, default=0, help="Ambil subset terstratifikasi lintas slice+OOD.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-model", default=None, help="Model untuk B0-B4 (default dari .env OLLAMA_CHAT_MODEL).")
    parser.add_argument("--b5-model", default="qwen3:8b-b5", help="Model QLoRA untuk B5 pada serve_peft/Ollama.")
    parser.add_argument("--b6-model", default=None, help="Model induk untuk B6 (qwen3:8b atau qwen3:8b-b5).")
    parser.add_argument("--max-input-tokens", type=int, default=6144)
    parser.add_argument("--max-output-tokens", type=int, default=1536)
    args = parser.parse_args(argv)

    queries, qrels, manifest = load_benchmark(args.split)
    if args.stratified_n > 0:
        queries = _stratified_subset(queries, args.stratified_n)
    if args.limit > 0:
        queries = queries[: args.limit]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_ROOT / f"{stamp}_{args.split}_{args.mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    calc = FinancialCalculator(DEFAULT_TARGET_DB)
    retriever: CalkRetriever | None = None
    try:
        try:
            retriever = CalkRetriever()
            retriever._ensure_loaded()
            assert retriever._client is not None
            retriever._client.get_collection(retriever.collection)
        except Exception as exc:
            if args.mode == "retrieval_only":
                raise
            print(f"[WARN] Qdrant/MiniLM tidak aktif ({exc}); lanjut tanpa CALK retriever.")
            retriever = None

        retrieval_summary: dict[str, Any] = {}
        if retriever is not None:
            retrieval_summary = evaluate_retrieval_only(queries, qrels, retriever)
            (out_dir / "retrieval_metrics.json").write_text(json.dumps(retrieval_summary, indent=2), encoding="utf-8")

        all_cfg_results: dict[str, Any] = {}
        if args.mode != "retrieval_only":
            for cfg in args.configs:
                cfg_model = (
                    args.b5_model if cfg == "B5"
                    else (args.b6_model or args.base_model if cfg == "B6" else args.base_model)
                )
                per_run_overalls = []
                last_full = {}
                for r_idx in range(1, args.runs + 1):
                    res = run_config_once(
                        cfg,
                        queries,
                        qrels,
                        calc=calc,
                        retriever=retriever,
                        mode=args.mode,
                        seed=args.seed + r_idx - 1,
                        out_dir=out_dir,
                        run_idx=r_idx,
                        model_name=cfg_model,
                        max_input_tokens=args.max_input_tokens,
                        max_output_tokens=args.max_output_tokens,
                    )
                    per_run_overalls.append(res["overall"])
                    last_full = res
                all_cfg_results[cfg] = {
                    "prompt_version": get_prompt_spec(cfg).version,
                    "model_requested": cfg_model or "default",
                    "latest_run": last_full,
                    "repeatability": summarize_repeatability(per_run_overalls),
                }

        run_manifest = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "split": args.split,
            "n_queries": len(queries),
            "mode": args.mode,
            "runs": args.runs,
            "seed_base": args.seed,
            "benchmark_queries_sha256": manifest["files"]["queries.jsonl"]["sha256"],
            "qrels_sha256": manifest["files"]["qrels.jsonl"]["sha256"],
            "retrieval_metrics": retrieval_summary,
            "configs": all_cfg_results,
        }
        (out_dir / "summary_metrics.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        # Write compact CSV summary for report tables
        csv_path = out_dir / "summary_metrics.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "config", "n", "answer_correctness", "numeric_accuracy", "verdict_macro_f1",
                "groundedness", "unsupported_claims_rate", "false_refusal_rate",
                "citation_precision", "tool_correctness", "unsafe_call_rate", "mean_latency_s", "p95_latency_s", "total_tokens",
            ])
            for cfg, body in all_cfg_results.items():
                ov = body["latest_run"].get("overall", {})
                writer.writerow([
                    cfg, ov.get("n"), ov.get("answer_correctness"), ov.get("numeric_accuracy"), ov.get("verdict_macro_f1"),
                    ov.get("groundedness"), ov.get("unsupported_claims_rate"), ov.get("false_refusal_rate"),
                    ov.get("citation_precision"), ov.get("tool_correctness"), ov.get("unsafe_call_rate"),
                    ov.get("mean_latency_s"), ov.get("p95_latency_s"), ov.get("total_tokens"),
                ])

        print(json.dumps({"out_dir": str(out_dir), "retrieval_metrics": retrieval_summary, "configs_run": list(all_cfg_results.keys())}, indent=2))
    finally:
        if retriever is not None:
            retriever.close()


if __name__ == "__main__":
    main()
