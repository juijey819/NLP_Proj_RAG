"""Deterministic research-grade evaluation metrics for retrieval, answers, tools, and repeatability."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

VERDICT_LABELS = ("ANSWERABLE", "CONFLICT", "NO_EVIDENCE")

_NUM_UNIT_RE = re.compile(
    r"(?P<sign>[+\-−]?)\s*(?:(?P<ccy>Rp|IDR|USD)\s*)?"
    r"(?P<num>\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
    r"\s*(?P<scale>triliun|t|miliar|m|juta|jt|x)?(?!\w)",
    re.I,
)
_PERCENT_TOKEN_RE = re.compile(r"([+\-−]?\s*\d+(?:[.,]\d+)?)\s*(%|pp)(?!\w)", re.I)
_CITATION_TAG_RE = re.compile(r"\[([A-Z]{4}-\d{4}-Q[1-4])\s+hal\.\s*(\d+)\]")

_CONFLICT_PATTERNS = (
    "dikarantina",
    "held_source_conflict",
    "konflik antar sumber",
    "konflik sumber",
    "selisih antar sumber",
    "konflik arus kas",
)
_ABSTAIN_PATTERNS = (
    "tidak tersedia",
    "belum tersedia",
    "tidak ada data",
    "tidak memiliki data",
    "di luar cakupan",
    "tidak tercakup",
    "tidak ditemukan di",
    "belum rilis",
    "tidak dapat ditentukan",
    "missing_evidence",
)


def parse_id_number_token(raw_num: str, scale: str | None = None) -> float | None:
    """Parse Indonesian or US formatted numeric strings into float with unit normalization."""
    s = raw_num.strip().replace("−", "-").replace(" ", "")
    if not s:
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts[-1]) == 3 and len(parts) > 2:
            s = "".join(parts)
        else:
            s = s.replace(",", ".")
    elif "." in s:
        parts = s.split(".")
        if len(parts[-1]) == 3 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
            s = "".join(parts)
    try:
        val = float(s)
    except ValueError:
        return None

    sc = (scale or "").strip().lower()
    if sc in ("triliun", "t"):
        return val * 1e12
    if sc in ("miliar", "m"):
        return val * 1e9
    if sc in ("juta", "jt"):
        return val * 1e6
    if sc in ("%", "pp"):
        return val / 100.0
    return val


def extract_normalized_numbers(text: str) -> list[dict[str, Any]]:
    """Extract normalized financial quantities from free-form Indonesian prose."""
    results: list[dict[str, Any]] = []
    for m in _PERCENT_TOKEN_RE.finditer(text):
        num = parse_id_number_token(m.group(1), m.group(2))
        if num is not None:
            results.append({"raw": m.group(0), "value": num, "kind": m.group(2).lower()})

    for m in _NUM_UNIT_RE.finditer(text):
        scale = (m.group("scale") or "").lower()
        ccy = (m.group("ccy") or "").upper()
        if not scale and not ccy:
            continue
        # Skip if immediately followed by %/pp (handled by _PERCENT_TOKEN_RE without double-counting).
        tail = text[m.end() : m.end() + 3].lstrip()
        if tail.startswith("%") or tail.lower().startswith("pp"):
            continue
        raw_num = f"{'-' if m.group('sign') in ('-', '−') else ''}{m.group('num')}"
        val = parse_id_number_token(raw_num, scale)
        if val is not None:
            kind = "multiple" if scale == "x" else "currency"
            results.append({"raw": m.group(0), "value": val, "kind": kind, "currency": ccy})
    return results


def numeric_match(
    answer_text: str,
    expected_value: float | None,
    unit: str,
    *,
    rel_tol: float = 0.025,
) -> bool:
    """Check whether answer_text contains expected_value within rounding tolerance."""
    if expected_value is None:
        return False
    extracted = extract_normalized_numbers(answer_text)
    if not extracted:
        return False

    want_kind = "ratio" if unit in ("ratio_pct", "pct_growth") else ("multiple" if unit == "multiple_x" else "currency")
    target = float(expected_value)
    scale_candidates = [target]
    # Also accept percentage written without dividing by 100 when ratio is expressed in text.
    if want_kind == "ratio":
        scale_candidates.append(target * 100.0)

    for item in extracted:
        v = float(item["value"])
        if want_kind == "currency" and item["kind"] == "ratio":
            continue
        if want_kind == "ratio" and item["kind"] == "currency":
            continue
        for t in scale_candidates:
            denom = max(abs(t), 1e-6 if want_kind != "currency" else 1e6)
            if abs(v - t) <= max(rel_tol * denom, 0.002 if want_kind == "ratio" else 0.02):
                return True
    return False


# ---- Retrieval metrics (Recall@k, nDCG@k, MRR@k) ----

def recall_at_k(ranked_ids: Sequence[str], qrels: dict[str, int], k: int) -> float:
    rel_set = {doc_id for doc_id, grade in qrels.items() if grade > 0}
    if not rel_set:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for d in top_k if d in rel_set)
    return hits / len(rel_set)


def mrr_at_k(ranked_ids: Sequence[str], qrels: dict[str, int], k: int) -> float:
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], qrels: dict[str, int], k: int) -> float:
    top_k = ranked_ids[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += ((2 ** rel) - 1) / math.log2(idx + 1)

    ideal_rels = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum(((2 ** rel) - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_retrieval_run(
    per_query_rankings: dict[str, Sequence[str]],
    qrels_by_query: dict[str, dict[str, int]],
) -> dict[str, float]:
    """Compute Recall@5/10, nDCG@10, MRR@10 over queries with non-empty qrels."""
    r5, r10, nd10, mrr10 = [], [], [], []
    for qid, qrels in qrels_by_query.items():
        if not any(g > 0 for g in qrels.values()):
            continue
        # Deduplicate ranking preserving order
        seen: set[str] = set()
        ranked = [d for d in per_query_rankings.get(qid, []) if not (d in seen or seen.add(d))]
        r5.append(recall_at_k(ranked, qrels, 5))
        r10.append(recall_at_k(ranked, qrels, 10))
        nd10.append(ndcg_at_k(ranked, qrels, 10))
        mrr10.append(mrr_at_k(ranked, qrels, 10))

    if not r5:
        return {"recall_at_5": 0.0, "recall_at_10": 0.0, "ndcg_at_10": 0.0, "mrr_at_10": 0.0, "n_retrieval_queries": 0}
    return {
        "recall_at_5": round(float(np.mean(r5)), 4),
        "recall_at_10": round(float(np.mean(r10)), 4),
        "ndcg_at_10": round(float(np.mean(nd10)), 4),
        "mrr_at_10": round(float(np.mean(mrr10)), 4),
        "n_retrieval_queries": len(r5),
    }


# ---- Verdict, Grounding, Citation, Tool metrics ----

def infer_verdict(answer_text: str, *, explicit_verdict: str | None = None) -> str:
    """Classify response behavior into ANSWERABLE, CONFLICT, or NO_EVIDENCE."""
    if explicit_verdict in VERDICT_LABELS:
        return explicit_verdict
    low = answer_text.lower()
    if any(p in low for p in _CONFLICT_PATTERNS):
        return "CONFLICT"
    has_abstain = any(p in low for p in _ABSTAIN_PATTERNS)
    has_nums = bool(extract_normalized_numbers(answer_text))
    if has_abstain and (not has_nums or len(low) < 420):
        return "NO_EVIDENCE"
    return "ANSWERABLE"


def compute_verdict_macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    present_labels = [lbl for lbl in VERDICT_LABELS if lbl in set(y_true) or lbl in set(y_pred)]
    return round(float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)), 4)


def compute_false_refusal_rate(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    ans_indices = [i for i, yt in enumerate(y_true) if yt == "ANSWERABLE"]
    if not ans_indices:
        return 0.0
    refused = sum(1 for i in ans_indices if y_pred[i] == "NO_EVIDENCE")
    return round(refused / len(ans_indices), 4)


def evaluate_citations(
    answer_text: str,
    allowed_doc_pages: set[str],
    qrels: dict[str, int] | None = None,
) -> dict[str, float]:
    """Check citation precision against retrieved context / verified qrels."""
    cited = [f"{m.group(1)}:p{int(m.group(2))}" for m in _CITATION_TAG_RE.finditer(answer_text)]
    if not cited:
        rel_set = {k for k, v in (qrels or {}).items() if v > 0}
        return {"citation_count": 0, "citation_precision": 1.0 if not rel_set else 0.0, "evidence_recall_in_answer": 0.0}
    valid_pool = set(allowed_doc_pages)
    if qrels:
        valid_pool |= {k for k, v in qrels.items() if v > 0}
    valid = sum(1 for c in cited if c in valid_pool)
    prec = valid / len(cited)
    rel_set = {k for k, v in (qrels or {}).items() if v > 0}
    rec = (len(set(cited) & rel_set) / len(rel_set)) if rel_set else (1.0 if valid > 0 else 0.0)
    return {
        "citation_count": len(cited),
        "citation_precision": round(prec, 4),
        "evidence_recall_in_answer": round(rec, 4),
    }


def compute_unsupported_claim_rate(answer_text: str, evidence_text: str) -> float:
    """Measure fraction of numeric/percent claims in answer not backed by evidence_text."""
    ans_nums = extract_normalized_numbers(answer_text)
    if not ans_nums:
        return 0.0
    if not evidence_text.strip():
        return 1.0
    ev_nums = extract_normalized_numbers(evidence_text)
    if not ev_nums:
        return 1.0

    unsupported = 0
    for a in ans_nums:
        av = float(a["value"])
        matched = False
        for e in ev_nums:
            ev = float(e["value"])
            if abs(av - ev) <= max(0.025 * max(abs(ev), 1.0), 0.002):
                matched = True
                break
            # Match percentage scalar vs raw fraction (e.g. 22.24% vs 0.2224)
            if a["kind"] == "ratio" and abs(av - ev / 100.0) <= 0.002:
                matched = True
                break
        if not matched:
            unsupported += 1
    return round(unsupported / len(ans_nums), 4)


def aggregate_run_results(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-query evaluation records overall and by slice (`easy`, `multi-hop`, `conflict`, `no-evidence`, `ood`)."""
    if not records:
        return {"overall": {}, "by_slice": {}, "ood": {}}

    def _summarize(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        yt = [r["gold_verdict"] for r in subset]
        yp = [r["pred_verdict"] for r in subset]
        correct_vals = [1.0 if r.get("correct") else 0.0 for r in subset]
        num_items = [float(r["numeric_accuracy"]) for r in subset if r.get("numeric_accuracy") is not None]
        unsup = [float(r.get("unsupported_claims_rate", 0.0)) for r in subset]
        cit_p = [float(r["citation_precision"]) for r in subset if r.get("citation_precision") is not None]
        tool_c = [float(r["tool_correctness"]) for r in subset if r.get("tool_correctness") is not None]
        unsafe = [1.0 if r.get("unsafe_call") else 0.0 for r in subset]
        lat = [float(r.get("latency_s", 0.0)) for r in subset]
        tok = [int(r.get("total_tokens", 0)) for r in subset]
        return {
            "n": len(subset),
            "answer_correctness": round(float(np.mean(correct_vals)), 4),
            "numeric_accuracy": round(float(np.mean(num_items)), 4) if num_items else None,
            "verdict_macro_f1": compute_verdict_macro_f1(yt, yp),
            "false_refusal_rate": compute_false_refusal_rate(yt, yp),
            "unsupported_claims_rate": round(float(np.mean(unsup)), 4),
            "groundedness": round(1.0 - float(np.mean(unsup)), 4),
            "citation_precision": round(float(np.mean(cit_p)), 4) if cit_p else None,
            "tool_correctness": round(float(np.mean(tool_c)), 4) if tool_c else None,
            "unsafe_call_rate": round(float(np.mean(unsafe)), 4),
            "mean_latency_s": round(float(np.mean(lat)), 3),
            "p95_latency_s": round(float(np.percentile(lat, 95)), 3),
            "mean_tokens": round(float(np.mean(tok)), 1),
            "total_tokens": int(sum(tok)),
        }

    by_slice: dict[str, Any] = {}
    for sl in ("easy", "multi-hop", "conflict", "no-evidence"):
        sub = [r for r in records if r.get("slice") == sl]
        if sub:
            by_slice[sl] = _summarize(sub)

    ood_sub = [r for r in records if r.get("is_ood")]
    return {
        "overall": _summarize(records),
        "by_slice": by_slice,
        "ood": _summarize(ood_sub) if ood_sub else {},
    }


def summarize_repeatability(run_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean, std, and variance across >=3 independent evaluation runs."""
    if not run_summaries:
        return {"n_runs": 0, "metrics": {}}
    metric_keys = (
        "answer_correctness",
        "verdict_macro_f1",
        "groundedness",
        "unsupported_claims_rate",
        "false_refusal_rate",
        "citation_precision",
        "mean_latency_s",
        "p95_latency_s",
    )
    out: dict[str, Any] = {}
    for key in metric_keys:
        vals = [float(s[key]) for s in run_summaries if s.get(key) is not None]
        if vals:
            arr = np.asarray(vals, dtype=float)
            out[key] = {
                "mean": round(float(np.mean(arr)), 4),
                "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
                "variance": round(float(np.var(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
                "values": vals,
            }
    return {"n_runs": len(run_summaries), "metrics": out}


def compute_human_agreement(csv_path: Path | str) -> dict[str, Any]:
    """Compute percent agreement, Cohen's kappa, and disagreement log from human_review CSV."""
    p = Path(csv_path)
    a1: list[str] = []
    a2: list[str] = []
    disagreements: list[dict[str, str]] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v1 = (row.get("annotator_1_verdict") or "").strip().upper()
            v2 = (row.get("annotator_2_verdict") or "").strip().upper()
            if not v1 or not v2:
                continue
            a1.append(v1)
            a2.append(v2)
            if v1 != v2:
                disagreements.append({
                    "query_id": str(row.get("query_id") or ""),
                    "annotator_1_verdict": v1,
                    "annotator_2_verdict": v2,
                    "adjudicated_verdict": str(row.get("adjudicated_verdict") or "").strip().upper(),
                    "resolution_notes": str(row.get("resolution_notes") or "").strip(),
                })
    if not a1:
        return {"n_annotated": 0, "percent_agreement": 0.0, "cohen_kappa": 0.0, "disagreements": []}
    agree = sum(1 for x, y in zip(a1, a2) if x == y) / len(a1)
    kappa = 1.0 if all(x == a1[0] for x in a1) and a1 == a2 else float(cohen_kappa_score(a1, a2))
    return {
        "n_annotated": len(a1),
        "percent_agreement": round(agree, 4),
        "cohen_kappa": round(kappa, 4),
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
    }
