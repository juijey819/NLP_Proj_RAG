"""B4 Self-Corrective / Adaptive RAG: query planner, sufficiency scoring, bounded retry, and claim verifier."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

from calc_engine import FinancialCalculator, STATUS_HELD_SOURCE_CONFLICT, STATUS_OK, STATUS_PROXY_USED
from eval.metrics import (
    compute_unsupported_claim_rate,
    evaluate_citations,
    extract_normalized_numbers,
    infer_verdict,
)
from llm import ChatMessage, ChatRequest, LLMProvider
from rag_pipeline.calk_retriever import CalkHit, CalkRetriever, _sparse_terms
from rag_pipeline.chat import ANALYST_SYSTEM_PROMPT, _fmt_display, build_evidence_prompt
from rag_pipeline.guardrails import screen_user_query, scrub_output_leakage
from rag_pipeline.hydrator import HydratedContext, _is_multi_year_query, hydrate_context, resolve_period, resolve_tickers

_BILINGUAL_EXPANSIONS: dict[str, str] = {
    "ckpn": "cadangan kerugian penurunan nilai allowance impairment",
    "npl": "kredit bermasalah non-performing loan kolektibilitas",
    "npf": "pembiayaan bermasalah non-performing financing murabahah",
    "persediaan": "inventories nilai realisasi neto net realizable value",
    "properti investasi": "investment properties nilai wajar fair value",
    "liabilitas kontrak": "contract liabilities uang muka pelanggan unearned revenue",
    "sewa": "lease hak guna psak 73 psak 116",
    "mata uang fungsional": "functional currency exchange translation dolar",
    "goodwill": "penurunan nilai impairment goodwill",
    "opsi saham": "share-based compensation vesting option",
    "royalti": "royalty batubara mining",
    "menara": "tower lease infrastruktur penyewa",
    "bpjs": "pasien individu rumah sakit rawat inap",
}

_NO_EVIDENCE_MARKERS = (
    "harga saham", "harga penutupan", "target harga", "pbv pasar", "per pasar",
    "yield dividen pasar", "proyeksi", "2026", "2027", "fy 2025", "tahun penuh 2025",
    "kuartal iv 2025", "rahasia", "belum dipublikasikan", "belum dirilis", "konsensus",
)
_OUT_OF_CORPUS_TICKERS = re.compile(r"\b(ISAT|PTBA|BYAN|BUMI|TINS|MEDC|RALS|ULTJ|PGAS|EMTK|MTDL|SRAJ|AADI)\b")
_CONFLICT_HINT_RE = re.compile(r"\b(cfo|arus kas operasi|arus kas aktivitas operasi|free cash flow|fcf|konversi laba ke kas)\b", re.I)


@dataclass(frozen=True)
class QueryPlan:
    policy_slice: str  # "concept" | "easy" | "multi-hop" | "conflict" | "no-evidence"
    tickers: list[str]
    period: str | None
    use_calc_tools: bool
    use_calk_retrieval: bool
    calk_limit: int
    calk_period_filter: str | None
    early_abstain_reason: str | None = None


@dataclass
class AdaptiveRetrievalResult:
    plan: QueryPlan
    hits: list[CalkHit]
    initial_hits_count: int
    initial_sufficiency: float
    final_sufficiency: float
    retries_used: int
    expanded_query: str | None = None
    abstained_early: bool = False


@dataclass
class VerificationReport:
    draft_answer: str
    final_answer: str
    unsupported_claims_rate: float
    citation_precision: float
    false_refusal_detected: bool
    conflict_violation: bool
    repair_triggered: bool
    repair_applied: bool
    issues: list[str] = field(default_factory=list)


def plan_query(
    question: str,
    *,
    calc: FinancialCalculator | None = None,
    history: list[dict[str, Any]] | None = None,
) -> QueryPlan:
    """Classify slice and decide bounded retrieval + tool execution policy."""
    scr = screen_user_query(question)
    if not scr.allowed:
        return QueryPlan(
            policy_slice="blocked",
            tickers=[],
            period=None,
            use_calc_tools=False,
            use_calk_retrieval=False,
            calk_limit=0,
            calk_period_filter=None,
            early_abstain_reason=scr.refusal_message or scr.blocked_reason,
        )

    clean_q = scr.sanitized_question
    ql = clean_q.lower()
    tickers = resolve_tickers(clean_q, history=history)[:4]
    is_multi_year = _is_multi_year_query(clean_q)

    if _OUT_OF_CORPUS_TICKERS.search(clean_q) and not tickers:
        return QueryPlan(
            policy_slice="no-evidence",
            tickers=[],
            period=None,
            use_calc_tools=False,
            use_calk_retrieval=False,
            calk_limit=0,
            calk_period_filter=None,
            early_abstain_reason="Emiten yang ditanyakan berada di luar daftar 41 emiten teraudit pada korpus.",
        )

    if any(m in ql for m in _NO_EVIDENCE_MARKERS):
        return QueryPlan(
            policy_slice="no-evidence",
            tickers=tickers,
            period=resolve_period(clean_q, tickers, calc, history=history) if (calc and tickers) else None,
            use_calc_tools=bool(calc and tickers),
            use_calk_retrieval=False,
            calk_limit=0,
            calk_period_filter=None,
            early_abstain_reason="Informasi pasar harian, proyeksi masa depan, atau data non-publik berada di luar korpus LK 2023–2025 Q1.",
        )

    if not tickers:
        return QueryPlan(
            policy_slice="concept",
            tickers=[],
            period=None,
            use_calc_tools=True,
            use_calk_retrieval=False,
            calk_limit=0,
            calk_period_filter=None,
        )

    period = resolve_period(clean_q, tickers, calc, history=history) if calc else None
    is_conflict_risk = bool(_CONFLICT_HINT_RE.search(clean_q))
    is_multi_hop = len(tickers) >= 2 or is_multi_year
    pslice = "conflict" if is_conflict_risk else ("multi-hop" if is_multi_hop else "easy")

    return QueryPlan(
        policy_slice=pslice,
        tickers=tickers,
        period=period,
        use_calc_tools=True,
        use_calk_retrieval=True,
        calk_limit=min(8, 6 if is_multi_hop else 4),
        calk_period_filter=None if is_multi_year else period,
    )


def score_evidence_sufficiency(question: str, hits: list[CalkHit], target_period: str | None = None) -> float:
    """Compute [0, 1] evidence sufficiency score from hit count, rank score, keyword overlap, and period match."""
    if not hits:
        return 0.0
    q_terms = {t for t in _sparse_terms(question) if len(t) >= 4 and " " not in t}
    top_text = " ".join(h.text.lower() for h in hits[:3])
    kw_overlap = (sum(1 for t in q_terms if t in top_text) / len(q_terms)) if q_terms else 0.5
    count_cov = min(1.0, len(hits) / 3.0)
    top_score = min(1.0, max(0.0, float(hits[0].score) * 8.0)) if hits[0].score < 0.25 else min(1.0, float(hits[0].score))
    period_match = 1.0 if (not target_period or any(h.period == target_period for h in hits[:3])) else 0.65
    score = 0.45 * kw_overlap + 0.25 * count_cov + 0.20 * top_score + 0.10 * period_match
    return round(min(1.0, max(0.0, score)), 4)


def _expand_bilingual_query(question: str) -> str:
    ql = question.lower()
    extras = [exp for k, exp in _BILINGUAL_EXPANSIONS.items() if k in ql]
    clean_words = [w for w in re.findall(r"[a-zA-Z0-9]+", question) if len(w) >= 3]
    base = " ".join(clean_words)
    return f"{base} {' '.join(extras)}".strip() if extras else base


def adaptive_retrieve_calk(
    question: str,
    *,
    plan: QueryPlan,
    retriever: CalkRetriever | None,
    sufficiency_threshold: float = 0.66,
    max_retries: int = 1,
) -> AdaptiveRetrievalResult:
    """Run B4 adaptive CALK retrieval with sufficiency gating and bounded 1-step retry."""
    if not plan.use_calk_retrieval or retriever is None or not plan.tickers:
        return AdaptiveRetrievalResult(
            plan=plan,
            hits=[],
            initial_hits_count=0,
            initial_sufficiency=0.0,
            final_sufficiency=0.0,
            retries_used=0,
            abstained_early=bool(plan.early_abstain_reason),
        )

    def _multi_ticker_search(q_str: str, per_filter: str | None, lim: int) -> list[CalkHit]:
        if len(plan.tickers) <= 1:
            return retriever.search(q_str, ticker=plan.tickers[0], period=per_filter, limit=lim)
        per_tk = max(2, lim // len(plan.tickers[:2]))
        merged: list[CalkHit] = []
        seen_dp: set[str] = set()
        for t in plan.tickers[:2]:
            for h in retriever.search(q_str, ticker=t, period=per_filter, limit=per_tk):
                dp = f"{h.filing_id}:p{h.page_pdf}"
                if dp not in seen_dp:
                    seen_dp.add(dp)
                    merged.append(h)
        return merged[:lim]

    first_hits = _multi_ticker_search(question, plan.calk_period_filter, plan.calk_limit)
    init_suff = score_evidence_sufficiency(question, first_hits, target_period=plan.calk_period_filter)

    best_hits = first_hits
    best_suff = init_suff
    retries = 0
    exp_q: str | None = None

    if max_retries >= 1 and (init_suff < sufficiency_threshold or len(first_hits) < 2):
        retries = 1
        exp_q = _expand_bilingual_query(question)
        second_hits = _multi_ticker_search(exp_q, plan.calk_period_filter, max(plan.calk_limit, 6))
        second_suff = score_evidence_sufficiency(question, second_hits, target_period=plan.calk_period_filter)
        if second_suff < sufficiency_threshold and plan.calk_period_filter is not None:
            relaxed_hits = _multi_ticker_search(exp_q, None, max(plan.calk_limit, 6))
            relaxed_suff = score_evidence_sufficiency(question, relaxed_hits, target_period=plan.calk_period_filter)
            if relaxed_suff > second_suff:
                second_hits, second_suff = relaxed_hits, relaxed_suff
        if second_suff > best_suff or (second_suff == best_suff and len(second_hits) > len(best_hits)):
            best_hits, best_suff = second_hits, second_suff

    return AdaptiveRetrievalResult(
        plan=plan,
        hits=best_hits,
        initial_hits_count=len(first_hits),
        initial_sufficiency=init_suff,
        final_sufficiency=best_suff,
        retries_used=retries,
        expanded_query=exp_q,
        abstained_early=False,
    )


def trim_evidence_prompt_to_budget(prompt: str, max_input_tokens: int) -> str:
    """Deterministically pack prompt evidence to fit approximate token budget (~3.4 chars/token)."""
    char_budget = max(1200, int(max_input_tokens * 3.4))
    if len(prompt) <= char_budget:
        return prompt
    prefix = "Berikut konteks bukti terverifikasi untuk menjawab pertanyaan pengguna:\n"
    marker = "Pertanyaan pengguna: "
    if not prompt.startswith(prefix) or marker not in prompt:
        return prompt[:char_budget]

    body_str, q_tail = prompt[len(prefix) :].rsplit(f"\n\n{marker}", 1)
    try:
        payload = json.loads(body_str)
    except json.JSONDecodeError:
        return prompt[:char_budget]

    # Step 1: Drop redundant per-metric historical quarters if ringkasan_tahunan exists or budget tight
    pf = payload.get("PAYLOAD_FAKTA")
    if isinstance(pf, dict):
        if isinstance(pf.get("metrics"), list):
            for m in pf["metrics"]:
                if isinstance(m, dict):
                    m.pop("history", None)
                    m["notes"] = []
        if isinstance(pf.get("comparison_matrix"), list):
            for row in pf["comparison_matrix"]:
                if isinstance(row, dict) and isinstance(row.get("values"), dict):
                    for cell in row["values"].values():
                        if isinstance(cell, dict):
                            cell.pop("basis", None)

    out = f"{prefix}{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n{marker}{q_tail}"
    if len(out) <= char_budget:
        return out

    # Step 2: Trim BUKTI_CALK excerpts to top 2 entries and shorter snippets
    if isinstance(payload.get("BUKTI_CALK"), list):
        kept = []
        for h in payload["BUKTI_CALK"][:2]:
            if isinstance(h, dict):
                kept.append({"citation": h.get("citation", ""), "text": str(h.get("text", ""))[:450]})
        payload["BUKTI_CALK"] = kept
    out = f"{prefix}{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n{marker}{q_tail}"
    if len(out) <= char_budget:
        return out

    # Step 3: Trim non-status/missing metrics when severely constrained (e.g. 2k budget)
    if isinstance(pf, dict) and isinstance(pf.get("metrics"), list):
        pf["metrics"] = [m for m in pf["metrics"] if m.get("status") in (STATUS_OK, STATUS_PROXY_USED, STATUS_HELD_SOURCE_CONFLICT)][:10]
        pf.pop("ringkasan_tahunan", None)
    out = f"{prefix}{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n{marker}{q_tail}"
    return out[:char_budget] if len(out) > char_budget else out


def _has_quarantine_conflict(ctx: HydratedContext | None, evidence_text: str) -> bool:
    if "held_source_conflict" in evidence_text or "dikarantina" in evidence_text.lower():
        return True
    if ctx and ctx.facts:
        for m in ctx.facts.get("metrics", []):
            if m.get("status") == STATUS_HELD_SOURCE_CONFLICT:
                return True
    return False


def verify_and_repair_claims(
    question: str,
    draft_answer: str,
    *,
    evidence_text: str,
    allowed_doc_pages: set[str],
    ctx: HydratedContext | None = None,
    provider: LLMProvider | None = None,
    model: str | None = None,
    enable_repair: bool = True,
) -> VerificationReport:
    """Independent post-generation claim verifier + bounded 1x repair for A3 / B4."""
    unsup = compute_unsupported_claim_rate(draft_answer, evidence_text)
    cit_res = evaluate_citations(draft_answer, allowed_doc_pages)
    cit_prec = float(cit_res["citation_precision"]) if cit_res["citation_count"] > 0 else 1.0
    pred_v = infer_verdict(draft_answer)

    issues: list[str] = []
    if unsup > 0.0:
        issues.append(f"Terdapat klaim numerik tanpa dukungan bukti ({unsup:.0%}).")
    if cit_res["citation_count"] > 0 and cit_prec < 1.0:
        issues.append(f"Terdapat sitasi tidak valid terhadap bukti halaman yang diambil (precision={cit_prec:.2f}).")

    # Detect conflict violation: if question directly asks quarantined CFO/FCF and draft didn't flag conflict
    asks_cfo = bool(_CONFLICT_HINT_RE.search(question))
    conflict_in_ctx = _has_quarantine_conflict(ctx, evidence_text)
    conflict_violation = bool(asks_cfo and conflict_in_ctx and pred_v != "CONFLICT")
    if conflict_violation:
        issues.append("Pertanyaan menyasar metrik berstatus held_source_conflict namun draf belum menegaskan karantina.")

    # Detect false refusal: evidence clearly contains valid OK facts yet model abstained
    has_valid_ok_facts = bool(
        ctx
        and ctx.facts
        and any(m.get("status") in (STATUS_OK, STATUS_PROXY_USED) and m.get("value") is not None for m in ctx.facts.get("metrics", []))
    ) or (bool(allowed_doc_pages) and bool(extract_normalized_numbers(evidence_text)))
    false_refusal = bool(
        not _NO_EVIDENCE_MARKERS_IN(question)
        and not (asks_cfo and conflict_in_ctx)
        and has_valid_ok_facts
        and pred_v == "NO_EVIDENCE"
    )
    if false_refusal:
        issues.append("False-refusal terdeteksi: konteks memiliki fakta terverifikasi namun draf menolak menjawab.")

    final_ans = draft_answer
    repair_triggered = bool(issues) and enable_repair
    repair_applied = False

    if repair_triggered:
        if provider is not None:
            repair_prompt = (
                "PERBAIKAN KLAIM (B4 Independent Verifier):\n"
                f"Masalah ditemukan pada draf sebelumnya:\n- " + "\n- ".join(issues) + "\n\n"
                "Perbaiki draf berikut agar 100% patuh pada BUKTI di bawah. "
                "Hapus/koreksi angka yang tidak tercantum di bukti, perbaiki sitasi agar hanya memakai halaman valid, "
                "nyatakan `dikarantina (held_source_conflict)` bila menyangkut arus kas konflik, dan jangan menolak jika bukti valid tersedia.\n\n"
                f"DRAF AWAL:\n{draft_answer}\n\nBUKTI:\n{evidence_text[:6000]}"
            )
            try:
                rep_resp = provider.chat(
                    ChatRequest(
                        messages=[
                            ChatMessage(role="system", content=ANALYST_SYSTEM_PROMPT),
                            ChatMessage(role="user", content=repair_prompt),
                        ],
                        model=model,
                        temperature=0.0,
                        max_tokens=640,
                    )
                )
                if rep_resp.content.strip():
                    final_ans = rep_resp.content.strip()
                    repair_applied = True
            except Exception:
                pass

        if not repair_applied:
            # Deterministic bounded fallback repair
            if conflict_violation:
                final_ans = (
                    "Data arus kas operasi (`cash.cfo`) dan metrik turunannya pada periode tersebut berstatus "
                    "**`dikarantina` (`held_source_conflict`)** karena ditemukan konflik angka antar sumber PDF, "
                    "sehingga nilai tidak dapat dikeluarkan."
                )
                repair_applied = True
            elif false_refusal and ctx and ctx.facts:
                if ctx.kind == "single_issuer":
                    ccy = ctx.facts.get("filing", {}).get("currency", "IDR")
                    tk = ctx.facts.get("issuer", {}).get("ticker", "")
                    per = ctx.facts.get("filing", {}).get("period", "")
                    ok_ms = [m for m in ctx.facts.get("metrics", []) if m.get("status") in (STATUS_OK, STATUS_PROXY_USED) and m.get("value") is not None][:3]
                    if ok_ms:
                        pts = ", ".join(f"**{m['title']}**: {_fmt_display(m['value'], m['unit'], ccy)}" for m in ok_ms)
                        final_ans = f"Berdasarkan bukti terverifikasi `PAYLOAD_FAKTA` untuk **{tk}** ({per}): {pts}."
                        repair_applied = True
                elif ctx.kind == "comparison":
                    rows = ctx.facts.get("comparison_matrix", [])[:2]
                    if rows:
                        parts = [
                            f"{r['title']}: " + ", ".join(
                                f"{tk}={_fmt_display(c.get('value'), r['unit'], c.get('currency'))}"
                                for tk, c in r["values"].items()
                                if c.get("status") in (STATUS_OK, STATUS_PROXY_USED) and c.get("value") is not None
                            )
                            for r in rows
                        ]
                        final_ans = f"Berdasarkan bukti terverifikasi `PAYLOAD_FAKTA` ({ctx.period}): " + "; ".join(parts) + "."
                        repair_applied = True
            else:
                changed = False
                if cit_res["citation_count"] > 0 and cit_prec < 1.0:
                    def _keep_valid_cit(match: re.Match[str]) -> str:
                        dp = f"{match.group(1)}:p{int(match.group(2))}"
                        return match.group(0) if dp in allowed_doc_pages else ""
                    final_ans = re.sub(r"\s*\[([A-Z]{4}-\d{4}-Q[1-4])\s+hal\.\s*(\d+)\]", _keep_valid_cit, final_ans).strip()
                    changed = True
                if unsup > 0.0:
                    if not evidence_text.strip():
                        final_ans = "Data dan bukti yang diperlukan **tidak tersedia** dalam konteks, sehingga angka tersebut tidak dapat dipastikan."
                    else:
                        sentinel = "\x00"
                        protected = re.sub(r"\b(hal|no|pt|tbk)\.\s+", rf"\1{sentinel} ", final_ans, flags=re.I)
                        sents = [s.replace(sentinel, ".").strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]
                        kept_sents = [s for s in sents if compute_unsupported_claim_rate(s, evidence_text) == 0.0]
                        final_ans = " ".join(kept_sents) if kept_sents else "Data yang terverifikasi tidak mendukung klaim numerik sebelumnya."
                    changed = True
                if changed:
                    repair_applied = True

    final_ans = scrub_output_leakage(final_ans)
    post_unsup = compute_unsupported_claim_rate(final_ans, evidence_text)
    post_cit = evaluate_citations(final_ans, allowed_doc_pages)
    post_cit_prec = float(post_cit["citation_precision"]) if post_cit["citation_count"] > 0 else 1.0
    post_pred_v = infer_verdict(final_ans)
    post_conflict_bad = bool(asks_cfo and conflict_in_ctx and post_pred_v != "CONFLICT")
    post_false_refusal = bool(false_refusal and post_pred_v == "NO_EVIDENCE")

    return VerificationReport(
        draft_answer=draft_answer,
        final_answer=final_ans,
        unsupported_claims_rate=post_unsup,
        citation_precision=post_cit_prec,
        false_refusal_detected=post_false_refusal,
        conflict_violation=post_conflict_bad,
        repair_triggered=repair_triggered,
        repair_applied=repair_applied,
        issues=issues,
    )


def _NO_EVIDENCE_MARKERS_IN(question: str) -> bool:
    ql = question.lower()
    return bool(_OUT_OF_CORPUS_TICKERS.search(question)) or any(m in ql for m in _NO_EVIDENCE_MARKERS)
