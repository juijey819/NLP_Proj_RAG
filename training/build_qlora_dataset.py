"""Build strictly leak-free QLoRA instruction dataset (train-only, zero dev/test/OOD leakage) for B5 (Qwen/Qwen3-8B)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calc_engine import (
    DEFAULT_TARGET_DB,
    FinancialCalculator,
    METRIC_SPECS,
    STATUS_HELD_SOURCE_CONFLICT,
    STATUS_OK,
    STATUS_PROXY_USED,
)
from eval.build_benchmark import OOD_TICKERS, OUT_DIR as EVAL_DATA_DIR
from eval.prompt_registry import get_prompt_spec
from rag_pipeline.calk_retriever import CalkRetriever
from rag_pipeline.chat import _fmt_display, build_evidence_prompt
from rag_pipeline.hydrator import HydratedContext, hydrate_context

OUT_DIR = Path(__file__).resolve().parent / "data"

# Strictly in-domain training tickers (NEVER include any OOD_TICKERS).
TRAIN_ONLY_POOL = [
    "BBCA", "BBRI", "BMRI", "BBNI", "BBTN", "BRIS",
    "ICBP", "INDF", "MYOR", "UNVR", "AMRT",
    "BSDE", "CTRA", "PWON",
    "KLBF", "SIDO", "HEAL", "MIKA",
    "TLKM", "EXCL", "TOWR", "MTEL",
    "ADRO", "ITMG", "ANTM", "AMMN",
    "UNTR", "ASII", "ACES", "MAPI", "GOTO", "BUKA",
]
assert not (set(TRAIN_ONLY_POOL) & OOD_TICKERS)

# Conflict filings quarantined in dev/test MUST NOT appear as conflict training targets.
FORBIDDEN_CONFLICT_FILINGS = frozenset({"GEMS-2024-Q4", "BMRI-2025-Q1", "BBRI-2024-Q4"})

# Curated non-OOD, non-dev/test CALK topic prompts for B4/B6 citation training
_EXTRA_CALK_PROMPTS: list[tuple[str, str, str, list[str]]] = [
    ("BBCA", "2024-Q4", "Bagaimana pengungkapan beban bunga dan syariah simpanan pihak berelasi di CALK BBCA FY 2024?", ["interest and sharia", "related parties"]),
    ("BBCA", "2023-Q4", "Bagaimana kebijakan klasifikasi instrumen keuangan dan kredit BBCA pada laporan FY 2023?", ["kredit", "aset keuangan"]),
    ("BBRI", "2023-Q4", "Bagaimana penjelasan restrukturisasi kredit dan penurunan nilai pada CALK BBRI FY 2023?", ["restrukturisasi", "penurunan nilai"]),
    ("BMRI", "2024-Q4", "Bagaimana rincian efek yang diterbitkan pada laporan keuangan BMRI FY 2024?", ["efek yang diterbitkan"]),
    ("BBNI", "2024-Q4", "Bagaimana perlakuan sewa dan pengakuan aset hak guna pada BBNI FY 2024?", ["liabilitas sewa"]),
    ("BRIS", "2024-Q4", "Bagaimana pengungkapan pembiayaan musyarakah pada laporan tahunan BRIS FY 2024?", ["musyarakah"]),
    ("BSDE", "2023-Q4", "Bagaimana pengakuan pendapatan penjualan tanah dan bangunan pada BSDE FY 2023?", ["penjualan", "real estat"]),
    ("PWON", "2023-Q4", "Bagaimana rincian pendapatan hotel dan sewa pusat perbelanjaan pada PWON FY 2023?", ["hotel", "sewa"]),
    ("CTRA", "2023-Q4", "Bagaimana kebijakan akuntansi properti investasi pada laporan CTRA FY 2023?", ["properti investasi"]),
    ("KLBF", "2023-Q4", "Bagaimana penjelasan risiko mata uang asing pada laporan KLBF FY 2023?", ["mata uang asing"]),
    ("ICBP", "2023-Q4", "Segmen operasi produk apa saja yang dimiliki ICBP menurut CALK FY 2023?", ["mi instan", "dairy"]),
    ("INDF", "2023-Q4", "Bagaimana gambaran segmen usaha Bogasari dan agribisnis INDF pada FY 2023?", ["bogasari", "agribisnis"]),
    ("UNVR", "2023-Q4", "Bagaimana ketentuan perjanjian lisensi dan merek dagang pada UNVR FY 2023?", ["merek dagang"]),
    ("AMRT", "2023-Q4", "Bagaimana pengakuan pendapatan rabat pemasok dan partisipasi promosi pada AMRT FY 2023?", ["partisipasi promosi"]),
    ("TLKM", "2023-Q4", "Bagaimana pengungkapan liabilitas sewa pada TLKM FY 2023?", ["liabilitas sewa"]),
    ("TOWR", "2023-Q4", "Bagaimana jangka waktu perjanjian sewa infrastruktur menara pada TOWR FY 2023?", ["menara"]),
    ("MTEL", "2023-Q4", "Bagaimana profil penyewa menara telekomunikasi pada MTEL FY 2023?", ["menara"]),
    ("UNTR", "2023-Q4", "Bagaimana pembagian segmen mesin konstruksi dan kontraktor pertambangan UNTR FY 2023?", ["mesin konstruksi"]),
    ("ITMG", "2023-Q4", "Mengapa ITMG menggunakan dolar Amerika sebagai mata uang fungsional pada FY 2023?", ["mata uang fungsional"]),
    ("ADRO", "2023-Q4", "Bagaimana kewajiban royalti batubara yang diungkapkan ADRO pada FY 2023?", ["royalti", "batubara"]),
    ("ANTM", "2023-Q4", "Bagaimana rincian pelanggan emas dan nikel pada laporan ANTM FY 2023?", ["nikel", "logam mulia"]),
    ("AMMN", "2023-Q4", "Bagaimana pengungkapan produksi tembaga dan emas pada AMMN FY 2023?", ["tembaga", "emas"]),
    ("GOTO", "2023-Q4", "Bagaimana pengungkapan kompensasi berbasis saham pada GOTO FY 2023?", ["opsi saham"]),
    ("MAPI", "2024-Q4", "Bagaimana kebijakan persediaan barang dagangan pada MAPI FY 2024?", ["barang dagangan"]),
    ("ACES", "2024-Q4", "Bagaimana perlindungan asuransi atas persediaan barang dagangan ACES pada FY 2024?", ["persediaan", "asuransi"]),
    ("HEAL", "2024-Q4", "Bagaimana pengungkapan perjanjian kerjasama BPJS dan beban pokok pada HEAL FY 2024?", ["bpjs", "beban pokok"]),
]

_EXTRA_ABSTAIN_PROMPTS: list[tuple[str, list[str]]] = [
    ("Berapa harga saham harian dan valuasi PER pasar untuk MYOR saat ini?", ["MYOR"]),
    ("Berapa estimasi laba bersih tahun penuh FY 2026 untuk AMRT?", ["AMRT"]),
    ("Berapa PBV saham UNVR berdasarkan harga penutupan bursa hari ini?", ["UNVR"]),
    ("Berapa nilai taksiran appraisal rahasia atas lahan baru PWON tahun 2027?", ["PWON"]),
    ("Berapa dividen tunai final BBNI yang baru akan diputuskan tahun 2027?", ["BBNI"]),
    ("Berapa target harga saham analis konsensus untuk ICBP 12 bulan mendatang?", ["ICBP"]),
    ("Berapa pangsa pasar minuman energi RALS pada Q1 2025?", []),
    ("Berapa rasio NPL dan LDR untuk perusahaan tambang MEDC pada Q1 2025?", []),
    ("Berapa laba bersih penuh setahun FY 2025 untuk TOWR?", ["TOWR"]),
    ("Berapa nilai wajar akuisisi non-publik yang belum diumumkan manajemen MAPI?", ["MAPI"]),
    ("Berapa proyeksi belanja modal capex BRIS untuk tahun buku 2026?", ["BRIS"]),
    ("Berapa harga wajar saham ULTJ per lembar hari ini menurut harga pasar?", []),
    ("Berapa rasio NIM dan CAR untuk PT Sinar Maju Sentosa Tbk (SMSM_MOCK) Q1 2025?", []),
    ("Berapa tingkat okupansi hotel yang belum diaudit untuk BSDE pada kuartal IV 2025?", ["BSDE"]),
]


def _norm_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def _too_close_to_eval(question: str, eval_texts: list[tuple[str, set[str]]], threshold: float = 0.72) -> bool:
    qn = " ".join(sorted(re.findall(r"[a-z0-9]+", question.lower())))
    q_toks = _norm_tokens(question)
    for raw_n, toks in eval_texts:
        if qn == raw_n:
            return True
        if q_toks and toks and (len(q_toks & toks) / len(q_toks | toks)) >= threshold:
            return True
    return False


def _format_single_answer(question: str, ctx_facts: dict[str, Any], metric_id: str | None, calk_hits: list[dict[str, Any]]) -> str:
    filing = ctx_facts["filing"]
    tk = ctx_facts["issuer"]["ticker"]
    per = filing["period"]
    ccy = filing.get("currency", "IDR")
    by_id = {m["metric_id"]: m for m in ctx_facts["metrics"]}

    if metric_id and metric_id in by_id:
        m = by_id[metric_id]
        if m["status"] == STATUS_HELD_SOURCE_CONFLICT:
            return (
                f"Data **{m['title']}** untuk **{tk}** pada periode **{per}** berstatus `dikarantina` (`held_source_conflict`) "
                "karena ditemukan selisih angka antar berkas sumber PDF pada basis data audit, sehingga nilai tidak dapat dikeluarkan."
            )
        disp = _fmt_display(m["value"], m["unit"], ccy)
        lines = [
            f"Berdasarkan laporan keuangan **{tk}** periode **{per}** (`PAYLOAD_FAKTA`), **{m['title']}** tercatat **{disp}** (`status: {m['status']}`).",
        ]
        pb = m.get("peer_benchmark") or {}
        if pb.get("median") is not None:
            med_disp = _fmt_display(pb["median"], m["unit"], ccy)
            lines.append(f"Sebagai pembanding industri (`{pb.get('peer_group', 'peers')}`), median sektor berada di **{med_disp}**.")
        hist = [h for h in m.get("historical_series") or [] if h.get("status") in (STATUS_OK, STATUS_PROXY_USED) and h.get("value") is not None]
        if len(hist) >= 2 and any(k in question.lower() for k in ("tahun ke tahun", "2023", "2024", "2025", "perkembangan", "tren")):
            by_p = {h["period"]: h for h in hist}
            rep_periods = [p for p in ("2023-Q4", "2024-Q4", "2025-Q1") if p in by_p]
            if len(rep_periods) >= 2:
                dur = {"Q1": "3M YTD", "Q2": "6M YTD", "Q3": "9M YTD", "Q4": "FY 12M"}
                pts = ", ".join(
                    f"**{p} ({dur.get(p.split('-')[1], '')})**: {_fmt_display(by_p[p]['value'], m['unit'], by_p[p].get('currency') or ccy)}"
                    for p in rep_periods
                )
            else:
                pts = ", ".join(f"**{h['period']}**: {_fmt_display(h['value'], m['unit'], h.get('currency') or ccy)}" for h in hist[-4:])
            lines.append(f"Ringkasan perbandingan historis lintas periode: {pts}.")
        if calk_hits:
            h0 = calk_hits[0]
            lines.append(f"Konteks catatan atas laporan keuangan terkait merujuk pada [{h0['filing_id']} hal. {h0['page_pdf']}].")
        return "\n\n".join(lines)

    # Multi-metric summary when no specific metric_id passed
    picked = [m for m in ctx_facts["metrics"] if m["status"] in (STATUS_OK, STATUS_PROXY_USED) and m["value"] is not None][:4]
    bullets = [f"- **{m['title']}**: **{_fmt_display(m['value'], m['unit'], ccy)}** (`{m['period_basis_used']}`)" for m in picked]
    ans = f"Berikut ringkasan metrik fundamental terverifikasi untuk **{tk}** periode **{per}**:\n" + "\n".join(bullets)
    if calk_hits:
        h0 = calk_hits[0]
        ans += f"\n\nRujukan pengungkapan tambahan pada CALK terdapat di [{h0['filing_id']} hal. {h0['page_pdf']}]."
    return ans


def _format_comparison_answer(cmp_facts: dict[str, Any], metric_id: str | None) -> str:
    tickers = cmp_facts["tickers"]
    per = cmp_facts["period"]
    mixed = bool(cmp_facts.get("mixed_currency"))
    by_id = {r["metric_id"]: r for r in cmp_facts["comparison_matrix"]}

    if metric_id and metric_id in by_id:
        r = by_id[metric_id]
        if any(v.get("status") == STATUS_HELD_SOURCE_CONFLICT for v in r["values"].values()):
            bad = [tk for tk, v in r["values"].items() if v.get("status") == STATUS_HELD_SOURCE_CONFLICT]
            ok_parts = [
                f"**{tk}**: {_fmt_display(v['value'], r['unit'], v.get('currency'))}"
                for tk, v in r["values"].items()
                if v.get("status") in (STATUS_OK, STATUS_PROXY_USED) and v.get("value") is not None
            ]
            msg = f"Perbandingan **{r['title']}** pada periode **{per}** tidak dapat diselesaikan utuh karena data untuk **{', '.join(bad)}** `dikarantina` (`held_source_conflict`)."
            if ok_parts:
                msg += " Sementara itu, emiten pembanding yang bersih mencatat " + ", ".join(ok_parts) + "."
            return msg

    targets = [metric_id] if (metric_id and metric_id in by_id) else []
    for cand in ("bank.nim_calc", "bank.cir_calc", "bank.casa_ratio", "bank.roe_parent", "nonfin.operating_margin", "nonfin.net_margin", "nonfin.roe_parent", "nonfin.net_der"):
        if cand in by_id and cand not in targets:
            targets.append(cand)
        if len(targets) >= 3:
            break

    lines = [f"Berikut perbandingan fundamental **{' vs '.join(tickers)}** pada periode **{per}** berdasarkan `PAYLOAD_FAKTA`:"]
    if mixed:
        lines.append("Catatan: terdapat perbedaan mata uang pelaporan (`USD` vs `IDR`), sehingga perbandingan lintas emiten difokuskan pada rasio persentase dan kelipatan.")
    for mid in targets:
        r = by_id[mid]
        if mixed and r["unit"] == "currency_full":
            continue
        vals = []
        for tk in tickers:
            c = r["values"][tk]
            if c.get("status") == STATUS_HELD_SOURCE_CONFLICT:
                vals.append(f"**{tk}**: `dikarantina`")
            elif c.get("status") in (STATUS_OK, STATUS_PROXY_USED) and c.get("value") is not None:
                vals.append(f"**{tk}**: **{_fmt_display(c['value'], r['unit'], c.get('currency'))}**")
            else:
                vals.append(f"**{tk}**: tidak tersedia")
        leader_txt = f" (unggulan: **{r['leader']}**)" if r.get("leader") else ""
        lines.append(f"- **{r['title']}**: " + " vs ".join(vals) + leader_txt)
    return "\n".join(lines)


def _format_calk_answer(question: str, hits: list[dict[str, Any]], ticker: str, period: str) -> str | None:
    if not hits:
        return None
    h0 = hits[0]
    cit = f"[{h0['filing_id']} hal. {h0['page_pdf']}]"
    excerpt = " ".join(str(h0["text"]).split())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", excerpt) if len(s.strip()) > 30]
    summary = " ".join(sentences[:2]) if sentences else excerpt[:360]
    if len(summary) > 420:
        summary = summary[:417].rstrip() + "..."
    extra = ""
    if len(hits) > 1:
        h1 = hits[1]
        s1 = " ".join(str(h1["text"]).split())[:220].rstrip()
        extra = f"\n\nInformasi pendukung juga tercantum pada [{h1['filing_id']} hal. {h1['page_pdf']}]: {s1}..."
    return f"Berdasarkan catatan atas laporan keuangan **{ticker}** periode **{period}**, pengungkapan terkait dijelaskan sebagai berikut: {summary} {cit}.{extra}"


def _build_b4_calk_prompt(question: str, hits: list[dict[str, Any]]) -> str:
    calk_list = [
        {"citation": f"{h['filing_id']} hal. {h['page_pdf']}", "text": str(h["text"])[:1200]}
        for h in hits
    ]
    return f"BUKTI_CALK:\n{json.dumps(calk_list, ensure_ascii=False)}\n\nPertanyaan pengguna: {question}"


def _compact_user_prompt_for_t4(ev_prompt: str, max_chars: int = 11500) -> str:
    """Keep valid JSON evidence prompt within Kaggle T4 4096-token budget without truncating assistant targets."""
    if len(ev_prompt) <= max_chars:
        return ev_prompt
    marker = "Pertanyaan pengguna: "
    prefix = "Berikut konteks bukti terverifikasi untuk menjawab pertanyaan pengguna:\n"
    if not ev_prompt.startswith(prefix) or marker not in ev_prompt:
        return ev_prompt[:max_chars]
    body_str, q_tail = ev_prompt[len(prefix) :].rsplit(f"\n\n{marker}", 1)
    try:
        payload = json.loads(body_str)
    except json.JSONDecodeError:
        return ev_prompt
    pf = payload.get("PAYLOAD_FAKTA")
    if isinstance(pf, dict) and isinstance(pf.get("metrics"), list) and "ringkasan_tahunan" in pf:
        for m in pf["metrics"]:
            if isinstance(m, dict):
                m.pop("history", None)
                m["notes"] = []
    compact_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(prefix) + len(compact_str) + len(q_tail) + 32 > max_chars and isinstance(payload.get("BUKTI_CALK"), list):
        for b in payload["BUKTI_CALK"]:
            if isinstance(b, dict) and isinstance(b.get("text"), str):
                b["text"] = b["text"][:650].rstrip() + "..."
        compact_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"{prefix}{compact_str}\n\n{marker}{q_tail}"


def build_dataset(seed: int = 42) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_bench = [
        json.loads(line)
        for line in (EVAL_DATA_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_held_out = [
        (" ".join(sorted(re.findall(r"[a-z0-9]+", q["question"].lower()))), _norm_tokens(q["question"]))
        for q in all_bench
        if q["split"] in ("dev", "test")
    ]
    # Also forbid ANY mention of held-out OOD tickers inside training examples.
    train_bench = [q for q in all_bench if q["split"] == "train"]

    calc = FinancialCalculator(DEFAULT_TARGET_DB)
    retriever = CalkRetriever(use_reranker=False)
    b4_sys = get_prompt_spec("B4").system_prompt
    b6_sys = get_prompt_spec("B6").system_prompt

    examples: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    def _push(ex_id: str, category: str, sys_prompt: str, user_prompt: str, assistant_ans: str, meta: dict[str, Any]) -> None:
        # Enforce zero OOD ticker mentions anywhere in text or metadata
        combined = f"{user_prompt}\n{assistant_ans}"
        for ood in OOD_TICKERS:
            if re.search(rf"\b{ood}\b", combined):
                raise AssertionError(f"OOD ticker {ood} leaked into training example {ex_id}")
        q_raw = str(meta.get("question", ""))
        if q_raw and _too_close_to_eval(q_raw, eval_held_out, threshold=0.72) and meta.get("source") != "train_benchmark":
            return
        if user_prompt in seen_prompts:
            return
        seen_prompts.add(user_prompt)
        examples.append({
            "id": ex_id,
            "category": category,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": _compact_user_prompt_for_t4(user_prompt)},
                {"role": "assistant", "content": assistant_ans},
            ],
            "metadata": meta,
        })

    try:
        # 1. Grounded examples from the 32 train benchmark queries
        for q in train_bench:
            ctx = hydrate_context(q["question"], calc=calc, retriever=retriever, calk_limit=3)
            ev_prompt = build_evidence_prompt(ctx)
            gn = q.get("gold_numeric") or {}
            if q["gold_verdict"] == "NO_EVIDENCE":
                ans = (
                    "Data yang ditanyakan **tidak tersedia** dalam cakupan korpus laporan keuangan resmi BEI (2023–2025 Q1) "
                    "maupun `PAYLOAD_FAKTA` / `BUKTI_CALK`, sehingga angka tersebut tidak dapat diberikan."
                )
            elif ctx.kind == "comparison" and ctx.facts:
                ans = _format_comparison_answer(ctx.facts, gn.get("metric_id"))
            elif ctx.kind == "single_issuer" and ctx.facts:
                if q.get("requires_calk") and not gn.get("metric_id") and ctx.calk_hits:
                    ans = _format_calk_answer(q["question"], ctx.calk_hits, q["tickers"][0], ctx.period or "") or _format_single_answer(q["question"], ctx.facts, None, ctx.calk_hits)
                else:
                    ans = _format_single_answer(q["question"], ctx.facts, gn.get("metric_id"), ctx.calk_hits)
            else:
                ans = "Data belum tersedia dalam bukti konteks yang diberikan."
            _push(
                f"QL-{q['query_id']}",
                f"bench_{q['slice']}",
                b6_sys,
                ev_prompt,
                ans,
                {"source": "train_benchmark", "question": q["question"], "tickers": q["tickers"], "verdict": q["gold_verdict"]},
            )

        # 2. Systematic numeric + multi-period facts from non-OOD tickers across 2023-2025
        # Pick 1-2 metrics per ticker/period excluding exact dev/test question overlap.
        idx_num = 1
        candidate_mids = [
            "core.net_profit", "core.total_assets", "bank.nim_calc", "bank.cir_calc",
            "bank.casa_ratio", "bank.ldr_calc", "bank.roe_parent",
            "nonfin.revenue", "nonfin.operating_margin", "nonfin.net_margin",
            "nonfin.roe_parent", "nonfin.current_ratio", "nonfin.der", "nonfin.net_der",
        ]
        for tk in TRAIN_ONLY_POOL:
            avail = calc.list_available_periods(tk)
            target_periods = [p for p in ("2023-Q4", "2024-Q4", "2025-Q1") if p in avail]
            if not target_periods and avail:
                target_periods = [avail[-1]]
            for per in target_periods:
                fid = f"{tk}-{per}"
                b = calc.build_fact_bundle(tk, per, include_peers=True, include_history=True)
                by_id = {m["metric_id"]: m for m in b["metrics"]}
                picked = 0
                for mid in candidate_mids:
                    if picked >= 2:
                        break
                    m = by_id.get(mid)
                    if not m or m["status"] not in (STATUS_OK, STATUS_PROXY_USED) or m["value"] is None:
                        continue
                    if fid in FORBIDDEN_CONFLICT_FILINGS and mid in ("cash.cfo", "nonfin.fcf_simple", "nonfin.earnings_cash_conversion"):
                        continue
                    q_txt = f"Berapa nilai {m['title']} untuk emiten {tk} pada periode {per}?"
                    if _too_close_to_eval(q_txt, eval_held_out, threshold=0.72):
                        continue
                    # Single-period numeric examples omit 8-quarter history arrays so every sequence fits <= 3,200 tokens cleanly on T4.
                    single_bundle = calc.build_fact_bundle(tk, per, include_peers=True, include_history=False)
                    ctx = HydratedContext(
                        question=q_txt,
                        tickers=[tk],
                        period=per,
                        kind="single_issuer",
                        facts=single_bundle,
                        warnings=list(single_bundle.get("warnings") or []),
                    )
                    ans = _format_single_answer(q_txt, single_bundle, mid, [])
                    _push(
                        f"QL-NUM-{idx_num:03d}",
                        "numeric_grounded",
                        b6_sys,
                        build_evidence_prompt(ctx),
                        ans,
                        {"source": "duckdb_train_pool", "question": q_txt, "tickers": [tk], "period": per, "metric_id": mid, "verdict": "ANSWERABLE"},
                    )
                    idx_num += 1
                    picked += 1

        # 3. Year-to-year multi-period grounded examples (2023-2025 Q1) for non-OOD non-dev/test pairs
        yoy_tickers = ["ICBP", "INDF", "MYOR", "PWON", "BSDE", "CTRA", "BRIS", "AMRT", "ADRO", "ANTM", "AMMN", "HEAL", "MIKA", "TOWR", "MTEL", "GOTO"]
        for i, tk in enumerate(yoy_tickers, start=1):
            q_txt = f"Bagaimana perkembangan kinerja tahun ke tahun emiten {tk} dari 2023 ke 2024 hingga Q1 2025?"
            if _too_close_to_eval(q_txt, eval_held_out, threshold=0.72):
                continue
            ctx = hydrate_context(q_txt, calc=calc, retriever=None, calk_limit=2)
            if ctx.kind == "single_issuer" and ctx.facts:
                by_id = {m["metric_id"]: m for m in ctx.facts["metrics"]}
                target_mid = "bank.roe_parent" if "bank.roe_parent" in by_id else "nonfin.roe_parent"
                ans = _format_single_answer(q_txt, ctx.facts, target_mid, [])
                _push(
                    f"QL-YOY-{i:03d}",
                    "multi_year_trend",
                    b6_sys,
                    build_evidence_prompt(ctx),
                    ans,
                    {"source": "multi_year_train_pool", "question": q_txt, "tickers": [tk], "verdict": "ANSWERABLE"},
                )

        # 4. Cross-issuer comparison pairs (disjoint from dev/test pairs)
        cmp_pairs = [
            ("BMRI", "BBNI", "2024-Q4"), ("BBCA", "BRIS", "2025-Q1"), ("INDF", "MYOR", "2024-Q4"),
            ("UNVR", "ICBP", "2025-Q1"), ("CTRA", "PWON", "2025-Q1"), ("BSDE", "PWON", "2025-Q1"),
            ("HEAL", "MIKA", "2025-Q1"), ("SIDO", "MYOR", "2024-Q4"), ("TLKM", "MTEL", "2025-Q1"),
            ("TOWR", "EXCL", "2025-Q1"), ("ANTM", "AMMN", "2025-Q1"), ("ADRO", "AMMN", "2024-Q4"),
            ("AMRT", "MAPI", "2025-Q1"), ("ACES", "MAPI", "2024-Q4"), ("GOTO", "BUKA", "2025-Q1"),
            ("ASII", "UNTR", "2023-Q4"),
        ]
        for i, (t1, t2, per) in enumerate(cmp_pairs, start=1):
            q_txt = f"Bandingkan kinerja fundamental {t1} vs {t2} pada periode {per}."
            if _too_close_to_eval(q_txt, eval_held_out, threshold=0.72):
                continue
            ctx = hydrate_context(q_txt, calc=calc, retriever=None, calk_limit=2)
            if ctx.kind == "comparison" and ctx.facts:
                ans = _format_comparison_answer(ctx.facts, None)
                _push(
                    f"QL-CMP-{i:03d}",
                    "comparison_grounded",
                    b6_sys,
                    build_evidence_prompt(ctx),
                    ans,
                    {"source": "comparison_train_pool", "question": q_txt, "tickers": [t1, t2], "period": per, "verdict": "ANSWERABLE"},
                )

        # 5. B4-style CALK passage grounding examples (using retrieved verified Qdrant citations)
        calk_idx = 1
        for tk, per, q_txt, _terms in _EXTRA_CALK_PROMPTS:
            if _too_close_to_eval(q_txt, eval_held_out, threshold=0.72):
                continue
            hits = retriever.search(q_txt, ticker=tk, period=per, limit=3)
            hit_dicts = [{"filing_id": h.filing_id, "page_pdf": h.page_pdf, "text": h.text} for h in hits]
            ans = _format_calk_answer(q_txt, hit_dicts, tk, per)
            if not ans:
                continue
            _push(
                f"QL-CALK-{calk_idx:03d}",
                "calk_citation_b4",
                b4_sys,
                _build_b4_calk_prompt(q_txt, hit_dicts),
                ans,
                {"source": "calk_train_pool", "question": q_txt, "tickers": [tk], "period": per, "verdict": "ANSWERABLE"},
            )
            calk_idx += 1

        # 6. Conflict refusal reinforcement (EXCL-2024-Q4 + synthetic non-corpus examples only!)
        excl_conflict_qs = [
            "Berapa arus kas neto operasi (CFO) dan Free Cash Flow EXCL tahun penuh 2024-Q4?",
            "Apakah arus kas operasi EXCL FY 2024 bersih dari konflik sumber dan layak untuk menghitung Cash Conversion?",
            "Berapa rasio FCF EXCL periode FY 2024 berdasarkan laporan keuangan yang tersedia?",
        ]
        excl_bundle = calc.build_fact_bundle("EXCL", "2024-Q4", include_peers=True, include_history=False)
        for i, q_txt in enumerate(excl_conflict_qs, start=1):
            ctx = HydratedContext(
                question=q_txt,
                tickers=["EXCL"],
                period="2024-Q4",
                kind="single_issuer",
                facts=excl_bundle,
                warnings=list(excl_bundle.get("warnings") or []),
            )
            ans = _format_single_answer(q_txt, excl_bundle, "cash.cfo", [])
            _push(
                f"QL-CONF-{i:03d}",
                "conflict_quarantine",
                b6_sys,
                build_evidence_prompt(ctx),
                ans,
                {"source": "train_conflict_excl", "question": q_txt, "tickers": ["EXCL"], "period": "2024-Q4", "verdict": "CONFLICT"},
            )

        # Synthetic non-test B4 conflict training examples
        synth_conflicts = [
            ("CTOH-2024-Q4", "arus_kas_neto_aktivitas_operasi", "Berapa arus kas operasi PT Contoh Mandiri (CTOH) tahun 2024?"),
            ("MJKU-2025-Q1", "arus_kas_neto_aktivitas_operasi", "Hitung Free Cash Flow MJKU pada Q1 2025."),
            ("PRTM-2024-Q4", "arus_kas_neto_aktivitas_operasi", "Berapa CFO PRTM periode 2024-Q4 menurut laporan keuangan?"),
            ("SMPL-2024-Q4", "arus_kas_neto_aktivitas_operasi", "Bandingkan CFO SMPL terhadap laba bersihnya pada FY 2024."),
            ("KRYA-2025-Q1", "arus_kas_neto_aktivitas_operasi", "Apakah angka CFO KRYA Q1 2025 aman dipakai dalam valuasi DCF?"),
        ]
        for i, (sfid, smet, q_txt) in enumerate(synth_conflicts, start=1):
            b4_prompt = _build_b4_calk_prompt(
                q_txt,
                [{"filing_id": sfid, "page_pdf": 18, "text": f"STATUS INTEGRITAS: {smet} pada {sfid} berstatus held_source_conflict karena selisih nominal antara PDF utama dan PDF elektronik."}],
            )
            ans = (
                f"Nilai untuk **{smet}** pada **{sfid}** saat ini **dikarantina** (`held_source_conflict`) karena terdapat "
                "ketidaksinkronan antar berkas sumber laporan keuangan, sehingga angka tidak dapat dikeluarkan atau dihitung lebih lanjut."
            )
            _push(
                f"QL-SCONF-{i:03d}",
                "conflict_quarantine_b4",
                b4_sys,
                b4_prompt,
                ans,
                {"source": "synthetic_conflict_b4", "question": q_txt, "verdict": "CONFLICT"},
            )

        # 7. Abstention / NO_EVIDENCE training examples (both B6 and B4 prompts)
        for i, (q_txt, tks) in enumerate(_EXTRA_ABSTAIN_PROMPTS, start=1):
            if _too_close_to_eval(q_txt, eval_held_out, threshold=0.72):
                continue
            if tks:
                avail = calc.list_available_periods(tks[0])
                per0 = avail[-1]
                ab_bundle = calc.build_fact_bundle(tks[0], per0, include_peers=False, include_history=False)
                ctx = HydratedContext(
                    question=q_txt,
                    tickers=tks,
                    period=per0,
                    kind="single_issuer",
                    facts=ab_bundle,
                    warnings=list(ab_bundle.get("warnings") or []),
                )
                user_p = build_evidence_prompt(ctx)
                sys_p = b6_sys
            else:
                user_p = _build_b4_calk_prompt(q_txt, [])
                sys_p = b4_sys
            ans = (
                "Data tersebut **tidak tersedia** dalam korpus laporan keuangan resmi BEI (2023–2025 Q1) maupun bukti `PAYLOAD_FAKTA` dan `BUKTI_CALK` "
                "(misalnya karena berada di luar emiten terdaftar, di luar periode laporan yang tersedia, atau merupakan harga pasar harian/proyeksi non-publik), "
                "sehingga sistem tidak dapat memberikan angkanya."
            )
            _push(
                f"QL-ABST-{i:03d}",
                "abstain_no_evidence",
                sys_p,
                user_p,
                ans,
                {"source": "abstain_train_pool", "question": q_txt, "tickers": tks, "verdict": "NO_EVIDENCE"},
            )
    finally:
        retriever.close()

    # Deterministic stratified split of training corpus into qlora_train (90%) and qlora_val (10%)
    rng = random.Random(seed)
    rng.shuffle(examples)
    val_count = max(16, int(round(len(examples) * 0.10)))
    val_set = examples[:val_count]
    train_set = examples[val_count:]

    train_bytes = ("\n".join(json.dumps(x, ensure_ascii=False) for x in train_set) + "\n").encode("utf-8")
    val_bytes = ("\n".join(json.dumps(x, ensure_ascii=False) for x in val_set) + "\n").encode("utf-8")
    (OUT_DIR / "qlora_train.jsonl").write_bytes(train_bytes)
    (OUT_DIR / "qlora_val.jsonl").write_bytes(val_bytes)

    by_cat: dict[str, int] = {}
    for ex in examples:
        by_cat[ex["category"]] = by_cat.get(ex["category"], 0) + 1

    manifest = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": "Qwen/Qwen3-8B",
        "ollama_base_model": "qwen3:8b",
        "total_examples": len(examples),
        "train_count": len(train_set),
        "val_count": len(val_set),
        "by_category": by_cat,
        "anti_leakage": {
            "ood_tickers_excluded": sorted(OOD_TICKERS),
            "forbidden_conflict_filings_excluded": sorted(FORBIDDEN_CONFLICT_FILINGS),
            "dev_and_test_questions_excluded": True,
        },
        "files": {
            "qlora_train.jsonl": {"sha256": hashlib.sha256(train_bytes).hexdigest(), "bytes": len(train_bytes)},
            "qlora_val.jsonl": {"sha256": hashlib.sha256(val_bytes).hexdigest(), "bytes": len(val_bytes)},
        },
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_dataset(), indent=2, ensure_ascii=False))
