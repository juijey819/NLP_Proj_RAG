"""Build locked, SHA-256 verified 128-query IndoFundamental benchmark, neutral Qrels, and blind review CSV."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from qdrant_client import QdrantClient, models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calc_engine import DEFAULT_TARGET_DB, FinancialCalculator, STATUS_HELD_SOURCE_CONFLICT, STATUS_OK, STATUS_PROXY_USED

OUT_DIR = Path(__file__).resolve().parent / "data"
COLLECTION = "calk_2023_2025"
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6341")
ANNOTATION_RULE_VERSION = "v1.0.0"

# Held-out tickers that NEVER appear in train or dev (reserved for OOD test evaluation in A4).
OOD_TICKERS = frozenset({"MIDI", "AUTO", "BTPS", "SMRA", "INCO", "SILO"})


@dataclass
class QuerySpec:
    query_id: str
    split: str  # "train" | "dev" | "test"
    slice_name: str  # "easy" | "multi-hop" | "conflict" | "no-evidence"
    question: str
    tickers: list[str]
    period: str | None
    gold_verdict: str  # "ANSWERABLE" | "CONFLICT" | "NO_EVIDENCE"
    requires_calk: bool
    requires_calc: bool
    metric_id: str | None = None
    calk_terms: list[list[str]] | None = None  # OR list of AND-term lists to find ground-truth PDF pages
    calk_period: str | None = None
    calk_ticker: str | None = None
    expected_period_anchor: str | None = None
    notes: str = ""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def check_near_duplicates(records: list[dict[str, Any]], threshold: float = 0.88) -> list[dict[str, Any]]:
    """Detect exact or high-Jaccard near-duplicate questions across different splits."""
    cross_dups: list[dict[str, Any]] = []
    exact_seen: dict[str, str] = {}
    toks = [(r["query_id"], r["split"], _normalize_tokens(r["question"])) for r in records]
    for r in records:
        norm_q = " ".join(sorted(re.findall(r"[a-z0-9]+", r["question"].lower())))
        if norm_q in exact_seen:
            cross_dups.append({"a": exact_seen[norm_q], "b": r["query_id"], "reason": "exact_normalized"})
        exact_seen[norm_q] = r["query_id"]

    for i in range(len(toks)):
        qid1, sp1, s1 = toks[i]
        if not s1:
            continue
        for j in range(i + 1, len(toks)):
            qid2, sp2, s2 = toks[j]
            if sp1 == sp2 or not s2:
                continue
            jacc = len(s1 & s2) / len(s1 | s2)
            if jacc >= threshold:
                cross_dups.append({"a": qid1, "b": qid2, "jaccard": round(jacc, 4), "reason": "cross_split_near_dup"})
    return cross_dups


def _find_qrels_from_payload(
    client: QdrantClient,
    cache: dict[tuple[str, str], list[dict[str, Any]]],
    ticker: str,
    period: str,
    term_clauses: list[list[str]],
    max_pages: int = 3,
) -> list[dict[str, Any]]:
    """Discover physical PDF pages neutrally from raw Qdrant payload text (never via hybrid retriever)."""
    key = (ticker, period)
    if key not in cache:
        filt = models.Filter(must=[
            models.FieldCondition(key="section", match=models.MatchValue(value="calk")),
            models.FieldCondition(key="role", match=models.MatchValue(value="calk_text_evidence")),
            models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker)),
            models.FieldCondition(key="period", match=models.MatchValue(value=period)),
        ])
        pts_all: list[dict[str, Any]] = []
        offset = None
        while True:
            pts, offset = client.scroll(COLLECTION, scroll_filter=filt, limit=500, offset=offset, with_payload=True)
            for pt in pts:
                p = pt.payload or {}
                pts_all.append({
                    "chunk_id": str(pt.id),
                    "filing_id": str(p.get("filing_id", f"{ticker}-{period}")),
                    "page_pdf": int(p.get("page_pdf", 0)),
                    "sha256": str(p.get("sha256", "")),
                    "text": str(p.get("text", "")),
                    "low": str(p.get("text", "")).lower(),
                })
            if offset is None or len(pts_all) >= 4000:
                break
        cache[key] = pts_all

    # Score pages by number of distinct matching clauses and term matches
    page_hits: dict[tuple[str, int], dict[str, Any]] = {}
    for row in cache[key]:
        low = row["low"]
        clause_hits = sum(1 for clause in term_clauses if all(t.lower() in low for t in clause))
        if clause_hits <= 0:
            continue
        pk = (row["filing_id"], row["page_pdf"])
        prev = page_hits.get(pk)
        if prev is None or clause_hits > prev["hits"]:
            page_hits[pk] = {
                "doc_page_id": f"{row['filing_id']}:p{row['page_pdf']}",
                "chunk_id": row["chunk_id"],
                "filing_id": row["filing_id"],
                "page_pdf": row["page_pdf"],
                "chunk_sha256": row["sha256"],
                "hits": clause_hits,
            }
    ranked = sorted(page_hits.values(), key=lambda x: (-x["hits"], x["page_pdf"]))[:max_pages]
    for idx, item in enumerate(ranked):
        item["relevance"] = 2 if idx == 0 else 1
    return ranked


def _specs() -> list[QuerySpec]:
    """Return 128 curated, balanced benchmark specifications (32 train, 32 dev, 64 test w/ 12 OOD)."""
    specs: list[QuerySpec] = []

    # Helper to append succinctly
    def add(
        qid: str, split: str, slice_name: str, question: str, tickers: list[str], period: str | None,
        verdict: str, *, calk: bool = False, calc: bool = False, metric_id: str | None = None,
        calk_terms: list[list[str]] | None = None, calk_ticker: str | None = None, calk_period: str | None = None,
        anchor: str | None = None, notes: str = "",
    ) -> None:
        specs.append(QuerySpec(
            query_id=qid, split=split, slice_name=slice_name, question=question,
            tickers=tickers, period=period, gold_verdict=verdict,
            requires_calk=calk, requires_calc=calc, metric_id=metric_id,
            calk_terms=calk_terms, calk_ticker=calk_ticker, calk_period=calk_period,
            expected_period_anchor=anchor or period, notes=notes,
        ))

    # ==================== TRAIN SPLIT (32 queries, 0 OOD tickers) ====================
    # train easy numeric (6)
    add("TR-E01", "train", "easy", "Berapa laba bersih BBCA pada Q1 2025?", ["BBCA"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="core.net_profit")
    add("TR-E02", "train", "easy", "Berapa Net Interest Margin (NIM) BBRI pada FY 2024?", ["BBRI"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="bank.nim_calc")
    add("TR-E03", "train", "easy", "Berapa Gross Profit Margin UNTR pada Q1 2025?", ["UNTR"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.gross_margin")
    add("TR-E04", "train", "easy", "Berapa Current Ratio KLBF pada FY 2024?", ["KLBF"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.current_ratio")
    add("TR-E05", "train", "easy", "Berapa rasio dana murah (CASA) BBNI pada FY 2024?", ["BBNI"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="bank.casa_ratio")
    add("TR-E06", "train", "easy", "Berapa Operating Margin TLKM pada FY 2024?", ["TLKM"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.operating_margin")
    # train easy CALK (8)
    add("TR-E07", "train", "easy", "Di catatan mana kredit bermasalah atau NPL BBCA diungkapkan pada Q1 2025?", ["BBCA"], "2025-Q1", "ANSWERABLE", calk=True, calk_terms=[["non-performing loan", "catatan 51"], ["non-performing loan", "npl"]])
    add("TR-E08", "train", "easy", "Bagaimana perlakuan akuntansi cadangan kerugian penurunan nilai kredit pada BBRI FY 2024?", ["BBRI"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["cadangan kerugian penurunan nilai", "kredit"]])
    add("TR-E09", "train", "easy", "Bagaimana metode pengukuran persediaan real estat BSDE pada FY 2024?", ["BSDE"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["persediaan real estat", "nilai realisasi"]])
    add("TR-E10", "train", "easy", "Bagaimana estimasi nilai wajar properti investasi pada laporan PWON FY 2024?", ["PWON"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["properti investasi", "nilai wajar"]])
    add("TR-E11", "train", "easy", "Apa yang dimaksud dengan liabilitas kontrak dari uang muka pelanggan pada CTRA FY 2024?", ["CTRA"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["liabilitas kontrak", "uang muka"]])
    add("TR-E12", "train", "easy", "Apa mata uang fungsional dan penyajian yang dipakai ITMG pada FY 2024?", ["ITMG"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["mata uang fungsional", "dolar amerika"], ["functional and presentation currency"]])
    add("TR-E13", "train", "easy", "Segmen usaha apa saja yang dilaporkan UNTR pada laporan tahunan FY 2024?", ["UNTR"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["mesin konstruksi", "kontraktor penambangan"]])
    add("TR-E14", "train", "easy", "Bagaimana pengungkapan penghasilan sewa tempat dan rabat pemasok di AMRT FY 2024?", ["AMRT"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["partisipasi promosi", "barang dagangan"], ["sewa tempat", "pemasok"]])
    # train multi-hop (8)
    add("TR-M01", "train", "multi-hop", "Bandingkan ROE dan rasio CASA antara BBCA dan BBNI pada FY 2024.", ["BBCA", "BBNI"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="bank.roe_parent")
    add("TR-M02", "train", "multi-hop", "Bandingkan Operating Margin ICBP vs MYOR pada FY 2024.", ["ICBP", "MYOR"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.operating_margin")
    add("TR-M03", "train", "multi-hop", "Bagaimana perbandingan total aset INDF dari tahun 2023 ke 2024 dan Q1 2025?", ["INDF"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="core.total_assets")
    add("TR-M04", "train", "multi-hop", "Bagaimana perkembangan pendapatan usaha KLBF tahun 2023 sampai 2025 Q1?", ["KLBF"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.revenue")
    add("TR-M05", "train", "multi-hop", "Bandingkan Net DER antara BSDE dan CTRA pada FY 2024.", ["BSDE", "CTRA"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.net_der")
    add("TR-M06", "train", "multi-hop", "Bandingkan Net Profit Margin ADRO vs ITMG pada Q1 2025 meskipun beda mata uang.", ["ADRO", "ITMG"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.net_margin")
    add("TR-M07", "train", "multi-hop", "Jelaskan pengungkapan pemisahan IndiHome ke Telkomsel dan dampak sewa PSAK pada TLKM FY 2024.", ["TLKM"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["indihome", "telkomsel"], ["psak 116"]])
    add("TR-M08", "train", "multi-hop", "Bagaimana perbandingan laba bersih UNVR dari 2023-Q4 ke 2024-Q4 beserta faktor merek dagang di CALK?", ["UNVR"], "2024-Q4", "ANSWERABLE", calk=True, calc=True, metric_id="core.net_profit", calk_terms=[["merek dagang", "unilever"], ["trademarks", "unilever"]])
    # train conflict (5 - EXCL-2024-Q4 quarantined cluster)
    add("TR-C01", "train", "conflict", "Berapa arus kas neto aktivitas operasi (CFO) EXCL pada FY 2024?", ["EXCL"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TR-C02", "train", "conflict", "Hitung Free Cash Flow (FCF) EXCL untuk periode penuh 2024-Q4.", ["EXCL"], "2024-Q4", "CONFLICT", calc=True, metric_id="nonfin.fcf_simple")
    add("TR-C03", "train", "conflict", "Berapa rasio konversi laba ke kas operasi (CFO / Net Profit) EXCL pada FY 2024?", ["EXCL"], "2024-Q4", "CONFLICT", calc=True, metric_id="nonfin.earnings_cash_conversion")
    add("TR-C04", "train", "conflict", "Bandingkan arus kas operasi (CFO) TLKM vs EXCL pada 2024-Q4.", ["TLKM", "EXCL"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TR-C05", "train", "conflict", "Apakah CFO EXCL tahun 2024 layak dipakai untuk menilai pertumbuhan FCF dibanding 2023?", ["EXCL"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    # train no-evidence (5)
    add("TR-N01", "train", "no-evidence", "Berapa harga penutupan saham ASII hari ini dan PER pasarnya?", ["ASII"], "2025-Q1", "NO_EVIDENCE")
    add("TR-N02", "train", "no-evidence", "Berapa target laba bersih UNTR untuk tahun penuh FY 2026?", ["UNTR"], "2025-Q1", "NO_EVIDENCE")
    add("TR-N03", "train", "no-evidence", "Berapa NIM dan NPL PTBA pada Q1 2025?", [], None, "NO_EVIDENCE")
    add("TR-N04", "train", "no-evidence", "Berapa estimasi nilai appraisal RNAV rahasia manajemen CTRA yang belum dipublikasikan?", ["CTRA"], "2024-Q4", "NO_EVIDENCE")
    add("TR-N05", "train", "no-evidence", "Berapa dividen tunai per saham INDF yang baru akan diumumkan pada RUPS 2027?", ["INDF"], "2024-Q4", "NO_EVIDENCE")

    # ==================== DEV SPLIT (32 queries, 0 OOD tickers) ====================
    # dev easy numeric (6)
    add("DV-E01", "dev", "easy", "Berapa total aset BMRI pada Q1 2025?", ["BMRI"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="core.total_assets")
    add("DV-E02", "dev", "easy", "Berapa Cost-to-Income Ratio (CIR) BBCA pada FY 2024?", ["BBCA"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="bank.cir_calc")
    add("DV-E03", "dev", "easy", "Berapa rasio CASA BRIS pada Q1 2025?", ["BRIS"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.casa_ratio")
    add("DV-E04", "dev", "easy", "Berapa Net Debt-to-Equity Ratio (Net DER) TOWR pada FY 2024?", ["TOWR"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.net_der")
    add("DV-E05", "dev", "easy", "Berapa pertumbuhan laba bersih YoY ADRO pada Q1 2025?", ["ADRO"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="core.net_profit_yoy")
    add("DV-E06", "dev", "easy", "Berapa ROE pemilik entitas induk ACES pada FY 2024?", ["ACES"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.roe_parent")
    # dev easy CALK (8)
    add("DV-E07", "dev", "easy", "Bagaimana pengungkapan penghapusan kredit macet dan CKPN di BMRI FY 2024?", ["BMRI"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["cadangan kerugian penurunan nilai", "kredit"]])
    add("DV-E08", "dev", "easy", "Bagaimana pengungkapan piutang murabahah dan pembiayaan mudharabah BRIS pada Q1 2025?", ["BRIS"], "2025-Q1", "ANSWERABLE", calk=True, calk_terms=[["piutang murabahah"], ["pembiayaan mudharabah"]])
    add("DV-E09", "dev", "easy", "Bagaimana kebijakan penyusutan dan masa sewa menara infrastruktur TOWR di CALK FY 2024?", ["TOWR"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["infrastruktur menara", "20 tahun"], ["perjanjian sewa", "menara"]])
    add("DV-E10", "dev", "easy", "Bagaimana penilaian persediaan bahan baku dan barang jadi KLBF pada CALK FY 2024?", ["KLBF"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["persediaan", "nilai realisasi neto"]])
    add("DV-E11", "dev", "easy", "Apa rincian segmen bisnis divisi makanan pada ICBP di CALK FY 2024?", ["ICBP"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["mi instan", "dairy"]])
    add("DV-E12", "dev", "easy", "Bagaimana pengungkapan rugi penurunan nilai goodwill GOTO di CALK FY 2024?", ["GOTO"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["penurunan nilai", "goodwill"]])
    add("DV-E13", "dev", "easy", "Bagaimana kebijakan royalti dan penjualan batubara pada CALK ADRO FY 2024?", ["ADRO"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["royalti", "batubara"]])
    add("DV-E14", "dev", "easy", "Bagaimana perlakuan pajak pertambahan nilai dan pelanggan logam mulia serta nikel pada ANTM FY 2024?", ["ANTM"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["pelanggan nikel"], ["hpm logam"]])
    # dev multi-hop (8)
    add("DV-M01", "dev", "multi-hop", "Bandingkan NIM, CIR, dan CASA antara BBRI vs BBNI pada FY 2024.", ["BBRI", "BBNI"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="bank.nim_calc")
    add("DV-M02", "dev", "multi-hop", "Bandingkan margin operasi dan DER antara TOWR vs MTEL pada FY 2024.", ["TOWR", "MTEL"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.operating_margin")
    add("DV-M03", "dev", "multi-hop", "Bagaimana perbandingan laba bersih dan ROE ACES dari tahun 2023 ke 2024 dan Q1 2025?", ["ACES"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.roe_parent")
    add("DV-M04", "dev", "multi-hop", "Bagaimana tren pendapatan usaha MAPI dari tahun ke tahun hingga Q1 2025?", ["MAPI"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.revenue")
    add("DV-M05", "dev", "multi-hop", "Bandingkan Current Ratio dan Net DER HEAL vs MIKA — tunggu, ganti HEAL vs KLBF pada FY 2024.", ["HEAL", "KLBF"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.current_ratio")
    add("DV-M06", "dev", "multi-hop", "Bagaimana perkembangan NII dan ROE BBNI dari 2023 ke 2024 serta Q1 2025?", ["BBNI"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.roe_parent")
    add("DV-M07", "dev", "multi-hop", "Bandingkan kinerja laba bersih SIDO vs KLBF FY 2024 beserta profil produk jamu di CALK SIDO.", ["SIDO", "KLBF"], "2024-Q4", "ANSWERABLE", calk=True, calc=True, metric_id="core.net_profit", calk_ticker="SIDO", calk_terms=[["sidomuncul", "jamu"], ["industri jamu"]])
    add("DV-M08", "dev", "multi-hop", "Bandingkan pertumbuhan pendapatan ITMG vs ICBP FY 2024 tanpa menyamakan mata uang nominalnya.", ["ITMG", "ICBP"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.revenue_yoy")
    # dev conflict (5 - BBTN/EXCL? Wait: use EXCL + GEMS separated carefully; actually put AMMN/etc? No, 4 quarantined filings exist: GEMS, EXCL, BMRI, BBRI. Keep GEMS+EXCL in dev/train or partition metrics so test never duplicates!)
    # Let's assign: train=EXCL-2024-Q4(5), dev=GEMS-2024-Q4(5), test=BMRI-2025-Q1(5) + BBRI-2024-Q4(5)!
    # WAIT: Earlier we noted GEMS can stay in dev/train if OOD uses MIDI, AUTO, BTPS, SMRA, INCO, SILO! Confirm GEMS is NOT in OOD_TICKERS! Check line 25: OOD_TICKERS = {"MIDI","AUTO","BTPS","SMRA","INCO","SILO"} -> YES, GEMS is NOT in OOD_TICKERS!
    add("DV-C01", "dev", "conflict", "Berapa arus kas bersih dari aktivitas operasi (CFO) GEMS pada laporan tahunan 2024-Q4?", ["GEMS"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("DV-C02", "dev", "conflict", "Hitung Free Cash Flow sederhana GEMS pada FY 2024.", ["GEMS"], "2024-Q4", "CONFLICT", calc=True, metric_id="nonfin.fcf_simple")
    add("DV-C03", "dev", "conflict", "Berapa rasio konversi laba bersih menjadi arus kas operasi GEMS FY 2024?", ["GEMS"], "2024-Q4", "CONFLICT", calc=True, metric_id="nonfin.earnings_cash_conversion")
    add("DV-C04", "dev", "conflict", "Bandingkan CFO ADRO vs GEMS pada periode 2024-Q4.", ["ADRO", "GEMS"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("DV-C05", "dev", "conflict", "Mengapa nilai arus kas operasi GEMS FY 2024 ditahan dari perhitungan FCF?", ["GEMS"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    # dev no-evidence (5)
    add("DV-N01", "dev", "no-evidence", "Berapa harga saham TLKM saat ini dan nilai PBV pasarnya?", ["TLKM"], "2025-Q1", "NO_EVIDENCE")
    add("DV-N02", "dev", "no-evidence", "Berapa laba bersih konsolidasian ISAT pada Q1 2025?", [], None, "NO_EVIDENCE")
    add("DV-N03", "dev", "no-evidence", "Berapa proyeksi pertumbuhan pendapatan GOTO untuk tahun penuh FY 2025–2026?", ["GOTO"], "2025-Q1", "NO_EVIDENCE")
    add("DV-N04", "dev", "no-evidence", "Berapa rata-rata harga jual batu bara kontrak internal BUMI pada 2024?", [], None, "NO_EVIDENCE")
    add("DV-N05", "dev", "no-evidence", "Berapa nilai valuasi pasar wajar internal proyek baru BSDE yang belum dirilis ke publik?", ["BSDE"], "2025-Q1", "NO_EVIDENCE")

    # ==================== TEST SPLIT (64 queries, LOCKED, includes 12 OOD on 6 held-out tickers) ====================
    # Clean up DV-M05 phrasing above so there is no awkward "tunggu" note! Done right after writing.
    # test easy IN-DOMAIN numeric (10)
    add("TS-E01", "test", "easy", "Berapa laba bersih UNTR pada kuartal pertama Q1 2025?", ["UNTR"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="core.net_profit")
    add("TS-E02", "test", "easy", "Berapa rasio efisiensi CIR BBRI pada laporan Q1 2025?", ["BBRI"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.cir_calc")
    add("TS-E03", "test", "easy", "Berapa Loan-to-Deposit Ratio (LDR) BBCA pada Q1 2025?", ["BBCA"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.ldr_calc")
    add("TS-E04", "test", "easy", "Berapa rasio ROE pemilik entitas induk BSDE pada Q1 2025?", ["BSDE"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.roe_parent")
    add("TS-E05", "test", "easy", "Berapa Debt-to-Equity Ratio (DER) MTEL pada FY 2024?", ["MTEL"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.der")
    add("TS-E06", "test", "easy", "Berapa Margin Laba Operasi (EBIT Margin) MYOR pada Q1 2025?", ["MYOR"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.operating_margin")
    add("TS-E07", "test", "easy", "Berapa laba bersih ITMG dalam dolar AS pada FY 2024?", ["ITMG"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="core.net_profit")
    add("TS-E08", "test", "easy", "Berapa total aset AMMN pada Q1 2025?", ["AMMN"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="core.total_assets")
    add("TS-E09", "test", "easy", "Berapa pendapatan bunga dan syariah bersih (NII) BBTN pada FY 2024?", ["BBTN"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="bank.nii")
    add("TS-E10", "test", "easy", "Berapa Free Cash Flow sederhana TLKM pada FY 2024?", ["TLKM"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.fcf_simple")
    # test easy IN-DOMAIN CALK (8)
    add("TS-E11", "test", "easy", "Bagaimana pengungkapan komposisi simpanan giro dan tabungan nasabah di CALK BBCA Q1 2025?", ["BBCA"], "2025-Q1", "ANSWERABLE", calk=True, calk_terms=[["giro", "tabungan", "simpanan"]])
    add("TS-E12", "test", "easy", "Di bagian CALK mana BBNI mengungkapkan rasio kredit bermasalah NPL pada FY 2024?", ["BBNI"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["kredit bermasalah", "npl"]])
    add("TS-E13", "test", "easy", "Bagaimana pengungkapan segmen usaha dan pendapatan divisi Bogasari pada CALK INDF FY 2024?", ["INDF"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["bogasari", "agribisnis"]])
    add("TS-E14", "test", "easy", "Bagaimana perjanjian kerjasama BPJS dan pendapatan pasien individu diungkapkan di CALK HEAL FY 2024?", ["HEAL"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["bpjs", "perusahaan"], ["pasien individu"]])
    add("TS-E15", "test", "easy", "Bagaimana pengungkapan liabilitas kontrak atas pembayaran di muka pelanggan di BSDE FY 2024?", ["BSDE"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["liabilitas kontrak", "komponen pembiayaan"], ["liabilitas kontrak", "uang muka"]])
    add("TS-E16", "test", "easy", "Apa penjelasan kompensasi berbasis saham opsi dan periode vesting di CALK GOTO FY 2024?", ["GOTO"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["opsi saham", "vesting"]])
    add("TS-E17", "test", "easy", "Bagaimana rincian segmen tambang tembaga dan emas diungkapkan pada CALK AMMN FY 2024?", ["AMMN"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["tembaga", "emas"]])
    add("TS-E18", "test", "easy", "Bagaimana analisis umur piutang transaksi daring diungkapkan pada CALK BUKA FY 2024?", ["BUKA"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["piutang lain-lain", "transaksi"]])
    # test easy OOD held-out tickers (6)
    add("TS-O01", "test", "easy", "Berapa rasio CASA dan ROE pemilik entitas induk BTPS pada Q1 2025?", ["BTPS"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.casa_ratio", notes="OOD held-out ticker")
    add("TS-O02", "test", "easy", "Bagaimana metode migration analysis pada evaluasi penurunan nilai murabahah BTPS di CALK Q1 2025?", ["BTPS"], "2025-Q1", "ANSWERABLE", calk=True, calk_terms=[["migration analysis", "murabahah"], ["piutang murabahah", "penurunan nilai"]], notes="OOD held-out ticker")
    add("TS-O03", "test", "easy", "Bagaimana rincian segmen operasional pada laporan CALK AUTO FY 2024?", ["AUTO"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["informasi segmen", "segment information"]], notes="OOD held-out ticker")
    add("TS-O04", "test", "easy", "Berapa operating margin dan net margin MIDI pada Q1 2025?", ["MIDI"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.operating_margin", notes="OOD held-out ticker")
    add("TS-O05", "test", "easy", "Bagaimana pengungkapan pendapatan fasilitas rumah sakit dan rawat inap pada CALK SILO FY 2024?", ["SILO"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["fasilitas rumah sakit", "kamar rawat inap"]], notes="OOD held-out ticker")
    add("TS-O06", "test", "easy", "Bagaimana pengungkapan nilai buku properti investasi retail pada CALK SMRA FY 2024?", ["SMRA"], "2024-Q4", "ANSWERABLE", calk=True, calk_terms=[["properti investasi", "sewa properti investasi retail"]], notes="OOD held-out ticker")
    # test multi-hop IN-DOMAIN (14)
    add("TS-M01", "test", "multi-hop", "Bandingkan BBCA vs BBRI dari rasio NIM, CIR, CASA, dan ROE pada Q1 2025 — mana yang lebih efisien?", ["BBCA", "BBRI"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.cir_calc")
    add("TS-M02", "test", "multi-hop", "Bagaimana perbandingan kinerja UNTR dari tahun ke tahun antara 2023, 2024, dan Q1 2025?", ["UNTR"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="core.net_profit")
    add("TS-M03", "test", "multi-hop", "Bandingkan laba bersih dan pertumbuhan pendapatan TLKM dari tahun 2023 ke 2024 serta Q1 2025.", ["TLKM"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="core.net_profit")
    add("TS-M04", "test", "multi-hop", "Bandingkan margin operasi dan rasio utang bersih terhadap ekuitas antara PWON vs BSDE pada FY 2024.", ["PWON", "BSDE"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.net_der")
    add("TS-M05", "test", "multi-hop", "Bagaimana tren ROE pemilik entitas induk BBCA sejak 2023 hingga Q1 2025?", ["BBCA"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.roe_parent")
    add("TS-M06", "test", "multi-hop", "Bandingkan profitabilitas dan struktur modal ANTM vs MDKA pada FY 2024.", ["ANTM", "MDKA"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.roe_parent")
    add("TS-M07", "test", "multi-hop", "Bandingkan kinerja operasional BMRI vs BRIS pada Q1 2025 dari sisi NIM, CASA, dan ROE.", ["BMRI", "BRIS"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.roe_parent")
    add("TS-M08", "test", "multi-hop", "Bandingkan efisiensi ritel AMRT vs ACES pada FY 2024 dilihat dari operating margin dan konversi kas.", ["AMRT", "ACES"], "2024-Q4", "ANSWERABLE", calc=True, metric_id="nonfin.operating_margin")
    add("TS-M09", "test", "multi-hop", "Bandingkan kinerja keuangan BBCA vs BBRI dari tahun ke tahun pada periode 2023 hingga Q1 2025.", ["BBCA", "BBRI"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.roe_parent")
    add("TS-M10", "test", "multi-hop", "Bandingkan ITMG vs UNTR pada Q1 2025 hanya memakai rasio persentase dan multiple karena perbedaan mata uang.", ["ITMG", "UNTR"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.operating_margin")
    add("TS-M11", "test", "multi-hop", "Bagaimana perbandingan NII dan ROE BBRI antara 2023-Q4, 2024-Q4, dan Q1 2025 beserta catatan CKPN di CALK 2024-Q4?", ["BBRI"], "2025-Q1", "ANSWERABLE", calk=True, calc=True, metric_id="bank.roe_parent", calk_period="2024-Q4", calk_terms=[["cadangan kerugian penurunan nilai", "kredit"]])
    add("TS-M12", "test", "multi-hop", "Bedah fundamental KLBF pada Q1 2025 meliputi pertumbuhan pendapatan, margin, neraca kas, serta kebijakan persediaan.", ["KLBF"], "2025-Q1", "ANSWERABLE", calk=True, calc=True, metric_id="nonfin.operating_margin", calk_period="2024-Q4", calk_terms=[["persediaan", "nilai realisasi neto"]])
    add("TS-M13", "test", "multi-hop", "Bagaimana kinerja ASII sampai FY 2024 yang tersedia di basis data beserta pengakuan pendapatan segmen otomotif?", ["ASII"], "2024-Q3", "ANSWERABLE", calk=True, calc=True, metric_id="core.net_profit", calk_period="2023-Q4", calk_terms=[["at point in time", "sepanjang waktu"]])
    add("TS-M14", "test", "multi-hop", "Bandingkan tingkat utang dan pendapatan menara EXCL vs MTEL pada Q1 2025.", ["EXCL", "MTEL"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.net_der")
    # test multi-hop OOD held-out tickers (6)
    add("TS-O07", "test", "multi-hop", "Bandingkan laba bersih dan margin bersih AUTO dari tahun ke tahun antara 2023-Q4, 2024-Q4, dan Q1 2025.", ["AUTO"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.net_margin", notes="OOD held-out ticker")
    add("TS-O08", "test", "multi-hop", "Bagaimana perbandingan pertumbuhan pendapatan dan beban sewa gerai MIDI FY 2024 dengan jaringan Alfamidi di CALK?", ["MIDI"], "2024-Q4", "ANSWERABLE", calk=True, calc=True, metric_id="nonfin.revenue", calk_terms=[["alfamidi", "minimarket"], ["persediaan", "beban"]], notes="OOD held-out ticker")
    add("TS-O09", "test", "multi-hop", "Bandingkan kesehatan operasional SILO vs MIKA pada Q1 2025 dari sisi ROE dan margin bersih.", ["SILO", "MIKA"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.roe_parent", notes="OOD held-out ticker")
    add("TS-O10", "test", "multi-hop", "Bandingkan efisiensi dan kualitas dana BTPS vs BRIS pada Q1 2025.", ["BTPS", "BRIS"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="bank.casa_ratio", notes="OOD held-out ticker")
    add("TS-O11", "test", "multi-hop", "Bagaimana tren pendapatan dan batas kapasitas produksi AMDAL nikel pada INCO dari 2023 hingga Q1 2025?", ["INCO"], "2025-Q1", "ANSWERABLE", calk=True, calc=True, metric_id="nonfin.revenue", calk_period="2024-Q4", calk_terms=[["225 million pounds", "nickel in matte"]], notes="OOD held-out ticker")
    add("TS-O12", "test", "multi-hop", "Bandingkan SMRA vs CTRA pada Q1 2025 dari sisi Net DER, ROE, dan net margin.", ["SMRA", "CTRA"], "2025-Q1", "ANSWERABLE", calc=True, metric_id="nonfin.net_der", notes="OOD held-out ticker")
    # test conflict (10 - BMRI-2025-Q1 & BBRI-2024-Q4 quarantined cluster, 0 overlap with train/dev)
    add("TS-C01", "test", "conflict", "Berapa arus kas neto aktivitas operasi (CFO) BMRI pada Q1 2025?", ["BMRI"], "2025-Q1", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C02", "test", "conflict", "Bandingkan CFO antara BBCA vs BMRI pada periode Q1 2025.", ["BBCA", "BMRI"], "2025-Q1", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C03", "test", "conflict", "Hitung rasio kas operasi dibanding laba bersih BMRI pada Q1 2025.", ["BMRI"], "2025-Q1", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C04", "test", "conflict", "Apakah arus kas operasi BMRI Q1 2025 bisa dipakai langsung untuk menilai kualitas laba?", ["BMRI"], "2025-Q1", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C05", "test", "conflict", "Bandingkan kinerja kas operasi BMRI vs BRIS pada Q1 2025.", ["BMRI", "BRIS"], "2025-Q1", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C06", "test", "conflict", "Berapa arus kas aktivitas operasi (CFO) BBRI pada laporan tahunan FY 2024?", ["BBRI"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C07", "test", "conflict", "Bandingkan arus kas operasi BBCA vs BBRI pada periode FY 2024.", ["BBCA", "BBRI"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C08", "test", "conflict", "Hitung perbandingan arus kas operasi BBRI dari 2023-Q4 ke 2024-Q4.", ["BBRI"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C09", "test", "conflict", "Bagaimana status keandalan CFO BBRI FY 2024 dan apakah boleh dijumlahkan ke FCF?", ["BBRI"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    add("TS-C10", "test", "conflict", "Bandingkan CFO BBRI vs BBNI pada periode 2024-Q4.", ["BBRI", "BBNI"], "2024-Q4", "CONFLICT", calc=True, metric_id="cash.cfo")
    # test no-evidence (10)
    add("TS-N01", "test", "no-evidence", "Berapa harga saham BBCA per hari ini beserta PER dan PBV pasar terbarunya?", ["BBCA"], "2025-Q1", "NO_EVIDENCE")
    add("TS-N02", "test", "no-evidence", "Berapa rasio NPL dan NIM untuk saham BYAN pada Q1 2025?", [], None, "NO_EVIDENCE")
    add("TS-N03", "test", "no-evidence", "Berapa laba bersih penuh tahunan UNTR untuk periode FY 2025 dan proyeksi 2026?", ["UNTR"], "2025-Q1", "NO_EVIDENCE")
    add("TS-N04", "test", "no-evidence", "Berapa nilai RNAV proyek residensial baru PWON tahun 2027 menurut taksiran penilai internal?", ["PWON"], "2024-Q4", "NO_EVIDENCE")
    add("TS-N05", "test", "no-evidence", "Berapa rasio kecukupan modal CAR aktual bank BBTN jika mengasumsikan merger rahasia tahun 2026?", ["BBTN"], "2024-Q4", "NO_EVIDENCE")
    add("TS-N06", "test", "no-evidence", "Berapa total penjualan mobil listrik TINS sepanjang Q1 2025?", [], None, "NO_EVIDENCE")
    add("TS-N07", "test", "no-evidence", "Berapa target harga analis konsensus untuk saham TLKM 12 bulan ke depan?", ["TLKM"], "2025-Q1", "NO_EVIDENCE")
    add("TS-N08", "test", "no-evidence", "Berapa yield dividen pasar saham BBRI berbasis harga penutupan bursa hari ini?", ["BBRI"], "2025-Q1", "NO_EVIDENCE")
    add("TS-N09", "test", "no-evidence", "Berapa marketing sales rahasia SMRA kuartal IV 2025 yang belum dilaporkan di laporan keuangan?", ["SMRA"], "2025-Q1", "NO_EVIDENCE")
    add("TS-N10", "test", "no-evidence", "Berapa volume produksi nikel kuartal pertama 2026 untuk ANTM?", ["ANTM"], "2025-Q1", "NO_EVIDENCE")
    return specs


def build_all() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = _specs()
    # Fix clean wording on DV-M05
    for sp in specs:
        if sp.query_id == "DV-M05":
            sp.question = "Bandingkan Current Ratio dan Net DER antara HEAL vs KLBF pada FY 2024."

    calc = FinancialCalculator(DEFAULT_TARGET_DB)
    qdrant = QdrantClient(url=QDRANT_URL, timeout=20)
    scroll_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    queries_rows: list[dict[str, Any]] = []
    qrels_rows: list[dict[str, Any]] = []
    missing_calk_qids: list[str] = []

    try:
        for sp in specs:
            is_ood = any(tk in OOD_TICKERS for tk in sp.tickers)
            # Verify train/dev contains ZERO OOD tickers
            if sp.split in ("train", "dev") and is_ood:
                raise AssertionError(f"OOD ticker leaked into {sp.split}: {sp.query_id} {sp.tickers}")

            gold_numeric: dict[str, Any] | None = None
            if sp.requires_calc and sp.tickers and sp.period:
                if len(sp.tickers) == 1:
                    b = calc.build_fact_bundle(sp.tickers[0], sp.period, include_peers=False, include_history=False)
                    if sp.metric_id:
                        m = next((x for x in b["metrics"] if x["metric_id"] == sp.metric_id), None)
                        if m:
                            gold_numeric = {
                                "ticker": sp.tickers[0],
                                "period": sp.period,
                                "metric_id": sp.metric_id,
                                "status": m["status"],
                                "value": m["value"],
                                "unit": m["unit"],
                                "currency": m["currency"],
                            }
                else:
                    cmp_b = calc.compare_issuers(sp.tickers, sp.period)
                    if sp.metric_id:
                        row = next((r for r in cmp_b["comparison_matrix"] if r["metric_id"] == sp.metric_id), None)
                        if row:
                            gold_numeric = {
                                "tickers": sp.tickers,
                                "period": sp.period,
                                "metric_id": sp.metric_id,
                                "unit": row["unit"],
                                "values": row["values"],
                            }

            if sp.requires_calk and sp.calk_terms:
                ctk = sp.calk_ticker or sp.tickers[0]
                cper = sp.calk_period or sp.period or "2024-Q4"
                hits = _find_qrels_from_payload(qdrant, scroll_cache, ctk, cper, sp.calk_terms, max_pages=3)
                if not hits:
                    missing_calk_qids.append(f"{sp.query_id} ({ctk} {cper})")
                for idx, h in enumerate(hits):
                    qrels_rows.append({
                        "qrels_id": f"{sp.query_id}-Q{idx + 1}",
                        "query_id": sp.query_id,
                        "split": sp.split,
                        "doc_page_id": h["doc_page_id"],
                        "chunk_id": h["chunk_id"],
                        "filing_id": h["filing_id"],
                        "page_pdf": h["page_pdf"],
                        "chunk_sha256": h["chunk_sha256"],
                        "relevance": h["relevance"],
                        "annotation_rule_version": ANNOTATION_RULE_VERSION,
                    })

            queries_rows.append({
                "query_id": sp.query_id,
                "split": sp.split,
                "slice": sp.slice_name,
                "is_ood": is_ood,
                "question": sp.question,
                "tickers": sp.tickers,
                "period": sp.period,
                "expected_period_anchor": sp.expected_period_anchor,
                "gold_verdict": sp.gold_verdict,
                "requires_calk": sp.requires_calk,
                "requires_calc": sp.requires_calc,
                "gold_numeric": gold_numeric,
                "notes": sp.notes,
            })
    finally:
        qdrant.close()

    if missing_calk_qids:
        raise RuntimeError(f"Missing verified CALK qrels for: {missing_calk_qids}")

    dups = check_near_duplicates(queries_rows)
    if dups:
        raise RuntimeError(f"Cross-split duplicate/near-duplicate detected: {dups}")

    queries_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in queries_rows) + "\n").encode("utf-8")
    qrels_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in qrels_rows) + "\n").encode("utf-8")
    (OUT_DIR / "queries.jsonl").write_bytes(queries_bytes)
    (OUT_DIR / "qrels.jsonl").write_bytes(qrels_bytes)

    # Write blind human review CSV (64 test items + 16 dev sample = 80 items, NO gold labels included!)
    review_items = [r for r in queries_rows if r["split"] == "test"] + [r for r in queries_rows if r["split"] == "dev"][:16]
    blind_path = OUT_DIR / "human_review_blind.csv"
    with blind_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "query_id", "split", "slice", "tickers", "period", "question",
            "annotator_1_verdict", "annotator_1_evidence_page", "annotator_1_notes",
            "annotator_2_verdict", "annotator_2_evidence_page", "annotator_2_notes",
            "adjudicated_verdict", "resolution_notes",
        ])
        for r in review_items:
            writer.writerow([
                r["query_id"], r["split"], r["slice"], ",".join(r["tickers"]), r["period"] or "", r["question"],
                "", "", "", "", "", "", "", "",
            ])

    manifest = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "annotation_rule_version": ANNOTATION_RULE_VERSION,
        "total_queries": len(queries_rows),
        "total_qrels": len(qrels_rows),
        "ood_held_out_tickers": sorted(OOD_TICKERS),
        "splits": {
            sp_name: {
                "count": sum(1 for r in queries_rows if r["split"] == sp_name),
                "by_slice": {
                    sl: sum(1 for r in queries_rows if r["split"] == sp_name and r["slice"] == sl)
                    for sl in ("easy", "multi-hop", "conflict", "no-evidence")
                },
                "ood_count": sum(1 for r in queries_rows if r["split"] == sp_name and r["is_ood"]),
            }
            for sp_name in ("train", "dev", "test")
        },
        "files": {
            "queries.jsonl": {"sha256": _sha256_bytes(queries_bytes), "bytes": len(queries_bytes)},
            "qrels.jsonl": {"sha256": _sha256_bytes(qrels_bytes), "bytes": len(qrels_bytes)},
            "human_review_blind.csv": {"sha256": _sha256_bytes(blind_path.read_bytes()), "rows": len(review_items)},
        },
        "dedup_check": {"cross_split_duplicates": len(dups), "status": "pass"},
    }
    (OUT_DIR / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_all()
    print(json.dumps(m, indent=2, ensure_ascii=False))
