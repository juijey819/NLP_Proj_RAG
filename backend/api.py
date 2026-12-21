"""FastAPI backend exposing IdxFundamental overview, SSE chat, and PDF citation evidence."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Literal

import duckdb
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import httpx
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.security import (  # noqa: E402
    SlidingWindowRateLimiter,
    extract_client_ip,
    parse_cors_origins,
    read_bool_config,
    read_config_value,
    read_int_config,
    verify_pdf_token,
    verify_secret_header,
)

from calc_engine import (  # noqa: E402
    DEFAULT_SOURCE_DB,
    DEFAULT_TARGET_DB,
    FinancialCalculator,
    ISSUER_PROFILES,
    METRIC_SPECS,
    STATUS_OK,
    STATUS_PROXY_USED,
    get_issuer_profile,
    get_sector_priority,
)
from llm import (  # noqa: E402
    ChatMessage,
    ChatRequest,
    OllamaClient,
    OllamaSettings,
    get_kaggle_status,
    load_dotenv_file,
)
from llm.kaggle_wake import KaggleSessionManager  # noqa: E402
from rag_pipeline import (  # noqa: E402
    CalkRetriever,
    HydratedContext,
    hydrate_context,
    redact_pii,
    sanitize_user_text,
    screen_user_query,
    scrub_output_leakage,
    validate_tool_call_args,
)
from rag_pipeline.chat import ANALYST_SYSTEM_PROMPT, build_evidence_prompt  # noqa: E402

# Verified official EntityName strings extracted from corpus filings.
ENTITY_NAMES: dict[str, str] = {
    "ACES": "PT Aspirasi Hidup Indonesia Tbk",
    "ADRO": "Alamtri Resources Indonesia Tbk",
    "AMMN": "PT Amman Mineral Internasional Tbk.",
    "AMRT": "PT Sumber Alfaria Trijaya Tbk.",
    "ANTM": "Aneka Tambang Tbk.",
    "ASII": "Astra International Tbk",
    "AUTO": "Astra Otoparts Tbk",
    "BBCA": "PT Bank Central Asia Tbk.",
    "BBNI": "PT Bank Negara Indonesia (Persero) Tbk",
    "BBRI": "PT Bank Rakyat Indonesia (Persero) Tbk",
    "BBTN": "PT Bank Tabungan Negara (Persero) Tbk",
    "BMRI": "PT Bank Mandiri (Persero) Tbk",
    "BRIS": "PT Bank Syariah Indonesia Tbk",
    "BSDE": "PT Bumi Serpong Damai Tbk",
    "BTPS": "PT Bank BTPN Syariah Tbk.",
    "BUKA": "PT Bukalapak.com Tbk",
    "CTRA": "Ciputra Development Tbk",
    "EXCL": "PT XL Axiata Tbk",
    "GEMS": "Golden Energy Mines Tbk",
    "GOTO": "PT GoTo Gojek Tokopedia Tbk",
    "HEAL": "PT Medikaloka Hermina Tbk.",
    "ICBP": "Indofood CBP Sukses Makmur Tbk",
    "INCO": "Vale Indonesia Tbk",
    "INDF": "Indofood Sukses Makmur Tbk",
    "ITMG": "Indo Tambangraya Megah Tbk",
    "KLBF": "Kalbe Farma Tbk",
    "MAPI": "PT Mitra Adiperkasa Tbk",
    "MDKA": "PT Merdeka Copper Gold Tbk.",
    "MIDI": "Midi Utama Indonesia Tbk",
    "MIKA": "PT Mitra Keluarga Karyasehat Tbk.",
    "MTEL": "PT Dayamitra Telekomunikasi Tbk",
    "MYOR": "Mayora Indah Tbk",
    "PWON": "Pakuwon Jati Tbk",
    "SIDO": "PT Industri Jamu dan Farmasi Sido Muncul Tbk",
    "SILO": "PT Siloam International Hospitals Tbk.",
    "SMRA": "PT Summarecon Agung Tbk",
    "TBIG": "PT Tower Bersama Infrastructure Tbk",
    "TLKM": "PT Telkom Indonesia (Persero) Tbk",
    "TOWR": "Sarana Menara Nusantara Tbk",
    "UNTR": "United Tractors Tbk",
    "UNVR": "Unilever Indonesia Tbk",
}


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=6000)


class ChatBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatHistoryItem] = Field(default_factory=list, max_length=12)
    what_if_inputs: dict[str, Any] | None = None
    calk_limit: int = Field(default=4, ge=1, le=8)
    model: str | None = Field(default=None, max_length=80)
    stream_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class CancelBody(BaseModel):
    stream_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{8,64}$")


class _AppState:
    def __init__(self) -> None:
        self.calc = FinancialCalculator(DEFAULT_TARGET_DB)
        self.retriever = CalkRetriever()
        self.llm = OllamaClient(OllamaSettings.from_env(PROJECT_ROOT / ".env"))
        self.kaggle = KaggleSessionManager(
            env_path=PROJECT_ROOT / ".env",
            on_url_ready=self.llm.update_base_url,
            persist_env=True,
        )
        self._overview_cache: dict[str, Any] | None = None
        self._rate_limiter = SlidingWindowRateLimiter(window_seconds=60.0)
        max_concurrent = read_int_config(
            "IDX_MAX_CONCURRENT_CHAT", 2, minimum=1, maximum=32, dotenv_path=PROJECT_ROOT / ".env"
        )
        self._chat_slots = threading.BoundedSemaphore(max_concurrent)
        self._active_chat_lock = threading.Lock()
        self._active_chats = 0
        self._stream_cancels: dict[str, threading.Event] = {}

    def close(self) -> None:
        if os.getenv("IDX_SHUTDOWN_KAGGLE_ON_EXIT") == "1":
            self.kaggle.shutdown()
        else:
            self.kaggle.stop_local()
        self.llm.close()
        if self.retriever is not None:
            self.retriever.close()


state = _AppState()
LOGOS_DIR = PROJECT_ROOT / "frontend" / "public" / "logos"
validation_logger = logging.getLogger("idxfundamental.validation")
if not validation_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    validation_logger.addHandler(_handler)
    validation_logger.setLevel(logging.INFO)


def _preload_retriever() -> None:
    if state.retriever is None or os.getenv("IDX_PRELOAD_RETRIEVER", "1") == "0":
        return
    try:
        state.retriever._ensure_loaded()
    except Exception as exc:
        validation_logger.warning("Preload CalkRetriever dilewati (%s).", exc)


def _auto_wake_enabled() -> bool:
    """Return True only when Kaggle auto-wake is enabled across process env and .env."""
    env_map = load_dotenv_file(PROJECT_ROOT / ".env")
    no_wake = os.getenv("IDX_NO_AUTO_WAKE") or env_map.get("IDX_NO_AUTO_WAKE", "")
    auto_kg = os.getenv("IDX_AUTO_KAGGLE") or env_map.get("IDX_AUTO_KAGGLE", "1")
    return no_wake.strip() != "1" and auto_kg.strip() != "0"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop = asyncio.get_running_loop()
    orig_handler = loop.get_exception_handler()

    def _quiet_win_reset(lp: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            return
        if orig_handler is not None:
            orig_handler(lp, context)
        else:
            lp.default_exception_handler(context)

    loop.set_exception_handler(_quiet_win_reset)
    try:
        overview()
        if os.getenv("IDX_PRELOAD_RETRIEVER", "1") != "0":
            threading.Thread(target=_preload_retriever, daemon=True, name="preload-calk").start()
        if _auto_wake_enabled():
            state.kaggle.ensure_started_async()
        yield
    finally:
        state.close()


_ENV_PATH = PROJECT_ROOT / ".env"
_PUBLIC_MODE = read_bool_config("IDX_PUBLIC_MODE", False, dotenv_path=_ENV_PATH)
app = FastAPI(
    title="IdxFundamental API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if _PUBLIC_MODE else "/docs",
    redoc_url=None if _PUBLIC_MODE else "/redoc",
    openapi_url=None if _PUBLIC_MODE else "/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(dotenv_path=_ENV_PATH),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Accept", "Authorization", "X-Idx-Proxy-Secret", "X-Idx-Admin-Token"],
)


def _apply_security_headers(response: Any, path: str) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN" if path.startswith("/api/pdf/") else "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")


@app.middleware("http")
async def security_guard_middleware(request: Request, call_next: Any) -> Any:
    path = request.url.path
    if not path.startswith("/api/"):
        resp = await call_next(request)
        _apply_security_headers(resp, path)
        return resp

    if request.method in ("POST", "PUT", "PATCH"):
        cl_raw = request.headers.get("content-length", "")
        if cl_raw.isdigit() and int(cl_raw) > 65_536:
            resp = JSONResponse({"detail": "Ukuran payload melebihi batas maksimum 64 KB."}, status_code=413)
            _apply_security_headers(resp, path)
            return resp

    proxy_secret = read_config_value("IDX_PROXY_SECRET", "", dotenv_path=_ENV_PATH)
    has_proxy_header = False
    if proxy_secret:
        has_proxy_header = verify_secret_header(request.headers.get("x-idx-proxy-secret"), proxy_secret)
        if not has_proxy_header:
            pdf_ok = False
            if request.method == "GET" and path.startswith("/api/pdf/"):
                fid = path[len("/api/pdf/") :].strip("/")
                pdf_ok = verify_pdf_token(
                    fid,
                    request.query_params.get("exp"),
                    request.query_params.get("sig"),
                    proxy_secret,
                )
            if not pdf_ok:
                resp = JSONResponse({"detail": "Akses langsung backend ditolak."}, status_code=403)
                _apply_security_headers(resp, path)
                return resp

    client_ip = extract_client_ip(request, trust_forwarded=has_proxy_header)
    force_rl = read_bool_config("IDX_FORCE_RATE_LIMIT_IN_TESTS", False, dotenv_path=_ENV_PATH)
    if client_ip != "testclient" or force_rl:
        is_chat = request.method == "POST" and path in ("/api/chat", "/api/chat/stream")
        limit = (
            read_int_config("IDX_CHAT_RATE_LIMIT_PER_MIN", 10, minimum=0, maximum=1000, dotenv_path=_ENV_PATH)
            if is_chat
            else read_int_config("IDX_API_RATE_LIMIT_PER_MIN", 120, minimum=0, maximum=5000, dotenv_path=_ENV_PATH)
        )
        bucket = f"{'chat' if is_chat else 'api'}:{client_ip}"
        allowed, retry_after = state._rate_limiter.allow(bucket, limit)
        if not allowed:
            resp = JSONResponse(
                {"detail": "Terlalu banyak permintaan dari perangkat Anda. Coba lagi sebentar."},
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
            _apply_security_headers(resp, path)
            return resp

    resp = await call_next(request)
    _apply_security_headers(resp, path)
    return resp


def _scale_unit_short(unit: str) -> str:
    return unit.replace("IDR Triliun", "Rp T").replace("IDR Miliar", "Rp M").replace("IDR Juta", "Rp Jt")


def _to_visual_blocks(ctx: HydratedContext) -> list[dict[str, Any]]:
    """Map HydratedContext charts + facts into exact Frontend Visual JSON blocks."""
    visuals: list[dict[str, Any]] = []
    sources = [
        {
            "doc": f"LK {h['ticker']} {h['period']}",
            "page": h["page_pdf"],
            "filing_id": h["filing_id"],
            "pdf_uri": h["pdf_uri"],
        }
        for h in ctx.calk_hits[:3]
    ]

    # Convert line / bar / grouped_bar charts from hydrator
    for ch in ctx.charts:
        vals = [s.get("data", []) for s in ch.get("series", [])]
        x_labels = ch.get("labels", [])
        highlight_idx: int | None = -1 if ch.get("no_winner_highlight") else (max(len(x_labels) - 1, 0) if x_labels else None)
        if ch["chart_type"] == "bar" and vals and vals[0] and not ch.get("no_winner_highlight"):
            numeric = [(i, v) for i, v in enumerate(vals[0]) if v is not None]
            if numeric:
                highlight_idx = max(numeric, key=lambda pair: pair[1])[0]
        unit_short = _scale_unit_short(ch["unit"])
        is_trend = ch["chart_type"] == "line" and len(x_labels) >= 2
        if is_trend:
            is_ytd = any(m in (ch.get("source_metrics") or []) for m in ("core.net_profit", "nonfin.revenue", "bank.nii"))
            sub = f"{x_labels[0]} s.d. {x_labels[-1]}{' (kumulatif YTD)' if is_ytd else ''}, {unit_short}"
        else:
            sub = f"{ctx.period or 'Historis'}, {unit_short}"
        visuals.append({
            "type": ch["chart_type"],
            "title": ch["title"],
            "subtitle": sub,
            "unit": unit_short,
            "x": x_labels,
            "series": [{"name": s["name"], "values": s["data"]} for s in ch.get("series", [])],
            "highlight_index": highlight_idx,
            "notes": ch.get("notes", []),
            "sources": sources,
        })

    # Add comparison_table when comparing 2+ issuers
    if ctx.kind == "comparison" and ctx.facts:
        tickers = ctx.facts.get("tickers", [])
        mixed_ccy = bool(ctx.facts.get("mixed_currency"))
        ccy_list = [str(ctx.facts.get("issuers", {}).get(tk, {}).get("currency") or "IDR") for tk in tickers]
        all_usd = bool(ccy_list) and all(c == "USD" for c in ccy_list)
        rows: list[dict[str, Any]] = [
            {"metric": "Periode", "unit": "text", "values": [ctx.period or "-"] * len(tickers), "better": None}
        ]
        preferred_ids = (
            "bank.nim_calc", "bank.cir_calc", "bank.casa_ratio", "bank.ldr_calc", "bank.roe_parent",
            "bank.roa_pretax", "nonfin.gross_margin", "nonfin.operating_margin", "nonfin.net_margin",
            "nonfin.roe_parent", "nonfin.current_ratio", "nonfin.der", "nonfin.net_der", "core.net_profit",
        )
        by_id = {r["metric_id"]: r for r in ctx.facts.get("comparison_matrix", [])}
        for mid in preferred_ids:
            r = by_id.get(mid)
            if not r:
                continue
            if mixed_ccy and r["unit"] == "currency_full":
                continue
            row_vals: list[float | None] = []
            for tk in tickers:
                cell = r["values"].get(tk, {})
                v = cell.get("value") if cell.get("status") in (STATUS_OK, STATUS_PROXY_USED) else None
                if v is not None and r["unit"] in ("ratio_pct", "pct_growth"):
                    v = round(v * 100.0, 1)
                elif v is not None and r["unit"] == "currency_full":
                    v = round(v / (1e6 if all_usd else 1e12), 2)
                elif v is not None:
                    v = round(v, 2)
                row_vals.append(v)
            if any(v is not None for v in row_vals):
                unit_lbl = (
                    "%" if r["unit"] in ("ratio_pct", "pct_growth")
                    else (("USD Jt" if all_usd else "Rp T") if r["unit"] == "currency_full" else "x")
                )
                better = None if r["higher_is_better"] is None else ("higher" if r["higher_is_better"] else "lower")
                rows.append({
                    "metric": r["title"].split(" (")[0],
                    "unit": unit_lbl,
                    "values": row_vals,
                    "better": better,
                })
        if len(rows) > 1:
            visuals.append({
                "type": "comparison_table",
                "title": f"Ringkasan Rasio {' vs '.join(tickers)}",
                "subtitle": f"Periode {ctx.period}",
                "columns": tickers,
                "rows": rows[:8],
                "sources": sources,
            })

    # Add sector KPI table + metric_tiles on deep single-issuer analysis
    elif ctx.kind == "single_issuer" and ctx.facts and ctx.charts:
        ql = ctx.question.lower()
        if any(w in ql for w in ("bedah", "analisis", "analisa", "thesis", "tesis", "komprehensif", "kesehatan")):
            by_id = {m["metric_id"]: m for m in ctx.facts.get("metrics", [])}
            ccy = ctx.facts.get("filing", {}).get("currency", "IDR")
            bgroup = str(ctx.facts.get("issuer", {}).get("business_group") or get_issuer_profile(ctx.tickers[0]).business_group or "nonfin_general")
            sec_info = get_sector_priority(bgroup)
            sec_rows: list[dict[str, Any]] = [
                {"metric": "Periode", "unit": "text", "values": [ctx.period or "-", "Median Sektor"], "better": None}
            ]
            for mid in tuple(sec_info.get("metrics") or ()):
                m = by_id.get(mid)
                if not m or m["status"] not in (STATUS_OK, STATUS_PROXY_USED) or m["value"] is None:
                    continue
                pb = m.get("peer_benchmark") or {}
                med_val = pb.get("median")
                spec = METRIC_SPECS.get(mid)
                unit_lbl = "%" if m["unit"] in ("ratio_pct", "pct_growth") else ("hari" if m["unit"] == "days" else ("Rp T" if m["unit"] == "currency_full" and ccy == "IDR" else ("USD Jt" if m["unit"] == "currency_full" else "x")))
                def _fmt_tbl(raw_v: Any) -> float | None:
                    if raw_v is None:
                        return None
                    fv = float(raw_v)
                    if m["unit"] in ("ratio_pct", "pct_growth"):
                        return round(fv * 100.0, 1)
                    if m["unit"] == "currency_full":
                        return round(fv / (1e6 if ccy == "USD" else 1e12), 2)
                    return round(fv, 2 if m["unit"] == "multiple_x" else 1)
                better = None if not spec or spec.higher_is_better is None else ("higher" if spec.higher_is_better else "lower")
                sec_rows.append({
                    "metric": m["title"].split(" (")[0],
                    "unit": unit_lbl,
                    "values": [_fmt_tbl(m["value"]), _fmt_tbl(med_val)],
                    "better": better,
                })
            if len(sec_rows) > 1:
                visuals.append({
                    "type": "comparison_table",
                    "title": f"Metrik Kunci {ctx.tickers[0]} ({sec_info['label_id']}) vs Sektor",
                    "subtitle": f"Periode {ctx.period}",
                    "columns": [ctx.tickers[0], "Median Sektor"],
                    "rows": sec_rows[:8],
                    "sources": sources,
                })
            tile_ids = ("core.net_profit", "bank.nim_calc", "bank.casa_ratio", "bank.cir_calc", "bank.roe_parent", "nonfin.revenue", "nonfin.operating_margin", "nonfin.roe_parent", "nonfin.net_der")
            tiles: list[dict[str, Any]] = []
            yoy_np = by_id.get("core.net_profit_yoy", {}).get("value")
            yoy_rev = by_id.get("nonfin.revenue_yoy", {}).get("value") or by_id.get("bank.nii_yoy", {}).get("value")
            for mid in tile_ids:
                m = by_id.get(mid)
                if not m or m["status"] not in (STATUS_OK, STATUS_PROXY_USED) or m["value"] is None:
                    continue
                val = m["value"]
                if m["unit"] in ("ratio_pct", "pct_growth"):
                    unit_lbl = "%"
                    disp_v = round(val * 100.0, 1)
                elif m["unit"] == "currency_full":
                    unit_lbl = "USD Jt" if ccy == "USD" else "Rp T"
                    disp_v = round(val / (1e6 if ccy == "USD" else 1e12), 2)
                else:
                    unit_lbl = "x"
                    disp_v = round(val, 2)
                delta = None
                if mid == "core.net_profit" and yoy_np is not None:
                    delta = round(yoy_np * 100.0, 1)
                elif mid in ("nonfin.revenue", "bank.nii") and yoy_rev is not None:
                    delta = round(yoy_rev * 100.0, 1)
                tiles.append({
                    "label": m["title"].split(" (")[0],
                    "value": disp_v,
                    "unit": unit_lbl,
                    "delta": delta,
                })
                if len(tiles) >= 4:
                    break
            if len(tiles) >= 2:
                visuals.insert(0, {
                    "type": "metric_tiles",
                    "title": f"Ringkasan Utama {ctx.tickers[0]}",
                    "subtitle": f"Periode {ctx.period}",
                    "tiles": tiles,
                    "sources": sources,
                })
            tk0 = ctx.tickers[0]
            prof0 = ctx.facts.get("issuer", {})
            np_m0 = by_id.get("core.net_profit") or {}
            spark0 = [
                round(p["value"] / (1e6 if ccy == "USD" else 1e12), 2)
                for p in np_m0.get("historical_series", [])
                if p.get("status") == STATUS_OK and p.get("value") is not None
            ]
            roe0 = by_id.get("bank.roe_parent") or by_id.get("nonfin.roe_parent")
            if roe0 and roe0.get("value") is not None:
                roe_hist = [
                    p for p in roe0.get("historical_series", [])
                    if p.get("status") in (STATUS_OK, STATUS_PROXY_USED) and p.get("value") is not None
                ]
                roe_spark = [round(p["value"] * 100.0, 2) for p in roe_hist] or spark0[-9:]
                roe_delta_pp: float | None = None
                if ctx.period and "-" in ctx.period:
                    yr_s, qtr_s = ctx.period.split("-", 1)
                    if yr_s.isdigit():
                        prev_per = f"{int(yr_s) - 1}-{qtr_s}"
                        prev_pt = next((p for p in roe_hist if p.get("period") == prev_per), None)
                        if prev_pt is not None:
                            roe_delta_pp = round((roe0["value"] - prev_pt["value"]) * 100.0, 1)
                visuals.insert(0, {
                    "type": "ticker_header",
                    "ticker": tk0,
                    "name": ENTITY_NAMES.get(tk0, tk0),
                    "sector": prof0.get("idx_sector", ""),
                    "period": ctx.period,
                    "kpi_label": "ROE Tahunan",
                    "kpi_value": round(roe0["value"] * 100.0, 1),
                    "kpi_unit": "%",
                    "delta": roe_delta_pp,
                    "delta_unit": "pp",
                    "sparkline": roe_spark[-9:],
                    "sources": sources,
                })

    return visuals


def _format_citations(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "doc": f"LK {h['ticker']} {h['period']}",
            "filing_id": h["filing_id"],
            "ticker": h["ticker"],
            "period": h["period"],
            "page": h["page_pdf"],
            "pdf_uri": h["pdf_uri"],
            "chunk_id": h["chunk_id"],
            "excerpt": h["text"],
            "score": h["score"],
        }
        for h in hits
    ]


def _clean_history(history: list[ChatHistoryItem]) -> list[ChatHistoryItem]:
    out: list[ChatHistoryItem] = []
    for item in history[-6:]:
        clean = sanitize_user_text(item.content)
        redacted, _ = redact_pii(clean)
        if item.role in ("user", "assistant") and redacted:
            out.append(ChatHistoryItem(role=item.role, content=redacted))
    return out


def _safe_hydrate(body: ChatBody, *, clean_question: str | None = None, clean_history: list[dict[str, str]] | None = None) -> HydratedContext:
    q_text = clean_question if clean_question is not None else body.question
    hist = clean_history if clean_history is not None else [{"role": h.role, "content": h.content} for h in body.history]
    try:
        return hydrate_context(
            q_text,
            calc=state.calc,
            retriever=state.retriever,
            history=hist,
            what_if_inputs=body.what_if_inputs,
            calk_limit=body.calk_limit,
        )
    except Exception as exc:
        # Graceful fallback if Qdrant is temporarily offline: hydrate numeric DuckDB facts without CALK.
        ctx = hydrate_context(
            q_text,
            calc=state.calc,
            retriever=None,
            history=hist,
            what_if_inputs=body.what_if_inputs,
            calk_limit=body.calk_limit,
        )
        ctx.warnings.append(f"Pencarian CALK tidak aktif ({type(exc).__name__}); jawaban memakai angka teraudit XBRL.")
        return ctx


_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:halo+|hai+|hello+|hi+|hey+|selamat\s+(?:pagi|siang|sore|malam)|"
    r"terima\s+kasih|makasih|thanks?|thank\s+you|oke+|ok|sip|mantap)[\s!.,?~]*$",
    re.IGNORECASE,
)


def _is_casual_greeting(text: str) -> bool:
    return bool(_CASUAL_GREETING_RE.match(text or ""))


def _build_messages(ctx: HydratedContext, history: list[ChatHistoryItem]) -> list[ChatMessage]:
    msgs = [ChatMessage(role="system", content=ANALYST_SYSTEM_PROMPT)]
    for item in _clean_history(history):
        msgs.append(ChatMessage(role=item.role, content=item.content))
    msgs.append(ChatMessage(role="user", content=build_evidence_prompt(ctx, human_labels=True)))
    return msgs


def _build_greeting_messages(question: str) -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content=ANALYST_SYSTEM_PROMPT),
        ChatMessage(role="user", content=question.strip()),
    ]


_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}$")

_KNOWN_CHAT_MODELS: dict[str, dict[str, str]] = {
    "qwen3:8b": {
        "label": "Qwen3 8B",
        "badge": "Default · Analis",
        "description": "Analisis menyeluruh, tabel sektor, dan narasi natural",
    },
    "qwen3:8b-b5": {
        "label": "Qwen3 8B QLoRA",
        "badge": "Fine-tuned B5",
        "description": "Adapter QLoRA 4-bit terlatih fakta teraudit & respons ringkas",
    },
}


def _resolve_requested_model(requested: str | None) -> str | None:
    if requested is None:
        return None
    clean = requested.strip()
    if not clean:
        return None
    if not _MODEL_NAME_RE.fullmatch(clean):
        raise HTTPException(status_code=422, detail="Nama model tidak valid.")
    return clean


def _format_model_options(installed: list[str], default_model: str) -> list[dict[str, Any]]:
    seen: list[str] = []
    for name in [default_model, *installed]:
        if not name or "embed" in name.lower():
            continue
        if name not in seen:
            seen.append(name)
    options: list[dict[str, Any]] = []
    for mid in seen:
        meta = _KNOWN_CHAT_MODELS.get(mid)
        options.append({
            "id": mid,
            "label": meta["label"] if meta else mid,
            "badge": meta["badge"] if meta else ("Default" if mid == default_model else "Model Server"),
            "description": meta["description"] if meta else "Model tersedia pada endpoint server aktif",
            "is_default": mid == default_model,
        })
    return options


def _probe_llm_server() -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect active LLM endpoint (/api/tags or health_check) and build UI server snapshot."""
    settings = getattr(state.llm, "settings", None)
    default_model = getattr(settings, "chat_model", "qwen3:8b") or "qwen3:8b"
    embed_model = getattr(settings, "embed_model", "qwen3-embedding:0.6b") or "qwen3-embedding:0.6b"
    direct_mode = not _auto_wake_enabled()
    installed: list[str] = []

    if settings is not None:
        base_url = settings.base_url
        try:
            headers = {"Authorization": f"Bearer {settings.api_key}"} if getattr(settings, "api_key", "") else {}
            with httpx.Client(base_url=base_url, headers=headers, timeout=3.0) as probe:
                resp = probe.get("/api/tags")
                resp.raise_for_status()
                installed = [
                    str(m.get("name"))
                    for m in resp.json().get("models", [])
                    if isinstance(m, dict) and m.get("name")
                ]
                ollama_status: dict[str, Any] = {
                    "ok": True,
                    "base_url": base_url,
                    "chat_model_ready": default_model in installed,
                    "embed_model_ready": embed_model in installed,
                    "installed_models": installed,
                }
        except Exception as exc:
            ollama_status = {
                "ok": False,
                "base_url": base_url,
                "error": str(exc),
                "installed_models": [],
            }
    else:
        ollama_status = state.llm.health_check()
        base_url = str(ollama_status.get("base_url") or "local-provider")
        raw_models = ollama_status.get("models")
        if isinstance(raw_models, list):
            installed = [str(m) for m in raw_models if m]

    ok = bool(ollama_status.get("ok"))
    options = _format_model_options(installed, default_model)
    hide_host = read_bool_config("IDX_PUBLIC_MODE", False, dotenv_path=_ENV_PATH) or read_bool_config(
        "IDX_HIDE_INTERNAL_HOSTS", True, dotenv_path=_ENV_PATH
    )
    raw_host = base_url.replace("https://", "").replace("http://", "").split("/")[0]
    host_label = "server-aktif" if hide_host else raw_host
    mode = "direct" if direct_mode else "kaggle"
    if not ok and "error" in ollama_status:
        ollama_status["error"] = "Koneksi model bahasa gagal" if hide_host else scrub_output_leakage(str(ollama_status["error"]))
    if "base_url" in ollama_status and hide_host:
        ollama_status.pop("base_url", None)
    server_info = {
        "mode": mode,
        "connected": ok,
        "label": "QWEN terhubung" if ok else "QWEN terputus",
        "detail": (
            (f"{len(options)} model siap" if hide_host else f"{len(options)} model siap di {host_label}")
            if ok
            else (str(ollama_status.get("error")) or "Server model tidak dapat dijangkau")
        ),
        "host": host_label,
        "default_model": default_model,
        "models": options,
    }
    return ollama_status, server_info


@app.get("/api/health")
def health() -> dict[str, Any]:
    ollama_status, server_info = _probe_llm_server()
    return {
        "duckdb_ready": DEFAULT_TARGET_DB.exists(),
        "ollama": ollama_status,
        "server": server_info,
        "kaggle": state.kaggle.snapshot(),
    }


def _short_company_name(full_name: str) -> str:
    """Strip legal prefix/suffix ('PT', '(Persero)', 'Tbk') cleanly for compact sidebar labels."""
    clean = re.sub(r"^\s*PT\s+", "", (full_name or "").strip(), flags=re.IGNORECASE)
    clean = re.sub(r"\s*\(Persero\)\s*", " ", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s+Tbk\.?\s*$", "", clean, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", clean).strip(" .")


def _local_logo_path(ticker: str) -> str | None:
    if not LOGOS_DIR.is_dir():
        return None
    for ext in ("svg", "png"):
        if (LOGOS_DIR / f"{ticker}.{ext}").is_file():
            return f"/logos/{ticker}.{ext}"
    return None


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    if state._overview_cache is not None:
        return state._overview_cache

    issuers: list[dict[str, Any]] = []
    all_periods: list[str] = []
    missing_logos: list[str] = []
    missing_metadata: list[dict[str, str]] = []
    roe_pp_anomalies: list[dict[str, Any]] = []
    missing_roe_yoy_tickers: list[str] = []

    for tk in sorted(ISSUER_PROFILES):
        prof = get_issuer_profile(tk)
        periods = state.calc.list_available_periods(tk)
        latest = periods[-1] if periods else None
        if latest:
            all_periods.append(latest)

        full_name = ENTITY_NAMES.get(tk, "")
        short_name = _short_company_name(full_name)
        sector = prof.idx_sector
        logo_path = _local_logo_path(tk)
        if not logo_path:
            missing_logos.append(tk)
        if not sector or sector == "Unknown" or not short_name:
            missing_metadata.append({"ticker": tk, "sector": sector, "short_name": short_name})

        if latest:
            b = state.calc.build_fact_bundle(tk, latest, include_peers=False, include_history=True)
            by_id = {m["metric_id"]: m for m in b["metrics"]}
            roe_m = by_id.get("bank.roe_parent") or by_id.get("nonfin.roe_parent")
            if roe_m and roe_m.get("value") is not None:
                hist = {
                    h["period"]: h["value"]
                    for h in roe_m.get("historical_series", [])
                    if h.get("value") is not None
                }
                yr, qtr = latest.split("-", 1)
                prev_p = f"{int(yr) - 1}-{qtr}" if yr.isdigit() else ""
                if prev_p and prev_p in hist:
                    roe_cur_pct = round(roe_m["value"] * 100.0, 2)
                    roe_prev_pct = round(hist[prev_p] * 100.0, 2)
                    diff_pp = round(roe_cur_pct - roe_prev_pct, 2)
                    if abs(diff_pp) > 10.0:
                        roe_pp_anomalies.append({
                            "ticker": tk,
                            "period": latest,
                            "prev_period": prev_p,
                            "roe_prev_pct": roe_prev_pct,
                            "roe_curr_pct": roe_cur_pct,
                            "delta_pp": diff_pp,
                        })
                else:
                    missing_roe_yoy_tickers.append(tk)
            else:
                missing_roe_yoy_tickers.append(tk)

        issuers.append({
            "ticker": tk,
            "name": full_name or tk,
            "short_name": short_name,
            "sector": sector,
            "latest_period": latest,
            "logo_path": logo_path,
        })

    global_latest_period = max(all_periods) if all_periods else "-"
    stale_period_issuers = [
        {"ticker": it["ticker"], "latest_period": it["latest_period"], "expected_period": global_latest_period}
        for it in issuers
        if it["latest_period"] != global_latest_period
    ]

    if stale_period_issuers:
        validation_logger.warning(
            "Data periode belum terbaru (global %s): %s",
            global_latest_period,
            ", ".join(f"{s['ticker']}={s['latest_period']}" for s in stale_period_issuers),
        )
    if missing_metadata:
        validation_logger.warning("Emiten dengan sektor/nama pendek kosong: %s", missing_metadata)
    if roe_pp_anomalies:
        validation_logger.warning(
            "Anomali perubahan ROE |YoY| > 10 pp: %s",
            "; ".join(
                f"{a['ticker']} ({a['prev_period']} {a['roe_prev_pct']:.1f}% -> {a['period']} {a['roe_curr_pct']:.1f}%, {a['delta_pp']:+.1f} pp)"
                for a in roe_pp_anomalies
            ),
        )
    if missing_logos:
        validation_logger.warning(
            "Logo lokal tidak ditemukan (%d/%d) memakai fallback monogram: %s",
            len(missing_logos),
            len(issuers),
            ", ".join(missing_logos),
        )

    db_mtime = (
        datetime.fromtimestamp(DEFAULT_TARGET_DB.stat().st_mtime)
        if DEFAULT_TARGET_DB.exists()
        else datetime.now()
    )
    months_id = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    updated_at = f"{db_mtime.day} {months_id[db_mtime.month - 1]} {db_mtime.year}"

    payload = {
        "issuers": issuers,
        "coverage": {
            "issuer_count": len(issuers),
            "latest_period": global_latest_period,
            "updated_at": updated_at,
            "updated_iso": db_mtime.date().isoformat(),
        },
        "validation": {
            "stale_period_issuers": stale_period_issuers,
            "missing_metadata_issuers": missing_metadata,
            "roe_pp_anomalies": roe_pp_anomalies,
            "missing_roe_yoy_tickers": missing_roe_yoy_tickers,
            "missing_logos": missing_logos,
        },
    }
    state._overview_cache = payload
    return payload


@app.get("/api/coverage")
def coverage() -> dict[str, Any]:
    ov = overview()
    return {
        "coverage": ov["coverage"],
        "validation": ov["validation"],
    }


def _require_kaggle_admin(request: Request) -> None:
    if read_bool_config("IDX_DISABLE_KAGGLE_ENDPOINTS", False, dotenv_path=_ENV_PATH):
        raise HTTPException(status_code=403, detail="Kontrol sesi GPU dinonaktifkan pada mode publik.")
    admin_tok = read_config_value("IDX_ADMIN_TOKEN", "", dotenv_path=_ENV_PATH)
    if admin_tok:
        bearer = request.headers.get("authorization", "")
        raw_tok = bearer[7:].strip() if bearer.lower().startswith("bearer ") else request.headers.get("x-idx-admin-token")
        if not verify_secret_header(raw_tok, admin_tok):
            raise HTTPException(status_code=403, detail="Akses kontrol admin ditolak.")


@app.get("/api/kaggle/status")
def kaggle_status(remote: bool = Query(default=False)) -> dict[str, Any]:
    _, server_info = _probe_llm_server()
    if not _auto_wake_enabled() or read_bool_config("IDX_DISABLE_KAGGLE_ENDPOINTS", False, dotenv_path=_ENV_PATH):
        snap = state.kaggle.snapshot()
        return {
            "status": "connected" if server_info["connected"] else "disconnected",
            "configured": False,
            "session": snap,
            "server": server_info,
        }
    snap = state.kaggle.refresh_liveness()
    if remote:
        rem = get_kaggle_status(PROJECT_ROOT / ".env")
        if rem.get("status") in ("complete", "error", "cancel") and snap.get("state") == "ready":
            state.kaggle.mark_disconnected("Sesi GPU Kaggle telah selesai.")
            snap = state.kaggle.snapshot()
        return {**rem, "session": snap, "server": server_info}
    return {"status": snap["state"], "session": snap, "server": server_info}


@app.post("/api/kaggle/wake")
def kaggle_wake(request: Request) -> dict[str, Any]:
    _require_kaggle_admin(request)
    try:
        snap = state.kaggle.ensure_started_async(force_push=True)
        return {
            "triggered": True,
            "status": snap["state"],
            "message": "Menyalakan sesi GPU Kaggle; URL tunnel otomatis tersinkron dalam ~1,5-2,5 menit.",
            "session": snap,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=scrub_output_leakage(str(exc))) from exc


@app.post("/api/kaggle/shutdown")
def kaggle_shutdown(request: Request) -> dict[str, Any]:
    _require_kaggle_admin(request)
    res = state.kaggle.shutdown()
    return {**res, "session": state.kaggle.snapshot()}


@app.post("/api/chat")
def chat_sync(body: ChatBody) -> dict[str, Any]:
    req_model = _resolve_requested_model(body.model)
    scr = screen_user_query(body.question, what_if_inputs=body.what_if_inputs, calk_limit=body.calk_limit)
    if not scr.allowed and body.what_if_inputs is not None and scr.violation_type == "tool_misuse":
        raise HTTPException(status_code=422, detail=scr.refusal_message)
    if not scr.allowed:
        return {
            "answer": scr.refusal_message or "Permintaan ditolak oleh guardrail sistem.",
            "visuals": [],
            "citations": [],
            "warnings": [w for w in [scr.blocked_reason, *scr.warnings] if w],
            "active_ticker": None,
            "tickers": [],
            "period": None,
        }

    if not state._chat_slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Antrean model AI sedang sibuk, silakan coba beberapa detik lagi.")

    try:
        if (
            os.getenv("IDX_NO_AUTO_WAKE") != "1"
            and hasattr(state.llm, "update_base_url")
            and not state.kaggle.is_ready()
        ):
            snap = state.kaggle.wait_until_ready(timeout=420.0)
            if not snap["ready"] and snap["state"] == "error":
                raise HTTPException(status_code=503, detail=scrub_output_leakage(str(snap["detail"])))

        clean_hist = _clean_history(body.history)
        if _is_casual_greeting(scr.sanitized_question):
            resp = state.llm.chat(
                ChatRequest(
                    messages=_build_greeting_messages(scr.sanitized_question),
                    model=None,
                    temperature=0.2,
                    max_tokens=256,
                )
            )
            return {
                "answer": scrub_output_leakage(resp.content),
                "visuals": [],
                "citations": [],
                "warnings": scr.warnings,
                "active_ticker": None,
                "tickers": [],
                "period": None,
                "model": resp.model,
            }

        ctx = _safe_hydrate(
            body,
            clean_question=scr.sanitized_question,
            clean_history=[{"role": h.role, "content": h.content} for h in clean_hist],
        )
        if scr.warnings:
            ctx.warnings = list(dict.fromkeys([*ctx.warnings, *scr.warnings]))
        resp = state.llm.chat(
            ChatRequest(
                messages=_build_messages(ctx, clean_hist),
                model=req_model,
                temperature=0.1,
                max_tokens=3072,
            )
        )
        return {
            "answer": scrub_output_leakage(resp.content),
            "visuals": _to_visual_blocks(ctx),
            "citations": _format_citations(ctx.calk_hits),
            "warnings": ctx.warnings,
            "active_ticker": ctx.tickers[0] if len(ctx.tickers) == 1 else (ctx.tickers[0] if ctx.tickers else None),
            "tickers": ctx.tickers,
            "period": ctx.period,
            "model": resp.model,
        }
    except HTTPException:
        raise
    except Exception as exc:
        validation_logger.warning("Chat sync gagal: %s", scrub_output_leakage(str(exc)))
        raise HTTPException(status_code=503, detail="Layanan model bahasa sedang tidak dapat dijangkau.") from exc
    finally:
        state._chat_slots.release()


@app.post("/api/chat/stream")
def chat_stream(request: Request, body: ChatBody) -> StreamingResponse:
    req_model = _resolve_requested_model(body.model)
    scr = screen_user_query(body.question, what_if_inputs=body.what_if_inputs, calk_limit=body.calk_limit)
    if not scr.allowed and body.what_if_inputs is not None and scr.violation_type == "tool_misuse":
        raise HTTPException(status_code=422, detail=scr.refusal_message)

    slot_acquired = False
    queue_ahead = 0
    if scr.allowed:
        slot_acquired = state._chat_slots.acquire(blocking=False)
        if not slot_acquired:
            raise HTTPException(
                status_code=429,
                detail="Antrean model AI sedang sibuk, silakan coba beberapa detik lagi.",
            )
        with state._active_chat_lock:
            queue_ahead = state._active_chats
            state._active_chats += 1
    queue_busy = queue_ahead > 0

    cancel_event = threading.Event()
    if body.stream_id and scr.allowed:
        with state._active_chat_lock:
            state._stream_cancels[body.stream_id] = cancel_event

    managed_wake = _auto_wake_enabled() and hasattr(state.llm, "update_base_url")
    cur_snap = state.kaggle.snapshot()
    is_waking = scr.allowed and managed_wake and cur_snap["state"] in ("checking", "waking", "idle") and not state.kaggle.is_ready()

    async def gen():
        def sse(event: str, data: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        try:
            # Open SSE headers immediately before DB/Qdrant hydration or Kaggle wake.
            yield ": open\n\n"

            if not scr.allowed:
                yield sse("meta", {
                    "tickers": [],
                    "active_ticker": None,
                    "period": None,
                    "has_visuals": False,
                    "visual_count": 0,
                    "warnings": [w for w in [scr.blocked_reason, *scr.warnings] if w],
                    "kaggle_waking": False,
                    "queue_busy": False,
                    "queue_ahead": 0,
                })
                yield sse("delta", {"text": scr.refusal_message or "Permintaan ditolak oleh guardrail sistem."})
                yield sse("visuals", {"visuals": [], "citations": []})
                yield sse("done", {"ok": True})
                return

            clean_hist = _clean_history(body.history)
            is_greeting = _is_casual_greeting(scr.sanitized_question)
            if is_greeting:
                visuals = []
                citations = []
                messages = _build_greeting_messages(scr.sanitized_question)
                yield sse("meta", {
                    "tickers": [],
                    "active_ticker": None,
                    "period": None,
                    "has_visuals": False,
                    "visual_count": 0,
                    "warnings": scr.warnings,
                    "kaggle_waking": is_waking,
                    "queue_busy": queue_busy,
                    "queue_ahead": queue_ahead,
                })
            else:
                ctx = await asyncio.to_thread(
                    _safe_hydrate,
                    body,
                    clean_question=scr.sanitized_question,
                    clean_history=[{"role": h.role, "content": h.content} for h in clean_hist],
                )
                if scr.warnings:
                    ctx.warnings = list(dict.fromkeys([*ctx.warnings, *scr.warnings]))
                visuals = _to_visual_blocks(ctx)
                citations = _format_citations(ctx.calk_hits)
                messages = _build_messages(ctx, clean_hist)

                yield sse("meta", {
                    "tickers": ctx.tickers,
                    "active_ticker": ctx.tickers[0] if ctx.tickers else None,
                    "period": ctx.period,
                    "has_visuals": len(visuals) > 0,
                    "visual_count": len(visuals),
                    "warnings": ctx.warnings,
                    "kaggle_waking": is_waking,
                    "queue_busy": queue_busy,
                    "queue_ahead": queue_ahead,
                })

            if managed_wake and not state.kaggle.is_ready():
                if state.kaggle.snapshot()["state"] == "idle":
                    state.kaggle.ensure_started_async()
                deadline = 420.0
                waited = 0.0
                while not state.kaggle.is_ready() and waited < deadline:
                    if await request.is_disconnected():
                        return
                    snap = state.kaggle.snapshot()
                    if snap["state"] == "error":
                        yield sse("error", {"message": "Gagal menyalakan server GPU."})
                        return
                    yield ": keepalive\n\n"
                    await asyncio.to_thread(state.kaggle._ready_event.wait, 3.0)
                    waited += 3.0
                if not state.kaggle.is_ready():
                    yield sse("error", {"message": "Server GPU belum merespons dalam batas waktu."})
                    return

            loop = asyncio.get_running_loop()
            ev_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            chat_req = ChatRequest(
                messages=messages,
                model=None if is_greeting else req_model,
                temperature=0.2 if is_greeting else 0.1,
                max_tokens=256 if is_greeting else 3072,
            )

            def _produce() -> None:
                stream_it = None
                try:
                    if isinstance(state.llm, OllamaClient):
                        stream_it = state.llm.stream_chat(chat_req, cancel_event=cancel_event)
                    else:
                        stream_it = state.llm.stream_chat(chat_req)
                    for ev in stream_it:
                        if cancel_event.is_set():
                            break
                        loop.call_soon_threadsafe(ev_queue.put_nowait, ("ev", ev))
                    loop.call_soon_threadsafe(ev_queue.put_nowait, ("end", None))
                except Exception as exc:
                    loop.call_soon_threadsafe(ev_queue.put_nowait, ("err", exc))
                finally:
                    if stream_it is not None and hasattr(stream_it, "close"):
                        try:
                            stream_it.close()
                        except Exception:
                            pass

            prod_thread = threading.Thread(target=_produce, daemon=True, name="llm-stream")
            prod_thread.start()

            last_keepalive = time.monotonic()
            while True:
                if cancel_event.is_set() or await request.is_disconnected():
                    cancel_event.set()
                    return
                try:
                    kind, val = await asyncio.wait_for(ev_queue.get(), timeout=0.3)
                except asyncio.TimeoutError:
                    if time.monotonic() - last_keepalive >= 5.0:
                        yield ": keepalive\n\n"
                        last_keepalive = time.monotonic()
                    continue
                if kind == "ev":
                    if val.kind == "content" and val.delta:
                        yield sse("delta", {"text": val.delta})
                        last_keepalive = time.monotonic()
                elif kind == "err":
                    exc = val
                    if "Cannot reach Ollama" in str(exc) or "Stream connection failed" in str(exc) or "HTTP 530" in str(exc):
                        state.kaggle.mark_disconnected("Koneksi ke GPU Kaggle terputus.")
                    validation_logger.warning("Chat stream gagal: %s", scrub_output_leakage(str(exc)))
                    yield sse("error", {"message": "Gagal memproses jawaban model bahasa. Silakan coba beberapa saat lagi."})
                    return
                elif kind == "end":
                    break

            yield sse("visuals", {"visuals": visuals, "citations": citations})
            yield sse("done", {"ok": True})
        finally:
            cancel_event.set()
            if body.stream_id:
                with state._active_chat_lock:
                    state._stream_cancels.pop(body.stream_id, None)
            if slot_acquired:
                with state._active_chat_lock:
                    state._active_chats = max(0, state._active_chats - 1)
                state._chat_slots.release()

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/chat/cancel")
def chat_cancel(body: CancelBody) -> dict[str, Any]:
    with state._active_chat_lock:
        ev = state._stream_cancels.get(body.stream_id)
    if ev is not None:
        ev.set()
    return {"ok": True, "cancelled": ev is not None}


def _resolve_local_pdf_path(raw_path: str | None) -> Path | None:
    """Resolve stored Windows/local corpus paths portably under PROJECT_ROOT."""
    if not raw_path:
        return None
    direct = Path(raw_path)
    if direct.is_file():
        return direct
    norm = raw_path.replace("\\", "/")
    for marker in ("hasil_41_emiten_2022_2024/", "Financial_Statement_2025_Q2/"):
        idx = norm.lower().find(marker.lower())
        if idx >= 0:
            candidate = PROJECT_ROOT / Path(*norm[idx:].split("/"))
            if candidate.is_file():
                return candidate
    return None


@app.get("/api/evidence/{filing_id}/{page_pdf}")
def get_evidence(filing_id: str, page_pdf: int, excerpt: str | None = Query(default=None)) -> dict[str, Any]:
    ok, err, _ = validate_tool_call_args(filing_id=filing_id, page_pdf=page_pdf)
    if not ok:
        raise HTTPException(status_code=400, detail=err)
    if not DEFAULT_SOURCE_DB.is_file():
        raise HTTPException(
            status_code=503,
            detail="Database bukti halaman (indofundamental.duckdb) belum tersedia. Jalankan python scripts/setup_data.py.",
        )
    con = duckdb.connect(str(DEFAULT_SOURCE_DB), read_only=True)
    try:
        filing = con.execute(
            "SELECT filing_id, ticker, period, sector, period_end, pdf_path, sha256 FROM corpus.filings WHERE filing_id = ?",
            [filing_id],
        ).fetchone()
        if not filing:
            raise HTTPException(status_code=404, detail=f"Filing {filing_id} tidak ditemukan")
        blocks = con.execute(
            """
            SELECT b.text, b.order_on_page
            FROM corpus.text_blocks b
            WHERE b.filing_id = ? AND b.page_pdf = ?
            ORDER BY b.order_on_page ASC
            """,
            [filing_id, page_pdf],
        ).fetchall()
    finally:
        con.close()

    fid, ticker, period, sector, pend, pdf_path, sha = filing
    full_page_text = "\n\n".join(r[0] for r in blocks if r[0])
    return {
        "doc": f"LK {ticker} {period}",
        "filing_id": fid,
        "ticker": ticker,
        "company_name": ENTITY_NAMES.get(ticker, ticker),
        "period": period,
        "sector": sector,
        "period_end": str(pend),
        "page": page_pdf,
        "sha256": sha,
        "excerpt": excerpt or "",
        "page_text": full_page_text,
        "pdf_url": f"/api/pdf/{fid}#page={page_pdf}",
    }


@app.get("/api/pdf/{filing_id}")
def get_pdf(filing_id: str) -> FileResponse:
    ok, err, _ = validate_tool_call_args(filing_id=filing_id)
    if not ok:
        raise HTTPException(status_code=400, detail=err)
    if not DEFAULT_SOURCE_DB.is_file():
        raise HTTPException(
            status_code=503,
            detail="Database bukti PDF (indofundamental.duckdb) belum tersedia. Jalankan python scripts/setup_data.py.",
        )
    con = duckdb.connect(str(DEFAULT_SOURCE_DB), read_only=True)
    try:
        row = con.execute("SELECT pdf_path FROM corpus.filings WHERE filing_id = ?", [filing_id]).fetchone()
    finally:
        con.close()
    resolved = _resolve_local_pdf_path(row[0] if row else None)
    if resolved is None:
        raise HTTPException(status_code=404, detail="Berkas PDF tidak ditemukan di repositori lokal.")
    return FileResponse(resolved, media_type="application/pdf", filename=resolved.name)
