"""Context-aware evidence hydration, CALK bridge, and chart builder for IndoFundamental."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

from calc_engine import (
    DEFAULT_TARGET_DB,
    FinancialCalculator,
    ISSUER_PROFILES,
    METRIC_SPECS,
    STATUS_HELD_SOURCE_CONFLICT,
    STATUS_OK,
    STATUS_PROXY_USED,
    get_issuer_profile,
    get_sector_priority,
)
from rag_pipeline.calk_retriever import CalkHit, CalkRetriever

# Common natural-language aliases for IDX tickers. Keep short/English-word tokens strict.
TICKER_ALIASES: dict[str, str] = {
    "bca": "BBCA",
    "bri": "BBRI",
    "mandiri": "BMRI",
    "bank mandiri": "BMRI",
    "bni": "BBNI",
    "btn": "BBTN",
    "bsi": "BRIS",
    "bank syariah indonesia": "BRIS",
    "btpn syariah": "BTPS",
    "telkom": "TLKM",
    "xl": "EXCL",
    "xl axiata": "EXCL",
    "mitratel": "MTEL",
    "tower bersama": "TBIG",
    "sarana menara": "TOWR",
    "bsde": "BSDE",
    "bsd": "BSDE",
    "sinarmas land": "BSDE",
    "pakuwon": "PWON",
    "ciputra": "CTRA",
    "summarecon": "SMRA",
    "alfamart": "AMRT",
    "alfamidi": "MIDI",
    "kalbe": "KLBF",
    "kalbe farma": "KLBF",
    "sido": "SIDO",
    "sido muncul": "SIDO",
    "indofood": "INDF",
    "icbp": "ICBP",
    "mayora": "MYOR",
    "unilever": "UNVR",
    "adaro": "ADRO",
    "itmg": "ITMG",
    "astra": "ASII",
    "united tractors": "UNTR",
    "antam": "ANTM",
    "vale": "INCO",
    "amman": "AMMN",
    "merdeka": "MDKA",
    "goto": "GOTO",
    "bukalapak": "BUKA",
    "ace hardware": "ACES",
    "aspirasi hidup": "ACES",
    "mitra adiperkasa": "MAPI",
    "astra otoparts": "AUTO",
    "siloam": "SILO",
    "hermina": "HEAL",
    "mitra keluarga": "MIKA",
}

_PERIOD_QN_YEAR_RE = re.compile(r"\b(?:q([1-4])[- /]*(202[2-5])|(202[2-5])[- /]*q([1-4]))\b", re.I)
_PERIOD_FY_RE = re.compile(r"\b(?:fy|tahun)\s*(202[2-5])\b", re.I)
_YEAR_RE = re.compile(r"(?<!\d)(202[2-5])(?!\d)")
_MULTI_YEAR_MARKERS = (
    "tahun ke tahun", "antar tahun", "lintas tahun", "tiap tahun", "setiap tahun",
    "per tahun", "dari tahun", "multi tahun", "3 tahun", "beberapa tahun",
    "year on year", "year-on-year",
)
_ANNUAL_COMPARE_VERBS = (
    "banding", "perbandingan", "perkembangan", "tren", "trend", "kinerja", "pertumbuhan",
)

_ANAPHORA_MARKERS = (
    "emiten ini", "emiten itu", "emiten tersebut", "bank ini", "bank itu", "bank tersebut",
    "perusahaan ini", "perusahaan itu", "dibanding", "bandingkan", "tambah ", "kalau ",
    "bagaimana dengan ", "gimana dengan", "bagaimana kalau", "terus ", "trennya", "historisnya",
    "labanya", "rasionya", "marginnya", "kasnya", "roenya", "roe-nya", "nimnya", "cirnya",
    "casanya", "dernya", "asetnya", "utangnya", "kinerjanya", "pendapatannya", "cfonya", "cfo-nya",
    "mending", "lebih baik", "lebih bagus", "lebih menarik", "lebih unggul", "pilih mana",
    "menang mana", "keduanya", "masing-masing", "mereka", "kesimpulan", "prospek", "investasi",
    "investment", "thesis", "tesis", "valuasi", "rasio lain", "rasio keuangan", "pertumbuhan",
    "likuiditas", "struktur modal", "strategi", "profitabilitas", "efisiensi", "solvabilitas",
    "lanjutkan", "selain itu", "detailnya",
)
_PURE_DEFINITION_RE = re.compile(
    r"^\s*(?:sebenarnya\s+)?(?:apa\s+itu|apa\s+beda(?:nya)?|pengertian|definisi|arti\s+dari|rumus|cara\s+menghitung)\b|\b(?:itu\s+apa(?:\s+sih)?)\s*\??\s*$",
    re.I,
)
_TREND_MARKERS = ("tren", "trend", "historis", "perkembangan", "antar kuartal", "kuartal", "riwayat")
_ANALYSIS_MARKERS = ("thesis", "tesis", "analisis", "analisa", "bedah", "komprehensif", "kesehatan")
_EXPLICIT_CHART_MARKERS = ("grafik", "chart", "visual", "plot", "diagram")
_PURE_QUALITATIVE_MARKERS = ("kebijakan akuntansi", "akta ", "auditor", "jaminan utang", "pihak berelasi")
_SPECIFIC_CALK_TOPICS_RE = re.compile(
    r"\b(?:npl|npf|car|kpmm|akad|syariah|persediaan|covenant|utang|obligasi|pinjaman|sewa|"
    r"segmen|capex|kontrak|prapenjualan|pra-penjualan|pajak|berelasi|valuta|kurs|hedging|"
    r"lindung\s+nilai|hibah|entitas\s+anak|kebijakan\s+akuntansi|cadangan|ckpn|dividen|"
    r"penjaminan|ibor|jibor|indonia|kredit\s+bermasalah|modal\s+inti)\b",
    re.I,
)
_SECTOR_CALK_PROBES: dict[str, str] = {
    "bank_conventional": "rasio NPL NPF non performing loan kredit bermasalah KPMM CAR modal minimum Catatan 51",
    "bank_syariah": "rasio NPF NPL pembiayaan bermasalah KPMM CAR akad bagi hasil modal minimum",
    "telco_operators": "informasi segmen operasi pendapatan seluler data menara belanja modal",
    "telco_towers": "informasi segmen penyewa sewa menara kontrak jangka panjang belanja modal",
    "property_dev": "informasi segmen pendapatan berulang prapenjualan persediaan tanah liabilitas kontrak",
    "coal_mining": "informasi segmen penjualan ekspor volume produksi beban pokok royalti",
    "metals_nickel": "informasi segmen penjualan nikel emas volume produksi beban pokok hilirisasi",
}
_DEFAULT_SECTOR_CALK_PROBE = "informasi segmen penjualan bersih pendapatan beban pokok biaya operasional"


def _dedupe_calk_hits(hits: list[CalkHit], limit: int) -> list[CalkHit]:
    seen_pages: set[tuple[str, int]] = set()
    seen_snippets: set[str] = set()
    out: list[CalkHit] = []
    for h in hits:
        page_key = (h.filing_id, int(h.page_pdf))
        snip = re.sub(r"\W+", "", h.text.lower())[:90]
        if page_key in seen_pages or (snip and snip in seen_snippets):
            continue
        seen_pages.add(page_key)
        if snip:
            seen_snippets.add(snip)
        out.append(h)
        if len(out) >= limit:
            break
    return out


def _retrieve_calk_hits(
    question: str,
    *,
    tickers: list[str],
    period: str,
    is_multi_year: bool,
    retriever: CalkRetriever | None,
    calk_limit: int,
) -> list[CalkHit]:
    if retriever is None:
        return []
    calk_period_filter = None if is_multi_year else period

    if len(tickers) == 1:
        tk = tickers[0]
        ql = question.lower()
        wants_deep = any(m in ql for m in _ANALYSIS_MARKERS)
        if wants_deep and not _SPECIFIC_CALK_TOPICS_RE.search(ql):
            bgroup = str(get_issuer_profile(tk).business_group or "nonfin_general")
            probe = _SECTOR_CALK_PROBES.get(bgroup, _DEFAULT_SECTOR_CALK_PROBE)
            sector_hits = retriever.search(probe, ticker=tk, period=period, limit=max(calk_limit + 2, 6))
            query_hits = retriever.search(question, ticker=tk, period=period, limit=max(2, calk_limit))
            merged = _dedupe_calk_hits([*sector_hits, *query_hits], limit=calk_limit)
            if len(merged) < calk_limit:
                fallback = retriever.search(probe, ticker=tk, period=None, limit=max(calk_limit * 2, 6))
                merged = _dedupe_calk_hits([*merged, *fallback], limit=calk_limit)
            return merged

        raw_limit = max(calk_limit * 2, 6) if calk_period_filter is None else max(calk_limit + 2, 4)
        hits = retriever.search(question, ticker=tk, period=calk_period_filter, limit=raw_limit)
        return _dedupe_calk_hits(hits, limit=calk_limit)

    per_tk_limit = max(2, calk_limit // len(tickers))
    all_hits: list[CalkHit] = []
    for tk in tickers[:4]:
        raw_limit = max(per_tk_limit * 2, 4) if calk_period_filter is None else per_tk_limit
        tk_hits = retriever.search(question, ticker=tk, period=calk_period_filter, limit=raw_limit)
        all_hits.extend(_dedupe_calk_hits(tk_hits, limit=per_tk_limit))
    return all_hits


@dataclass
class HydratedContext:
    question: str
    tickers: list[str]
    period: str | None
    kind: str  # "concept" | "single_issuer" | "comparison"
    metric_definitions: list[dict[str, Any]] = field(default_factory=list)
    facts: dict[str, Any] | None = None
    calk_hits: list[dict[str, Any]] = field(default_factory=list)
    charts: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _extract_tickers_from_text(text: str) -> list[str]:
    found: list[tuple[int, str]] = []
    seen: set[str] = set()

    # Exact 4-letter ticker matches (require uppercase for English-like words AUTO/ACES/MIDI/MAPI).
    for m in re.finditer(r"\b([A-Za-z]{4})\b", text):
        raw = m.group(1)
        up = raw.upper()
        if up not in ISSUER_PROFILES:
            continue
        if up in ("AUTO", "ACES", "MIDI", "MAPI") and raw != up:
            continue
        if up not in seen:
            seen.add(up)
            found.append((m.start(), up))

    low = text.lower()
    for alias, ticker in sorted(TICKER_ALIASES.items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(rf"\b{re.escape(alias)}\b", low):
            if ticker not in seen:
                seen.add(ticker)
                found.append((m.start(), ticker))

    found.sort(key=lambda x: x[0])
    return [tk for _, tk in found]


def resolve_tickers(question: str, history: list[dict[str, Any]] | None = None) -> list[str]:
    """Detect IDX tickers in the question, carrying over from history on follow-ups."""
    direct = _extract_tickers_from_text(question)
    q_low = question.lower()
    is_pure_def = bool(_PURE_DEFINITION_RE.search(question)) and not any(
        k in q_low for k in ("emiten ini", "bank ini", "perusahaan ini", "tersebut")
    )
    carry_needed = (not direct) or any(
        k in q_low for k in ("dibanding", "bandingkan", "tambah", "versus", " vs ")
    )
    if history and carry_needed and not is_pure_def and (direct or any(m in q_low for m in _ANAPHORA_MARKERS)):
        prev_tickers: list[str] = []
        for msg in reversed(history):
            if msg.get("role") == "user":
                prev_tickers = _extract_tickers_from_text(str(msg.get("content", "")))
                if prev_tickers:
                    break
        if not direct:
            return prev_tickers
        if len(direct) == 1 and any(k in q_low for k in ("dibanding", "banding", "tambah", "dengan ", "sama ", "vs ", "lawan ")) and prev_tickers:
            merged = list(dict.fromkeys(prev_tickers + direct))
            return merged
    return direct


def _is_multi_year_query(question: str) -> bool:
    """Detect year-to-year or multi-year comparison requests for a stock or peer group."""
    ql = question.lower()
    if len(set(_YEAR_RE.findall(question))) >= 2:
        return True
    if any(m in ql for m in _MULTI_YEAR_MARKERS):
        return True
    if ("tahunan" in ql or "yoy" in ql) and any(v in ql for v in _ANNUAL_COMPARE_VERBS):
        return True
    return False


def resolve_period(
    question: str,
    tickers: list[str],
    calc: FinancialCalculator,
    history: list[dict[str, Any]] | None = None,
) -> str | None:
    """Resolve `YYYY-QN` from question/history, anchoring multi-year queries at the latest requested period."""
    avail: list[str] = []
    if tickers:
        period_sets = [set(calc.list_available_periods(tk)) for tk in tickers]
        common = set.intersection(*period_sets) if all(period_sets) else set()
        avail = sorted(common) if common else sorted(calc.list_available_periods(tickers[0]))

    def _pick_year_anchor(year_str: str) -> str | None:
        if avail:
            fy = f"{year_str}-Q4"
            if fy in avail:
                return fy
            in_year = [p for p in avail if p.startswith(f"{year_str}-")]
            return in_year[-1] if in_year else avail[-1]
        return f"{year_str}-Q4" if int(year_str) <= 2024 else None

    for text in [question] + [str(m.get("content", "")) for m in reversed(history or []) if m.get("role") == "user"]:
        qn_matches = list(_PERIOD_QN_YEAR_RE.finditer(text))
        if qn_matches:
            quarters = [f"{m.group(2) or m.group(3)}-Q{m.group(1) or m.group(4)}" for m in qn_matches]
            if len(quarters) == 1:
                return quarters[0]
            if avail:
                in_avail = [q for q in quarters if q in avail]
                return max(in_avail) if in_avail else max(quarters)
            return max(quarters)

        years = _YEAR_RE.findall(text)
        if years:
            return _pick_year_anchor(max(years))

    return avail[-1] if avail else None


def _matching_definitions(question: str) -> list[dict[str, Any]]:
    ql = question.lower()
    hits: list[dict[str, Any]] = []
    for spec in METRIC_SPECS.values():
        short = spec.metric_id.split(".")[-1].replace("_", " ")
        tokens = set(re.findall(r"[a-z]{3,}", f"{short} {spec.title.lower()} {spec.interpretation.lower()}"))
        if any(tok in ql for tok in tokens if tok not in ("dan", "yang", "dari", "total", "bank", "ratio", "margin")):
            hits.append({
                "metric_id": spec.metric_id,
                "title": spec.title,
                "unit": spec.unit,
                "formula": spec.formula_display,
                "interpretation": spec.interpretation,
                "applicable_groups": list(spec.applicable_groups),
            })
    if not hits:
        # Broad educational query: provide concise overview of core/bank/property headline formulas.
        for mid in ("core.net_profit", "nonfin.roe_parent", "nonfin.der", "nonfin.net_der", "bank.nim_calc", "bank.cir_calc", "bank.casa_ratio", "bank.ldr_calc", "property.rnav_discount"):
            s = METRIC_SPECS[mid]
            hits.append({
                "metric_id": s.metric_id,
                "title": s.title,
                "unit": s.unit,
                "formula": s.formula_display,
                "interpretation": s.interpretation,
                "applicable_groups": list(s.applicable_groups),
            })
    return hits[:10]


def _scale_currency(values: list[float | None], currency: str | None) -> tuple[float, str]:
    valid = [abs(v) for v in values if v is not None]
    peak = max(valid) if valid else 0.0
    ccy = currency or "IDR"
    if peak >= 1e12:
        return 1e12, f"{ccy} Triliun"
    if peak >= 1e9:
        return 1e9, f"{ccy} Miliar"
    if peak >= 1e6:
        return 1e6, f"{ccy} Juta"
    return 1.0, ccy


def _format_value(val: float | None, unit: str, scale: float) -> float | None:
    if val is None:
        return None
    if unit in ("ratio_pct", "pct_growth"):
        return round(val * 100.0, 2)
    if unit == "currency_full":
        return round(val / scale, 2)
    return round(val, 2)


def _pick_comparison_metrics(question: str, available_ids: set[str], mixed_currency: bool) -> list[str]:
    ql = question.lower()
    chosen: list[str] = []
    if any(k in ql for k in ("laba", "profit", "cuan", "earnings")):
        if not mixed_currency and "core.net_profit" in available_ids:
            chosen.append("core.net_profit")
        if "core.net_profit_yoy" in available_ids:
            chosen.append("core.net_profit_yoy")
    if any(k in ql for k in ("pendapatan", "revenue", "omzet", "nii", "bunga")):
        for cand in ("bank.nii", "nonfin.revenue"):
            if not mixed_currency and cand in available_ids:
                chosen.append(cand)
        for cand in ("bank.nii_yoy", "nonfin.revenue_yoy"):
            if cand in available_ids:
                chosen.append(cand)
    if any(k in ql for k in ("margin", "gross", "operating", "net margin")):
        chosen.extend(m for m in ("nonfin.gross_margin", "nonfin.operating_margin", "nonfin.net_margin") if m in available_ids)
    if any(k in ql for k in ("efisiensi", "cir", "nim", "casa", "ldr", "roe", "roa", "kualitas")):
        chosen.extend(m for m in ("bank.nim_calc", "bank.cir_calc", "bank.casa_ratio", "bank.ldr_calc", "bank.roe_parent", "nonfin.roe_parent", "nonfin.roa") if m in available_ids)
    if any(k in ql for k in ("utang", "der", "likuiditas", "current ratio")):
        chosen.extend(m for m in ("nonfin.current_ratio", "nonfin.der", "nonfin.net_der") if m in available_ids)
    if any(k in ql for k in ("kas", "cfo", "fcf", "capex")):
        if not mixed_currency:
            chosen.extend(m for m in ("cash.cfo", "nonfin.fcf_simple") if m in available_ids)

    deduped = list(dict.fromkeys(chosen))
    if deduped:
        return deduped[:6]

    # Broad comparison default: 1 headline amount (if same currency) + key efficiency/profitability % ratios.
    defaults = [
        m for m in (
            "core.net_profit" if not mixed_currency else None,
            "bank.nim_calc", "bank.cir_calc", "bank.casa_ratio", "bank.roe_parent",
            "nonfin.operating_margin", "nonfin.net_margin", "nonfin.roe_parent",
        )
        if m and m in available_ids
    ]
    return defaults[:5]


def build_charts(
    question: str,
    *,
    kind: str,
    facts: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Generate at most 2 ChartSpec dicts only when the question actually benefits from visuals."""
    if kind == "concept" or not facts:
        return []

    ql = question.lower()
    is_multi_year = _is_multi_year_query(question)
    explicit_chart = any(m in ql for m in _EXPLICIT_CHART_MARKERS)
    wants_trend = any(m in ql for m in _TREND_MARKERS) or is_multi_year
    wants_deep = any(m in ql for m in _ANALYSIS_MARKERS)
    pure_qual = any(m in ql for m in _PURE_QUALITATIVE_MARKERS) and not explicit_chart

    if pure_qual:
        return []

    charts: list[dict[str, Any]] = []

    if kind == "comparison":
        matrix = facts.get("comparison_matrix", [])
        tickers = facts.get("tickers", [])
        mixed_ccy = bool(facts.get("mixed_currency"))
        avail_ids = {r["metric_id"] for r in matrix}
        target_ids = _pick_comparison_metrics(question, avail_ids, mixed_ccy)

        if is_multi_year and facts.get("issuers"):
            issuers_map = facts["issuers"]
            explicit_flow_kw = any(k in ql for k in ("laba", "profit", "pendapatan", "revenue", "nii", "kas", "cfo"))
            ratio_first = [
                "bank.roe_parent", "nonfin.roe_parent", "nonfin.operating_margin",
                "bank.nim_calc", "bank.cir_calc",
            ]
            trend_candidates = (
                [m for m in target_ids if not (mixed_ccy and next((r["unit"] == "currency_full" for r in matrix if r["metric_id"] == m), False))]
                + ratio_first
                + ["core.net_profit"]
                if explicit_flow_kw
                else ratio_first + target_ids + ["core.net_profit"]
            )
            for mid in dict.fromkeys(trend_candidates):
                spec = METRIC_SPECS.get(mid)
                if not spec or (mixed_ccy and spec.unit == "currency_full"):
                    continue
                per_tk_pts: dict[str, dict[str, float]] = {}
                for tk in tickers:
                    m_obj = (issuers_map.get(tk, {}).get("metrics") or {}).get(mid) or {}
                    pts = {
                        p["period"]: float(p["value"])
                        for p in m_obj.get("historical_series", [])
                        if p.get("status") in (STATUS_OK, STATUS_PROXY_USED) and p.get("value") is not None
                    }
                    if pts:
                        per_tk_pts[tk] = pts
                if len(per_tk_pts) < len(tickers):
                    continue
                common_periods = sorted(
                    set.intersection(*(set(d.keys()) for d in per_tk_pts.values()))
                )
                if len(common_periods) >= 3:
                    raw_all = [per_tk_pts[tk][p] for tk in tickers for p in common_periods]
                    first_ccy = next((issuers_map[tk].get("currency") for tk in tickers if issuers_map[tk].get("currency")), "IDR")
                    scale, unit_label = (
                        _scale_currency(raw_all, first_ccy)
                        if spec.unit == "currency_full"
                        else (1.0, "%" if spec.unit in ("ratio_pct", "pct_growth") else "x")
                    )
                    charts.append({
                        "chart_id": f"cmp_trend_{mid.replace('.', '_')}",
                        "chart_type": "line",
                        "title": f"Tren {spec.title} ({' vs '.join(tickers)})",
                        "unit": unit_label,
                        "labels": common_periods,
                        "series": [
                            {"name": tk, "data": [_format_value(per_tk_pts[tk][p], spec.unit, scale) for p in common_periods]}
                            for tk in tickers
                        ],
                        "notes": ["Mixed currency: perbandingan nominal dikecualikan."] if mixed_ccy else [],
                        "source_metrics": [mid],
                    })
                    break

        # Split currency_full charts vs percentage/multiple charts so Y-axes stay meaningful.
        curr_rows = [r for r in matrix if r["metric_id"] in target_ids and r["unit"] == "currency_full" and not r["cross_currency_warning"]]
        pct_rows = [r for r in matrix if r["metric_id"] in target_ids and r["unit"] in ("ratio_pct", "pct_growth")]
        mult_rows = [r for r in matrix if r["metric_id"] in target_ids and r["unit"] == "multiple_x"]

        if curr_rows:
            r0 = curr_rows[0]
            first_ccy = next((v.get("currency") for v in r0["values"].values() if v.get("currency")), "IDR")
            raw_vals = [r0["values"][tk].get("value") for tk in tickers]
            scale, unit_label = _scale_currency(raw_vals, first_ccy)
            notes: list[str] = []
            series_vals: list[float | None] = []
            for tk in tickers:
                cell = r0["values"][tk]
                if cell.get("status") not in (STATUS_OK, STATUS_PROXY_USED):
                    notes.append(f"{tk}: {cell.get('status')}")
                    series_vals.append(None)
                else:
                    series_vals.append(_format_value(cell.get("value"), "currency_full", scale))
            if sum(v is not None for v in series_vals) >= 2:
                charts.append({
                    "chart_id": f"cmp_{r0['metric_id'].replace('.', '_')}",
                    "chart_type": "bar",
                    "title": f"Perbandingan {r0['title']} ({facts['period']})",
                    "unit": unit_label,
                    "labels": tickers,
                    "series": [{"name": r0["title"], "data": series_vals}],
                    "notes": notes,
                    "source_metrics": [r0["metric_id"]],
                })

        ratio_rows = pct_rows if pct_rows else mult_rows
        if ratio_rows and (len(charts) == 0 or len(ratio_rows) >= 2) and (len(charts) < 2):
            unit_sym = "%" if ratio_rows[0]["unit"] in ("ratio_pct", "pct_growth") else "x"
            ratio_unit = ratio_rows[0]["unit"]
            series = []
            for tk in tickers:
                data = [
                    _format_value(r["values"][tk].get("value"), ratio_unit, 1.0)
                    if r["values"][tk].get("status") in (STATUS_OK, STATUS_PROXY_USED)
                    else None
                    for r in ratio_rows
                ]
                series.append({"name": tk, "data": data})
            charts.append({
                "chart_id": "cmp_ratios",
                "chart_type": "grouped_bar",
                "title": f"Perbandingan Rasio Kunci ({facts['period']})",
                "unit": unit_sym,
                "labels": [r["title"] for r in ratio_rows],
                "series": series,
                "notes": ["Mixed currency: metrik nominal dikecualikan dari bar chart."] if mixed_ccy else [],
                "source_metrics": [r["metric_id"] for r in ratio_rows],
            })
        return charts[:2]

    # Single issuer: only chart on explicit request, trend questions, or comprehensive analysis/thesis.
    if not (explicit_chart or wants_trend or wants_deep):
        return []

    metrics = {m["metric_id"]: m for m in facts.get("metrics", [])}
    ticker = facts["issuer"]["ticker"]
    ccy = facts["filing"]["currency"]
    sector_key = str(facts["issuer"].get("business_group") or get_issuer_profile(ticker).business_group or "nonfin_general")
    sector_cfg = get_sector_priority(sector_key)

    _SHORT_LABELS: dict[str, str] = {
        "bank.nim_calc": "NIM",
        "bank.cir_calc": "CIR",
        "bank.casa_ratio": "CASA",
        "bank.ldr_calc": "LDR",
        "bank.roe_parent": "ROE",
        "bank.roa_pretax": "ROA",
        "nonfin.gross_margin": "Gross Margin",
        "nonfin.operating_margin": "Operating Margin",
        "nonfin.net_margin": "Net Margin",
        "nonfin.roe_parent": "ROE",
        "nonfin.roa": "ROA",
        "telco.capex_to_revenue": "Capex/Rev",
        "property.inventory_to_assets": "Persediaan/Aset",
    }

    explicit_single_kw = any(
        k in ql for k in ("nim", "casa", "cir", "roe", "margin", "pendapatan", "revenue", "laba", "profit", "nii", "kas", "cfo")
    )

    # 1a. On broad deep-dive analysis without a single-metric constraint, show sector multi-line KPI trend (%).
    if wants_deep and not explicit_single_kw:
        trend_ids = tuple(sector_cfg.get("chart_trend_metrics") or ())
        per_metric_pts: dict[str, dict[str, float]] = {}
        for mid in trend_ids:
            m = metrics.get(mid)
            if not m or m.get("unit") != "ratio_pct":
                continue
            pts = {
                p["period"]: float(p["value"])
                for p in m.get("historical_series", [])
                if p.get("status") in (STATUS_OK, STATUS_PROXY_USED) and p.get("value") is not None
            }
            if len(pts) >= 3:
                per_metric_pts[mid] = pts
        if len(per_metric_pts) >= 2:
            common_p = sorted(set.intersection(*(set(d.keys()) for d in per_metric_pts.values())))
            if len(common_p) >= 3:
                charts.append({
                    "chart_id": f"sector_trend_{sector_key}",
                    "chart_type": "line",
                    "title": f"Tren Rasio Kunci {ticker} ({sector_cfg['label_id']})",
                    "unit": "%",
                    "labels": common_p,
                    "series": [
                        {
                            "name": _SHORT_LABELS.get(mid, METRIC_SPECS[mid].title),
                            "data": [_format_value(per_metric_pts[mid][p], "ratio_pct", 1.0) for p in common_p],
                        }
                        for mid in per_metric_pts
                    ],
                    "notes": list(facts["issuer"].get("comparability_notes") or []),
                    "source_metrics": list(per_metric_pts.keys()),
                })

    # 1b. Pick single metric trend if multi-line did not apply.
    explicit_flow_kw = any(k in ql for k in ("laba", "profit", "pendapatan", "revenue", "nii", "kas", "cfo"))
    preferred = (
        [
            "bank.roe_parent", "nonfin.roe_parent", "nonfin.operating_margin", "bank.nim_calc",
            "bank.cir_calc", "bank.casa_ratio", "core.net_profit", "bank.nii", "nonfin.revenue",
        ]
        if (wants_deep or is_multi_year) and not explicit_flow_kw
        else [
            "core.net_profit", "bank.nii", "nonfin.revenue", "bank.nim_calc",
            "bank.cir_calc", "bank.casa_ratio", "nonfin.operating_margin", "nonfin.roe_parent",
        ]
    )
    if "nim" in ql:
        preferred.insert(0, "bank.nim_calc")
    elif "casa" in ql:
        preferred.insert(0, "bank.casa_ratio")
    elif "cir" in ql:
        preferred.insert(0, "bank.cir_calc")
    elif "roe" in ql:
        preferred.insert(0, "nonfin.roe_parent")
        preferred.insert(0, "bank.roe_parent")
    elif "margin" in ql:
        preferred.insert(0, "nonfin.operating_margin")
    elif any(k in ql for k in ("pendapatan", "revenue")):
        preferred.insert(0, "nonfin.revenue")
    elif "laba" in ql:
        preferred.insert(0, "core.net_profit")

    if not charts:
        for mid in dict.fromkeys(preferred):
            m = metrics.get(mid)
            if not m:
                continue
            pts = [
                p for p in m.get("historical_series", [])
                if p.get("status") in (STATUS_OK, STATUS_PROXY_USED) and p.get("value") is not None and p.get("currency") == ccy
            ]
            if len(pts) >= 3:
                scale, unit_label = (
                    _scale_currency([p["value"] for p in pts], ccy)
                    if m["unit"] == "currency_full"
                    else (1.0, "%" if m["unit"] in ("ratio_pct", "pct_growth") else "x")
                )
                charts.append({
                    "chart_id": f"trend_{mid.replace('.', '_')}",
                    "chart_type": "line",
                    "title": f"Tren {m['title']} {ticker}",
                    "unit": unit_label,
                    "labels": [p["period"] for p in pts],
                    "series": [{"name": m["title"], "data": [_format_value(p["value"], m["unit"], scale) for p in pts]}],
                    "notes": list(facts["issuer"].get("comparability_notes") or []),
                    "source_metrics": [mid],
                })
                break

    # 2. Second chart on deep analysis: sector KPI vs peer median by default;
    #    cash conversion bar ONLY when cash/CFO/FCF is explicitly relevant to the question.
    cash_asked = any(k in ql for k in ("arus kas", "kualitas laba", "cfo", "fcf", "free cash flow", "konversi kas"))
    if wants_deep and len(charts) < 2 and cash_asked and "nonfin.fcf_simple" in metrics:
        np_m, cfo_m, fcf_m = metrics.get("core.net_profit"), metrics.get("cash.cfo"), metrics.get("nonfin.fcf_simple")
        if all(x and x["status"] == STATUS_OK and x["value"] is not None for x in (np_m, cfo_m, fcf_m)):
            vals = [np_m["value"], cfo_m["value"], fcf_m["value"]]
            scale, unit_label = _scale_currency(vals, ccy)
            charts.append({
                "chart_id": "cash_conversion_bar",
                "chart_type": "bar",
                "title": f"Konversi Laba ke Arus Kas {ticker} ({facts['filing']['period']})",
                "unit": unit_label,
                "labels": ["Laba Bersih", "CFO", "Free Cash Flow"],
                "series": [{"name": facts["filing"]["period"], "data": [_format_value(v, "currency_full", scale) for v in vals]}],
                "notes": ["Urutan konversi dari laba akuntansi menjadi arus kas operasi & arus kas bebas."],
                "source_metrics": ["core.net_profit", "cash.cfo", "nonfin.fcf_simple"],
                "no_winner_highlight": True,
            })
    elif wants_deep and len(charts) < 2:
        peer_ids = tuple(sector_cfg.get("chart_peer_metrics") or ())
        p_labels: list[str] = []
        issuer_vals: list[float | None] = []
        median_vals: list[float | None] = []
        used_mids: list[str] = []
        for mid in peer_ids:
            m = metrics.get(mid)
            pb = (m or {}).get("peer_benchmark") or {}
            if (
                not m
                or m.get("unit") != "ratio_pct"
                or m.get("status") not in (STATUS_OK, STATUS_PROXY_USED)
                or m.get("value") is None
                or pb.get("median") is None
            ):
                continue
            # Avoid distortion when one ratio (e.g. UNVR >100% ROE on thin equity) dwarfs 10-50% margins.
            if (abs(float(m["value"])) > 0.90 or abs(float(pb["median"])) > 0.90) and len(peer_ids) >= 3:
                continue
            p_labels.append(_SHORT_LABELS.get(mid, METRIC_SPECS[mid].title))
            issuer_vals.append(_format_value(m["value"], "ratio_pct", 1.0))
            median_vals.append(_format_value(pb["median"], "ratio_pct", 1.0))
            used_mids.append(mid)
        if len(p_labels) >= 2:
            charts.append({
                "chart_id": "sector_kpi_vs_peer",
                "chart_type": "grouped_bar",
                "title": f"Posisi Rasio Kunci {ticker} vs Median Sektor",
                "unit": "%",
                "labels": p_labels,
                "series": [
                    {"name": ticker, "values": issuer_vals, "data": issuer_vals},
                    {"name": "Median Sektor", "values": median_vals, "data": median_vals},
                ],
                "notes": [str(sector_cfg["why"])],
                "source_metrics": used_mids,
            })

    return charts[:2]


def hydrate_context(
    question: str,
    *,
    calc: FinancialCalculator | None = None,
    retriever: CalkRetriever | None = None,
    history: list[dict[str, Any]] | None = None,
    what_if_inputs: dict[str, Any] | None = None,
    calk_limit: int = 4,
) -> HydratedContext:
    """Resolve entities/period and gather only relevant calc, CALK, and visual evidence."""
    calc_obj = calc or FinancialCalculator(DEFAULT_TARGET_DB)
    tickers = resolve_tickers(question, history=history)
    period = resolve_period(question, tickers, calc_obj, history=history)

    if not tickers or not period:
        return HydratedContext(
            question=question,
            tickers=[],
            period=period,
            kind="concept",
            metric_definitions=_matching_definitions(question),
        )

    calk_hits = _retrieve_calk_hits(
        question,
        tickers=tickers,
        period=period,
        is_multi_year=_is_multi_year_query(question),
        retriever=retriever,
        calk_limit=calk_limit,
    )

    if len(tickers) == 1:
        tk = tickers[0]
        bundle = calc_obj.build_fact_bundle(
            tk,
            period,
            what_if_inputs=what_if_inputs,
            include_peers=True,
            include_history=True,
        )
        charts = build_charts(question, kind="single_issuer", facts=bundle)
        return HydratedContext(
            question=question,
            tickers=tickers,
            period=period,
            kind="single_issuer",
            facts=bundle,
            calk_hits=[asdict(h) for h in calk_hits],
            charts=charts,
            warnings=list(bundle.get("warnings") or []),
        )

    cmp_bundle = calc_obj.compare_issuers(tickers, period, include_history=_is_multi_year_query(question))

    warnings: list[str] = []
    for tk in tickers:
        prof = get_issuer_profile(tk)
        warnings.extend(prof.comparability_notes)
        if cmp_bundle["issuers"][tk]["cfo_quarantined"]:
            warnings.append(f"CFO {cmp_bundle['issuers'][tk]['filing_id']} dikarantina (held_source_conflict).")
    if cmp_bundle.get("mixed_currency"):
        warnings.append("Mata uang berbeda (USD vs IDR): jangan membandingkan nominal uang secara langsung.")

    charts = build_charts(question, kind="comparison", facts=cmp_bundle)
    return HydratedContext(
        question=question,
        tickers=tickers,
        period=period,
        kind="comparison",
        facts=cmp_bundle,
        calk_hits=[asdict(h) for h in calk_hits],
        charts=charts,
        warnings=list(dict.fromkeys(warnings)),
    )
