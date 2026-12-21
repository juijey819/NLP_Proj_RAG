"""Mode-less grounded financial analyst synthesizer powered by Ollama / MockLLMProvider."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any

from calc_engine import (
    FinancialCalculator,
    STATUS_HELD_SOURCE_CONFLICT,
    STATUS_OK,
    STATUS_PROXY_USED,
    get_issuer_profile,
    METRIC_SPECS,
    get_sector_priority,
)
from llm import ChatMessage, ChatRequest, LLMProvider, OllamaClient, OllamaSettings
from rag_pipeline.calk_retriever import CalkRetriever
from rag_pipeline.guardrails import sanitize_calk_excerpt
from rag_pipeline.hydrator import HydratedContext, hydrate_context

ANALYST_SYSTEM_PROMPT = """Kamu adalah analis riset ekuitas senior pasar modal Indonesia (BEI/PSAK) di platform IndoFundamental.

Prinsip menjawab:
1. Tulis seperti analis institusional dalam bahasa Indonesia yang mengalir, tajam, dan tidak repetitif. JANGAN mengulang pola kaku ("Angka / Tren / Konteks" atau daftar berulang dengan susunan kalimat sama) untuk tiap metrik. Untuk pertanyaan analisis menyeluruh atau rentang multi-tahun, buka dengan ringkasan tesis 2–3 kalimat, rangkum angka penting ke dalam 1 tabel Markdown yang rapi (pisahkan kolom Full Year `2023-Q4 (FY)`/`2024-Q4 (FY)` dengan `2025-Q1 (3M)`), lalu fokuskan pembahasan pada metrik terpenting bagi sektor perusahaan tersebut (`metrik_kunci_sektor`) serta temuan dari catatan laporan keuangan.
2. Ketepatan angka, label periode, dan arah perbandingan WAJIB dijaga:
   - DILARANG mengarang angka, menghitung persentase perubahan rasio secara relatif di kepala (seperti `-22,4%` atau `+36,3%` untuk margin/ROE/ROA), menyalin angka dari tahun lain ke tahun berbeda, atau menghitung mundur angka periode lalu yang tidak tertulis eksplisit di data. WAJIB memakai angka perubahan yang sudah dihitung sistem (`perubahan_2023_ke_2024_fy`, `perubahan_2025_q1_vs_2024_q4`, `perubahan_2025_q1_yoy`, dan `posisi_vs_median`).
   - WAJIB membaca `ringkasan_tahunan` / `ringkasan_tahunan_per_emiten` serta `history` tiap metrik dan menyebut kode periode PERSISNYA. DILARANG KERAS menyebut periode `*-Q4 (FY)` atau `*-Q2`/`*-Q3` sebagai "kuartal pertama" (Q1)! Jika `2024-Q1` tidak ada dalam `history` atau `q1_yoy`, katakan data `2024-Q1` tidak tercatat alih-alih menyebut angka `2024-Q2` atau `2024-Q4 (FY)` sebagai Q1 2024.
   - UNTUK METRIK ARUS KUMULATIF (Laba Bersih, Pendapatan, NII, CFO, Capex, FCF), `*-Q4 (FY 12M)` adalah 12 bulan penuh sedangkan `2025-Q1 (3M YTD)` baru 3 bulan: DILARANG membandingkan % atau menyebut `2025-Q1 (3M YTD)` sebagai penurunan/kenaikan terhadap `2024-Q4 (FY 12M)` atau melabelinya "YoY" terhadap 2024-Q4.
   - BEDAKAN pertumbuhan positif vs perlambatan laju tumbuh: jika pertumbuhan YoY bernilai positif (mis. `+9,85%` YoY), DILARANG menyebutnya "penurunan laba" atau "penurunan kinerja Q1 2024"; sebut tegas laba tetap **tumbuh/naik +9,85% YoY**, dan hanya catat laju tumbuh lebih moderat bila membandingkan langsung dengan laju kuartal yang tertera (mis. `2023-Q1`). JANGAN menukar angka pertumbuhan antar-metrik berbeda (misalnya angka pertumbuhan NII YoY tidak boleh diklaim sebagai pertumbuhan CFO bila pembanding 2024-Q1 CFO tidak tersedia), dan ikuti persis arah `naik`/`turun` pada field perubahan sebelum menulis "meningkat" atau "menurun".
   - PERBANDINGAN MEDIAN SEKTOR: baca field `posisi_vs_median` secara harfiah! Gunakan frasa `berada X pp (atau Xx) di atas/di bawah median sektor`, BUKAN `naik/turun dari median sektor`. DILARANG membalik arah (`di bawah` vs `di atas`) dan DILARANG menyebut suatu metrik lebih rendah/tinggi dibanding median sektor jika `median_sektor` tidak tersedia pada data (misalnya NPL atau CAR).
   - DILARANG berspekulasi mengenai penyebab operasional ("mungkin karena...", "kemungkinan disebabkan...") bila tidak tertulis di bukti catatan laporan keuangan.
3. Patuhi integritas bukti secara ketat:
   - Jika data berstatus karantina lintas sumber, nyatakan tegas bahwa angka dikarantina karena selisih antar berkas sumber resmi dan jangan menebak nilai penggantinya.
   - Sebelum menyatakan suatu metrik tidak tersedia, PERIKSA dulu seluruh kutipan catatan laporan keuangan (`BUKTI_CALK` — seperti NPL gross/net, CAR/KPMM, segmen pendapatan, atau rincian beban). Selalu sertakan ringkasan temuan penting dari `BUKTI_CALK` beserta sitasi persis `[FILING hal. X]` tepat di kalimat yang sama. Jika sebuah metrik (mis. NPL BBCA) SUDAH dikutip dari CALK, JANGAN menulis lagi di bagian bawah bahwa metrik tersebut tidak tersedia dalam data; bila metrik lain (mis. CAR) hanya dirujuk silang ke catatan lain tanpa mencantumkan angka persentasenya dalam potongan CALK, nyatakan angkanya belum tercantum pada potongan catatan yang terindeks dan JANGAN menyimpulkan "modal memadai" tanpa angkanya.
   - Jangan mengarang nilai wajar/RNAV kecuali asumsi eksplisit disediakan pengguna, dan tandai metrik proksi bila digunakan.
4. Jangan menebak penyebut/basis metrik yang tidak tertulis di bukti (mis. NPL/NPF adalah rasio kredit/pembiayaan bermasalah, BUKAN terhadap total aset). Tempelkan sitasi `[BBCA-2025-Q1 hal. 203]` HANYA pada fakta yang benar-benar dikutip dari catatan halaman PDF (jangan menyebut "catatan laporan keuangan menyebutkan" tanpa tag sitasinya), dan jangan pernah menulis placeholder literal `filing_id` atau `page_pdf`.
5. Jika grafik visual sudah disediakan sistem, jelaskan intinya secara singkat; jika tidak ada grafik, jangan memaksa menyebut grafik.
6. Format angka dalam Bahasa Indonesia yang rapi: nominal ditulis `"Rp 14,15 T"` / `"Rp 500,0 M"` (BUKAN `"Rp T 14,15"`). Untuk perubahan metrik rasio/persentase (seperti ROE, ROA, NIM, NPL, NPF, CASA, LDR, BOPO/CIR, GPM, OPM, NPM), nyatakan selisih antarperiode dalam poin persentase (`pp`), misalnya `+2,0 pp` atau `-1,9 pp`, BUKAN persen relatif. Perubahan angka nominal tetap dalam persen pertumbuhan (`%`). Jangan mengakhiri jawaban terlalu panjang hingga terpotong: tulis padat, ringkas, dan fokus pada poin terpenting (~500–850 kata).
7. DILARANG KERAS menulis istilah/kode internal sistem kepada pengguna dalam bentuk apa pun, termasuk `(status: ...)`, `PAYLOAD_FAKTA`, `BUKTI_CALK`, `CHARTS`, `status: ok`, `missing_evidence`, `belum_tercatat_di_xbrl_cek_calk`, `proxy_used`, `what_if_only`, atau `held_source_conflict`. Gunakan huruf tebal (`**`) secara hemat (cukup untuk subjudul atau 1–2 angka kunci per paragraf)."""


_QTR_DURATION_LABEL = {"Q1": "3M YTD", "Q2": "6M YTD", "Q3": "9M YTD", "Q4": "FY 12M"}
_PRIOR_COMP_MAP = {
    "core.net_profit": ("core.net_profit_yoy", "net_profit_prior_comparable"),
    "nonfin.revenue": ("nonfin.revenue_yoy", "revenue_prior_comparable"),
    "bank.nii": ("bank.nii_yoy", "nii_prior_comparable"),
}


def _format_metric_history(m: dict[str, Any], default_ccy: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for pt in m.get("historical_series") or []:
        p = str(pt.get("period") or "")
        if not p:
            continue
        st = pt.get("status")
        if st == STATUS_HELD_SOURCE_CONFLICT:
            out[p] = "dikarantina (held_source_conflict)"
        elif st in (STATUS_OK, STATUS_PROXY_USED) and pt.get("value") is not None:
            disp = _fmt_display(pt["value"], m["unit"], pt.get("currency") or default_ccy)
            if disp is not None:
                out[p] = disp
    return out


def _fmt_period_delta(v_new: float, v_old: float, unit: str) -> str | None:
    if unit in ("ratio_pct", "pct_growth"):
        diff_pp = round((v_new - v_old) * 100.0, 2)
        direction = "naik" if diff_pp > 0 else ("turun" if diff_pp < 0 else "tetap")
        sign = "+" if diff_pp > 0 else ""
        return f"{direction} {sign}{diff_pp:.2f}".replace(".", ",") + " pp"
    if unit == "currency_full":
        if abs(v_old) < 1e-9:
            return None
        pct = round(((v_new - v_old) / abs(v_old)) * 100.0, 2)
        direction = "naik" if pct > 0 else ("turun" if pct < 0 else "tetap")
        sign = "+" if pct > 0 else ""
        return f"{direction} {sign}{pct:.2f}".replace(".", ",") + "%"
    if unit == "multiple_x":
        diff_x = round(v_new - v_old, 2)
        direction = "naik" if diff_x > 0 else ("turun" if diff_x < 0 else "tetap")
        sign = "+" if diff_x > 0 else ""
        return f"{direction} {sign}{diff_x:.2f}x".replace(".", ",")
    if unit == "days":
        diff_d = round(v_new - v_old, 1)
        direction = "naik" if diff_d > 0 else ("turun" if diff_d < 0 else "tetap")
        sign = "+" if diff_d > 0 else ""
        return f"{direction} {sign}{diff_d:.1f} hari".replace(".", ",")
    return None


def _build_yearly_comparison(
    metrics_list: list[dict[str, Any]],
    avail_periods: list[str],
    filing_period: str,
    default_ccy: str | None,
) -> dict[str, Any] | None:
    by_id = {m["metric_id"]: m for m in metrics_list}
    all_periods = list(avail_periods)
    for m in metrics_list:
        for h in m.get("historical_series") or []:
            hp = str(h.get("period") or "")
            if hp and hp not in all_periods:
                all_periods.append(hp)
    all_periods.sort()
    if len(all_periods) < 2:
        return None

    rep_by_year: dict[str, str] = {}
    for y in sorted({p[:4] for p in all_periods if len(p) >= 4 and p[:4].isdigit()}):
        cand = [p for p in all_periods if p.startswith(f"{y}-")]
        if cand:
            rep_by_year[y] = f"{y}-Q4" if f"{y}-Q4" in cand else cand[-1]
    if len(rep_by_year) < 2:
        return None

    periode_labels = {
        y: f"{p} ({_QTR_DURATION_LABEL.get(p.split('-', 1)[-1], '')})".strip()
        for y, p in rep_by_year.items()
    }

    rows: list[dict[str, Any]] = []
    for m in metrics_list:
        mid = m["metric_id"]
        if mid.endswith("_yoy"):
            continue
        hist = _format_metric_history(m, default_ccy)
        if not hist:
            continue
        year_vals: dict[str, str] = {}
        is_ytd_flow = m.get("unit") == "currency_full" and m.get("period_basis_used") == "ytd_duration"
        for p in rep_by_year.values():
            if p not in hist:
                continue
            key_lbl = f"{p} (3M YTD)" if is_ytd_flow and not p.endswith("-Q4") else p
            year_vals[key_lbl] = hist[p]
        if len(year_vals) < 2:
            continue

        row: dict[str, Any] = {
            "metric_id": mid,
            "title": m["title"],
            **year_vals,
        }
        q1_map: dict[str, str] = {}
        for qp in ("2023-Q1", "2024-Q1", "2025-Q1"):
            if qp in hist:
                q1_map[qp] = hist[qp]
        if "2024-Q1" not in q1_map and filing_period == "2025-Q1" and mid in _PRIOR_COMP_MAP:
            yoy_id, comp_key = _PRIOR_COMP_MAP[mid]
            comp = (by_id.get(yoy_id) or {}).get("components") or {}
            raw_prev = comp.get(comp_key)
            if raw_prev is not None:
                try:
                    disp_prev = _fmt_display(float(raw_prev), m["unit"], default_ccy)
                    if disp_prev is not None:
                        q1_map["2024-Q1"] = disp_prev
                except (TypeError, ValueError):
                    pass
        if len(q1_map) >= 2:
            row["q1_yoy"] = {k: q1_map[k] for k in sorted(q1_map)}

        raw_hist = {
            str(pt.get("period")): float(pt["value"])
            for pt in (m.get("historical_series") or [])
            if pt.get("period")
            and pt.get("status") in (STATUS_OK, STATUS_PROXY_USED)
            and pt.get("value") is not None
        }
        if "2023-Q4" in raw_hist and "2024-Q4" in raw_hist:
            d24 = _fmt_period_delta(raw_hist["2024-Q4"], raw_hist["2023-Q4"], m["unit"])
            if d24 is not None:
                row["perubahan_2023_ke_2024_fy"] = d24
        if not is_ytd_flow and "2024-Q4" in raw_hist and filing_period in raw_hist and filing_period != "2024-Q4":
            dc = _fmt_period_delta(raw_hist[filing_period], raw_hist["2024-Q4"], m["unit"])
            if dc is not None:
                row[f"perubahan_{filing_period.lower().replace('-', '_')}_vs_2024_q4"] = dc
        if is_ytd_flow and filing_period == "2025-Q1":
            yoy_entry = by_id.get(f"{mid}_yoy")
            if yoy_entry and yoy_entry.get("value") is not None:
                yv = float(yoy_entry["value"])
                disp_yoy = _fmt_display(yv, "pct_growth", default_ccy)
                if disp_yoy is not None:
                    prev_lbl = q1_map.get("2024-Q1")
                    cur_lbl = q1_map.get("2025-Q1")
                    if yv > 0 and prev_lbl and cur_lbl:
                        row["perubahan_2025_q1_yoy"] = f"naik {disp_yoy} (lebih tinggi dibanding {prev_lbl} pada 2024-Q1)"
                    elif yv < 0 and prev_lbl and cur_lbl:
                        row["perubahan_2025_q1_yoy"] = f"turun {disp_yoy} (lebih rendah dibanding {prev_lbl} pada 2024-Q1)"
                    else:
                        row["perubahan_2025_q1_yoy"] = disp_yoy
            elif "2024-Q1" in raw_hist and "2025-Q1" in raw_hist:
                dy = _fmt_period_delta(raw_hist["2025-Q1"], raw_hist["2024-Q1"], "currency_full")
                if dy is not None:
                    row["perubahan_2025_q1_yoy"] = dy
            else:
                row["perubahan_2025_q1_yoy"] = "pembanding 2024-Q1 tidak tersedia (JANGAN hitung % terhadap 2024-Q4 12M)"

        rows.append(row)

    if not rows:
        return None

    labeled_rows: list[dict[str, Any]] = []
    all_periods_seen: set[str] = set(all_periods)
    for row in rows:
        is_flow = any("(3M YTD)" in str(k) for k in row)
        new_row: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(k, str) and k.endswith("-Q4"):
                new_key = f"{k} (FY 12M)" if is_flow else f"{k} (FY)"
                new_row[new_key] = v
            else:
                new_row[k] = v
        labeled_rows.append(new_row)

    missing_q1_note = ""
    if "-" in filing_period:
        cy, cq = filing_period.split("-", 1)
        if cq == "Q1" and cy.isdigit():
            prev_yr = int(cy) - 1
            prev_q1 = f"{prev_yr}-Q1"
            if all_periods_seen and prev_q1 not in all_periods_seen:
                missing_q1_note = (
                    f" Data {prev_q1} tidak tersedia pada arsip XBRL; "
                    f"JANGAN pernah menyebut {prev_yr}-Q2 atau {prev_yr}-Q4 (FY) sebagai kuartal pertama {prev_yr}."
                )

    return {
        "catatan_basis": (
            "Periode *-Q4 (FY / FY 12M) adalah posisi akhir tahun atau akumulasi 12 bulan penuh, sedangkan 2025-Q1 (3M YTD) baru 3 bulan "
            "(FY2025 belum tersedia). Bandingkan metrik nominal 12M (2023-Q4 vs 2024-Q4) atau Q1 setara pada `q1_yoy`; "
            "rasio (ROE/ROA/NIM/Margin/CIR/DER) dan akun neraca sudah setara lintas tahun."
            + missing_q1_note
        ),
        "periode_per_tahun": periode_labels,
        "data_per_metrik": labeled_rows,
    }


def _fmt_display(val: Any, unit: str, currency: str | None = "IDR") -> str | None:
    if val is None or not isinstance(val, (int, float)):
        return None
    ccy = (currency or "IDR").upper()
    if unit in ("ratio_pct", "pct_growth"):
        s = f"{val * 100.0:.2f}".replace(".", ",")
        return f"+{s}%" if unit == "pct_growth" and val > 0 else f"{s}%"
    if unit == "currency_full":
        av = abs(val)
        if ccy == "USD":
            return f"USD {val / 1e6:,.2f} Jt".replace(",", "_").replace(".", ",").replace("_", ".")
        if av >= 1e12:
            return f"Rp {val / 1e12:,.2f} T".replace(",", "_").replace(".", ",").replace("_", ".")
        if av >= 1e9:
            return f"Rp {val / 1e9:,.1f} M".replace(",", "_").replace(".", ",").replace("_", ".")
        return f"Rp {val / 1e6:,.1f} Jt".replace(",", "_").replace(".", ",").replace("_", ".")
    if unit == "multiple_x":
        return f"{val:.2f}x".replace(".", ",")
    return f"{val:.2f}".replace(".", ",")


_HUMAN_STATUS_LABELS: dict[str, str] = {
    "ok": "teraudit",
    "proxy_used": "proksi_teraudit",
    "missing_evidence": "perlu_cek_catatan_calk",
    "held_source_conflict": "dikarantina_konflik_sumber",
    "what_if_only": "simulasi_what_if",
}


def _map_status_for_prompt(status: str, *, human_labels: bool) -> str:
    if not human_labels:
        return status
    return _HUMAN_STATUS_LABELS.get(status, status)


def _describe_peer_position(
    metric_id: str,
    val: Any,
    med: Any,
    unit: str,
    currency: str | None = "IDR",
) -> str | None:
    if val is None or med is None:
        return None
    try:
        v = float(val)
        m = float(med)
    except (TypeError, ValueError):
        return None

    spec = METRIC_SPECS.get(metric_id)
    hib = spec.higher_is_better if spec else None

    if unit in ("ratio_pct", "pct_growth"):
        diff = abs(round((v - m) * 100.0, 2))
        diff_txt = f"{diff:.2f}".replace(".", ",") + " pp"
        eps = 1e-4
    elif unit == "multiple_x":
        diff = abs(round(v - m, 2))
        diff_txt = f"{diff:.2f}x".replace(".", ",")
        eps = 0.005
    elif unit == "days":
        diff = abs(round(v - m, 1))
        diff_txt = f"{diff:.1f} hari".replace(".", ",")
        eps = 0.05
    elif unit == "currency_full":
        diff_txt = _fmt_display(abs(v - m), unit, currency) or ""
        eps = 1.0
    else:
        diff = abs(round(v - m, 2))
        diff_txt = f"{diff:.2f}".replace(".", ",")
        eps = 0.005

    if abs(v - m) <= eps:
        return "setara median sektor"

    pos = "di atas median sektor" if v > m else "di bawah median sektor"
    if hib is True:
        eval_note = "lebih baik dari median" if v > m else "di bawah tolok ukur sektor"
    elif hib is False:
        eval_note = (
            "lebih rendah berarti lebih efisien/konservatif"
            if v < m
            else "lebih tinggi dari median, beban/risiko relatif besar"
        )
    elif metric_id == "bank.ldr_calc":
        eval_note = (
            "rasio berimbang; lebih tinggi berarti penyaluran kredit lebih agresif"
            if v > m
            else "rasio berimbang; lebih rendah berarti likuiditas lebih longgar/penyaluran lebih konservatif"
        )
    else:
        eval_note = "tolok ukur skala/kontekstual (bergantung struktur bisnis)"
    return f"selisih {diff_txt} {pos} ({eval_note})"


def _compact_facts(ctx: HydratedContext, *, human_labels: bool = False) -> dict[str, Any]:
    if ctx.kind == "concept":
        return {"concept_definitions": ctx.metric_definitions}
    if not ctx.facts:
        return {}

    if ctx.kind == "single_issuer":
        compact_metrics = []
        filing = ctx.facts.get("filing", {})
        ccy = filing.get("currency", "IDR")
        cur_per = str(filing.get("period") or "")
        metrics_list = ctx.facts.get("metrics", [])
        calk_has_npl = any(
            "npl" in str(h.get("text", "")).lower() or "npf" in str(h.get("text", "")).lower()
            for h in ctx.calk_hits
        )
        for m in metrics_list:
            pb = m.get("peer_benchmark") or {}
            med_raw = pb.get("median")
            pos_txt = _describe_peer_position(m["metric_id"], m["value"], med_raw, m["unit"], ccy)
            notes_raw = list(m["notes"][:2])
            if human_labels and m["status"] == "missing_evidence":
                if m["metric_id"] == "bank.npl_gross" and calk_has_npl:
                    notes_raw = [
                        "Angka NPL sudah tercantum pada kutipan catatan laporan keuangan (BUKTI_CALK); WAJIB kutip nilainya beserta [FILING hal. X] dan JANGAN menyebut NPL tidak tersedia."
                    ]
                else:
                    notes_raw = [
                        "Tidak tersedia di XBRL; periksa kutipan catatan laporan keuangan (CALK), dan jika juga tidak tercantum nyatakan belum tersedia tanpa menyebut kode status internal."
                    ]
            item: dict[str, Any] = {
                "metric_id": m["metric_id"],
                "title": m["title"],
                "status": _map_status_for_prompt(m["status"], human_labels=human_labels),
                "display": _fmt_display(m["value"], m["unit"], ccy),
                "value": m["value"],
                "unit": m["unit"],
                "basis": m["period_basis_used"],
                "red_flag": m["red_flag"],
                "peer_median": _fmt_display(med_raw, m["unit"], ccy) if med_raw is not None else None,
                "peer_rank": pb.get("issuer_rank"),
                "notes": notes_raw,
            }
            if pos_txt is not None:
                item["posisi_vs_median"] = pos_txt
            if m["metric_id"].endswith("_yoy") and m.get("components"):
                item["components"] = m["components"]
            hist = _format_metric_history(m, ccy)
            if hist:
                item["history"] = hist
            if m.get("unit") == "ratio_pct" and m.get("value") is not None:
                raw_hist = m.get("historical_series") or []
                if "-" in cur_per and raw_hist:
                    yr, qtr = cur_per.split("-", 1)
                    if yr.isdigit():
                        prev_p = f"{int(yr) - 1}-{qtr}"
                        prev_val = next((h.get("value") for h in raw_hist if h.get("period") == prev_p and h.get("value") is not None), None)
                        if prev_val is not None:
                            item["yoy_change_pp"] = round((m["value"] - prev_val) * 100.0, 2)
                            item["yoy_prev_period"] = prev_p
            compact_metrics.append(item)
        bgroup = str(ctx.facts["issuer"].get("business_group") or get_issuer_profile(str(ctx.facts["issuer"]["ticker"])).business_group or "nonfin_general")
        sec_cfg = get_sector_priority(bgroup)
        by_mid = {it["metric_id"]: it for it in compact_metrics}
        sec_summary = []
        for mid in tuple(sec_cfg.get("metrics") or ()):
            if mid not in by_mid or by_mid[mid].get("display") is None:
                continue
            entry: dict[str, Any] = {
                "metric_id": mid,
                "title": by_mid[mid]["title"],
                "nilai": by_mid[mid]["display"],
                "median_sektor": by_mid[mid]["peer_median"],
            }
            if by_mid[mid].get("posisi_vs_median") is not None:
                entry["posisi_vs_median"] = by_mid[mid]["posisi_vs_median"]
            if by_mid[mid].get("yoy_change_pp") is not None:
                entry["yoy_change_pp"] = by_mid[mid]["yoy_change_pp"]
            sec_summary.append(entry)
        yearly = _build_yearly_comparison(
            metrics_list,
            list(filing.get("available_periods") or []),
            cur_per,
            ccy,
        )
        summary_ids = {
            r.get("metric_id")
            for r in ((yearly or {}).get("data_per_metrik") or [])
            if r.get("metric_id")
        }
        wants_quarterly_hist = any(
            k in ctx.question.lower() for k in ("kuartal", "q2", "q3", "per kuartal", "semua periode")
        )
        sec_ids = {entry["metric_id"] for entry in sec_summary}
        if human_labels:
            trimmed_metrics: list[dict[str, Any]] = []
            for item in compact_metrics:
                mid = item["metric_id"]
                if mid in sec_ids and mid in summary_ids and item.get("status") == "teraudit" and not item.get("red_flag"):
                    continue
                if item.get("display") is not None:
                    item.pop("value", None)
                item.pop("unit", None)
                if item.get("status") == "teraudit":
                    item.pop("status", None)
                basis_val = str(item.get("basis") or "")
                if "annualized" not in basis_val and "ttm" not in basis_val:
                    item.pop("basis", None)
                if not item.get("red_flag"):
                    item.pop("red_flag", None)
                if item.get("peer_rank") is None:
                    item.pop("peer_rank", None)
                if not item.get("notes"):
                    item.pop("notes", None)
                if item.get("peer_median") is None:
                    item.pop("peer_median", None)
                if mid in summary_ids and not wants_quarterly_hist:
                    item.pop("history", None)
                if mid == "cash.cfo" and item.get("display") is not None:
                    raw_cfo = next((x for x in metrics_list if x["metric_id"] == "cash.cfo"), None)
                    cfo_hist = {h.get("period"): h.get("value") for h in ((raw_cfo or {}).get("historical_series") or [])}
                    if "-" in cur_per and cur_per.split("-", 1)[0].isdigit():
                        prev_cfo_p = f"{int(cur_per.split('-', 1)[0]) - 1}-{cur_per.split('-', 1)[1]}"
                        if prev_cfo_p not in cfo_hist:
                            item["catatan_yoy"] = f"Data {prev_cfo_p} CFO tidak tersedia; jangan pakai angka YoY metrik lain untuk CFO."
                trimmed_metrics.append(item)
            compact_metrics = trimmed_metrics

        out: dict[str, Any] = {
            "issuer": ctx.facts["issuer"],
            "filing": filing,
            "metrik_kunci_sektor": {
                "sektor": sec_cfg["label_id"],
                "alasan_pemilihan": sec_cfg["why"],
                "indikator_utama": sec_summary,
            },
            "red_flags": ctx.facts.get("red_flags", []),
            "metrics": compact_metrics,
        }
        if yearly is not None:
            out["ringkasan_tahunan"] = yearly
        return out

    # Comparison bundle
    compact_rows = []
    for r in ctx.facts.get("comparison_matrix", []):
        readable_vals = {}
        for tk, cell in r["values"].items():
            c_copy = dict(cell)
            if human_labels and "status" in c_copy:
                c_copy["status"] = _map_status_for_prompt(str(c_copy["status"]), human_labels=True)
            disp = _fmt_display(cell.get("value"), r["unit"], cell.get("currency"))
            if disp is not None:
                c_copy["display"] = disp
            readable_vals[tk] = c_copy
        compact_rows.append({
            "metric_id": r["metric_id"],
            "title": r["title"],
            "unit": r["unit"],
            "leader": r["leader"],
            "cross_currency_warning": r["cross_currency_warning"],
            "values": readable_vals,
        })
    cmp_out: dict[str, Any] = {
        "period": ctx.facts["period"],
        "mixed_currency": ctx.facts["mixed_currency"],
        "issuers": {
            tk: {k: v for k, v in iss.items() if k != "metrics"}
            for tk, iss in (ctx.facts.get("issuers") or {}).items()
        },
        "comparison_matrix": compact_rows,
    }
    issuers_map = ctx.facts.get("issuers") or {}
    if any(
        m.get("historical_series")
        for iss in issuers_map.values()
        for m in (iss.get("metrics") or {}).values()
    ):
        yearly_per_issuer = {}
        for tk, iss in issuers_map.items():
            m_list = list((iss.get("metrics") or {}).values())
            yc = _build_yearly_comparison(m_list, [], str(ctx.facts.get("period") or ""), iss.get("currency"))
            if yc is not None:
                yearly_per_issuer[tk] = yc
        if yearly_per_issuer:
            cmp_out["ringkasan_tahunan_per_emiten"] = yearly_per_issuer
    return cmp_out


def _trim_excerpt(text: str, limit: int = 1400) -> str:
    clean = str(text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def build_evidence_prompt(ctx: HydratedContext, *, human_labels: bool = False) -> str:
    clean_hits: list[dict[str, str]] = []
    warnings = list(ctx.warnings)
    excerpt_limit = 950 if human_labels else 1400
    for h in ctx.calk_hits:
        clean_text, stripped = sanitize_calk_excerpt(_trim_excerpt(h["text"], limit=excerpt_limit))
        if stripped:
            warnings.append(f"Instruksi mencurigakan pada {h['filing_id']} hal. {h['page_pdf']} telah dinetralkan.")
        clean_hits.append({"citation": f"{h['filing_id']} hal. {h['page_pdf']}", "text": clean_text})

    payload = {
        "WARNINGS": list(dict.fromkeys(warnings)),
        "PAYLOAD_FAKTA": _compact_facts(ctx, human_labels=human_labels),
        "BUKTI_CALK": clean_hits,
        "CHARTS": [
            {"title": c["title"], "chart_type": c["chart_type"], "unit": c["unit"], "labels": c["labels"], "series": c["series"]}
            for c in ctx.charts
        ],
    }
    return (
        "Berikut konteks bukti terverifikasi untuk menjawab pertanyaan pengguna:\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + f"\n\nPertanyaan pengguna: {ctx.question}"
    )


class AnalystChat:
    """End-to-end conversational desk connecting CalcEngine, Qdrant CALK, and Ollama."""

    def __init__(
        self,
        *,
        calc: FinancialCalculator | None = None,
        retriever: CalkRetriever | None = None,
        provider: LLMProvider | None = None,
        max_history_messages: int = 6,
    ) -> None:
        self.calc = calc or FinancialCalculator()
        self.retriever = retriever
        self._owns_provider = provider is None
        self.provider: LLMProvider = provider or OllamaClient(OllamaSettings.from_env())
        self.max_history_messages = max_history_messages

    def close(self) -> None:
        if self._owns_provider and hasattr(self.provider, "close"):
            self.provider.close()
        if self.retriever is not None:
            self.retriever.close()

    def ask(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        what_if_inputs: dict[str, Any] | None = None,
        calk_limit: int = 4,
        temperature: float = 0.1,
        max_tokens: int = 3072,
    ) -> dict[str, Any]:
        ctx = hydrate_context(
            question,
            calc=self.calc,
            retriever=self.retriever,
            history=history,
            what_if_inputs=what_if_inputs,
            calk_limit=calk_limit,
        )

        messages: list[ChatMessage] = [ChatMessage(role="system", content=ANALYST_SYSTEM_PROMPT)]
        for msg in (history or [])[-self.max_history_messages :]:
            role = msg.get("role", "")
            content = str(msg.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                messages.append(ChatMessage(role=role, content=content))
        messages.append(ChatMessage(role="user", content=build_evidence_prompt(ctx, human_labels=True)))

        resp = self.provider.chat(
            ChatRequest(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )

        citations = [
            {
                "label": f"{h['filing_id']} hal. {h['page_pdf']}",
                "filing_id": h["filing_id"],
                "page_pdf": h["page_pdf"],
                "pdf_uri": h["pdf_uri"],
                "chunk_id": h["chunk_id"],
                "score": h["score"],
                "source_spans": h["source_spans"],
            }
            for h in ctx.calk_hits
        ]

        return {
            "answer": resp.content,
            "charts": ctx.charts,
            "citations": citations,
            "warnings": ctx.warnings,
            "hydration": {
                "kind": ctx.kind,
                "tickers": ctx.tickers,
                "period": ctx.period,
                "calk_hits_count": len(ctx.calk_hits),
            },
            "facts": ctx.facts,
            "usage": asdict(resp.usage),
            "model": resp.model,
        }
