"""Deterministic financial calculation engine for IndoFundamental.

Reads normalized XBRL/XLSX accounting facts from ``storage/xbrl_facts.duckdb``
(strictly ``read_only=True``), routes metrics by issuer business group via
``sector_profiles`` + ``metric_registry``, applies IAS 34 interim TTM /
annualization rules, respects ``audit.karantina_arus_kas`` quarantines, computes
peer benchmarks and rule-based red flags, and emits JSON-serializable payloads
ready for UI display and downstream Investment Thesis synthesis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import duckdb

from calc_engine.metric_registry import METRIC_SPECS, MetricSpec, get_metrics_for_group
from calc_engine.sector_profiles import IssuerProfile, get_issuer_profile, get_peer_tickers

DEFAULT_TARGET_DB = Path(__file__).resolve().parent.parent / "storage" / "xbrl_facts.duckdb"
SCOPE_CURRENT = "current"
SCOPE_PRIOR_COMPARABLE = "prior_comparable"
SCOPE_PRIOR_YEAR_END = "prior_year_end"

STATUS_OK = "ok"
STATUS_PROXY_USED = "proxy_used"
STATUS_MISSING_EVIDENCE = "missing_evidence"
STATUS_HELD_SOURCE_CONFLICT = "held_source_conflict"
STATUS_INCOMPATIBLE_SCOPE = "incompatible_scope"
STATUS_UNDEFINED = "undefined"
STATUS_NOT_APPLICABLE = "not_applicable"
STATUS_WHAT_IF_ONLY = "what_if_only"


@dataclass
class MetricResult:
    """Single evaluated metric with full provenance, guards, and status."""

    metric_id: str
    title: str
    mode: str
    unit: str
    period_basis_spec: str
    period_basis_used: str
    status: str
    value: float | None
    value_decimal_str: str | None
    currency: str | None
    formula_display: str
    components: dict[str, str | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    red_flag: bool = False
    red_flag_reason: str | None = None
    peer_benchmark: dict[str, Any] | None = None
    historical_series: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


def _to_dec(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def _round_dec(val: Decimal, unit: str) -> Decimal:
    places = Decimal("0.01") if unit == "currency_full" else Decimal("0.000001")
    return val.quantize(places, rounding=ROUND_HALF_UP)


def _months_elapsed(period: str, period_end: date | None) -> int:
    if period_end is not None and 1 <= period_end.month <= 12:
        return period_end.month
    q = period.split("-")[-1].upper()
    return {"Q1": 3, "Q2": 6, "Q3": 9, "Q4": 12}.get(q, 12)


def _prior_fy_period(period: str) -> str:
    year_str = period.split("-")[0]
    return f"{int(year_str) - 1}-Q4"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty list")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = pct * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


class FinancialCalculator:
    """Read-only deterministic financial calculator backed by ``xbrl_facts.duckdb``."""

    def __init__(self, facts_db: Path | str = DEFAULT_TARGET_DB) -> None:
        self.facts_db = Path(facts_db)
        if not self.facts_db.exists():
            raise FileNotFoundError(
                f"Extracted XBRL DuckDB not found at {self.facts_db}. "
                "Run `py -3.11 -m calc_engine.xbrl_extractor` first."
            )

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.facts_db), read_only=True)

    def list_available_periods(self, ticker: str) -> list[str]:
        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT period
                FROM canonical_accounts
                WHERE ticker = ? AND scope = ?
                ORDER BY period_end ASC, period ASC
                """,
                [ticker.upper(), SCOPE_CURRENT],
            ).fetchall()
            return [r[0] for r in rows]
        finally:
            con.close()

    def _load_issuer_rows(self, con: duckdb.DuckDBPyConnection, ticker: str) -> dict[tuple[str, str], dict[str, Any]]:
        rel = con.execute(
            """
            SELECT *
            FROM canonical_accounts
            WHERE ticker = ?
            ORDER BY period_end ASC
            """,
            [ticker.upper()],
        )
        cols = [d[0] for d in rel.description]
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rel.fetchall():
            rec = dict(zip(cols, row))
            out[(rec["period"], rec["scope"])] = rec
        return out

    def _load_audit_row(self, con: duckdb.DuckDBPyConnection, filing_id: str) -> dict[str, Any] | None:
        rel = con.execute(
            "SELECT * FROM extraction_audit WHERE filing_id = ?", [filing_id]
        )
        cols = [d[0] for d in rel.description]
        row = rel.fetchone()
        return dict(zip(cols, row)) if row else None

    def _load_truth_rows(self, con: duckdb.DuckDBPyConnection, filing_id: str) -> dict[str, dict[str, Any]]:
        rel = con.execute(
            """
            SELECT metric, value, currency, evidence_id, pdf_path, page_pdf, row_label, scale
            FROM audited_ground_truth
            WHERE filing_id = ?
            """,
            [filing_id],
        )
        cols = [d[0] for d in rel.description]
        out: dict[str, dict[str, Any]] = {}
        for row in rel.fetchall():
            rec = dict(zip(cols, row))
            if rec.get("value") is not None:
                rec["value"] = str(rec["value"])
            out[rec["metric"]] = rec
        return out

    def _avg_instant(
        self,
        cur: dict[str, Any],
        prior_ye: dict[str, Any] | None,
        field_name: str,
    ) -> tuple[Decimal | None, str, dict[str, str | None]]:
        v_cur = _to_dec(cur.get(field_name))
        if v_cur is None:
            return None, "missing", {f"{field_name}_cur": None}
        v_prev = _to_dec(prior_ye.get(field_name)) if prior_ye else None
        if v_prev is not None and prior_ye and prior_ye.get("currency") == cur.get("currency"):
            return (
                (v_cur + v_prev) / Decimal("2"),
                "avg_cur_and_prior_ye",
                {f"{field_name}_cur": str(v_cur), f"{field_name}_prior_ye": str(v_prev)},
            )
        return (
            v_cur,
            "ending_instant_only",
            {f"{field_name}_cur": str(v_cur), f"{field_name}_prior_ye": None},
        )

    def _annualize_ytd(
        self,
        cur: dict[str, Any],
        field_name: str,
    ) -> tuple[Decimal | None, str, list[str]]:
        v = _to_dec(cur.get(field_name))
        if v is None:
            return None, "missing", []
        months = _months_elapsed(cur["period"], cur.get("period_end"))
        if months == 12:
            return v, "fy_actual", []
        factor = Decimal("12") / Decimal(str(months))
        return (
            v * factor,
            f"annualized_ytd_{months}m",
            [f"Annualized linearly from {months}M YTD figure (x{factor:.2f}); seasonal effects may apply."],
        )

    def _ttm_or_annualize(
        self,
        rows_by_ps: dict[tuple[str, str], dict[str, Any]],
        cur: dict[str, Any],
        comp: dict[str, Any] | None,
        field_name: str,
    ) -> tuple[Decimal | None, str, list[str], dict[str, str | None]]:
        v_cur = _to_dec(cur.get(field_name))
        if v_cur is None:
            return None, "missing", [], {f"{field_name}_cur": None}

        months = _months_elapsed(cur["period"], cur.get("period_end"))
        if months == 12:
            return v_cur, "fy_actual", [], {f"{field_name}_fy": str(v_cur)}

        prev_fy_key = (_prior_fy_period(cur["period"]), SCOPE_CURRENT)
        prev_fy = rows_by_ps.get(prev_fy_key)
        v_fy = _to_dec(prev_fy.get(field_name)) if prev_fy else None
        v_comp = _to_dec(comp.get(field_name)) if comp else None

        same_curr = (
            prev_fy is not None
            and comp is not None
            and prev_fy.get("currency") == cur.get("currency")
            and comp.get("currency") == cur.get("currency")
        )
        if v_fy is not None and v_comp is not None and same_curr:
            ttm = v_fy - v_comp + v_cur
            return (
                ttm,
                "ttm_derived",
                [f"TTM derived via IAS 34 rule: {prev_fy['period']} - {months}M prior comparable + {months}M current YTD."],
                {
                    f"{field_name}_cur_{months}m": str(v_cur),
                    f"{field_name}_prior_fy": str(v_fy),
                    f"{field_name}_prior_comp_{months}m": str(v_comp),
                },
            )

        ann, ann_basis, notes = self._annualize_ytd(cur, field_name)
        reason = "prior FY Q4 not in corpus" if prev_fy is None else "currency or prior comparative missing"
        notes.append(f"TTM unavailable ({reason}); fell back to {ann_basis}.")
        return ann, ann_basis, notes, {f"{field_name}_cur_{months}m": str(v_cur)}

    def _evaluate_spec(
        self,
        spec: MetricSpec,
        *,
        profile: IssuerProfile,
        cur: dict[str, Any],
        comp: dict[str, Any] | None,
        prior_ye: dict[str, Any] | None,
        rows_by_ps: dict[tuple[str, str], dict[str, Any]],
        calk_inputs: dict[str, Any],
        what_if_inputs: dict[str, Any],
        truth_map: dict[str, dict[str, Any]],
    ) -> MetricResult:
        mid = spec.metric_id
        currency = cur.get("currency")
        notes: list[str] = []
        components: dict[str, str | None] = {}
        basis_used = spec.period_basis
        status = STATUS_OK
        val: Decimal | None = None
        provenance: dict[str, Any] = {
            "filing_id": cur["filing_id"],
            "source_kind": cur["source_kind"],
            "accounting_regime": cur["accounting_regime"],
        }

        def attach_truth(truth_key: str) -> None:
            if truth_key in truth_map:
                provenance["audited_ground_truth"] = truth_map[truth_key]

        def fail(fail_status: str, msg: str, basis: str | None = None) -> MetricResult:
            return MetricResult(
                metric_id=spec.metric_id,
                title=spec.title,
                mode=spec.mode,
                unit=spec.unit,
                period_basis_spec=spec.period_basis,
                period_basis_used=basis or basis_used,
                status=fail_status,
                value=None,
                value_decimal_str=None,
                currency=currency,
                formula_display=spec.formula_display,
                components=components,
                notes=notes + [msg],
                red_flag=fail_status == STATUS_HELD_SOURCE_CONFLICT,
                red_flag_reason=msg if fail_status == STATUS_HELD_SOURCE_CONFLICT else None,
                provenance=provenance,
            )

        # Handle What-If and CALK-reported metrics first with strict boundaries.
        if spec.mode == "what_if_only":
            rnav = _to_dec(what_if_inputs.get("whatif_rnav_total"))
            mcap = _to_dec(what_if_inputs.get("whatif_market_cap"))
            components = {
                "whatif_rnav_total": str(rnav) if rnav is not None else None,
                "whatif_market_cap": str(mcap) if mcap is not None else None,
            }
            if rnav is None or mcap is None:
                return fail(
                    STATUS_WHAT_IF_ONLY,
                    "Market valuation and RNAV are disabled by default (no live market price / unverified RNAV assumption). Provide explicit `what_if_inputs` to simulate.",
                )
            if rnav <= 0:
                return fail(STATUS_UNDEFINED, "Supplied `whatif_rnav_total` must be positive.")
            val = Decimal("1") - (mcap / rnav)
            basis_used = "user_what_if_simulation"
            notes.append("Computed strictly from caller-supplied what-if valuation assumptions.")

        elif spec.mode == "reported_calk":
            if mid == "bank.npl_gross":
                raw_npl = _to_dec(calk_inputs.get("calk_npl_gross"))
                components["calk_npl_gross"] = str(raw_npl) if raw_npl is not None else None
                if raw_npl is None:
                    return fail(
                        STATUS_MISSING_EVIDENCE,
                        "NPL/NPF gross requires verified CALK asset-quality disclosure (not fabricated from XBRL allowance ratios).",
                    )
                val = raw_npl
                basis_used = "calk_reported"
            elif mid == "bank.car":
                raw_car = _to_dec(calk_inputs.get("calk_car"))
                components["calk_car"] = str(raw_car) if raw_car is not None else None
                if raw_car is None:
                    return fail(
                        STATUS_MISSING_EVIDENCE,
                        "CAR/KPMM capital adequacy ratio requires verified CALK regulatory capital disclosure.",
                    )
                val = raw_car
                basis_used = "calk_reported"
            elif mid == "property.recurring_income_ratio":
                rec_rev = _to_dec(calk_inputs.get("calk_recurring_revenue"))
                rev = _to_dec(cur.get("revenue"))
                components = {
                    "calk_recurring_revenue": str(rec_rev) if rec_rev is not None else None,
                    "revenue": str(rev) if rev is not None else None,
                }
                if rec_rev is None or rev is None:
                    return fail(
                        STATUS_MISSING_EVIDENCE,
                        "Recurring income ratio requires verified CALK segment revenue breakdown (mall/office/hotel recurring revenue).",
                    )
                if rev <= 0:
                    return fail(STATUS_UNDEFINED, "Revenue <= 0; recurring income ratio undefined.")
                val = rec_rev / rev
                basis_used = "calk_reported"
            else:
                return fail(STATUS_MISSING_EVIDENCE, f"No CALK evaluator registered for {mid}.")

        # Quarantine guard for CFO-based metrics
        elif "respect_source_quarantine" in spec.guards and cur.get("cfo_quarantined"):
            return fail(
                STATUS_HELD_SOURCE_CONFLICT,
                f"Cash flow from operations for {cur['filing_id']} is locked in `audit.karantina_arus_kas` due to unresolved cross-source conflict (PDF/XLSX/XBRL).",
                basis="quarantined",
            )

        # Standard deterministic evaluators
        elif mid == "core.total_assets":
            val = _to_dec(cur.get("assets"))
            components["assets"] = str(val) if val is not None else None
            attach_truth("total_aset")
            if val is None:
                return fail(STATUS_MISSING_EVIDENCE, "Total Assets missing in canonical extract.")

        elif mid == "core.net_profit":
            val = _to_dec(cur.get("net_profit"))
            components["net_profit"] = str(val) if val is not None else None
            attach_truth("laba_rugi_bersih_periode_berjalan")
            if val is None:
                return fail(STATUS_MISSING_EVIDENCE, "Net profit missing in canonical extract.")

        elif mid == "core.net_profit_yoy":
            v_cur = _to_dec(cur.get("net_profit"))
            v_prev = _to_dec(comp.get("net_profit")) if comp else None
            components = {
                "net_profit_cur": str(v_cur) if v_cur is not None else None,
                "net_profit_prior_comparable": str(v_prev) if v_prev is not None else None,
            }
            if v_cur is None or comp is None or v_prev is None:
                return fail(STATUS_INCOMPATIBLE_SCOPE, "Prior comparable YTD net profit unavailable for YoY calculation.")
            if comp.get("currency") != currency:
                return fail(STATUS_INCOMPATIBLE_SCOPE, "Currency mismatch between current and prior comparable period.")
            if v_prev <= 0:
                return fail(STATUS_UNDEFINED, "Prior comparable net profit <= 0; YoY % change is mathematically undefined/misleading.")
            val = (v_cur - v_prev) / abs(v_prev)

        elif mid == "cash.cfo":
            val = _to_dec(cur.get("cfo"))
            components["cfo"] = str(val) if val is not None else None
            attach_truth("arus_kas_neto_aktivitas_operasi")
            if val is None:
                return fail(STATUS_MISSING_EVIDENCE, "Operating cash flow missing in canonical extract.")

        elif mid == "bank.nii":
            val = _to_dec(cur.get("net_interest_income"))
            components["net_interest_income"] = str(val) if val is not None else None
            if val is None:
                return fail(STATUS_MISSING_EVIDENCE, "Net interest & sharia income missing.")

        elif mid == "bank.nii_yoy":
            v_cur = _to_dec(cur.get("net_interest_income"))
            v_prev = _to_dec(comp.get("net_interest_income")) if comp else None
            components = {
                "nii_cur": str(v_cur) if v_cur is not None else None,
                "nii_prior_comparable": str(v_prev) if v_prev is not None else None,
            }
            if v_cur is None or comp is None or v_prev is None:
                return fail(STATUS_INCOMPATIBLE_SCOPE, "Prior comparable YTD NII unavailable.")
            if comp.get("currency") != currency:
                return fail(STATUS_INCOMPATIBLE_SCOPE, "Currency mismatch on prior comparable NII.")
            if v_prev <= 0:
                return fail(STATUS_UNDEFINED, "Prior comparable NII <= 0; YoY growth undefined.")
            val = (v_cur - v_prev) / v_prev

        elif mid == "bank.nim_calc":
            nii_ann, ann_b, ann_notes = self._annualize_ytd(cur, "net_interest_income")
            ea_avg, avg_b, avg_comp = self._avg_instant(cur, prior_ye, "earning_assets")
            components = {"nii_annualized": str(nii_ann) if nii_ann is not None else None, **avg_comp}
            notes.extend(ann_notes)
            basis_used = f"{ann_b}_over_{avg_b}"
            if nii_ann is None or ea_avg is None:
                return fail(STATUS_MISSING_EVIDENCE, "NII or earning assets missing for NIM calculation.")
            if ea_avg <= 0:
                return fail(STATUS_UNDEFINED, "Average earning assets <= 0; NIM undefined.")
            val = nii_ann / ea_avg

        elif mid == "bank.cir_calc":
            opex = _to_dec(cur.get("operating_expenses_ex_ckpn"))
            nii = _to_dec(cur.get("net_interest_income"))
            ooi = _to_dec(cur.get("other_operating_income")) or Decimal("0")
            components = {
                "operating_expenses_ex_ckpn": str(opex) if opex is not None else None,
                "net_interest_income": str(nii) if nii is not None else None,
                "other_operating_income": str(ooi),
            }
            if opex is None or nii is None:
                return fail(STATUS_MISSING_EVIDENCE, "Bank operating expenses or NII missing for CIR calculation.")
            denom = nii + ooi
            if denom <= 0:
                return fail(STATUS_UNDEFINED, "Operating income (NII + non-interest income) <= 0; CIR undefined.")
            val = opex / denom

        elif mid == "bank.casa_ratio":
            casa = _to_dec(cur.get("casa_deposits"))
            dpk = _to_dec(cur.get("total_deposits"))
            components = {
                "casa_deposits": str(casa) if casa is not None else None,
                "total_deposits": str(dpk) if dpk is not None else None,
            }
            if casa is None or dpk is None:
                return fail(STATUS_MISSING_EVIDENCE, "CASA or Total Deposits missing.")
            if dpk <= 0:
                return fail(STATUS_UNDEFINED, "Total deposits <= 0; CASA ratio undefined.")
            val = casa / dpk
            if profile.accounting_regime == "psak_sharia":
                notes.append("Includes Wadiah demand/savings + Mudharabah demand/savings per Sharia banking convention.")

        elif mid == "bank.ldr_calc":
            loans = _to_dec(cur.get("total_loans_gross"))
            dpk = _to_dec(cur.get("total_deposits"))
            components = {
                "total_loans_gross": str(loans) if loans is not None else None,
                "total_deposits": str(dpk) if dpk is not None else None,
            }
            if loans is None or dpk is None:
                return fail(STATUS_MISSING_EVIDENCE, "Total gross loans/financing or deposits missing.")
            if dpk <= 0:
                return fail(STATUS_UNDEFINED, "Total deposits <= 0; LDR/FDR undefined.")
            val = loans / dpk

        elif mid == "bank.roe_parent":
            prof_ann, ann_b, ann_notes = self._annualize_ytd(cur, "parent_profit")
            eq_avg, avg_b, avg_comp = self._avg_instant(cur, prior_ye, "parent_equity")
            components = {"parent_profit_annualized": str(prof_ann) if prof_ann is not None else None, **avg_comp}
            notes.extend(ann_notes)
            basis_used = f"{ann_b}_over_{avg_b}"
            if prof_ann is None or eq_avg is None:
                return fail(STATUS_MISSING_EVIDENCE, "Parent profit or parent equity missing.")
            if eq_avg <= 0:
                return fail(STATUS_UNDEFINED, "Average parent equity <= 0; ROE undefined.")
            val = prof_ann / eq_avg

        elif mid == "bank.roa_pretax":
            pbt_ann, ann_b, ann_notes = self._annualize_ytd(cur, "profit_before_tax")
            ast_avg, avg_b, avg_comp = self._avg_instant(cur, prior_ye, "assets")
            components = {"profit_before_tax_annualized": str(pbt_ann) if pbt_ann is not None else None, **avg_comp}
            notes.extend(ann_notes)
            basis_used = f"{ann_b}_over_{avg_b}"
            if pbt_ann is None or ast_avg is None:
                return fail(STATUS_MISSING_EVIDENCE, "Profit before tax or assets missing.")
            if ast_avg <= 0:
                return fail(STATUS_UNDEFINED, "Average assets <= 0; ROA undefined.")
            val = pbt_ann / ast_avg

        elif mid == "nonfin.revenue":
            val = _to_dec(cur.get("revenue"))
            components["revenue"] = str(val) if val is not None else None
            if val is None:
                return fail(STATUS_MISSING_EVIDENCE, "Sales and revenue missing.")

        elif mid == "nonfin.revenue_yoy":
            v_cur = _to_dec(cur.get("revenue"))
            v_prev = _to_dec(comp.get("revenue")) if comp else None
            components = {
                "revenue_cur": str(v_cur) if v_cur is not None else None,
                "revenue_prior_comparable": str(v_prev) if v_prev is not None else None,
            }
            if v_cur is None or comp is None or v_prev is None:
                return fail(STATUS_INCOMPATIBLE_SCOPE, "Prior comparable YTD revenue unavailable.")
            if comp.get("currency") != currency:
                return fail(STATUS_INCOMPATIBLE_SCOPE, "Currency mismatch on prior comparable revenue.")
            if v_prev <= 0:
                return fail(STATUS_UNDEFINED, "Prior comparable revenue <= 0; YoY revenue growth undefined.")
            val = (v_cur - v_prev) / v_prev

        elif mid == "nonfin.gross_margin":
            gp = _to_dec(cur.get("gross_profit"))
            rev = _to_dec(cur.get("revenue"))
            components = {"gross_profit": str(gp) if gp is not None else None, "revenue": str(rev) if rev is not None else None}
            if gp is None:
                return fail(
                    STATUS_NOT_APPLICABLE,
                    "Gross profit is not segregated (issuer uses by-nature income statement presentation).",
                )
            if rev is None or rev <= 0:
                return fail(STATUS_UNDEFINED, "Revenue missing or <= 0; gross margin undefined.")
            val = gp / rev

        elif mid == "nonfin.operating_margin":
            ebit = _to_dec(cur.get("operating_profit"))
            rev = _to_dec(cur.get("revenue"))
            components = {"operating_profit": str(ebit) if ebit is not None else None, "revenue": str(rev) if rev is not None else None}
            if ebit is None or rev is None:
                return fail(STATUS_MISSING_EVIDENCE, "Operating profit or revenue missing.")
            if rev <= 0:
                return fail(STATUS_UNDEFINED, "Revenue <= 0; operating margin undefined.")
            val = ebit / rev

        elif mid == "nonfin.net_margin":
            np = _to_dec(cur.get("net_profit"))
            rev = _to_dec(cur.get("revenue"))
            components = {"net_profit": str(np) if np is not None else None, "revenue": str(rev) if rev is not None else None}
            if np is None or rev is None:
                return fail(STATUS_MISSING_EVIDENCE, "Net profit or revenue missing.")
            if rev <= 0:
                return fail(STATUS_UNDEFINED, "Revenue <= 0; net margin undefined.")
            val = np / rev

        elif mid == "nonfin.roe_parent":
            prof_ttm, flow_b, flow_notes, flow_comp = self._ttm_or_annualize(
                rows_by_ps, cur, comp, "parent_profit"
            )
            eq_avg, avg_b, avg_comp = self._avg_instant(cur, prior_ye, "parent_equity")
            components = {**flow_comp, **avg_comp}
            notes.extend(flow_notes)
            basis_used = f"{flow_b}_over_{avg_b}"
            if prof_ttm is None or eq_avg is None:
                return fail(STATUS_MISSING_EVIDENCE, "Parent profit or parent equity missing.")
            if eq_avg <= 0:
                return fail(STATUS_UNDEFINED, "Average parent equity <= 0 (negative equity); ROE undefined.")
            val = prof_ttm / eq_avg

        elif mid == "nonfin.roa":
            np_ttm, flow_b, flow_notes, flow_comp = self._ttm_or_annualize(
                rows_by_ps, cur, comp, "net_profit"
            )
            ast_avg, avg_b, avg_comp = self._avg_instant(cur, prior_ye, "assets")
            components = {**flow_comp, **avg_comp}
            notes.extend(flow_notes)
            basis_used = f"{flow_b}_over_{avg_b}"
            if np_ttm is None or ast_avg is None:
                return fail(STATUS_MISSING_EVIDENCE, "Net profit or total assets missing.")
            if ast_avg <= 0:
                return fail(STATUS_UNDEFINED, "Average total assets <= 0; ROA undefined.")
            val = np_ttm / ast_avg

        elif mid == "nonfin.current_ratio":
            ca = _to_dec(cur.get("current_assets"))
            cl = _to_dec(cur.get("current_liabilities"))
            components = {"current_assets": str(ca) if ca is not None else None, "current_liabilities": str(cl) if cl is not None else None}
            if ca is None or cl is None:
                return fail(STATUS_MISSING_EVIDENCE, "Current assets or current liabilities missing.")
            if cl <= 0:
                return fail(STATUS_UNDEFINED, "Current liabilities <= 0; current ratio undefined.")
            val = ca / cl

        elif mid == "nonfin.der":
            debt = _to_dec(cur.get("total_debt"))
            eq = _to_dec(cur.get("equity"))
            components = {"total_debt": str(debt) if debt is not None else None, "equity": str(eq) if eq is not None else None}
            if debt is None or eq is None:
                return fail(STATUS_MISSING_EVIDENCE, "Total debt or equity missing.")
            if eq <= 0:
                return fail(STATUS_UNDEFINED, "Total equity <= 0 (negative equity); DER undefined.")
            val = debt / eq

        elif mid == "nonfin.net_der":
            debt = _to_dec(cur.get("total_debt"))
            cash = _to_dec(cur.get("cash_and_equivalents"))
            eq = _to_dec(cur.get("equity"))
            components = {
                "total_debt": str(debt) if debt is not None else None,
                "cash_and_equivalents": str(cash) if cash is not None else None,
                "equity": str(eq) if eq is not None else None,
            }
            if debt is None or cash is None or eq is None:
                return fail(STATUS_MISSING_EVIDENCE, "Debt, cash, or equity missing.")
            if eq <= 0:
                return fail(STATUS_UNDEFINED, "Total equity <= 0; Net DER undefined.")
            val = (debt - cash) / eq

        elif mid == "nonfin.interest_coverage":
            ebit = _to_dec(cur.get("operating_profit"))
            fin_cost = _to_dec(cur.get("finance_costs"))
            components = {"operating_profit": str(ebit) if ebit is not None else None, "finance_costs": str(fin_cost) if fin_cost is not None else None}
            if ebit is None or fin_cost is None:
                return fail(STATUS_MISSING_EVIDENCE, "Operating profit or finance costs missing.")
            denom = abs(fin_cost)
            if denom == 0:
                return fail(STATUS_UNDEFINED, "Finance costs equal zero (no interest burden).")
            val = ebit / denom

        elif mid == "nonfin.earnings_cash_conversion":
            cfo = _to_dec(cur.get("cfo"))
            np = _to_dec(cur.get("net_profit"))
            components = {"cfo": str(cfo) if cfo is not None else None, "net_profit": str(np) if np is not None else None}
            if cfo is None or np is None:
                return fail(STATUS_MISSING_EVIDENCE, "CFO or net profit missing.")
            if np <= 0:
                return fail(STATUS_UNDEFINED, "Net profit <= 0; cash conversion multiple not meaningful.")
            val = cfo / np

        elif mid == "nonfin.cash_capex":
            capex = _to_dec(cur.get("capex_cash"))
            components["capex_cash"] = str(capex) if capex is not None else None
            if capex is None:
                return fail(STATUS_MISSING_EVIDENCE, "Cash capex outflow lines missing in XBRL cash flows.")
            val = capex

        elif mid == "nonfin.fcf_simple":
            cfo = _to_dec(cur.get("cfo"))
            capex = _to_dec(cur.get("capex_cash"))
            components = {"cfo": str(cfo) if cfo is not None else None, "capex_cash": str(capex) if capex is not None else None}
            if cfo is None or capex is None:
                return fail(STATUS_MISSING_EVIDENCE, "CFO or cash capex missing for free cash flow calculation.")
            val = cfo - capex

        elif mid == "property.inventory_to_assets":
            re_assets = _to_dec(cur.get("real_estate_assets"))
            assets = _to_dec(cur.get("assets"))
            components = {
                "real_estate_assets": str(re_assets) if re_assets is not None else None,
                "assets": str(assets) if assets is not None else None,
            }
            if re_assets is None or assets is None:
                return fail(STATUS_MISSING_EVIDENCE, "Real estate assets or total assets missing.")
            if assets <= 0:
                return fail(STATUS_UNDEFINED, "Total assets <= 0.")
            val = re_assets / assets

        elif mid == "property.contract_liabilities_proxy":
            cl_p = _to_dec(cur.get("contract_liabilities"))
            components["contract_liabilities"] = str(cl_p) if cl_p is not None else None
            if cl_p is None:
                return fail(STATUS_MISSING_EVIDENCE, "Contract liabilities / unearned revenue / customer advances missing.")
            val = cl_p
            status = STATUS_PROXY_USED
            notes.append("Proxy only: balance-sheet contract liabilities/unearned revenue reflects unrecognized presales stock, not annual marketing sales.")

        elif mid == "telco.capex_to_revenue":
            capex = _to_dec(cur.get("capex_cash"))
            rev = _to_dec(cur.get("revenue"))
            components = {"capex_cash": str(capex) if capex is not None else None, "revenue": str(rev) if rev is not None else None}
            if capex is None or rev is None:
                return fail(STATUS_MISSING_EVIDENCE, "Cash capex or revenue missing for capex intensity.")
            if rev <= 0:
                return fail(STATUS_UNDEFINED, "Revenue <= 0.")
            val = capex / rev

        elif mid == "retail.inventory_days":
            inv_avg, avg_b, avg_comp = self._avg_instant(cur, prior_ye, "inventories")
            cogs_ann, ann_b, ann_notes = self._annualize_ytd(cur, "cost_of_revenue")
            components = {**avg_comp, "cost_of_revenue_annualized": str(cogs_ann) if cogs_ann is not None else None}
            notes.extend(ann_notes)
            basis_used = f"{avg_b}_over_{ann_b}"
            if inv_avg is None or cogs_ann is None:
                return fail(STATUS_MISSING_EVIDENCE, "Inventories or cost of revenue missing.")
            if cogs_ann <= 0:
                return fail(STATUS_UNDEFINED, "Annualized cost of revenue <= 0; inventory days undefined.")
            val = (inv_avg / cogs_ann) * Decimal("365")

        elif mid == "retail.receivable_days":
            rec_avg, avg_b, avg_comp = self._avg_instant(cur, prior_ye, "trade_receivables")
            rev_ann, ann_b, ann_notes = self._annualize_ytd(cur, "revenue")
            components = {**avg_comp, "revenue_annualized": str(rev_ann) if rev_ann is not None else None}
            notes.extend(ann_notes)
            basis_used = f"{avg_b}_over_{ann_b}"
            if rec_avg is None or rev_ann is None:
                return fail(STATUS_MISSING_EVIDENCE, "Trade receivables or revenue missing.")
            if rev_ann <= 0:
                return fail(STATUS_UNDEFINED, "Annualized revenue <= 0; receivable days undefined.")
            val = (rec_avg / rev_ann) * Decimal("365")

        else:
            return fail(STATUS_NOT_APPLICABLE, f"No evaluator registered for metric {mid}.")

        rounded = _round_dec(val, spec.unit)
        val_f = float(rounded)
        rf = False
        rf_reason: str | None = None
        if spec.red_flag_below is not None and val_f < spec.red_flag_below:
            rf = True
            rf_reason = spec.red_flag_message or f"Below threshold {spec.red_flag_below}"
        elif spec.red_flag_above is not None and val_f > spec.red_flag_above:
            rf = True
            rf_reason = spec.red_flag_message or f"Above threshold {spec.red_flag_above}"

        return MetricResult(
            metric_id=spec.metric_id,
            title=spec.title,
            mode=spec.mode,
            unit=spec.unit,
            period_basis_spec=spec.period_basis,
            period_basis_used=basis_used,
            status=status,
            value=val_f,
            value_decimal_str=str(rounded),
            currency=currency,
            formula_display=spec.formula_display,
            components=components,
            notes=notes,
            red_flag=rf,
            red_flag_reason=rf_reason,
            provenance=provenance,
        )

    def _compute_single_issuer(
        self,
        con: duckdb.DuckDBPyConnection,
        ticker: str,
        period: str,
        calk_inputs: dict[str, Any] | None = None,
        what_if_inputs: dict[str, Any] | None = None,
        include_history: bool = True,
    ) -> tuple[IssuerProfile, dict[str, Any], list[MetricResult]]:
        t = ticker.upper()
        rows_by_ps = self._load_issuer_rows(con, t)
        cur = rows_by_ps.get((period, SCOPE_CURRENT))
        if cur is None:
            available = sorted({p for p, s in rows_by_ps if s == SCOPE_CURRENT})
            raise ValueError(f"Filing ({t}, {period}) not found in {self.facts_db}. Available periods: {available}")

        profile = get_issuer_profile(t, fallback_sector=cur["sector"])
        specs = get_metrics_for_group(profile.business_group)
        comp = rows_by_ps.get((period, SCOPE_PRIOR_COMPARABLE))
        prior_ye = rows_by_ps.get((period, SCOPE_PRIOR_YEAR_END))
        truth_map = self._load_truth_rows(con, cur["filing_id"])
        calk_in = calk_inputs or {}
        whatif_in = what_if_inputs or {}

        results: list[MetricResult] = []
        for spec in specs:
            mr = self._evaluate_spec(
                spec,
                profile=profile,
                cur=cur,
                comp=comp,
                prior_ye=prior_ye,
                rows_by_ps=rows_by_ps,
                calk_inputs=calk_in,
                what_if_inputs=whatif_in,
                truth_map=truth_map,
            )
            if include_history:
                all_periods = sorted(
                    {p for p, s in rows_by_ps if s == SCOPE_CURRENT},
                    key=lambda p: rows_by_ps[(p, SCOPE_CURRENT)]["period_end"],
                )
                series: list[dict[str, Any]] = []
                for p_hist in all_periods:
                    h_cur = rows_by_ps[(p_hist, SCOPE_CURRENT)]
                    h_comp = rows_by_ps.get((p_hist, SCOPE_PRIOR_COMPARABLE))
                    h_ye = rows_by_ps.get((p_hist, SCOPE_PRIOR_YEAR_END))
                    h_mr = self._evaluate_spec(
                        spec,
                        profile=profile,
                        cur=h_cur,
                        comp=h_comp,
                        prior_ye=h_ye,
                        rows_by_ps=rows_by_ps,
                        calk_inputs={},
                        what_if_inputs={},
                        truth_map={},
                    )
                    if h_mr.status in (STATUS_OK, STATUS_PROXY_USED, STATUS_HELD_SOURCE_CONFLICT):
                        series.append({
                            "period": p_hist,
                            "value": h_mr.value,
                            "status": h_mr.status,
                            "currency": h_mr.currency,
                            "basis": h_mr.period_basis_used,
                        })
                mr.historical_series = series
            results.append(mr)
        return profile, cur, results

    def build_fact_bundle(
        self,
        ticker: str,
        period: str,
        *,
        calk_inputs: dict[str, Any] | None = None,
        what_if_inputs: dict[str, Any] | None = None,
        include_peers: bool = True,
        include_history: bool = True,
    ) -> dict[str, Any]:
        """Compute full verified JSON payload for one issuer at one period."""
        con = self._connect()
        try:
            profile, cur, results = self._compute_single_issuer(
                con,
                ticker,
                period,
                calk_inputs=calk_inputs,
                what_if_inputs=what_if_inputs,
                include_history=include_history,
            )
            audit_row = self._load_audit_row(con, cur["filing_id"])

            peer_tickers = get_peer_tickers(profile.ticker)
            peer_results: dict[str, tuple[str, dict[str, MetricResult]]] = {}
            missing_peers: list[str] = []
            if include_peers:
                for pt in peer_tickers:
                    if pt == profile.ticker:
                        continue
                    try:
                        _, p_cur, p_res = self._compute_single_issuer(
                            con, pt, period, include_history=False
                        )
                        peer_results[pt] = (p_cur["currency"], {r.metric_id: r for r in p_res})
                    except ValueError:
                        missing_peers.append(pt)

            for r in results:
                spec = METRIC_SPECS[r.metric_id]
                if not include_peers or spec.mode in ("what_if_only", "reported_calk"):
                    continue
                peer_entries: list[tuple[str, float]] = []
                skipped_currency: list[str] = []
                if r.status in (STATUS_OK, STATUS_PROXY_USED) and r.value is not None:
                    peer_entries.append((profile.ticker, r.value))
                for pt, (p_curr, p_map) in peer_results.items():
                    pr = p_map.get(r.metric_id)
                    if pr is None or pr.status not in (STATUS_OK, STATUS_PROXY_USED) or pr.value is None:
                        continue
                    if spec.unit == "currency_full" and p_curr != cur["currency"]:
                        skipped_currency.append(pt)
                        continue
                    peer_entries.append((pt, pr.value))

                if len(peer_entries) >= 2:
                    vals = sorted(v for _, v in peer_entries)
                    med = _percentile(vals, 0.5)
                    rev_sort = True if spec.higher_is_better is None else bool(spec.higher_is_better)
                    ranked = sorted(
                        peer_entries,
                        key=lambda x: x[1],
                        reverse=rev_sort,
                    )
                    issuer_rank = (
                        next(
                            (idx + 1 for idx, (tk, _) in enumerate(ranked) if tk == profile.ticker),
                            None,
                        )
                        if spec.higher_is_better is not None
                        else None
                    )
                    r.peer_benchmark = {
                        "peer_group": profile.peer_group,
                        "sample_count": len(peer_entries),
                        "peers_included": [tk for tk, _ in ranked],
                        "peers_excluded_currency": skipped_currency,
                        "median": round(med, 6),
                        "p25": round(_percentile(vals, 0.25), 6),
                        "p75": round(_percentile(vals, 0.75), 6),
                        "min": vals[0],
                        "max": vals[-1],
                        "issuer_rank": issuer_rank,
                        "higher_is_better": spec.higher_is_better,
                        "vs_peer_median_diff": round(r.value - med, 6) if r.value is not None else None,
                    }

            red_flags = [
                {
                    "metric_id": r.metric_id,
                    "title": r.title,
                    "status": r.status,
                    "value": r.value,
                    "reason": r.red_flag_reason,
                }
                for r in results
                if r.red_flag
            ]

            warnings = list(profile.comparability_notes)
            if cur.get("cfo_quarantined"):
                warnings.append(
                    f"CFO quarantined in audit.karantina_arus_kas for {cur['filing_id']}; cashflow ratios locked."
                )
            if audit_row and audit_row.get("issues"):
                warnings.append(f"Extraction audit note: {audit_row['issues']}")

            return {
                "schema_version": "1.0.0",
                "issuer": asdict(profile),
                "filing": {
                    "filing_id": cur["filing_id"],
                    "period": cur["period"],
                    "period_start": str(cur["period_start"]) if cur["period_start"] else None,
                    "period_end": str(cur["period_end"]) if cur["period_end"] else None,
                    "currency": cur["currency"],
                    "source_kind": cur["source_kind"],
                    "cfo_quarantined": bool(cur["cfo_quarantined"]),
                    "available_periods": sorted(
                        {p for p, s in self._load_issuer_rows(con, profile.ticker) if s == SCOPE_CURRENT}
                    ),
                },
                "extraction_audit": audit_row,
                "metrics": [asdict(r) for r in results],
                "red_flags": red_flags,
                "warnings": warnings,
                "peer_context": {
                    "peer_group": profile.peer_group,
                    "configured_peers": peer_tickers,
                    "peers_missing_period": missing_peers,
                },
            }
        finally:
            con.close()

    def compare_issuers(
        self,
        tickers: list[str],
        period: str,
        *,
        what_if_by_ticker: dict[str, dict[str, Any]] | None = None,
        calk_by_ticker: dict[str, dict[str, Any]] | None = None,
        include_history: bool = False,
    ) -> dict[str, Any]:
        """Produce structured side-by-side comparison matrix across 2+ issuers."""
        if len(tickers) < 2:
            raise ValueError("compare_issuers requires at least 2 tickers.")
        what_if_map = {k.upper(): v for k, v in (what_if_by_ticker or {}).items()}
        calk_map = {k.upper(): v for k, v in (calk_by_ticker or {}).items()}

        bundles = {}
        con = self._connect()
        try:
            for tk in tickers:
                tu = tk.upper()
                profile, cur, results = self._compute_single_issuer(
                    con,
                    tu,
                    period,
                    calk_inputs=calk_map.get(tu),
                    what_if_inputs=what_if_map.get(tu),
                    include_history=include_history,
                )
                bundles[tu] = {
                    "profile": asdict(profile),
                    "filing_id": cur["filing_id"],
                    "currency": cur["currency"],
                    "source_kind": cur["source_kind"],
                    "cfo_quarantined": bool(cur["cfo_quarantined"]),
                    "metrics": {r.metric_id: asdict(r) for r in results},
                }
        finally:
            con.close()

        # Union of metric IDs in canonical registry order
        all_metric_ids = [
            mid for mid in METRIC_SPECS
            if any(mid in b["metrics"] for b in bundles.values())
        ]
        currencies = {b["currency"] for b in bundles.values()}
        mixed_currency = len(currencies) > 1

        comparison_rows: list[dict[str, Any]] = []
        for mid in all_metric_ids:
            spec = METRIC_SPECS[mid]
            row_vals: dict[str, Any] = {}
            comparable: list[tuple[str, float]] = []
            for tk, b in bundles.items():
                m = b["metrics"].get(mid)
                if m is None:
                    row_vals[tk] = {"status": STATUS_NOT_APPLICABLE, "value": None}
                else:
                    row_vals[tk] = {
                        "status": m["status"],
                        "value": m["value"],
                        "basis": m["period_basis_used"],
                        "red_flag": m["red_flag"],
                        "currency": m["currency"],
                    }
                    if m["status"] in (STATUS_OK, STATUS_PROXY_USED) and m["value"] is not None:
                        comparable.append((tk, m["value"]))

            leader = None
            if (
                len(comparable) >= 2
                and spec.higher_is_better is not None
                and not (mixed_currency and spec.unit == "currency_full")
            ):
                best = max(comparable, key=lambda x: x[1]) if spec.higher_is_better else min(comparable, key=lambda x: x[1])
                leader = best[0]

            comparison_rows.append({
                "metric_id": mid,
                "title": spec.title,
                "unit": spec.unit,
                "higher_is_better": spec.higher_is_better,
                "values": row_vals,
                "leader": leader,
                "cross_currency_warning": mixed_currency and spec.unit == "currency_full",
            })

        return {
            "schema_version": "1.0.0",
            "period": period,
            "tickers": [t.upper() for t in tickers],
            "mixed_currency": mixed_currency,
            "issuers": {
                tk: (dict(b) if include_history else {k: v for k, v in b.items() if k != "metrics"})
                for tk, b in bundles.items()
            },
            "comparison_matrix": comparison_rows,
        }
