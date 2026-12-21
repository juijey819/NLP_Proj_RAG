"""Deterministic XBRL + XLSX canonical fact extractor for IndoFundamental.

Reads 335 BEI/IDX filings referenced in ``indofundamental.duckdb`` (strictly
read-only) and stores normalized XBRL/XLSX accounting facts, canonical financial
accounts, quarantined cash-flow locks, and reconciliation audit results in a
separate DuckDB store (``storage/xbrl_facts.duckdb``).

Key safety guarantees:
- ``indofundamental.duckdb`` is always opened with ``read_only=True``.
- Monetary facts use XBRL unit resolution (IDR vs USD); numeric values are not
  multiplied by ``decimals`` because BEI XBRL instance values are already full units.
- XLSX fallback filings (missing ``Instance.zip``) read their currency and
  rounding multiplier directly from worksheet ``1000000``.
- Debt instruments never double-count parent totals alongside current/long-term
  splits.
- Cash flow from operations quarantined in ``audit.karantina_arus_kas`` is flagged
  ``cfo_quarantined=True`` so downstream calculators block unverified ratios.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import logging
from pathlib import Path
import re
from time import perf_counter
from typing import Any
import zipfile

import duckdb
import lxml.etree as LET
import openpyxl

from calc_engine.sector_profiles import get_issuer_profile

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DB = PROJECT_ROOT / "indofundamental.duckdb"
DEFAULT_TARGET_DB = PROJECT_ROOT / "storage" / "xbrl_facts.duckdb"

# Canonical scopes stored per filing.
SCOPE_CURRENT = "current"
SCOPE_PRIOR_COMPARABLE = "prior_comparable"
SCOPE_PRIOR_YEAR_END = "prior_year_end"

# Canonical IDX context IDs ranked ahead of fallback auto-generated IDs when
# multiple non-dimensional contexts share identical dates.
CANONICAL_CONTEXT_PRIORITY = {
    "CurrentYearInstant": 0,
    "CurrentYearDuration": 0,
    "PriorEndYearInstant": 1,
    "PriorYearInstant": 1,
    "PriorYearDuration": 1,
}

# Tags whose values are percentages/ratios/counts rather than currency flows.
NON_MONETARY_SUBSTRINGS = (
    "pershare",
    "earningspershare",
    "yieldrate",
    "indicativeprofitsharing",
    "nonperformingfinancing",
    "nonperformingloan",
    "numberofshares",
    "averageweightednumberofshares",
    "typeof",
)
NON_MONETARY_TAG_RE = re.compile(r"(?:^ratio|ratio$)", re.IGNORECASE)

# Normalized English XLSX labels -> XBRL concept name equivalent.
XLSX_LABEL_MAP: dict[str, str] = {
    # Balance sheet - general / infra / property
    "total assets": "Assets",
    "total current assets": "CurrentAssets",
    "cash and cash equivalents": "CashAndCashEquivalents",
    "total inventories": "CurrentInventories",
    "inventories": "CurrentInventories",
    "trade receivables third parties": "TradeReceivablesThirdParties",
    "trade receivables related parties": "TradeReceivablesRelatedParties",
    "real estate assets": "RealEstateAssets",
    "current real estate assets": "CurrentRealEstateAssets",
    "non-current real estate assets": "NonCurrentRealEstateAssets",
    "total current liabilities": "CurrentLiabilities",
    "total liabilities": "Liabilities",
    "total equity attributable to equity owners of parent entity": "EquityAttributableToEquityOwnersOfParentEntity",
    "total equity": "Equity",
    "current contract liabilities": "CurrentContractLiabilities",
    "non-current contract liabilities": "NonCurrentContractLiabilities",
    "current unearned revenue": "CurrentUnearnedRevenue",
    "non-current unearned revenue": "NonCurrentUnearnedRevenue",
    "current deferred revenue": "CurrentDeferredRevenue",
    "non-current deferred revenue": "NonCurrentDeferredRevenue",
    "current advances from customers third parties": "CurrentAdvancesFromCustomersThirdParties",
    "current advances from customers related parties": "CurrentAdvancesFromCustomersRelatedParties",
    "non-current advances from customers third parties": "NonCurrentAdvancesFromCustomersThirdParties",
    "non-current advances from customers related parties": "NonCurrentAdvancesFromCustomersRelatedParties",
    # Non-bank debt families
    "short term bank loans": "ShortTermBankLoans",
    "short-term bank loans": "ShortTermBankLoans",
    "short-term non-bank loans": "ShortTermNonBankLoans",
    "current maturities of bank loans": "CurrentMaturitiesOfBankLoans",
    "long-term bank loans": "LongTermBankLoans",
    "bank loans": "BankLoans",
    "current maturities of bonds payable": "CurrentMaturitiesOfBondsPayable",
    "long-term bonds payable": "LongTermBondsPayable",
    "bonds payable": "BondsPayable",
    "convertible bonds": "ConvertibleBonds",
    "current maturities of sukuk": "CurrentMaturitiesOfSukuk",
    "long-term sukuk": "LongTermSukuk",
    "sukuk": "Sukuk",
    "current maturities of finance lease liabilities": "CurrentMaturitiesOfFinanceLeaseLiabilities",
    "long-term finance lease liabilities": "LongTermFinanceLeaseLiabilities",
    "finance lease liabilities": "FinanceLeaseLiabilities",
    "current maturities of other borrowings": "CurrentMaturitiesOfOtherBorrowings",
    "long-term other borrowings": "LongTermOtherBorrowings",
    "other borrowings": "OtherBorrowings",
    "current maturities of notes payable": "CurrentMaturitiesOfNotesPayable",
    "long-term notes payable": "LongTermNotesPayable",
    "total notes payable": "TotalNotesPayable",
    "current maturities of step loans": "CurrentMaturitiesOfStepLoans",
    "long-term step loans": "LongTermStepLoans",
    "current maturities of consumer financing payables": "CurrentMaturitiesOfConsumerFinancingPayables",
    "long-term consumer financing payables": "LongTermConsumerFinancingPayables",
    "long-term subordinated loans": "LongTermSubordinatedLoans",
    "long-term subordinated bonds": "LongTermSubordinatedBonds",
    "long-term non-bank financial institutions loan": "LongTermNonBankFinancialInstitutionsLoan",
    "long-term secured loans": "LongTermSecuredLoans",
    "long-term unsecured loans": "LongTermUnsecuredLoans",
    "long-term loans from government of the republic of indonesia": "LongTermLoansFromGovernmentOfTheRepublicOfIndonesia",
    # Income statement - general / infra / by nature
    "sales and revenue": "SalesAndRevenue",
    "cost of sales and revenue": "CostOfSalesAndRevenue",
    "total gross profit": "GrossProfit",
    "selling expenses": "SellingExpenses",
    "general and administrative expenses": "GeneralAndAdministrativeExpenses",
    "finance income": "FinanceIncome",
    "interest income": "InterestIncome",
    "interest and finance costs": "InterestAndFinanceCosts",
    "share of profit (loss) of associates accounted for using equity method": "ShareOfProfitLossOfAssociatesAccountedForUsingEquityMethod",
    "share of profit (loss) of joint ventures accounted for using equity method": "ShareOfProfitLossOfJointVenturesAccountedForUsingEquityMethod",
    "total profit from operation": "ProfitFromOperation",
    "total profit (loss) before tax": "ProfitLossBeforeIncomeTax",
    "total profit (loss) from continuing operations": "ProfitLossFromContinuingOperations",
    "total profit (loss)": "ProfitLoss",
    "profit (loss) attributable to parent entity": "ProfitLossAttributableToParentEntity",
    # Cash flow
    "total net cash flows received from (used in) operating activities": "NetCashFlowsReceivedFromUsedInOperatingActivities",
    "payments for acquisition of property, plant and equipment": "PaymentsForAcquisitionOfPropertyPlantAndEquipment",
    "payments for acquisition of property and equipment": "PaymentsForAcquisitionOfPropertyAndEquipment",
    "payments for acquisition of investment properties": "PaymentsForAcquisitionOfInvestmentProperties",
    "payments for acquisition of intangible assets": "PaymentsForAcquisitionOfIntangibleAssets",
    "payments for acquisition of exploration and evaluation assets": "PaymentsForAcquisitionOfExplorationAndEvaluationAssets",
    "payments for acquisition of mining properties": "PaymentsForAcquisitionOfMiningProperties",
    "payments for acquisition of plantation assets": "PaymentsForAcquisitionOfPlantationAssets",
    "payments for acquisition of toll road concession rights": "PaymentsForAcquisitionOfTollRoadConcessionRights",
    "proceeds from disposal (acquisition) of property and equipment": "ProceedsFromDisposalAcquisitionOfPropertyAndEquipment",
    "proceeds from disposal (acquisition) of investment properties": "ProceedsFromDisposalAcquisitionOfInvestmentProperties",
    # Banking / Sharia BS & P&L
    "temporary syirkah funds": "TemporarySyirkahFunds",
    "total temporary syirkah funds": "TemporarySyirkahFunds",
    "current accounts with bank indonesia": "CurrentAccountsWithBankIndonesia",
    "current accounts with other banks third parties": "CurrentAccountsWithOtherBanksThirdParties",
    "current accounts with other banks related parties": "CurrentAccountsWithOtherBanksRelatedParties",
    "placements with bank indonesia and other banks third parties": "PlacementsWithBankIndonesiaAndOtherBanksThirdParties",
    "placements with bank indonesia and other banks related parties": "PlacementsWithBankIndonesiaAndOtherBanksRelatedParties",
    "marketable securities third parties": "MarketableSecuritiesThirdParties",
    "marketable securities related parties": "MarketableSecuritiesRelatedParties",
    "government bonds": "GovernmentBonds",
    "other financial assets": "OtherFinancialAssets",
    "securities purchased under agreement to resale": "SecuritiesPurchasedUnderAgreementToResale",
    "bills and other receivables third parties": "BillsAndOtherReceivablesThirdParties",
    "bills and other receivables related parties": "BillsAndOtherReceivablesRelatedParties",
    "acceptance receivables third parties": "AcceptanceReceivablesThirdParties",
    "acceptance receivables related parties": "AcceptanceReceivablesRelatedParties",
    "loans third parties": "LoansThirdParties",
    "loans related parties": "LoansRelatedParties",
    "allowance for impairment losses for loans": "AllowanceForImpairmentLossesForLoans",
    "consumer financing receivables third parties": "ConsumerFinancingReceivablesThirdParties",
    "consumer financing receivables related parties": "ConsumerFinancingReceivablesRelatedParties",
    "lease investments third parties": "LeaseInvestmentsThirdParties",
    "lease investments related parties": "LeaseInvestmentsRelatedParties",
    "receivables from customers third parties": "ReceivablesFromCustomersThirdParties",
    "receivables from customers related parties": "ReceivablesFromCustomersRelatedParties",
    "total loans gross": "TotalLoansGross",
    "total loans net": "TotalLoansNet",
    "sharia receivables gross": "ShariaReceivablesGross",
    "sharia receivables net": "ShariaReceivablesNet",
    "current accounts": "CurrentAccounts",
    "current accounts third parties": "CurrentAccountsThirdParties",
    "current accounts related parties": "CurrentAccountsRelatedParties",
    "savings deposits": "SavingsDeposits",
    "savings third parties": "SavingsThirdParties",
    "savings related parties": "SavingsRelatedParties",
    "time deposits": "TimeDeposits",
    "time deposits third parties": "TimeDepositsThirdParties",
    "time deposits related parties": "TimeDepositsRelatedParties",
    "wadiah demand deposits": "WadiahDemandDeposits",
    "wadiah demand deposits third parties": "WadiahDemandDepositsThirdParties",
    "wadiah demand deposits related parties": "WadiahDemandDepositsRelatedParties",
    "wadiah savings deposits": "WadiahSavingsDeposits",
    "wadiah savings third parties": "WadiahSavingsThirdParties",
    "wadiah savings related parties": "WadiahSavingsRelatedParties",
    "mudharabah current account": "MudharabahCurrentAccount",
    "mudharabah current account third parties": "MudharabahCurrentAccountThirdParties",
    "mudharabah current account related parties": "MudharabahCurrentAccountRelatedParties",
    "mudharabah demand deposits": "MudharabahDemandDeposits",
    "mudharabah saving deposits third parties": "MudharabahSavingDepositsThirdParties",
    "mudharabah saving deposits related parties": "MudharabahSavingDepositsRelatedParties",
    "mudharabah saving deposits ummat": "MudharabahSavingDepositsUmmat",
    "mudharabah savings deposits": "MudharabahSavingsDeposits",
    "mudharabah time deposits": "MudharabahTimeDeposits",
    "mudharabah time deposits third parties": "MudharabahTimeDepositsThirdParties",
    "mudharabah time deposits related parties": "MudharabahTimeDepositsRelatedParties",
    "total mudharabah time deposits": "TotalMudharabahTimeDeposits",
    "wakalah deposits third parties": "WakalahDepositsThirdParties",
    "wakalah deposits related parties": "WakalahDepositsRelatedParties",
    "sharia deposits": "ShariaDeposits",
    "interest expenses": "InterestExpenses",
    "total interest and sharia income": "TotalInterestAndShariaIncome",
    "total interest and sharia expense": "TotalInterestAndShariaExpense",
    "subtotal sharia income": "SubtotalShariaIncome",
    "subtotal sharia expense": "SubtotalShariaExpense",
    "revenue from fund management as mudharib": "RevenueFromFundManagementAsMudharib",
    "third parties share on return of temporary syirkah funds": "ThirdPartiesShareOnReturnOfTemporarySyirkahFunds",
    "revenue from underwriting activities and selling fees": "RevenueFromUnderwritingActivitiesAndSellingFees",
    "revenue from insurance premiums": "RevenueFromInsurancePremiums",
    "other insurance income": "OtherInsuranceIncome",
    "claim expenses": "ClaimExpenses",
    "other insurance expenses": "OtherInsuranceExpenses",
    "provisions and commissions income from transactions other than loan": "ProvisionsAndCommissionsIncomeFromTransactionsOtherThanLoan",
    "revenue from trading transactions": "RevenueFromTradingTransactions",
    "realised gains (losses) on trading of marketable securities": "RealisedGainsLossesOnTradingOfMarketableSecurities",
    "gains (losses) on changes in fair value of marketable securities": "GainsLossesOnChangesInFairValueOfMarketableSecurities",
    "realised gains (losses) from derivative instruments": "RealisedGainsLossesFromDerivativeInstruments",
    "investments income": "InvestmentsIncome",
    "dividends income": "DividendsIncome",
    "revenue from recovery of written-off assets": "RevenueFromRecoveryOfWrittenOffAssets",
    "gains (losses) on changes in foreign exchange rates": "GainsLossesOnChangesInForeignExchangeRates",
    "gains (losses) on disposal of property and equipment": "GainsLossesOnDisposalOfPropertyAndEquipment",
    "gains (losses) on disposal of foreclosed assets": "GainsLossesOnDisposalOfForeclosedAssets",
    "other operating income": "OtherOperatingIncome",
    "allowances for impairment losses on earnings assets": "AllowancesForImpairmentLossesOnEarningsAssets",
    "allowances for impairment losses on non-earnings assets": "AllowancesForImpairmentLossesOnNonEarningsAssets",
    "reversal (expense) of estimated losses on commitments and contingencies": "ReversalExpenseOfEstimatedLossesOnCommitmentsAndContingencies",
    "recovery of impairment losses of financial assets": "RecoveryOfImpairmentLossesOfFinancialAssets",
    "rent, maintenance and improvement expenses": "RentMaintenanceAndImprovementExpenses",
    "other fees and commissions expenses": "OtherFeesAndCommissionsExpenses",
    "other operating expenses": "OtherOperatingExpenses",
    "personnel expenses": "PersonnelExpenses",
    "promotion expenses": "PromotionExpenses",
    "depreciation and amortisation expenses": "DepreciationAndAmortisationExpenses",
    "murabahah receivables third parties": "MurabahahReceivablesThirdParties",
    "murabahah receivables related parties": "MurabahahReceivablesRelatedParties",
    "musyarakah financing third parties": "MusyarakahFinancingThirdParties",
    "musyarakah financing related parties": "MusyarakahFinancingRelatedParties",
    "mudharabah financing third parties": "MudharabahFinancingThirdParties",
    "mudharabah financing related parties": "MudharabahFinancingRelatedParties",
    "ijarah receivables third parties": "IjarahReceivablesThirdParties",
    "ijarah receivables related parties": "IjarahReceivablesRelatedParties",
    "istishna receivables third parties": "IstishnaReceivablesThirdParties",
    "istishna receivables related parties": "IstishnaReceivablesRelatedParties",
    "qardh funds third parties": "QardhFundsThirdParties",
    "qardh funds related parties": "QardhFundsRelatedParties",
    "factoring receivables third parties": "FactoringReceivablesThirdParties",
    "factoring receivables related parties": "FactoringReceivablesRelatedParties",
}


@dataclass(frozen=True)
class ContextInfo:
    """Metadata describing an XBRL ``<context>`` element."""

    context_id: str
    has_dimension: bool
    instant_date: date | None
    start_date: date | None
    end_date: date | None


@dataclass(frozen=True)
class ParsedFact:
    """Single parsed XBRL or XLSX fact tied to a scope."""

    scope: str
    context_id: str
    tag: str
    value_num: Decimal | None
    value_text: str | None
    unit_raw: str
    period_start: date | None
    period_end: date | None
    instant_date: date | None
    source_kind: str


def _parse_iso_date(text: str | None) -> date | None:
    if not text:
        return None
    s = text.strip()[:10]
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _parse_decimal(text: Any) -> Decimal | None:
    if text is None or isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return Decimal(str(text))
    s = str(text).strip().replace(",", "")
    if not s:
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _same_month_day_approx(target: date, ref_year: int, ref_month: int, ref_day: int) -> bool:
    """Match comparable year-ago date allowing <=3 days tolerance (e.g. leap years)."""
    try:
        anchor = date(ref_year, ref_month, min(ref_day, 28 if ref_month == 2 else ref_day))
    except ValueError:
        anchor = date(ref_year, ref_month, 28)
    return abs((target - anchor).days) <= 3


def classify_xbrl_context(
    ctx: ContextInfo,
    period_end: date,
) -> list[str]:
    """Return matching canonical scopes for a non-dimensional XBRL context."""
    if ctx.has_dimension:
        return []
    scopes: list[str] = []
    cur_jan1 = date(period_end.year, 1, 1)
    prev_year = period_end.year - 1
    prev_dec31 = date(prev_year, 12, 31)
    prev_jan1 = date(prev_year, 1, 1)

    if ctx.instant_date is not None:
        if ctx.instant_date == period_end:
            scopes.append(SCOPE_CURRENT)
        if ctx.instant_date == prev_dec31:
            scopes.append(SCOPE_PRIOR_YEAR_END)
        if _same_month_day_approx(ctx.instant_date, prev_year, period_end.month, period_end.day):
            scopes.append(SCOPE_PRIOR_COMPARABLE)

    if ctx.start_date is not None and ctx.end_date is not None:
        if abs((ctx.start_date - cur_jan1).days) <= 3 and ctx.end_date == period_end:
            scopes.append(SCOPE_CURRENT)
        elif (
            abs((ctx.start_date - prev_jan1).days) <= 3
            and _same_month_day_approx(ctx.end_date, prev_year, period_end.month, period_end.day)
        ):
            scopes.append(SCOPE_PRIOR_COMPARABLE)

    return scopes


def _context_sort_key(ctx_id: str) -> tuple[int, str]:
    return (CANONICAL_CONTEXT_PRIORITY.get(ctx_id, 50), ctx_id)


def _extract_unit_currency(unit_el: LET._Element) -> str:
    measures: list[str] = []
    for sub in unit_el.iter():
        if isinstance(sub.tag, str) and sub.tag.rsplit("}", 1)[-1] == "measure":
            if sub.text:
                measures.append(sub.text.strip())
    return "|".join(measures)


def _is_monetary_tag(tag: str, unit_raw: str) -> bool:
    tl = tag.lower()
    if any(b in tl for b in NON_MONETARY_SUBSTRINGS) or NON_MONETARY_TAG_RE.search(tag):
        return False
    ul = unit_raw.lower()
    if "shares" in ul:
        return False
    return ("idr" in ul) or ("usd" in ul) or (ul == "")


def parse_xbrl_zip(xbrl_path: str | Path, period_end: date) -> tuple[dict[str, dict[str, ParsedFact]], str]:
    """Parse an IDX XBRL ``Instance.zip`` into scope -> {tag: ParsedFact} dicts.

    Returns ``(facts_by_scope, primary_currency)``.
    """
    xp = Path(xbrl_path)
    with zipfile.ZipFile(xp) as zf:
        candidates = [n for n in zf.namelist() if n.lower().endswith((".xbrl", ".xml"))]
        if not candidates:
            raise ValueError(f"No .xbrl/.xml instance file found inside {xp}")
        inst_name = max(candidates, key=lambda n: zf.getinfo(n).file_size)
        raw = zf.read(inst_name)

    root = LET.fromstring(raw)
    contexts: dict[str, ContextInfo] = {}
    units: dict[str, str] = {}
    raw_by_scope: dict[str, dict[str, tuple[tuple[int, str], ParsedFact]]] = {
        SCOPE_CURRENT: {},
        SCOPE_PRIOR_COMPARABLE: {},
        SCOPE_PRIOR_YEAR_END: {},
    }
    currency_counts: dict[str, int] = {"IDR": 0, "USD": 0}

    for el in root:
        qname = el.tag
        if not isinstance(qname, str):
            continue
        tag = qname.rsplit("}", 1)[-1]
        if tag == "context":
            cid = el.attrib.get("id", "")
            has_dim = False
            inst_d = sd = ed = None
            for sub in el:
                stag = sub.tag.rsplit("}", 1)[-1]
                if stag == "entity":
                    for g in sub:
                        if g.tag.rsplit("}", 1)[-1] == "segment":
                            has_dim = True
                elif stag == "scenario":
                    has_dim = True
                elif stag == "period":
                    for ch in sub:
                        ct = ch.tag.rsplit("}", 1)[-1]
                        if ct == "instant":
                            inst_d = _parse_iso_date(ch.text)
                        elif ct == "startDate":
                            sd = _parse_iso_date(ch.text)
                        elif ct == "endDate":
                            ed = _parse_iso_date(ch.text)
            contexts[cid] = ContextInfo(
                context_id=cid,
                has_dimension=has_dim,
                instant_date=inst_d,
                start_date=sd,
                end_date=ed,
            )
        elif tag == "unit":
            uid = el.attrib.get("id", "")
            units[uid] = _extract_unit_currency(el)
        elif "contextRef" in el.attrib and not tag.endswith("TextBlock"):
            cid = el.attrib["contextRef"]
            ctx = contexts.get(cid)
            if ctx is None:
                continue
            matched_scopes = classify_xbrl_context(ctx, period_end)
            if not matched_scopes:
                continue
            text = (el.text or "").strip()
            if not text:
                continue
            unit_raw = units.get(el.attrib.get("unitRef", ""), "")
            val_num = _parse_decimal(text) if _is_monetary_tag(tag, unit_raw) else None
            if "USD" in unit_raw.upper() and val_num is not None:
                currency_counts["USD"] += 1
            elif "IDR" in unit_raw.upper() and val_num is not None:
                currency_counts["IDR"] += 1
            prio = _context_sort_key(cid)
            for sc in matched_scopes:
                existing = raw_by_scope[sc].get(tag)
                if existing is None or prio < existing[0]:
                    raw_by_scope[sc][tag] = (
                        prio,
                        ParsedFact(
                            scope=sc,
                            context_id=cid,
                            tag=tag,
                            value_num=val_num,
                            value_text=text if val_num is None else None,
                            unit_raw=unit_raw,
                            period_start=ctx.start_date,
                            period_end=ctx.end_date,
                            instant_date=ctx.instant_date,
                            source_kind="xbrl",
                        ),
                    )

    facts_by_scope = {
        sc: {t: pair[1] for t, pair in items.items()}
        for sc, items in raw_by_scope.items()
    }
    primary_currency = "USD" if currency_counts["USD"] > currency_counts["IDR"] else "IDR"
    return facts_by_scope, primary_currency


def _normalize_xlsx_label(label: Any) -> str:
    return re.sub(r"\s+", " ", str(label or "").strip().lower())


def _detect_xlsx_metadata(ws: Any) -> tuple[str, Decimal]:
    currency = "IDR"
    scale = Decimal("1")
    for row in ws.iter_rows(values_only=True):
        vals = [str(v).strip() for v in row if v is not None]
        if not vals:
            continue
        joined = " ".join(vals).lower()
        if "mata uang pelaporan" in joined:
            if "usd" in joined or "dollar" in joined:
                currency = "USD"
            else:
                currency = "IDR"
        elif "pembulatan yang digunakan" in joined:
            if "miliaran" in joined or "in billion" in joined:
                scale = Decimal("1000000000")
            elif "jutaan" in joined or "in million" in joined:
                scale = Decimal("1000000")
            elif "ribuan" in joined or "in thousand" in joined:
                scale = Decimal("1000")
            else:
                scale = Decimal("1")
    return currency, scale


def parse_xlsx_fallback(xlsx_path: str | Path, period_end: date) -> tuple[dict[str, dict[str, ParsedFact]], str]:
    """Extract canonical tags from IDX ``*_FS.xlsx`` when ``xbrl_path`` is absent."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        currency, scale = _detect_xlsx_metadata(wb["1000000"])
        facts_by_scope: dict[str, dict[str, ParsedFact]] = {
            SCOPE_CURRENT: {},
            SCOPE_PRIOR_COMPARABLE: {},
            SCOPE_PRIOR_YEAR_END: {},
        }
        cur_jan1 = date(period_end.year, 1, 1)
        prev_dec31 = date(period_end.year - 1, 12, 31)
        prev_jan1 = date(period_end.year - 1, 1, 1)
        try:
            prev_comp_end = date(period_end.year - 1, period_end.month, min(period_end.day, 28 if period_end.month == 2 else period_end.day))
        except ValueError:
            prev_comp_end = date(period_end.year - 1, period_end.month, 28)

        unit_raw = f"iso4217:{currency}"
        for sname in wb.sheetnames:
            if len(sname) < 7 or not sname.isdigit():
                continue
            kind_digit = sname[1]
            if kind_digit not in ("2", "3", "5"):
                continue
            ws = wb[sname]
            for row in ws.iter_rows(values_only=True):
                non_null = [v for v in row if v is not None]
                if len(non_null) < 4:
                    continue
                en_label = _normalize_xlsx_label(non_null[-1])
                tag = XLSX_LABEL_MAP.get(en_label)
                if not tag or tag in facts_by_scope[SCOPE_CURRENT]:
                    continue
                cur_val = _parse_decimal(non_null[1])
                prev_val = _parse_decimal(non_null[2]) if len(non_null) >= 4 else None
                if cur_val is not None:
                    scaled = cur_val * scale
                    facts_by_scope[SCOPE_CURRENT][tag] = ParsedFact(
                        scope=SCOPE_CURRENT,
                        context_id="xlsx_current",
                        tag=tag,
                        value_num=scaled,
                        value_text=None,
                        unit_raw=unit_raw,
                        period_start=cur_jan1 if kind_digit in ("3", "5") else None,
                        period_end=period_end if kind_digit in ("3", "5") else None,
                        instant_date=period_end if kind_digit == "2" else None,
                        source_kind="xlsx_fallback",
                    )
                if prev_val is not None:
                    scaled_prev = prev_val * scale
                    prev_scope = SCOPE_PRIOR_YEAR_END if kind_digit == "2" else SCOPE_PRIOR_COMPARABLE
                    facts_by_scope[prev_scope][tag] = ParsedFact(
                        scope=prev_scope,
                        context_id=f"xlsx_{prev_scope}",
                        tag=tag,
                        value_num=scaled_prev,
                        value_text=None,
                        unit_raw=unit_raw,
                        period_start=prev_jan1 if kind_digit in ("3", "5") else None,
                        period_end=prev_comp_end if kind_digit in ("3", "5") else None,
                        instant_date=prev_dec31 if kind_digit == "2" else None,
                        source_kind="xlsx_fallback",
                    )
        return facts_by_scope, currency
    finally:
        wb.close()


def _num(facts: dict[str, ParsedFact], tag: str) -> Decimal | None:
    f = facts.get(tag)
    return f.value_num if f is not None else None


def _first(facts: dict[str, ParsedFact], *tags: str) -> Decimal | None:
    for t in tags:
        v = _num(facts, t)
        if v is not None:
            return v
    return None


def _sum_present(facts: dict[str, ParsedFact], tags: tuple[str, ...]) -> Decimal | None:
    found = False
    total = Decimal("0")
    for t in tags:
        v = _num(facts, t)
        if v is not None:
            total += v
            found = True
    return total if found else None


def _resolve_family(
    facts: dict[str, ParsedFact],
    total_tags: tuple[str, ...],
    part_tags: tuple[str, ...],
) -> Decimal | None:
    """Resolve an account group preferring its explicit subtotal over summing parts."""
    tot = _first(facts, *total_tags)
    if tot is not None:
        return tot
    return _sum_present(facts, part_tags)


def compute_nonfin_total_debt(facts: dict[str, ParsedFact]) -> Decimal | None:
    """Sum non-financial interest-bearing debt instruments without double-counting."""
    families = [
        # Short-term standalone credit facilities (never overlap with CurrentMaturities*)
        (("ShortTermBankLoans",), ()),
        (("ShortTermNonBankLoans",), ()),
        (("ShortTermOtherBorrowings",), ()),
        # Long-term + current-maturity families (use explicit total if tagged, else curr + LT)
        (("BankLoans",), ("CurrentMaturitiesOfBankLoans", "LongTermBankLoans")),
        (("BondsPayable",), ("CurrentMaturitiesOfBondsPayable", "LongTermBondsPayable")),
        (("ConvertibleBonds",), ()),
        (("Sukuk",), ("CurrentMaturitiesOfSukuk", "LongTermSukuk")),
        (("FinanceLeaseLiabilities",), ("CurrentMaturitiesOfFinanceLeaseLiabilities", "LongTermFinanceLeaseLiabilities")),
        (("OtherBorrowings",), ("CurrentMaturitiesOfOtherBorrowings", "LongTermOtherBorrowings")),
        (("TotalNotesPayable",), ("CurrentMaturitiesOfNotesPayable", "LongTermNotesPayable")),
        ((), ("CurrentMaturitiesOfConsumerFinancingPayables", "LongTermConsumerFinancingPayables")),
        ((), ("CurrentMaturitiesOfStepLoans", "LongTermStepLoans")),
        (("LongTermSubordinatedLoans",), ()),
        (("LongTermSubordinatedBonds",), ()),
        (("LongTermNonBankFinancialInstitutionsLoan",), ()),
        (("LongTermSecuredLoans",), ()),
        (("LongTermUnsecuredLoans",), ()),
        (("LongTermLoansFromGovernmentOfTheRepublicOfIndonesia",), ()),
    ]
    found = False
    total = Decimal("0")
    for tot_tags, part_tags in families:
        val = _resolve_family(facts, tot_tags, part_tags)
        if val is not None:
            total += val
            found = True
    return total if found else None


def compute_bank_accounts(facts: dict[str, ParsedFact]) -> dict[str, Decimal | None]:
    """Compute canonical banking/sharia accounts safely across Conv/Sharia/Hybrid."""
    conv_giro = _resolve_family(
        facts, ("CurrentAccounts",), ("CurrentAccountsThirdParties", "CurrentAccountsRelatedParties")
    )
    conv_sav = _resolve_family(
        facts, ("SavingsDeposits",), ("SavingsThirdParties", "SavingsRelatedParties")
    )
    conv_td = _resolve_family(
        facts, ("TimeDeposits",), ("TimeDepositsThirdParties", "TimeDepositsRelatedParties")
    )
    wadiah_giro = _resolve_family(
        facts, ("WadiahDemandDeposits",), ("WadiahDemandDepositsThirdParties", "WadiahDemandDepositsRelatedParties")
    )
    wadiah_sav = _resolve_family(
        facts, ("WadiahSavingsDeposits",), ("WadiahSavingsThirdParties", "WadiahSavingsRelatedParties")
    )
    mudh_giro = _resolve_family(
        facts,
        ("MudharabahDemandDeposits",),
        ("MudharabahCurrentAccount", "MudharabahCurrentAccountThirdParties", "MudharabahCurrentAccountRelatedParties"),
    )
    mudh_sav = _resolve_family(
        facts,
        ("MudharabahSavingsDeposits",),
        ("MudharabahSavingDepositsThirdParties", "MudharabahSavingDepositsRelatedParties", "MudharabahSavingDepositsUmmat"),
    )
    mudh_td = _resolve_family(
        facts,
        ("TotalMudharabahTimeDeposits",),
        ("MudharabahTimeDeposits", "MudharabahTimeDepositsThirdParties", "MudharabahTimeDepositsRelatedParties"),
    )
    wakalah_td = _sum_present(facts, ("WakalahDepositsThirdParties", "WakalahDepositsRelatedParties"))

    # Note: Conventional banks with a small Sharia unit sometimes tag Wadiah in
    # `ShariaDeposits` rather than explicit `WadiahDemandDeposits` / `WadiahSavingsDeposits`.
    explicit_wadiah = (wadiah_giro or Decimal("0")) + (wadiah_sav or Decimal("0"))
    fallback_sharia_wadiah = _num(facts, "ShariaDeposits") if explicit_wadiah == 0 else None

    casa_parts = [p for p in (conv_giro, conv_sav, wadiah_giro, wadiah_sav, mudh_giro, mudh_sav, fallback_sharia_wadiah) if p is not None]
    casa_deposits = sum(casa_parts, Decimal("0")) if casa_parts else None

    all_dep_parts = casa_parts + [p for p in (conv_td, mudh_td, wakalah_td) if p is not None]
    total_deposits = sum(all_dep_parts, Decimal("0")) if all_dep_parts else None

    loans_conv = _resolve_family(
        facts, ("TotalLoansGross",), ("LoansThirdParties", "LoansRelatedParties")
    )
    sharia_gross = _resolve_family(
        facts,
        ("ShariaReceivablesGross",),
        (
            "MurabahahReceivablesThirdParties",
            "MurabahahReceivablesRelatedParties",
            "MusyarakahFinancingThirdParties",
            "MusyarakahFinancingRelatedParties",
            "MudharabahFinancingThirdParties",
            "MudharabahFinancingRelatedParties",
            "IjarahReceivablesThirdParties",
            "IjarahReceivablesRelatedParties",
            "IstishnaReceivablesThirdParties",
            "IstishnaReceivablesRelatedParties",
            "QardhFundsThirdParties",
            "QardhFundsRelatedParties",
        ),
    )
    # In conventional + consolidated hybrid banks (e.g. BMRI consolidating BRIS),
    # check if ShariaReceivablesGross is already distinct or add when TotalLoansGross is absent.
    total_loans_gross: Decimal | None = None
    if loans_conv is not None and loans_conv > 0:
        if sharia_gross is not None and sharia_gross > 0 and _num(facts, "TotalLoansGross") is None:
            total_loans_gross = loans_conv + sharia_gross
        else:
            total_loans_gross = loans_conv
    elif sharia_gross is not None:
        total_loans_gross = sharia_gross

    # Earning assets (net carrying basis capped by Total Assets invariant)
    ca_other = _sum_present(facts, ("CurrentAccountsWithOtherBanksThirdParties", "CurrentAccountsWithOtherBanksRelatedParties"))
    placements = _sum_present(facts, ("PlacementsWithBankIndonesiaAndOtherBanksThirdParties", "PlacementsWithBankIndonesiaAndOtherBanksRelatedParties"))
    mkt_sec = _sum_present(facts, ("MarketableSecuritiesThirdParties", "MarketableSecuritiesRelatedParties"))
    bills = _sum_present(facts, ("BillsAndOtherReceivablesThirdParties", "BillsAndOtherReceivablesRelatedParties"))
    accept = _sum_present(facts, ("AcceptanceReceivablesThirdParties", "AcceptanceReceivablesRelatedParties"))
    cons_fin = _sum_present(facts, ("ConsumerFinancingReceivablesThirdParties", "ConsumerFinancingReceivablesRelatedParties"))
    lease_inv = _sum_present(facts, ("LeaseInvestmentsThirdParties", "LeaseInvestmentsRelatedParties"))
    cust_rec = _sum_present(facts, ("ReceivablesFromCustomersThirdParties", "ReceivablesFromCustomersRelatedParties"))
    net_loans = _num(facts, "TotalLoansNet")
    if net_loans is None and loans_conv is not None:
        net_loans = loans_conv - (_num(facts, "AllowanceForImpairmentLossesForLoans") or Decimal("0"))
    net_sharia = _num(facts, "ShariaReceivablesNet")
    if net_sharia is None and sharia_gross is not None and _num(facts, "TotalLoansNet") is None:
        net_sharia = sharia_gross - (_num(facts, "AllowanceForImpairmentLossesForShariaReceivables") or Decimal("0"))

    ea_parts = [
        _num(facts, "CurrentAccountsWithBankIndonesia"),
        ca_other,
        placements,
        mkt_sec,
        _num(facts, "GovernmentBonds"),
        _num(facts, "OtherFinancialAssets"),
        _num(facts, "SecuritiesPurchasedUnderAgreementToResale"),
        bills,
        accept,
        cons_fin,
        lease_inv,
        cust_rec,
        net_loans,
        net_sharia if (net_loans is None or net_loans == 0) else None,
    ]
    ea_vals = [v for v in ea_parts if v is not None]
    earning_assets = sum(ea_vals, Decimal("0")) if ea_vals else None

    # Income & expense items (handles Conv, Sharia, Hybrid UUS, and 2023 sign-flipped expenses)
    tot_int_sharia_inc = _num(facts, "TotalInterestAndShariaIncome")
    if tot_int_sharia_inc is not None:
        int_inc = tot_int_sharia_inc
    else:
        conv_inc = _num(facts, "InterestIncome")
        sharia_inc = _first(facts, "RevenueFromFundManagementAsMudharib", "SubtotalShariaIncome")
        if conv_inc is not None or sharia_inc is not None:
            int_inc = (conv_inc or Decimal("0")) + (sharia_inc or Decimal("0"))
        else:
            int_inc = None

    tot_int_sharia_exp = _num(facts, "TotalInterestAndShariaExpense")
    if tot_int_sharia_exp is not None:
        # Some 2023 XBRL filings store TotalInterestAndShariaExpense with a negative sign.
        int_exp = abs(tot_int_sharia_exp)
    else:
        conv_exp = _num(facts, "InterestExpenses")
        sharia_exp = _first(facts, "ThirdPartiesShareOnReturnOfTemporarySyirkahFunds", "SubtotalShariaExpense")
        if conv_exp is not None or sharia_exp is not None:
            int_exp = abs(conv_exp or Decimal("0")) + abs(sharia_exp or Decimal("0"))
        else:
            int_exp = None

    net_interest_income = (int_inc - int_exp) if (int_inc is not None and int_exp is not None) else None

    other_inc_tags = (
        "RevenueFromInsurancePremiums",
        "OtherInsuranceIncome",
        "RevenueFromUnderwritingActivitiesAndSellingFees",
        "ProvisionsAndCommissionsIncomeFromTransactionsOtherThanLoan",
        "RevenueFromTradingTransactions",
        "RealisedGainsLossesOnTradingOfMarketableSecurities",
        "GainsLossesOnChangesInFairValueOfMarketableSecurities",
        "RealisedGainsLossesFromDerivativeInstruments",
        "InvestmentsIncome",
        "DividendsIncome",
        "RevenueFromRecoveryOfWrittenOffAssets",
        "GainsLossesOnChangesInForeignExchangeRates",
        "GainsLossesOnDisposalOfPropertyAndEquipment",
        "GainsLossesOnDisposalOfForeclosedAssets",
        "OtherOperatingIncome",
    )
    other_operating_income = _sum_present(facts, other_inc_tags)

    opex_tags = (
        "GeneralAndAdministrativeExpenses",
        "SellingExpenses",
        "PersonnelExpenses",
        "RentMaintenanceAndImprovementExpenses",
        "PromotionExpenses",
        "DepreciationAndAmortisationExpenses",
        "OtherFeesAndCommissionsExpenses",
        "OtherOperatingExpenses",
        "ClaimExpenses",
        "OtherInsuranceExpenses",
    )
    operating_expenses_ex_ckpn = _sum_present(facts, opex_tags)

    # CKPN: combines EarningsAssets/NonEarnings/Commitments allowances & Recoveries tags.
    ckpn_earn = _num(facts, "AllowancesForImpairmentLossesOnEarningsAssets") or Decimal("0")
    ckpn_non = _num(facts, "AllowancesForImpairmentLossesOnNonEarningsAssets") or Decimal("0")
    ckpn_rev = _num(facts, "ReversalExpenseOfEstimatedLossesOnCommitmentsAndContingencies") or Decimal("0")
    rec_tags = (
        "RecoveryOfImpairmentLossesOfFinancialAssets",
        "RecoveryOfImpairmentLossesOfFinancialAssetsFinanceLease",
        "RecoveryOfImpairmentLossesOfNonfinancialAssets",
        "RecoveryOfImpairmentLossesOfNonfinancialAssetsRepossessedCollaterals",
        "RecoveryOfEstimatedLossesOfCommitmentsAndContingency",
    )
    rec_sum = _sum_present(facts, rec_tags) or Decimal("0")
    ckpn_expense = ckpn_earn + ckpn_non - ckpn_rev - rec_sum

    return {
        "casa_deposits": casa_deposits,
        "total_deposits": total_deposits,
        "total_loans_gross": total_loans_gross,
        "earning_assets": earning_assets,
        "temporary_syirkah_funds": _num(facts, "TemporarySyirkahFunds"),
        "net_interest_income": net_interest_income,
        "other_operating_income": other_operating_income,
        "operating_expenses_ex_ckpn": operating_expenses_ex_ckpn,
        "ckpn_expense": ckpn_expense,
    }


def compute_capex_cash(facts: dict[str, ParsedFact]) -> Decimal | None:
    """Compute positive cash capital expenditure magnitude without double-counting."""
    payment_tags = (
        "PaymentsForAcquisitionOfPropertyPlantAndEquipment",
        "PaymentsForAcquisitionOfPropertyAndEquipment",
        "PaymentsForAcquisitionOfInvestmentProperties",
        "PaymentsForAcquisitionOfIntangibleAssets",
        "PaymentsForAcquisitionOfExplorationAndEvaluationAssets",
        "PaymentsForAcquisitionOfMiningProperties",
        "PaymentsForAcquisitionOfPlantationAssets",
        "PaymentsForAcquisitionOfTollRoadConcessionRights",
    )
    direct = _sum_present(facts, payment_tags)
    if direct is not None and direct > 0:
        return abs(direct)

    # Bank direct cash flow format reports net ProceedsFromDisposalAcquisition* (negative = net outflow).
    net_ppe = _num(facts, "ProceedsFromDisposalAcquisitionOfPropertyAndEquipment")
    net_ip = _num(facts, "ProceedsFromDisposalAcquisitionOfInvestmentProperties")
    if net_ppe is not None or net_ip is not None:
        outflow = max(-(net_ppe or Decimal("0")), Decimal("0")) + max(-(net_ip or Decimal("0")), Decimal("0"))
        return outflow

    if direct is not None:
        return abs(direct)
    return None


def compute_operating_profit_nonfin(facts: dict[str, ParsedFact]) -> Decimal | None:
    """Resolve non-financial operating profit (EBIT) for both By-Function & By-Nature P&L."""
    explicit = _first(facts, "ProfitFromOperation", "OperatingProfit")
    if explicit is not None and explicit != 0:
        return explicit

    gross_profit = _num(facts, "GrossProfit")
    ga = _num(facts, "GeneralAndAdministrativeExpenses")
    selling = _num(facts, "SellingExpenses")
    if gross_profit is not None and (ga is not None or selling is not None):
        return (
            gross_profit
            - (selling or Decimal("0"))
            - (ga or Decimal("0"))
            + (_num(facts, "OtherOperatingIncome") or Decimal("0"))
            - (_num(facts, "OtherOperatingExpenses") or Decimal("0"))
        )

    pbt = _num(facts, "ProfitLossBeforeIncomeTax")
    if pbt is not None:
        fin_cost = _num(facts, "InterestAndFinanceCosts") or Decimal("0")
        fin_inc = _num(facts, "FinanceIncome") or Decimal("0")
        assoc = _num(facts, "ShareOfProfitLossOfAssociatesAccountedForUsingEquityMethod") or Decimal("0")
        jv = _num(facts, "ShareOfProfitLossOfJointVenturesAccountedForUsingEquityMethod") or Decimal("0")
        return pbt + fin_cost - fin_inc - assoc - jv
    return None


def build_canonical_row(
    *,
    filing_id: str,
    ticker: str,
    period: str,
    sector: str,
    scope: str,
    facts: dict[str, ParsedFact],
    currency: str,
    source_kind: str,
    cfo_quarantined: bool,
    fallback_period_end: date,
) -> dict[str, Any]:
    """Assemble one canonical_accounts row for a given filing & scope."""
    profile = get_issuer_profile(ticker, fallback_sector=sector)
    is_bank = profile.accounting_regime in ("psak_bank", "psak_sharia")

    sample_dur = next((f for f in facts.values() if f.period_start and f.period_end), None)
    sample_ins = next((f for f in facts.values() if f.instant_date), None)
    p_start = sample_dur.period_start if sample_dur else None
    p_end = (
        sample_dur.period_end
        if sample_dur
        else (sample_ins.instant_date if sample_ins else fallback_period_end)
    )

    assets = _num(facts, "Assets")
    liabilities = _num(facts, "Liabilities")
    equity = _num(facts, "Equity")
    parent_equity = _first(facts, "EquityAttributableToEquityOwnersOfParentEntity", "Equity")

    if is_bank:
        bank = compute_bank_accounts(facts)
        operating_profit = _first(facts, "ProfitFromOperation", "OperatingProfit")
        revenue = bank["net_interest_income"]
        cash_eq = _num(facts, "Cash")
        current_assets = None
        current_liabilities = None
        inventories = None
        trade_rec = None
        real_estate_assets = None
        contract_liabilities = None
        total_debt = None
    else:
        bank = {
            "casa_deposits": None,
            "total_deposits": None,
            "total_loans_gross": None,
            "earning_assets": None,
            "temporary_syirkah_funds": _num(facts, "TemporarySyirkahFunds"),
            "net_interest_income": None,
            "other_operating_income": None,
            "operating_expenses_ex_ckpn": None,
            "ckpn_expense": None,
        }
        operating_profit = compute_operating_profit_nonfin(facts)
        revenue = _first(facts, "SalesAndRevenue", "Revenue")
        cash_eq = _num(facts, "CashAndCashEquivalents")
        current_assets = _num(facts, "CurrentAssets")
        current_liabilities = _num(facts, "CurrentLiabilities")
        inventories = _first(facts, "CurrentInventories", "Inventories")
        trade_rec = _resolve_family(
            facts,
            ("TradeReceivables",),
            ("TradeReceivablesThirdParties", "TradeReceivablesRelatedParties"),
        )
        real_estate_assets = _resolve_family(
            facts,
            ("RealEstateAssets",),
            ("CurrentRealEstateAssets", "NonCurrentRealEstateAssets"),
        )
        contract_parts = _sum_present(
            facts,
            (
                "CurrentContractLiabilities",
                "NonCurrentContractLiabilities",
                "CurrentUnearnedRevenue",
                "NonCurrentUnearnedRevenue",
            ),
        )
        if contract_parts is None:
            contract_parts = _sum_present(
                facts,
                (
                    "CurrentAdvancesFromCustomersThirdParties",
                    "CurrentAdvancesFromCustomersRelatedParties",
                    "NonCurrentAdvancesFromCustomersThirdParties",
                    "NonCurrentAdvancesFromCustomersRelatedParties",
                ),
            )
        contract_liabilities = contract_parts
        total_debt = compute_nonfin_total_debt(facts)

    cfo = None if cfo_quarantined else _num(facts, "NetCashFlowsReceivedFromUsedInOperatingActivities")
    capex = compute_capex_cash(facts)

    return {
        "filing_id": filing_id,
        "ticker": ticker,
        "period": period,
        "sector": profile.idx_sector,
        "business_group": profile.business_group,
        "scope": scope,
        "period_start": p_start,
        "period_end": p_end,
        "currency": currency,
        "source_kind": source_kind,
        "accounting_regime": profile.accounting_regime,
        "assets": assets,
        "current_assets": current_assets,
        "cash_and_equivalents": cash_eq,
        "inventories": inventories,
        "trade_receivables": trade_rec,
        "real_estate_assets": real_estate_assets,
        "earning_assets": bank["earning_assets"],
        "total_loans_gross": bank["total_loans_gross"],
        "current_liabilities": current_liabilities,
        "liabilities": liabilities,
        "contract_liabilities": contract_liabilities,
        "total_debt": total_debt,
        "total_deposits": bank["total_deposits"],
        "casa_deposits": bank["casa_deposits"],
        "temporary_syirkah_funds": bank["temporary_syirkah_funds"],
        "equity": equity,
        "parent_equity": parent_equity,
        "revenue": revenue,
        "cost_of_revenue": _num(facts, "CostOfSalesAndRevenue"),
        "gross_profit": _num(facts, "GrossProfit"),
        "operating_profit": operating_profit,
        "profit_before_tax": _num(facts, "ProfitLossBeforeIncomeTax"),
        "net_profit": _first(facts, "ProfitLoss", "ProfitLossFromContinuingOperations"),
        "parent_profit": _first(facts, "ProfitLossAttributableToParentEntity", "ProfitLoss"),
        "finance_costs": _first(facts, "InterestAndFinanceCosts", "FinanceCosts"),
        "finance_income": _num(facts, "FinanceIncome"),
        "net_interest_income": bank["net_interest_income"],
        "other_operating_income": bank["other_operating_income"],
        "operating_expenses_ex_ckpn": bank["operating_expenses_ex_ckpn"],
        "ckpn_expense": bank["ckpn_expense"],
        "cfo": cfo,
        "cfo_quarantined": cfo_quarantined,
        "capex_cash": capex,
        "fx_rate_to_idr": None,
        "audit_notes": "cfo_held_source_conflict" if cfo_quarantined else None,
    }


def _extract_single_filing(args: tuple[Any, ...]) -> tuple[
    list[ParsedFact],
    list[dict[str, Any]],
    dict[str, Any],
]:
    (
        filing_id,
        ticker,
        period,
        sector,
        period_end,
        xbrl_path,
        xlsx_path,
        cfo_quarantined,
        truth_map,
    ) = args

    if isinstance(period_end, str):
        period_end = date.fromisoformat(period_end[:10])

    if xbrl_path and Path(xbrl_path).exists():
        facts_by_scope, currency = parse_xbrl_zip(xbrl_path, period_end)
        source_kind = "xbrl"
    elif xlsx_path and Path(xlsx_path).exists():
        facts_by_scope, currency = parse_xlsx_fallback(xlsx_path, period_end)
        source_kind = "xlsx_fallback"
    else:
        raise FileNotFoundError(f"Neither XBRL nor XLSX found for {filing_id}")

    all_raw: list[ParsedFact] = []
    canonical_rows: list[dict[str, Any]] = []
    cur_canonical: dict[str, Any] | None = None

    for scope in (SCOPE_CURRENT, SCOPE_PRIOR_COMPARABLE, SCOPE_PRIOR_YEAR_END):
        scope_facts = facts_by_scope.get(scope, {})
        if not scope_facts:
            continue
        all_raw.extend(scope_facts.values())
        c_row = build_canonical_row(
            filing_id=filing_id,
            ticker=ticker,
            period=period,
            sector=sector,
            scope=scope,
            facts=scope_facts,
            currency=currency,
            source_kind=source_kind,
            cfo_quarantined=cfo_quarantined if scope == SCOPE_CURRENT else False,
            fallback_period_end=period_end,
        )
        canonical_rows.append(c_row)
        if scope == SCOPE_CURRENT:
            cur_canonical = c_row

    audit = _audit_current_row(
        filing_id=filing_id,
        ticker=ticker,
        period=period,
        source_kind=source_kind,
        currency=currency,
        cur_row=cur_canonical,
        truth_map=truth_map,
    )
    return all_raw, canonical_rows, audit


def _close_match(a: Decimal | None, b: Decimal | None, rel_tol: Decimal = Decimal("0.001")) -> bool | None:
    if a is None or b is None:
        return None
    if b == 0:
        return abs(a) <= Decimal("1")
    return abs(a - b) / max(abs(a), abs(b), Decimal("1")) <= rel_tol


def _audit_current_row(
    *,
    filing_id: str,
    ticker: str,
    period: str,
    source_kind: str,
    currency: str,
    cur_row: dict[str, Any] | None,
    truth_map: dict[str, Decimal],
) -> dict[str, Any]:
    issues: list[str] = []
    if cur_row is None:
        return {
            "filing_id": filing_id,
            "ticker": ticker,
            "period": period,
            "source_kind": source_kind,
            "currency": currency,
            "bs_balanced": False,
            "bs_diff_pct": None,
            "debt_le_liab": None,
            "ea_le_assets": None,
            "bank_pl_diff_pct": None,
            "kalkulasi_aset_match": None,
            "kalkulasi_laba_match": None,
            "kalkulasi_cfo_match": None,
            "issues": "missing_current_scope",
        }

    assets = cur_row["assets"]
    liab = cur_row["liabilities"]
    eq = cur_row["equity"]
    tsf = cur_row["temporary_syirkah_funds"] or Decimal("0")
    bs_balanced = False
    bs_diff_pct: float | None = None
    if assets and liab is not None and eq is not None and assets != 0:
        rhs = liab + tsf + eq
        diff = abs(assets - rhs) / abs(assets)
        bs_diff_pct = float(diff * Decimal("100"))
        bs_balanced = diff <= Decimal("0.001")
        if not bs_balanced:
            issues.append(f"bs_imbalance({bs_diff_pct:.3f}%)")
    else:
        issues.append("missing_bs_totals")

    debt = cur_row["total_debt"]
    debt_le_liab: bool | None = None
    if debt is not None and liab is not None:
        debt_le_liab = debt <= liab * Decimal("1.001")
        if not debt_le_liab:
            issues.append("debt_exceeds_liabilities")

    ea = cur_row["earning_assets"]
    ea_le_assets: bool | None = None
    if ea is not None and assets is not None:
        ea_le_assets = ea <= assets * Decimal("1.005")
        if not ea_le_assets:
            issues.append("earning_assets_exceeds_assets")

    bank_pl_diff_pct: float | None = None
    if cur_row["accounting_regime"] in ("psak_bank", "psak_sharia"):
        nii = cur_row["net_interest_income"]
        ooi = cur_row["other_operating_income"] or Decimal("0")
        opex = cur_row["operating_expenses_ex_ckpn"] or Decimal("0")
        ckpn = cur_row["ckpn_expense"] or Decimal("0")
        pfo = cur_row["operating_profit"]
        if nii is not None and pfo is not None and abs(pfo) > 0:
            recon = nii + ooi - opex - ckpn
            diff_p = abs(recon - pfo) / max(abs(pfo), Decimal("1"))
            bank_pl_diff_pct = float(diff_p * Decimal("100"))
            if diff_p > Decimal("0.01"):
                issues.append(f"bank_pl_gap({bank_pl_diff_pct:.2f}%)")

    k_aset = _close_match(assets, truth_map.get("total_aset"))
    k_laba = _close_match(cur_row["net_profit"], truth_map.get("laba_rugi_bersih_periode_berjalan"))
    k_cfo = None if cur_row["cfo_quarantined"] else _close_match(cur_row["cfo"], truth_map.get("arus_kas_neto_aktivitas_operasi"))

    if k_aset is False:
        issues.append("mismatch_kalkulasi_aset")
    if k_laba is False:
        issues.append("mismatch_kalkulasi_laba")
    if k_cfo is False:
        issues.append("mismatch_kalkulasi_cfo")

    return {
        "filing_id": filing_id,
        "ticker": ticker,
        "period": period,
        "source_kind": source_kind,
        "currency": currency,
        "bs_balanced": bs_balanced,
        "bs_diff_pct": bs_diff_pct,
        "debt_le_liab": debt_le_liab,
        "ea_le_assets": ea_le_assets,
        "bank_pl_diff_pct": bank_pl_diff_pct,
        "kalkulasi_aset_match": k_aset,
        "kalkulasi_laba_match": k_laba,
        "kalkulasi_cfo_match": k_cfo,
        "issues": ";".join(issues) if issues else None,
    }


def _create_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        DROP TABLE IF EXISTS raw_xbrl_facts;
        DROP TABLE IF EXISTS canonical_accounts;
        DROP TABLE IF EXISTS extraction_audit;
        DROP TABLE IF EXISTS quarantined_metrics;
        DROP TABLE IF EXISTS audited_ground_truth;
    """)
    con.execute("""
        CREATE TABLE raw_xbrl_facts (
            filing_id VARCHAR NOT NULL,
            scope VARCHAR NOT NULL,
            context_id VARCHAR NOT NULL,
            tag VARCHAR NOT NULL,
            value_num DECIMAL(38,6),
            value_text VARCHAR,
            unit_raw VARCHAR,
            period_start DATE,
            period_end DATE,
            instant_date DATE,
            source_kind VARCHAR NOT NULL
        );
    """)
    con.execute("""
        CREATE TABLE canonical_accounts (
            filing_id VARCHAR NOT NULL,
            ticker VARCHAR NOT NULL,
            period VARCHAR NOT NULL,
            sector VARCHAR NOT NULL,
            business_group VARCHAR NOT NULL,
            scope VARCHAR NOT NULL,
            period_start DATE,
            period_end DATE,
            currency VARCHAR NOT NULL,
            source_kind VARCHAR NOT NULL,
            accounting_regime VARCHAR NOT NULL,
            assets DECIMAL(38,4),
            current_assets DECIMAL(38,4),
            cash_and_equivalents DECIMAL(38,4),
            inventories DECIMAL(38,4),
            trade_receivables DECIMAL(38,4),
            real_estate_assets DECIMAL(38,4),
            earning_assets DECIMAL(38,4),
            total_loans_gross DECIMAL(38,4),
            current_liabilities DECIMAL(38,4),
            liabilities DECIMAL(38,4),
            contract_liabilities DECIMAL(38,4),
            total_debt DECIMAL(38,4),
            total_deposits DECIMAL(38,4),
            casa_deposits DECIMAL(38,4),
            temporary_syirkah_funds DECIMAL(38,4),
            equity DECIMAL(38,4),
            parent_equity DECIMAL(38,4),
            revenue DECIMAL(38,4),
            cost_of_revenue DECIMAL(38,4),
            gross_profit DECIMAL(38,4),
            operating_profit DECIMAL(38,4),
            profit_before_tax DECIMAL(38,4),
            net_profit DECIMAL(38,4),
            parent_profit DECIMAL(38,4),
            finance_costs DECIMAL(38,4),
            finance_income DECIMAL(38,4),
            net_interest_income DECIMAL(38,4),
            other_operating_income DECIMAL(38,4),
            operating_expenses_ex_ckpn DECIMAL(38,4),
            ckpn_expense DECIMAL(38,4),
            cfo DECIMAL(38,4),
            cfo_quarantined BOOLEAN NOT NULL,
            capex_cash DECIMAL(38,4),
            fx_rate_to_idr DECIMAL(18,6),
            audit_notes VARCHAR,
            PRIMARY KEY (filing_id, scope)
        );
    """)
    con.execute("""
        CREATE TABLE extraction_audit (
            filing_id VARCHAR PRIMARY KEY,
            ticker VARCHAR NOT NULL,
            period VARCHAR NOT NULL,
            source_kind VARCHAR NOT NULL,
            currency VARCHAR NOT NULL,
            bs_balanced BOOLEAN NOT NULL,
            bs_diff_pct DOUBLE,
            debt_le_liab BOOLEAN,
            ea_le_assets BOOLEAN,
            bank_pl_diff_pct DOUBLE,
            kalkulasi_aset_match BOOLEAN,
            kalkulasi_laba_match BOOLEAN,
            kalkulasi_cfo_match BOOLEAN,
            issues VARCHAR
        );
    """)
    con.execute("""
        CREATE TABLE quarantined_metrics (
            filing_id VARCHAR NOT NULL,
            metric VARCHAR NOT NULL
        );
    """)
    con.execute("""
        CREATE TABLE audited_ground_truth (
            filing_id VARCHAR NOT NULL,
            ticker VARCHAR NOT NULL,
            period VARCHAR NOT NULL,
            metric VARCHAR NOT NULL,
            value DECIMAL(38,8),
            currency VARCHAR,
            evidence_id VARCHAR,
            pdf_path VARCHAR,
            page_pdf INTEGER,
            row_label VARCHAR,
            scale BIGINT
        );
    """)


def extract_all(
    source_db: Path = DEFAULT_SOURCE_DB,
    target_db: Path = DEFAULT_TARGET_DB,
    workers: int = 4,
    store_raw_tags_only_monetary: bool = True,
) -> dict[str, Any]:
    """Run batch extraction over all filings in ``source_db`` into ``target_db``."""
    t0 = perf_counter()
    src = duckdb.connect(str(source_db), read_only=True)
    try:
        filings = src.execute("""
            SELECT filing_id, ticker, period, sector, period_end, xbrl_path, xlsx_path
            FROM corpus.filings
            ORDER BY filing_id
        """).fetchall()
        quarantine_rows = src.execute(
            "SELECT filing_id, metric FROM audit.karantina_arus_kas"
        ).fetchall()
        truth_rows = src.execute("""
            SELECT filing_id, ticker, period, metric, value, currency,
                   evidence_id, pdf_path, page_pdf, row_label, scale
            FROM kalkulasi.fakta
        """).fetchall()
    finally:
        src.close()

    quarantined_cfo_filings = {
        fid for fid, metric in quarantine_rows if metric == "arus_kas_neto_aktivitas_operasi"
    }
    truth_by_filing: dict[str, dict[str, Decimal]] = {}
    for fid, _t, _p, metric, val, *_ in truth_rows:
        if val is not None:
            truth_by_filing.setdefault(fid, {})[metric] = Decimal(str(val))

    jobs = [
        (
            fid,
            ticker,
            period,
            sector,
            pend,
            xp,
            xlsxp,
            fid in quarantined_cfo_filings,
            truth_by_filing.get(fid, {}),
        )
        for fid, ticker, period, sector, pend, xp, xlsxp in filings
    ]

    raw_batch: list[tuple[Any, ...]] = []
    canonical_batch: list[dict[str, Any]] = []
    audit_batch: list[dict[str, Any]] = []

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_extract_single_filing, jobs, chunksize=8))
    else:
        results = [_extract_single_filing(j) for j in jobs]

    for (fid, *_), (raw_facts, can_rows, audit_row) in zip(jobs, results):
        for rf in raw_facts:
            if store_raw_tags_only_monetary and rf.value_num is None:
                continue
            raw_batch.append((
                fid,
                rf.scope,
                rf.context_id,
                rf.tag,
                rf.value_num,
                rf.value_text,
                rf.unit_raw,
                rf.period_start,
                rf.period_end,
                rf.instant_date,
                rf.source_kind,
            ))
        canonical_batch.extend(can_rows)
        audit_batch.append(audit_row)

    target_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target_db.with_suffix(".duckdb.tmp")
    tmp_wal = Path(str(tmp_db) + ".wal")
    tmp_csv = target_db.with_suffix(".raw_facts.tmp.csv")
    for stale in (tmp_db, tmp_wal, tmp_csv):
        if stale.exists():
            stale.unlink()

    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        for row in raw_batch:
            val_num = row[4]
            if val_num is not None and abs(val_num) >= Decimal("1e30"):
                val_num_s = ""
            elif val_num is not None:
                val_num_s = format(val_num.quantize(Decimal("0.000001")), "f")
            else:
                val_num_s = ""
            writer.writerow([
                row[0],
                row[1],
                row[2],
                row[3],
                val_num_s,
                "" if row[5] is None else row[5],
                "" if row[6] is None else row[6],
                row[7].isoformat() if row[7] else "",
                row[8].isoformat() if row[8] else "",
                row[9].isoformat() if row[9] else "",
                row[10],
            ])

    dst = duckdb.connect(str(tmp_db))
    try:
        dst.begin()
        _create_schema(dst)
        csv_sql_path = str(tmp_csv).replace("\\", "/")
        dst.execute(f"""
            INSERT INTO raw_xbrl_facts
            SELECT * FROM read_csv(
                '{csv_sql_path}',
                header = false,
                nullstr = '',
                columns = {{
                    'filing_id': 'VARCHAR',
                    'scope': 'VARCHAR',
                    'context_id': 'VARCHAR',
                    'tag': 'VARCHAR',
                    'value_num': 'DECIMAL(38,6)',
                    'value_text': 'VARCHAR',
                    'unit_raw': 'VARCHAR',
                    'period_start': 'DATE',
                    'period_end': 'DATE',
                    'instant_date': 'DATE',
                    'source_kind': 'VARCHAR'
                }}
            )
        """)
        if canonical_batch:
            cols = list(canonical_batch[0].keys())
            placeholders = ", ".join(["?"] * len(cols))
            dst.executemany(
                f"INSERT INTO canonical_accounts ({', '.join(cols)}) VALUES ({placeholders})",
                [tuple(r[c] for c in cols) for r in canonical_batch],
            )
        if audit_batch:
            acols = list(audit_batch[0].keys())
            aplaceholders = ", ".join(["?"] * len(acols))
            dst.executemany(
                f"INSERT INTO extraction_audit ({', '.join(acols)}) VALUES ({aplaceholders})",
                [tuple(r[c] for c in acols) for r in audit_batch],
            )
        dst.executemany("INSERT INTO quarantined_metrics VALUES (?, ?)", quarantine_rows)
        dst.executemany(
            "INSERT INTO audited_ground_truth VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            truth_rows,
        )
        dst.commit()
    finally:
        dst.close()
        if tmp_csv.exists():
            tmp_csv.unlink()

    if target_db.exists():
        target_db.unlink()
    tmp_db.replace(target_db)

    elapsed = round(perf_counter() - t0, 2)
    issues = [a for a in audit_batch if a["issues"]]
    summary = {
        "filings_total": len(filings),
        "canonical_rows": len(canonical_batch),
        "raw_fact_rows": len(raw_batch),
        "bs_balanced_count": sum(1 for a in audit_batch if a["bs_balanced"]),
        "issues_count": len(issues),
        "issues_sample": [(a["filing_id"], a["issues"]) for a in issues[:20]],
        "kalkulasi_aset_mismatches": [a["filing_id"] for a in audit_batch if a["kalkulasi_aset_match"] is False],
        "kalkulasi_laba_mismatches": [a["filing_id"] for a in audit_batch if a["kalkulasi_laba_match"] is False],
        "kalkulasi_cfo_mismatches": [a["filing_id"] for a in audit_batch if a["kalkulasi_cfo_match"] is False],
        "elapsed_s": elapsed,
        "target_db": str(target_db),
    }
    return summary


if __name__ == "__main__":
    import json
    result = extract_all()
    print(json.dumps(result, indent=2))
