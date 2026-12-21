"""Unit and live-corpus integration tests for IndoFundamental calculation engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

import duckdb

from calc_engine import (
    DEFAULT_TARGET_DB,
    FinancialCalculator,
    ISSUER_PROFILES,
    METRIC_SPECS,
    STATUS_HELD_SOURCE_CONFLICT,
    STATUS_INCOMPATIBLE_SCOPE,
    STATUS_MISSING_EVIDENCE,
    STATUS_NOT_APPLICABLE,
    STATUS_OK,
    STATUS_PROXY_USED,
    STATUS_UNDEFINED,
    STATUS_WHAT_IF_ONLY,
    get_issuer_profile,
    get_metrics_for_group,
    get_peer_tickers,
)
from calc_engine.xbrl_extractor import (
    ParsedFact,
    SCOPE_CURRENT,
    SCOPE_PRIOR_COMPARABLE,
    SCOPE_PRIOR_YEAR_END,
    _create_schema,
    compute_bank_accounts,
    compute_capex_cash,
    compute_nonfin_total_debt,
)


def _pf(tag: str, val: str, scope: str = SCOPE_CURRENT, unit: str = "iso4217:IDR") -> ParsedFact:
    return ParsedFact(
        scope=scope,
        context_id="ctx",
        tag=tag,
        value_num=Decimal(val),
        value_text=None,
        unit_raw=unit,
        period_start=None,
        period_end=None,
        instant_date=None,
        source_kind="xbrl",
    )


def _insert_canonical(con: duckdb.DuckDBPyConnection, row: dict) -> None:
    defaults = {
        "filing_id": f"{row['ticker']}-{row['period']}",
        "sector": "Properti & Real Estat",
        "business_group": "property",
        "scope": SCOPE_CURRENT,
        "period_start": None,
        "period_end": date(2025, 3, 31),
        "currency": "IDR",
        "source_kind": "xbrl",
        "accounting_regime": "psak_general",
        "assets": None,
        "current_assets": None,
        "cash_and_equivalents": None,
        "inventories": None,
        "trade_receivables": None,
        "real_estate_assets": None,
        "earning_assets": None,
        "total_loans_gross": None,
        "current_liabilities": None,
        "liabilities": None,
        "contract_liabilities": None,
        "total_debt": None,
        "total_deposits": None,
        "casa_deposits": None,
        "temporary_syirkah_funds": None,
        "equity": None,
        "parent_equity": None,
        "revenue": None,
        "cost_of_revenue": None,
        "gross_profit": None,
        "operating_profit": None,
        "profit_before_tax": None,
        "net_profit": None,
        "parent_profit": None,
        "finance_costs": None,
        "finance_income": None,
        "net_interest_income": None,
        "other_operating_income": None,
        "operating_expenses_ex_ckpn": None,
        "ckpn_expense": None,
        "cfo": None,
        "cfo_quarantined": False,
        "capex_cash": None,
        "fx_rate_to_idr": None,
        "audit_notes": None,
    }
    defaults.update(row)
    cols = list(defaults.keys())
    placeholders = ", ".join(["?"] * len(cols))
    con.execute(
        f"INSERT INTO canonical_accounts ({', '.join(cols)}) VALUES ({placeholders})",
        [defaults[c] for c in cols],
    )


class RegistryAndExtractorUnitTests(unittest.TestCase):
    def test_41_issuers_mapped_and_peers_resolved(self) -> None:
        self.assertEqual(len(ISSUER_PROFILES), 41)
        self.assertIn("BBRI", get_peer_tickers("BBCA"))
        self.assertEqual(get_issuer_profile("BRIS").accounting_regime, "psak_sharia")
        self.assertGreaterEqual(len(METRIC_SPECS), 30)
        bank_ids = {m.metric_id for m in get_metrics_for_group("bank_sharia")}
        self.assertIn("bank.casa_ratio", bank_ids)
        self.assertNotIn("nonfin.der", bank_ids)

    def test_debt_never_double_counts_parent_and_maturities(self) -> None:
        facts = {
            "ShortTermBankLoans": _pf("ShortTermBankLoans", "400"),
            "BankLoans": _pf("BankLoans", "1000"),
            "CurrentMaturitiesOfBankLoans": _pf("CurrentMaturitiesOfBankLoans", "300"),
            "LongTermBankLoans": _pf("LongTermBankLoans", "700"),
            "BondsPayable": _pf("BondsPayable", "500"),
            "CurrentMaturitiesOfBondsPayable": _pf("CurrentMaturitiesOfBondsPayable", "200"),
            "LongTermBondsPayable": _pf("LongTermBondsPayable", "300"),
            "CurrentMaturitiesOfFinanceLeaseLiabilities": _pf("CurrentMaturitiesOfFinanceLeaseLiabilities", "10"),
            "LongTermFinanceLeaseLiabilities": _pf("LongTermFinanceLeaseLiabilities", "40"),
            "CurrentMaturitiesOfSukuk": _pf("CurrentMaturitiesOfSukuk", "20"),
            "LongTermSukuk": _pf("LongTermSukuk", "80"),
        }
        # Expected: 400 + 1000 (not 2000!) + 500 (not 1000!) + (10+40) + (20+80) = 2050
        self.assertEqual(compute_nonfin_total_debt(facts), Decimal("2050"))

    def test_sharia_and_conventional_bank_deposit_aggregation(self) -> None:
        sharia_facts = {
            "WadiahDemandDeposits": _pf("WadiahDemandDeposits", "190"),
            "WadiahSavingsDeposits": _pf("WadiahSavingsDeposits", "560"),
            "MudharabahDemandDeposits": _pf("MudharabahDemandDeposits", "380"),
            "MudharabahSavingsDeposits": _pf("MudharabahSavingsDeposits", "810"),
            "TotalMudharabahTimeDeposits": _pf("TotalMudharabahTimeDeposits", "1240"),
            "ShariaReceivablesGross": _pf("ShariaReceivablesGross", "2840"),
            "ShariaReceivablesNet": _pf("ShariaReceivablesNet", "2730"),
            "TotalInterestAndShariaIncome": _pf("TotalInterestAndShariaIncome", "670"),
            "TotalInterestAndShariaExpense": _pf("TotalInterestAndShariaExpense", "230"),
            "GeneralAndAdministrativeExpenses": _pf("GeneralAndAdministrativeExpenses", "155"),
            "OtherOperatingExpenses": _pf("OtherOperatingExpenses", "130"),
            "OtherOperatingIncome": _pf("OtherOperatingIncome", "140"),
        }
        acc = compute_bank_accounts(sharia_facts)
        self.assertEqual(acc["casa_deposits"], Decimal("1940"))
        self.assertEqual(acc["total_deposits"], Decimal("3180"))
        self.assertEqual(acc["total_loans_gross"], Decimal("2840"))
        self.assertEqual(acc["net_interest_income"], Decimal("440"))

    def test_capex_handles_bank_signed_disposal_acquisition_and_nonfin_payments(self) -> None:
        bank_cf = {"ProceedsFromDisposalAcquisitionOfPropertyAndEquipment": _pf("ProceedsFromDisposalAcquisitionOfPropertyAndEquipment", "-3923")}
        self.assertEqual(compute_capex_cash(bank_cf), Decimal("3923"))

        prop_cf = {
            "PaymentsForAcquisitionOfInvestmentProperties": _pf("PaymentsForAcquisitionOfInvestmentProperties", "85"),
            "PaymentsForAcquisitionOfPropertyAndEquipment": _pf("PaymentsForAcquisitionOfPropertyAndEquipment", "15"),
        }
        self.assertEqual(compute_capex_cash(prop_cf), Decimal("100"))

    def test_bank_uus_signed_expense_and_bbca_negative_recovery(self) -> None:
        bbtn_uus = {
            "InterestIncome": _pf("InterestIncome", "25472"),
            "InterestExpenses": _pf("InterestExpenses", "16267"),
            "RevenueFromFundManagementAsMudharib": _pf("RevenueFromFundManagementAsMudharib", "4069"),
            "ThirdPartiesShareOnReturnOfTemporarySyirkahFunds": _pf("ThirdPartiesShareOnReturnOfTemporarySyirkahFunds", "-1781"),
            "AllowancesForImpairmentLossesOnEarningsAssets": _pf("AllowancesForImpairmentLossesOnEarningsAssets", "2022"),
            "RecoveryOfImpairmentLossesOfFinancialAssets": _pf("RecoveryOfImpairmentLossesOfFinancialAssets", "41"),
        }
        res_uus = compute_bank_accounts(bbtn_uus)
        self.assertEqual(res_uus["net_interest_income"], Decimal("11493"))
        self.assertEqual(res_uus["ckpn_expense"], Decimal("1981"))

        signed_2023 = {
            "TotalInterestAndShariaIncome": _pf("TotalInterestAndShariaIncome", "6678"),
            "TotalInterestAndShariaExpense": _pf("TotalInterestAndShariaExpense", "-3603"),
            "RecoveryOfImpairmentLossesOfFinancialAssets": _pf("RecoveryOfImpairmentLossesOfFinancialAssets", "-2034"),
        }
        res_2023 = compute_bank_accounts(signed_2023)
        self.assertEqual(res_2023["net_interest_income"], Decimal("3075"))
        self.assertEqual(res_2023["ckpn_expense"], Decimal("2034"))


class SyntheticCalculatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_facts.duckdb"
        con = duckdb.connect(str(self.db_path))
        _create_schema(con)

        # Property issuer BSDE: 2024-Q4 + 2025-Q1 (with 2024-Q1 comparable + 2024-12-31 YE)
        _insert_canonical(con, {
            "ticker": "BSDE",
            "period": "2024-Q4",
            "business_group": "property",
            "period_start": date(2024, 1, 1),
            "period_end": date(2024, 12, 31),
            "assets": Decimal("68000"),
            "current_assets": Decimal("40000"),
            "current_liabilities": Decimal("12000"),
            "liabilities": Decimal("24000"),
            "cash_and_equivalents": Decimal("9000"),
            "total_debt": Decimal("13500"),
            "equity": Decimal("44000"),
            "parent_equity": Decimal("40000"),
            "real_estate_assets": Decimal("32000"),
            "contract_liabilities": Decimal("5000"),
            "revenue": Decimal("12000"),
            "gross_profit": Decimal("8000"),
            "operating_profit": Decimal("5000"),
            "net_profit": Decimal("4000"),
            "parent_profit": Decimal("3800"),
            "finance_costs": Decimal("1000"),
            "cfo": Decimal("3500"),
            "capex_cash": Decimal("800"),
        })
        _insert_canonical(con, {
            "ticker": "BSDE",
            "period": "2025-Q1",
            "business_group": "property",
            "scope": SCOPE_CURRENT,
            "period_start": date(2025, 1, 1),
            "period_end": date(2025, 3, 31),
            "assets": Decimal("70000"),
            "current_assets": Decimal("42000"),
            "current_liabilities": Decimal("14000"),
            "liabilities": Decimal("25000"),
            "cash_and_equivalents": Decimal("10000"),
            "total_debt": Decimal("14000"),
            "equity": Decimal("45000"),
            "parent_equity": Decimal("42000"),
            "real_estate_assets": Decimal("35000"),
            "contract_liabilities": Decimal("5500"),
            "revenue": Decimal("3000"),
            "gross_profit": Decimal("2000"),
            "operating_profit": Decimal("1200"),
            "net_profit": Decimal("1000"),
            "parent_profit": Decimal("950"),
            "finance_costs": Decimal("300"),
            "cfo": Decimal("900"),
            "capex_cash": Decimal("200"),
        })
        _insert_canonical(con, {
            "ticker": "BSDE",
            "period": "2025-Q1",
            "business_group": "property",
            "scope": SCOPE_PRIOR_COMPARABLE,
            "period_start": date(2024, 1, 1),
            "period_end": date(2024, 3, 31),
            "revenue": Decimal("2500"),
            "net_profit": Decimal("800"),
            "parent_profit": Decimal("750"),
        })
        _insert_canonical(con, {
            "ticker": "BSDE",
            "period": "2025-Q1",
            "business_group": "property",
            "scope": SCOPE_PRIOR_YEAR_END,
            "period_end": date(2024, 12, 31),
            "assets": Decimal("68000"),
            "parent_equity": Decimal("40000"),
        })

        # Quarantined bank BMRI-2025-Q1
        _insert_canonical(con, {
            "ticker": "BMRI",
            "period": "2025-Q1",
            "sector": "Keuangan",
            "business_group": "bank_conventional",
            "accounting_regime": "psak_bank",
            "period_start": date(2025, 1, 1),
            "period_end": date(2025, 3, 31),
            "assets": Decimal("2400000"),
            "equity": Decimal("280000"),
            "parent_equity": Decimal("260000"),
            "earning_assets": Decimal("2100000"),
            "total_loans_gross": Decimal("1620000"),
            "total_deposits": Decimal("1750000"),
            "casa_deposits": Decimal("1270000"),
            "net_interest_income": Decimal("25500"),
            "other_operating_income": Decimal("9500"),
            "operating_expenses_ex_ckpn": Decimal("14000"),
            "operating_profit": Decimal("18000"),
            "profit_before_tax": Decimal("18100"),
            "net_profit": Decimal("14500"),
            "parent_profit": Decimal("13200"),
            "cfo": None,
            "cfo_quarantined": True,
        })

        # Telco issuer TLKM By-Nature P&L (no gross_profit) & mixed-currency check
        _insert_canonical(con, {
            "ticker": "TLKM",
            "period": "2025-Q1",
            "sector": "Infrastruktur",
            "business_group": "telco",
            "period_start": date(2025, 1, 1),
            "period_end": date(2025, 3, 31),
            "currency": "IDR",
            "assets": Decimal("300000"),
            "current_assets": Decimal("60000"),
            "current_liabilities": Decimal("75000"),
            "liabilities": Decimal("140000"),
            "cash_and_equivalents": Decimal("30000"),
            "total_debt": Decimal("60000"),
            "equity": Decimal("160000"),
            "parent_equity": Decimal("140000"),
            "revenue": Decimal("36000"),
            "gross_profit": None,
            "operating_profit": Decimal("11000"),
            "net_profit": Decimal("7500"),
            "parent_profit": Decimal("5800"),
            "finance_costs": Decimal("1200"),
            "cfo": Decimal("16000"),
            "capex_cash": Decimal("5400"),
        })
        con.close()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ttm_property_proxy_and_what_if_boundary(self) -> None:
        calc = FinancialCalculator(self.db_path)
        bundle = calc.build_fact_bundle("BSDE", "2025-Q1", include_peers=False, include_history=False)
        metrics = {m["metric_id"]: m for m in bundle["metrics"]}

        # TTM ROE parent: (3800 - 750 + 950) / ((42000 + 40000)/2) = 4000 / 41000
        self.assertEqual(metrics["nonfin.roe_parent"]["status"], STATUS_OK)
        self.assertEqual(metrics["nonfin.roe_parent"]["period_basis_used"], "ttm_derived_over_avg_cur_and_prior_ye")
        self.assertAlmostEqual(metrics["nonfin.roe_parent"]["value"], 4000 / 41000, places=5)

        # Proxy vs what-if vs CALK isolation
        self.assertEqual(metrics["property.contract_liabilities_proxy"]["status"], STATUS_PROXY_USED)
        self.assertEqual(metrics["property.rnav_discount"]["status"], STATUS_WHAT_IF_ONLY)
        self.assertIsNone(metrics["property.rnav_discount"]["value"])
        self.assertEqual(metrics["property.recurring_income_ratio"]["status"], STATUS_MISSING_EVIDENCE)

        # What-if enabled when explicit caller assumptions supplied
        sim = calc.build_fact_bundle(
            "BSDE",
            "2025-Q1",
            what_if_inputs={"whatif_rnav_total": 100000, "whatif_market_cap": 25000},
            include_peers=False,
            include_history=False,
        )
        sim_m = {m["metric_id"]: m for m in sim["metrics"]}
        self.assertEqual(sim_m["property.rnav_discount"]["status"], STATUS_OK)
        self.assertAlmostEqual(sim_m["property.rnav_discount"]["value"], 0.75, places=6)

    def test_quarantined_cfo_blocks_cash_cfo(self) -> None:
        calc = FinancialCalculator(self.db_path)
        bundle = calc.build_fact_bundle("BMRI", "2025-Q1", include_peers=False, include_history=False)
        metrics = {m["metric_id"]: m for m in bundle["metrics"]}
        self.assertEqual(metrics["cash.cfo"]["status"], STATUS_HELD_SOURCE_CONFLICT)
        self.assertIsNone(metrics["cash.cfo"]["value"])
        self.assertEqual(metrics["bank.cir_calc"]["status"], STATUS_OK)
        self.assertAlmostEqual(metrics["bank.cir_calc"]["value"], 14000 / 35000, places=5)

    def test_by_nature_gross_margin_not_applicable_and_red_flag_current_ratio(self) -> None:
        calc = FinancialCalculator(self.db_path)
        bundle = calc.build_fact_bundle("TLKM", "2025-Q1", include_peers=False, include_history=False)
        metrics = {m["metric_id"]: m for m in bundle["metrics"]}
        self.assertEqual(metrics["nonfin.gross_margin"]["status"], STATUS_NOT_APPLICABLE)
        # current_ratio = 60000 / 75000 = 0.8 < 1.0 -> red_flag True
        self.assertTrue(metrics["nonfin.current_ratio"]["red_flag"])
        self.assertAlmostEqual(metrics["telco.capex_to_revenue"]["value"], 5400 / 36000, places=5)


@unittest.skipUnless(DEFAULT_TARGET_DB.exists(), "Live extracted xbrl_facts.duckdb not built yet")
class LiveExtractedCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.calc = FinancialCalculator(DEFAULT_TARGET_DB)
        con = duckdb.connect(str(DEFAULT_TARGET_DB), read_only=True)
        cls.audit_stats = con.execute("""
            SELECT
                COUNT(*),
                SUM(CASE WHEN bs_balanced THEN 1 ELSE 0 END),
                SUM(CASE WHEN kalkulasi_aset_match IS FALSE THEN 1 ELSE 0 END),
                SUM(CASE WHEN kalkulasi_laba_match IS FALSE THEN 1 ELSE 0 END),
                SUM(CASE WHEN kalkulasi_cfo_match IS FALSE THEN 1 ELSE 0 END),
                SUM(CASE WHEN debt_le_liab IS FALSE THEN 1 ELSE 0 END),
                SUM(CASE WHEN issues IS NOT NULL THEN 1 ELSE 0 END)
            FROM extraction_audit
        """).fetchone()
        con.close()

    def test_full_335_corpus_reconciliation(self) -> None:
        total, bs_ok, aset_bad, laba_bad, cfo_bad, debt_bad, issues_n = self.audit_stats
        self.assertEqual(total, 335)
        self.assertEqual(bs_ok, 335)
        self.assertEqual(aset_bad, 0)
        self.assertEqual(laba_bad, 0)
        self.assertEqual(cfo_bad, 0)
        self.assertEqual(debt_bad, 0)
        self.assertEqual(issues_n, 0)

    def test_bbca_and_bris_banking_metrics_and_peer_comparison(self) -> None:
        bbca = self.calc.build_fact_bundle("BBCA", "2025-Q1", include_history=True)
        bm = {m["metric_id"]: m for m in bbca["metrics"]}
        self.assertEqual(bm["bank.casa_ratio"]["status"], STATUS_OK)
        self.assertGreater(bm["bank.casa_ratio"]["value"], 0.75)
        self.assertIsNotNone(bm["bank.casa_ratio"]["peer_benchmark"])
        self.assertEqual(bm["bank.casa_ratio"]["peer_benchmark"]["issuer_rank"], 1)

        bris = self.calc.build_fact_bundle("BRIS", "2025-Q1", include_peers=False, include_history=False)
        brm = {m["metric_id"]: m for m in bris["metrics"]}
        self.assertEqual(brm["bank.casa_ratio"]["status"], STATUS_OK)
        self.assertAlmostEqual(brm["bank.casa_ratio"]["value"], 0.61, delta=0.02)

    def test_bmri_2025_q1_cfo_quarantined_and_xlsx_fallbacks_work(self) -> None:
        bmri = self.calc.build_fact_bundle("BMRI", "2025-Q1", include_peers=False, include_history=False)
        mm = {m["metric_id"]: m for m in bmri["metrics"]}
        self.assertEqual(mm["cash.cfo"]["status"], STATUS_HELD_SOURCE_CONFLICT)

        for ticker, period in (
            ("ICBP", "2023-Q4"),
            ("KLBF", "2024-Q4"),
            ("SIDO", "2025-Q1"),
            ("TLKM", "2023-Q4"),
            ("BMRI", "2024-Q3"),
        ):
            bundle = self.calc.build_fact_bundle(ticker, period, include_peers=False, include_history=False)
            self.assertEqual(bundle["filing"]["source_kind"], "xlsx_fallback")
            self.assertEqual(bundle["metrics"][0]["status"], STATUS_OK)

    def test_usd_issuer_itmg_and_multi_issuer_comparison(self) -> None:
        itmg = self.calc.build_fact_bundle("ITMG", "2024-Q4", include_peers=True, include_history=False)
        self.assertEqual(itmg["filing"]["currency"], "USD")
        same_ccy = self.calc.compare_issuers(["ITMG", "GEMS"], "2024-Q4")
        self.assertFalse(same_ccy["mixed_currency"])
        cmp_res = self.calc.compare_issuers(["ITMG", "ICBP"], "2024-Q4")
        self.assertTrue(cmp_res["mixed_currency"])
        rev_row = next(r for r in cmp_res["comparison_matrix"] if r["metric_id"] == "nonfin.revenue")
        self.assertTrue(rev_row["cross_currency_warning"])
        self.assertIsNone(rev_row["leader"])


if __name__ == "__main__":
    unittest.main()
