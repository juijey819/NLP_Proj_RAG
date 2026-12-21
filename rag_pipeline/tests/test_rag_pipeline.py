"""Unit and live-service integration tests for rag_pipeline."""

from __future__ import annotations

import json
import unittest
import urllib.request

from calc_engine import DEFAULT_TARGET_DB
from llm import ChatResponse, MockLLMProvider
from rag_pipeline import (
    AnalystChat,
    CalkRetriever,
    hydrate_context,
    resolve_period,
    resolve_tickers,
)


def _qdrant_up() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:6341/collections/calk_2023_2025", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


class TickerAndPeriodResolutionTests(unittest.TestCase):
    def test_aliases_anaphora_and_period_normalization(self) -> None:
        self.assertEqual(resolve_tickers("Bandingin laba BCA vs BRI Q1 2025"), ["BBCA", "BBRI"])
        self.assertEqual(resolve_tickers("Bagaimana tren laba AUTO dan telkom?"), ["AUTO", "TLKM"])
        # Non-anaphora adverb "sebenarnya" must NOT carry over earlier ticker
        hist = [{"role": "user", "content": "Analisis BBCA Q1 2025"}]
        self.assertEqual(resolve_tickers("Sebenarnya ROE itu apa sih?", history=hist), [])
        # Genuine follow-up carries over and merges (including natural investment phrasing without repeating tickers)
        self.assertEqual(resolve_tickers("Kalau dibandingin sama BMRI gimana?", history=hist), ["BBCA", "BMRI"])
        self.assertEqual(resolve_tickers("Kenapa labanya turun?", history=hist), ["BBCA"])
        hist_cmp = [{"role": "user", "content": "Bandingkan BBRI vs BBCA Q1 2025"}]
        self.assertEqual(
            resolve_tickers("Dari keduanya investment mending mana berdasarkan rasio keuangan dan pertumbuhan?", history=hist_cmp),
            ["BBRI", "BBCA"],
        )


@unittest.skipUnless(DEFAULT_TARGET_DB.exists(), "xbrl_facts.duckdb missing")
class HydratorAndChatPipelineTests(unittest.TestCase):
    def test_concept_and_single_fact_suppress_unnecessary_charts(self) -> None:
        c_concept = hydrate_context("Apa bedanya DER dan Net DER?")
        self.assertEqual(c_concept.kind, "concept")
        self.assertEqual(c_concept.charts, [])
        self.assertTrue(c_concept.metric_definitions)

        c_single = hydrate_context("Berapa laba bersih BBCA Q1 2025?")
        self.assertEqual(c_single.kind, "single_issuer")
        self.assertEqual(c_single.period, "2025-Q1")
        self.assertEqual(c_single.charts, [])

        c_qual = hydrate_context("Apa kebijakan akuntansi persediaan KLBF FY 2024?")
        self.assertEqual(c_qual.period, "2024-Q4")
        self.assertEqual(c_qual.charts, [])

    def test_comparison_and_trend_trigger_context_aware_charts_and_guardrails(self) -> None:
        c_cmp = hydrate_context("Bandingin laba BBCA vs BBRI Q1 2025")
        self.assertEqual(c_cmp.kind, "comparison")
        self.assertTrue(c_cmp.charts)
        bar = c_cmp.charts[0]
        self.assertEqual(bar["chart_type"], "bar")
        self.assertEqual(bar["labels"], ["BBCA", "BBRI"])
        self.assertEqual(bar["unit"], "IDR Triliun")
        self.assertAlmostEqual(bar["series"][0]["data"][0], 14.15, delta=0.05)

        c_trend = hydrate_context("Bagaimana tren laba TLKM dari 2023 ke 2025?")
        self.assertEqual(c_trend.period, "2025-Q1")
        self.assertEqual(c_trend.charts[0]["chart_type"], "line")
        self.assertGreaterEqual(len(c_trend.charts[0]["labels"]), 5)

        # Year-to-year queries ("dari tahun ke tahun" / "2023 2024 2025") resolve latest period & emit trend chart
        c_yoy = hydrate_context("gimana perbandingan saham UNTR dari tahun ke tahun")
        self.assertEqual(c_yoy.kind, "single_issuer")
        self.assertEqual(c_yoy.period, "2025-Q1")
        self.assertTrue(c_yoy.charts)
        self.assertEqual(c_yoy.charts[0]["chart_id"], "trend_nonfin_roe_parent")

        c_multi_y = hydrate_context("perbandingan kinerja BBCA tahun 2023 2024 2025")
        self.assertEqual(c_multi_y.period, "2025-Q1")
        self.assertTrue(c_multi_y.charts)

        # Missing -Q4 falls back safely to latest available period in that year (ASII lacks 2024-Q4)
        c_asii_24 = hydrate_context("Bagaimana kinerja ASII FY2024?")
        self.assertEqual(c_asii_24.period, "2024-Q3")

        # Multi-issuer multi-year comparison hydrates per-ticker history and emits multi-line chart
        c_cmp_yoy = hydrate_context("bandingkan BBCA vs BBRI dari tahun ke tahun")
        self.assertEqual(c_cmp_yoy.kind, "comparison")
        self.assertTrue(any(c["chart_type"] == "line" for c in c_cmp_yoy.charts))

        # Mixed currency ITMG (USD) vs ICBP (IDR) never mixes currency_full bars
        c_mix = hydrate_context("Bandingkan pendapatan dan margin ITMG vs ICBP FY 2024")
        for ch in c_mix.charts:
            self.assertNotEqual(ch["unit"], "IDR Triliun")
            self.assertNotEqual(ch["unit"], "USD Juta")
        self.assertTrue(any("Mata uang berbeda" in w for w in c_mix.warnings))

        # Quarantined BMRI CFO blocks CFO bar chart when comparing CFO
        c_cfo_bad = hydrate_context("Bandingin CFO BBCA vs BMRI Q1 2025")
        self.assertTrue(any("dikarantina" in w for w in c_cfo_bad.warnings))
        cfo_charts = [c for c in c_cfo_bad.charts if "cash.cfo" in c["source_metrics"]]
        self.assertEqual(cfo_charts, [])

    def test_end_to_end_chat_with_mock_llm_preserves_mode_less_evidence(self) -> None:
        mock = MockLLMProvider([
            ChatResponse(model="qwen3:8b", content="Laba bersih BBCA Rp14,15T vs BBRI Rp13,80T.", done_reason="stop")
        ])
        chat = AnalystChat(provider=mock)
        out = chat.ask("Bandingin laba BCA vs BRI Q1 2025")
        self.assertIn("Rp14,15T", out["answer"])
        self.assertEqual(out["hydration"]["kind"], "comparison")
        self.assertEqual(len(out["charts"]), 1)
        broad_cmp = hydrate_context("Bandingkan BCA vs BRI secara lengkap Q1 2025")
        self.assertEqual([c["chart_type"] for c in broad_cmp.charts], ["bar", "grouped_bar"])
        sent_user_prompt = mock.recorded_requests[0].messages[-1].content
        self.assertIn("PAYLOAD_FAKTA", sent_user_prompt)
        self.assertIn("BBCA", sent_user_prompt)

        # Year-to-year single-issuer prompt includes distinct 2023-Q4, 2024-Q4, 2025-Q1 & Q1 prior_comparable (2024-Q1)
        mock_yoy = MockLLMProvider([
            ChatResponse(model="qwen3:8b", content="Laba UNTR FY2023 Rp 22,13 T vs FY2024 Rp 20,12 T.", done_reason="stop")
        ])
        chat_yoy = AnalystChat(provider=mock_yoy)
        chat_yoy.ask("gimana perbandingan saham UNTR dari tahun ke tahun")
        yoy_prompt = mock_yoy.recorded_requests[0].messages[-1].content
        self.assertIn("ringkasan_tahunan", yoy_prompt)
        self.assertIn("2023-Q4", yoy_prompt)
        self.assertIn("2024-Q4", yoy_prompt)
        self.assertIn("2024-Q1", yoy_prompt)
        self.assertIn("Rp 22,13 T", yoy_prompt)
        self.assertIn("Rp 20,12 T", yoy_prompt)
        self.assertIn("Rp 3,30 T", yoy_prompt)
        self.assertIn("Rp 4,80 T", yoy_prompt)

        # Year-to-year comparison prompt carries ringkasan_tahunan_per_emiten
        chat_yoy.ask("bandingkan BBCA vs BBRI dari tahun ke tahun")
        cmp_yoy_prompt = mock_yoy.recorded_requests[1].messages[-1].content
        self.assertIn("ringkasan_tahunan_per_emiten", cmp_yoy_prompt)
        self.assertIn("Rp 48,66 T", cmp_yoy_prompt)
        self.assertIn("Rp 54,85 T", cmp_yoy_prompt)

    @unittest.skipUnless(_qdrant_up(), "Live Qdrant server on :6341 not running")
    def test_live_qdrant_hybrid_calk_retrieval_and_hydration(self) -> None:
        ret = CalkRetriever()
        try:
            hits = ret.search("rasio kredit bermasalah NPL gross net", ticker="BBCA", period="2025-Q1", limit=3)
            self.assertTrue(hits)
            self.assertTrue(any(h.page_pdf == 203 for h in hits))
            self.assertTrue(all(h.pdf_uri.startswith("file:///") for h in hits))

            mock = MockLLMProvider([
                ChatResponse(model="qwen3:8b", content="NPL gross BBCA Q1 2025 tercatat 2,04% [BBCA-2025-Q1 hal. 203].", done_reason="stop")
            ])
            chat = AnalystChat(retriever=ret, provider=mock)
            out = chat.ask("Berapa NPL gross BBCA Q1 2025 dan bagaimana tren NIM-nya?")
            self.assertTrue(any(c["page_pdf"] == 203 for c in out["citations"]))
            self.assertEqual(out["charts"][0]["chart_type"], "line")
        finally:
            ret.close()


    def test_sector_aware_deep_visuals_and_cash_flag(self) -> None:
        from calc_engine import DEFAULT_TARGET_DB, FinancialCalculator
        from rag_pipeline import hydrate_context

        calc = FinancialCalculator(DEFAULT_TARGET_DB)
        unvr = hydrate_context("Analisis Fundamental Saham UNVR dari Tahun 2023 hingga 2025", calc=calc, retriever=None)
        unvr_ids = [c["chart_id"] for c in unvr.charts]
        self.assertIn("sector_trend_consumer_fmcg", unvr_ids)
        self.assertIn("sector_kpi_vs_peer", unvr_ids)
        self.assertNotIn("cash_conversion_bar", unvr_ids)

        bbca = hydrate_context("Bedah fundamental BBCA Q1 2025", calc=calc, retriever=None)
        bbca_ids = [c["chart_id"] for c in bbca.charts]
        self.assertIn("sector_trend_bank_conventional", bbca_ids)
        self.assertIn("sector_kpi_vs_peer", bbca_ids)

        cash = hydrate_context("Analisis kualitas laba dan arus kas UNVR Q1 2025", calc=calc, retriever=None)
        cash_charts = {c["chart_id"]: c for c in cash.charts}
        self.assertIn("cash_conversion_bar", cash_charts)
        self.assertTrue(cash_charts["cash_conversion_bar"].get("no_winner_highlight"))

    def test_peer_direction_fy_labels_and_human_status_grounding(self) -> None:
        from rag_pipeline.chat import build_evidence_prompt
        from rag_pipeline.guardrails import scrub_output_leakage

        bbca = hydrate_context("Bedah fundamental BBCA Q1 2025", retriever=None)
        ev = json.loads(build_evidence_prompt(bbca, human_labels=True).split("\n", 1)[1].rsplit("\n\nPertanyaan pengguna:", 1)[0])
        facts = ev["PAYLOAD_FAKTA"]

        ind = {m["metric_id"]: m for m in facts["metrik_kunci_sektor"]["indikator_utama"]}
        self.assertIn("di bawah median sektor", ind["bank.ldr_calc"]["posisi_vs_median"])
        self.assertIn("di bawah median sektor", ind["bank.cir_calc"]["posisi_vs_median"])
        self.assertIn("lebih efisien", ind["bank.cir_calc"]["posisi_vs_median"])
        self.assertIn("di atas median sektor", ind["bank.nim_calc"]["posisi_vs_median"])

        nim_row = next(r for r in facts["ringkasan_tahunan"]["data_per_metrik"] if r["metric_id"] == "bank.nim_calc")
        self.assertIn("2023-Q4 (FY)", nim_row)
        self.assertIn("2024-Q4 (FY)", nim_row)
        self.assertIn("pp", nim_row["perubahan_2023_ke_2024_fy"])
        self.assertIn("turun -0,09 pp", nim_row["perubahan_2025_q1_vs_2024_q4"])
        self.assertIn("2024-Q1 tidak tersedia", facts["ringkasan_tahunan"]["catatan_basis"])

        by_mid = {m["metric_id"]: m for m in facts["metrics"]}
        self.assertNotIn("likuiditas longgar", by_mid["core.total_assets"]["posisi_vs_median"])

        statuses = {m.get("status") for m in facts["metrics"] if m.get("status")}
        self.assertNotIn("missing_evidence", statuses)
        self.assertNotIn("ok", statuses)

        cleaned = scrub_output_leakage("NPL tidak tersedia (status: missing_evidence) menurut PAYLOAD_FAKTA.")
        self.assertNotIn("missing_evidence", cleaned)
        self.assertNotIn("PAYLOAD_FAKTA", cleaned)

        if _qdrant_up():
            ret = CalkRetriever()
            try:
                bbca_live = hydrate_context("Bedah fundamental BBCA", retriever=ret)
                self.assertTrue(any(h["page_pdf"] == 203 for h in bbca_live.calk_hits))
            finally:
                ret.close()


if __name__ == "__main__":
    unittest.main()
