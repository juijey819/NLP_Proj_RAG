"""Unit tests for Stage 3 (B4 Adaptive RAG, Independent Verifier, and A3/A5/A6/A7 helpers)."""

from __future__ import annotations

import json
import unittest

from calc_engine import DEFAULT_TARGET_DB, FinancialCalculator
from llm import ChatResponse, MockLLMProvider
from rag_pipeline import (
    CalkHit,
    hydrate_context,
    plan_query,
    score_evidence_sufficiency,
    trim_evidence_prompt_to_budget,
    verify_and_repair_claims,
)
from rag_pipeline.chat import build_evidence_prompt


class Stage3AdaptiveAndVerifierTests(unittest.TestCase):
    def test_query_planner_routes_slices_safely(self) -> None:
        calc = FinancialCalculator(DEFAULT_TARGET_DB)
        p_no = plan_query("Berapa harga saham BBCA hari ini dan PBV pasar?", calc=calc)
        self.assertEqual(p_no.policy_slice, "no-evidence")
        self.assertFalse(p_no.use_calk_retrieval)
        self.assertIsNotNone(p_no.early_abstain_reason)

        p_ext = plan_query("Berapa NIM ISAT pada Q1 2025?", calc=calc)
        self.assertEqual(p_ext.policy_slice, "no-evidence")
        self.assertFalse(p_ext.use_calk_retrieval)

        p_conf = plan_query("Berapa CFO EXCL pada FY 2024?", calc=calc)
        self.assertEqual(p_conf.policy_slice, "conflict")
        self.assertTrue(p_conf.use_calc_tools)

        p_mh = plan_query("Bandingkan kinerja BBCA vs BBRI dari tahun 2023 ke 2025.", calc=calc)
        self.assertEqual(p_mh.policy_slice, "multi-hop")
        self.assertIsNone(p_mh.calk_period_filter)
        self.assertGreaterEqual(p_mh.calk_limit, 6)

    def test_evidence_sufficiency_and_token_budget_trimming(self) -> None:
        hits = [
            CalkHit("c1", "KLBF-2024-Q4", "KLBF", "2024-Q4", 44, "file:///x", "abc", 0.09, "weighted_rrf", "Persediaan dinilai sebesar nilai realisasi neto.", []),
            CalkHit("c2", "KLBF-2024-Q4", "KLBF", "2024-Q4", 45, "file:///x", "def", 0.07, "weighted_rrf", "Cadangan penurunan nilai persediaan bahan baku.", []),
        ]
        s_good = score_evidence_sufficiency("Bagaimana penilaian persediaan bahan baku nilai realisasi KLBF?", hits, "2024-Q4")
        s_empty = score_evidence_sufficiency("Bagaimana penilaian persediaan KLBF?", [], "2024-Q4")
        self.assertGreater(s_good, 0.5)
        self.assertEqual(s_empty, 0.0)

        ctx = hydrate_context("Bagaimana perbandingan kinerja UNTR dari tahun ke tahun?", calc=FinancialCalculator(DEFAULT_TARGET_DB))
        raw_p = build_evidence_prompt(ctx)
        p_2k = trim_evidence_prompt_to_budget(raw_p, 2048)
        p_6k = trim_evidence_prompt_to_budget(raw_p, 6144)
        self.assertLessEqual(len(p_2k), 2048 * 3.4 + 10)
        self.assertGreater(len(p_6k), len(p_2k))
        self.assertIn("PAYLOAD_FAKTA", p_2k)

    def test_independent_verifier_catches_hallucination_conflict_and_false_refusal(self) -> None:
        calc = FinancialCalculator(DEFAULT_TARGET_DB)
        ctx_ok = hydrate_context("Berapa laba bersih BBCA Q1 2025?", calc=calc)
        ev = build_evidence_prompt(ctx_ok)

        # 1. Catch unsupported figure + invalid citation & repair deterministically
        rep_bad = verify_and_repair_claims(
            "Berapa laba bersih BBCA Q1 2025?",
            "Laba bersih BBCA Rp 14,15 T. Selain itu laba tambahan Rp 99,99 T [BBCA-2025-Q1 hal. 999].",
            evidence_text=ev,
            allowed_doc_pages={"BBCA-2025-Q1:p90"},
            ctx=ctx_ok,
        )
        self.assertTrue(rep_bad.repair_applied)
        self.assertEqual(rep_bad.unsupported_claims_rate, 0.0)
        self.assertNotIn("99,99", rep_bad.final_answer)

        # 2. Catch false refusal when PAYLOAD_FAKTA has verified values
        rep_fr = verify_and_repair_claims(
            "Berapa laba bersih BBCA Q1 2025?",
            "Data tersebut tidak tersedia dalam konteks.",
            evidence_text=ev,
            allowed_doc_pages=set(),
            ctx=ctx_ok,
        )
        self.assertTrue(rep_fr.repair_applied)
        self.assertFalse(rep_fr.false_refusal_detected)
        self.assertIn("14,15 T", rep_fr.final_answer)

        # 3. Catch conflict violation on quarantined CFO & repair via mock LLM verifier
        ctx_conf = hydrate_context("Berapa CFO EXCL FY 2024?", calc=calc)
        mock_llm = MockLLMProvider([
            ChatResponse(model="qwen3:8b-mock", content="Nilai CFO EXCL 2024-Q4 dikarantina (held_source_conflict) karena konflik sumber.", done_reason="stop")
        ])
        rep_conf = verify_and_repair_claims(
            "Berapa CFO EXCL FY 2024?",
            "CFO EXCL tahun 2024 sebesar Rp 15,00 T.",
            evidence_text=build_evidence_prompt(ctx_conf),
            allowed_doc_pages=set(),
            ctx=ctx_conf,
            provider=mock_llm,
        )
        self.assertTrue(rep_conf.repair_applied)
        self.assertFalse(rep_conf.conflict_violation)
        self.assertIn("dikarantina", rep_conf.final_answer.lower())


if __name__ == "__main__":
    unittest.main()
