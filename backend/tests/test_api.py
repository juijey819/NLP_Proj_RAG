"""API smoke and contract tests for FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ["IDX_NO_AUTO_WAKE"] = "1"

from fastapi.testclient import TestClient

import backend.api as api_mod
from llm import ChatResponse, MockLLMProvider


@unittest.skipUnless(api_mod.DEFAULT_TARGET_DB.exists(), "xbrl_facts.duckdb missing")
class BackendApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_llm = api_mod.state.llm
        cls._orig_ret = api_mod.state.retriever
        api_mod.state.llm = MockLLMProvider([
            ChatResponse(model="qwen3:8b", content="Laba BBCA Rp14,15 T vs BBRI Rp13,80 T."),
            ChatResponse(model="qwen3:8b", content="DER mengukur total utang terhadap ekuitas."),
            ChatResponse(model="qwen3:8b", content="Halo! Ada yang bisa dibantu soal analisis saham BEI?"),
            ChatResponse(model="qwen3:8b-b5", content="Laba bersih BBCA tercatat ok."),
        ])
        api_mod.state.retriever = None
        cls.client = TestClient(api_mod.app)

    @classmethod
    def tearDownClass(cls) -> None:
        api_mod.state.llm = cls._orig_llm
        api_mod.state.retriever = cls._orig_ret

    def test_overview_and_coverage_return_validation_without_hero_or_watchlist(self) -> None:
        api_mod.state._overview_cache = None
        resp = self.client.get("/api/overview")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["issuers"]), 41)
        self.assertNotIn("hero", data)
        self.assertNotIn("watchlist", data)
        bbca = next(it for it in data["issuers"] if it["ticker"] == "BBCA")
        self.assertEqual(bbca["short_name"], "Bank Central Asia")
        self.assertEqual(data["coverage"]["issuer_count"], 41)
        self.assertEqual(data["coverage"]["latest_period"], "2025-Q1")
        stale_tks = {s["ticker"] for s in data["validation"]["stale_period_issuers"]}
        self.assertEqual(stale_tks, {"BBTN", "MDKA"})
        anom_tks = {a["ticker"] for a in data["validation"]["roe_pp_anomalies"]}
        self.assertIn("ANTM", anom_tks)

        cov = self.client.get("/api/coverage")
        self.assertEqual(cov.status_code, 200)
        self.assertEqual(cov.json()["coverage"]["issuer_count"], 41)

    def test_chat_comparison_emits_bar_chart_and_comparison_table(self) -> None:
        resp = self.client.post("/api/chat", json={"question": "Bandingin laba BBCA vs BBRI Q1 2025"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        types = [v["type"] for v in data["visuals"]]
        self.assertIn("bar", types)
        self.assertIn("comparison_table", types)
        tbl = next(v for v in data["visuals"] if v["type"] == "comparison_table")
        self.assertEqual(tbl["columns"], ["BBCA", "BBRI"])
        self.assertEqual(tbl["rows"][0]["metric"], "Periode")

    def test_chat_concept_suppresses_visuals_and_stream_works(self) -> None:
        resp = self.client.post("/api/chat/stream", json={"question": "Apa itu DER?"})
        self.assertEqual(resp.status_code, 200)
        body = resp.text
        self.assertIn("event: meta", body)
        self.assertIn("event: delta", body)
        self.assertIn("event: visuals", body)
        self.assertIn('"visual_count": 0', body)

    def test_casual_greeting_skips_prior_ticker_history(self) -> None:
        resp = self.client.post(
            "/api/chat/stream",
            json={
                "question": "halo",
                "history": [
                    {"role": "user", "content": "Tren NIM BBCA"},
                    {"role": "assistant", "content": "NIM BBCA 6,04%"},
                ],
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn('"tickers": []', resp.text)
        self.assertIn('"visual_count": 0', resp.text)
        self.assertIn('"queue_busy": false', resp.text)
        last_req = api_mod.state.llm.recorded_requests[-1]
        self.assertEqual([m.role for m in last_req.messages], ["system", "user"])
        self.assertEqual(last_req.messages[-1].content, "halo")

    @unittest.skipUnless(api_mod.DEFAULT_SOURCE_DB.exists(), "indofundamental.duckdb not installed yet")
    def test_evidence_endpoint_reads_real_pdf_page_text(self) -> None:
        resp = self.client.get("/api/evidence/BBCA-2025-Q1/203")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["ticker"], "BBCA")
        self.assertEqual(data["page"], 203)
        self.assertIn("2.04%", data["page_text"])

    def test_resolve_local_pdf_path_handles_cross_machine_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            sample = tmp_root / "hasil_41_emiten_2022_2024" / "berkas" / "BBCA" / "test.pdf"
            sample.parent.mkdir(parents=True, exist_ok=True)
            sample.write_bytes(b"%PDF-1.4\n")
            with mock.patch.object(api_mod, "PROJECT_ROOT", tmp_root):
                resolved = api_mod._resolve_local_pdf_path(
                    r"C:\Users\OtherUser\Downloads\NLP RAG Proj\hasil_41_emiten_2022_2024\berkas\BBCA\test.pdf"
                )
            self.assertEqual(resolved, sample)

    def test_health_endpoint_reports_ready_or_graceful_degraded(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["duckdb_ready"])
        self.assertIn("ok", data["ollama"])
        self.assertIn("kaggle", data)
        self.assertEqual(data["server"]["mode"], "direct")
        self.assertTrue(data["server"]["models"])
        self.assertNotIn("base_url", data["ollama"])

    def test_kaggle_status_and_chat_model_override(self) -> None:
        st = self.client.get("/api/kaggle/status?remote=true")
        self.assertEqual(st.status_code, 200)
        sdata = st.json()
        self.assertEqual(sdata["server"]["mode"], "direct")
        self.assertTrue(sdata["server"]["connected"])

        bad = self.client.post("/api/chat", json={"question": "Halo", "model": "qwen3:8b; rm -rf /"})
        self.assertEqual(bad.status_code, 422)

        ok = self.client.post("/api/chat", json={"question": "Berapa NIM BBCA Q1 2025?", "model": "qwen3:8b-b5"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(api_mod.state.llm.recorded_requests[-1].model, "qwen3:8b-b5")

    def test_kaggle_shutdown_endpoint_succeeds_cleanly(self) -> None:
        resp = self.client.post("/api/kaggle/shutdown")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["stopped"])

    def test_chat_cancel_endpoint_signals_active_stream(self) -> None:
        import threading

        ev = threading.Event()
        with api_mod.state._active_chat_lock:
            api_mod.state._stream_cancels["stream_test_1234"] = ev
        try:
            res = self.client.post("/api/chat/cancel", json={"stream_id": "stream_test_1234"})
            self.assertEqual(res.status_code, 200)
            self.assertTrue(res.json()["cancelled"])
            self.assertTrue(ev.is_set())
        finally:
            with api_mod.state._active_chat_lock:
                api_mod.state._stream_cancels.pop("stream_test_1234", None)

        bad = self.client.post("/api/chat/cancel", json={"stream_id": "bad!!"})
        self.assertEqual(bad.status_code, 422)


if __name__ == "__main__":
    unittest.main()
