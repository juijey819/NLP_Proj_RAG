"""Unit tests for Stage 1 research-grade evaluation artifacts, metrics, and anti-leakage checks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from eval.build_benchmark import OOD_TICKERS, OUT_DIR as DATA_DIR, check_near_duplicates
from eval.metrics import (
    compute_human_agreement,
    compute_unsupported_claim_rate,
    compute_verdict_macro_f1,
    evaluate_citations,
    evaluate_retrieval_run,
    numeric_match,
    summarize_repeatability,
)
from eval.prompt_registry import get_prompt_spec
from eval.run_baseline_suite import main as run_suite_main


class EvalMetricsAndRegistryTests(unittest.TestCase):
    def test_retrieval_and_numeric_and_citation_metrics(self) -> None:
        qrels = {"q1": {"BBCA-2025-Q1:p90": 2, "BBCA-2025-Q1:p51": 1}}
        rankings = {"q1": ["BBCA-2025-Q1:p10", "BBCA-2025-Q1:p90", "BBCA-2025-Q1:p51"]}
        res = evaluate_retrieval_run(rankings, qrels)
        self.assertEqual(res["recall_at_5"], 1.0)
        self.assertEqual(res["mrr_at_10"], 0.5)
        self.assertGreater(res["ndcg_at_10"], 0.6)

        self.assertTrue(numeric_match("Laba bersih tercatat Rp 14,15 T.", 14.14699e12, "currency_full"))
        self.assertTrue(numeric_match("ROE mencapai 22,24% pada Q1 2025.", 0.222351, "ratio_pct"))
        self.assertFalse(numeric_match("Laba bersih Rp 14,15 M.", 14.15e12, "currency_full"))

        cit = evaluate_citations("Sesuai catatan [BBCA-2025-Q1 hal. 90] dan [BBCA-2025-Q1 hal. 999].", {"BBCA-2025-Q1:p90"}, qrels["q1"])
        self.assertEqual(cit["citation_precision"], 0.5)
        self.assertEqual(cit["evidence_recall_in_answer"], 0.5)

        self.assertEqual(compute_unsupported_claim_rate("ROE 25,0% dan laba Rp 99,0 T.", "ROE tercatat 25,0%."), 0.5)
        self.assertEqual(compute_verdict_macro_f1(["ANSWERABLE", "CONFLICT", "NO_EVIDENCE"], ["ANSWERABLE", "CONFLICT", "NO_EVIDENCE"]), 1.0)

    def test_repeatability_and_human_agreement(self) -> None:
        rep = summarize_repeatability([
            {"answer_correctness": 0.80, "verdict_macro_f1": 0.82},
            {"answer_correctness": 0.84, "verdict_macro_f1": 0.85},
            {"answer_correctness": 0.82, "verdict_macro_f1": 0.83},
        ])
        self.assertEqual(rep["n_runs"], 3)
        self.assertAlmostEqual(rep["metrics"]["answer_correctness"]["mean"], 0.82, places=3)
        self.assertGreater(rep["metrics"]["answer_correctness"]["std"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rev.csv"
            with p.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["query_id", "annotator_1_verdict", "annotator_2_verdict", "adjudicated_verdict", "resolution_notes"])
                w.writerow(["Q1", "ANSWERABLE", "ANSWERABLE", "ANSWERABLE", ""])
                w.writerow(["Q2", "CONFLICT", "CONFLICT", "CONFLICT", ""])
                w.writerow(["Q3", "NO_EVIDENCE", "ANSWERABLE", "NO_EVIDENCE", "Out of scope future FY"])
            ag = compute_human_agreement(p)
            self.assertEqual(ag["n_annotated"], 3)
            self.assertAlmostEqual(ag["percent_agreement"], 0.6667, places=3)
            self.assertEqual(ag["n_disagreements"], 1)

    def test_prompt_registry_has_no_test_leakage(self) -> None:
        for cfg in ("B0", "B1", "B2", "B3", "B4", "B5", "B6"):
            spec = get_prompt_spec(cfg)
            self.assertTrue(spec.system_prompt)
            self.assertNotIn("BMRI", spec.system_prompt)
            self.assertNotIn("UNTR", spec.system_prompt)

    def test_benchmark_integrity_and_mock_harness(self) -> None:
        queries = [json.loads(l) for l in (DATA_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        qrels = [json.loads(l) for l in (DATA_DIR / "qrels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertGreaterEqual(len(queries), 120)
        self.assertGreaterEqual(len(qrels), 50)
        self.assertEqual(check_near_duplicates(queries), [])
        for q in queries:
            if q["split"] in ("train", "dev"):
                self.assertFalse(any(t in OOD_TICKERS for t in q["tickers"]))

        # Verify blind sheet & evidence pack align (80 rows each) and Stage 2 ablation artifacts exist
        with (DATA_DIR / "human_review_evidence_pack.csv").open("r", encoding="utf-8") as f:
            ev_rows = list(csv.DictReader(f))
        self.assertEqual(len(ev_rows), 80)

        results_root = Path(__file__).resolve().parent.parent / "results"
        a1 = json.loads((results_root / "ablation_a1_dev.json").read_text(encoding="utf-8"))
        a2 = json.loads((results_root / "ablation_a2_dev.json").read_text(encoding="utf-8"))
        self.assertEqual(set(a1["strategies"].keys()), {"fixed", "heading_aware", "hierarchical"})
        self.assertEqual(set(a2["variants"].keys()), {"dense_only", "bm25_only", "hybrid_rrf_equal", "hybrid_weighted", "hybrid_rerank"})

        # Run a fast mock check across dev slice (keeping clean up afterwards even on error)
        out_before = set(results_root.glob("*"))
        try:
            run_suite_main(["--split", "dev", "--mode", "mock", "--configs", "B0", "B4", "B5", "B6", "--runs", "3", "--limit", "6"])
            created = list(set(results_root.glob("*")) - out_before)
            self.assertEqual(len(created), 1)
            summary = json.loads((created[0] / "summary_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["configs"]["B6"]["repeatability"]["n_runs"], 3)
            self.assertIn("B4", summary["configs"])
            self.assertIn("B5", summary["configs"])
            self.assertTrue((created[0] / "summary_metrics.csv").is_file())
        finally:
            for d in set(results_root.glob("*")) - out_before:
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
