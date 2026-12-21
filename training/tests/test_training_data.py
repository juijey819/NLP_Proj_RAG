"""Anti-leakage and schema integrity tests for QLoRA B5 training dataset."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from eval.build_benchmark import OOD_TICKERS, OUT_DIR as EVAL_DATA_DIR
from training.build_qlora_dataset import FORBIDDEN_CONFLICT_FILINGS, OUT_DIR as TRAIN_DATA_DIR


class QLoRADatasetIntegrityTests(unittest.TestCase):
    def test_dataset_files_exist_and_match_manifest(self) -> None:
        manifest_path = TRAIN_DATA_DIR / "dataset_manifest.json"
        self.assertTrue(manifest_path.is_file(), "Run training/build_qlora_dataset.py first")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(manifest["total_examples"], 120)
        self.assertGreaterEqual(manifest["train_count"], 100)
        self.assertGreaterEqual(manifest["val_count"], 12)

        train_rows = [json.loads(l) for l in (TRAIN_DATA_DIR / "qlora_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        val_rows = [json.loads(l) for l in (TRAIN_DATA_DIR / "qlora_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(train_rows), manifest["train_count"])
        self.assertEqual(len(val_rows), manifest["val_count"])

        # Collect dev & test questions to guarantee zero exact leakage
        eval_rows = [json.loads(l) for l in (EVAL_DATA_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        held_questions = {" ".join(q["question"].lower().split()) for q in eval_rows if q["split"] in ("dev", "test")}

        for row in train_rows + val_rows:
            msgs = row["messages"]
            self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
            self.assertTrue(all(str(m["content"]).strip() for m in msgs))

            full_text = "\n".join(m["content"] for m in msgs)
            # Zero OOD tickers allowed in training data
            for ood in OOD_TICKERS:
                self.assertIsNone(re.search(rf"\b{ood}\b", full_text), f"OOD ticker {ood} leaked into {row['id']}")

            # Zero dev/test exact question leakage
            q_meta = " ".join(str(row.get("metadata", {}).get("question", "")).lower().split())
            self.assertNotIn(q_meta, held_questions, f"Eval question leaked into {row['id']}")

            # Zero forbidden conflict targets in conflict examples
            if "conflict" in row["category"]:
                for fid in FORBIDDEN_CONFLICT_FILINGS:
                    self.assertNotIn(fid, full_text, f"Forbidden conflict {fid} leaked into {row['id']}")


if __name__ == "__main__":
    unittest.main()
