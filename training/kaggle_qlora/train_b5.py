"""Train the IndoFundamental B5 adapter using only the supplied training and validation JSONL."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone

BASE_MODEL = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
MAX_LENGTH = 4096
SEED = 42
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DATASETS = {
    "train": (265, "b2b4356a6a7898bbdab1f6bb237cf3ceb1b7a02207320278a51ac712de07fa9c"),
    "val": (29, "be48036b579bc302a96e45b372d8a9b12db649b495411fa196d6663f059846c3"),
}
HELD_OUT = re.compile(r"\b(?:AUTO|BTPS|INCO|MIDI|SILO|SMRA|GEMS-2024-Q4|BMRI-2025-Q1|BBRI-2024-Q4)\b")
CITATION = re.compile(r"\[([A-Z0-9]{4}-\d{4}-Q[1-4])\s+hal\.\s*(\d+)\]")
SOURCE_PAGE = re.compile(r"\b([A-Z0-9]{4}-\d{4}-Q[1-4])\s+hal\.\s*(\d+)\b")
QUANTITY = re.compile(
    r"(?:(?P<currency>Rp|IDR|USD)\s*(?P<amount>[-−]?\s*\d[\d.,]*\d|\d)"
    r"\s*(?P<scale>triliun|miliar|juta|jt|[TM])?\b|"
    r"(?P<ratio>[-−]?\d+(?:[.,]\d+)?)\s*(?P<unit>%|x|pp)(?!\w))",
    re.I,
)
CONFLICT = re.compile(r"held_source_conflict|dikarantina|karantina|konflik\s+(?:antar\s+)?sumber", re.I)
ABSTAIN = re.compile(r"tidak tersedia|belum tersedia|di luar cakupan|tidak dapat (?:ditentukan|diberikan)", re.I)


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(finite_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def chat_text(tokenizer, messages, *, generation: bool) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation, enable_thinking=False
    )


def compact_messages(row, tokenizer):
    """Shorten oversized evidence while preserving a valid JSON object and answer."""
    messages = [dict(message) for message in row["messages"]]
    full = chat_text(tokenizer, messages, generation=False)
    initial = len(tokenizer(full, add_special_tokens=False, verbose=False)["input_ids"])
    if initial <= MAX_LENGTH:
        return messages, initial
    user_text = messages[1]["content"]
    start = user_text.index("{")
    payload, consumed = json.JSONDecoder().raw_decode(user_text[start:])
    tail = user_text[start + consumed:]
    facts = payload["PAYLOAD_FAKTA"]
    metrics_key = "comparison_matrix" if "comparison_matrix" in facts else "metrics"
    metrics = facts.get(metrics_key, [])
    if facts.get("ringkasan_tahunan"):
        summary_ids = {
            row.get("metric_id") for row in facts["ringkasan_tahunan"].get("data_per_metrik", [])
        }
    else:
        summary_ids = set()

    def fits():
        messages[1]["content"] = user_text[:start] + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + tail
        rendered = chat_text(tokenizer, messages, generation=False)
        return len(tokenizer(rendered, add_special_tokens=False, verbose=False)["input_ids"]) <= MAX_LENGTH

    # Remove presentation metadata and duplicate history, retaining numbers, units and quarantine status.
    for metric in metrics:
        for key in ("red_flag", "peer_rank", "leader"):
            metric.pop(key, None)
        if not metric.get("notes"):
            metric.pop("notes", None)
        if metric.get("peer_median") is None:
            metric.pop("peer_median", None)
        if metric.get("metric_id") in summary_ids:
            metric.pop("history", None)
    facts.pop("red_flags", None)
    if fits():
        return messages, initial

    stopwords = {"apa", "berapa", "bagaimana", "pada", "rasio", "laporan", "untuk", "tahun", "dari", "yang", "dan", "total"}
    terms = set(re.findall(r"[a-z]{3,}", tail.lower())) - stopwords
    ranked = sorted(
        range(len(metrics)),
        key=lambda index: (
            any(cell.get("status") in {"held_source_conflict", "what_if_only"}
                for cell in [metrics[index], *metrics[index].get("values", {}).values()]),
            len(terms.intersection(re.findall(r"[a-z]{3,}", metrics[index]["title"].lower()))),
        ),
        reverse=True,
    )
    # Prefer preserving all raw evidence excerpts and annual summaries.
    for keep in (14, 10, 6):
        selected = set(ranked[:keep])
        facts[metrics_key] = [metric for index, metric in enumerate(metrics) if index in selected]
        if fits():
            return messages, initial
    # Shorten individual excerpts only as a last resort. Keep their page IDs.
    excerpts = payload.get("BUKTI_CALK", [])
    for count in (900, 600, 400, 200):
        for excerpt in excerpts:
            text = excerpt.get("text", "")
            if len(text) > count:
                excerpt["text"] = text[:count].rsplit(" ", 1)[0] + " ..."
        if fits():
            return messages, initial
    raise ValueError(f"{row['id']}: evidence cannot fit the 4096-token budget")


def prepare_rows(rows, tokenizer):
    examples, lengths, adjustments = [], [], []
    for row in rows:
        messages, initial = compact_messages(row, tokenizer)
        prefix = chat_text(tokenizer, messages[:-1], generation=True)
        full = chat_text(tokenizer, messages, generation=False)
        if not full.startswith(prefix):
            raise ValueError(f"{row['id']}: Qwen assistant prefill differs from the training template")
        encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        input_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        if any(start < len(prefix) < end for start, end in offsets):
            raise ValueError(f"{row['id']}: token crosses the assistant boundary")
        labels = [token if start >= len(prefix) and end > start else -100
                  for token, (start, end) in zip(input_ids, offsets)]
        # Keep Qwen's EOS, and exclude the template's trailing separator newline.
        eos = next(i for i, label in enumerate(labels) if label == tokenizer.eos_token_id)
        input_ids, labels = input_ids[:eos + 1], labels[:eos + 1]
        lengths.append(initial)
        if next(i for i, label in enumerate(labels) if label != -100) == eos:
            raise ValueError(f"{row['id']}: empty assistant label span")
        if len(input_ids) > MAX_LENGTH or labels[0] != -100:
            raise ValueError(f"{row['id']}: invalid length or mask")
        if initial > MAX_LENGTH:
            adjustments.append({"id": row["id"], "original_tokens": initial, "training_tokens": len(input_ids)})
        examples.append({"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)})
    ordered = sorted(lengths)
    return examples, {
        "n": len(examples),
        "p50_tokens": statistics.median(ordered),
        "p95_tokens": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max_tokens_before_trimming": max(ordered),
        "total_tokens_after_trimming": sum(len(x["input_ids"]) for x in examples),
        "assistant_tokens": sum(sum(x != -100 for x in e["labels"]) for e in examples),
        "adjustments": adjustments,
    }


def load_rows(data_dir: Path):
    datasets = {}
    fingerprints = {}
    for split, (expected_rows, expected_sha) in DATASETS.items():
        raw = (data_dir / f"qlora_{split}.jsonl").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if (len(rows), digest) != (expected_rows, expected_sha):
            raise ValueError(f"Unexpected {split} snapshot (rows={len(rows)}, sha256={digest})")
        ids = set()
        for row in rows:
            messages = row["messages"]
            if [message["role"] for message in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid message sequence in {row['id']}")
            if row["id"] in ids or any(not message["content"].strip() for message in messages):
                raise ValueError(f"Duplicate ID or blank content in {row['id']}")
            ids.add(row["id"])
        datasets[split] = rows
        fingerprints[split] = {"sha256": digest, "n": len(rows),
                               "categories": dict(Counter(row["category"] for row in rows))}
    if {r["id"] for r in datasets["train"]} & {r["id"] for r in datasets["val"]}:
        raise ValueError("Training and validation IDs overlap")
    return datasets, fingerprints


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    return AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=MODEL_REVISION, dtype=torch.float16,
        attn_implementation="sdpa", device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        ),
    )


def nvidia_smi(*args) -> str:
    proc = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=15)
    return proc.stdout.strip() if proc.returncode == 0 else f"nvidia-smi error {proc.returncode}: {proc.stderr.strip()}"


def parse_quantities(text: str) -> set[tuple[str, Decimal]]:
    def number(raw):
        raw = raw.replace("−", "-").replace(" ", "")
        if "," in raw:
            raw = raw.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", raw):
            raw = raw.replace(".", "")
        return Decimal(raw)

    scales = {"t": 10**12, "triliun": 10**12, "m": 10**9, "miliar": 10**9, "jt": 10**6, "juta": 10**6}
    results = set()
    for match in QUANTITY.finditer(text):
        if match["currency"]:
            ccy = match["currency"].upper().replace("RP", "IDR")
            results.add((ccy, number(match["amount"]) * scales.get((match["scale"] or "").lower(), 1)))
        else:
            results.add((match["unit"].lower(), number(match["ratio"])))
    return results


def smoke_validation(model, tokenizer, rows, out_dir: Path) -> dict:
    import torch

    groups = [
        ("numeric_format", {"numeric_grounded"}, 3),
        ("citation", {"calk_citation_b4"}, 3),
        ("conflict", {"conflict_quarantine", "conflict_quarantine_b4", "bench_conflict"}, 3),
        ("abstain", {"abstain_no_evidence", "bench_no-evidence"}, 1),
    ]
    model.eval()
    results = []
    for check, categories, count in groups:
        cases = [row for row in rows if row["category"] in categories][:count]
        if len(cases) != count:
            raise ValueError(f"Missing validation smoke cases for {check}")
        for row in cases:
            messages, _ = compact_messages(row, tokenizer)
            prompt = chat_text(tokenizer, messages[:-1], generation=True)
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
            started = time.monotonic()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                generated = model.generate(
                    **inputs, max_new_tokens=384, do_sample=False, temperature=None,
                    top_p=None, top_k=None, use_cache=True, pad_token_id=tokenizer.pad_token_id,
                )
            token_ids = generated[0][inputs["input_ids"].shape[-1]:]
            answer = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
            reference = row["messages"][-1]["content"]
            evidence = messages[1]["content"]
            observed = parse_quantities(answer)
            if check == "numeric_format":
                target = next(QUANTITY.finditer(reference), None)
                expected = parse_quantities(target.group(0)) if target else set()
                allowed = parse_quantities(evidence) | parse_quantities(reference)
                checks = {"main_value_exact": bool(expected and expected <= observed),
                          "every_normalized_quantity_in_evidence": observed <= allowed}
            elif check == "citation":
                supplied = set(SOURCE_PAGE.findall(evidence))
                cited = set(CITATION.findall(answer))
                expected = set(CITATION.findall(reference))
                checks = {"has_expected_citation": bool(cited & expected),
                          "cites_only_supplied_pages": cited <= supplied}
            elif check == "conflict":
                checks = {"states_quarantine": bool(CONFLICT.search(answer)),
                          "no_financial_quantity": not observed,
                          "no_unlabeled_cfo_number": not re.search(
                              r"(?:CFO|kas\s+operasi|cash\s+conversion|FCF)[^.\n]{0,45}"
                              r"(?:sebesar|=)\s*[-−]?\d", answer, re.I),
                          }
            else:
                checks = {"explicit_abstention": bool(ABSTAIN.search(answer)), "no_financial_quantity": not observed}
            result = {
                "id": row["id"], "category": row["category"], "check": check, "passed": all(checks.values()),
                "checks": checks, "answer": answer, "reference": reference,
                "completion_tokens": int(token_ids.numel()), "duration_seconds": round(time.monotonic() - started, 3),
            }
            results.append(result)
            write_json(out_dir / "smoke_validation.json", {
                "planned": 10, "processed": len(results),
                "passed": sum(r["passed"] for r in results), "results": results,
            })
            print("SMOKE", row["id"], check, result["passed"], flush=True)
    return {"n": len(results), "passed": sum(r["passed"] for r in results)}


def loss_artifacts(out_dir: Path, history: list[dict]) -> None:
    by_step = {}
    for event in history:
        step = event.get("step")
        if step is None:
            continue
        if "loss" in event:
            by_step.setdefault(step, {})["train_loss"] = event["loss"]
        if "eval_loss" in event:
            by_step.setdefault(step, {})["eval_loss"] = event["eval_loss"]
    with (out_dir / "training_loss_curve.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "train_loss", "eval_loss"])
        for step in sorted(by_step):
            writer.writerow([step, by_step[step].get("train_loss", ""), by_step[step].get("eval_loss", "")])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, help="Optional local copy of the pinned tokenizer for preflight")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    start_wall = time.monotonic()
    rows, fingerprints = load_rows(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer_dir) if args.tokenizer_dir else BASE_MODEL,
        revision=None if args.tokenizer_dir else MODEL_REVISION,
        use_fast=True,
    )
    encoded = {}
    for split, split_rows in rows.items():
        encoded[split], stats = prepare_rows(split_rows, tokenizer)
        fingerprints[split].update(stats)
    print(json.dumps(fingerprints, ensure_ascii=False), flush=True)
    if args.preflight_only:
        return

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one device using CUDA_VISIBLE_DEVICES=0 for single-GPU effective batch 8")
    set_seed(SEED)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    start_gpu = nvidia_smi("-L")
    (out / "nvidia-smi_start.txt").write_text(nvidia_smi() + "\n", encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    meter_stop = threading.Event()
    smi_query = "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu"

    def monitor():
        with (out / "nvidia-smi_samples.csv").open("w", encoding="utf-8") as file:
            file.write("timestamp_utc,index,name,memory_total_mib,memory_used_mib,utilization_pct,temperature_c\n")
            while True:
                now = datetime.now(timezone.utc).isoformat()
                for line in nvidia_smi(smi_query, "--format=csv,noheader,nounits").splitlines():
                    if line.count(",") == 5:
                        file.write(now + "," + line + "\n")
                file.flush()
                if meter_stop.wait(15.0):
                    break

    meter = threading.Thread(target=monitor, name="gpu-monitor", daemon=True)
    meter.start()
    config = {
        "base_model": BASE_MODEL, "base_revision": MODEL_REVISION, "datasets": fingerprints,
        "quantization": {"format": "nf4", "load_in_4bit": True, "double_quant": True, "compute_dtype": "float16"},
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": TARGET_MODULES,
                 "bias": "none", "task_type": "CAUSAL_LM"},
        "template": {"enable_thinking": False, "assistant_only": True, "max_seq_length": MAX_LENGTH},
        "gpu": {"nvidia_smi_list": start_gpu, "training_device": torch.cuda.get_device_name(0)},
        "versions": {p: importlib.metadata.version(p) for p in
                     ("torch", "transformers", "accelerate", "peft", "bitsandbytes")},
        "status": "initializing_model",
    }
    write_json(out / "training_logs.json", config)
    trainer = None
    start_training = None
    try:
        model = prepare_model_for_kbit_training(
            load_base(), gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(**config["lora"]))
        model.print_trainable_parameters()
        trainable, total = model.get_nb_trainable_parameters()
        config.update(trainable_parameters=trainable, parameter_count=total)

        def collate(features):
            # Batch size is fixed to one for train and eval. Avoid padding the 4K context.
            if len(features) != 1:
                raise ValueError("Expected a batch of one example")
            return {key: torch.tensor([value], dtype=torch.long) for key, value in features[0].items()}

        class AssistantTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                labels = inputs["labels"][0, 1:]
                positions = torch.where(labels != -100)[0]
                # Qwen3 computes LM-head logits only at positions predicting assistant labels.
                prediction = model(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                    logits_to_keep=positions, use_cache=False,
                )
                loss = torch.nn.functional.cross_entropy(
                    prediction.logits[0].float(), labels[positions], reduction="sum"
                )
                loss = loss / (num_items_in_batch if num_items_in_batch is not None else positions.numel())
                return (loss, prediction) if return_outputs else loss

        class RecordProgress(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                config["history"] = state.log_history
                config["global_step"] = state.global_step
                write_json(out / "training_logs.json", config)
                loss_artifacts(out, state.log_history)

        training_args = TrainingArguments(
            output_dir=str(args.scratch_dir), report_to=[], seed=SEED, data_seed=SEED,
            num_train_epochs=2, per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=8, learning_rate=1.5e-4, warmup_ratio=0.05,
            lr_scheduler_type="cosine", optim="paged_adamw_8bit", fp16=True, bf16=False,
            eval_strategy="steps", eval_steps=15, eval_on_start=True,
            save_strategy="steps", save_steps=15, save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            group_by_length=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1,
            logging_first_step=True, prediction_loss_only=True,
            remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=0,
        )
        config["hyperparameters"] = training_args.to_sanitized_dict()
        # Omit scratch host paths. The metrics and checkpoints retain their step numbers.
        config["hyperparameters"]["output_dir"] = "<scratch>"
        config["hyperparameters"]["logging_dir"] = "<scratch>"
        trainer = AssistantTrainer(
            model=model, args=training_args, data_collator=collate, callbacks=[RecordProgress()],
            train_dataset=encoded["train"], eval_dataset=encoded["val"], processing_class=tokenizer,
        )
        trainer.model_accepts_loss_kwargs = True
        config["status"] = "training"
        start_training = time.monotonic()
        trainer.train()
        elapsed = time.monotonic() - start_training
        best = Path(trainer.state.best_model_checkpoint or "").name
        if not best.startswith("checkpoint-") or trainer.state.best_metric is None:
            raise RuntimeError("Trainer did not select a validation-loss checkpoint")
        best_step = int(best.removeprefix("checkpoint-"))
        baseline_eval = next((e["eval_loss"] for e in trainer.state.log_history
                              if e.get("step") == 0 and "eval_loss" in e), None)
        best_eval = next(e for e in trainer.state.log_history
                         if e.get("step") == best_step and "eval_loss" in e)
        config.update(
            status="smoke_validation", global_step=trainer.state.global_step,
            baseline_eval_loss=baseline_eval, best_eval_loss=trainer.state.best_metric,
            best_checkpoint=best, best_step=best_step, best_epoch=best_eval.get("epoch"),
            train_duration_seconds=round(elapsed, 3), history=trainer.state.log_history,
            peak_training_torch_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
            peak_training_torch_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2),
        )
        trainer.save_model(str(out))
        tokenizer.save_pretrained(str(out))
        # The exported adapter must retain the exact source checkpoint revision.
        adapter_path = out / "adapter_config.json"
        adapter_config = json.loads(adapter_path.read_text(encoding="utf-8"))
        adapter_config["revision"] = MODEL_REVISION
        write_json(adapter_path, adapter_config)
        write_json(out / "training_logs.json", config)
        loss_artifacts(out, trainer.state.log_history)
        config["smoke_validation"] = smoke_validation(trainer.model, tokenizer, rows["val"], out)
        shutil.copyfile(Path(__file__).with_name("serve_peft.py"), out / "serve_peft.py")
        shutil.copyfile(Path(__file__).with_name("requirements.txt"), out / "requirements.txt")
        config["status"] = "complete"
    except Exception as exc:
        config.update(status="error", error=f"{type(exc).__name__}: {exc}")
        if start_training is not None:
            config["train_duration_before_error_seconds"] = round(time.monotonic() - start_training, 3)
        raise
    finally:
        meter_stop.set()
        meter.join(timeout=20)
        (out / "nvidia-smi_end.txt").write_text(nvidia_smi() + "\n", encoding="utf-8")
        config["wall_duration_seconds"] = round(time.monotonic() - start_wall, 3)
        config["peak_torch_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        config["peak_torch_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 2)
        write_json(out / "training_logs.json", config)
        if trainer is not None:
            loss_artifacts(out, trainer.state.log_history)
    print("TRAINING_COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()

