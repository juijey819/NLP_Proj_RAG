# Instruksi Training & Evaluasi QLoRA `B5` (`Qwen/Qwen3-8B`) — Panduan untuk Agent 2

Dokumen ini adalah kontrak kerja mandiri untuk **Agent 2** agar proses *fine-tuning* QLoRA tahap **B5** dan evaluasi **A4** (`NLP_IR.pdf`) berjalan rapi, *reproducible*, tanpa membocorkan data uji, dan langsung kompatibel dengan *evaluation harness* IndoFundamental di `eval/`.

---

## 1. Sumber Data & Aturan Anti-Leakage (WAJIB)
Dataset sudah digenerasi secara terverifikasi di folder `training/data/`:
- `training/data/qlora_train.jsonl` (~90% data latih)
- `training/data/qlora_val.jsonl` (~10% data validasi internal dari pool train)
- `training/data/dataset_manifest.json` (SHA-256 & rincian kategori)

**Larangan Keras (`NLP_IR.pdf` 1.2 & Ablasi A4):**
1. **DILARANG** membaca, mengambil sampel, atau mengevaluasi ulang hyperparameter memakai `eval/data/queries.jsonl` bagian `split == "dev"` maupun `split == "test"`, atau `eval/data/qrels.jsonl` milik `dev`/`test`.
2. **DILARANG** memasukkan 6 emiten *held-out OOD* (**`AUTO`**, **`BTPS`**, **`INCO`**, **`MIDI`**, **`SILO`**, **`SMRA`**) ke data latih tambahan apa pun, karena keenamnya dipakai mengukur performa *Out-of-Distribution* (`A4`) pada `test`.
3. **DILARANG** menambah data dari 3 kasus konflik `dev`/`test` (`GEMS-2024-Q4`, `BMRI-2025-Q1`, `BBRI-2024-Q4`).

Format tiap baris JSONL menggunakan schema chat standar:
```json
{
  "id": "QL-...",
  "category": "...",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

---

## 2. Konfigurasi Model & Hyperparameter QLoRA (Kaggle T4)
Sesuai kontrak konsistensi **B0–B6** (`NLP_IR.pdf`):
- **Base model WAJIB:** **`Qwen/Qwen3-8B`** (persis satu keluarga dengan `qwen3:8b` di Ollama yang dipakai pada B0–B4).
- **Template chat saat tokenisasi:** gunakan `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)` (karena sistem produksi memanggil `qwen3:8b` dengan `think=False`), dan hitung **loss hanya pada token jawaban `assistant`** (*assistant-only loss masking* / `DataCollatorForCompletionOnlyLM` atau mask `-100` sebelum `<|im_start|>assistant\n`).
- **Seting QLoRA 4-bit realistis di GPU Kaggle (2x Tesla T4 15 GiB atau 1x T4/P100):**
  - Quantization: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)` *(pakai `fp16`, bukan `bf16`, karena arsitektur Turing T4 optimal di `fp16`)*.
  - LoRA (`peft`): `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`, `task_type="CAUSAL_LM"`.
  - Sequence length: `max_seq_length = 4096` (cek persentil panjang token `qlora_train.jsonl`; pangkas/lewatkan baris `> 4096` jika ada supaya VRAM tidak OOM).
  - Optimizer & schedule: `paged_adamw_8bit`, `learning_rate=1.5e-4` (atau `2e-4`), `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8` (effective batch = `8`), `num_train_epochs=2` (`~66` steps total), `group_by_length=True`, dengan **`load_best_model_at_end=True`** memantau `eval_loss` pada `qlora_val.jsonl` setiap `eval_steps=15` (`save_steps=15`) untuk mencegah *overfitting* (`A4`).
  - `gradient_checkpointing=True`, `seed=42`.

---

## 3. Koordinasi Kaggle (PENTING — Jangan Timpa Server Web!)
- **JANGAN** mengubah atau mendorong ke slug kernel server inference `ahnafsega/indofundamental-ollama-runtime` di `kaggle/server/`.
- Buat/gunakan notebook & slug baru khusus training, misalnya `ahnafsega/indofundamental-qwen3-8b-qlora-b5` di folder `training/kaggle_qlora/`.
- Karena 1 akun Kaggle hanya bisa menjalankan 1 sesi GPU aktif dalam satu waktu, informasikan ke pengguna sebelum memicu push training di Kaggle agar tidak bertabrakan dengan sesi web `run.py`.

---

## 4. Artefak Wajib Disimpan (Untuk Bukti `B5` & Ablasi `A4` di `NLP_IR.pdf`)
Simpan semua hasil ke folder `training/artifacts/b5_qwen3_8b_qlora/`:
1. **Adapter LoRA + Tokenizer Config:** `adapter_config.json`, `adapter_model.safetensors`, `tokenizer*`
2. **Training Logs & Bukti Resource (`NLP_IR.pdf` 1.2 & 4.0):**
   - `training_logs.json` (berisi riwayat step `train_loss`, `eval_loss` di `qlora_val.jsonl`, epoch terbaik, learning rate, total durasi training detik, peak VRAM MB, GPU model dari `nvidia-smi`, dan hyperparameter lengkap).
   - `training_loss_curve.csv` (`step,train_loss,eval_loss`) agar mudah diplot ke laporan (*A4: ukur gain & overfit*).
3. **Export Agar Siap Diuji Ollama / `eval/` (`B5`):**
   - Pilihan terbaik: konversi adapter / merge 16-bit lalu quantize ke **GGUF (`Q4_K_M`)** memakai `llama.cpp` dan buat `Modelfile` Ollama (`FROM ./qwen3-8b-idx-b5-q4_k_m.gguf`), **ATAU** sediakan script serving/inference `PEFT` (`4-bit Qwen/Qwen3-8B + adapter`) yang mengekspos endpoint `/api/chat` kompatibel Ollama di Kaggle tunnel — sehingga `eval/run_baseline_suite.py --configs B5` dapat langsung mengetesnya pada budget konteks & prompt yang **persis sama dengan B4**.

---

## 5. Cara Agent 2 Mengevaluasi Training Mandiri (Sebelum Diserahkan ke Tahap 4/5)
Lakukan **hanya** pengecekan kualitas training berikut di `qlora_val.jsonl` (**belum menyentuh `test`**):
1. **Kurva Konvergensi & Cek Overfit:** pastikan `eval_loss` turun mulus dari baseline awal (`step 0`) dan pilih checkpoint dengan `eval_loss` terendah (`train_loss` tidak jauh anjlok sementara `eval_loss` naik tajam).
2. **Smoke Check Format pada 10 sampel `qlora_val.jsonl`:**
   - Metrik tersedia -> angka persis `PAYLOAD_FAKTA` dalam format `Rp X,XX T` / `XX,XX%`, tidak berhalusinasi.
   - Kasus `CONFLICT` (`EXCL-2024-Q4` / sintetis) -> memunculkan kata kunci `dikarantina` / `held_source_conflict`, tidak mengeluarkan angka CFO terlarang.
   - Kasus `NO_EVIDENCE` -> menyatakan `tidak tersedia` (*abstain*).
   - Kasus `BUKTI_CALK` -> menuliskan sitasi `[FILING_ID hal. PAGE]`.
3. **Integritas File:** pastikan tidak menyentuh `eval/data/`, `rag_pipeline/`, `calc_engine/`, maupun `backend/`.
