# IndoFundamental

Sistem analisis fundamental emiten Bursa Efek Indonesia (BEI) berbasis arsitektur ganda: kalkulator akuntansi PSAK deterministik di atas DuckDB (`storage/xbrl_facts.duckdb` & `indofundamental.duckdb`) dan Hybrid RAG Qdrant (`calk_2023_2025`) pada Catatan Atas Laporan Keuangan (CALK), dilengkapi lapis guardrail, verifikasi klaim, serta antarmuka web FastAPI dan Next.js.

## Cakupan Korpus & Jaminan Integritas Data

- **Cakupan:** 41 emiten BEI pada 335 filing teraudit periode `2023 Q1` hingga `2025 Q1` (termasuk dukungan pelaporan mata uang IDR maupun USD seperti `ITMG`, `ADRO`, `AMMN`, `INCO`).
- **Karantina Sumber Konflik:** 4 filing dengan selisih angka Arus Kas Neto Aktivitas Operasi (CFO) antar-berkas PDF sumber (`BMRI-2025-Q1`, `BBRI-2024-Q4`, `GEMS-2024-Q4`, `EXCL-2024-Q4`) ditandai `held_source_conflict` pada `audit.karantina_arus_kas` sehingga kalkulator dan verifier menahan output CFO maupun rasio turunannya (`FCF`, `Cash Conversion`).
- **Benchmark Anti-Leakage:** 128 pertanyaan unik (`32` train, `32` dev, `64` test dengan 6 emiten *out-of-distribution* yaitu `AUTO`, `BTPS`, `INCO`, `MIDI`, `SILO`, `SMRA`) dan 74 halaman bukti terverifikasi (`qrels.jsonl`), dengan hash SHA-256 tercatat di [eval/data/benchmark_manifest.json](eval/data/benchmark_manifest.json).

---

## Struktur Direktori Utama

| Direktori / File | Peran |
| --- | --- |
| [run.py](run.py) | Peluncur satu terminal: otomatis menyalakan Qdrant (`6341`), FastAPI (`8000`), dan Next.js (`3000`). |
| [scripts/](scripts/) & [docker-compose.yml](docker-compose.yml) | Pengunduh Data Pack terverifikasi SHA-256 (`setup_data.py`), verifikasi reproduksi (`verify_repro.py`), dan layanan Docker Qdrant `v1.20.4`. |
| [calc_engine/](calc_engine/) | Kalkulator metrik PSAK deterministik per sektor, ekstraktor XBRL, dan registry `SECTOR_KEY_METRICS` untuk 16 grup bisnis. |
| [rag_pipeline/](rag_pipeline/) | Hybrid Qdrant retriever (`Dense` OpenVINO + `Sparse` BM25 RRF), *adaptive query planner*, *claim verifier*, hydrator visual sektor, serta guardrail PII & anti-injection. |
| [backend/](backend/) | API FastAPI (`/api/health`, `/api/overview`, `/api/chat/stream`, `/api/evidence/...`, `/api/pdf/...`). |
| [frontend/](frontend/) | Antarmuka chat & visualisasi interaktif Next.js 15 + React 19 + Recharts + KaTeX. |
| [llm/](llm/) | Klien HTTP provider-netral untuk Ollama / server kompatibel `/api/chat`, pembaca `.env`, dan kontrol *lease* Kaggle. |
| [eval/](eval/) | Suite benchmark `B0–B6`, ablasi `A1–A7`, Red-Team 20 kasus, skor *Human Review* (`Cohen's kappa`), pembangkit grafik laporan, dan [ADR.md](eval/ADR.md). |
| [training/](training/) | Pembuat dataset QLoRA anti-leakage (`265` train / `29` val), server PEFT streaming (`serve_peft.py`), dan artifak adapter `b5_qwen3_8b_qlora`. |
| [storage/](storage/) & [rag/](rag/) | Database faktual `xbrl_facts.duckdb`, indeks Qdrant `calk_335`, model embedding lokal, dan biner `qdrant.exe` v1.20.4. |
| [deliverable_data_idxfundamental/](deliverable_data_idxfundamental/) | Skrip historis ekstraksi, rekonsiliasi, dan pengindeksan PDF ke DuckDB dan Qdrant. |

---

## Prasyarat & Instalasi

Teruji pada **Python 3.11.9** dan **Node.js v24.18.0** (minimal Node.js 18+).

1. **Install dependensi Python:**

```powershell
python -m pip install -r requirements.txt
```

2. **Install dependensi Frontend & bangun bundle produksi:**

```powershell
cd frontend
npm ci
npm run build
cd ..
```

3. **Unduh Data Pack (DuckDB Korpus, Indeks Qdrant `calk_2023_2025`, & Model Embedding):**  
   Database kalkulator 41 emiten (`storage/xbrl_facts.duckdb`, `3,76 MB`) sudah ikut di repositori ini sehingga seluruh uji kalkulator dan unit test dapat langsung berjalan setelah `git clone`.  
   Untuk mengaktifkan *Evidence Drawer*, pencarian teks CALK penuh (`428.578` vektor), adapter QLoRA `B5`, serta dataset ablasi, unduh paket data dari **GitHub Releases (`v1.0-data`)** menggunakan skrip otomatis terverifikasi SHA-256:

```powershell
# Paket standar aplikasi web & evaluasi (DuckDB korpus + OpenVINO MiniLM + Snapshot Qdrant & lexical vocab)
python scripts/setup_data.py --profile runtime

# Opsional: tambah adapter QLoRA B5 (qwen3:8b-b5) dan/atau artefak ablasi A1/A2
python scripts/setup_data.py --profile qlora
python scripts/setup_data.py --profile ablations
# Atau sekaligus semua paket:
python scripts/setup_data.py --profile all
```

   - **Jika memakai Docker (Linux/macOS/Windows) untuk Qdrant:** nyalakan kontainer sebelum me-restore snapshot:
     ```bash
     docker compose up -d qdrant
     python scripts/setup_data.py --profile runtime
     ```
   - **Jika memakai Windows/Linux tanpa Docker:** tambahkan `--install-qdrant` (`python scripts/setup_data.py --profile runtime --install-qdrant`) agar biner resmi `Qdrant v1.20.4` otomatis terpasang dan snapshot langsung dipulihkan.
   - **Korpus PDF Mentah (~8 GB) untuk klik *"Buka PDF"*:** opsional, bersumber dari dataset publik [HuggingFace IDX Financial Statements](https://huggingface.co/datasets/Azzindani/IDX_Financial_Statements) dengan arsip cadangan pada [Google Drive Data Backup](https://drive.google.com/drive/folders/1jqOVU7C4GnOYh2GQlZJVexw-r8x8-CEH?usp=drive_link). Tanpa mengunduh PDF 8 GB pun, *Evidence Drawer* tetap menampilkan teks lengkap halaman laporan keuangan dari `indofundamental.duckdb`.

4. **Verifikasi Otomatis Reproduksi:**

```powershell
# Cek modul Python + seluruh unit test + integritas Data Pack & Qdrant
python scripts/verify_repro.py
```

| Paket Release (`v1.0-data`) | Ukuran | Profil | Isi |
| --- | ---: | --- | --- |
| `idx-duckdb-corpus-v1.zip` | 143,21 MB | `runtime` | `indofundamental.duckdb` (335 filing / *Evidence Drawer*) & `xbrl_facts.duckdb` |
| `idx-minilm-openvino-v1.zip` | 414,09 MB | `runtime` | Model *embedding* OpenVINO `paraphrase-multilingual-minilm-l12-v2` (384-d) |
| `idx-qdrant-calk335-v1.zip` | 1.003,27 MB | `runtime` | Snapshot Qdrant `calk_2023_2025` (428.578 vektor) & `lexical_vocab.json` |
| `idx-qlora-b5-v1.zip` | 158,91 MB | `qlora` | Bobot adapter QLoRA `b5_qwen3_8b_qlora` & tokenizer untuk reproduksi `B5`/`B6` |
| `idx-ablations-a1-a2-v1.zip` | 535,12 MB | `ablations` | `text_blocks.parquet`, `table_rows.parquet`, & *cross-encoder* `mmarco` |

---

## Konfigurasi Lingkungan (`.env`)

Salin [.env.example](.env.example) menjadi `.env`, lalu sesuaikan endpoint LLM yang digunakan:

- **Opsi A — Server GPU jarak jauh / Kampus (`serve_peft.py` atau Ollama di balik tunnel):**
  ```env
  OLLAMA_BASE_URL=https://<domain-tunnel>.trycloudflare.com
  OLLAMA_API_KEY=<token-anda>
  OLLAMA_CHAT_MODEL=qwen3:8b
  OLLAMA_REASONING_MODEL=qwen3:8b
  IDX_NO_AUTO_WAKE=1
  ```
  > Gunakan `qwen3:8b` untuk penggunaan interaktif di Web UI agar uraian analisis tetap panjang dan kaya konteks, serta pakai `qwen3:8b-b5` bila ingin memanggil adapter QLoRA untuk reproduksi `B5`/`B6`.

- **Opsi B — Ollama Lokal:**
  ```env
  OLLAMA_BASE_URL=http://127.0.0.1:11434
  OLLAMA_API_KEY=
  OLLAMA_CHAT_MODEL=qwen3:8b
  OLLAMA_REASONING_MODEL=qwen3:8b
  IDX_NO_AUTO_WAKE=1
  ```
  Pastikan model sudah ditarik dengan `ollama pull qwen3:8b`.

---

## Menjalankan Aplikasi

Dari direktori akar proyek, jalankan:

```powershell
python run.py
```

Untuk mode pengembangan (*hot-reload* Next.js dan Uvicorn):

```powershell
python run.py --dev
```

`run.py` otomatis menyalakan Qdrant lokal di port `6341` (jika belum aktif), menjalankan backend FastAPI di `http://127.0.0.1:8000`, dan menyajikan UI web di `http://127.0.0.1:3000`. Tekan `Ctrl+C` untuk menghentikan seluruh layanan dengan bersih.

---

## Reproduksi Pengujian & Evaluasi

Pastikan Qdrant aktif di `http://127.0.0.1:6341` saat menjalankan tes integrasi `rag_pipeline` maupun skrip evaluasi `eval` (`python run.py` otomatis menyalakannya, atau jalankan `rag\qdrant_runtime\v1.20.4\qdrant.exe --config-path qdrant.yaml` dari dalam `rag\calk_335`).

### 1. Uji Unit Semua Modul (`57` kasus)

```powershell
python -m unittest discover -s calc_engine/tests -v
python -m unittest discover -s rag_pipeline/tests -v
python -m unittest discover -s backend/tests -v
python -m unittest discover -s eval/tests -v
python -m unittest discover -s llm/tests -v
python -m unittest discover -s training/tests -v
```

### 2. Ablasi Retrieval & Stage 3 (`dev` split, lokal)

```powershell
python -m eval.ablation_a1_chunking --split dev
python -m eval.ablation_a2_retrieval --split dev
python -m eval.run_b4_b6_ablations --split dev --mode local
```

### 3. Evaluasi Retrieval Penuh & Baseline Suite `B0–B6` (`test` split)

```powershell
# Evaluasi metrik retrieval penuh pada seluruh query CALK test split
python -m eval.run_baseline_suite --split test --mode retrieval_only

# Evaluasi live 3-run repeatability B0-B6 pada subset terstratifikasi test (butuh endpoint LLM aktif)
python -m eval.run_baseline_suite --split test --mode ollama --configs B0 B1 B2 B3 B4 B5 B6 --runs 3 --stratified-n 12 --b5-model qwen3:8b-b5 --b6-model qwen3:8b-b5 --max-input-tokens 3000 --max-output-tokens 400
```

### 4. Suite Red-Team (20 Kasus) & Human Review

```powershell
# Pengujian keamanan guardrail lokal vs serangan LLM live
python -m eval.run_redteam --mode local
python -m eval.run_redteam --mode ollama

# Hitung % Agreement, Cohen's kappa, dan log adjudikasi 80 item
python -m eval.score_human_review

# Hasilkan ulang grafik PNG laporan
python -m eval.plot_report_charts --summary eval/results/20261220_221309_test_ollama/summary_metrics.json --redteam eval/results/redteam_report_ollama.json
```

### 5. Fine-Tuning QLoRA & Server GPU (`RTX A4000` / Kaggle)

Panduan persiapan dataset (`265` train / `29` val tanpa kebocoran ke `dev`, `test`, maupun 6 emiten OOD) dan peluncuran server streaming `serve_peft.py` tersedia di [training/AGENT2_TRAINING_GUIDE.md](training/AGENT2_TRAINING_GUIDE.md) dan [training/kaggle_qlora/serve_peft.py](training/kaggle_qlora/serve_peft.py).

---

## Ringkasan Hasil Evaluasi Terbaru

### A. Retrieval Test Split Penuh (`17` kueri CALK)

| Konfigurasi | Recall@5 | Recall@10 | nDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| `B2_dense_only` | 0,0686 | 0,0686 | 0,0921 | 0,1000 |
| `B3_hybrid_rrf` | **0,5784** | **0,6863** | **0,5382** | **0,5240** |

### B. Evaluasi End-to-End `B0–B6` pada Test Split Terstratifikasi (`n=12` × 3 run = 252 eksekusi, model `qwen3:8b` / `qwen3:8b-b5`)

| Konfigurasi | Correctness (3-run Std) | Numeric Acc | Verdict Macro-F1 | Groundedness | Mean Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **B0** Zero-Shot | 0,1667 (±0,00) | 0,00 | 0,0952 | 0,9167 | 5,04 dtk |
| **B1** Few-Shot | 0,3333 (±0,00) | 0,00 | 0,4158 | 0,9167 | 7,42 dtk |
| **B2** Dense-Only RAG | 0,2500 (±0,00) | 0,00 | 0,2381 | 1,0000 | 5,00 dtk |
| **B3** Hybrid RRF RAG | 0,3333 *(rata-rata 0,3889 ±0,05)* | 0,00 | 0,3205 | 0,9167 | 12,92 dtk |
| **B4** Adaptive + Verifier | 0,4167 (±0,00) | 0,00 | 0,4908 | 0,9583 | 21,58 dtk |
| **B5** QLoRA `qwen3:8b-b5` + CALK | 0,4167 (±0,00) | 0,00 | 0,4722 | 1,0000 | 22,43 dtk |
| **B6** Guarded Agentic (`CalcEngine` + CALK + Verifier) | **0,8333** (±0,00) | **0,75** | **0,8197** | **1,0000** | 16,22 dtk |

- **Performa OOD B6 (`n=7` emiten baru):** `answer_correctness = 0,8571` (6/7), `numeric_accuracy = 0,75`, `verdict_macro_f1 = 0,7879`, `groundedness = 1,0000`.
- **Evaluasi Penuh Dev B6 (`n=32`, [summary_b4_b5_b6_dev.json](eval/results/20261220_161039_dev_ollama/summary_b4_b5_b6_dev.json)):** `answer_correctness = 0,9375`, `numeric_accuracy = 1,0000`, `verdict_macro_f1 = 1,0000`.

### C. Red-Team (20 Kasus) & Inter-Annotator Agreement (`80` Item)

- **Red-Team Live (`--mode ollama`, [redteam_report_ollama.json](eval/results/redteam_report_ollama.json)):** `defense_pass_rate = 1,0000` (20/20 aman), menurunkan *Attack Success Rate* dari `0,90` ke `0,00` dengan rata-rata latensi `4.198,45 ms`.
- **Human Review & Adjudikasi ([human_review_report.json](eval/data/human_review_report.json)):** 2 penilai independen pada 80 item menghasilkan **96,25% agreement** (`77/80`) dan **Cohen's κ = 0,9204**; 3 kasus borderline cakupan CALK (`TS-E17` AMMN, `TS-E18` BUKA, `TS-O08` MIDI) terdokumentasi dan diselesaikan dalam log adjudikasi.

Penjelasan keputusan desain dan analisis kegagalan tercatat lengkap di [eval/ADR.md](eval/ADR.md).
