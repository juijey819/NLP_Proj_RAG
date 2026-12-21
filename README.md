# IndoFundamental

Asisten analisis fundamental untuk 41 emiten Bursa Efek Indonesia (BEI) periode `2023-Q1` sampai `2025-Q1`. Aplikasi ini menghitung rasio keuangan secara deterministik di DuckDB, mencari teks Catatan Atas Laporan Keuangan (CALK) di Qdrant, lalu menampilkan grafik sektor dan kutipan halaman laporan sumber di antarmuka web.

## Cara Menjalankan (3 Langkah)

Siapkan **Python 3.11+**, **Node.js 18+**, dan **[Ollama](https://ollama.com)**.

```powershell
# 1. Clone repositori
git clone https://github.com/juijey819/NLP_Proj_RAG.git
cd NLP_Proj_RAG

# 2. Setup otomatis (dependensi Python, build frontend, .env, Data Pack DuckDB+Qdrant, dan ollama pull qwen3:8b)
python scripts/setup.py

# 3. Jalankan backend, Qdrant, dan web UI
python run.py
```

Setelah terminal menampilkan status aktif, buka `http://127.0.0.1:3000`. Tekan `Ctrl+C` untuk menghentikan seluruh layanan.

Catatan konfigurasi opsional:
- Jika perangkat lokal tidak kuat menjalankan `qwen3:8b`, jalankan [kaggle/server/ollama_server_kaggle.ipynb](kaggle/server/ollama_server_kaggle.ipynb) di GPU gratis Kaggle (`T4 x2`), lalu tempel URL tunnel yang muncul ke `OLLAMA_BASE_URL` di berkas `.env`.
- Jika ingin sekaligus mengunduh adapter QLoRA B5 dan data ablasi, ganti langkah kedua menjadi `python scripts/setup.py --profile all`.
- Jika memakai Docker untuk Qdrant, jalankan `docker compose up -d qdrant` sebelum langkah kedua; tanpa Docker, skrip setup otomatis memasang biner Qdrant `v1.20.4` untuk Windows atau Linux.

## Isi Paket Data (`v1.0-data`)

Database kalkulator untuk 41 emiten (`storage/xbrl_facts.duckdb`, `3,76 MB`) sudah ikut terunduh saat `git clone`. Data yang ukurannya lebih besar ditarik otomatis oleh `scripts/setup.py` dari [GitHub Release `v1.0-data`](https://github.com/juijey819/NLP_Proj_RAG/releases/tag/v1.0-data) dan diperiksa hash SHA-256-nya.

| Berkas Paket | Ukuran | Profil | Isi |
| --- | ---: | --- | --- |
| `idx-duckdb-corpus-v1.zip` | 143,21 MB | `runtime` | `indofundamental.duckdb` (`335` laporan keuangan) untuk kutipan halaman |
| `idx-minilm-openvino-v1.zip` | 414,09 MB | `runtime` | Model *embedding* OpenVINO `paraphrase-multilingual-minilm-l12-v2` (384-d) |
| `idx-qdrant-calk335-v1.zip` | 1.003,27 MB | `runtime` | Snapshot Qdrant `calk_2023_2025` (`428.578` vektor) dan `lexical_vocab.json` |
| `idx-qlora-b5-v1.zip` | 158,91 MB | `qlora` | Bobot adapter QLoRA `b5_qwen3_8b_qlora` dan tokenizer |
| `idx-ablations-a1-a2-v1.zip` | 535,12 MB | `ablations` | Parquet `audit/ekstraksi_335/` dan *cross-encoder* `mmarco` |

Korpus PDF mentah (`~8 GB`) tidak ikut ditarik agar instalasi tetap ringan. Tanpa berkas PDF mentah tersebut, panel kutipan bukti di web UI tetap menampilkan teks penuh per halaman dari `indofundamental.duckdb`. Bila membutuhkan berkas PDF aslinya, salin dari [dataset HuggingFace](https://huggingface.co/datasets/Azzindani/IDX_Financial_Statements) atau [arsip cadangan Google Drive](https://drive.google.com/drive/folders/1jqOVU7C4GnOYh2GQlZJVexw-r8x8-CEH?usp=drive_link).

## Struktur Repositori

| Bagian | Fungsi |
| --- | --- |
| [run.py](run.py) | Peluncur satu perintah untuk Qdrant (`6341`), FastAPI (`8000`), dan Next.js (`3000`). |
| [scripts/](scripts/) dan [docker-compose.yml](docker-compose.yml) | Installer otomatis (`setup.py`), pengunduh Data Pack (`setup_data.py`), verifikasi (`verify_repro.py`), dan konfigurasi Qdrant. |
| [calc_engine/](calc_engine/) | Kalkulator rasio PSAK deterministik per sektor, ekstraktor XBRL, dan daftar metrik `16` grup industri. |
| [rag_pipeline/](rag_pipeline/) | Pencarian hibrida Qdrant (`Dense` OpenVINO + `BM25 RRF`), perencana kueri adaptif, penyaring injeksi/PII, dan pembuat grafik sektor. |
| [backend/](backend/) dan [frontend/](frontend/) | API FastAPI (`/api/overview`, `/api/chat/stream`, `/api/evidence`, `/api/pdf`) dan antarmuka Next.js 15 + Recharts. |
| [llm/](llm/) | Klien HTTP untuk Ollama lokal maupun remote (`serve_peft.py` atau Kaggle). |
| [eval/](eval/) dan [training/](training/) | Suite evaluasi (`B0–B6`, `A1–A7`, Red-Team, *Human Review*), grafik laporan, dan skrip *fine-tuning* QLoRA (`265` latih / `29` validasi). |
| [deliverable_data_idxfundamental/](deliverable_data_idxfundamental/) | Skrip ekstraksi dan pengindeksan awal PDF ke DuckDB dan Qdrant. |

## Mengulang Pengujian dan Evaluasi

Untuk mengecek instalasi, kelengkapan Data Pack, dan `57` unit test sekaligus:

```powershell
python scripts/verify_repro.py
```

Jika hanya ingin menjalankan unit test kode tanpa mengunduh Data Pack:

```powershell
python scripts/verify_repro.py --code-only
```

Perintah eksperimen di folder `eval/` (membutuhkan Qdrant aktif di `http://127.0.0.1:6341` dan endpoint `qwen3:8b` untuk mode live):

```powershell
# Ablasi chunking (A1), retrieval (A2), serta verifier/budget/adaptif lokal
python -m eval.ablation_a1_chunking --split dev
python -m eval.ablation_a2_retrieval --split dev
python -m eval.run_b4_b6_ablations --split dev --mode local

# Retrieval test penuh dan pembandingan B0 sampai B6 (3 run x 12 pertanyaan)
python -m eval.run_baseline_suite --split test --mode retrieval_only
python -m eval.run_baseline_suite --split test --mode ollama --configs B0 B1 B2 B3 B4 B5 B6 --runs 3 --stratified-n 12 --b5-model qwen3:8b-b5 --b6-model qwen3:8b-b5 --max-input-tokens 3000 --max-output-tokens 400

# Pengujian keamanan (20 kasus), kesepakatan dua penilai (80 item), dan grafik
python -m eval.run_redteam --mode local
python -m eval.run_redteam --mode ollama
python -m eval.score_human_review
python -m eval.plot_report_charts --summary eval/results/20261220_221309_test_ollama/summary_metrics.json --redteam eval/results/redteam_report_ollama.json
```

Panduan pelatihan QLoRA (`265` sampel latih dan `29` sampel validasi tanpa irisan ke `dev`, `test`, maupun 6 emiten *out-of-distribution* yaitu `AUTO`, `BTPS`, `INCO`, `MIDI`, `SILO`, `SMRA`) tersedia di [training/AGENT2_TRAINING_GUIDE.md](training/AGENT2_TRAINING_GUIDE.md).

## Ringkasan Hasil Uji

Pencarian teks CALK pada `17` kueri *test split* menunjukkan bahwa pencarian hibrida `BM25` + *dense embedding* (`B3`) mengungguli pencarian semantik saja (`B2`):

| Konfigurasi | Recall@5 | Recall@10 | nDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| `B2` (`dense_only`) | 0,0686 | 0,0686 | 0,0921 | 0,1000 |
| `B3` (`hybrid_rrf`) | **0,5784** | **0,6863** | **0,5382** | **0,5240** |

Pembandingan `B0` sampai `B6` pada `12` kueri terstratifikasi (`3` run independen = `252` eksekusi) memperlihatkan lonjakan akurasi setelah kalkulator deterministik dan verifikator dihubungkan ke model (`B6`):

| Konfigurasi | Correctness (3-run Std) | Numeric Acc | Verdict Macro-F1 | Groundedness | Rata-rata Latensi |
| --- | ---: | ---: | ---: | ---: | ---: |
| **B0** Zero-Shot | 0,1667 (±0,00) | 0,00 | 0,0952 | 0,9167 | 5,04 dtk |
| **B1** Few-Shot | 0,3333 (±0,00) | 0,00 | 0,4158 | 0,9167 | 7,42 dtk |
| **B2** Dense-Only RAG | 0,2500 (±0,00) | 0,00 | 0,2381 | 1,0000 | 5,00 dtk |
| **B3** Hybrid RRF RAG | 0,3333 *(rata-rata 0,3889 ±0,05)* | 0,00 | 0,3205 | 0,9167 | 12,92 dtk |
| **B4** Adaptive + Verifier | 0,4167 (±0,00) | 0,00 | 0,4908 | 0,9583 | 21,58 dtk |
| **B5** QLoRA `qwen3:8b-b5` + CALK | 0,4167 (±0,00) | 0,00 | 0,4722 | 1,0000 | 22,43 dtk |
| **B6** Agentic (`CalcEngine` + CALK + Verifier) | **0,8333** (±0,00) | **0,75** | **0,8197** | **1,0000** | 16,22 dtk |

Capaian tambahan pada pengujian akhir meliputi akurasi *out-of-distribution* `B6` sebesar `0,8571` (`6/7` kasus emiten baru), skor penuh `dev` (`n=32`) sebesar `0,9375`, tingkat pertahanan Red-Team live `1,0000` (`20/20` kasus aman, *Attack Success Rate* turun dari `0,90` ke `0,00`), dan kesepakatan dua penilai manusia pada `80` item sebesar `96,25%` (`Cohen's kappa = 0,9204`). Detail keputusan desain tercatat pada [eval/ADR.md](eval/ADR.md).
