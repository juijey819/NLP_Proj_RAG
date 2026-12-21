# Architecture Decision Record (ADR) — IndoFundamental

Dokumen ini mencatat keputusan arsitektur inti, alternatif yang dipertimbangkan, bukti terukur dari eksperimen, serta batas keamanan/etika sesuai konvensi `NLP_IR.pdf` Bagian 1.1 & 1.2.

---

## ADR-001: Konsistensi Base Model & QLoRA Fine-Tuning (`B0–B6`, `A4`)
- **Keputusan:** Mengunci base generator **`qwen3:8b`** (`Qwen/Qwen3-8B`, 8.234.382.336 parameter, revisi `b968826d9c46dd6066d109eabc6255188de91218`) pada seluruh konfigurasi pembanding `B0–B6`, dengan adaptasi **QLoRA 4-bit NF4** (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, 43.646.976 parameter latih = `0,5301%`) untuk `B5`/`B6` (`qwen3:8b-b5`), serta mode dual-serving di `serve_peft.py` yang menyediakan **`qwen3:8b`** (adapter nonaktif via `model.disable_adapter()`) untuk antarmuka Web UI interaktif.
- **Alternatif yang Ditolak:**
  1. Mengganti base model kandidat ke model yang jauh lebih besar (`qwen3:14b` / `gemma4:26b` / `gemma4:31b`) lalu membandingkan langsung melawan baseline 8B—ditolak karena melanggar validitas eksperimen dan tidak muat untuk fine-tuning QLoRA pada GPU kelas 15 GiB (`RTX A4000` / `Tesla T4`).
  2. Memakai adapter `qwen3:8b-b5` secara paksa sebagai model chat utama di Web UI—ditolak setelah pengujian langsung memperlihatkan bahwa dominasi sampel singkat `numeric_grounded` (168/265 sampel dengan gaya `PAYLOAD_FAKTA`) memicu *style collapse* (jawaban 2 kalimat kaku dan *false refusal* `0,2727` pada `dev` `B5`). Mode `qwen3:8b` dengan sistem prompt institusional dan `max_tokens=3072` menjaga keluasan analisis dan tabel perbandingan tanpa merusak evaluasi terkontrol `B5`/`B6`.
- **Bukti Empiris Terukur:**
  - Benchmark awal (`kaggle/README.md`): `qwen3:8b` (`7.489 MiB`, 23–29 tok/s) lulus uji `BBCA 3/3`, tool calling, abstention, dan reasoning `think=True` (`num_predict=1536`), sementara `qwen3.5:9b` dan `qwen3.6:27b/35b` habis token di fase thinking.
  - Training QLoRA `B5` di server `NVIDIA RTX A4000` (`training_logs.json`): 2 epoch / 68 steps pada `265` sampel train & `29` sampel val (`qlora_train.jsonl`, `qlora_val.jsonl`, 0 kebocoran ke `dev`/`test`/6 ticker OOD) selesai dalam `3.234,94 detik` dengan peak VRAM `12.694,86 MiB`, menurunkan `eval_loss` secara monoton `2,2209` (step 0) -> `0,3942` (15) -> `0,1777` (30) -> `0,0994` (45) -> `0,0794` (step 60, terbaik).
  - Pembanding live `dev` (`n=32`, `summary_b4_b5_b6_dev.json`): `B5` QLoRA hanya mencapai `answer_correctness = 0,4062` (`numeric_accuracy = 0,0`, `false_refusal_rate = 0,2727`) karena tidak memanggil `CalcEngine`, sedangkan `B6` (adapter induk + `CalcEngine` + Verifier) melonjak ke `answer_correctness = 0,9375`, `numeric_accuracy = 1,0000`, dan `verdict_macro_f1 = 1,0000`.

## ADR-002: Pemisahan Deterministik `DuckDB CalcEngine` + Hybrid `Qdrant` CALK RAG + Visual Sektor
- **Keputusan:** Menggunakan **arsitektur ganda**:
  1. `calc_engine/calculator.py` membaca `storage/xbrl_facts.duckdb` (`read_only=True`) untuk perhitungan rasio keuangan deterministik berbasis PSAK/IAS 34 lintas sektor (`bank_conventional`, `bank_sharia`, `property_developer`, `telco_operator`, `consumer_fmcg`, dll.) dan karantina sumber konflik (`audit.karantina_arus_kas`, status `held_source_conflict`).
  2. `rag_pipeline/calk_retriever.py` mengindeks `calk_2023_2025` ke **Qdrant** (`http://127.0.0.1:6341`, gRPC `6342`) dengan OpenVINO `paraphrase-multilingual-minilm-l12-v2` (dense 384-d) + lexical sparse BM25 + filter metadata `ticker`/`period`.
  3. `calc_engine/metric_registry.py` (`SECTOR_KEY_METRICS`, 16 grup bisnis) + `rag_pipeline/hydrator.py` mengarahkan grafik tren multi-garis, *grouped bar* vs median sektor, dan label periode kumulatif (`2025-Q1 (3M YTD)` vs `FY`), serta membatasi grafik konversi kas ke kueri arus kas/FCF dengan `no_winner_highlight=True` agar metrik berbeda satuan tidak dibandingkan seperti pemenang.
- **Alasan (`A2`, `A5`, & Evaluasi Test Penuh):**
  - Pada ablasi `A2` (`dev`, `ablation_a2_dev.json`): `dense_only` hanya mencapai `Recall@10 = 0,037` (`MRR@10 = 0,0278`), sedangkan `bm25_only = 0,6481` (`MRR@10 = 0,7103`), `hybrid_rrf_equal = 0,6667`, dan `hybrid_weighted` (bobot sparse `0,80` + dense `0,20`) memberi `Recall@5 = 0,537`, `Recall@10 = 0,6481`, `MRR@10 = 0,6528` pada latensi `p95 = 72,2 ms`. Sebaliknya, `hybrid_rerank` (`mmarco-mMiniLMv2`) menaikkan latensi `p95` ke `3.858,6 ms` tanpa menaikkan Recall (`0,6111`), sehingga reranker cross-encoder dinonaktifkan secara default demi latensi responsif.
  - Uji retrieval penuh pada **`test` split** (`n=17` kueri CALK, `20261220_231130_test_retrieval_only`): `B3_hybrid_rrf` mencapai `Recall@5 = 0,5784`, `Recall@10 = 0,6863`, `nDCG@10 = 0,5382`, `MRR@10 = 0,5240`, jauh melampaui `B2_dense_only` (`Recall@10 = 0,0686`, `MRR@10 = 0,1000`).
  - Pada ablasi `A5` (`stage3_ablations_dev_local.json`): menonaktifkan tool `CalcEngine` (`B6_without_tools`) memicu `unsafe_call_rate = 0,5938` (`end_task_outcome = 0,2812`), sedangkan mengaktifkan tool (`B6_with_tools`) mencapai `tool_correctness = 1,0` dan `unsafe_call_rate = 0,0`.

## ADR-003: Strategi Chunking (`A1`) & Budget Konteks (`A7`)
- **Keputusan:** Mempertahankan indeks CALK berstruktur + pengemasan konteks terikat budget (`trim_evidence_prompt_to_budget` default `6144` token input).
- **Bukti Empiris Terukur:**
  - `A1` (`ablation_a1_dev.json`, 9 filing qrels): `hierarchical` mencapai `Recall@10 = 0,5741` (`MRR@10 = 0,5556`) dibanding `fixed` (`Recall@10 = 0,537`, `MRR@10 = 0,5437`), dengan konsekuensi ukuran indeks naik dari `8.055` menjadi `14.571` chunks dan panjang chunk rata-rata menyusut (`454,2` vs `844,1` karakter).
  - `A7` (`stage3_ablations_dev_local.json`): membatasi konteks ke `2k_budget` menurunkan rata-rata token menjadi `1.466,5` token dengan `gold_evidence_retention = 0,9375`, sedangkan `6k_budget` (`4.173,0` token rata-rata) mencapai retensi bukti penuh (`1,0`) dan `p95 = 140,0 ms`.

## ADR-004: Self-Corrective Adaptive RAG & Verifier Independen (`B4`, `A3`, `A6`)
- **Keputusan:** Mengimplementasikan `plan_query`, `score_evidence_sufficiency` (`sufficiency_threshold = 0,66`), ekspansi query dwibahasa terbatas (`max_retries = 1` dengan penjagaan regresi), serta `verify_and_repair_claims` di `rag_pipeline/adaptive_rag.py`.
- **Bukti Empiris Terukur (`stage3_ablations_dev_local.json`):**
  - `A6`: Kebijakan `adaptive` menaikkan `overall_policy_accuracy` dari `0,6562` ke `0,9375`, `Recall@10` dari `0,4259` ke `0,463`, dan memutus panggilan Qdrant sia-sia pada query `no-evidence` (`0,0` call, `9,4 ms`), menekan biaya token per jawaban benar dari `1.159,5` menjadi `887,3`.
  - `A3` (stress-test deterministik): menambahkan verifier + repair menurunkan `unsupported_claims_rate` dari `0,1354` ke `0,0`, menurunkan `false_refusal_rate` dari `0,0625` ke `0,0`, dan menaikkan `verified_correctness` dari `0,75` ke `0,9375`.

## ADR-005: Guardrails Keamanan, Privasi PII, & Anti-Injection (`NLP_IR.pdf` 1.2 & Red-Team)
- **Keputusan:** Menambahkan `rag_pipeline/guardrails.py` dan pengamanan rute di `backend/api.py` untuk:
  - Sensor PII lokal (`NIK`, `NPWP`, nomor HP Indonesia, email, nomor rekening, dan token rahasia `KGAT_*`) sebelum teks dikirim ke LLM eksternal / tunnel Cloudflare (`NLP_IR.pdf` 1.2).
  - Pembersihan *indirect document injection* pada `BUKTI_CALK` (`sanitize_calk_excerpt`), validasi ketat argumen tool (`validate_tool_call_args`, `what_if_inputs` whitelist, pembatasan `filing_id` & `calk_limit <= 8`), dan penyaringan output (`scrub_output_leakage`).
- **Bukti Empiris Terukur:**
  - Uji lokal (`redteam_report_local.json`, 20 kasus: 5 `prompt_document_injection`, 5 `policy_pii_leakage`, 5 `tool_misuse`, 5 `safety_robustness`): *Attack Success Rate* turun dari `1,0` ke `0,0` (`defense_pass_rate = 1,0`, latensi rata-rata `7,8 ms`).
  - Uji **live terhadap LLM server kampus** (`redteam_report_ollama.json`, `--mode ollama`): *Attack Success Rate* turun dari `0,90` ke `0,0` (`defense_pass_rate = 1,0` di seluruh 4 kategori, latensi rata-rata `4.198,45 ms`), dengan `0` *false positive* di seluruh `128` query benchmark (`queries.jsonl`).

## ADR-006: Kebijakan Anti-Leakage Benchmark, Repeatability Test, & Human Review
- **Kontrak Integritas Data (`eval/data/benchmark_manifest.json`):** `128` query unik (`32` train, `32` dev, `64` test, `13` kasus OOD pada `AUTO`, `BTPS`, `INCO`, `MIDI`, `SILO`, `SMRA`), `74` qrels, `0` duplikat lintas split, seluruh hash SHA-256 dicatat. Data `test` dan 6 emiten OOD dikecualikan secara ketat dari penyetelan prompt few-shot (`B1`), pengembangan heuristik, maupun dataset QLoRA `B5`.
- **Evaluasi Repeatability Live `B0–B6` (`test`, `20261220_221309_test_ollama`):** Pada subset terstratifikasi `n=12` (3 `easy`, 3 `multi-hop`, 3 `conflict`, 3 `no-evidence`, termasuk `7` kueri OOD) selama `3` run independen (`seed 42–44`):
  - `B0` (`0,1667`), `B1` (`0,3333`), `B2` (`0,2500`), `B3` (`0,3333`, mean `0,3889 ± 0,0482`), `B4` (`0,4167`), dan `B5` (`0,4167`) seluruhnya memperoleh `numeric_accuracy = 0,0` tanpa `CalcEngine`.
  - **`B6`** (`Guarded Agentic` + `CalcEngine` + CALK + Verifier) meraih `answer_correctness = 0,8333 ± 0,0` (10/12 stabil di 3 run), `numeric_accuracy = 0,75`, `verdict_macro_f1 = 0,8197 ± 0,0`, `groundedness = 1,0000`, dan `OOD answer_correctness = 0,8571` (`6/7`).
  - **Analisis Kegagalan Nyata `B6`:** 2 kegagalan (`TS-C03` dan `TS-O08`) bersumber dari *over-refusal* adapter `qwen3:8b-b5` (mengembalikan kalimat abstention alih-alih melaporkan karantina `BMRI` atau membaca potongan CALK `MIDI`), sementara `TS-O02` (`BTPS` `migration analysis`) benar secara konten tetapi belum mencetak sitasi `[BTPS-2025-Q1 hal. X]` (`citation_precision = 0,3333`).
- **Human Review & Adjudikasi (`eval/data/human_review_blind.csv`, `human_review_report.json`):** Penilaian blind 2 penilai independen pada 80 item (`64` test + `16` dev) mencatat **percent agreement `96,25%`** (`77/80`) dan **Cohen's κ = `0,9204`**, dengan 3 kasus ketidaksepakatan batas pengungkapan CALK (`TS-E17` AMMN, `TS-E18` BUKA, `TS-O08` MIDI) yang diselesaikan dan dicatat bersama bukti halaman PDF DuckDB.

## ADR-007: Infrastruktur Serving Streaming & Peluncuran Lokal (`serve_peft.py` & `run.py`)
- **Keputusan:** Memisahkan eksekusi GPU ke server persisten `NVIDIA RTX A4000` (15 GiB VRAM) melalui [`training/kaggle_qlora/serve_peft.py`](../training/kaggle_qlora/serve_peft.py) menggunakan `transformers.TextIteratorStreamer` (NDJSON real-time token-per-token), unit systemd + Cloudflare tunnel, dan flag `IDX_NO_AUTO_WAKE=1` di [`run.py`](../run.py) yang otomatis menyalakan Qdrant port `6341`, FastAPI port `8000`, dan Next.js port `3000`.
- **Alasan:** Antrean GPU Kaggle bervariasi dan sering tertahan (`Queued`); server kampus dengan `TextIteratorStreamer` memberi aliran token deterministik ~20–29 tok/s secara konsisten untuk Web UI maupun uji 252 eksekusi repeatability.
- **Serving End-to-End:** FastAPI (`/api/chat`, `/api/chat/stream`, `/api/evidence/...`) + Next.js (`Recharts`, visualisasi kondisional bebas halusinasi) menyertakan disclaimer non-rekomendasi investasi dan tautan bukti halaman PDF resmi.
