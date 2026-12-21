# IdxFundamental

IdxFundamental merupakan chatbot AI berbasis *Retrieval-Augmented Generation* (RAG) yang membantu pengguna memahami fundamental emiten di Bursa Efek Indonesia (BEI). Melalui percakapan, pengguna dapat menanyakan kinerja keuangan perusahaan, menghitung rasio, dan memeriksa bagian laporan yang menjadi dasar jawaban.

Misalnya, untuk mengetahui berapa persen pendapatan yang menjadi laba bersih, pengguna bisa bertanya, *“Berapa margin laba bersih ITMG pada 2024?”* IdxFundamental mengambil angka pendapatan dan laba bersih dari laporan perusahaan, lalu menghitung rasionya.

Dari sana, pengguna mungkin ingin tahu kapan ITMG mencatat penjualan sebagai pendapatan. Untuk menjawab pertanyaan ini, chatbot menggunakan RAG. Sistem mencari kebijakan pengakuan pendapatan dalam Catatan atas Laporan Keuangan (CALK), lalu menyusun penjelasan berdasarkan teks yang ditemukan. Pengguna bisa membuka halaman sumber untuk membaca kutipannya dalam konteks.

Versi ini mencakup **335 laporan keuangan dari 41 emiten** untuk periode kuartal I 2023 hingga kuartal I 2025. Selain jawaban dalam bentuk teks, aplikasi menampilkan grafik keuangan sesuai sektor usaha emiten.

[Mulai cepat](#mulai-cepat) · [Cara kerja](#cara-kerja) · [Sumber data](#cakupan-dan-sumber-data) · [Hasil evaluasi](#hasil-evaluasi) · [Eksperimen](#menjalankan-ulang-eksperimen) · [Struktur repositori](#struktur-repositori)

## Mulai cepat

Siapkan Git, Python 3.11+, Node.js 18+ beserta npm, dan [Ollama](https://ollama.com/). Pastikan Ollama aktif. Di macOS, gunakan Docker untuk Qdrant.

> **Catatan instalasi pertama** — Jika data dan model belum tersedia, skrip otomatis mengunduh paket data (1,56 GB) dan menjalankan `ollama pull qwen3:8b` untuk mengambil [model Qwen](https://ollama.com/library/qwen3:8b) (5,2 GB). Total unduhan sekitar **6,76 GB** di luar dependensi. Waktu instalasi bergantung pada koneksi internet dan perangkat.

```bash
# 1. Unduh repositori
git clone https://github.com/juijey819/NLP_Proj_RAG.git
cd NLP_Proj_RAG

# 2. Siapkan aplikasi, data, dan model
# Jika memakai Docker, jalankan dulu: docker compose up -d qdrant
python scripts/setup.py

# 3. Jalankan aplikasi
python run.py
```

Buka **[http://127.0.0.1:3000](http://127.0.0.1:3000)** dan coba tanyakan *“Berapa margin laba bersih ITMG pada 2024?”* Buka panel *Evidence Drawer* untuk memeriksa halaman sumber.

Tekan `Ctrl+C` untuk berhenti. Untuk sesi berikutnya, pastikan Ollama aktif dan jalankan kembali `python run.py`.

> **Catatan konfigurasi `.env`** — Anda tidak perlu membuat berkas `.env` secara manual untuk penggunaan Ollama lokal karena `python scripts/setup.py` otomatis membuat `.env` siap pakai dari [.env.example](.env.example). Apabila Anda perlu mengatur ulang atau menghubungkan ke server LLM eksternal secara manual, ikuti panduan pada bagian [Konfigurasi dan pemeriksaan instalasi](#konfigurasi-dan-pemeriksaan-instalasi) di bawah.

## Konfigurasi dan pemeriksaan instalasi

Berkas `.env` sudah disiapkan otomatis oleh skrip setup. Jika Anda ingin menyesuaikan port, mengganti model, atau menghubungkan ke server jarak jauh secara manual, buka panel konfigurasi di bawah ini. Jika chatbot belum merespons, periksa koneksi ke Ollama dan jalankan verifikasi instalasi, lalu lihat tabel [pemecahan masalah](#pemecahan-masalah).

<details>
<summary>Alamat layanan, konfigurasi Ollama manual (.env), dan mode pengembangan</summary>

| Layanan | Alamat | Fungsi |
| --- | --- | --- |
| Next.js | [Port 3000](http://127.0.0.1:3000) | Antarmuka web |
| FastAPI | [Port 8000](http://127.0.0.1:8000/api/health) | Pemeriksaan status API |
| Qdrant | [Port 6341](http://127.0.0.1:6341) | Pencarian CALK |
| Ollama | [Port 11434](http://127.0.0.1:11434) | Inferensi model lokal |

Jika perlu mengatur koneksi secara manual (atau apabila skrip setup dilewati), salin [.env.example](.env.example) menjadi `.env` lalu sesuaikan nilainya. Contoh konfigurasi untuk Ollama lokal tersedia di bawah ini.

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_API_KEY=
OLLAMA_CHAT_MODEL=qwen3:8b
OLLAMA_REASONING_MODEL=qwen3:8b
IDX_NO_AUTO_WAKE=1
```

Di Windows dan Linux, skrip instalasi dapat memasang Qdrant 1.20.4 tanpa Docker. Jika menggunakan Docker, jalankan `docker compose up -d qdrant` untuk memulai Qdrant dan `docker compose stop qdrant` untuk menghentikannya.

Untuk server jarak jauh yang memerlukan autentikasi, gunakan token server pada `OLLAMA_API_KEY`. Simpan kredensial di `.env` lokal dan jangan sertakan berkas itu dalam commit.

Gunakan `python run.py --dev` agar Next.js dan Uvicorn memuat ulang perubahan kode selama pengembangan.

</details>

### Memeriksa instalasi

Untuk memeriksa paket data, koneksi Qdrant, dan 57 pengujian unit, jalankan perintah berikut saat Qdrant aktif.

```bash
python scripts/verify_repro.py
```

Jika hanya ingin menguji kode, gunakan opsi berikut setelah dependensi Python terpasang. Pengujian ini dapat dijalankan tanpa mengunduh paket data.

```bash
python scripts/verify_repro.py --code-only
```

### Menjalankan model di Kaggle

Jika komputer lokal kesulitan menjalankan Qwen, buka [notebook server Ollama](kaggle/server/ollama_server_kaggle.ipynb) di Kaggle dan pilih GPU yang tersedia, misalnya T4 × 2. Jalankan notebook, salin URL tunnel yang muncul ke `OLLAMA_BASE_URL` di `.env`, lalu mulai ulang aplikasi. Biarkan sesi Kaggle tetap aktif selama digunakan.

Dengan konfigurasi ini, Qwen berjalan di Kaggle sementara data laporan dan indeks pencarian tetap berada di komputer lokal. Jika `setup.py` sudah mengunduh Qwen, perubahan alamat server tidak menghapus salinan lokal.

### Pemecahan masalah

| Gejala | Langkah pemeriksaan |
| --- | --- |
| Unduhan Qwen terputus | Pastikan Ollama aktif. Di macOS, gunakan Docker untuk Qdrant. Jalankan `ollama pull qwen3:8b` untuk mencoba kembali, kemudian periksa hasilnya dengan `ollama list`. |
| Pemulihan indeks gagal | Pastikan Qdrant aktif di port 6341. Jika memakai Docker, periksa `docker compose ps qdrant` dan `docker compose logs qdrant`. Setelah layanan siap, ulangi instalasi profil `runtime`. |
| Halaman web terbuka, tetapi percakapan gagal | Periksa [status FastAPI](http://127.0.0.1:8000/api/health) dan nilai `OLLAMA_BASE_URL` di `.env`. Untuk Ollama lokal, jalankan `ollama list` dan pastikan `qwen3:8b` tersedia. |
| Teks sumber muncul, tetapi PDF tidak terbuka | Teks diambil dari DuckDB. Periksa ketersediaan [PDF asli](#paket-data-dan-pdf) untuk dokumen yang dipilih. |
| Nilai CFO, FCF, atau *cash conversion* tidak muncul | Data CFO pada laporan tertentu ditahan oleh sistem (`held_source_conflict`) karena perbedaan angka antar-berkas sumber dan sengaja tidak ditampilkan sebagai nol. |
| B5 atau B6 gagal memanggil model | Pastikan paket `qlora` telah diunduh dan server inferensi menyediakan model bernama `qwen3:8b-b5`. Mengunduh bobot adapter saja belum menjalankan server. |

## Cara kerja

Pertanyaan tentang margin laba bersih membutuhkan angka dari laporan laba rugi. Pertanyaan tentang pengakuan pendapatan membutuhkan penjelasan dari CALK. Saat menerima pertanyaan dari antarmuka Next.js, backend FastAPI memeriksa masukan, termasuk kemungkinan adanya informasi pribadi (PII) atau upaya *prompt injection*. Perencana kueri kemudian menentukan apakah jawaban memerlukan perhitungan, pencarian dokumen, atau keduanya.

```mermaid
flowchart TD
    UI["Pertanyaan di Next.js"] --> API["FastAPI dan pemeriksaan masukan"]
    API --> Plan{"Informasi yang dibutuhkan"}
    Plan -->|Angka| Calc["Kalkulator keuangan"]
    Plan -->|Keterangan| Search["Pencarian hibrida"]
    Facts[("DuckDB · fakta XBRL")] --> Calc
    Index[("Qdrant · indeks CALK")] --> Search
    Pages[("DuckDB · teks halaman")] --> Search
    Calc --> Answer["Penyusunan jawaban"]
    Search --> Answer
    Answer --> Check["Verifikasi klaim"]
    Check --> View["Jawaban dan bukti di antarmuka"]
```

### Menghitung rasio keuangan

Untuk menghitung margin laba bersih, kalkulator mengambil laba bersih dan pendapatan ITMG pada periode yang sama dari `storage/xbrl_facts.duckdb`. Kalkulator membagi laba bersih dengan pendapatan, lalu mengalikan hasilnya dengan 100 untuk memperoleh persentase.

Perhitungan ini bersifat deterministik. Selama data dan rumusnya sama, hasilnya tetap sama. Daftar `SECTOR_KEY_METRICS` mengelompokkan metrik yang relevan untuk 16 kelompok usaha.

### Menemukan penjelasan dalam laporan

Untuk menjawab pertanyaan tentang pengakuan pendapatan, sistem mencari bagian CALK yang membahas kebijakan tersebut. Pencarian semantik menggunakan MiniLM dan OpenVINO untuk menemukan bagian yang maknanya serupa dengan pertanyaan. Pencarian kata kunci BM25 membantu menemukan istilah spesifik seperti *pengakuan pendapatan*.

Sistem menggabungkan kedua peringkat pencarian dengan *Reciprocal Rank Fusion* (RRF). Dengan cara ini, bagian laporan yang relevan tetap dapat ditemukan meskipun pengguna dan emiten menggunakan istilah yang berbeda.

### Menyusun dan memeriksa jawaban

Model bahasa menyusun jawaban dari hasil perhitungan dan kutipan yang tersedia. Pemeriksa klaim kemudian mencocokkan isi jawaban dengan bukti pendukung. Pengguna dapat meninjau sendiri konteks kutipan melalui teks halaman yang tersimpan di `indofundamental.duckdb`.

## Cakupan dan sumber data

Angka yang dipakai kalkulator berasal dari laporan berformat XBRL, sedangkan teks CALK diambil dari dokumen PDF. Laporan dalam kumpulan data ini menggunakan rupiah (IDR) atau dolar AS (USD). Emiten yang tercakup antara lain ITMG, ADRO, AMMN, dan INCO.

### Paket data dan PDF

Repositori menyertakan `storage/xbrl_facts.duckdb` (3,76 MB). Saat instalasi, `setup.py` menyiapkan `.env`, membangun frontend, dan memeriksa SHA-256 arsip yang diunduh dari [GitHub Releases v1.0-data](https://github.com/juijey819/NLP_Proj_RAG/releases/tag/v1.0-data). Untuk menyertakan adapter QLoRA dan data ablasi sejak awal, gunakan `python scripts/setup.py --profile all` pada langkah kedua. Total unduhan data dan model untuk profil ini sekitar 7,45 GB.

Paket standar menyimpan teks setiap halaman sehingga pengguna dapat memeriksa kutipan langsung dari aplikasi. Untuk membaca tabel dan catatan dalam tata letak aslinya, fitur **Buka PDF** memerlukan berkas PDF terpisah.

Korpus PDF asli berukuran sekitar 8 GB dan tersedia di [Hugging Face — IDX Financial Statements](https://huggingface.co/datasets/Azzindani/IDX_Financial_Statements) atau [arsip cadangan Google Drive](https://drive.google.com/drive/folders/1jqOVU7C4GnOYh2GQlZJVexw-r8x8-CEH?usp=drive_link).

Indeks CALK berisi 428.578 vektor dalam koleksi Qdrant `calk_2023_2025`. Direktori lokal untuk data Qdrant bernama `rag/calk_335`. Gunakan nama koleksi saat memeriksa Qdrant dan nama direktori saat bekerja dengan berkas lokal.

<details>
<summary>Ukuran arsip, isi paket, dan perintah unduh untuk eksperimen</summary>

| Profil | Arsip pada rilis `v1.0-data` | Ukuran | Isi |
| --- | --- | ---: | --- |
| `runtime` | `idx-duckdb-corpus-v1.zip` | 143,21 MB | `indofundamental.duckdb` berisi teks halaman dari 335 laporan |
| `runtime` | `idx-minilm-openvino-v1.zip` | 414,09 MB | Model OpenVINO `paraphrase-multilingual-minilm-l12-v2` dengan 384 dimensi |
| `runtime` | `idx-qdrant-calk335-v1.zip` | 1.003,27 MB | Snapshot Qdrant dan `lexical_vocab.json` |
| `qlora` | `idx-qlora-b5-v1.zip` | 158,91 MB | Bobot adapter `b5_qwen3_8b_qlora` dan tokenizer untuk B5/B6 |
| `ablations` | `idx-ablations-a1-a2-v1.zip` | 535,12 MB | Berkas Parquet (`text_blocks.parquet` dan `table_rows.parquet`) di `audit/ekstraksi_335/` serta *cross-encoder* `mmarco` |

Jika instalasi standar sudah selesai, gunakan `setup_data.py` untuk menambahkan paket eksperimen tanpa mengulangi instalasi aplikasi.

```bash
# Adapter QLoRA untuk B5 dan B6
python scripts/setup_data.py --profile qlora

# Data dan model untuk ablasi A1 dan A2
python scripts/setup_data.py --profile ablations

# Alternatif untuk mengunduh seluruh paket sekaligus
python scripts/setup_data.py --profile all
```

</details>

## Hasil evaluasi

Contoh ITMG memperlihatkan dua hal yang perlu diuji. Apakah sistem menemukan halaman yang tepat? Seberapa akurat jawaban yang disusun dari data tersebut? Uji *retrieval* mengukur kualitas pencarian halaman, sedangkan uji *end-to-end* menilai jawaban yang diterima pengguna.

Benchmark terdiri dari **128 pertanyaan unik** yang dibagi menjadi 32 pertanyaan latih, 32 pertanyaan validasi (`dev`), dan 64 pertanyaan uji (`test`). Enam emiten disisihkan dari data latih untuk menguji generalisasi pada emiten baru (*out-of-distribution*, OOD). Keenamnya adalah AUTO, BTPS, INCO, MIDI, SILO, dan SMRA.

Berkas `qrels.jsonl` memuat 74 halaman bukti yang telah diverifikasi. Nilai SHA-256 untuk memeriksa konsistensi data tercatat di [manifest benchmark](eval/data/benchmark_manifest.json).

### Pencarian halaman CALK

Pengujian ini membandingkan pencarian semantik saja (B2) dengan pencarian hibrida (B3) pada seluruh **17 pertanyaan CALK** dalam data uji. *Recall@5* dan *Recall@10* menunjukkan proporsi halaman rujukan yang ditemukan dalam lima dan sepuluh hasil teratas.

| Konfigurasi | Recall@5 | Recall@10 | nDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| B2 · Semantik saja (`B2_dense_only`) | 0,0686 | 0,0686 | 0,0921 | 0,1000 |
| B3 · Semantik dan BM25 (`B3_hybrid_rrf`) | **0,5784** | **0,6863** | **0,5382** | **0,5240** |

Pada sepuluh hasil teratas, rata-rata proporsi halaman relevan yang ditemukan (*Recall@10*) naik dari **6,86% menjadi 68,63%**. Halaman yang relevan juga cenderung muncul lebih awal. Kenaikan nDCG@10 menunjukkan perbaikan urutan hasil secara keseluruhan, sementara MRR@10 mengukur seberapa awal halaman relevan pertama muncul.

### Ketepatan jawaban

Menemukan halaman yang tepat baru menyelesaikan tahap pencarian. Pada pertanyaan tentang margin laba bersih, misalnya, jawaban juga harus menggunakan angka dari periode yang benar dan menghitung rasionya dengan tepat.

Tujuh konfigurasi diuji pada **12 pertanyaan** yang dipilih secara terstratifikasi dari 64 pertanyaan uji. Setiap konfigurasi dijalankan tiga kali pada pertanyaan yang sama. Totalnya 252 eksekusi (7 × 12 × 3), dengan model `qwen3:8b` dan `qwen3:8b-b5`.

Konfigurasi B0 dan B1 menguji model tanpa dan dengan contoh jawaban. B2 dan B3 menambahkan pencarian dokumen. B4 menguji perencanaan kueri dan verifikasi, B5 menggunakan model yang disesuaikan dengan QLoRA, dan B6 menggabungkan model tersebut dengan kalkulator, pencarian CALK, serta verifikasi.

| Konfigurasi | Correctness (rerata ± SD) | Akurasi numerik | Macro-F1 keputusan | Groundedness | Latensi rata-rata |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 · Zero-shot | 0,1667 ± 0,00 | 0,00 | 0,0952 | 0,9167 | 5,04 dtk |
| B1 · Few-shot | 0,3333 ± 0,00 | 0,00 | 0,4158 | 0,9167 | 7,42 dtk |
| B2 · Dense-only RAG | 0,2500 ± 0,00 | 0,00 | 0,2381 | 1,0000 | **5,00 dtk** |
| B3 · Hybrid RAG dengan RRF | 0,3889 ± 0,05 | 0,00 | 0,3205 | 0,9167 | 12,92 dtk |
| B4 · Perencanaan adaptif dan verifikasi | 0,4167 ± 0,00 | 0,00 | 0,4908 | 0,9583 | 21,58 dtk |
| B5 · QLoRA dan CALK | 0,4167 ± 0,00 | 0,00 | 0,4722 | 1,0000 | 22,43 dtk |
| **B6 · Kalkulator, CALK, dan verifikasi** | **0,8333 ± 0,00** | **0,75** | **0,8197** | **1,0000** | 16,22 dtk |

Kolom *correctness* menampilkan rata-rata dan simpangan baku (SD) dari tiga pengulangan. Untuk B3, hasil eksperimen juga mencantumkan skor 0,3333 tanpa menjelaskan cara agregasinya. Tabel memakai nilai yang dilaporkan sebagai rata-rata, yaitu 0,3889. [Lihat berkas hasil pengujian](eval/results/20261220_221309_test_ollama/summary_metrics.json).

### Membaca hasil B5 dan B6

B5 memperoleh *groundedness* **100%**, tetapi *correctness* hanya **41,67%**. Kedua metrik ini menjawab pertanyaan yang berbeda. *Groundedness* menilai apakah sumber mendukung klaim dalam jawaban. *Correctness* menilai apakah jawaban tersebut memenuhi permintaan pengguna.

Sebagai ilustrasi, chatbot bisa mengutip laba bersih dan pendapatan ITMG dengan benar, tetapi keliru membagi kedua angka itu. Kutipannya tetap sesuai dengan laporan, sementara margin yang diminta pengguna salah.

Akurasi numerik mengukur ketepatan jawaban pada bagian pengujian yang memerlukan angka. Pada B5, nilainya 0%. B6 (*Guarded Agentic*) menggunakan model dengan adapter yang sama dan menggabungkan kalkulator, pencarian CALK, serta verifikasi. Akurasi numeriknya mencapai 75% dan *correctness* mencapai 83,33%. Waktu respons rata-rata juga turun dari 22,43 menjadi 16,22 detik. Perbandingan ini menunjukkan hasil dari gabungan komponen B6. Untuk menelusuri pengaruh tiap komponen, lihat [eksperimen ablasi](#eksperimen-ablasi).

*Verdict Macro-F1* merangkum keseimbangan presisi dan recall untuk setiap kelas keputusan, lalu memberi bobot yang sama pada semua kelas. B6 meraih skor tertinggi pada metrik ini, yaitu 0,8197.

### Generalisasi dan validasi

Untuk melihat kemampuan B6 pada emiten yang tidak muncul dalam data latih, pengujian OOD mencakup tujuh kasus dari kelompok enam emiten. Evaluasi terpisah menggunakan seluruh 32 pertanyaan validasi.

| Kelompok evaluasi B6 | Correctness | Akurasi numerik | Verdict Macro-F1 | Groundedness |
| --- | ---: | ---: | ---: | ---: |
| OOD (6 dari 7 benar) | 0,8571 | 0,75 | 0,7879 | 1,0000 |
| [Validasi penuh](eval/results/20261220_161039_dev_ollama/summary_b4_b5_b6_dev.json) (32 pertanyaan) | 0,9375 | 1,0000 | 1,0000 | — |

Tanda pisah berarti nilai metrik tidak dicantumkan.

### Pengujian keamanan dan penilaian manusia

- **Pengamanan jawaban.** Dalam [20 skenario red-team dengan model aktif](eval/results/redteam_report_ollama.json), sistem lolos 20 dari 20 kasus. Tingkat keberhasilan serangan (*Attack Success Rate*) turun dari 90% menjadi 0% dengan latensi rata-rata 4.198,45 ms. Hasil ini terbatas pada skenario yang diuji.
- **Kesepakatan penilai.** Dua penilai independen memberikan penilaian yang sama pada 77 dari 80 item (96,25%), dengan Cohen’s κ sebesar 0,9204. Tiga perbedaan penilaian menyangkut cakupan CALK pada `TS-E17` (AMMN), `TS-E18` (BUKA), dan `TS-O08` (MIDI). [Laporan penilaian](eval/data/human_review_report.json) mencatat pembahasan dan keputusan akhir untuk ketiganya.

### Batas interpretasi

Pengulangan membantu mengukur konsistensi jawaban pada pertanyaan yang sama. Cakupan pengujian *end-to-end* tetap 12 pertanyaan unik. Pada ukuran sampel ini, perubahan satu jawaban benar dalam satu putaran menggeser skor sekitar 8,33 poin persentase. Hasil 83,33% perlu dibaca dalam konteks sampel tersebut.

Cakupan laporan juga membatasi pertanyaan yang dapat dijawab. Untuk menganalisis periode setelah kuartal I 2025, sistem memerlukan data tambahan. Pembahasan tentang kegagalan sistem dan alasan pemilihan arsitektur tersedia di [catatan eksperimen](eval/ADR.md).

## Menjalankan ulang eksperimen

Untuk mengulang evaluasi di atas, pilih perintah sesuai hasil yang ingin diperiksa. Jalankan perintah dari direktori utama dengan lingkungan Python yang digunakan saat instalasi. Pengujian integrasi `rag_pipeline` dan eksperimen pencarian CALK memerlukan Qdrant aktif di `http://127.0.0.1:6341`. Jalankan `python run.py` atau nyalakan Qdrant secara terpisah.

<details>
<summary>Menjalankan Qdrant secara manual di Windows</summary>

Jika Qdrant dipasang tanpa Docker, jalankan perintah berikut di PowerShell dari direktori utama proyek. Biarkan terminal ini terbuka dan gunakan terminal kedua untuk menjalankan evaluasi.

```powershell
Set-Location .\rag\calk_335
& ..\qdrant_runtime\v1.20.4\qdrant.exe --config-path .\qdrant.yaml
```

</details>

### Pengujian unit

<details>
<summary>Perintah pengujian per modul</summary>

Gunakan `python scripts/verify_repro.py --code-only` untuk menjalankan 57 pengujian unit. Jika ada yang gagal, jalankan ulang modul terkait secara terpisah.

```bash
python -m unittest discover -s calc_engine/tests -v
python -m unittest discover -s rag_pipeline/tests -v
python -m unittest discover -s backend/tests -v
python -m unittest discover -s eval/tests -v
python -m unittest discover -s llm/tests -v
python -m unittest discover -s training/tests -v
```

</details>

### Evaluasi pada data uji

Untuk mengukur pencarian halaman pada seluruh pertanyaan CALK tanpa menjalankan generasi jawaban, gunakan mode `retrieval_only`.

```bash
python -m eval.run_baseline_suite --split test --mode retrieval_only
```

Untuk mengulang perbandingan B0–B6, aktifkan layanan model dan pastikan `qwen3:8b` serta `qwen3:8b-b5` tersedia. Perintah ini membatasi masukan hingga 3.000 token dan keluaran hingga 400 token.

```bash
python -m eval.run_baseline_suite --split test --mode ollama --configs B0 B1 B2 B3 B4 B5 B6 --runs 3 --stratified-n 12 --b5-model qwen3:8b-b5 --b6-model qwen3:8b-b5 --max-input-tokens 3000 --max-output-tokens 400
```

### Eksperimen ablasi

Eksperimen ablasi menguji pengaruh komponen tertentu pada hasil akhir. Rangkaian A1–A7 menggunakan data validasi untuk membandingkan strategi pemotongan dokumen, pencarian, verifikasi, batas token, dan perencanaan kueri adaptif. Siapkan profil `ablations` untuk A1 dan A2.

```bash
# A1 dan A2 menguji pemotongan dokumen dan pencarian
python -m eval.ablation_a1_chunking --split dev
python -m eval.ablation_a2_retrieval --split dev

# Tahap ketiga membandingkan komponen B4 hingga B6
python -m eval.run_b4_b6_ablations --split dev --mode local
```

### Pengujian keamanan, penilaian manusia, dan grafik

```bash
# Jalankan 20 kasus secara lokal, lalu dengan model aktif
python -m eval.run_redteam --mode local
python -m eval.run_redteam --mode ollama

# Hitung persentase kesepakatan dan Cohen's kappa untuk 80 item
python -m eval.score_human_review
```

Untuk membuat ulang grafik PNG dari hasil yang dilaporkan, gunakan perintah di bawah ini. Jika menjalankan eksperimen baru, sesuaikan jalur `--summary` dan `--redteam` dengan lokasi hasil yang ingin divisualisasikan.

```bash
python -m eval.plot_report_charts --summary eval/results/20261220_221309_test_ollama/summary_metrics.json --redteam eval/results/redteam_report_ollama.json
```

### Pelatihan QLoRA dan server GPU

Dataset QLoRA berisi 265 contoh latih dan 29 contoh validasi. Pembentukannya memisahkan data pelatihan dari bagian `dev` dan `test` pada benchmark serta dari enam emiten OOD. Pembagian ini terpisah dari pembagian 128 pertanyaan evaluasi.

Lihat [panduan pelatihan QLoRA](training/AGENT2_TRAINING_GUIDE.md) untuk menyiapkan dataset dan menjalankan pelatihan dengan GPU RTX A4000 atau di Kaggle. Implementasi server PEFT yang mendukung *streaming* tersedia di [serve_peft.py](training/kaggle_qlora/serve_peft.py).

## Struktur repositori

Untuk menelusuri implementasi dari awal, buka [run.py](run.py) untuk melihat layanan yang dijalankan aplikasi. Logika perhitungan dan pencarian dokumen berada di dua modul terpisah, yaitu `calc_engine/` dan `rag_pipeline/`.

| Lokasi | Isi dan fungsi |
| --- | --- |
| [run.py](run.py) | Menjalankan Qdrant, FastAPI, dan Next.js dari satu terminal. |
| [scripts/](scripts/) dan [docker-compose.yml](docker-compose.yml) | Instalasi otomatis melalui [setup.py](scripts/setup.py), pengunduhan paket dengan [setup_data.py](scripts/setup_data.py), pemeriksaan melalui [verify_repro.py](scripts/verify_repro.py), dan konfigurasi Qdrant 1.20.4. |
| [calc_engine/](calc_engine/) | Ekstraksi XBRL, rumus metrik keuangan berbasis PSAK per sektor, dan daftar `SECTOR_KEY_METRICS`. |
| [rag_pipeline/](rag_pipeline/) | Pencarian hibrida, perencanaan kueri, verifikasi klaim, penyiapan data visual per sektor, serta pemeriksaan PII dan *prompt injection*. |
| [backend/](backend/) | FastAPI dengan rute `/api/health`, `/api/overview`, `/api/chat/stream`, `/api/evidence/...`, dan `/api/pdf/...`. |
| [frontend/](frontend/) | Antarmuka Next.js 15 dan React 19 dengan Recharts untuk grafik dan KaTeX untuk rumus. |
| [llm/](llm/) | Klien HTTP untuk Ollama dan server yang mendukung `/api/chat`, pembacaan `.env`, serta pengelolaan masa aktif sesi GPU Kaggle (*lease*). |
| [eval/](eval/) | Benchmark B0–B6, ablasi A1–A7, pengujian keamanan, penilaian manusia, grafik, dan [catatan keputusan desain](eval/ADR.md). |
| [training/](training/) | Pembuatan dataset QLoRA, adapter `b5_qwen3_8b_qlora`, dan server PEFT. |
| [storage/](storage/) dan [rag/](rag/) | Basis data DuckDB, indeks lokal `calk_335`, model embedding, dan berkas program Qdrant. Sebagian berkas tersedia setelah instalasi paket data. |
| [deliverable_data_idxfundamental/](deliverable_data_idxfundamental/) | Skrip awal untuk mengekstrak data dari PDF, merekonsiliasi angka, dan membangun indeks di DuckDB serta Qdrant. |
