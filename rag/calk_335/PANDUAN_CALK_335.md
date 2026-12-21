# Indeks CALK 335 filing

Koleksi `calk_2023_2025` memakai Qdrant Server lokal di `http://127.0.0.1:6341`. Data tersimpan di folder `qdrant`. Pencarian menggabungkan cosine dari vektor MiniLM multilingual dan BM25 melalui Reciprocal Rank Fusion. [Dokumentasi Qdrant](https://qdrant.tech/course/essentials/day-3/hybrid-search/)

Setiap chunk berada di satu halaman fisik PDF. Python memeriksa SHA-256 dokumen, membuka halaman, dan merakit ulang chunk dari teks dan koordinat blok. Setelah pengisian, payload Qdrant dicocokkan dengan bukti tersebut. `pdf_uri` bisa dibuka dari peramban lokal menggunakan nomor halaman fisik PDF.

| Periode | Filing | Chunk dengan bukti sumber |
| --- | ---: | ---: |
| 2023 Q1–Q4 | 154 | 190.659 |
| 2024 Q1–Q4 | 142 | 191.395 |
| 2025 Q1 | 39 | 46.524 |

Batas CALK ditentukan dari judul, informasi audit, dan bagian pengungkapan pada formulir elektronik. Ada 76 halaman dalam batas catatan yang ditandai tanpa teks native yang memadai. Pemeriksaan tambahan membuang 2.265 potongan dari lampiran pada 31 filing. Statistik BM25 dibentuk sebelum penyaringan lampiran terakhir. [Cakupan tiap filing](cakupan_filing.csv) · [Bukti judul lampiran](lampiran_dikecualikan.json)

## Hasil verifikasi

Qdrant menyimpan 428.578 chunk dari seluruh 335 filing dan semua payload cocok dengan bukti sumber. Pemeriksaan lanjutan membuka 81 tautan dari pengujian. Sampel BBCA dan KLBF menghasilkan 9 dari 10 pertanyaan awal serta 2 dari 3 pertanyaan tambahan yang menemukan bukti di lima hasil teratas. Kueri historis juga membuka halaman asli AMRT Q4 2023 dan GEMS Q4 2024. Enam kueri angka cocok dengan DuckDB dan empat arus kas tetap ditahan. [Hasil retrieval dan tautan PDF](UJI_RETRIEVAL_DAN_SITASI.html) · [Hasil uji DuckDB](uji_kalkulasi_duckdb.json)

## Menjalankan pencarian

Jalankan dari `C:\Users\Ahaf\Documents\ChatGPT\NLP Proj`. Gunakan emiten dan periode untuk memilih filing.

```powershell
$database = 'C:\Users\Ahaf\Downloads\NLP RAG Proj\indofundamental.duckdb'
$model = 'C:\Users\Ahaf\Downloads\NLP RAG Proj\rag\models\paraphrase-multilingual-minilm-l12-v2-e8f8c21'
$index = 'C:\Users\Ahaf\Downloads\NLP RAG Proj\rag\calk_335'
python -X utf8 -B .\index_calk_335.py --database $database --model $model --out $index --ticker AMRT --period 2023-Q4 --question 'Bagaimana kebijakan pengukuran persediaan?'
```

Gunakan `metric` untuk mengambil fakta terverifikasi dari DuckDB. Empat arus kas yang dikarantina mengembalikan `held` dan nilai `null`.

```powershell
python -X utf8 -B .\pilot_qdrant_calk.py --database $database metric --ticker AMRT --period 2023-Q4 --metric cfo
python -X utf8 -B .\pilot_qdrant_calk.py --database $database metric --ticker GEMS --period 2024-Q4 --metric cfo
```

## Menyalakan kembali server dan melanjutkan indeks

Gunakan konfigurasi `qdrant.yaml` pada folder indeks jika server berhenti. SQLite menyimpan checkpoint filing, vektor, dan ID yang sudah masuk ke Qdrant. Setelah server berjalan, jalankan perintah terakhir untuk melanjutkan indeks yang terputus ketika proses sebelumnya sudah berhenti.

```powershell
$exe = Get-ChildItem -LiteralPath 'C:\Users\Ahaf\Downloads\NLP RAG Proj\rag\qdrant_runtime\v1.20.4' -Filter qdrant.exe -Recurse | Select-Object -First 1
Start-Process -FilePath $exe.FullName -ArgumentList '--config-path','qdrant.yaml' -WorkingDirectory $index -WindowStyle Hidden
python -X utf8 -B .\index_calk_335.py --database $database --model $model --out $index --engine GPU
```
