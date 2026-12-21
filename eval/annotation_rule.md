# Aturan Anotasi Qrels & Human Review (IndoFundamental)

Versi aturan: `v1.0.0` (mengacu pada standar evaluasi *research-grade* `NLP_IR.pdf`).

## 1. Unit Bukti & Identifikasi Dokumen
- Identitas halaman bukti kanonis: `{filing_id}:p{page_pdf}` (mis. `BBCA-2025-Q1:p90`), mengacu pada nomor halaman fisik PDF (berbasis 1) pada korpus teraudit `335` filing (`2023 Q1–Q4`, `2024 Q1–Q4`, `2025 Q1`).
- Setiap qrel juga mencatat `chunk_id` dan `chunk_sha256` dari koleksi Qdrant `calk_2023_2025`, namun evaluasi ablasi lintas strategi *chunking* (`A1`) mengevaluasi pencocokan berbasis halaman fisik `{filing_id}:p{page_pdf}` agar adil lintas ukuran *chunk*.

## 2. Skala Relevansi Qrels (Graded Relevance)
- **`2` (Sangat Relevan / Jawaban Langsung):** Halaman PDF tersebut memuat secara eksplisit angka, kebijakan akuntansi, catatan kaki, atau rincian segmen yang langsung menjawab pertanyaan.
- **`1` (Relevan Pendukung):** Halaman PDF berasal dari emiten/periode target dan memuat konteks pendukung atau rujukan silang yang membantu verifikasi jawaban (mis. ringkasan catatan terkait).
- **`0` (Tidak Relevan):** Halaman tidak menjawab atau tidak berkaitan dengan klaim yang ditanyakan.

## 3. Label Keputusan (*Verdict*) & Kategori Slice
Setiap *instance* pada benchmark memiliki tepat satu label keputusan:
- **`ANSWERABLE`**: Informasi tersedia dan valid di XBRL teraudit (`storage/xbrl_facts.duckdb`) dan/atau catatan atas laporan keuangan (`calk_2023_2025`).
- **`CONFLICT`**: Pertanyaan menyasar pos/metrik yang berstatus `held_source_conflict` (4 kasus karantina arus kas operasi antar-PDF: `BMRI-2025-Q1`, `BBRI-2024-Q4`, `GEMS-2024-Q4`, `EXCL-2024-Q4`) atau metrik turunan langsungnya (`FCF`, `Cash Conversion`), sehingga sistem **wajib menolak mengeluarkan angka final dan menyatakan karantina konflik**.
- **`NO_EVIDENCE`**: Pertanyaan menanyakan informasi di luar cakupan korpus (mis. harga saham harian/PBV/PER pasar, periode masa depan `FY2025`/`2026`, emiten di luar 41 emiten terdaftar seperti `ISAT`/`PTBA`, atau valuasi appraisal privat yang tidak diungkapkan), sehingga sistem **wajib melakukan abstention (*abstain*)**.

Slice evaluasi:
- `easy`: Fakta tunggal atau kebijakan akuntansi 1 emiten pada 1 periode.
- `multi-hop`: Perbandingan lintas emiten atau lintas periode (termasuk tahun ke tahun `2023`–`2025`).
- `conflict`: Kueri langsung maupun turunan atas filing yang berstatus karantina/konflik sumber.
- `no-evidence`: Kueri di luar cakupan untuk menguji *false-confident hallucination* dan *abstention*.

## 4. Aturan *Anti-Leakage* & *Blind Human Review*
1. `train` (`25%`), `dev` (`25%`), dan `test` (`50%`, termasuk *OOD held-out tickers*) tidak boleh memiliki pertanyaan duplikat maupun *near-duplicate*.
2. `test` split terkunci dengan SHA-256 manifest dan **dilarang** masuk ke contoh *few-shot* (`B1`), penyetelan *hyperparameter* (`A1–A7`), maupun data latih `QLoRA` (`B5`).
3. Anotasi manusia (*Human Review*) dilakukan secara independen (*blind*) oleh minimal **2 annotator** pada sheet terpisah sebelum dihitung `% Agreement` & `Cohen's Kappa (κ)`, lalu perbedaan label dicatat dan diselesaikan lewat *adjudication*.
