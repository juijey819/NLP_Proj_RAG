# Hasil anotasi AI IndoFundamental

Penilaian AI mencakup 80 pertanyaan pada paket anotasi. Gunakan hasil ini sebagai pemeriksaan tambahan. Dua penilai manusia tetap mengisi lembar masing-masing secara independen. Persentase persetujuan dan Cohen’s κ memerlukan penilaian manusia.

| Split | ANSWERABLE | CONFLICT | NO_EVIDENCE | Total |
| --- | ---: | ---: | ---: | ---: |
| dev | 16 | 0 | 0 | 16 |
| test | 41 | 10 | 13 | 64 |
| Total | 57 | 10 | 13 | 80 |

## Bukti dan keputusan

- Identitas `filing_id:pN` mengacu pada halaman fisik PDF. Kolom `ai_pdf_links` memberi URI lokal beserta nomor halaman. Pada konflik CFO, kolom itu memuat PDF utama dan versi elektronik.
- Angka kalkulasi diambil dari DuckDB melalui kalkulator proyek. `ai_numeric_values` memakai satuan mata uang penuh, persen atau kelipatan. `ai_calculation_detail` menyimpan pecahan sebelum konversi ke persen, komponen dan basis periode. Beberapa rasio memiliki definisi hitung sendiri, termasuk NIM proksi dan ROE interim.
- Angka dengan sumber terstruktur mencantumkan filing dan sumber XBRL atau XLSX. Halaman PDF dicantumkan bila bukti CALK atau angka yang bersesuaian tersedia. Untuk rasio turunan, halaman angka input dapat hanya mendukung sebagian perhitungan.
- Pertanyaan yang mewajibkan satu komponen yang tidak ditemukan diberi `NO_EVIDENCE` dengan status `partial_coverage` dan keterangan bagian yang tersedia. Pertanyaan ASII membatasi permintaan pada periode yang tersedia, sehingga jawaban 9M 2024 diberi `ANSWERABLE` dengan batas yang ditulis eksplisit.
- Beberapa pertanyaan menerima rincian agregat atau definisi bersyarat. Tinjau kolom `ai_review_flag` untuk pemisahan antara komoditas dan segmen AMMN, cakupan umur piutang BUKA, serta ruang lingkup beban sewa MIDI.

## Pemeriksaan

- CSV dapat dibaca ulang dengan 80 ID unik. 96 halaman bukti di 43 PDF sumber berhasil dibuka dan berisi teks. 47 berkas sumber terstruktur ditemukan. Seluruh hasil berstatus konflik menahan angka CFO.
- Cakupan bukti per baris terdiri dari 18 pertanyaan dengan bukti PDF saja, 16 PDF dan data terstruktur, 23 data terstruktur saja, 10 konflik, 3 cakupan sebagian, dan 10 di luar korpus. Hitungan kelompok ini mengacu pada jumlah pertanyaan.
- SHA-256 lembar buta, kueri benchmark, dan qrels cocok dengan manifest. Penilaian memakai pertanyaan dan bukti korpus. Data test tidak dipakai untuk menyetel sistem.

[Unduh CSV penilaian AI](ai_annotation_review.csv)
