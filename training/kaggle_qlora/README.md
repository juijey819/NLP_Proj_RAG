# Training Kaggle B5

Kernel privat `ahnafsega/indofundamental-qwen3-8b-qlora-b5`. Notebook memuat dua snapshot JSONL yang disetujui dalam bentuk terkompresi. Simpan notebook tetap privat. Berkas sumbernya adalah `train_b5.py`, `serve_peft.py`, dan `build_notebook.py`.

## Data dan jadwal

- 265 contoh latih dan 29 contoh validasi internal. SHA-256 kedua input diperiksa saat notebook dibangun dan saat training dimulai.
- Preflight lokal memakai tokenizer Qwen3 yang dipin pada revisi checkpoint dasar. Sebanyak 38 contoh latih dan 4 contoh validasi mempunyai panjang di atas 4.096 token. Preprocessing mempertahankan format JSON untuk bukti, instruksi, pertanyaan, dan seluruh jawaban target. Metadata, duplikasi histori, daftar metrik, atau panjang kutipan dikurangi sesuai kebutuhan. Daftar perubahan dicatat di `training_logs.json`.
- NF4 dengan double quantization, komputasi FP16, LoRA rank 16 dan alpha 32. Notebook meminta T4×2 dan mengekspos GPU 0 ke proses training untuk menjaga batch efektif 8.
- Loss hanya mengenai token jawaban asisten dan token penutupnya. Model menghitung logit hanya di posisi yang memprediksi token jawaban, sehingga panjang prompt 4.096 tidak mengharuskan tensor logit sebesar seluruh vocab dikali panjang prompt.
- Baseline eval loss dicatat pada step 0. Evaluasi dan checkpoint berkala tiap 15 update. Checkpoint yang dipilih adalah checkpoint dengan eval loss terendah di validasi, sesuai aturan Trainer. Smoke test memakai 10 contoh dari validasi yang sama dan menyimpan masing-masing hasil pemeriksaan.

## Operasional

```powershell
python -B training/kaggle_qlora/build_notebook.py
python -B training/kaggle_qlora/kaggle_b5.py status
python -B training/kaggle_qlora/kaggle_b5.py submit
python -B training/kaggle_qlora/kaggle_b5.py download
```

Perintah submit memeriksa status runtime inference dan reservasi GPU saat itu. Jika ditemukan aktivitas, koordinasikan dulu dengan pemilik sesi. Gunakan `--retry` hanya setelah kegagalan atau pembatalan versi training yang sudah ada.

Hasil Kaggle ditulis ke `/kaggle/working/b5_qwen3_8b_qlora/` kemudian ditarik ke `training/artifacts/b5_qwen3_8b_qlora/`. Paket keluaran memuat adapter PEFT, tokenizer, kurva loss, log durasi dan VRAM, hasil validasi, dan script serving. Loss validasi dan smoke check mengukur perilaku pada data internal.

## Export endpoint PEFT

Paket export menyediakan antarmuka Ollama kompatibel untuk `GET /api/version`, `GET /api/tags`, dan `POST /api/chat` mode teks dengan `think=false`. Mode streaming mengirim satu event NDJSON final. Gunakan lingkungan GPU dengan PyTorch CUDA dan dependensi `requirements.txt`. Endpoint berjalan di loopback secara default. Untuk akses melalui tunnel, atur `B5_API_KEY` dan gunakan token tersebut pada client.

```powershell
python training/artifacts/b5_qwen3_8b_qlora/serve_peft.py --port 11434
```

Gunakan model `qwen3:8b-b5` untuk adapter aktif dan `qwen3:8b` untuk checkpoint yang sama dengan adapter dinonaktifkan. Untuk A4, kedua varian memakai runtime PEFT yang sama agar presisi NF4/FP16, tokenizer, prompt, bukti retrieval, dan budget inferensi dapat disamakan. Simpan hasil perbandingan resmi sebagai evaluasi terpisah.

