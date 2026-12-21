# Setup Ollama di Kaggle GPU (2x Tesla T4) untuk IndoFundamental

Panduan dan notebook untuk menjalankan **Ollama** di GPU gratis Kaggle (**2x NVIDIA Tesla T4, total ~30 GiB VRAM**) serta menghubungkannya ke backend/DB lokal Anda.

## Stack Terkunci untuk Eksperimen Konsisten B0–B6

Sesuai ketentuan `NLP_IR.pdf` (base generator identik untuk `B0–B5`, `B5` memakai LoRA/QLoRA, dan `B6` dibandingkan terhadap induk `B4`/`B5` yang sama) serta `LAPORAN_AUDIT.md`, stack default yang dikunci adalah:

- **Base Generator (`B0–B6`):** **`qwen3:8b`** (`Qwen/Qwen3-8B`, 5,2 GB di Ollama, 40K konteks, mendukung `tools` + `thinking` on/off, QLoRA 4-bit aman di 1x T4 15 GiB lalu ekspor GGUF ke Ollama untuk `B5`/`B6`).
- **Embedding (`B2–B6`):** **`qwen3-embedding:0.6b`** (639 MB, 1024-d, 32K konteks) — start-up ~4,3s dan skor pemisahan paling tajam pada uji BBCA; muat bersamaan dengan `qwen3:8b` (`~10,5 GB` total dari 30 GiB VRAM).
  - *Alternatif embedding berkapasitas lebih besar:* `qwen3-embedding:4b` (2,5 GB, 32K konteks, 2560-d atau bisa dipangkas ke `dimensions=1024`).

---

## Hasil Benchmark Terukur di Kaggle (`GPU T4 x2`, `num_ctx=16384`, `OLLAMA_KV_CACHE_TYPE=q8_0`)

Diukur langsung pada kernel `ahnafsega/indofundamental-ollama-t4x2-benchmark` (3 halaman BBCA Q1 2025, tool calling, abstention Q2 2025, dan penalaran YoY dengan `think=True`, batas `num_predict=1536`):

| Model | Pull | VRAM 2x T4 (`100% GPU`) | BBCA 3/3 | Tool & Abstain | Think (`num_predict=1536`) | Warm tok/s |
| --- | ---: | --- | :---: | :---: | :---: | ---: |
| **`qwen3:8b`** *(terkunci B0–B6)* | 45,0s | 7.489 MiB (GPU 0) | 3/3 | Lulus | **Lulus** (2.022 chars) | 23–29 |
| `qwen3.5:9b` | 55,7s | 7.019 MiB (GPU 0) | 3/3 | Lulus | Habis di thinking (3.632 chars) | 23–25 |
| `qwen3:14b` | 70,1s | 12.398 MiB (split 2 GPU) | 3/3 | Lulus | **Lulus** (1.364 chars) | 22–25 |
| **`gemma4:26b`** *(MoE A4B, non-QLoRA)* | 167,9s | 21.028 MiB (split 2 GPU) | 3/3 | Lulus | **Lulus** (1.964 chars) | **70–82,5** |
| `qwen3.6:27b` | 143,3s | 19.252 MiB (split 2 GPU) | 3/3 | Lulus | Habis di thinking (3.939 chars) | 17–23 |
| `gemma4:31b` | 174,0s | 24.470 MiB (split 2 GPU) | 3/3 | Lulus | **Lulus** (1.315 chars) | 16–19 |
| `qwen3.6:35b` *(MoE A3B)* | 195,0s | 23.550 MiB (split 2 GPU) | 3/3 | Lulus | Habis di thinking (3.727 chars) | **66–75,6** |

| Embedding | Pull | Cold Load + Embed | Dimensi | Top-1 Benar | Cosine Sims |
| --- | ---: | ---: | ---: | :---: | --- |
| **`qwen3-embedding:0.6b`** *(default)* | 4,2s | **4,32s** | 1024 | Ya | `[0.4662, 0.8548, 0.7078, 0.2639]` |
| `qwen3-embedding:4b` | 13,6s | **5,07s** | 2560 | Ya | `[0.4920, 0.8211, 0.6986, 0.1293]` |
| `bge-m3:567m` | 8,2s | 68,46s *(warm: 16,87 ms)* | 1024 | Ya | `[0.4764, 0.6910, 0.5889, 0.2864]` |

---

## Cara Menjalankan Ollama Server di Kaggle

1. Buka [`ahnafsega/indofundamental-ollama-server-t4x2`](https://www.kaggle.com/code/ahnafsega/indofundamental-ollama-server-t4x2) (atau push [`server/ollama_server_kaggle.ipynb`](server/ollama_server_kaggle.ipynb)) di Kaggle dengan pengaturan:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `ON`
2. Default di Cell 1 sudah diset ke `CHAT_MODEL = "qwen3:8b"` dan `EMBED_MODEL = "qwen3-embedding:0.6b"`.
3. Klik **Run All** — sekitar **1–2 menit** Kaggle mengunduh Ollama + menarik kedua model langsung dari datacenter Kaggle, lalu mencetak URL `https://....trycloudflare.com` di Cell 4.
4. Salin `.env.example` menjadi `.env`, tempel `OLLAMA_BASE_URL`, lalu uji dari laptop:

```powershell
python -m llm.smoke_check
```

## Catatan Keamanan & Kuota Kaggle
- Endpoint `trycloudflare.com` bersifat publik *unlisted*. Jangan kirim PII atau dokumen non-publik lewat tunnel publik; untuk evaluasi batch penuh `B0–B6` atas 100+ query, jalankan langsung di dalam sesi notebook Kaggle tanpa tunnel.
- Sesi interaktif Kaggle tidak menyimpan `/tmp/ollama_models` antar-sesi, dan kuota GPU mingguan gratis terbatas (~30 jam/minggu). Hentikan sesi Kaggle setelah selesai.
