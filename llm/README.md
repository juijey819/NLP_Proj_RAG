# IndoFundamental LLM & Ollama Client (`llm/`)

Provider-neutral client, model registry, and environment configuration for running Ollama locally or on Kaggle GPU (`T4 x2`, 30 GiB VRAM).

## Quick Start

1. Start Ollama on Kaggle using [`kaggle/server/ollama_server_kaggle.ipynb`](../kaggle/server/ollama_server_kaggle.ipynb) (Accelerator: `GPU T4 x2`, Internet: `ON`), or run `ollama serve` locally.
2. Copy [`.env.example`](../.env.example) to `.env` and set `OLLAMA_BASE_URL` (for Kaggle, paste the printed `https://...trycloudflare.com` URL).
3. Install dependencies (`httpx`, `pytest`):

```powershell
python -m pip install -r llm/requirements.txt
```

4. Verify connectivity and model readiness:

```powershell
python -m llm.smoke_check
```

## Usage in Python

```python
from llm import ChatMessage, ChatRequest, OllamaClient, OllamaSettings

settings = OllamaSettings.from_env(".env")
with OllamaClient(settings) as client:
    resp = client.chat(
        ChatRequest(
            messages=[
                ChatMessage(role="system", content="Jawab hanya berdasarkan teks sumber."),
                ChatMessage(role="user", content="Ekstrak total aset BBCA Q1 2025."),
            ],
            response_format="json",
            think=False,
        )
    )
    print(resp.content, resp.usage)

    vectors = client.embed(["Catatan 14 portofolio efek investasi BBCA"])
```

## Tests

Run offline deterministic unit tests (uses `httpx.MockTransport` and `MockLLMProvider`, no live server or quota required):

```powershell
python -m unittest discover -s llm/tests -v
```
