"""CLI smoke test to verify connectivity and readiness of an Ollama endpoint."""

from __future__ import annotations

import argparse
import json
import sys

from llm.config import OllamaSettings
from llm.ollama_client import ChatMessage, ChatRequest, OllamaClient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dotenv", default=".env", help="Path to .env file")
    parser.add_argument("--model", default=None, help="Override chat model tag")
    parser.add_argument("--skip-embed", action="store_true", help="Skip /api/embed check")
    args = parser.parse_args()

    settings = OllamaSettings.from_env(args.dotenv)
    model = args.model or settings.chat_model
    with OllamaClient(settings) as client:
        health = client.health_check()
        print("Health:", json.dumps(health, indent=2))
        resp = client.chat(
            ChatRequest(
                model=model,
                messages=[ChatMessage(role="user", content='Jawab JSON saja: {"status":"ok"}')],
                response_format="json",
                think=False,
                max_tokens=64,
            )
        )
        print(f"Chat ({resp.model}): {resp.content!r} | eval_tok_s={resp.usage.eval_tok_s}")
        if not args.skip_embed:
            vecs = client.embed(["Laporan keuangan BBCA Q1 2025"])
            print(f"Embed ({settings.embed_model}): dim={len(vecs[0])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
