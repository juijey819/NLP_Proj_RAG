"""Serve the B5 adapter using the Ollama endpoints consumed by the benchmark."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import secrets
import threading
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse


def create_app(adapter_dir: Path, *, api_key: str = "") -> FastAPI:
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        StoppingCriteria,
        StoppingCriteriaList,
        TextIteratorStreamer,
    )

    class _EventStoppingCriteria(StoppingCriteria):
        def __init__(self, cancel_event: threading.Event) -> None:
            self.cancel_event = cancel_event

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
            return bool(self.cancel_event.is_set())

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    manifest = json.loads((adapter_dir / "training_logs.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("The adapter directory must contain a completed training run")
    base_name = manifest["base_model"]
    revision = manifest["base_revision"]
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_name, revision=revision, dtype=torch.float16, device_map={"": 0},
        attn_implementation="sdpa", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=torch.float16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False).eval()
    calibrated = {"qwen3:8b-b5": True, "qwen3:8b": False}
    lock = threading.Lock()
    app = FastAPI(title="IndoFundamental B5 PEFT", docs_url=None, redoc_url=None, openapi_url=None)

    def authenticate(request: Request) -> None:
        if api_key and not secrets.compare_digest(request.headers.get("authorization", ""), f"Bearer {api_key}"):
            raise HTTPException(401, "Invalid API key")

    @app.get("/api/version")
    def version(request: Request):
        authenticate(request)
        return {"version": "0.1.0-peft"}

    @app.get("/api/tags")
    def tags(request: Request):
        authenticate(request)
        return {"models": [{"name": name, "model": name, "details": {"quantization_level": "NF4"}}
                           for name in calibrated]}

    @app.post("/api/chat")
    async def chat(request: Request):
        from starlette.concurrency import run_in_threadpool

        authenticate(request)
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, "Expected a JSON request object")
        name = body.get("model", "qwen3:8b-b5")
        if not isinstance(name, str) or name not in calibrated:
            raise HTTPException(404, "Unknown model")
        messages = body.get("messages")
        if (not isinstance(messages, list) or not messages or
                any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
                    or not isinstance(m.get("content"), str) or m.get("tool_calls") for m in messages)):
            raise HTTPException(422, "Expected text-only system, user, and assistant messages")
        if body.get("tools") or body.get("think") or body.get("format"):
            raise HTTPException(422, "This B4/B5 comparison endpoint accepts plain-text non-thinking requests")

        options = body.get("options", {})
        if not isinstance(options, dict):
            raise HTTPException(422, "Expected options to be a JSON object")
        try:
            temperature = float(options.get("temperature", 0))
            max_new = int(options.get("num_predict", 1024))
            context = int(options.get("num_ctx", 8192))
            seed = int(options["seed"]) if "seed" in options else None
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(422, "Invalid generation options") from exc
        if not 0 <= temperature <= 2 or not 1 <= max_new <= 4096 or not 512 <= context <= 16384:
            raise HTTPException(422, "Requested generation options exceed the configured limits")

        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        prompt_tokens = int(inputs.input_ids.shape[-1])
        if prompt_tokens + max_new > context:
            raise HTTPException(422, "Prompt plus generation budget exceeds num_ctx")
        params = ({"temperature": temperature, "top_p": 0.8, "top_k": 20} if temperature > 0
                  else {"temperature": None, "top_p": None, "top_k": None})

        def _end_streamer(streamer) -> None:
            if streamer is None:
                return
            try:
                streamer.end()
            except Exception:
                try:
                    streamer.text_queue.put(streamer.stop_signal)
                except Exception:
                    pass

        def _run_generate(streamer=None, cancel_event: threading.Event | None = None):
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _end_streamer(streamer)
                    return None, 0
                if lock.acquire(timeout=0.2):
                    break
            try:
                if cancel_event is not None and cancel_event.is_set():
                    _end_streamer(streamer)
                    return None, 0
                if seed is not None:
                    torch.manual_seed(seed)
                scope = nullcontext() if calibrated[name] else model.disable_adapter()
                extra_kwargs = {}
                if streamer is not None:
                    extra_kwargs["streamer"] = streamer
                if cancel_event is not None:
                    extra_kwargs["stopping_criteria"] = StoppingCriteriaList([_EventStoppingCriteria(cancel_event)])
                begin_eval = time.monotonic_ns()
                with scope, torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    ids = model.generate(
                        **inputs.to(model.device), max_new_tokens=max_new, do_sample=temperature > 0,
                        pad_token_id=tokenizer.pad_token_id,
                        **extra_kwargs,
                        **params,
                    )[0][prompt_tokens:]
                return ids, time.monotonic_ns() - begin_eval
            finally:
                lock.release()

        if body.get("stream", True):
            async def stream_tokens():
                start = time.monotonic_ns()
                streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
                cancel_event = threading.Event()
                piece_queue: queue.Queue[str | None] = queue.Queue()
                holder: dict[str, object] = {}

                def worker():
                    try:
                        ids, elapsed_eval = _run_generate(streamer, cancel_event=cancel_event)
                        holder["ids"] = ids
                        holder["elapsed_eval"] = elapsed_eval
                    except BaseException as exc:
                        holder["error"] = exc
                    finally:
                        _end_streamer(streamer)

                def reader():
                    try:
                        for piece in streamer:
                            if piece:
                                piece_queue.put(piece)
                    finally:
                        piece_queue.put(None)

                wt = threading.Thread(target=worker, daemon=True)
                rt = threading.Thread(target=reader, daemon=True)
                wt.start()
                rt.start()
                last_hb = time.monotonic()
                try:
                    while True:
                        if await request.is_disconnected():
                            cancel_event.set()
                            return
                        try:
                            piece = piece_queue.get_nowait()
                        except queue.Empty:
                            if time.monotonic() - last_hb >= 1.0:
                                yield json.dumps({
                                    "model": name,
                                    "created_at": datetime.now(timezone.utc).isoformat(),
                                    "message": {"role": "assistant", "content": ""},
                                    "done": False,
                                }, ensure_ascii=False) + "\n"
                                last_hb = time.monotonic()
                            await asyncio.sleep(0.03)
                            continue
                        if piece is None:
                            break
                        last_hb = time.monotonic()
                        yield json.dumps({
                            "model": name,
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "message": {"role": "assistant", "content": piece},
                            "done": False,
                        }, ensure_ascii=False) + "\n"
                finally:
                    cancel_event.set()
                    wt.join(timeout=2.0)
                    rt.join(timeout=1.0)

                if "error" in holder:
                    raise holder["error"]  # type: ignore[misc]
                ids = holder.get("ids")
                if ids is None:
                    return
                elapsed_eval = holder["elapsed_eval"]
                yield json.dumps({
                    "model": name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop" if len(ids) and ids[-1].item() == tokenizer.eos_token_id else "length",
                    "prompt_eval_count": prompt_tokens,
                    "eval_count": int(ids.numel()),
                    "total_duration": time.monotonic_ns() - start,
                    "generation_duration": elapsed_eval,
                }, ensure_ascii=False) + "\n"

            return StreamingResponse(
                stream_tokens(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
            )

        start = time.monotonic_ns()
        ids, elapsed_eval = await run_in_threadpool(_run_generate)
        return {
            "model": name, "created_at": datetime.now(timezone.utc).isoformat(),
            "message": {"role": "assistant", "content": tokenizer.decode(ids, skip_special_tokens=True)},
            "done": True,
            "done_reason": "stop" if len(ids) and ids[-1].item() == tokenizer.eos_token_id else "length",
            "prompt_eval_count": prompt_tokens, "eval_count": int(ids.numel()),
            "total_duration": time.monotonic_ns() - start,
            "generation_duration": elapsed_eval,
        }

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    key = os.getenv("B5_API_KEY", "")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not key:
        parser.error("Set B5_API_KEY for a non-loopback bind")
    uvicorn.run(create_app(args.adapter_dir, api_key=key), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
