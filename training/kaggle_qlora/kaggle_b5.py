"""Operate only the private B5 training kernel, using the existing Kaggle credential."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import time
from urllib.parse import urlsplit

import httpx

from build_notebook import OWNER, ROOT, SLUG, TRAINING, build

SERVICE = "https://api.kaggle.com/v1/kernels.KernelsApiService/"
LEGACY = "https://www.kaggle.com/api/v1/kernels/"
INFERENCE = "indofundamental-ollama-runtime"
TERMINAL = {"complete", "cancelacknowledged", "cancelled", "canceled", "error"}
ARTIFACTS = TRAINING / "artifacts" / "b5_qwen3_8b_qlora"


def client() -> httpx.Client:
    token = os.getenv("KAGGLE_API_TOKEN", "")
    if not token:
        env_path = TRAINING.parent / ".env"
        for line in env_path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "KAGGLE_API_TOKEN":
                token = value.strip().strip('"').strip("'")
                break
    if not token:
        raise RuntimeError("Kaggle API token unavailable")
    return httpx.Client(headers={"Authorization": f"Bearer {token}"},
                        timeout=httpx.Timeout(60, connect=10), follow_redirects=False)


def request_json(response):
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Kaggle API returned HTTP {response.status_code} with a non-JSON body") from exc
    if response.is_error:
        safe = re.sub(r"https?://\S+|KGAT_[\w-]+", "[redacted]",
                      str(data.get("message") or data.get("title") or ""))
        raise RuntimeError(f"Kaggle API HTTP {response.status_code}: {safe[:600]}")
    return data


def status(c: httpx.Client, slug: str) -> dict:
    response = c.get(LEGACY + "status", params={"userName": OWNER, "kernelSlug": slug})
    if slug == SLUG and response.status_code in (403, 404):
        return {"status": "unavailable", "http": response.status_code}
    return request_json(response)


def assert_inference_idle(c: httpx.Client) -> None:
    inference = status(c, INFERENCE)
    quota = request_json(c.post(SERVICE + "GetAcceleratorQuotaStatistics", json={}))["gpuQuota"]
    reserved = float(quota["timeReserved"].removesuffix("s"))
    print(json.dumps({"inference": inference.get("status"), "gpu_reserved_seconds": reserved}, ensure_ascii=False), flush=True)
    if str(inference.get("status", "")).lower() not in TERMINAL or reserved > 0:
        raise RuntimeError("GPU activity detected. Coordinate with the user before submitting training.")


def submit(c: httpx.Client, retry: bool) -> None:
    path = build()
    metadata = json.loads((ROOT / "kernel-metadata.json").read_text(encoding="utf-8"))
    if metadata["id"] != f"{OWNER}/{SLUG}" or metadata["is_private"] is not True:
        raise ValueError("Training kernel must use the dedicated private slug")
    current = status(c, SLUG)
    current_status = current.get("status", "").lower()
    if current_status != "unavailable" and not (retry and current_status in {"error", "cancelacknowledged", "cancelled", "canceled"}):
        raise RuntimeError(f"Training kernel already exists or cannot be safely submitted: {current_status}")
    if current_status == "unavailable":
        mine = request_json(c.post(SERVICE + "ListKernels", json={"group": "profile", "user": OWNER, "pageSize": 100}))
        if any(item.get("ref") == metadata["id"] for item in mine.get("kernels", [])):
            raise RuntimeError("The private slug exists but its run status could not be confirmed")
        if mine.get("nextPageToken"):
            raise RuntimeError("Cannot exclude a slug collision from the notebook list")
    assert_inference_idle(c)
    response = c.post(SERVICE + "SaveKernel", json={
        "slug": metadata["id"], "newTitle": metadata["title"],
        "text": path.read_text(encoding="utf-8"), "language": "python",
        "kernelType": "notebook", "isPrivate": True, "enableGpu": True, "enableInternet": True,
        "machineShape": "NvidiaTeslaT4", "sessionTimeoutSeconds": 36000,
        "datasetDataSources": [], "kernelDataSources": [], "competitionDataSources": [], "modelDataSources": [],
    })
    result = request_json(response)
    if result.get("error"):
        raise RuntimeError(str(result["error"]))
    submission = {key: result[key] for key in ("ref", "url", "versionNumber", "kernelId") if key in result}
    submission["machine_shape"] = metadata["machine_shape"]
    submission["private"] = metadata["is_private"]
    (ROOT / "kaggle_submission.json").write_text(
        json.dumps(submission, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(submission, ensure_ascii=False), flush=True)


def outputs(c: httpx.Client) -> dict:
    return request_json(c.post(
        SERVICE + "ListKernelSessionOutput",
        json={"userName": OWNER, "kernelSlug": SLUG, "pageSize": 100},
    ))


def download(c: httpx.Client):
    current = status(c, SLUG)
    if current.get("status", "").lower() != "complete":
        raise RuntimeError("The B5 notebook has not completed")
    result = outputs(c)
    entries = result.get("files", [])
    if not entries:
        raise RuntimeError("Kaggle has not published artifacts yet")
    ARTIFACTS.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="kaggle-b5-", dir=ARTIFACTS.parent) as temp_dir:
        staging = Path(temp_dir) / "verified"
        staging.mkdir()
        required = {"adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
                    "training_logs.json", "training_loss_curve.csv", "nvidia-smi_samples.csv",
                    "nvidia-smi_start.txt", "nvidia-smi_end.txt", "smoke_validation.json",
                    "serve_peft.py", "requirements.txt"}
        with httpx.Client(follow_redirects=True, timeout=120) as downloads:
            for entry in entries:
                path = PurePosixPath(entry.get("fileName", ""))
                if len(path.parts) != 2 or path.parts[0] != ARTIFACTS.name:
                    continue
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", path.name) or path.name in {".", ".."}:
                    raise RuntimeError(f"Unexpected artifact name: {path.name}")
                url = entry.get("url", "")
                if urlsplit(url).scheme != "https":
                    raise RuntimeError(f"Invalid artifact download URL for {path.name}")
                with downloads.stream("GET", url) as response:
                    response.raise_for_status()
                    with (staging / path.name).open("xb") as out:
                        for chunk in response.iter_bytes(1024 * 1024):
                            out.write(chunk)
        missing = required - {p.name for p in staging.iterdir() if p.stat().st_size}
        if missing:
            raise RuntimeError(f"Kaggle export is missing files: {sorted(missing)}")
        metrics = json.loads((staging / "training_logs.json").read_text(encoding="utf-8"))
        checks = json.loads((staging / "smoke_validation.json").read_text(encoding="utf-8"))
        if metrics.get("status") != "complete" or checks.get("processed") != 10:
            raise RuntimeError("Downloaded output does not attest a completed training and validation run")
        (staging / "kaggle_run.json").write_text(json.dumps({
            "kernel": f"{OWNER}/{SLUG}", "status": current["status"],
        }, indent=2) + "\n", encoding="utf-8")
        if ARTIFACTS.exists():
            raise RuntimeError(f"Artifact destination already exists: {ARTIFACTS}")
        staging.replace(ARTIFACTS)
    print(f"Saved verified artifacts to {ARTIFACTS}", flush=True)


def logs(c: httpx.Client) -> None:
    current = status(c, SLUG).get("status", "")
    print("B5", current, flush=True)
    if current.lower() in TERMINAL:
        print(outputs(c).get("log", "")[-6500:])
        return
    cutoff = time.monotonic() + 12
    try:
        with c.stream("GET", LEGACY + f"logs/stream/{OWNER}/{SLUG}",
                      params={"waitForLogsUrlSeconds": 1}, timeout=8) as response:
            if response.is_error:
                print("Live log response", response.status_code)
                return
            for line in response.iter_lines():
                if line and line.startswith("data:"):
                    print(line[:420], flush=True)
                if time.monotonic() > cutoff:
                    break
    except httpx.ReadTimeout:
        pass


def watch(c: httpx.Client) -> None:
    """Wait for the submitted version and fetch its output when Kaggle publishes it."""
    from datetime import datetime, timezone

    deadline = time.monotonic() + 12 * 3600
    previous = None
    while time.monotonic() < deadline:
        try:
            if (ARTIFACTS / "kaggle_run.json").is_file():
                print(f"Artifacts already downloaded to {ARTIFACTS}", flush=True)
                return
            result = status(c, SLUG)
            state = str(result.get("status", "unknown")).lower()
            if state != previous:
                print(datetime.now(timezone.utc).isoformat(), state, flush=True)
                previous = state
            if state == "complete":
                download(c)
                return
            if state in TERMINAL:
                print("Kaggle has ended this run:", result.get("failureMessage", ""), flush=True)
                print(outputs(c).get("log", "")[-8000:], flush=True)
                raise SystemExit(1)
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            print("Waiting for Kaggle:", str(exc)[:500], flush=True)
        time.sleep(60)
    raise SystemExit("B5 artifact watcher timed out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "submit", "outputs", "logs", "download", "watch"))
    parser.add_argument("--retry", action="store_true", help="Submit an updated version only after a terminal failure")
    args = parser.parse_args()
    with client() as c:
        if args.action == "status":
            for slug in (INFERENCE, SLUG):
                print(slug, json.dumps(status(c, slug), ensure_ascii=False))
        elif args.action == "submit":
            submit(c, retry=args.retry)
        elif args.action == "outputs":
            result = outputs(c)
            print(json.dumps({k: v for k, v in result.items() if k not in ("files", "log", "logs")}, ensure_ascii=False))
            for file in result.get("files", []):
                print(file.get("fileName", file.get("name", "")))
        elif args.action == "logs":
            logs(c)
        elif args.action == "watch":
            watch(c)
        else:
            download(c)


if __name__ == "__main__":
    main()

