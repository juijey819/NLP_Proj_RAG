"""Package a private, reproducible Kaggle notebook with exactly the approved JSONL snapshots."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT.parent
OWNER = "ahnafsega"
SLUG = "indofundamental-qwen3-8b-qlora-b5"
TITLE = "IndoFundamental Qwen3 8B QLoRA B5"

INTRO = """# IndoFundamental B5 - Qwen3-8B QLoRA

Private training notebook. Contains the two project-approved JSONL snapshots, compressed to allow a self-contained commit. Run training on one visible device of the T4 x2 allocation. Completed artifacts are saved under /kaggle/working/b5_qwen3_8b_qlora.
"""


def cell(kind, name, source):
    out = {"cell_type": kind, "id": name, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        out.update(execution_count=None, outputs=[])
    return out


def build():
    from train_b5 import DATASETS

    sources = {name: (ROOT / name).read_bytes() for name in ("train_b5.py", "serve_peft.py", "requirements.txt")}
    for split, (size, digest) in DATASETS.items():
        file = f"qlora_{split}.jsonl"
        data = (TRAINING / "data" / file).read_bytes()
        if (len(data.splitlines()), hashlib.sha256(data).hexdigest()) != (size, digest):
            raise ValueError(f"Snapshot changed: {file}")
        sources[file] = data
    payload = {filename: base64.b64encode(gzip.compress(data, mtime=0)).decode("ascii")
               for filename, data in sources.items()}
    bootstrap = (
        "import base64, gzip, json, os, subprocess, sys\n"
        "from pathlib import Path\n\n"
        "root = Path('/kaggle/temp/b5_workspace')\n"
        "root.mkdir(parents=True, exist_ok=True)\n"
        f"payload = {json.dumps(payload, indent=4)}\n"
        "for filename, compressed in payload.items():\n"
        "    (root / filename).write_bytes(gzip.decompress(base64.b64decode(compressed)))\n"
        "print('B5 source and private input snapshots unpacked', flush=True)\n"
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '-q', '-r', str(root / 'requirements.txt')], check=True)\n"
    )
    run = (
        "out = Path('/kaggle/working/b5_qwen3_8b_qlora')\n"
        "out.mkdir(exist_ok=True, parents=True)\n"
        "environment = dict(os.environ, CUDA_VISIBLE_DEVICES='0', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', HF_HUB_DISABLE_PROGRESS_BARS='1')\n"
        "subprocess.run([sys.executable, '-B', str(root / 'train_b5.py'), '--data-dir', str(root), "
        "'--output-dir', str(out), '--scratch-dir', str(root / 'checkpoints')], env=environment, check=True)\n"
        "status = json.loads((out / 'training_logs.json').read_text())\n"
        "print({key: status[key] for key in ('status', 'best_step', 'best_eval_loss', 'smoke_validation')})\n"
    )
    filename = "b5_qwen3_8b_qlora.ipynb"
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "language_info": {"name": "python"},
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        },
        "cells": [cell("markdown", "overview", INTRO), cell("code", "setup", bootstrap),
                  cell("code", "training", run)],
    }
    metadata = {
        "id": f"{OWNER}/{SLUG}", "title": TITLE, "code_file": filename, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [], "model_sources": [],
    }
    for output, resource in ((filename, notebook), ("kernel-metadata.json", metadata)):
        (ROOT / output).write_text(json.dumps(resource, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ROOT / filename


if __name__ == "__main__":
    print(build())

