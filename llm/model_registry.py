"""Catalog of Ollama models vetted for Kaggle T4 x2 (30 GiB VRAM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelRole = Literal["flagship", "b0_b5_qlora", "single_t4", "embedding"]


@dataclass(frozen=True)
class ModelSpec:
    """Static and empirically checked metadata for a Kaggle-compatible Ollama model."""

    name: str
    family: str
    role: ModelRole
    disk_gb: float
    native_ctx_k: int
    supports_tools: bool
    supports_thinking: bool
    supports_vision: bool
    qlora_on_t4: bool
    architecture: str
    notes: str


KAGGLE_MODELS: dict[str, ModelSpec] = {
    "gemma4:26b": ModelSpec(
        name="gemma4:26b",
        family="gemma4",
        role="flagship",
        disk_gb=16.0,
        native_ctx_k=256,
        supports_tools=True,
        supports_thinking=True,
        supports_vision=True,
        qlora_on_t4=False,
        architecture="MoE 26B-A4B",
        notes="High-speed 4B-active MoE; leaves wide VRAM headroom for 16K-32K context + embeddings on 2x T4.",
    ),
    "qwen3.6:27b": ModelSpec(
        name="qwen3.6:27b",
        family="qwen3.6",
        role="flagship",
        disk_gb=18.0,
        native_ctx_k=256,
        supports_tools=True,
        supports_thinking=True,
        supports_vision=True,
        qlora_on_t4=False,
        architecture="Dense 27B",
        notes="Latest Qwen3.6 dense model with strong agentic coding and thinking preservation.",
    ),
    "gemma4:31b": ModelSpec(
        name="gemma4:31b",
        family="gemma4",
        role="flagship",
        disk_gb=19.0,
        native_ctx_k=256,
        supports_tools=True,
        supports_thinking=True,
        supports_vision=True,
        qlora_on_t4=False,
        architecture="Dense 31B",
        notes="Strongest dense Gemma 4 workstation model fitting inside 2x T4 (30 GiB VRAM).",
    ),
    "qwen3.6:35b": ModelSpec(
        name="qwen3.6:35b",
        family="qwen3.6",
        role="flagship",
        disk_gb=23.0,
        native_ctx_k=256,
        supports_tools=True,
        supports_thinking=True,
        supports_vision=True,
        qlora_on_t4=False,
        architecture="MoE 35B-A3B",
        notes="Largest Qwen3.6 MoE; tightest VRAM margin on 2x T4 (check KV cache budget).",
    ),
    "qwen3:14b": ModelSpec(
        name="qwen3:14b",
        family="qwen3",
        role="single_t4",
        disk_gb=9.3,
        native_ctx_k=40,
        supports_tools=True,
        supports_thinking=True,
        supports_vision=False,
        qlora_on_t4=False,
        architecture="Dense 14B",
        notes="Fits on a single 15 GiB T4 GPU while leaving the second T4 free.",
    ),
    "qwen3.5:9b": ModelSpec(
        name="qwen3.5:9b",
        family="qwen3.5",
        role="b0_b5_qlora",
        disk_gb=6.6,
        native_ctx_k=256,
        supports_tools=True,
        supports_thinking=True,
        supports_vision=True,
        qlora_on_t4=True,
        architecture="Dense 9B",
        notes="Modern compact Qwen3.5 baseline compatible with 4-bit QLoRA fine-tuning on T4.",
    ),
    "qwen3:8b": ModelSpec(
        name="qwen3:8b",
        family="qwen3",
        role="b0_b5_qlora",
        disk_gb=5.2,
        native_ctx_k=40,
        supports_tools=True,
        supports_thinking=True,
        supports_vision=False,
        qlora_on_t4=True,
        architecture="Dense 8B",
        notes="Aligned with project B0-B5 baseline & QLoRA fine-tuning on Kaggle T4.",
    ),
    "bge-m3:567m": ModelSpec(
        name="bge-m3:567m",
        family="bge-m3",
        role="embedding",
        disk_gb=1.2,
        native_ctx_k=8,
        supports_tools=False,
        supports_thinking=False,
        supports_vision=False,
        qlora_on_t4=False,
        architecture="Encoder 567M (1024-d)",
        notes="Multilingual Indonesian/English retrieval embedding; tiny VRAM footprint alongside flagship LLM.",
    ),
    "qwen3-embedding:4b": ModelSpec(
        name="qwen3-embedding:4b",
        family="qwen3-embedding",
        role="embedding",
        disk_gb=2.5,
        native_ctx_k=32,
        supports_tools=False,
        supports_thinking=False,
        supports_vision=False,
        qlora_on_t4=False,
        architecture="Decoder-Embed 4B (up to 2560-d)",
        notes="32K long-context multilingual embedding; good for long CALK chunks.",
    ),
    "qwen3-embedding:0.6b": ModelSpec(
        name="qwen3-embedding:0.6b",
        family="qwen3-embedding",
        role="embedding",
        disk_gb=0.64,
        native_ctx_k=32,
        supports_tools=False,
        supports_thinking=False,
        supports_vision=False,
        qlora_on_t4=False,
        architecture="Decoder-Embed 0.6B (1024-d)",
        notes="Ultra-light 32K multilingual embedding.",
    ),
}


def get_model_spec(name: str) -> ModelSpec | None:
    """Return catalog metadata for a model tag if known."""
    return KAGGLE_MODELS.get(name)


def list_kaggle_models(role: ModelRole | None = None) -> list[ModelSpec]:
    """List curated Kaggle-ready Ollama models, optionally filtered by role."""
    specs = list(KAGGLE_MODELS.values())
    if role is not None:
        specs = [s for s in specs if s.role == role]
    return specs
