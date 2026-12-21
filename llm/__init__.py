"""Provider-neutral Ollama client, configuration, and Kaggle model registry."""

from llm.config import OllamaSettings, load_dotenv_file
from llm.kaggle_wake import get_kaggle_status, wake_kaggle_kernel
from llm.model_registry import KAGGLE_MODELS, ModelSpec, get_model_spec, list_kaggle_models
from llm.ollama_client import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    LLMProvider,
    MockLLMProvider,
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaModelMissingError,
    ToolCall,
    UsageStats,
)

__all__ = [
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "KAGGLE_MODELS",
    "LLMProvider",
    "MockLLMProvider",
    "ModelSpec",
    "OllamaClient",
    "OllamaConnectionError",
    "OllamaError",
    "OllamaModelMissingError",
    "OllamaSettings",
    "ToolCall",
    "UsageStats",
    "get_kaggle_status",
    "get_model_spec",
    "list_kaggle_models",
    "load_dotenv_file",
    "wake_kaggle_kernel",
]
