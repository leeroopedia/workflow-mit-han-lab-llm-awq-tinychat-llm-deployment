"""
Model architecture registry for TinyChat.

TinyChat uses its own model implementations (separate from HuggingFace)
that include pre-allocated KV caches and custom forward passes optimized
for sequential token generation.

Supported architectures:
    - LLaMA / LLaMA 2 / LLaMA 3
    - Falcon
    - MPT
    - Qwen / Qwen2
"""

from src.models.registry import (
    MODEL_REGISTRY,
    get_model_class,
    list_supported_models,
)

__all__ = ["MODEL_REGISTRY", "get_model_class", "list_supported_models"]
