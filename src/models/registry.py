"""
Model class registry for mapping model type names to TinyChat implementations.

The registry allows the deployment pipeline to instantiate the correct
model architecture based on a string model type identifier.
"""

import logging
from typing import Dict, List, Optional, Type

import torch.nn as nn

logger = logging.getLogger(__name__)

# Registry maps model type strings to their TinyChat model class paths.
# Classes are imported lazily to avoid circular imports and unnecessary
# dependencies on CUDA extensions at import time.
MODEL_REGISTRY: Dict[str, str] = {
    "llama": "tinychat.models.llama.LlamaForCausalLM",
    "falcon": "tinychat.models.falcon.FalconForCausalLM",
    "mpt": "tinychat.models.mpt.MPTForCausalLM",
    "qwen": "tinychat.models.qwen2.Qwen2ForCausalLM",
}


def get_model_class(model_type: str) -> Type[nn.Module]:
    """Look up the TinyChat model class for a given model type.

    This imports the model class lazily from the tinychat package,
    which must be installed (from the llm-awq repository).

    Args:
        model_type: Model family name (llama, falcon, mpt, qwen).

    Returns:
        The model class (not an instance).

    Raises:
        ValueError: If model_type is not in the registry.
        ImportError: If the tinychat model module cannot be imported.
    """
    model_type_lower = model_type.lower()
    if model_type_lower not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type: '{model_type}'. "
            f"Supported: {list(MODEL_REGISTRY.keys())}"
        )

    module_path = MODEL_REGISTRY[model_type_lower]
    module_name, class_name = module_path.rsplit(".", 1)

    try:
        import importlib
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        logger.info("Loaded model class: %s", module_path)
        return cls
    except ImportError as e:
        raise ImportError(
            f"Cannot import {module_path}. Ensure the llm-awq package is installed "
            f"(pip install -e . from the llm-awq repository). Error: {e}"
        ) from e


def list_supported_models() -> List[str]:
    """Return a list of supported model type strings.

    Returns:
        List of model type names that can be passed to get_model_class.
    """
    return list(MODEL_REGISTRY.keys())
