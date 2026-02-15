"""
Model initialization and weight loading for AWQ-quantized models.

This module handles:
1. Instantiating TinyChat model architectures with pre-allocated KV caches
2. Loading AWQ-quantized INT4 weights into the model
3. Replacing nn.Linear layers with WQLinear quantized modules

Two loading paths are supported:
- Fast path (load_awq_llama_fast): For LLaMA and Qwen2 models, directly
  replaces nn.Linear with WQLinear before loading weights.
- General path (load_awq_model): For other architectures, uses
  real_quantize_model_weight with init_only=True followed by
  accelerate dispatch.
"""

import gc
import logging
import os
from typing import Optional

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, modeling_utils

logger = logging.getLogger(__name__)


def _skip_init(*args, **kwargs):
    """No-op replacement for weight initialization to speed up model creation."""
    pass


def _find_linear_layers(module: nn.Module, name: str = "") -> dict:
    """Recursively find all nn.Linear layers in a module.

    Args:
        module: The PyTorch module to search.
        name: Current module path prefix.

    Returns:
        Dict mapping full parameter names to nn.Linear modules.
    """
    if isinstance(module, nn.Linear):
        return {name: module}
    result = {}
    for child_name, child in module.named_children():
        full_name = f"{name}.{child_name}" if name else child_name
        result.update(_find_linear_layers(child, full_name))
    return result


def _replace_with_wqlinear(
    module: nn.Module,
    layer_names: dict,
    w_bit: int,
    group_size: int,
    device: str,
    name: str = "",
) -> None:
    """Replace nn.Linear layers with WQLinear quantized modules.

    Args:
        module: The model module to modify in-place.
        layer_names: Dict of layer names to replace (from _find_linear_layers).
        w_bit: Quantization bit width.
        group_size: Quantization group size.
        device: Target device for WQLinear modules.
        name: Current module path prefix.
    """
    from awq.quantize.qmodule import WQLinear

    if isinstance(module, WQLinear):
        return

    for attr in dir(module):
        tmp = getattr(module, attr)
        full_name = f"{name}.{attr}" if name else attr
        if full_name in layer_names:
            delattr(module, attr)
            setattr(
                module,
                attr,
                WQLinear(
                    w_bit,
                    group_size,
                    tmp.in_features,
                    tmp.out_features,
                    tmp.bias is not None,
                    device,
                    dtype=tmp.weight.dtype,
                ),
            )

    for child_name, child in module.named_children():
        full_name = f"{name}.{child_name}" if name else child_name
        _replace_with_wqlinear(child, layer_names, w_bit, group_size, device, full_name)


def initialize_model(
    model_type: str,
    model_path: str,
    dtype: str = "float16",
) -> tuple:
    """Initialize a TinyChat model architecture and tokenizer.

    Loads the model config from HuggingFace, skips weight initialization
    for speed, and creates the TinyChat model with pre-allocated KV cache.

    Args:
        model_type: Model family (llama, falcon, mpt, qwen).
        model_path: HuggingFace model path for config and tokenizer.
        dtype: Data type string ("float16" or "bfloat16").

    Returns:
        Tuple of (model, tokenizer, config).
    """
    # Skip weight initialization for faster model creation
    original_kaiming_uniform = torch.nn.init.kaiming_uniform_
    original_kaiming_normal = torch.nn.init.kaiming_normal_
    original_uniform = torch.nn.init.uniform_
    original_normal = torch.nn.init.normal_

    torch.nn.init.kaiming_uniform_ = _skip_init
    torch.nn.init.kaiming_normal_ = _skip_init
    torch.nn.init.uniform_ = _skip_init
    torch.nn.init.normal_ = _skip_init

    try:
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        logger.info("Loaded model config from %s", model_path)

        if "mpt" in config.__class__.__name__.lower():
            tokenizer = AutoTokenizer.from_pretrained(
                config.tokenizer_name, trust_remote_code=True
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, use_fast=False, trust_remote_code=True
            )

        torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
        modeling_utils._init_weights = False
        torch.set_default_dtype(torch_dtype)

        # Import model class from tinychat
        from src.models.registry import get_model_class
        model_cls = get_model_class(model_type)
        model = model_cls(config).to(torch_dtype)

        logger.info(
            "Initialized %s model architecture with dtype=%s",
            model_type,
            dtype,
        )
        return model, tokenizer, config

    finally:
        # Restore original init functions
        torch.nn.init.kaiming_uniform_ = original_kaiming_uniform
        torch.nn.init.kaiming_normal_ = original_kaiming_normal
        torch.nn.init.uniform_ = original_uniform
        torch.nn.init.normal_ = original_normal


def load_quantized_weights(
    model: nn.Module,
    checkpoint_path: str,
    model_type: str,
    w_bit: int = 4,
    group_size: int = 128,
    device: str = "cuda:0",
    mem_efficient: bool = False,
) -> nn.Module:
    """Load AWQ-quantized weights into a TinyChat model.

    Uses the fast loading path for LLaMA/Qwen2 (direct WQLinear replacement),
    or the general path for other architectures (via accelerate dispatch).

    Args:
        model: Initialized TinyChat model (unweighted).
        checkpoint_path: Path to .pt or .safetensors quantized checkpoint.
        model_type: Model family name.
        w_bit: Quantization bit width.
        group_size: Quantization group size.
        device: Target GPU device.
        mem_efficient: Use memory-efficient layer-by-layer loading.

    Returns:
        Model with quantized weights loaded and moved to device.
    """
    model_type_lower = model_type.lower()

    if model_type_lower in ("llama", "qwen"):
        return _load_fast_path(model, checkpoint_path, w_bit, group_size, device, mem_efficient)
    else:
        return _load_general_path(model, checkpoint_path, w_bit, group_size, device, mem_efficient)


def _load_fast_path(
    model: nn.Module,
    checkpoint_path: str,
    w_bit: int,
    group_size: int,
    device: str,
    mem_efficient: bool,
) -> nn.Module:
    """Fast loading path for LLaMA and Qwen2 models.

    Directly replaces nn.Linear with WQLinear modules, then loads weights.

    Args:
        model: TinyChat model instance.
        checkpoint_path: Path to quantized checkpoint.
        w_bit: Bit width.
        group_size: Group size.
        device: Target device.
        mem_efficient: Use memory-efficient loading.

    Returns:
        Model with loaded weights on the target device.
    """
    layers = _find_linear_layers(model)
    # Exclude lm_head from quantization
    if "lm_head" in layers:
        del layers["lm_head"]

    _replace_with_wqlinear(model, layers, w_bit, group_size, device)
    del layers

    if mem_efficient:
        assert os.path.isdir(checkpoint_path), (
            "Memory-efficient loading requires a directory of shard files. "
            "Use split_checkpoint() to create shards from a single .pt file."
        )
        model = _mem_efficient_load(model, checkpoint_path)
    else:
        logger.info("Loading checkpoint from %s", checkpoint_path)
        pbar = tqdm(range(1), desc="Loading checkpoint")
        for _ in pbar:
            if checkpoint_path.endswith(".safetensors"):
                from safetensors.torch import load_file as safe_load
                model.load_state_dict(safe_load(checkpoint_path))
            else:
                model.load_state_dict(torch.load(checkpoint_path))

    return model.to(device)


def _load_general_path(
    model: nn.Module,
    checkpoint_path: str,
    w_bit: int,
    group_size: int,
    device: str,
    mem_efficient: bool,
) -> nn.Module:
    """General loading path using real_quantize_model_weight.

    Creates WQLinear shells via init_only=True, then loads weights
    using accelerate's dispatch mechanism.

    Args:
        model: TinyChat model instance.
        checkpoint_path: Path to quantized checkpoint.
        w_bit: Bit width.
        group_size: Group size.
        device: Target device.
        mem_efficient: Use memory-efficient loading.

    Returns:
        Model with loaded weights on the target device.
    """
    from awq.quantize.quantizer import real_quantize_model_weight
    from accelerate import load_checkpoint_and_dispatch

    q_config = {"zero_point": True, "q_group_size": group_size}
    real_quantize_model_weight(model, w_bit, q_config, init_only=True)

    if hasattr(model.config, "tie_encoder_decoder"):
        model.config.tie_encoder_decoder = False
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False

    if mem_efficient:
        assert os.path.isdir(checkpoint_path), (
            "Memory-efficient loading requires a directory of shard files."
        )
        model = _mem_efficient_load(model, checkpoint_path).to(device)
    else:
        logger.info("Loading checkpoint from %s", checkpoint_path)
        pbar = tqdm(range(1), desc="Loading checkpoint")
        for _ in pbar:
            model = load_checkpoint_and_dispatch(
                model,
                checkpoint_path,
                no_split_module_classes=[
                    "OPTDecoderLayer",
                    "LlamaDecoderLayer",
                    "BloomBlock",
                    "MPTBlock",
                    "DecoderLayer",
                ],
            ).to(device)

    return model


def _mem_efficient_load(
    model: nn.Module,
    ckpts_folder: str,
) -> nn.Module:
    """Load checkpoint shards one at a time to minimize peak memory.

    Args:
        model: Model to load weights into.
        ckpts_folder: Directory containing per-tensor .pt shard files.

    Returns:
        Model with all weights loaded.
    """
    checkpoint_files = [
        os.path.join(ckpts_folder, f)
        for f in sorted(os.listdir(ckpts_folder))
        if f.endswith(".pt")
    ]

    with tqdm(total=len(checkpoint_files), desc="Loading checkpoint shards") as pbar:
        for checkpoint_file in checkpoint_files:
            checkpoint = torch.load(checkpoint_file, map_location="cpu")
            model.load_state_dict(checkpoint, strict=False)
            del checkpoint
            gc.collect()
            pbar.update(1)

    return model
