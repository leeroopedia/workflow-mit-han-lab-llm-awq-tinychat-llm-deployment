"""
Kernel optimization application for TinyChat models.

Replaces standard PyTorch attention and normalization layers with
fused CUDA implementations that provide 2-3x speedup for inference:

- Fused Attention: Combines Q/K/V projection into a single WQLinear GEMM,
  applies rotary position embeddings, and runs FlashAttention or CUDA
  decoding kernels in one fused operation.

- Fused Normalization: Replaces LlamaRMSNorm with CUDA-accelerated
  FTLlamaRMSNorm for faster layer normalization.

- Device Warmup: Runs matrix multiplications to prepare the GPU and
  trigger JIT compilation of CUDA kernels.
"""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def warmup_device(device: str) -> None:
    """Warm up the GPU by running dummy matrix multiplications.

    This ensures CUDA kernels are compiled and the GPU is in a
    high-performance state before running inference.

    Args:
        device: CUDA device string (e.g., "cuda:0").
    """
    logger.info("Warming up device %s...", device)
    warm_up = torch.randn((8192, 8192), device=device)
    for _ in range(100):
        torch.mm(warm_up, warm_up)
    del warm_up
    torch.cuda.empty_cache()
    logger.info("Device warmup complete.")


def apply_kernel_optimizations(
    model: nn.Module,
    device: str,
    model_type: str,
    precision: str = "W4A16",
    flash_attn: bool = False,
) -> nn.Module:
    """Apply fused CUDA kernel optimizations to a loaded model.

    Replaces attention and normalization layers with fused CUDA
    implementations, then runs a dummy forward pass to compile kernels.

    Only applies to W4A16 LLaMA and Qwen2 models, which have
    dedicated fused kernel implementations.

    Args:
        model: TinyChat model with loaded quantized weights.
        device: CUDA device string.
        model_type: Model family name.
        precision: Quantization precision string.
        flash_attn: Whether to use FlashAttention for prefilling.

    Returns:
        The optimized model (modified in-place).
    """
    model_type_lower = model_type.lower()

    if precision != "W4A16" or model_type_lower not in ("llama", "qwen"):
        logger.info(
            "Kernel optimizations not available for %s/%s, skipping.",
            model_type,
            precision,
        )
        return model

    try:
        from tinychat.modules import make_quant_norm, make_quant_attn
    except ImportError as e:
        logger.warning(
            "Cannot import fused kernel modules: %s. "
            "Inference will work but may be slower.",
            e,
        )
        return model

    logger.info("Applying fused attention kernels (flash_attn=%s)...", flash_attn)
    make_quant_attn(model, device, flash_attn)

    logger.info("Applying fused normalization kernels...")
    make_quant_norm(model)

    # Run a dummy forward pass to compile CUDA kernels
    logger.info("Running dummy forward pass to compile kernels...")
    model(
        torch.randint(0, 1000, (1, 512), dtype=torch.int, device=device),
        0,
        quant=True,
    )

    logger.info("Kernel optimizations applied successfully.")
    return model
