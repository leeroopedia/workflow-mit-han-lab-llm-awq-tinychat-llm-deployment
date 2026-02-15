"""
Fused CUDA kernel optimizations for TinyChat inference.

This module provides wrappers around TinyChat's fused CUDA kernels:
- Fused QKV attention (combines projection, RoPE, and multi-head attention)
- Fused RMSNorm/LayerNorm (CUDA-accelerated normalization)
- Device warmup (GPU preparation)
"""

from src.modules.optimizations import (
    apply_kernel_optimizations,
    warmup_device,
)

__all__ = ["apply_kernel_optimizations", "warmup_device"]
