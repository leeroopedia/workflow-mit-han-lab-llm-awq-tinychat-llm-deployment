"""
Checkpoint preparation utilities for AWQ-quantized models.

Provides tools to split large checkpoints into per-layer shards for
memory-efficient loading on edge devices, and to convert between
checkpoint format versions.
"""

import logging
import os
import re
from pathlib import Path
from typing import Union

import torch

logger = logging.getLogger(__name__)


def split_checkpoint(
    ckpt_path: str,
    output_folder: str,
) -> int:
    """Split a single AWQ checkpoint into per-tensor shard files.

    This is useful for edge devices (e.g., NVIDIA Jetson Orin) where
    loading the entire checkpoint at once would exceed available memory.

    Args:
        ckpt_path: Path to the single .pt checkpoint file.
        output_folder: Directory to write per-tensor shard files.

    Returns:
        Number of shard files created.

    Raises:
        FileNotFoundError: If ckpt_path does not exist.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    os.makedirs(output_folder, exist_ok=True)

    logger.info("Loading checkpoint from %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")

    count = 0
    for key, value in ckpt.items():
        output_path = os.path.join(output_folder, f"{key}.pt")
        torch.save({key: value}, output_path)
        count += 1

    logger.info("Split checkpoint into %d shard files in %s", count, output_folder)
    return count


def check_checkpoint_version(quant_path: str) -> bool:
    """Check whether a checkpoint is in v2 format.

    AWQ v2 checkpoints have filenames ending in 'v2.pt' and use
    interleaved qweight layout with transposed scales and precomputed
    scaled_zeros.

    Args:
        quant_path: Path to the quantized checkpoint file.

    Returns:
        True if the checkpoint appears to be v2 format.
    """
    is_v2 = quant_path.endswith("v2.pt")
    if not is_v2:
        logger.warning(
            "Checkpoint '%s' does not appear to be v2 format. "
            "If loading fails, re-quantize with the latest AWQ library "
            "or convert with the offline weight repacker.",
            quant_path,
        )
    return is_v2


def get_default_output_folder(ckpt_path: str) -> str:
    """Derive a default output folder from a checkpoint path.

    Args:
        ckpt_path: Path to the checkpoint file.

    Returns:
        Path with the .pt extension removed, suitable as a directory name.
    """
    return re.sub(r"\.pt$", "", ckpt_path)
