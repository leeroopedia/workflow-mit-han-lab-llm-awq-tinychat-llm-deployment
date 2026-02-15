"""Tests for checkpoint utility functions."""

import os
import tempfile

import pytest

from src.utils.checkpoint import (
    check_checkpoint_version,
    get_default_output_folder,
)


def test_check_v2_checkpoint():
    """v2 checkpoints should return True."""
    assert check_checkpoint_version("model-awq-w4-g128-v2.pt") is True


def test_check_v1_checkpoint():
    """Non-v2 checkpoints should return False."""
    assert check_checkpoint_version("model-awq-w4-g128.pt") is False


def test_check_safetensors():
    """safetensors files should return False for v2 check."""
    assert check_checkpoint_version("model.safetensors") is False


def test_default_output_folder():
    """Output folder should strip .pt extension."""
    assert get_default_output_folder("/models/ckpt.pt") == "/models/ckpt"
    assert get_default_output_folder("/models/ckpt-v2.pt") == "/models/ckpt-v2"


def test_default_output_folder_no_extension():
    """Paths without .pt should be returned unchanged."""
    assert get_default_output_folder("/models/ckpt") == "/models/ckpt"
