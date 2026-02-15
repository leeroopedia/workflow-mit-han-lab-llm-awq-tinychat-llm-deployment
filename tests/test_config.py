"""Tests for configuration loading and validation."""

import os
import tempfile

import pytest
import yaml

from src.utils.config import load_config, TinyChatConfig


def test_load_config_defaults():
    """Loading without a config file should return defaults."""
    config = load_config(None)
    assert isinstance(config, TinyChatConfig)
    assert config.model.model_type == "llama"
    assert config.quantization.w_bit == 4
    assert config.inference.device == "cuda:0"
    assert config.generation.temperature == 0.7


def test_load_config_from_yaml():
    """Loading from a YAML file should override defaults."""
    data = {
        "model": {"model_type": "qwen", "dtype": "bfloat16"},
        "inference": {"max_seq_len": 4096, "flash_attn": True},
        "generation": {"temperature": 0.5, "top_k": 50},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        tmp_path = f.name

    try:
        config = load_config(tmp_path)
        assert config.model.model_type == "qwen"
        assert config.model.dtype == "bfloat16"
        assert config.inference.max_seq_len == 4096
        assert config.inference.flash_attn is True
        assert config.generation.temperature == 0.5
        assert config.generation.top_k == 50
        # Unset values should remain default
        assert config.quantization.group_size == 128
    finally:
        os.unlink(tmp_path)


def test_load_config_missing_file():
    """Loading a nonexistent file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")


def test_load_config_empty_yaml():
    """Loading an empty YAML file should return defaults."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("")
        tmp_path = f.name

    try:
        config = load_config(tmp_path)
        assert config.model.model_type == "llama"
    finally:
        os.unlink(tmp_path)
