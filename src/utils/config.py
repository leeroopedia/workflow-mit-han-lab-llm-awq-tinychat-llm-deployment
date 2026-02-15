"""
Configuration loading and validation for TinyChat deployment.

Supports YAML config files with command-line argument overrides.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Model-related configuration."""
    model_type: str = "llama"
    model_path: str = ""
    quant_path: str = ""
    dtype: str = "float16"
    precision: str = "W4A16"


@dataclass
class QuantConfig:
    """Quantization parameters."""
    w_bit: int = 4
    group_size: int = 128


@dataclass
class InferenceConfig:
    """Inference engine configuration."""
    device: str = "cuda:0"
    max_seq_len: int = 2048
    max_batch_size: int = 1
    mem_efficient_load: bool = False
    flash_attn: bool = False
    chunk_prefilling: bool = False


@dataclass
class GenerationConfig:
    """Text generation parameters."""
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.95
    repeat_penalty: float = 1.1
    stream_interval: int = 2


@dataclass
class ChatConfig:
    """Chat session configuration."""
    multi_round: bool = True
    short_prompt: bool = False


@dataclass
class TinyChatConfig:
    """Complete TinyChat deployment configuration.

    Combines all sub-configurations into a single object that
    can be loaded from YAML files and overridden via CLI arguments.
    """
    model: ModelConfig = field(default_factory=ModelConfig)
    quantization: QuantConfig = field(default_factory=QuantConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    chat: ChatConfig = field(default_factory=ChatConfig)


def load_config(config_path: Optional[str] = None) -> TinyChatConfig:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to YAML config file. If None, returns defaults.

    Returns:
        TinyChatConfig with values from the config file.

    Raises:
        FileNotFoundError: If config_path does not exist.
        yaml.YAMLError: If the config file contains invalid YAML.
    """
    config = TinyChatConfig()

    if config_path is None:
        logger.info("No config file specified, using defaults.")
        return config

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info("Loading config from %s", config_path)
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        return config

    # Map YAML sections to dataclass fields
    if "model" in raw:
        for k, v in raw["model"].items():
            if hasattr(config.model, k):
                setattr(config.model, k, v)

    if "quantization" in raw:
        for k, v in raw["quantization"].items():
            if hasattr(config.quantization, k):
                setattr(config.quantization, k, v)

    if "inference" in raw:
        for k, v in raw["inference"].items():
            if hasattr(config.inference, k):
                setattr(config.inference, k, v)

    if "generation" in raw:
        for k, v in raw["generation"].items():
            if hasattr(config.generation, k):
                setattr(config.generation, k, v)

    if "chat" in raw:
        for k, v in raw["chat"].items():
            if hasattr(config.chat, k):
                setattr(config.chat, k, v)

    return config
