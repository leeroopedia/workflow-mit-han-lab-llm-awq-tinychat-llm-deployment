"""
Inference engine for streaming text generation.

Provides the StreamGenerator for token-by-token text generation
with KV cache management, sampling strategies, and timing statistics.
"""

from src.inference.generator import StreamGenerator, GenerationParams

__all__ = ["StreamGenerator", "GenerationParams"]
