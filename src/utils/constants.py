"""
Shared runtime constants for TinyChat deployment.

These constants control KV cache allocation and memory management
across model initialization and inference.
"""

import torch


class RuntimeConstants:
    """Mutable runtime constants set before model instantiation.

    These values determine the size of pre-allocated KV caches and
    must be configured before creating model instances.

    Attributes:
        max_seq_len: Maximum sequence length for KV cache allocation.
        max_batch_size: Maximum batch size for KV cache allocation.
        mem_efficient_load: Load checkpoint layer-by-layer for edge devices.
    """

    max_seq_len: int = 2048
    max_batch_size: int = 1
    mem_efficient_load: bool = False

    @classmethod
    def configure(
        cls,
        max_seq_len: int = 2048,
        max_batch_size: int = 1,
        mem_efficient_load: bool = False,
    ) -> None:
        """Set runtime constants. Must be called before model instantiation.

        Args:
            max_seq_len: Maximum sequence length for KV cache.
            max_batch_size: Maximum batch size for KV cache.
            mem_efficient_load: Whether to use memory-efficient loading.
        """
        cls.max_seq_len = max_seq_len
        cls.max_batch_size = max_batch_size
        cls.mem_efficient_load = mem_efficient_load
