"""Bounds on temporary memory. This module must not import torch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    attention_queries: int = 256
    ffn_rows: int = 1024
    sparse_rows: int = 4096
    naf_queries: int = 128
    conditioning_cache_mb: int = 128
    max_tokens: int = 16384
    max_voxels: int = 1500000

    def __post_init__(self):
        if self.conditioning_cache_mb < 0 or any(value <= 0 for name, value in vars(self).items() if name != "conditioning_cache_mb"):
            raise ValueError("All runtime limits must be positive")
