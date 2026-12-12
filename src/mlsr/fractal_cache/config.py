"""FractalCache configuration."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mlsr.models import KVLayout

_TORCH_DTYPE_NAMES = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
}


@dataclass
class FractalCacheConfig:
    """Pool geometry for one (TP, PP) rank.

    Args:
        layout: Model KV geometry (see :mod:`mlsr.models`).
        num_blocks: Physical blocks in the pool.
        block_size: Tokens per block. 64 matches FlashMLA's paged layout for MLA
            models; 16 is the vLLM default for GQA.
        dtype: KV storage dtype. BF16 by default; FP8 (e4m3) halves the pool.
        device: Pool device. The pool is meant to live in GPU HBM.
        tp_size / pp_size: Parallel degrees used to size the local shard.
        low_watermark: Fraction of free blocks below which a warning is logged.
    """

    layout: KVLayout
    num_blocks: int
    block_size: int = 16
    dtype: torch.dtype = torch.bfloat16
    device: str | torch.device = "cuda"
    tp_size: int = 1
    pp_size: int = 1
    low_watermark: float = 0.05

    def __post_init__(self) -> None:
        if self.num_blocks <= 0 or self.block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        if self.dtype not in _TORCH_DTYPE_NAMES:
            raise ValueError(f"Unsupported KV dtype {self.dtype}")

    @property
    def num_local_layers(self) -> int:
        return self.layout.local_layers(self.pp_size)

    @property
    def per_token_shape(self) -> tuple[int, ...]:
        return self.layout.per_token_shape(self.tp_size)

    @property
    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    @property
    def bytes_per_block(self) -> int:
        """Bytes of one block across all local layers."""
        n = self.block_size * self.num_local_layers * self.element_size
        for d in self.per_token_shape:
            n *= d
        return n

    @property
    def pool_bytes(self) -> int:
        return self.num_blocks * self.bytes_per_block

    @classmethod
    def for_memory_budget(cls, layout: KVLayout, budget_bytes: int, **kwargs: object) -> FractalCacheConfig:
        """Size the pool to fit ``budget_bytes`` of HBM."""
        probe = cls(layout=layout, num_blocks=1, **kwargs)  # type: ignore[arg-type]
        num_blocks = max(1, budget_bytes // probe.bytes_per_block)
        return cls(layout=layout, num_blocks=int(num_blocks), **kwargs)  # type: ignore[arg-type]
