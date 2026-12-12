"""Physical block pool with reference counting.

Storage layout (layer-major, matching vLLM/FlashInfer per-layer paged caches)::

    kv[layer, block, slot, *per_token_shape]

* MLA: ``per_token_shape = (kv_lora_rank + rope_head_dim,)``
* GQA: ``per_token_shape = (2, local_kv_heads, head_dim)``

Reference counts and the free list live on the host. Every tensor operation
(writes, copy-on-write, gathers) is a single batched device op; nothing in
this module synchronises the GPU.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import torch

from mlsr.fractal_cache.config import FractalCacheConfig

logger = logging.getLogger(__name__)


class PoolExhaustedError(MemoryError):
    """Raised when an allocation needs more blocks than are free."""


class BlockPool:
    def __init__(self, config: FractalCacheConfig) -> None:
        self.config = config
        logger.info(
            "Allocating FractalCache pool: %d blocks x %.1f KiB = %.2f GiB (%s, %s)",
            config.num_blocks,
            config.bytes_per_block / 1024,
            config.pool_bytes / 2**30,
            config.layout.name,
            config.dtype,
        )
        self.kv = torch.empty(
            (config.num_local_layers, config.num_blocks, config.block_size, *config.per_token_shape),
            dtype=config.dtype,
            device=config.device,
        )
        # FP8 tensors lack some indexing kernels; move raw bytes instead.
        self._is_fp8 = config.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        self._raw = self.kv.view(torch.uint8) if self._is_fp8 else self.kv
        self.ref_counts = np.zeros(config.num_blocks, dtype=np.int32)
        # Stack: pop from the end. Reversed so low block ids are handed out first.
        self._free: list[int] = list(range(config.num_blocks - 1, -1, -1))
        self._low_mark = int(config.low_watermark * config.num_blocks)
        self.counters = {"allocated": 0, "released": 0, "cow_blocks": 0}

    # ------------------------------------------------------------ accounting

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.config.num_blocks - len(self._free)

    @property
    def flat_kv(self) -> torch.Tensor:
        """View as ``[layers, num_blocks * block_size, *per_token_shape]`` for slot indexing."""
        c = self.config
        return self._raw.view(c.num_local_layers, c.num_blocks * c.block_size, *c.per_token_shape)

    # ------------------------------------------------------------ allocation

    def allocate(self, n: int) -> list[int]:
        if n <= 0:
            return []
        if n > len(self._free):
            raise PoolExhaustedError(
                f"Need {n} blocks, {len(self._free)} free of {self.config.num_blocks}. "
                "Grow the pool, use FP8 KV, or prune branches."
            )
        blocks = [self._free.pop() for _ in range(n)]
        self.ref_counts[blocks] = 1
        self.counters["allocated"] += n
        if len(self._free) < self._low_mark:
            logger.warning("FractalCache low on memory: %d free blocks", len(self._free))
        return blocks

    def retain(self, blocks: Sequence[int]) -> None:
        if blocks:
            np.add.at(self.ref_counts, np.asarray(blocks, dtype=np.int64), 1)

    def release(self, blocks: Sequence[int]) -> int:
        """Drop one reference from each block; return how many were freed."""
        if not blocks:
            return 0
        idx = np.asarray(blocks, dtype=np.int64)
        if (self.ref_counts[idx] <= 0).any():
            bad = idx[self.ref_counts[idx] <= 0].tolist()
            raise RuntimeError(f"Double free of blocks {bad}")
        np.add.at(self.ref_counts, idx, -1)
        freed = [b for b in dict.fromkeys(blocks) if self.ref_counts[b] == 0]
        self._free.extend(freed)
        self.counters["released"] += len(freed)
        return len(freed)

    def is_shared(self, block: int) -> bool:
        return bool(self.ref_counts[block] > 1)

    # ------------------------------------------------------------ data moves

    def copy_blocks(self, src: Sequence[int], dst: Sequence[int]) -> None:
        """Copy whole blocks (all local layers) in one batched device op."""
        if not src:
            return
        device = self.kv.device
        s = torch.as_tensor(src, dtype=torch.long).to(device, non_blocking=True)
        d = torch.as_tensor(dst, dtype=torch.long).to(device, non_blocking=True)
        self._raw.index_copy_(1, d, self._raw.index_select(1, s))
        self.counters["cow_blocks"] += len(src)

    def write(self, slots: torch.Tensor, kv: torch.Tensor) -> None:
        """Scatter ``kv[layer, token, ...]`` into flat ``slots`` (int64, on device)."""
        src = kv.to(self.config.dtype)
        self.flat_kv.index_copy_(1, slots, src.view(torch.uint8) if self._is_fp8 else src)

    def gather(self, slots: torch.Tensor) -> torch.Tensor:
        out = self.flat_kv.index_select(1, slots)
        return out.view(self.config.dtype) if self._is_fp8 else out
