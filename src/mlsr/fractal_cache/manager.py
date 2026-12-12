"""FractalCache: block-paged KV cache with copy-on-write branching.

A *path* is one logical sequence (a node-to-root walk in a search tree). Paths
share physical blocks; forking copies a block table (``O(n / S)`` host work,
no device memory traffic). The first write into a shared, partially filled
block copies that one block (copy-on-write). Freeing a path drops one
reference per block; blocks return to the pool when nobody uses them.

The manager plans; the model writes. :meth:`FractalCacheManager.reserve`
returns a ``slot_mapping`` tensor the attention layer scatters K/V into, the
same contract vLLM and FlashInfer use, so FractalCache can sit under a real
attention kernel. :meth:`to_paged_indices` exports FlashInfer's paged format
and :meth:`shared_prefix_blocks` finds the common prefix for cascade
(shared-prefix) attention.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from mlsr.fractal_cache.config import FractalCacheConfig
from mlsr.fractal_cache.pool import BlockPool, PoolExhaustedError


@dataclass
class CachePath:
    path_id: str
    block_table: list[int] = field(default_factory=list)
    num_tokens: int = 0
    parent_id: str | None = None
    children: set[str] = field(default_factory=set)


class FractalCacheManager:
    """Thread-safe owner of paths and the block pool for one (TP, PP) rank."""

    def __init__(self, config: FractalCacheConfig) -> None:
        self.config = config
        self.pool = BlockPool(config)
        self._paths: dict[str, CachePath] = {}
        self._lock = threading.RLock()
        self._ids = itertools.count()

    # ---------------------------------------------------------------- paths

    def __contains__(self, path_id: str) -> bool:
        return path_id in self._paths

    def path(self, path_id: str) -> CachePath:
        try:
            return self._paths[path_id]
        except KeyError:
            raise KeyError(f"Unknown path '{path_id}'") from None

    def create(self, path_id: str | None = None) -> str:
        """Create an empty root path. Blocks are allocated lazily on first reserve."""
        with self._lock:
            pid = path_id or f"path-{next(self._ids)}"
            if pid in self._paths:
                raise ValueError(f"Path '{pid}' already exists")
            self._paths[pid] = CachePath(pid)
            return pid

    def fork(self, parent_id: str, child_id: str | None = None) -> str:
        """Zero-copy fork: share every parent block, bump reference counts."""
        with self._lock:
            parent = self.path(parent_id)
            cid = child_id or f"{parent_id}/{next(self._ids)}"
            if cid in self._paths:
                raise ValueError(f"Path '{cid}' already exists")
            self.pool.retain(parent.block_table)
            self._paths[cid] = CachePath(cid, list(parent.block_table), parent.num_tokens, parent_id=parent_id)
            parent.children.add(cid)
            return cid

    def fork_many(self, parent_id: str, n: int) -> list[str]:
        with self._lock:
            return [self.fork(parent_id) for _ in range(n)]

    def free(self, path_id: str) -> int:
        """Release a path. Returns how many physical blocks went back to the pool."""
        with self._lock:
            path = self._paths.pop(path_id, None)
            if path is None:
                return 0
            if path.parent_id in self._paths:
                self._paths[path.parent_id].children.discard(path_id)
            for child in path.children:
                if child in self._paths:
                    self._paths[child].parent_id = None
            return self.pool.release(path.block_table)

    def free_subtree(self, path_id: str) -> int:
        """Release a path and all of its descendants (prune a search subtree)."""
        with self._lock:
            freed = 0
            for child in list(self.path(path_id).children):
                if child in self._paths:
                    freed += self.free_subtree(child)
            return freed + self.free(path_id)

    @contextmanager
    def branch(self, parent_id: str, n: int) -> Iterator[list[str]]:
        """Fork ``n`` children; free whichever are still alive on exit."""
        children = self.fork_many(parent_id, n)
        try:
            yield children
        finally:
            for c in children:
                if c in self._paths:
                    self.free_subtree(c)

    # ------------------------------------------------------- slot planning

    def reserve(self, path_id: str, num_tokens: int) -> torch.Tensor:
        """Reserve slots for ``num_tokens`` new tokens and return their slot mapping."""
        return self.reserve_batch({path_id: num_tokens})

    def reserve_batch(self, requests: Mapping[str, int]) -> torch.Tensor:
        """Reserve slots for several paths at once.

        Copy-on-write for every shared tail block in the batch is issued as one
        batched device copy. Returns an int64 slot mapping on the pool device,
        ordered by ``requests`` iteration order then token order.
        """
        S = self.config.block_size
        slots: list[int] = []
        cow_src: list[int] = []
        cow_dst: list[int] = []
        with self._lock:
            # Size the whole batch first so a failure leaves no partial state.
            need = 0
            for pid, n in requests.items():
                p = self.path(pid)
                need += -(-(p.num_tokens + n) // S) - len(p.block_table)
                if n > 0 and p.num_tokens % S and self.pool.is_shared(p.block_table[-1]):
                    need += 1
            if need > self.pool.num_free:
                raise PoolExhaustedError(f"Batch needs {need} blocks, {self.pool.num_free} free")

            for pid, n in requests.items():
                if n <= 0:
                    continue
                p = self._paths[pid]
                off = p.num_tokens % S
                if off and self.pool.is_shared(p.block_table[-1]):
                    (new,) = self.pool.allocate(1)
                    cow_src.append(p.block_table[-1])
                    cow_dst.append(new)
                    self.pool.release([p.block_table[-1]])
                    p.block_table[-1] = new
                total = p.num_tokens + n
                missing = -(-total // S) - len(p.block_table)
                p.block_table.extend(self.pool.allocate(missing))
                for t in range(p.num_tokens, total):
                    slots.append(p.block_table[t // S] * S + t % S)
                p.num_tokens = total

            self.pool.copy_blocks(cow_src, cow_dst)
        return torch.tensor(slots, dtype=torch.long).to(self.pool.kv.device, non_blocking=True)

    # ------------------------------------------------------------- data

    def write(self, slot_mapping: torch.Tensor, kv: torch.Tensor) -> None:
        """Scatter ``kv`` of shape ``[local_layers, tokens, *per_token_shape]``."""
        self.pool.write(slot_mapping, kv)

    def append(self, path_id: str, kv: torch.Tensor) -> None:
        """Reserve and write in one call (convenience for tests and benchmarks)."""
        self.write(self.reserve(path_id, kv.shape[1]), kv)

    def slot_mapping(self, path_id: str) -> torch.Tensor:
        S = self.config.block_size
        with self._lock:
            p = self.path(path_id)
            idx = [p.block_table[t // S] * S + t % S for t in range(p.num_tokens)]
        return torch.tensor(idx, dtype=torch.long).to(self.pool.kv.device, non_blocking=True)

    def gather(self, path_id: str) -> torch.Tensor:
        """Materialise a path's KV as ``[local_layers, tokens, *per_token_shape]``."""
        return self.pool.gather(self.slot_mapping(path_id))

    # ----------------------------------------------- attention-kernel export

    def to_paged_indices(self, path_ids: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """FlashInfer paged-KV metadata: ``(kv_indptr, kv_indices, kv_last_page_len)`` (int32)."""
        S = self.config.block_size
        indptr = [0]
        indices: list[int] = []
        last: list[int] = []
        with self._lock:
            for pid in path_ids:
                p = self.path(pid)
                indices.extend(p.block_table)
                indptr.append(len(indices))
                last.append(((p.num_tokens - 1) % S) + 1 if p.num_tokens else 0)
        dev = self.pool.kv.device

        def t(x: list[int]) -> torch.Tensor:
            return torch.tensor(x, dtype=torch.int32).to(dev, non_blocking=True)

        return t(indptr), t(indices), t(last)

    def shared_prefix_blocks(self, path_ids: Sequence[str]) -> list[int]:
        """Longest common prefix of *full* blocks across ``path_ids``.

        Feed this to a cascade / shared-prefix attention kernel: the prefix is
        read once for the whole group instead of once per branch.
        """
        S = self.config.block_size
        with self._lock:
            tables = [self.path(p).block_table[: self.path(p).num_tokens // S] for p in path_ids]
        prefix: list[int] = []
        for column in zip(*tables):
            if len(set(column)) != 1:
                break
            prefix.append(column[0])
        return prefix

    # ------------------------------------------------------------- stats

    def memory_stats(self) -> dict[str, Any]:
        """Exact (not estimated) physical vs. logical usage."""
        with self._lock:
            logical_blocks = sum(len(p.block_table) for p in self._paths.values())
            logical_tokens = sum(p.num_tokens for p in self._paths.values())
        physical = self.pool.num_used
        bpb = self.config.bytes_per_block
        return {
            "paths": len(self._paths),
            "logical_tokens": logical_tokens,
            "logical_blocks": logical_blocks,
            "physical_blocks": physical,
            "free_blocks": self.pool.num_free,
            "physical_gib": physical * bpb / 2**30,
            "unshared_gib": logical_blocks * bpb / 2**30,
            "sharing_ratio": logical_blocks / physical if physical else 1.0,
            **self.pool.counters,
        }
