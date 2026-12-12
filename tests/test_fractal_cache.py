"""Block accounting and copy-on-write correctness."""

import pytest
import torch

from mlsr.fractal_cache import FractalCacheConfig, FractalCacheManager, PoolExhaustedError
from mlsr.models import AttentionKind, KVLayout

TINY_MLA = KVLayout(name="tiny-mla", attention=AttentionKind.MLA, num_layers=3, kv_lora_rank=6, rope_head_dim=2)
TINY_GQA = KVLayout(name="tiny-gqa", attention=AttentionKind.GQA, num_layers=2, num_kv_heads=2, head_dim=4)


def make(layout=TINY_MLA, blocks=32, S=4, dtype=torch.bfloat16, device="cpu"):
    return FractalCacheManager(
        FractalCacheConfig(layout=layout, num_blocks=blocks, block_size=S, dtype=dtype, device=device)
    )


def kv(m, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = m.config
    return torch.randn((c.num_local_layers, n, *c.per_token_shape), generator=g).to(c.dtype).to(c.device)


@pytest.mark.parametrize("layout", [TINY_MLA, TINY_GQA])
def test_roundtrip(layout):
    m = make(layout)
    p = m.create()
    data = kv(m, 10)
    m.append(p, data)
    assert torch.equal(m.gather(p), data)
    assert m.memory_stats()["physical_blocks"] == 3


def test_fork_is_zero_copy():
    m = make()
    root = m.create()
    m.append(root, kv(m, 10))
    used = m.pool.num_used
    kids = m.fork_many(root, 8)
    assert m.pool.num_used == used
    assert m.memory_stats()["sharing_ratio"] == pytest.approx(9.0)
    assert all(m.path(k).num_tokens == 10 for k in kids)


def test_copy_on_write_isolates_branches():
    m = make()
    root = m.create()
    prefix = kv(m, 6)  # 1 full block + 2 tokens in a shared partial block
    m.append(root, prefix)
    a, b = m.fork_many(root, 2)
    ext_a, ext_b = kv(m, 3, seed=1), kv(m, 3, seed=2)
    m.append(a, ext_a)
    m.append(b, ext_b)
    assert torch.equal(m.gather(root), prefix)
    assert torch.equal(m.gather(a), torch.cat([prefix, ext_a], dim=1))
    assert torch.equal(m.gather(b), torch.cat([prefix, ext_b], dim=1))
    assert m.pool.counters["cow_blocks"] == 2
    # Full prefix block is still shared by all three paths.
    assert m.path(a).block_table[0] == m.path(root).block_table[0]


def test_full_block_boundary_needs_no_copy():
    m = make()
    root = m.create()
    m.append(root, kv(m, 8))  # exactly 2 full blocks
    (a,) = m.fork_many(root, 1)
    m.append(a, kv(m, 1))
    assert m.pool.counters["cow_blocks"] == 0


def test_free_returns_blocks_and_prunes_subtrees():
    m = make()
    root = m.create()
    m.append(root, kv(m, 6))
    with m.branch(root, 4) as kids:
        for k in kids:
            m.append(k, kv(m, 5))
            grandkid = m.fork(k)
            m.append(grandkid, kv(m, 2))
    m.free(root)
    assert m.pool.num_used == 0
    assert m.memory_stats()["paths"] == 0


def test_double_free_detected():
    m = make()
    p = m.create()
    m.append(p, kv(m, 2))
    blocks = list(m.path(p).block_table)
    m.free(p)
    with pytest.raises(RuntimeError, match="Double free"):
        m.pool.release(blocks)


def test_batch_reserve_is_all_or_nothing():
    m = make(blocks=4)
    a, b = m.create(), m.create()
    with pytest.raises(PoolExhaustedError):
        m.reserve_batch({a: 8, b: 12})
    assert m.pool.num_used == 0
    assert m.path(a).num_tokens == 0


def test_paged_indices_and_shared_prefix():
    m = make()
    root = m.create()
    m.append(root, kv(m, 9))  # 2 full blocks + 1 token
    a, b = m.fork_many(root, 2)
    m.append(a, kv(m, 2))
    m.append(b, kv(m, 5))
    indptr, indices, last = m.to_paged_indices([a, b])
    assert indptr.tolist() == [0, 3, 7]  # 11 tokens -> 3 blocks, 14 tokens -> 4 blocks
    assert last.tolist() == [3, 2]
    assert indices.dtype == torch.int32
    assert m.shared_prefix_blocks([a, b]) == m.path(root).block_table[:2]


def test_fp8_pool():
    m = make(dtype=torch.float8_e4m3fn)
    root = m.create()
    data = kv(m, 7)
    m.append(root, data)
    (a,) = m.fork_many(root, 1)
    m.append(a, kv(m, 2, seed=3))
    assert torch.equal(m.gather(root).view(torch.uint8), data.view(torch.uint8))


@pytest.mark.gpu
def test_cuda_roundtrip_bf16():
    m = make(device="cuda")
    root = m.create()
    data = kv(m, 33)
    m.append(root, data)
    kids = m.fork_many(root, 4)
    for i, k in enumerate(kids):
        m.append(k, kv(m, 3, seed=i + 1))
    torch.cuda.synchronize()
    assert torch.equal(m.gather(root), data)
