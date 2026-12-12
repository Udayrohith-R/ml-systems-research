"""FractalCache vs. naive per-branch KV copies, on the real KV geometry of a large MoE model.

GPU-only. No model weights are loaded: the KV pool for one (TP, PP) rank is
allocated with the exact per-token shape of the chosen model, so the numbers
transfer to a real deployment of that model at that parallelism.

Example (Kimi K2 on 8xH200, TP=8, BF16 KV)::

    python benchmarks/bench_fractal_cache.py --model kimi-k2 --tp 8 \
        --prefix-tokens 8192 --branch-tokens 512 --branches 4 8 16 32 64

Any >=200B model without a preset::

    python benchmarks/bench_fractal_cache.py --model path/to/config.json --tp 8
"""

from __future__ import annotations

import argparse
import time

import torch

from mlsr.bench_utils import cuda_time_ms, env_info, require_cuda, save_json, summarize
from mlsr.fractal_cache import FractalCacheConfig, FractalCacheManager
from mlsr.models import get_layout

DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}


def run(args: argparse.Namespace) -> dict:
    require_cuda()
    layout = get_layout(args.model)
    dtype = DTYPES[args.kv_dtype]
    device = torch.device("cuda")
    results: dict = {
        "benchmark": "fractal_cache",
        "model": layout.name,
        "layout": {"attention": layout.attention.value, "num_layers": layout.num_layers},
        "params": vars(args),
        "env": env_info(),
        "rows": [],
    }

    for B in args.branches:
        need_tokens = args.prefix_tokens + B * (args.branch_tokens + args.block_size)
        cfg = FractalCacheConfig(
            layout=layout,
            num_blocks=-(-need_tokens // args.block_size) + B + 8,
            block_size=args.block_size,
            dtype=dtype,
            device=device,
            tp_size=args.tp,
            pp_size=args.pp,
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mgr = FractalCacheManager(cfg)
        L, shape = cfg.num_local_layers, cfg.per_token_shape
        root = mgr.create("root")
        mgr.append(root, torch.randn((L, args.prefix_tokens, *shape), device=device, dtype=torch.bfloat16))
        torch.cuda.synchronize()

        # --- fork latency: host bookkeeping + device (none expected) -----------
        fork_ms = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            kids = mgr.fork_many(root, B)
            torch.cuda.synchronize()
            fork_ms.append((time.perf_counter() - t0) * 1e3)
            for k in kids:
                mgr.free(k)

        # --- naive baseline: materialise one private copy per branch -------------
        prefix = mgr.gather(root)
        torch.cuda.synchronize()

        def naive(p: torch.Tensor = prefix, n: int = B) -> None:
            [p.clone() for _ in range(n)]

        naive_ms = cuda_time_ms(naive, warmup=2, iters=args.iters)
        del prefix
        torch.cuda.empty_cache()

        # --- branch decode: every branch appends one token per step ---------------
        kids = mgr.fork_many(root, B)
        step_kv = torch.randn((L, B, *shape), device=device, dtype=torch.bfloat16)
        step_ms = []
        for _ in range(args.branch_tokens):
            # Wall time with a sync: includes host bookkeeping, which is the real cost here.
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            slots = mgr.reserve_batch({k: 1 for k in kids})
            mgr.write(slots, step_kv)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t0) * 1e3)

        stats = mgr.memory_stats()
        bpt = cfg.bytes_per_block / cfg.block_size
        naive_bytes = (args.prefix_tokens + B * (args.prefix_tokens + args.branch_tokens)) * bpt
        row = {
            "branches": B,
            "fork_ms": summarize(fork_ms),
            "naive_copy_ms": summarize(naive_ms),
            "append_step_ms": summarize(step_ms),
            "physical_gib": round(stats["physical_gib"], 4),
            "naive_gib": round(naive_bytes / 2**30, 4),
            "memory_saving_x": round(naive_bytes / 2**30 / stats["physical_gib"], 2),
            "cow_blocks": stats["cow_blocks"],
            "peak_cuda_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        }
        results["rows"].append(row)
        print(
            f"B={B:>3}  fork p50 {row['fork_ms']['p50']:.3f} ms | naive copy p50 {row['naive_copy_ms']['p50']:.2f} ms"
            f" | step p50 {row['append_step_ms']['p50']:.3f} ms | mem {row['physical_gib']:.2f} vs"
            f" {row['naive_gib']:.2f} GiB ({row['memory_saving_x']}x)"
        )
        del mgr, step_kv
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="kimi-k2", help="preset name or path to config.json")
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--kv-dtype", choices=sorted(DTYPES), default="bf16")
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--prefix-tokens", type=int, default=8192)
    p.add_argument("--branch-tokens", type=int, default=512)
    p.add_argument("--branches", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    res = run(args)
    name = str(args.model).replace("/", "_").replace(".json", "")
    save_json(res, args.out or f"results/fractal_cache_{name}_tp{args.tp}_{args.kv_dtype}.json")


if __name__ == "__main__":
    main()
