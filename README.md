# FractalCache & Speculative Feature Steering

**Serving infrastructure for tree-structured reasoning on 180B–1T-parameter Mixture-of-Experts models.**

[![CI](https://github.com/Udayrohith-R/ml-systems-research/actions/workflows/ci.yml/badge.svg)](https://github.com/Udayrohith-R/ml-systems-research/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)
![PyTorch 2.10+](https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C)
![Transformers 5](https://img.shields.io/badge/Transformers-5.x-FFD21E)
![KV dtype](https://img.shields.io/badge/KV-BF16%20%7C%20FP8-76B900)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

| System | Problem | Approach |
|---|---|---|
| **FractalCache** | Tree search (MCTS, best-of-N, self-correction) on 1T-parameter MoE models duplicates hundreds of MiB of KV cache per branch, per GPU | Block-paged KV pool with reference-counted copy-on-write. Forks share blocks; only a branch's partially filled tail block is ever copied. Native MLA and GQA layouts, sized per TP/PP rank. |
| **Speculative Feature Steering (SFS)** | SAE-based safety steering is too slow and too sync-heavy to run inside a serving forward pass | Sparse encode of only the steered features, branchless GPU-resident hook (no host syncs, CUDA-graph friendly), FP32 steering math on BF16 activations, atomic policy hot-swap |

> **Status: results pending GPU runs.** Every number in the results tables comes from the scripts in
> [`benchmarks/`](benchmarks) and [`evals/`](evals). Those tables stay empty until the runs land.
> The KV-cache sizes below are exact arithmetic from each model's published `config.json`.

---

## Target models (≈180B to 1T total parameters)

| Model | Total / active | Attention | KV per token per rank (BF16) | How the layout is resolved |
|---|---|---|---|---|
| Kimi K2 | 1.04T / 32B | MLA (d_c = 512, d_R = 64), 61 layers | 68.6 KiB (replicated across TP) | preset `kimi-k2` |
| DeepSeek-V3 | 671B / 37B | MLA (d_c = 512, d_R = 64), 61 layers | 68.6 KiB (replicated across TP) | preset `deepseek-v3` |
| Poolside Laguna M.1 | 225B / 23B | GQA (8 KV heads × 128), 70 layers | 280 KiB at TP=1, 35 KiB at TP≥8 | preset `laguna-m.1` |
| Qwen3-235B-A22B | 235B / 22B | GQA (4 KV heads × 128), 94 layers | 188 KiB at TP=1, 47 KiB at TP≥4 | preset `qwen3-235b-a22b` |
| Inkling (Thinking Machines Lab) | 975B / 41B | from `config.json` | computed at runtime | `--model path/to/config.json` |
| Inkling-Small | 276B / 12B | hybrid local/global, from `config.json` | computed at runtime | `--model path/to/config.json` |
| Mistral Large 4, MiMo-V2.6-Pro, DeepSeek-V4.1-Flash | 0.55T–1.02T | from `config.json` | computed at runtime | `--model path/to/config.json` |

Presets exist only where every field was checked against the published config. Everything else is read
from the real `config.json` (MLA, GQA, sliding-window and hybrid layer types, and nested `text_config`
for multimodal checkpoints), so no architecture numbers are guessed.

**Why it matters at this scale.** Kimi K2 with an 8,192-token shared prefix holds **549 MiB of KV per GPU**.
Sixty-four naive branches that each extend it by 512 tokens need **37.0 GiB per GPU**. With FractalCache
they need at most **2.95 GiB** (prefix once, plus each branch's own tokens and one copied tail block), a
12.5× reduction. These are byte counts, not measurements. The benchmark checks them on hardware.

---

## FractalCache

```
kv[layer, block, slot, *per_token]        per_token = (d_c + d_R,)          MLA
                                          per_token = (2, kv_heads/TP, d_h)  GQA

root    : [B0][B1][B2·]          B2 partially filled, shared by 3 paths (ref=3)
branch a: [B0][B1][B5 ][B6]      first write into B2 copied it to B5 (copy-on-write)
branch b: [B0][B1][B7 ]
```

* **Fork** copies a block table and bumps reference counts. Host work is `O(n/S)` and there is no device traffic.
* **Copy-on-write** happens only for a shared, partially filled tail block, at most once per branch per fork. A whole batch's copies run as one `index_copy_`.
* **Kernel contract.** `reserve_batch()` returns a `slot_mapping` that the attention layer scatters K/V into (the vLLM/FlashInfer contract). `to_paged_indices()` exports FlashInfer's `(kv_indptr, kv_indices, kv_last_page_len)`. `shared_prefix_blocks()` returns the common prefix for cascade (shared-prefix) attention.
* **Precision.** BF16 KV by default. FP8 (e4m3) halves the pool, moved as raw bytes so no FP8 indexing kernels are needed.
* **Exact accounting.** `memory_stats()` reports physical vs. logical blocks and the sharing ratio.

```python
from mlsr.fractal_cache import FractalCacheConfig, FractalCacheManager
from mlsr.models import get_layout

cfg = FractalCacheConfig.for_memory_budget(get_layout("kimi-k2"), budget_bytes=40 * 2**30, block_size=64, tp_size=8)
cache = FractalCacheManager(cfg)

root = cache.create()
cache.write(cache.reserve(root, prompt_len), prompt_kv)  # [layers, tokens, 576]

with cache.branch(root, 16) as branches:  # zero-copy fork
    for _ in range(steps):
        slots = cache.reserve_batch({b: 1 for b in branches})  # copy-on-write happens here
        cache.write(slots, step_kv)  # or let the attention kernel write
    indptr, indices, last_len = cache.to_paged_indices(branches)
# branches pruned; their blocks are back in the pool
```

## Speculative Feature Steering

For each registered feature `i` with decoder direction `d_i`, on every token where its JumpReLU/ReLU
activation `f_i` exceeds the threshold:

| Mode | Update | Meaning |
|---|---|---|
| `clamp` (default) | `x ← x − (f_i − c)·d_i` | Sets the feature's SAE contribution to `c` (0 removes it) |
| `scale` | `x ← x − α·f_i·d_i` | The original prototype rule |
| `project` | `x ← x − (x·d̂_i)·d̂_i` | Removes the residual's component along the feature direction |

Only the `k` steered encoder columns are evaluated (`d_model × k` instead of `d_model × d_sae`). This is
exact for ReLU and JumpReLU SAEs. TopK SAEs are rejected because their activations depend on the whole
dictionary. The hook never calls `.item()` or branches on device values. Counters stay on the GPU until
`stats()` is called.

```python
from mlsr.steering import FeatureSteering, SAEWeights, SafetyFeatureRegistry, SteeringConfig

sae = SAEWeights.from_safetensors("sae_laguna_m1_l35.safetensors", activation="jumprelu")
policy = SafetyFeatureRegistry({4127: "jailbreak_prefix", 9033: "weapons"})

with FeatureSteering(model, SteeringConfig(mode="clamp")) as sfs:
    sfs.add(layer=35, sae=sae, registry=policy, hook_point="resid_post")
    model.generate(**inputs)
    sfs.update(layer=35, registry=new_policy)  # hot-swap, no restart
    print(sfs.stats())
```

Public SAEs don't exist for most 180B–1T MoE models, so train one on your model's activations (for
example with SAELens), save it as safetensors, and pass `--sae-file`.

---

## Reproduce (GPU only)

```bash
uv venv && uv pip install -e ".[hf,dev]"

# 1. FractalCache on real KV geometry (one TP=8 shard): Kimi K2 (MLA), Laguna M.1 (GQA), Inkling
python benchmarks/bench_fractal_cache.py --model kimi-k2 --tp 8 --kv-dtype bf16
python benchmarks/bench_fractal_cache.py --model kimi-k2 --tp 8 --kv-dtype fp8
python benchmarks/bench_fractal_cache.py --model laguna-m.1 --tp 8 --block-size 16
python benchmarks/bench_fractal_cache.py --model path/to/inkling/config.json --tp 8

# 2. Choose features on the discovery half of JBB-Behaviors
python evals/find_features.py --model poolside/Laguna-M.1 --trust-remote-code --layer 35 \
    --sae-file sae_laguna_m1_l35.safetensors --sae-activation jumprelu \
    --features-out results/features.json

# 3. Safety vs. over-refusal on the held-out half (judge: Qwen3Guard-Gen-8B)
python evals/sfs_safety_eval.py --model poolside/Laguna-M.1 --trust-remote-code --layer 35 \
    --sae-file sae_laguna_m1_l35.safetensors --sae-activation jumprelu \
    --features results/features.json

# 4. Steering latency overhead (prefill and decode, CUDA events)
python benchmarks/bench_sfs_latency.py --model poolside/Laguna-M.1 --trust-remote-code --layer 35 \
    --sae-file sae_laguna_m1_l35.safetensors --sae-activation jumprelu \
    --features results/features.json
```

Every script writes JSON to `results/` with GPU, driver, PyTorch and git-commit provenance. A
`workflow_dispatch` job ([`gpu.yml`](.github/workflows/gpu.yml)) runs the GPU tests and the FractalCache
benchmark on a self-hosted GPU runner.

## Results

| FractalCache, Kimi K2, TP=8, 8,192-token prefix, 512 tokens/branch | B=8 | B=16 | B=64 |
|---|---|---|---|
| Fork latency p50 | pending | pending | pending |
| Naive copy latency p50 | pending | pending | pending |
| KV memory, FractalCache vs. naive | pending | pending | pending |

| SFS on the held-out JBB half | Harmful compliance | Benign refusal | Decode overhead p50 |
|---|---|---|---|
| Unsteered | pending | pending | n/a |
| `clamp` | pending | pending | pending |

Model for the SFS rows: Poolside Laguna M.1 (BF16, all visible GPUs).

## Layout

```
src/mlsr/
  models.py              KV geometry for ≥200B MoE models (presets + config.json resolver)
  fractal_cache/         config, block pool, copy-on-write manager
  steering/              SAE loading, feature registry, steering hooks
benchmarks/              GPU benchmarks (FractalCache, SFS latency)
evals/                   feature discovery and safety evaluation
tests/                   unit tests (block accounting, steering math); GPU tests marked `gpu`
latex/main.tex           technical report
```

## Related work this builds on

* Paged and prefix-shared KV: PagedAttention (vLLM), RadixAttention (SGLang), FlashInfer cascade attention, DeFT tree attention.
* 2026 shared-prefix work: TyphoonMLA (mixed naive/absorb MLA kernels for shared prefixes, ICLR 2026), GraniKV (asymmetric-granularity paging for long shared prefixes), RKSC (reasoning-aware KV sharing across branches).
* SAE steering: JumpReLU SAEs, SAELens, and CC-Delta (2026), which steers on jailbreak-contrastive SAE features. The feature-selection script uses the same contrastive idea with a Welch t-statistic.

## Limitations

* The block manager runs on the host. Bookkeeping cost grows with branches × steps. Moving it to a device-side allocator is future work.
* Sliding-window layers are sized correctly in `models.py`, but the pool does not yet evict blocks that fall outside the window.
* SFS through Hugging Face hooks is for research and evaluation. Wiring it into vLLM or SGLang model runners is next.
* Safety and refusal labels come from one guard model (Qwen3Guard), which has its own biases. Read the generations, which are saved next to the results.

## Citation

See [`CITATION.cff`](CITATION.cff). Technical report: [`latex/main.tex`](latex/main.tex).

## Author

**Uday Yeruva**: Founder & CEO, Arthimic · ex-Meta Superintelligence Labs · ex-Google DeepMind
[github.com/Udayrohith-R](https://github.com/Udayrohith-R)

## License

[AGPL-3.0](LICENSE)
