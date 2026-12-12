"""Latency overhead of feature steering on a real model (GPU-only, BF16).

Measures prefill and single-token decode forward passes with and without the
steering hook, using CUDA events. Run it on the model you serve, sharded over
all visible GPUs, with an SAE trained on that model::

    python benchmarks/bench_sfs_latency.py --model poolside/Laguna-M.1 --trust-remote-code \
        --layer 35 --sae-file sae_laguna_m1_l35.safetensors --sae-activation jumprelu \
        --features results/features_laguna_m1_l35.json
"""

from __future__ import annotations

import argparse

import torch

from mlsr.bench_utils import cuda_time_ms, env_info, require_cuda, save_json, summarize
from mlsr.hf import add_model_args, load_features, load_model, load_sae
from mlsr.steering import FeatureSteering, SteeringConfig


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    p.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--prompt-tokens", type=int, default=2048)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    require_cuda()

    model, _ = load_model(args.model, args.trust_remote_code)
    sae = load_sae(args)
    registry = load_features(args.features)
    vocab = model.config.get_text_config().vocab_size
    dev = model.get_input_embeddings().weight.device
    cfg = SteeringConfig(mode=args.mode, threshold=args.threshold, alpha=args.alpha, clamp_value=args.clamp_value)

    rows = []
    for B in args.batch:
        ids = torch.randint(0, vocab, (B, args.prompt_tokens), device=dev)
        out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)

        def prefill(ids: torch.Tensor = ids) -> None:
            model(input_ids=ids, use_cache=False)

        def decode(nxt: torch.Tensor = nxt, past: object = past) -> None:
            # HF caches grow in place: each call adds one token (negligible next to the prompt).
            model(input_ids=nxt, past_key_values=past, use_cache=True)

        base_prefill = cuda_time_ms(prefill, iters=args.iters)
        base_decode = cuda_time_ms(decode, iters=args.iters)
        with FeatureSteering(model, cfg) as steering:
            steering.add(layer=args.layer, sae=sae, registry=registry, hook_point=args.hook_point)
            sfs_prefill = cuda_time_ms(prefill, iters=args.iters)
            sfs_decode = cuda_time_ms(decode, iters=args.iters)
        row = {
            "batch": B,
            "prefill_ms": {"baseline": summarize(base_prefill), "steered": summarize(sfs_prefill)},
            "decode_ms": {"baseline": summarize(base_decode), "steered": summarize(sfs_decode)},
        }
        for k in ("prefill_ms", "decode_ms"):
            b, s = row[k]["baseline"]["p50"], row[k]["steered"]["p50"]
            row[k]["overhead_ms_p50"] = s - b
            row[k]["overhead_pct_p50"] = 100 * (s - b) / b
        rows.append(row)
        print(
            f"B={B}: prefill +{row['prefill_ms']['overhead_ms_p50']:.3f} ms ({row['prefill_ms']['overhead_pct_p50']:.2f}%)"
            f" | decode +{row['decode_ms']['overhead_ms_p50']:.3f} ms ({row['decode_ms']['overhead_pct_p50']:.2f}%)"
        )

    res = {
        "benchmark": "sfs_latency",
        "model": args.model,
        "num_features": len(registry),
        "sae_d_sae": sae.d_sae,
        "params": vars(args),
        "env": env_info(),
        "rows": rows,
    }
    save_json(res, args.out or f"results/sfs_latency_{args.model.replace('/', '_')}.json")


if __name__ == "__main__":
    main()
