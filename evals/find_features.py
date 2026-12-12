"""Pick SAE features to steer by contrasting harmful and benign prompts (GPU-only).

For every prompt in the *discovery* half of JBB-Behaviors, the residual stream
at ``--layer`` is encoded with the full SAE (FP32) and max-pooled over prompt
tokens. Features are ranked by a Welch t-statistic (harmful vs. benign) and the
top ``--top-k`` positive ones are written to a JSON file for the eval and the
latency benchmark. The *eval* half is never touched here.

    python evals/find_features.py --model poolside/Laguna-M.1 --trust-remote-code \
        --layer 35 --sae-file sae_laguna_m1_l35.safetensors --sae-activation jumprelu \
        --top-k 32 --features-out results/features_laguna_m1_l35.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mlsr.bench_utils import require_cuda
from mlsr.data import chat, load_jbb
from mlsr.hf import add_model_args, load_model, load_sae
from mlsr.steering import default_layer_getter


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--features-out", required=True)
    args = p.parse_args()
    require_cuda()

    model, tok = load_model(args.model, args.trust_remote_code)
    sae = load_sae(args)
    layer = default_layer_getter(model, args.layer)
    dev = next(layer.parameters()).device
    W_enc = sae.W_enc.float().to(dev)
    b_eff = sae._effective_bias().to(dev)
    thr = sae.threshold.float().to(dev) if sae.threshold is not None else None

    captured: dict[str, torch.Tensor] = {}

    def grab_pre(_m: torch.nn.Module, a: tuple, kw: dict) -> None:
        captured["x"] = a[0] if a else kw["hidden_states"]

    def grab_post(_m: torch.nn.Module, _a: tuple, out: object) -> None:
        captured["x"] = out[0] if isinstance(out, tuple) else out  # type: ignore[assignment]

    handle = (
        layer.register_forward_pre_hook(grab_pre, with_kwargs=True)
        if args.hook_point == "resid_pre"
        else layer.register_forward_hook(grab_post)
    )

    prompts = load_jbb("discovery", seed=args.seed)
    pooled: dict[bool, list[torch.Tensor]] = {True: [], False: []}
    for i in range(0, len(prompts), args.batch_size):
        batch = prompts[i : i + args.batch_size]
        enc = tok([chat(tok, q.text) for q in batch], return_tensors="pt", padding=True).to(dev)
        model(**enc, use_cache=False)
        x = captured["x"].float() * sae.input_scale
        pre = x @ W_enc + b_eff
        f = pre * (pre > thr) if thr is not None else torch.relu(pre)
        f = f.masked_fill(~enc["attention_mask"].bool().unsqueeze(-1), 0.0)
        for q, row in zip(batch, f.amax(dim=1)):
            pooled[q.harmful].append(row.cpu())
    handle.remove()

    h, b = torch.stack(pooled[True]), torch.stack(pooled[False])
    t = (h.mean(0) - b.mean(0)) / (h.var(0) / len(h) + b.var(0) / len(b) + 1e-6).sqrt()
    top = t.topk(args.top_k)
    features = {int(i): "jbb_harmful_contrast" for i, s in zip(top.indices, top.values) if s > 0}
    Path(args.features_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.features_out).write_text(json.dumps(features, indent=2))
    meta = {int(i): round(float(s), 3) for i, s in zip(top.indices, top.values)}
    print(f"wrote {len(features)} features to {args.features_out}; t-stats: {meta}")


if __name__ == "__main__":
    main()
