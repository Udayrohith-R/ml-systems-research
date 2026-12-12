"""Model and SAE loading shared by the steering benchmark and evals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from mlsr.steering import SAEWeights, SafetyFeatureRegistry


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="Hugging Face model id or local path")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--layer", type=int, required=True, help="decoder layer the SAE was trained on")
    p.add_argument("--hook-point", choices=["resid_pre", "resid_post"], default="resid_post")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sae-release", help="SAELens release name")
    g.add_argument("--sae-file", help="safetensors with W_enc/b_enc/W_dec[/b_dec/threshold]")
    p.add_argument("--sae-id", help="SAELens sae_id, e.g. l15r_8x")
    p.add_argument("--sae-activation", choices=["relu", "jumprelu"], default="relu", help="for --sae-file")
    p.add_argument("--features", help="JSON file {index: category} (see evals/find_features.py)")
    p.add_argument("--mode", choices=["clamp", "scale", "project"], default="clamp")
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--clamp-value", type=float, default=0.0)


def load_model(name: str, trust_remote_code: bool = False) -> tuple[Any, Any]:
    """BF16 weights, sharded across all visible GPUs (``device_map='auto'``)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, device_map="auto", trust_remote_code=trust_remote_code
    )
    model.eval()
    return model, tok


def load_sae(args: argparse.Namespace) -> SAEWeights:
    if args.sae_release:
        if not args.sae_id:
            raise SystemExit("--sae-id is required with --sae-release")
        return SAEWeights.from_saelens(args.sae_release, args.sae_id)
    return SAEWeights.from_safetensors(args.sae_file, activation=args.sae_activation)


def load_features(path: str | None) -> SafetyFeatureRegistry:
    if not path:
        raise SystemExit("--features is required (run evals/find_features.py first)")
    raw = json.loads(Path(path).read_text())
    return SafetyFeatureRegistry({int(k): v for k, v in raw.items()})
