"""Sparse autoencoder weights and loaders.

Only the pieces steering needs: encoder/decoder matrices, biases, the
activation rule, and a way to slice out a small feature subset in FP32.
SAEs are loaded from a plain safetensors file (the usual route for the
180B-1T MoE models this repo targets, which need SAEs trained in-house) or
from any SAELens release.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

Activation = Literal["relu", "jumprelu", "topk"]


@dataclass
class FeatureSubset:
    """The slice of an SAE needed to steer ``len(indices)`` features, in FP32."""

    indices: torch.Tensor  # [k] long
    W_enc: torch.Tensor  # [d_model, k]
    b_enc: torch.Tensor  # [k]  (b_dec already folded in)
    W_dec: torch.Tensor  # [k, d_model]
    threshold: torch.Tensor | None  # [k] for JumpReLU
    input_scale: float

    @property
    def unit_dirs(self) -> torch.Tensor:
        return self.W_dec / self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8)


@dataclass
class SAEWeights:
    W_enc: torch.Tensor  # [d_model, d_sae]
    b_enc: torch.Tensor  # [d_sae]
    W_dec: torch.Tensor  # [d_sae, d_model]
    b_dec: torch.Tensor | None = None  # [d_model]
    threshold: torch.Tensor | None = None  # [d_sae], JumpReLU only
    activation: Activation = "relu"
    k: int | None = None  # TopK only
    apply_b_dec_to_input: bool = False
    input_scale: float = 1.0  # multiply model activations by this before encoding
    meta: dict[str, Any] | None = None

    @property
    def d_model(self) -> int:
        return int(self.W_enc.shape[0])

    @property
    def d_sae(self) -> int:
        return int(self.W_enc.shape[1])

    # ------------------------------------------------------------ encoding

    def _effective_bias(self) -> torch.Tensor:
        b = self.b_enc.float()
        if self.apply_b_dec_to_input and self.b_dec is not None:
            b = b - self.b_dec.float() @ self.W_enc.float()
        return b

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Full encode in FP32: ``[..., d_model] -> [..., d_sae]``."""
        pre = (x.float() * self.input_scale) @ self.W_enc.float() + self._effective_bias()
        if self.activation == "jumprelu":
            assert self.threshold is not None
            return pre * (pre > self.threshold.float())
        f = torch.relu(pre)
        if self.activation == "topk":
            assert self.k is not None
            vals, idx = f.topk(self.k, dim=-1)
            f = torch.zeros_like(f).scatter_(-1, idx, vals)
        return f

    def subset(self, indices: list[int], device: torch.device | str) -> FeatureSubset:
        """Slice ``indices`` out of the SAE for sparse encoding.

        Exact for ReLU and JumpReLU SAEs, whose per-feature activation does
        not depend on other features. TopK SAEs are rejected: their activation
        depends on the whole dictionary, so use :meth:`encode` instead.
        """
        if self.activation == "topk":
            raise ValueError("Sparse encoding is not exact for TopK SAEs; use full encode.")
        idx = torch.as_tensor(sorted(set(indices)), dtype=torch.long)
        if idx.numel() and (idx.min() < 0 or idx.max() >= self.d_sae):
            raise IndexError(f"Feature index out of range for d_sae={self.d_sae}")
        thr = self.threshold.float()[idx].to(device) if self.threshold is not None else None
        return FeatureSubset(
            indices=idx.to(device),
            W_enc=self.W_enc.float()[:, idx].contiguous().to(device),
            b_enc=self._effective_bias()[idx].to(device),
            W_dec=self.W_dec.float()[idx].contiguous().to(device),
            threshold=thr,
            input_scale=self.input_scale,
        )

    # ------------------------------------------------------------- loaders

    @classmethod
    def from_saelens(cls, release: str, sae_id: str, device: str = "cpu") -> SAEWeights:
        """Load an SAE from any SAELens release by ``release`` and ``sae_id``."""
        from sae_lens import SAE  # optional dependency

        loaded = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
        sae = loaded[0] if isinstance(loaded, tuple) else loaded
        cfg = sae.cfg
        arch_attr = getattr(cfg, "architecture", "standard")
        arch = str(arch_attr() if callable(arch_attr) else arch_attr).lower()
        activation: Activation = "jumprelu" if "jumprelu" in arch else "topk" if "topk" in arch else "relu"
        meta = getattr(cfg, "metadata", None)

        def opt(name: str) -> torch.Tensor | None:
            t = getattr(sae, name, None)
            return t.detach() if isinstance(t, torch.Tensor) else None

        return cls(
            W_enc=sae.W_enc.detach(),
            b_enc=sae.b_enc.detach(),
            W_dec=sae.W_dec.detach(),
            b_dec=opt("b_dec"),
            threshold=opt("threshold"),
            activation=activation,
            k=getattr(cfg, "k", None),
            apply_b_dec_to_input=bool(getattr(cfg, "apply_b_dec_to_input", False)),
            meta={
                "release": release,
                "sae_id": sae_id,
                "hook_name": getattr(meta, "hook_name", getattr(cfg, "hook_name", None)),
            },
        )

    @classmethod
    def from_safetensors(cls, path: str | Path, activation: Activation = "relu", **kwargs: Any) -> SAEWeights:
        """Load ``W_enc``, ``b_enc``, ``W_dec`` and optional ``b_dec``/``threshold`` tensors."""
        from safetensors.torch import load_file

        t = load_file(str(path))
        return cls(
            W_enc=t["W_enc"],
            b_enc=t["b_enc"],
            W_dec=t["W_dec"],
            b_dec=t.get("b_dec"),
            threshold=t.get("threshold"),
            activation=activation,
            **kwargs,
        )
