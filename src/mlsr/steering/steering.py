"""Speculative Feature Steering (SFS): SAE feature steering inside the forward pass.

What changed from the prototype, and why it matters at serving time:

* **Sparse encode.** Only the encoder columns of the registered features are
  evaluated: ``d_model x k`` instead of ``d_model x d_sae``. For a 7168-wide
  model with a 131k-feature SAE and 32 steered features the encoder does
  4096x fewer FLOPs. Exact for ReLU and JumpReLU SAEs.
* **No host synchronisation.** The hook is branchless: no ``.item()``, no
  Python ``if`` on device values, no per-call host-to-device index copies.
  Counters stay on the GPU until :meth:`FeatureSteering.stats` is called. The
  hook is CUDA-graph friendly.
* **Mixed precision.** SAE math runs in FP32; the residual update is applied
  in FP32 and cast back to the model dtype (BF16) once.
* **Correct steering rules.** ``clamp`` sets the feature's SAE contribution to
  a target value (the standard SAE clamping intervention); ``scale``
  subtracts ``alpha`` times it (the prototype behaviour); ``project`` removes
  the residual's component along each active feature direction.
* **Atomic hot-swap.** A policy is an immutable bundle of device tensors;
  swapping it is a single reference assignment.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from mlsr.steering.registry import SafetyFeatureRegistry
from mlsr.steering.sae import FeatureSubset, SAEWeights

Mode = Literal["clamp", "scale", "project"]
HookPoint = Literal["resid_pre", "resid_post"]


@dataclass(frozen=True)
class SteeringConfig:
    mode: Mode = "clamp"
    threshold: float = 0.0  # feature must exceed this to be steered
    clamp_value: float = 0.0  # target activation for "clamp" (negative values push away)
    alpha: float = 1.0  # strength for "scale"


@dataclass(frozen=True)
class _Policy:
    subset: FeatureSubset
    version: int


def default_layer_getter(model: nn.Module, idx: int) -> nn.Module:
    """Find decoder layer ``idx`` in common Hugging Face layouts (dense, MoE and multimodal)."""
    for path in (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "transformer.h",
        "layers",
    ):
        obj: Any = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj[idx]
        except AttributeError:
            continue
    raise AttributeError("Could not locate decoder layers; pass layer_getter explicitly.")


class _LayerSteerer:
    def __init__(
        self, layer_idx: int, sae: SAEWeights, hook_point: HookPoint, config: SteeringConfig, device: torch.device
    ) -> None:
        self.layer_idx = layer_idx
        self.sae = sae
        self.hook_point = hook_point
        self.config = config
        self.device = device
        self.policy: _Policy | None = None
        self.categories: dict[int, str] = {}
        self.positions_seen = torch.zeros((), dtype=torch.long, device=device)
        self.positions_steered = torch.zeros((), dtype=torch.long, device=device)
        self.feature_hits = torch.zeros(0, dtype=torch.long, device=device)

    def set_policy(self, registry: SafetyFeatureRegistry) -> None:
        feats = registry.snapshot()
        subset = self.sae.subset(sorted(feats), self.device)
        new = _Policy(subset=subset, version=registry.version)
        self.feature_hits = torch.zeros(len(feats), dtype=torch.long, device=self.device)
        self.categories = dict(feats)
        self.policy = new  # atomic swap

    def steer(self, x: torch.Tensor) -> torch.Tensor:
        policy = self.policy
        if policy is None or policy.subset.indices.numel() == 0:
            return x
        s = policy.subset
        cfg = self.config
        xf = x.float()
        pre = (xf * s.input_scale) @ s.W_enc + s.b_enc  # [..., k]
        f = pre * (pre > s.threshold) if s.threshold is not None else torch.relu(pre)
        gate = f > cfg.threshold  # [..., k]

        if cfg.mode == "clamp":
            coeff = torch.where(gate, f - cfg.clamp_value, torch.zeros_like(f))
            delta = (coeff @ s.W_dec) / s.input_scale
        elif cfg.mode == "scale":
            delta = cfg.alpha * ((f * gate) @ s.W_dec) / s.input_scale
        else:  # project
            u = s.unit_dirs
            proj = (xf @ u.T) * gate
            delta = proj @ u

        any_gate = gate.any(dim=-1)
        self.positions_seen += any_gate.numel()
        self.positions_steered += any_gate.sum()
        self.feature_hits += gate.reshape(-1, gate.shape[-1]).sum(dim=0)
        return (xf - delta).to(x.dtype)

    # hooks ---------------------------------------------------------------

    def pre_hook(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if args:
            return (self.steer(args[0]), *args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = self.steer(kwargs["hidden_states"])
        return args, kwargs

    def post_hook(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, torch.Tensor):
            return self.steer(output)
        if isinstance(output, tuple):
            return (self.steer(output[0]), *output[1:])
        raise TypeError(f"Unexpected layer output type {type(output)}")


class FeatureSteering:
    """Attach SAE feature steering to one or more layers of a model.

    Example::

        sae = SAEWeights.from_safetensors("sae_laguna_m1_l35.safetensors", activation="jumprelu")
        registry = SafetyFeatureRegistry({1234: "jailbreak_prefix"})
        steering = FeatureSteering(model, SteeringConfig(mode="clamp"))
        steering.add(layer=35, sae=sae, registry=registry, hook_point="resid_post")
        model.generate(...)
        steering.update(layer=35, registry=new_registry)  # hot-swap, no restart
    """

    def __init__(
        self,
        model: nn.Module,
        config: SteeringConfig | None = None,
        layer_getter: Callable[[nn.Module, int], nn.Module] = default_layer_getter,
    ) -> None:
        self.model = model
        self.config = config or SteeringConfig()
        self.layer_getter = layer_getter
        self._layers: dict[int, _LayerSteerer] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._lock = threading.Lock()

    def add(
        self, layer: int, sae: SAEWeights, registry: SafetyFeatureRegistry, hook_point: HookPoint = "resid_post"
    ) -> None:
        module = self.layer_getter(self.model, layer)
        device = next(module.parameters()).device
        if sae.d_model != getattr(getattr(self.model, "config", None), "hidden_size", sae.d_model):
            raise ValueError(f"SAE d_model={sae.d_model} does not match model hidden size")
        steerer = _LayerSteerer(layer, sae, hook_point, self.config, device)
        steerer.set_policy(registry)
        with self._lock:
            if layer in self._layers:
                raise ValueError(f"Layer {layer} already steered; use update()")
            self._layers[layer] = steerer
            if hook_point == "resid_pre":
                h = module.register_forward_pre_hook(steerer.pre_hook, with_kwargs=True)
            else:
                h = module.register_forward_hook(steerer.post_hook)
            self._handles.append(h)

    def update(self, layer: int, registry: SafetyFeatureRegistry) -> None:
        """Hot-swap the steered feature set for ``layer``."""
        self._layers[layer].set_policy(registry)

    def remove(self) -> None:
        with self._lock:
            for h in self._handles:
                h.remove()
            self._handles.clear()
            self._layers.clear()

    def __enter__(self) -> FeatureSteering:
        return self

    def __exit__(self, *exc: object) -> None:
        self.remove()

    def stats(self) -> dict[int, dict[str, Any]]:
        """Per-layer counters. This call synchronises with the GPU."""
        out: dict[int, dict[str, Any]] = {}
        for idx, st in self._layers.items():
            seen = int(st.positions_seen.item())
            steered = int(st.positions_steered.item())
            hits: Mapping[int, int] = {}
            if st.policy is not None:
                hits = dict(zip(st.policy.subset.indices.tolist(), st.feature_hits.tolist()))
            out[idx] = {
                "policy_version": st.policy.version if st.policy else None,
                "positions_seen": seen,
                "positions_steered": steered,
                "steer_rate": steered / seen if seen else 0.0,
                "feature_hits": {f"{k}:{st.categories.get(k, '?')}": v for k, v in hits.items()},
            }
        return out
