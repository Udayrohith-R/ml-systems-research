"""Model registry: KV-cache layouts for large open-weight MoE models.

This module is deliberately torch-free so it can be used for capacity planning
on any machine. It answers one question precisely: *how many bytes of KV cache
does one token cost, per layer, per tensor-/pipeline-parallel rank?*

Presets are only provided where every field has been checked against the
model's published ``config.json``. Every other model is resolved at runtime
with :func:`KVLayout.from_hf_config`, which reads the real config instead of
guessing architecture numbers.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

_DTYPE_BYTES: dict[str, float] = {
    "float32": 4,
    "bfloat16": 2,
    "float16": 2,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}


class AttentionKind(StrEnum):
    """How a model stores per-token attention state."""

    MLA = "mla"  # Multi-head Latent Attention (DeepSeek-V2/V3, Kimi K2): one shared latent per token
    GQA = "gqa"  # Grouped-query / multi-head attention: K and V per KV head


@dataclass(frozen=True)
class KVLayout:
    """Per-token KV-cache geometry of a model.

    Attributes:
        name: Human-readable model name.
        attention: MLA or GQA.
        num_layers: Layers that keep a KV cache.
        num_kv_heads: KV heads (GQA only; 1 for MLA, whose latent is shared by all heads).
        head_dim: Per-head dimension (GQA only).
        kv_lora_rank: Compressed latent width ``d_c`` (MLA only).
        rope_head_dim: Decoupled RoPE key width ``d_h^R`` (MLA only).
        sliding_window: Window size for sliding-window layers, if any.
        num_sliding_layers: How many of ``num_layers`` use the sliding window.
        total_params_b / active_params_b: Model size in billions (metadata only).
        num_experts / experts_per_token / shared_experts: MoE routing (metadata only).
        source: Where the numbers come from.
    """

    name: str
    attention: AttentionKind
    num_layers: int
    num_kv_heads: int = 1
    head_dim: int = 0
    kv_lora_rank: int = 0
    rope_head_dim: int = 0
    sliding_window: int | None = None
    num_sliding_layers: int = 0
    total_params_b: float | None = None
    active_params_b: float | None = None
    num_experts: int | None = None
    experts_per_token: int | None = None
    shared_experts: int | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.attention is AttentionKind.MLA:
            if self.kv_lora_rank <= 0:
                raise ValueError("MLA layouts need kv_lora_rank > 0")
        elif self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("GQA layouts need num_kv_heads > 0 and head_dim > 0")

    # ------------------------------------------------------------------ shapes

    def per_token_shape(self, tp_size: int = 1) -> tuple[int, ...]:
        """Shape of one token's KV state in one layer on one TP rank.

        * MLA: ``(kv_lora_rank + rope_head_dim,)``. The latent is replicated on
          every TP rank (attention heads are split, the latent is not); engines
          avoid the replication with data-parallel attention.
        * GQA: ``(2, local_kv_heads, head_dim)``. KV heads are split across TP
          ranks and replicated once ``tp_size`` exceeds ``num_kv_heads``.
        """
        if tp_size <= 0:
            raise ValueError("tp_size must be positive")
        if self.attention is AttentionKind.MLA:
            return (self.kv_lora_rank + self.rope_head_dim,)
        local_heads = max(1, self.num_kv_heads // tp_size)
        return (2, local_heads, self.head_dim)

    def elems_per_token_per_layer(self, tp_size: int = 1) -> int:
        return math.prod(self.per_token_shape(tp_size))

    def local_layers(self, pp_size: int = 1) -> int:
        """Layers held by the most-loaded pipeline stage."""
        if pp_size <= 0:
            raise ValueError("pp_size must be positive")
        return math.ceil(self.num_layers / pp_size)

    def kv_bytes_per_token(self, dtype: str = "bfloat16", tp_size: int = 1, pp_size: int = 1) -> float:
        """KV bytes one token costs on one (TP, PP) rank, all local layers."""
        return self.elems_per_token_per_layer(tp_size) * self.local_layers(pp_size) * _DTYPE_BYTES[dtype]

    def kv_bytes(self, num_tokens: int, dtype: str = "bfloat16", tp_size: int = 1, pp_size: int = 1) -> float:
        """KV bytes for ``num_tokens`` on one rank (sliding-window layers capped at the window)."""
        if self.sliding_window is None or self.num_sliding_layers == 0:
            return num_tokens * self.kv_bytes_per_token(dtype, tp_size, pp_size)
        per_layer = self.elems_per_token_per_layer(tp_size) * _DTYPE_BYTES[dtype]
        frac = self.local_layers(pp_size) / self.num_layers
        full = (self.num_layers - self.num_sliding_layers) * num_tokens
        sliding = self.num_sliding_layers * min(num_tokens, self.sliding_window)
        return per_layer * (full + sliding) * frac

    # ------------------------------------------------------------- factories

    @classmethod
    def from_hf_config(cls, config: Mapping[str, Any] | str | Path, name: str | None = None) -> KVLayout:
        """Build a layout from a Hugging Face ``config.json`` (dict or path).

        Use this for every model without a verified preset (e.g. Inkling,
        Mistral Large 4, GLM-5.x, MiMo). Nested ``text_config`` blocks used by
        multimodal checkpoints are handled.
        """
        raw: Mapping[str, Any] = config if isinstance(config, Mapping) else json.loads(Path(config).read_text())
        cfg: Mapping[str, Any] = raw.get("text_config", raw)

        layers = int(cfg["num_hidden_layers"])
        n_experts = cfg.get("n_routed_experts", cfg.get("num_experts", cfg.get("num_local_experts")))
        common: dict[str, Any] = dict(
            name=name or str(cfg.get("_name_or_path") or raw.get("model_type", "unknown")),
            num_layers=layers,
            num_experts=n_experts,
            experts_per_token=cfg.get("num_experts_per_tok"),
            shared_experts=cfg.get("n_shared_experts"),
            source="config.json",
        )

        if cfg.get("kv_lora_rank"):
            return cls(
                attention=AttentionKind.MLA,
                kv_lora_rank=int(cfg["kv_lora_rank"]),
                rope_head_dim=int(cfg.get("qk_rope_head_dim", 0)),
                **common,
            )

        heads = int(cfg["num_attention_heads"])
        kv_heads = int(cfg.get("num_key_value_heads") or heads)
        head_dim = int(cfg.get("head_dim") or cfg["hidden_size"] // heads)

        window = cfg.get("sliding_window")
        n_sliding = 0
        layer_types = cfg.get("layer_types")
        if window and isinstance(layer_types, list):
            n_sliding = sum(1 for t in layer_types if "sliding" in str(t))
        elif window and cfg.get("use_sliding_window", True):
            n_sliding = layers
        return cls(
            attention=AttentionKind.GQA,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            sliding_window=int(window) if window and n_sliding else None,
            num_sliding_layers=n_sliding,
            **common,
        )

    def with_metadata(self, **kwargs: Any) -> KVLayout:
        return replace(self, **kwargs)


# --------------------------------------------------------------------------
# Verified presets (every number checked against the published config.json)
# --------------------------------------------------------------------------

PRESETS: dict[str, KVLayout] = {
    "kimi-k2": KVLayout(
        name="Kimi K2",
        attention=AttentionKind.MLA,
        num_layers=61,
        kv_lora_rank=512,
        rope_head_dim=64,
        total_params_b=1040,
        active_params_b=32,
        num_experts=384,
        experts_per_token=8,
        shared_experts=1,
        source="huggingface.co/moonshotai/Kimi-K2-Instruct config.json",
    ),
    "deepseek-v3": KVLayout(
        name="DeepSeek-V3",
        attention=AttentionKind.MLA,
        num_layers=61,
        kv_lora_rank=512,
        rope_head_dim=64,
        total_params_b=671,
        active_params_b=37,
        num_experts=256,
        experts_per_token=8,
        shared_experts=1,
        source="huggingface.co/deepseek-ai/DeepSeek-V3 config.json",
    ),
    "laguna-m.1": KVLayout(
        name="Poolside Laguna M.1",
        attention=AttentionKind.GQA,
        num_layers=70,
        num_kv_heads=8,
        head_dim=128,
        total_params_b=225,
        active_params_b=23,
        num_experts=256,
        experts_per_token=16,
        shared_experts=1,
        source="huggingface.co/poolside/Laguna-M.1 config.json",
    ),
    "qwen3-235b-a22b": KVLayout(
        name="Qwen3-235B-A22B",
        attention=AttentionKind.GQA,
        num_layers=94,
        num_kv_heads=4,
        head_dim=128,
        total_params_b=235,
        active_params_b=22,
        num_experts=128,
        experts_per_token=8,
        source="huggingface.co/Qwen/Qwen3-235B-A22B config.json",
    ),
}

# Models in scope (~180B to ~1T total) whose attention geometry is resolved from
# their own config.json at runtime. Values here are published headline sizes.
RUNTIME_RESOLVED: dict[str, dict[str, Any]] = {
    "inkling": {"hf_repo": "thinkingmachines/inkling", "total_params_b": 975, "active_params_b": 41},
    "inkling-small": {"hf_repo": "thinkingmachines/Inkling-Small", "total_params_b": 276, "active_params_b": 12},
    "mistral-large-4": {"hf_repo": None, "total_params_b": 1000, "active_params_b": 49},
    "mimo-v2.6-pro": {"hf_repo": "XiaomiMiMo/MiMo-V2.6-Pro-MOPD", "total_params_b": 1020, "active_params_b": 42},
    "deepseek-v4.1-flash": {
        "hf_repo": "deepseek-ai/DeepSeek-V4.1-Flash",
        "total_params_b": 552,
        "active_params_b": None,
    },
}


def get_layout(name_or_config: str | Path | Mapping[str, Any]) -> KVLayout:
    """Return a preset by name, or build one from a config.json path/dict."""
    if isinstance(name_or_config, str) and name_or_config in PRESETS:
        return PRESETS[name_or_config]
    if isinstance(name_or_config, str) and name_or_config in RUNTIME_RESOLVED:
        repo = RUNTIME_RESOLVED[name_or_config]["hf_repo"]
        raise KeyError(
            f"'{name_or_config}' has no verified preset. Download its config.json "
            f"({repo or 'from the official release'}) and pass the path instead."
        )
    if isinstance(name_or_config, (str, Path)) and Path(name_or_config).is_file():
        return KVLayout.from_hf_config(name_or_config)
    if isinstance(name_or_config, Mapping):
        return KVLayout.from_hf_config(name_or_config)
    raise KeyError(f"Unknown model '{name_or_config}'. Presets: {sorted(PRESETS)}")


def capacity_table(
    tokens: int = 32_768, dtype: str = "bfloat16", tp_size: int = 8, pp_size: int = 1
) -> list[dict[str, Any]]:
    """KV footprint of every preset: per token and for ``tokens`` tokens, per rank."""
    rows = []
    for key, layout in PRESETS.items():
        per_tok = layout.kv_bytes_per_token(dtype, tp_size, pp_size)
        rows.append(
            {
                "model": key,
                "attention": layout.attention.value,
                "total_params_b": layout.total_params_b,
                "kv_kib_per_token_per_rank": round(per_tok / 1024, 2),
                f"kv_gib_{tokens}_tokens_per_rank": round(layout.kv_bytes(tokens, dtype, tp_size, pp_size) / 2**30, 3),
            }
        )
    return rows


if __name__ == "__main__":  # capacity planning, no GPU needed
    for row in capacity_table():
        print(row)
