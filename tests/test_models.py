"""KV geometry must match the published configs exactly."""

import pytest

from mlsr.models import PRESETS, AttentionKind, KVLayout, get_layout


def test_mla_bytes_per_token_deepseek_v3():
    # (kv_lora_rank 512 + rope 64) * 61 layers * 2 bytes (BF16)
    assert PRESETS["deepseek-v3"].kv_bytes_per_token("bfloat16") == 576 * 61 * 2


def test_mla_latent_is_replicated_across_tp():
    layout = PRESETS["kimi-k2"]
    assert layout.kv_bytes_per_token(tp_size=8) == layout.kv_bytes_per_token(tp_size=1)


def test_gqa_heads_split_then_replicated():
    q = PRESETS["qwen3-235b-a22b"]
    assert q.per_token_shape(1) == (2, 4, 128)
    assert q.per_token_shape(4) == (2, 1, 128)
    assert q.per_token_shape(8) == (2, 1, 128)  # 4 KV heads cannot split 8 ways


def test_pipeline_parallel_splits_layers():
    assert PRESETS["deepseek-v3"].local_layers(pp_size=4) == 16


def test_fp8_halves_bf16():
    layout = PRESETS["kimi-k2"]
    assert layout.kv_bytes_per_token("float8_e4m3fn") * 2 == layout.kv_bytes_per_token("bfloat16")


def test_from_hf_config_mla():
    cfg = {"num_hidden_layers": 61, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "n_routed_experts": 384}
    layout = KVLayout.from_hf_config(cfg, name="x")
    assert layout.attention is AttentionKind.MLA
    assert layout.per_token_shape() == (576,)
    assert layout.num_experts == 384


def test_from_hf_config_hybrid_sliding_window_nested_text_config():
    cfg = {
        "model_type": "mm",
        "text_config": {
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "hidden_size": 512,
            "sliding_window": 128,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        },
    }
    layout = KVLayout.from_hf_config(cfg)
    assert layout.attention is AttentionKind.GQA
    assert layout.head_dim == 64
    assert layout.num_sliding_layers == 3
    per_layer = 2 * 2 * 64 * 2
    assert layout.kv_bytes(1000) == per_layer * (1 * 1000 + 3 * 128)


def test_unresolved_model_points_to_config():
    with pytest.raises(KeyError, match=r"config\.json"):
        get_layout("inkling")


def test_laguna_m1_gqa_bytes():
    layout = PRESETS["laguna-m.1"]
    # 2 (K,V) * 8 KV heads * 128 dims * 70 layers * 2 bytes
    assert layout.kv_bytes_per_token() == 2 * 8 * 128 * 70 * 2
    assert layout.per_token_shape(tp_size=8) == (2, 1, 128)


def test_sliding_window_zero_means_full_attention():
    cfg = {
        "num_hidden_layers": 70,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 4096,
        "sliding_window": 0,
        "num_experts": 256,
    }
    layout = KVLayout.from_hf_config(cfg)
    assert layout.sliding_window is None
    assert layout == PRESETS["laguna-m.1"].with_metadata(
        name=layout.name,
        total_params_b=None,
        active_params_b=None,
        experts_per_token=None,
        shared_experts=None,
        source="config.json",
    )
