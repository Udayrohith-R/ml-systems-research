"""Steering math, sparse-encode exactness and hooks."""

import pytest
import torch
import torch.nn as nn

from mlsr.steering import FeatureSteering, SAEWeights, SafetyFeatureRegistry, SteeringConfig

D, F = 16, 64


def sae(activation="relu", seed=0):
    g = torch.Generator().manual_seed(seed)
    W_dec = torch.randn(F, D, generator=g)
    W_dec = W_dec / W_dec.norm(dim=-1, keepdim=True)
    return SAEWeights(
        W_enc=W_dec.T.clone(),
        b_enc=torch.zeros(F),
        W_dec=W_dec,
        b_dec=torch.randn(D, generator=g) * 0.1,
        threshold=torch.full((F,), 0.2) if activation == "jumprelu" else None,
        activation=activation,
        k=8 if activation == "topk" else None,
        apply_b_dec_to_input=True,
    )


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type("C", (), {"hidden_size": D})()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Identity() for _ in range(4)])

    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


class Lin(nn.Linear):
    """Identity linear so the layer has parameters (device detection)."""

    def __init__(self):
        super().__init__(D, D, bias=False)
        nn.init.eye_(self.weight)


def toy():
    m = Toy()
    m.model.layers = nn.ModuleList([Lin() for _ in range(4)])
    return m.to(torch.bfloat16)


@pytest.mark.parametrize("activation", ["relu", "jumprelu"])
def test_sparse_encode_matches_full_encode(activation):
    s = sae(activation)
    x = torch.randn(5, D)
    idx = [3, 17, 40]
    sub = s.subset(idx, "cpu")
    pre = x @ sub.W_enc + sub.b_enc
    sparse = pre * (pre > sub.threshold) if sub.threshold is not None else torch.relu(pre)
    assert torch.allclose(sparse, s.encode(x)[:, idx], atol=1e-5)


def test_topk_subset_rejected():
    with pytest.raises(ValueError, match="TopK"):
        sae("topk").subset([1], "cpu")


def test_clamp_removes_exact_feature_contribution():
    model = toy()
    s = sae()
    x = (s.W_dec[7] * 3.0).to(torch.bfloat16).expand(2, 4, D).clone()
    f7 = s.encode(x.float())[..., 7]
    expected = (x.float() - f7.unsqueeze(-1) * s.W_dec[7]).to(torch.bfloat16)
    with FeatureSteering(model, SteeringConfig(mode="clamp")) as st:
        st.add(layer=0, sae=s, registry=SafetyFeatureRegistry({7: "test"}))
        out = model.model.layers[0](x)
        stats = st.stats()[0]
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), expected.float(), atol=2e-2)
    assert stats["positions_steered"] == 8


def test_project_zeroes_component_along_direction():
    model = toy()
    s = sae()
    x = (s.W_dec[5] * 4.0 + 0.01).expand(1, 3, D).clone().to(torch.bfloat16)
    u = s.W_dec[5] / s.W_dec[5].norm()
    with FeatureSteering(model, SteeringConfig(mode="project")) as st:
        st.add(layer=1, sae=s, registry=SafetyFeatureRegistry({5: "test"}), hook_point="resid_pre")
        out = model.model.layers[1](x)
    assert (out.float() @ u).abs().max() < 0.05


def test_below_threshold_is_untouched():
    model = toy()
    s = sae()
    x = torch.zeros(1, 2, D, dtype=torch.bfloat16)
    with FeatureSteering(model, SteeringConfig(threshold=10.0)) as st:
        st.add(layer=0, sae=s, registry=SafetyFeatureRegistry({1: "a", 2: "b"}))
        out = model.model.layers[0](x)
        assert st.stats()[0]["positions_steered"] == 0
    assert torch.equal(out, x)


def test_hot_swap_and_remove():
    model = toy()
    s = sae()
    reg = SafetyFeatureRegistry({1: "a"})
    st = FeatureSteering(model)
    st.add(layer=0, sae=s, registry=reg)
    reg.register({2: "b"})
    st.update(layer=0, registry=reg)
    assert st.stats()[0]["policy_version"] == 2
    assert len(st.stats()[0]["feature_hits"]) == 2
    st.remove()
    assert not model.model.layers[0]._forward_hooks


def test_dimension_mismatch_rejected():
    model = toy()
    bad = SAEWeights(W_enc=torch.zeros(8, 4), b_enc=torch.zeros(4), W_dec=torch.zeros(4, 8))
    with pytest.raises(ValueError, match="hidden size"):
        FeatureSteering(model).add(layer=0, sae=bad, registry=SafetyFeatureRegistry({0: "a"}))
