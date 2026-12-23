"""LFM2-MoE on the host: its configuration, and the batched reference against
a per-token transcription of transformers' modeling_lfm2_moe.py."""

import json
import sys
from pathlib import Path

import pytest
import torch

LLM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LLM))
from engine.model.config import CONV, FULL, SLIDING, Config, MoE, is_lfm2  # noqa: E402
from engine.model.reference import LazyWeights, Model  # noqa: E402
from engine.model.tiny import tiny_lfm2_moe  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402

silu = torch.nn.functional.silu

# LiquidAI/LFM2-8B-A1B's config.json at revision 7ed1404f, less its
# architectures, dtype, use_cache and transformers_version.
LFM2_8B_A1B = {
    "bos_token_id": 1,
    "conv_L_cache": 3,
    "conv_bias": False,
    "eos_token_id": 7,
    "hidden_size": 2048,
    "intermediate_size": 7168,
    "layer_types": [FULL if i in (2, 6, 10, 14, 18, 21) else CONV for i in range(24)],
    "max_position_embeddings": 128000,
    "model_type": "lfm2_moe",
    "moe_intermediate_size": 1792,
    "norm_eps": 1e-05,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_dense_layers": 2,
    "num_experts": 32,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 24,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "rope_theta": 1000000.0,
    "routed_scaling_factor": 1.0,
    "use_expert_bias": True,
    "vocab_size": 65536,
}

# The config of existing bundles' headers: LFM2-1.2B RTN from an older
# writer, LFM3-1.7B fp16, and Qwen3-8B RTN and GPTQ.
LFM3_LAYERS = [CONV, CONV] + [FULL, CONV, SLIDING, CONV] * 5 + [FULL, CONV]
HEADERS = [
    {
        "vocab": 65536,
        "dim": 2048,
        "ff": 8192,
        "heads": 32,
        "kv_heads": 8,
        "head_dim": 64,
        "conv_taps": 3,
        "eps": 1e-05,
        "bos": 1,
        "eos": 7,
        "layer_types": [FULL if i in (2, 5, 8, 10, 12, 14) else CONV for i in range(16)],
        "rope": {FULL: [1000000.0, 1.0]},
        "window": 0,
        "sandwich_norm": False,
        "head_gate": False,
    },
    {
        "vocab": 128000,
        "dim": 2048,
        "ff": 7680,
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 128,
        "layer_types": LFM3_LAYERS,
        "conv_taps": 7,
        "rope": {FULL: [1000000.0, 0.5], SLIDING: [10000, 1.0]},
        "window": 256,
        "sandwich_norm": True,
        "head_gate": True,
        "eps": 1e-05,
        "bos": 124894,
        "eos": 124900,
    },
]
for model_type in (None, "qwen3"):
    HEADERS.append(
        {
            "vocab": 151936,
            "dim": 4096,
            "ff": 12288,
            "heads": 32,
            "kv_heads": 8,
            "head_dim": 128,
            "layer_types": [FULL] * 36,
            "conv_taps": 3,
            "rope": {FULL: [1000000, 1.0]},
            "window": 0,
            "sandwich_norm": False,
            "head_gate": False,
            "eps": 1e-06,
            "bos": None,
            "eos": 151645,
            "tied": False,
            **({"model_type": model_type} if model_type else {}),
        }
    )


def hf_rms_norm(x, weight, eps):
    """Lfm2MoeRMSNorm.forward."""
    return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def hf_mlp(w, layer, x):
    """Lfm2MoeMLP.forward, the FFN of the first num_dense_layers."""
    p = f"model.layers.{layer}.feed_forward."
    return (silu(x @ w[p + "w1.weight"].t()) * (x @ w[p + "w3.weight"].t())) @ w[p + "w2.weight"].t()


def hf_sparse_moe(c, w, layer, hidden):
    """Lfm2MoeSparseMoeBlock.forward, one token at a time."""
    m = c.moe
    p = f"model.layers.{layer}.feed_forward."
    out = torch.zeros_like(hidden)
    for t, x in enumerate(hidden):
        # Lfm2MoeTopKRouter.forward
        router_logits = x @ w[p + "gate.weight"].t()
        routing_weights = router_logits.sigmoid()
        if m.expert_bias:
            scores_for_routing = routing_weights + w[p + "expert_bias"]
            _, selected_experts = torch.topk(scores_for_routing, k=m.top_k)
            routing_weights = routing_weights[selected_experts]
        else:
            routing_weights, selected_experts = torch.topk(routing_weights, k=m.top_k)
        if m.norm_topk:
            routing_weights = routing_weights / (routing_weights.sum() + 1e-6)
        routing_weights = routing_weights * m.scaling
        # Lfm2MoeExperts.forward: gate_up_proj stacks w1 over w3, down_proj is w2.
        for weight, e in zip(routing_weights, selected_experts.tolist()):
            q = f"{p}experts.{e}."
            gate, up = (x @ torch.cat([w[q + "w1.weight"], w[q + "w3.weight"]]).t()).chunk(2)
            out[t] += weight * ((silu(gate) * up) @ w[q + "w2.weight"].t())
    return out


def hf_logits(c, w, ids):
    """Lfm2MoeForCausalLM.forward on a prompt. Its conv and attention operators
    are LFM2's, which test_reference_matches_transformers checks, so they come
    from the reference."""
    operators = Model(c, w)
    state = operators.new_state()
    h = w["model.embed_tokens.weight"][ids]
    for i in range(c.layers):
        p = f"model.layers.{i}."
        x = hf_rms_norm(h, w[p + "operator_norm.weight"], c.eps)
        slot = sum(c.is_attention(j) == c.is_attention(i) for j in range(i))
        if c.is_attention(i):
            out, _, _ = operators._attention(i, x, state.k[slot], state.v[slot], 0)
        else:
            out, _ = operators._conv(i, x, state.conv[slot])
        h = h + out
        x = hf_rms_norm(h, w[p + "ffn_norm.weight"], c.eps)
        # Lfm2MoeDecoderLayer: a dense MLP below num_dense_layers
        h = h + (hf_mlp(w, i, x) if i < c.moe.dense_layers else hf_sparse_moe(c, w, i, x))
    return hf_rms_norm(h, w["model.embedding_norm.weight"], c.eps) @ w["lm_head.weight"].t()


def close(got, want):
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5 * want.abs().max().item())


def test_lfm2_moe_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(LFM2_8B_A1B))
    c = Config.from_hf(tmp_path)
    assert c.model_type == "lfm2_moe" and c.is_moe and not is_lfm2(c)
    assert c.moe == MoE(experts=32, top_k=4, ff=1792, dense_layers=2, expert_bias=True, norm_topk=True, scaling=1.0)
    assert (c.vocab, c.dim, c.ff, c.heads, c.kv_heads, c.head_dim, c.conv_taps) == (65536, 2048, 7168, 32, 8, 64, 3)
    assert (c.rope, c.eps, c.bos, c.eos, c.tied) == ({FULL: (1e6, 1.0)}, 1e-5, 1, 7, True)
    assert c.attention_layers == (2, 6, 10, 14, 18, 21)
    assert c.moe_layers == tuple(range(2, 24)) and not c.is_moe_layer(1) and c.is_moe_layer(2)
    header = json.loads(json.dumps(c.to_dict()))
    assert header["model_type"] == "lfm2_moe" and header["moe"]["ff"] == 1792
    assert Config.from_dict(header) == c
    with pytest.raises(ValueError, match="no device kernels"):
        c.require_device_model(fp16=False)
    with pytest.raises(ValueError, match="no Q4 bundle format"):
        build_tensors(c, {})


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"num_shared_experts": 1}, "Shared experts"),
        ({"shared_expert_intermediate_size": 1792}, "Shared experts"),
        ({"scoring_func": "softmax"}, "sigmoid"),
        ({"n_group": 4, "topk_group": 2}, "Grouped routing"),
        ({"conv_bias": True}, "bias"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 2.0}}, "whole-head RoPE"),
        ({"layer_types": [SLIDING] * 24}, "conv or full_attention"),
        ({"num_hidden_layers": 23}, "conv or full_attention"),
        ({"num_experts_per_tok": 33}, "top_k <= experts"),
        ({"num_dense_layers": 25}, "dense layers exceed"),
    ],
)
def test_lfm2_moe_config_rejects_unsupported_variants(tmp_path, changes, message):
    (tmp_path / "config.json").write_text(json.dumps({**LFM2_8B_A1B, **changes}))
    with pytest.raises(ValueError, match=message):
        Config.from_hf(tmp_path)


@pytest.mark.parametrize("header", HEADERS)
def test_headers_without_experts_round_trip(header):
    c = Config.from_dict(header)
    assert not c.is_moe and c.moe_layers == () and not c.is_moe_layer(c.layers - 1)
    # As before: the header gains just a family, and LFM2's stays implicit.
    assert c.to_dict() == {**header, **({} if c.model_type == "lfm2" else {"model_type": c.model_type})}
    assert Config.from_dict(c.to_dict()) == c
    with pytest.raises(ValueError, match="only LFM2-MoE"):
        Config.from_dict({**header, "model_type": c.model_type, "moe": {"experts": 8, "top_k": 2, "ff": 64, "dense_layers": 0}})


@pytest.mark.parametrize("moe", [{}, {"expert_bias": False}, {"norm_topk": False, "scaling": 2.5}, {"top_k": 1}, {"top_k": 8}])
def test_moe_matches_transformers_per_token(moe):
    c, w = tiny_lfm2_moe(**moe)
    model = Model(c, w)
    torch.manual_seed(1)
    x = torch.randn(40, c.dim)
    for layer in c.moe_layers:
        close(model._moe(layer, x), hf_sparse_moe(c, w, layer, x))


@pytest.mark.parametrize("dense_layers", [0, 2, 4])
def test_dense_and_moe_layers_match_transformers(dense_layers):
    c, w = tiny_lfm2_moe(dense_layers=dense_layers)
    for i in range(c.layers):
        names = {name.split(".feed_forward.")[1] for name in w if name.startswith(f"model.layers.{i}.feed_forward.")}
        assert ("w1.weight" in names) == (i < dense_layers) == ("gate.weight" not in names)
    torch.manual_seed(1)
    ids = torch.randint(c.vocab, (33,))
    model = Model(c, w)
    close(model.logits(model.run(ids, model.new_state())), hf_logits(c, w, ids))


def test_moe_ties_go_to_the_lower_expert():
    """Experts 2, 3 and 4 tie for the last two places: zero router rows and
    biases, and equal weights. The reference picks 2 and 3. Whichever two
    torch.topk picks in the transcription, the output is the same."""
    c, w = tiny_lfm2_moe()
    layer = c.moe_layers[0]
    p = f"model.layers.{layer}.feed_forward."
    w[p + "gate.weight"][2:5] = 0
    w[p + "expert_bias"] = torch.tensor([1.0, 1, 0, 0, 0, -1, -1, -1])
    for e in (3, 4):
        for name in ("w1", "w2", "w3"):
            w[f"{p}experts.{e}.{name}.weight"] = w[f"{p}experts.2.{name}.weight"]
    torch.manual_seed(1)
    x = torch.randn(24, c.dim)
    model = Model(c, w)
    experts, weights = model._route(layer, x)
    assert torch.equal(experts[:, :2].sort(-1).values, torch.tensor([[0, 1]] * len(x)))
    assert torch.equal(experts[:, 2:], torch.tensor([[2, 3]] * len(x)))
    assert torch.equal(weights[:, 2], weights[:, 3])
    close(model._moe(layer, x), hf_sparse_moe(c, w, layer, x))


def test_expert_bias_selects_but_does_not_weight():
    """A large bias gives every token the same four experts, while their
    weights stay the normalized sigmoid scores."""
    c, w = tiny_lfm2_moe()
    layer = c.moe_layers[-1]
    p = f"model.layers.{layer}.feed_forward."
    chosen = torch.tensor([1, 4, 6, 7])
    w[p + "expert_bias"] = torch.zeros(c.moe.experts).index_fill(0, chosen, 10.0)
    torch.manual_seed(1)
    x = torch.randn(24, c.dim)
    model = Model(c, w)
    experts, weights = model._route(layer, x)
    assert torch.equal(experts.sort(-1).values, chosen.expand(len(x), -1))
    scores = torch.sigmoid(x @ w[p + "gate.weight"].t())
    assert (scores.topk(4).indices.sort(-1).values != chosen).any(), "the bias must change some choices"
    selected = scores.gather(-1, experts)
    torch.testing.assert_close(weights, selected / (selected.sum(-1, keepdim=True) + 1e-6))
    close(model._moe(layer, x), hf_sparse_moe(c, w, layer, x))


def test_moe_decode_matches_prefill():
    c, w = tiny_lfm2_moe()
    model = Model(c, w)
    torch.manual_seed(1)
    ids = torch.randint(c.vocab, (40,))
    want = model.logits(model.run(ids, model.new_state()))
    logits, state = model.prefill(ids[:30])
    got = [logits] + [model.decode(int(t), state) for t in ids[30:39]]
    close(torch.stack(got), want[29:39])


def test_moe_lazy_checkpoint(tmp_path):
    """A bf16 checkpoint through LazyWeights, one layer at a time with its
    experts read when used, gives the logits of the whole model in memory."""
    from safetensors.torch import save_file

    c, w = tiny_lfm2_moe()
    stored = {name: t.bfloat16() for name, t in w.items() if name != "lm_head.weight"}  # tied
    save_file(stored, tmp_path / "model.safetensors")
    weights = {name: t.float() for name, t in stored.items()}
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    eager, lazy = Model(c, weights), Model(c, LazyWeights(tmp_path))
    layer = c.moe_layers[0]
    block = lazy._for_layer(layer).w
    assert not any(".experts." in name for name in block)
    assert torch.equal(
        block[f"model.layers.{layer}.feed_forward.experts.7.w2.weight"], weights[f"model.layers.{layer}.feed_forward.experts.7.w2.weight"]
    )
    torch.manual_seed(1)
    windows = [torch.randint(c.vocab, (n,)) for n in (19, 33)]
    for ids, h in zip(windows, lazy.layer_major(windows), strict=True):
        logits, _ = eager.prefill(ids)
        torch.testing.assert_close(lazy.logits(h[-1]), logits, rtol=0, atol=0)
    assert lazy.generate(windows[0], 6) == eager.generate(windows[0], 6)
