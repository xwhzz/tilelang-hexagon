"""LLM configurations, checkpoint loading and reference model behavior."""

import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch

from tilelang import tvm

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from engine.kernels.common import rope as rotary  # noqa: E402
from engine.model.config import CONV, FULL, SLIDING, Config  # noqa: E402
from engine.model.reference import LazyWeights, Model, load_hf_weights, rope_angles  # noqa: E402
from engine.weights.evaluate import perplexity  # noqa: E402
from engine.model.tiny import random_weights, tiny_lfm3  # noqa: E402
from engine.weights.tiny_q4 import tiny_qwen3  # noqa: E402


@pytest.mark.parametrize("checkpoint", ["LFM2_CHECKPOINT", "LFM3_CHECKPOINT"])
def test_reference_matches_transformers(checkpoint):
    """Set LFM2_CHECKPOINT to a LiquidAI/LFM2-1.2B checkout, LFM3_CHECKPOINT
    to a LiquidAI/LFM3-1.7B one (its own modeling code: transformers 5)."""
    if not os.environ.get(checkpoint):
        pytest.skip(f"set {checkpoint}")
    transformers = pytest.importorskip("transformers")
    path = os.environ[checkpoint]
    hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, trust_remote_code=True).eval()
    ref = Model(Config.from_hf(path), load_hf_weights(path))
    tok = transformers.AutoTokenizer.from_pretrained(path)
    # Past LFM3's sliding window of 256 positions.
    text = "The capital of France is Paris. The capital of Germany is Berlin. " * 24 + "The capital of Italy is"
    ids = torch.tensor([ref.c.bos] + tok(text, add_special_tokens=False).input_ids)
    with torch.no_grad():
        want = hf(ids[None]).logits[0]
        got = ref.logits(ref.run(ids, ref.new_state()))
        torch.testing.assert_close(got, want, rtol=0, atol=1e-4 * want.abs().max().item())
        # Greedy: LFM3's generation config has a repetition penalty.
        greedy = hf.generate(ids[None], max_new_tokens=12, do_sample=False, repetition_penalty=1.0)
        assert ref.generate(ids, 12) == greedy[0, len(ids) :].tolist()


def test_stage_layer_indices():
    c = Config(layer_types=(CONV, FULL, SLIDING, CONV, FULL, CONV))
    assert c.layer_indices(range(c.layers)) == [(0, 0), (1, 0), (1, 1), (0, 1), (1, 2), (0, 2)]
    assert c.layer_indices(range(2, 6)) == [(1, 0), (0, 0), (1, 1), (0, 1)]


def test_qwen3_config(tmp_path):
    # The 0.6B has twice as many query channels as hidden channels.
    config = dict(
        model_type="qwen3",
        vocab_size=151936,
        hidden_size=1024,
        intermediate_size=3072,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        num_hidden_layers=28,
        rms_norm_eps=1e-6,
        rope_theta=1e6,
        bos_token_id=151643,
        eos_token_id=151645,
        tie_word_embeddings=True,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    c = Config.from_hf(tmp_path)
    assert c.model_type == "qwen3" and c.to_dict()["model_type"] == "qwen3"
    from engine.model.config import is_lfm2

    assert not is_lfm2(c)
    with pytest.raises(ValueError, match="tied Qwen3 is host-only"):
        c.require_device_model(fp16=False)
    assert c == Config(
        vocab=151936,
        dim=1024,
        ff=3072,
        heads=16,
        kv_heads=8,
        head_dim=128,
        layer_types=(FULL,) * 28,
        eps=1e-6,
        bos=None,
        eos=151645,
    )
    assert Config.from_dict(c.to_dict()) == c
    assert Config.from_dict(Config().to_dict()).tied
    config["tie_word_embeddings"] = False
    (tmp_path / "config.json").write_text(json.dumps(config))
    c = Config.from_hf(tmp_path)
    assert not c.tied and Config.from_dict(c.to_dict()) == c
    legacy = c.to_dict()
    del legacy["model_type"]
    assert Config.from_dict(legacy) == c
    with pytest.raises(ValueError, match="quantize.py --rtn"):
        c.require_device_model(fp16=True)
    for changes, message in [
        ({"rope_scaling": {"type": "yarn", "factor": 2}}, "whole-head RoPE"),
        ({"partial_rotary_factor": 0.5}, "whole-head RoPE"),
        ({"rope_parameters": {"rope_type": "linear"}}, "whole-head RoPE"),
        ({"use_sliding_window": True}, "full attention"),
        ({"layer_types": [SLIDING]}, "full attention"),
    ]:
        (tmp_path / "config.json").write_text(json.dumps({**config, **changes}))
        with pytest.raises(ValueError, match=message):
            Config.from_hf(tmp_path)


def test_lazy_checkpoint(tmp_path):
    from safetensors.torch import save_file

    embed = torch.randn(17, 8).bfloat16()
    head = torch.randn_like(embed)
    proj = torch.randn(8, 16).bfloat16()
    save_file({"model.embed_tokens.weight": embed, "model.layers.0.self_attn.o_proj.weight": proj}, tmp_path / "a.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"tie_word_embeddings": False}))
    with pytest.raises(ValueError, match="lm_head"):
        LazyWeights(tmp_path)
    save_file({"lm_head.weight": head}, tmp_path / "b.safetensors")
    expected = {"model.embed_tokens.weight": embed, "lm_head.weight": head, "model.layers.0.self_attn.out_proj.weight": proj}
    eager, lazy = load_hf_weights(tmp_path), LazyWeights(tmp_path)
    assert eager.keys() == lazy.keys() == expected.keys()
    for name, tensor in expected.items():
        torch.testing.assert_close(lazy[name], tensor.float())
        torch.testing.assert_close(lazy[name], eager[name])
        torch.testing.assert_close(LazyWeights(tmp_path, dtype=None)[name], tensor)


def test_qwen3_layer_major(tmp_path):
    from safetensors.torch import save_file

    c, w, _ = tiny_qwen3()
    save_file(w, tmp_path / "model.safetensors")
    ref = Model(c, w)
    model = Model(c, LazyWeights(tmp_path))
    windows = [torch.randint(c.vocab, (length,)) for length in (11, 17, 9)]
    for ids, h in zip(windows, model.layer_major(windows), strict=True):
        logits, _ = ref.prefill(ids)
        torch.testing.assert_close(model.logits(h[-1]), logits, atol=0, rtol=0)


@pytest.mark.parametrize("bos", [None, 0, 1])
def test_token_windows(bos):
    from engine.model.windows import token_windows

    prefix = [] if bos is None else [bos]
    step = 1024 - len(prefix)
    ids = list(range(3, 3 + 3 * step - 1))
    expected = [prefix + ids[:step], prefix + ids[step : 2 * step]]
    assert list(token_windows(ids, bos, 3)) == expected
    assert [x.tolist() for x in token_windows(torch.tensor(ids), bos, 3)] == expected
    assert list(token_windows(ids, bos, 1)) == expected[:1]
    assert list(token_windows(ids[:step], bos, 1)) == expected[:1]
    with pytest.raises(ValueError, match=f"calibration needs at least one window of {step} text tokens"):
        list(token_windows(ids[: step - 1], bos, 1, purpose="calibration"))
    with pytest.raises(ValueError, match=f"perplexity needs at least one window of {step} text tokens"):
        list(token_windows(ids, bos, 0))


@pytest.mark.parametrize("bos", [None, 1])
def test_perplexity_windows(bos):
    from engine.model.windows import token_windows

    c = Config(vocab=32, dim=16, ff=32, layer_types=(CONV,), bos=bos)
    model = Model(c, random_weights(c))
    ids = torch.randint(c.vocab, (2050,))
    nll = 0.0
    for i in range(2):
        x = ids[i * 1024 : (i + 1) * 1024] if bos is None else torch.cat([torch.tensor([bos]), ids[i * 1023 : (i + 1) * 1023]])
        h = model.run(x, model.new_state())
        nll += torch.nn.functional.cross_entropy(model.logits(h[:-1]), x[1:], reduction="sum").item()
    assert perplexity(model, list(token_windows(ids, bos, 3))) == math.exp(nll / 2046)


@pytest.mark.parametrize("bos", [None, 1])
def test_text_windows(tmp_path, bos):
    # Host and device perplexity tokenize the text without its special BOS
    # and put the bundle's own first, if any.
    from engine.model.windows import text_windows
    from llm_test_utils import word_tokenizer

    word_tokenizer(tmp_path, 8)
    ids = [i * 5 % 8 for i in range(2100)]
    text = tmp_path / "text.txt"
    text.write_text(" ".join(f"w{i}" for i in ids))
    prefix = [] if bos is None else [bos]
    step = 1024 - len(prefix)
    windows = text_windows(tmp_path, text, bos, 3)
    assert [x.tolist() for x in windows] == [prefix + ids[i * step : (i + 1) * step] for i in range(2)]
    assert [x.tolist() for x in text_windows(tmp_path, text, bos, 1)] == [windows[0].tolist()]


def test_reference_decodes_past_the_window():
    """Decode steps after a prefill give the logits of one prefill of them
    all, across the sliding window (48 positions in the tiny LFM3)."""
    c, w = tiny_lfm3()
    model = Model(c, w)
    torch.manual_seed(1)
    ids = torch.randint(0, c.vocab, (120,))
    with torch.no_grad():
        want = model.logits(model.run(ids, model.new_state()))
        torch.testing.assert_close(model.logits(model.layer_major([ids])[0]), want, rtol=0, atol=0)
        logits, state = model.prefill(ids[:90])
        got = [logits] + [model.decode(int(t), state) for t in ids[90:119]]
    torch.testing.assert_close(torch.stack(got), want[89:119], rtol=0, atol=1e-5 * want.abs().max().item())


@pytest.mark.parametrize("fractions", [(1.0, 0.5), (0.125, 0.0), (0.0, 0.0)])
def test_fp16_rope_tables_match_reference_across_chunks(monkeypatch, fractions):
    c = Config(head_dim=128, rope={SLIDING: (1e4, fractions[0]), FULL: (1e6, fractions[1])})
    positions = torch.arange(4099)
    layout = rotary.RopeLayout(c)

    def chunk_angles(rows, *args, **kwargs):
        assert len(rows) < len(positions)
        return rope_angles(rows, *args, **kwargs)

    monkeypatch.setattr(rotary, "rope_angles", chunk_angles)
    cos, sin = rotary.rope_tables(c, len(positions))
    assert cos.shape == sin.shape == layout.shape(len(positions))
    assert cos.numel() * cos.element_size() == layout.nbytes(len(positions))
    for kind, span in layout.spans.items():
        reference = rope_angles(positions, c.head_dim, *c.rope[kind])
        if not layout.width:
            assert cos.item() == 1 and sin.item() == 0
            continue
        for actual, expected in ((cos, reference.cos()), (sin, reference.sin())):
            assert actual.dtype == torch.float32 and actual.is_contiguous()
            assert torch.equal(actual[:, span.start : span.stop].view(torch.int32), expected[:, : len(span)].float().view(torch.int32))
        assert (reference[:, len(span) :] == 0).all()


def test_compact_rope_coefficients_stay_inside_each_row():
    # A short final kind wraps speculative vector lanes within the row. The
    # identity still applies to each pair beyond that kind's active span.
    c = Config(head_dim=128, rope={SLIDING: (1e4, 0.125), FULL: (1e6, 0.34375)})
    layout = rotary.RopeLayout(c)
    values = {(0, i): tvm.tirx.FloatImm("float32", i + 2) for i in range(layout.width)}
    analyzer = tvm.arith.Analyzer()
    for span in layout.spans.values():
        for lane in range(c.head_dim // 2):
            for identity in (0.0, 1.0):
                coeff = rotary.rope_coefficient(values, 0, lane, c.head_dim // 2, span, layout.width, identity)
                expected = span.start + lane + 2 if lane < len(span) else identity
                assert analyzer.simplify(coeff).value == expected
