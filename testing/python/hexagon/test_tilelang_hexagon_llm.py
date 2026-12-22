"""LFM2 and LFM3 on Hexagon (examples/hexagon/llm): the reference, the
bundles, and the 4-bit decode and prefill kernels, on small random models
with the real ones' structures (engine/model/tiny.py and engine/weights/tiny_q4.py)."""

import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.config import device_serial, domain_id, hlos, remote_dir
from tilelang.hexagon.runtime.device import AdbConnection
from tilelang.hexagon.runtime.linux_runtime import LinuxConnection
from tilelang.hexagon.intrinsics.panel import unpack_panel
from tilelang.hexagon.runtime.session import lower_kernels

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from engine.weights import bundle  # noqa: E402
from engine.weights import fp16 as convert, panels  # noqa: E402
from engine.kernels.common import kv, rope as rotary  # noqa: E402
from engine.kernels.lfm import decode_fp16  # noqa: E402
from engine.kernels.lfm import prefill_fp16  # noqa: E402
from engine.runtime import stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.kernels.common.sampling import add_gumbel  # noqa: E402
from engine.kernels import make_decode  # noqa: E402
from engine.model.config import CONV, FULL, SLIDING, Config  # noqa: E402
from engine.model.reference import LazyWeights, Model, load_hf_weights, rope_angles  # noqa: E402
from engine.kernels.lfm.prefill_q4 import make_prefill  # noqa: E402
from engine.weights.evaluate import BundleModel, StreamedBundleModel, perplexity  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from engine.model.tiny import random_weights, tiny_lfm3  # noqa: E402
from engine.weights.rtn import rtn  # noqa: E402
from engine.weights.tiny_q4 import tiny, tiny_qwen3  # noqa: E402

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
FP16_SOURCE_TARGET = {"kind": "hexagon", "mcpu": "hexagonv79"}
MULTI_PROCESS = pytest.mark.skipif(
    hlos() == "android" and domain_id() != 3,
    reason="multiple DSP processes on Android require the default cDSP domain",
)


@pytest.mark.parametrize("opt_in", [False, True])
def test_interactive_chat_prefix_reuse_is_opt_in(monkeypatch, opt_in):
    from io import StringIO
    from types import SimpleNamespace

    import generate

    calls = []
    monkeypatch.setattr(generate, "Decoder", lambda *_, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(generate, "Text", lambda *_: SimpleNamespace(chat=lambda messages: [1]))
    monkeypatch.setattr(generate, "reply", lambda *_, reuse=False: calls.append(reuse) or "answer")
    monkeypatch.setattr(sys, "stdin", StringIO("one\ntwo\n"))
    monkeypatch.setattr(sys, "argv", ["generate.py", "host", "device", "checkpoint", "--chat"] + (["--reuse-prefix"] if opt_in else []))
    generate.main()
    assert calls == [opt_in, opt_in]


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    c, w, q = tiny()
    tensors, quant = build_tensors(c, w, q)
    path = str(tmp_path_factory.mktemp("lfm2") / "tiny.bundle")
    config = c.to_dict()
    bundle.write(path, config, tensors, quant)
    return c, w, q, path


@pytest.mark.parametrize("scale", [0x0000, 0x8000, 0x0001, 0x8001, 0x7C00, 0xFC00, 0x7E01, 0x3C00, 0xBC00])
def test_bundle_scale_classification_and_header_only(tmp_path, scale):
    path = str(tmp_path / "scales.bundle")
    values = torch.tensor([0x3C00, 0xBC00, scale], dtype=torch.int32).to(torch.int16).view(torch.float16)
    header = bundle.write(path, {}, {"w.scale": (values, "float16", (3,), "row_major")}, {"w": {"bits": 4}})
    assert bundle.has_normal_scales(path, header) == (scale in (0x3C00, 0xBC00))
    with open(path, "r+b") as f:
        f.truncate(header["data_offset"])
    assert not bundle.has_normal_scales(path, header)


@pytest.mark.parametrize("scale", [1e-12, 2**-24, 2**-14, 0.1])
def test_quantization_records_stored_scale_classification(tmp_path, scale):
    # A small shape sufficient for packing; no device kernel is instantiated.
    c = Config(vocab=128, dim=128, ff=128, heads=2, kv_heads=1, head_dim=64, layer_types=(CONV, FULL))
    weights = random_weights(c)
    q = {name: rtn(t, 4, 64) for name, t in weights.items() if name.endswith("_proj.weight") or ".feed_forward." in name}
    q["lm_head.weight"] = rtn(weights["lm_head.weight"], 8, None)
    q["model.layers.0.conv.in_proj.weight"][1][0, 0] = scale
    tensors, quant = build_tensors(c, weights, q)
    expected = scale >= 2**-14
    assert quant["conv.in_proj"]["normal_scales"] is expected
    assert all(v["normal_scales"] for name, v in quant.items() if name != "conv.in_proj")
    path = str(tmp_path / "quantized.bundle")
    bundle.write(path, c.to_dict(), tensors, quant)
    header = bundle.read_header(path)
    assert bundle.has_normal_scales(path, header) is expected
    with open(path, "r+b") as f:
        f.truncate(header["data_offset"])
    assert bundle.has_normal_scales(path, bundle.read_header(path)) is expected


@pytest.mark.parametrize("recorded", [{}, {"a": True}, {"a": True, "b": True}, {"a": False, "b": True}, {"a": True, "b": False}])
def test_bundle_accepts_mixed_new_and_legacy_scale_metadata(tmp_path, recorded):
    path = str(tmp_path / "mixed.bundle")
    tensors = {name + ".scale": (torch.ones(2).half(), "float16", (2,), "row_major") for name in ("a", "b")}
    quant = {name: {"bits": 4, **({"normal_scales": recorded[name]} if name in recorded else {})} for name in ("a", "b")}
    bundle.write(path, {}, tensors, quant)
    header = bundle.read_header(path)
    assert bundle.has_normal_scales(path, header) is all(recorded.values())
    with open(path, "r+b") as f:
        f.truncate(header["data_offset"])
    assert bundle.has_normal_scales(path, header) is (len(recorded) == 2 and all(recorded.values()))


@pytest.mark.parametrize("recorded", ["true", 1, None, []])
def test_bundle_scale_metadata_requires_a_boolean(tmp_path, recorded):
    path = str(tmp_path / "invalid.bundle")
    header = bundle.write(path, {}, {}, {"w": {"bits": 4, "normal_scales": recorded}})
    with pytest.raises(ValueError, match="normal_scales must be a JSON boolean"):
        bundle.has_normal_scales(path, header)


def test_bundle_holds_the_quantized_weights(tiny_bundle):
    c, w, q, path = tiny_bundle
    model = BundleModel(path)
    for name in (
        "model.layers.0.conv.in_proj.weight",
        "model.layers.1.self_attn.k_proj.weight",
        "model.layers.2.feed_forward.w2.weight",
        "lm_head.weight",
    ):
        codes, scales, bits, group = q[name]
        ref = (codes.float() - 2 ** (bits - 1)) * scales.half().float().repeat_interleave(group, 1)
        torch.testing.assert_close(model.w[name], ref, rtol=0, atol=0)
    torch.testing.assert_close(model.w["model.layers.0.conv.conv.weight"], w["model.layers.0.conv.conv.weight"])


def test_streamed_lfm2_bundle(tiny_bundle, tmp_path):
    c, w, _, path = tiny_bundle
    streamed = tmp_path / "rtn.bundle"
    bundle.write(streamed, c.to_dict(), *build_tensors(c, w))
    assert streamed.read_bytes() == Path(path).read_bytes()
    ids = torch.tensor([11, 23, 19])
    assert StreamedBundleModel(streamed).generate(ids, 3) == BundleModel(path).generate(ids, 3)


def test_qwen3_8b_bundle_shapes():
    # Only the norms are read before writing the first chunk.
    c = Config(vocab=151936, dim=4096, ff=12288, heads=32, kv_heads=8, head_dim=128, layer_types=(FULL,) * 36, bos=None, tied=False)
    w = {"model.embedding_norm.weight": torch.ones(c.dim)}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        for name in ("operator_norm", "ffn_norm"):
            w[p + name + ".weight"] = torch.ones(c.dim)
        for name in ("q_layernorm", "k_layernorm"):
            w[p + "self_attn." + name + ".weight"] = torch.ones(c.head_dim)
    tensors, quant = build_tensors(c, w)
    for name, slices, rows in (("attn.qkv", 2, 6144), ("out_proj", 2, 4096), ("ffn.w13", 2, 24576), ("ffn.w2", 6, 4096)):
        assert tensors[name][1:] == ("int4", (36, slices, rows, 2048), "panel")
        assert tensors[name + ".scale"][1:] == ("float16", (36, slices, rows // 128, 32, 128), "row_major")
    assert tensors["head"][1:] == ("int8", (1, 1, 152064, 4096), "panel")
    assert tensors["head.scale"][1:] == ("float16", (1, 1, 2376, 1, 64), "row_major")
    assert quant["head"]["group"] == 4096 and quant["head"]["padded_rows"] == 152064
    assert tensors["embed"][1:] == ("int8", (151936, 4096), "row_major")
    assert tensors["embed.scale"][1:] == ("float32", (151936,), "row_major")


@pytest.mark.parametrize("tied", [True, False])
def test_qwen3_gptq(tmp_path, monkeypatch, tied):
    from engine.weights import gptq as quantize, q4
    from safetensors.torch import save_file

    # Like 0.6B, the attention output is wider than the residual stream.
    c = Config(vocab=384 if tied else 397, dim=128, ff=384, heads=4, kv_heads=2, head_dim=64, layer_types=(FULL,) * 2, bos=None, tied=tied)
    w = random_weights(c)
    if tied:
        del w["lm_head.weight"]
    save_file(w, tmp_path / "model.safetensors")
    monkeypatch.setattr(Config, "from_hf", lambda _: c)
    monkeypatch.setattr(q4, "SLICE", 128)
    ids = torch.randint(c.vocab, (2050,))
    monkeypatch.setattr(quantize, "_tokenize", lambda *_: ids)

    # One factorization per distinct input. Capture the Hessians before
    # factorization consumes them to check the second layer's calibration.
    inputs = []
    factor = quantize._gptq_factor

    def record(h):
        inputs.append(h.clone())
        return factor(h)

    monkeypatch.setattr(quantize, "_gptq_factor", record)
    q = quantize.calibrate(tmp_path, "train", 2, 4, 64, 8, "cpu")
    weights = LazyWeights(tmp_path)
    path, base = tmp_path / "gptq.bundle", tmp_path / "rtn.bundle"
    try:
        assert [len(h) for h in inputs] == [128, 256, 128, 384] * 2
        monkeypatch.setattr(quantize, "_gptq_factor", factor)
        header = bundle.write(path, c.to_dict(), *build_tensors(c, weights, q))
    finally:
        q.close()
    ref = bundle.write(base, c.to_dict(), *build_tensors(c, weights))
    for name in ("head", "head.scale", "embed", "embed.scale"):
        assert torch.equal(bundle.read_tensor(path, header, name), bundle.read_tensor(base, ref, name))
    for name in ("attn.qkv", "out_proj", "ffn.w13", "ffn.w2"):
        assert not torch.equal(bundle.read_tensor(path, header, name), bundle.read_tensor(base, ref, name))

    model = StreamedBundleModel(path)
    layer = quantize._CalibrationLayer(c, model._for_layer(0).w)
    # Check the shared factors against independently quantized matrices.
    groups = [
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        ("self_attn.out_proj",),
        ("feed_forward.w1", "feed_forward.w3"),
        ("feed_forward.w2",),
    ]
    for h, parts in zip(inputs, groups):
        for part in parts:
            key = f"model.layers.0.{part}.weight"
            codes, scales = quantize.gptq(w[key], h, 4, 64)
            ref = (codes.float() - 8) * scales.half().float().repeat_interleave(64, 1)
            torch.testing.assert_close(layer.w[key], ref, rtol=0, atol=0)

    # Replay the first layer with the weights read back from the actual
    # bundle, then independently form the next Q/K/V input Hessian.
    expected = torch.zeros(c.dim, c.dim)
    for window in ids[:2048].view(2, 1024):
        x = model.embed(window).bfloat16().float()
        y = layer._layer(0, x, layer.new_state(0), 0).bfloat16().float()
        a = layer.normalize(y, w["model.layers.1.operator_norm.weight"], c.eps)
        expected.addmm_(a.t(), a)
    torch.testing.assert_close(inputs[4], expected * (2 / 2048), rtol=0, atol=0)


def test_streamed_qwen3_bundle(tmp_path, monkeypatch):
    from engine.weights import q4 as quantize
    from safetensors.torch import save_file

    # Multiple slices for the projections, one scale over the whole head row.
    monkeypatch.setattr(quantize, "SLICE", 512)
    c, w, q = tiny_qwen3(vocab=3971)
    save_file(w, tmp_path / "model.safetensors")
    path = tmp_path / "qwen3.bundle"
    bundle.write(path, c.to_dict(), *build_tensors(c, LazyWeights(tmp_path)))
    header = bundle.read_header(path)
    assert Config.from_dict(header["config"]) == c
    assert not any(name.startswith("conv") for name in header["tensors"])
    assert header["tensors"]["head"]["shape"] == [1, 1, 4096, c.dim]
    assert header["tensors"]["embed"]["shape"] == [c.vocab, c.dim]
    head = unpack_panel(bundle.read_tensor(path, header, "head"), (4096, c.dim), 8, True)
    assert not head[c.vocab :].any()
    assert not bundle.read_tensor(path, header, "head.scale").flatten()[c.vocab :].any()
    eager, streamed = BundleModel(path), StreamedBundleModel(path)
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        codes, scales, _, _ = q[key]
        if key == "lm_head.weight":
            scales = scales.half().float()
        torch.testing.assert_close(eager.w[key], (codes.float() - 128) * scales, atol=0, rtol=0)
    windows = [torch.tensor([7, 8, c.vocab - 1]), torch.tensor([11, 12, 9, 8])]
    for ids, h in zip(windows, streamed.layer_major(windows), strict=True):
        want, state = eager.prefill(ids)
        got, cache = streamed.prefill(ids)
        assert got.shape == (c.vocab,)
        torch.testing.assert_close(got, want, atol=0, rtol=0)
        torch.testing.assert_close(streamed.logits(h[-1]), want, atol=0, rtol=0)
        for token in (37, 8):
            torch.testing.assert_close(streamed.decode(token, cache), eager.decode(token, state), atol=0, rtol=0)


@pytest.fixture(scope="module")
def tiny_lfm3_bundle(tmp_path_factory):
    c, w = tiny_lfm3()
    path = str(tmp_path_factory.mktemp("lfm3") / "tiny.bundle")
    bundle.write(path, c.to_dict(), convert.build_tensors(c, w), {})
    return c, w, path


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


def test_bundle_chunk_failure_is_atomic(tmp_path):
    path = tmp_path / "model.bundle"
    values = torch.arange(4, dtype=torch.int8)
    bundle.write(path, {}, {"w": (values, "int8", (4,), "row_major")}, {})
    original = path.read_bytes()

    def fail():
        yield values[:2]
        assert path.read_bytes() == original
        raise OSError("late tensor failure")

    with pytest.raises(OSError, match="late tensor failure"):
        bundle.write(path, {}, {"w": (fail, "int8", (4,), "row_major")}, {})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    bundle.write(path, {}, {"w": (values.flip(0), "int8", (4,), "row_major")}, {})
    assert torch.equal(bundle.read_tensor(path, bundle.read_header(path), "w"), values.flip(0))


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


def test_lfm2_legacy_header_and_placement(tiny_bundle, monkeypatch):
    from engine.runtime import decoder as decode
    from tilelang.hexagon.runtime import session

    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)["config"]
    assert "model_type" not in header and "tied" not in header
    assert Config.from_dict(header) == c and c.model_type == "lfm2"

    def fail(*args, **kwargs):
        pytest.fail("invalid placement reached kernel construction or device access")

    monkeypatch.setattr(decode, "make_decode", fail)
    monkeypatch.setattr(session, "device_worker_capacity", fail)
    monkeypatch.setattr(session.Session, "_open", fail)
    for kwargs, message in [
        ({"processes": 2}, "--processes auto or 1"),
        ({"streamed_kv": True}, "--streamed-kv"),
        ({"domains": [3]}, "--domains"),
        ({"tensor_parallel": True}, "--tensor-parallel"),
        ({"prefill_rows": 0}, "--prefill-rows"),
        ({"prefill_rows": 63, "w8a8": False}, "--prefill-rows"),
        ({"max_pos": 64}, "--max-pos"),
    ]:
        with pytest.raises(ValueError, match=message):
            Decoder(path, **kwargs)


@pytest.mark.parametrize("fp16", [False, True])
def test_lfm_forced_token_validation_before_writes(fp16):
    d = Decoder.__new__(Decoder)
    d.c, d.fp16, d.max_tokens, d.max_pos = Config(vocab=32), fp16, 16, 256
    d.tokens, d.sampling = Mock(), Mock()
    for ids in ([1], [1, -1], [32, 1], [0, 32]):
        with pytest.raises(ValueError, match="forced token"):
            d.run(ids, 0, 1, 2)
    d.tokens.write.assert_not_called()
    d.sampling.write.assert_not_called()
    d._write_tokens([0, 31, 32], 2)
    assert d.tokens.write.call_args.args[0].tolist() == [0, 31]


def test_bench_lfm_forced_prompt_needs_output_slot(tiny_bundle, monkeypatch, capsys):
    import bench

    monkeypatch.setattr(bench, "Decoder", lambda *a, **kw: pytest.fail("opened decoder"))
    monkeypatch.setattr(sys, "argv", ["bench", tiny_bundle[-1], "device", "--pp", "4096", "--prefill-rows", "none"])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and "--pp with --prefill-rows none needs one extra token" in capsys.readouterr().err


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


@pytest.mark.parametrize("bos", [None, 1])
def test_perplexity_windows(bos):
    c = Config(vocab=32, dim=16, ff=32, layer_types=(CONV,), bos=bos)
    model = Model(c, random_weights(c))
    ids = torch.randint(c.vocab, (2050,))
    nll = 0.0
    for i in range(2):
        x = ids[i * 1024 : (i + 1) * 1024] if bos is None else torch.cat([torch.tensor([bos]), ids[i * 1023 : (i + 1) * 1023]])
        h = model.run(x, model.new_state())
        nll += torch.nn.functional.cross_entropy(model.logits(h[:-1]), x[1:], reduction="sum").item()
    assert perplexity(model, ids, bos, 2) == math.exp(nll / 2046)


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


def test_crouton_weight_is_the_hmx_weight_layout():
    from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout

    L, K, N = 2, 64, 96
    layout = make_hmx_weight_layout((L, K, N))
    shape = [int(s) for s in layout.get_output_shape()]
    w = torch.arange(L * N * K, dtype=torch.float32).reshape(L, N, K)  # projections [N, K]
    tiles = panels.crouton_weight(w).reshape(-1)
    torch.testing.assert_close(panels.from_crouton_weight(tiles, (L, K, N)), w, rtol=0, atol=0)
    for i, k, n in ((0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 31, 31), (0, 32, 5), (1, 33, 40), (1, 2, 64), (1, 63, 95)):
        flat = 0
        for index, extent in zip(layout.map_forward_index([i, k, n]), shape):
            flat = flat * extent + int(index)
        assert tiles[flat] == w[i, n, k]


def test_fp16_bundle_holds_the_weights(tiny_lfm3_bundle):
    c, w, path = tiny_lfm3_bundle
    c2, w2 = convert.read_weights(path)
    assert c2 == c and w2.keys() == w.keys()
    for name, t in w.items():
        # Projections and the embedding in fp16, the rest in fp32.
        want = t.half().float() if t.dim() == 2 else t
        torch.testing.assert_close(w2[name], want, rtol=0, atol=0, msg=name)
    head = bundle.read_tensor(path, bundle.read_header(path), "head")
    for token in (0, 1, 31, 32, 1234, c.vocab - 1):
        assert torch.equal(panels.embedding(head, token, c.dim), w["model.embed_tokens.weight"][token].half())


def test_fp16_projection_stream_matches_stacked_bundle(tmp_path):
    c = Config(vocab=32, dim=32, ff=32, heads=1, kv_heads=1, head_dim=32, layer_types=(CONV, FULL, CONV))
    w = random_weights(c)
    tensors = convert.build_tensors(c, w)
    tail = tensors["final_norm"]
    projection = tensors["ffn.w2"]
    streamed = tmp_path / "streamed.bundle"
    header = bundle.write(streamed, c.to_dict(), {"ffn.w2": projection, "final_norm": tail}, {})

    packed = panels.crouton_weight(torch.stack([w[f"model.layers.{i}.feed_forward.w2.weight"].half() for i in range(c.layers)]))
    assert torch.equal(next(projection[0]()), packed[0])
    stacked = tmp_path / "stacked.bundle"
    bundle.write(stacked, c.to_dict(), {"ffn.w2": (packed, *projection[1:]), "final_norm": tail}, {})
    assert header["tensors"]["ffn.w2"]["nbytes"] == 6144
    assert header["tensors"]["final_norm"]["offset"] == 8192
    assert streamed.read_bytes() == stacked.read_bytes()


def test_fp16_projection_checks_each_layer_shape(tmp_path):
    c = Config(vocab=32, dim=32, ff=64, heads=1, kv_heads=1, head_dim=32, layer_types=(CONV, FULL))
    w = random_weights(c)
    key = "model.layers.1.feed_forward.w2.weight"
    w[key] = w[key].T
    projection = convert.build_tensors(c, w)["ffn.w2"]
    with pytest.raises(ValueError, match="ffn.w2 layer 1 has shape"):
        bundle.write(tmp_path / "invalid.bundle", {}, {"ffn.w2": projection}, {})


@pytest.mark.parametrize("length", [2, 4])
def test_bundle_checks_streamed_byte_count(tmp_path, length):
    def chunks():
        yield torch.ones(2, dtype=torch.uint8)
        yield torch.ones(length, dtype=torch.uint8)

    with pytest.raises(ValueError, match="weights.*5"):
        bundle.write(tmp_path / "invalid.bundle", {}, {"weights": (chunks, "uint8", (5,), "row_major")}, {})


def test_bundle_rejects_short_reads_before_writing_weights(tmp_path):
    path = tmp_path / "weights.bundle"
    values = torch.arange(8, dtype=torch.float16).reshape(2, 4)
    tensor = (values, "float16", (2, 4), "row_major")
    header = bundle.write(path, {}, {"first": tensor, "second": tensor}, {})
    start = header["data_offset"] + header["tensors"]["second"]["offset"]
    with path.open("r+b") as f:
        f.truncate(start + 8)

    first, second = Mock(), Mock()
    session = Mock()
    session.buffer.side_effect = [first, second]
    with pytest.raises(ValueError, match=r"second: expected 16 bytes .*read 8"):
        bundle.load(session, path)
    first.write.assert_called_once_with(values.numpy().tobytes())
    second.write.assert_not_called()
    first.free.assert_called_once_with()
    second.free.assert_called_once_with()
    with pytest.raises(ValueError, match=r"second: expected 16 bytes .*read 8"):
        bundle.read_tensor(path, header, "second")

    dst = Mock()
    with pytest.raises(ValueError, match=r"second: expected 8 bytes .*read 0"):
        bundle.load_part(dst, path, header, "second", start=1, count=1)
    dst.write.assert_not_called()
    bundle.load_part(dst, path, header, "second", start=0, count=1)
    dst.write.assert_called_once_with(values[0].numpy().tobytes())


# The whole-model lowering tests pair each architecture with one of the
# cooperative settings rather than taking the full cross: their assertions
# depend on `cooperative` only, and the arch-specific lowering is checked by
# the tests of each pass (and test_fp16_kernels_lower_v73_dma_descriptors).
# The fp16 tests use the other pairing for the other model, so every (arch,
# cooperative) pair is still lowered for the fp16 kernels.
ARCH_COOPERATIVE = [("v73", False), ("v75", True), ("v79", True)]
FP16_ARCH_COOPERATIVE = [("lfm2", arch, cooperative) for arch, cooperative in ARCH_COOPERATIVE] + [
    ("lfm3", arch, not cooperative) for arch, cooperative in ARCH_COOPERATIVE
]


@pytest.mark.parametrize(("arch", "cooperative"), ARCH_COOPERATIVE)
def test_decode_is_one_cycle_of_phases(tiny_bundle, arch, cooperative):
    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)
    shapes = {k: tuple(v["shape"]) for k, v in header["tensors"].items()}
    target = determine_target({"kind": "hexagon", "mcpu": f"hexagon{arch}"}, return_object=True)
    # Exercise the production default as well as the explicit ordinary opt-out.
    options = {} if cooperative else {"cooperative": False}
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
        art = tilelang.lower(
            make_decode(c, shapes, 256, 64, **options), target=target, enable_host_codegen=False, enable_device_compile=False
        )
    source = art.kernel_source
    if cooperative:
        assert "#define TL_HEXAGON_USES_COOPERATIVE 1" in source
        assert "tl_cooperative_parallel_for<false>" in source
        assert source.count("tl_cooperative_checkpoint(") > 4 * c.layers + 1
        assert "tl_cooperative_dma_scope<decltype(tl_dma_async)>" in source
    else:
        # Four barriers a layer and one after the head; the GEMVs are calls.
        assert source.count("tl_grid_sync(") == 4 * c.layers + 1
        assert "TL_HEXAGON_USES_COOPERATIVE" not in source
    assert "tl_hvx_gemm_int_scaled<" in source


def _reference(model, tokens, n, n_forced):
    """The tokens of n greedy steps from tokens[:n_forced], the last step's
    logits, and the log-probabilities of the forced next tokens."""
    state = model.new_state()
    out, logits, scores = list(tokens[:n_forced]), None, []
    for t in range(n):
        logits = model.logits(model.run(torch.tensor([out[t]]), state)[-1])
        if t + 1 >= n_forced:
            out.append(int(logits.argmax()))
        else:
            scores.append(torch.log_softmax(logits.double(), -1)[out[t + 1]].item())
    return out, logits, scores


@DEVICE
def test_decode_matches_the_reference(tiny_bundle):
    _, _, _, path = tiny_bundle
    prompt = [1, 523, 77, 1999, 3001, 12, 8, 4000]
    n_forced, n = len(prompt), len(prompt) + 8 - 1
    with torch.no_grad():
        ref_tokens, ref_logits, ref_scores = _reference(BundleModel(path), prompt, n, n_forced)
    decoder = Decoder(path, max_pos=256, max_tokens=64, w8a8=False)
    try:
        for _ in range(2):  # the second call starts over from reset state
            decoder.reset()
            tokens, logits = decoder.run(prompt, 0, n, n_forced)
            assert tokens == ref_tokens
            torch.testing.assert_close(logits, ref_logits, rtol=1e-3, atol=1e-3 * ref_logits.abs().max().item())
        # The log-probabilities of the prompt's tokens, every one forced.
        scores = decoder.score(prompt)
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(ref_scores), rtol=1e-3, atol=1e-3)
    finally:
        decoder.close()


@pytest.mark.parametrize(
    "rows,capacity,n_prompt,n_new,chunk,fp16",
    [
        (None, 32, 1, 32, 32, False),
        (None, 8, 23, 15, 12, True),
        (None, 2, 5, 3, 1, False),
        (8, 11, 29, 18, 16, True),
        (8, 3, 10, 4, 16, False),
        (8, 3, 10, 4, 16, True),
        (None, 16, 4, 6, 16, False),
    ],
)
def test_stream_bounds_token_storage_without_repeating_positions(rows, capacity, n_prompt, n_new, chunk, fp16):
    class Calls(Decoder):
        def reset(self):
            self.consumed = []
            self.calls = []

        def prefill(self, ids, pos0):
            assert pos0 == len(self.consumed)
            assert len(ids) <= capacity
            assert self.fp16 or pos0 + -(-len(ids) // rows) * rows <= self.max_pos
            self.consumed.extend(ids)
            self.calls.append("prefill")

        def _decode(self, ids, pos0, n, n_forced, temperature, seed):
            assert pos0 == len(self.consumed) and n + 1 <= capacity
            assert n_forced == len(ids) and (temperature, seed) == (0.7, 21)
            out = list(ids)
            for step in range(n):
                self.consumed.append(out[step])
                if step + 1 >= n_forced:
                    out.append((out[step] + pos0 + step + seed) % 101)
            self.calls.append("decode")
            self.output = out

        def _read_tokens(self, first, count):
            return self.output[first : first + count]

    decoder = Calls.__new__(Calls)
    decoder.prefill_rows, decoder.max_tokens, decoder.max_pos, decoder.fp16 = rows, capacity, n_prompt + n_new - 1, fp16
    prompt, expected = list(range(n_prompt)), []
    for pos in range(n_prompt - 1, n_prompt - 1 + n_new):
        expected.append(((expected[-1] if expected else prompt[-1]) + pos + 21) % 101)
    parts = list(decoder.stream(prompt, n_new, 0.7, 21, chunk))
    assert all(1 <= len(part) <= chunk for part in parts)
    assert [token for part in parts for token in part] == expected
    assert decoder.consumed == prompt + expected[:-1]
    if not rows and n_prompt + n_new <= capacity:
        assert decoder.calls == ["decode"]
    assert decoder.generate(prompt, n_new, 0.7, 21) == expected


def test_decode_reads_only_the_requested_outputs():
    from unittest.mock import Mock, call

    decoder = Decoder.__new__(Decoder)
    decoder.max_tokens, decoder.max_pos, decoder.prefill_rows = 4, 64, None
    decoder.reset, decoder._decode = Mock(), Mock()
    decoder.tokens, decoder.logits, decoder.scores = Mock(), Mock(), Mock()
    tokens = torch.tensor([5, 7, 11, 13], dtype=torch.int32).numpy().tobytes()
    decoder.tokens.read.side_effect = lambda size, offset: tokens[offset : offset + size]
    decoder.logits.read.return_value = torch.tensor([0.5]).numpy().tobytes()
    decoder.scores.read.return_value = torch.tensor([-0.25, -0.75]).numpy().tobytes()

    out, logits = decoder.run([5, 7], 0, 3, 2)
    assert out == [5, 7, 11, 13] and logits.tolist() == [0.5]
    decoder.logits.read.assert_called_once_with()
    decoder.tokens.read.assert_called_once_with(16, offset=0)
    decoder.tokens.read.reset_mock()
    decoder.logits.read.reset_mock()

    assert decoder.score([5, 7, 11]) == [-0.25, -0.75]
    decoder.scores.read.assert_called_once_with(8)
    decoder.tokens.read.assert_not_called()

    # The first call consumes a fully forced prompt window. The two calls
    # producing tokens need only their new suffixes, even across a yield.
    stream = decoder.stream([2, 3, 5, 7, 11], 3, chunk=2)
    part = next(stream)
    assert part == [11, 13]
    part.clear()
    assert next(stream) == [7]
    assert decoder.tokens.read.call_args_list == [call(8, offset=8), call(4, offset=4)]
    assert decoder._decode.call_args.args[0] == [13]
    decoder.logits.read.assert_not_called()
    decoder.scores.read.assert_called_once_with(8)


def test_generation_rejects_impossible_requests_before_mutating_state():
    decoder = Decoder.__new__(Decoder)
    decoder.max_pos, decoder.max_tokens = 4, 4
    assert decoder.generate([1], 0) == []
    for prompt, n, chunk in (([], 1, 1), ([1], -1, 1), ([1], 1, 0), ([1, 2], 4, 2)):
        with pytest.raises(ValueError):
            list(decoder.stream(prompt, n, chunk=chunk))
    decoder.max_tokens = 1
    with pytest.raises(ValueError, match="storage"):
        decoder.generate([1], 1)


@DEVICE
@pytest.mark.parametrize("model", ["quantized", "lfm3"])
def test_generation_with_short_token_buffer_matches_single_steps(model, tiny_bundle, fp16_bundle):
    path = tiny_bundle[-1] if model == "quantized" else fp16_bundle(model)
    decoder = Decoder(path, max_pos=256, max_tokens=8, prefill_rows=None)
    prompt = [1, 523, 77, 1999, 3001, 12, 8, 4000, 5, 93, 78]
    try:
        for temperature in (0, 0.8):
            decoder.reset()
            for pos, token in enumerate(prompt[:-1]):
                decoder.run([token, prompt[pos + 1]], pos, 1, 2, temperature, 17)
            expected, token = [], prompt[-1]
            for pos in range(len(prompt) - 1, len(prompt) - 1 + 15):
                out, _ = decoder.run([token], pos, 1, 1, temperature, 17)
                token = out[-1]
                expected.append(token)
            assert decoder.generate(prompt, 15, temperature, 17) == expected

        # Stop inside the first chunk, then append a turn longer than scratch.
        # The saved convolution state precedes prompt[-1]. The reused suffix
        # and sampled continuation must agree with a seeded full replay.
        first = next(decoder.stream(prompt, 10, 0.8, 17, chunk=5, reuse=True))
        second = prompt + [first[0], (first[1] + 1) % decoder.c.vocab] + prompt[:8]
        timings = []
        actual = [t for part in decoder.stream(second, 15, 0.8, 17, timings=timings, reuse=True) for t in part]
        assert sum(steps for _, steps, _ in timings) == len(second) - len(prompt) + 15
        assert actual == decoder.generate(second, 15, 0.8, 17)
    finally:
        decoder.close()


@DEVICE
def test_sampling_seed_bits_and_highest_bin():
    # At seed 26, position 0, the hash of vocabulary index 118408 ends
    # in the highest bin. Its fp32 midpoint rounds to 1 before clamping.
    @T.prim_func
    def sample(scores: T.Tensor((1, 32), "float32"), seed: T.int32):
        with T.Kernel(1):
            hx = T.alloc_shared((1, 32), "uint32")
            hy = T.alloc_shared((1, 32), "uint32")
            add_gumbel(scores, T.float32(1), seed, 0, 118400, hx, hy)

    kernel = tilelang.compile(sample, target="hexagon")
    try:

        def noise(seed):
            scores = torch.zeros((1, 32))
            kernel(scores, seed)
            return scores

        scores = noise(26)
        assert scores.isfinite().all()
        expected = -torch.log(-torch.log(torch.tensor(1.0 - 2.0**-24)))
        torch.testing.assert_close(scores[0, 8], expected)
        for bit in range(16, 24):
            assert not torch.equal(noise(26 | (1 << bit)), scores)
        maximum = (1 << 24) - 1
        assert torch.equal(noise(maximum), noise(maximum))
    finally:
        kernel.adapter.close()


@DEVICE
def test_decode_samples_at_a_temperature(tiny_bundle):
    _, _, _, path = tiny_bundle
    prompt = [1, 523, 77, 1999, 3001, 12, 8, 4000]
    decoder = Decoder(path, max_pos=256, max_tokens=64, w8a8=False)
    try:
        greedy = decoder.generate(prompt, 12)
        # Near zero, the noise cannot move the argmax.
        assert decoder.generate(prompt, 12, temperature=1e-6, seed=5) == greedy
        a = decoder.generate(prompt, 12, temperature=1.0, seed=1)
        assert decoder.generate(prompt, 12, temperature=1.0, seed=1) == a
        assert decoder.generate(prompt, 12, temperature=1.0, seed=2) != a
        assert decoder.generate(prompt, 12, temperature=1.0, seed=1 + (1 << 16)) != a
        # A stream of decode calls gives the tokens of one call.
        assert [t for part in decoder.stream(prompt, 12, temperature=1.0, seed=1, chunk=5) for t in part] == a
    finally:
        decoder.close()


@DEVICE
def test_a_decoder_reads_its_bundle_on_the_device(tiny_bundle, tmp_path):
    """Header-only metadata selects normal-scale prefill before device decode."""
    _, _, _, path = tiny_bundle
    head = tmp_path / "head.bundle"
    with open(path, "rb") as f:
        head.write_bytes(f.read(bundle.read_header(path)["data_offset"]))
    assert bundle.has_normal_scales(str(head), bundle.read_header(str(head)))
    connection_cls = LinuxConnection if hlos() == "linux" else AdbConnection
    connection = connection_cls(serial=device_serial(), workdir=f"{remote_dir(hlos())}/test_lfm_{os.getpid()}_{tmp_path.name}")
    prompt = [1, 523, 77, 1999, 3001, 12, 8, 4000]
    with torch.no_grad():
        want = BundleModel(path).generate(torch.tensor(prompt), 8)
    try:
        on_device = connection.push(path, "weights.bundle")
        on_device_head = connection.push(str(head), "header.bundle")
        decoder = Decoder(str(head), on_device, max_pos=256, max_tokens=256, prefill_rows=128, w8a8=False)
        try:
            assert decoder.generate(prompt, 8) == want
            with pytest.raises(ValueError, match="ends inside"):
                bundle.load(decoder.session, str(head), on_device_head)
        finally:
            decoder.close()
    finally:
        connection.cleanup()


@pytest.fixture(scope="module")
def fp16_bundle(tmp_path_factory):
    """The fp16 bundle of the tiny LFM2 or LFM3 (`fp16_bundle(model)`), written
    once for the module: each is a few hundred MB."""
    paths = {}

    def path(model: str) -> str:
        if model not in paths:
            c, w = tiny_lfm3() if model == "lfm3" else tiny()[:2]
            paths[model] = str(tmp_path_factory.mktemp(f"fp16_{model}") / f"{model}.bundle")
            bundle.write(paths[model], c.to_dict(), convert.build_tensors(c, w), {})
        return paths[model]

    return path


@pytest.mark.parametrize(("model", "arch", "cooperative"), FP16_ARCH_COOPERATIVE)
def test_fp16_decode_is_one_step_of_phases(model, arch, cooperative, fp16_bundle):
    c = Config.from_dict(bundle.read_header(fp16_bundle(model))["config"])
    target = determine_target({"kind": "hexagon", "mcpu": f"hexagon{arch}"}, return_object=True)
    options = {} if cooperative else {"cooperative": False}
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
        art = tilelang.lower(
            decode_fp16.make_decode(c, 256, 64, **options), target=target, enable_host_codegen=False, enable_device_compile=False
        )
    source = art.kernel_source
    if cooperative:
        assert "tl_cooperative_parallel_for<false>" in source
        assert source.count("tl_cooperative_checkpoint(") > 4 * c.layers + 1
        assert "tl_cooperative_dma_scope<decltype(tl_dma_async)>" in source
        assert "tl_grid_sync(" not in source
    else:
        assert source.count("tl_grid_sync(") == 4 * c.layers + 1
        assert "TL_HEXAGON_USES_COOPERATIVE" not in source
    assert "tl_hvx_gemm_weight<" in source


def test_stage_buffers_check_the_complete_mapping_before_allocating():
    plan = stages.BufferPlan(2, budget=100)
    plan.add("shared", 40)
    plan.add("first", 40, [0])
    plan.add("last", 50, [1])
    plan.temporary[0] = 20
    assert plan.check() == [100, 90]
    session = Mock()
    plan.allocate(session, "unused", None)
    assert [call.args for call in session.buffer.call_args_list] == [(50, [1]), (40, None), (40, [0])]

    session.reset_mock()
    plan.add("scratch", 11, [1])
    with pytest.raises(ValueError, match="process 1 needs 101 bytes"):
        plan.allocate(session, "unused", None)
    session.buffer.assert_not_called()
    plan = stages.BufferPlan(1, budget=4 << 30)
    plan.add("too large", 1 << 31)
    with pytest.raises(ValueError, match="too large"):
        plan.allocate(session, "unused", None)
    session.buffer.assert_not_called()

    plan = stages.BufferPlan(2, budget=100)
    plan.add("shared", 90, [0, 0, 1])
    assert plan.check() == [90, 90]
    plan.add("invalid", 10, [-1])
    with pytest.raises(ValueError, match="invalid process mappings"):
        plan.allocate(session, "unused", None)
    session.buffer.assert_not_called()


def test_fp16_stage_plan_includes_placeholders_scratch_and_embedding_part(fp16_bundle, monkeypatch):
    header = bundle.read_header(fp16_bundle("lfm2"))
    c = Config.from_dict(header["config"])
    parts, plan, row_major = stages.plan_fp16(c, header, 512, 3, 64, 128)
    assert row_major
    assert [(s.layers, s.process, s.first, s.last) for s in parts] == [
        (range(1), 0, True, False),
        (range(1, 2), 1, False, False),
        (range(2, 3), 2, False, True),
    ]
    b = plan.buffers
    assert b["embed"].processes == [0] and b["head"].processes == [2]
    assert b["cos"].processes == b["sin"].processes == [1]
    assert b["xs"].processes is b["x"].processes is None
    assert b[0, "head"].nbytes == 4096 and b[1, "embed"].nbytes == 64
    assert b[0, "kv_k"].nbytes == c.kv_heads * kv.EMPTY_ROWS * c.head_dim * 2
    assert b[1, "qs"].nbytes == 128 * c.heads * c.head_dim * 2
    assert b[1, "conv"].fill is None and b[0, "conv"].fill is not None
    assert b[1, "conv"].nbytes == bundle.part_nbytes(header, "conv", 1)
    assert plan.temporary == [decode_fp16.embedding_blocks(c) * 32 * c.dim * 2, 0, 0]
    assert all(b[i, "scratch", j].processes == [i] for i in range(3) for j in range(5))

    # Only real stack slices get initializers. A conv index counts conv layers.
    session = Mock()
    session.buffer.side_effect = lambda n, procs: Mock(nbytes=n)
    load = Mock()
    monkeypatch.setattr(bundle, "load_part", load)
    bufs = plan.allocate(session, "local", "remote")
    assert [buf.nbytes for buf in bufs.values()] == sorted((buf.nbytes for buf in b.values()), reverse=True)
    load.assert_any_call(bufs[2, "conv"], "local", header, "conv", 1, 1, "remote")
    load.assert_any_call(bufs[1, "attn.qkv"], "local", header, "attn.qkv", 0, 1, "remote")
    assert all(call.args[0] is not bufs[1, "conv"] for call in load.call_args_list)
    assert bufs[1, "kinds"].write.call_args.args[0].tolist() == prefill_fp16.kinds_table(c, 512, range(1, 2))


@pytest.mark.parametrize(("arch", "budget"), [("v73", 3584), ("v79", 3960)])
def test_fp16_target_mapping_limit(fp16_bundle, arch, budget):
    header = bundle.read_header(fp16_bundle("lfm3"))
    c = Config.from_dict(header["config"])
    _, plan, _ = stages.plan_fp16(c, header, 512, 2, 64, 128, target={"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    assert plan.budget == budget << 20
    assert plan.turn_bytes == plan.page_size == 4096


def test_fp16_planning_falls_back_before_opening_a_session(fp16_bundle, monkeypatch):
    from tilelang.hexagon.runtime.session import Session

    path = fp16_bundle("lfm3")
    header = bundle.read_header(path)
    c = Config.from_dict(header["config"])
    _, plan, row_major = stages.plan_fp16(c, header, 512, 1, 64, 128)
    assert row_major
    # A process can drop the copy, then split only if the tiled head also fails.
    minimum = plan.check()[0] - stages.embedding_nbytes(c)
    assert minimum > stages.stage_bytes(c, header, 512, range(c.layers))
    monkeypatch.setattr(stages, "PROCESS_BUDGET", minimum)
    parts, plan, row_major = stages.plan_fp16(c, header, 512, "auto", 64, 128)
    assert len(parts) == 1 and not row_major and "embed" not in plan.buffers
    monkeypatch.setattr(stages, "PROCESS_BUDGET", minimum - 1)
    assert len(stages.plan_fp16(c, header, 512, "auto", 64, 128)[0]) == 2

    def unexpected(*args, **kwargs):
        pytest.fail("over-budget placement reached session startup or table creation")

    monkeypatch.setattr(Session, "__init__", unexpected)
    monkeypatch.setattr(rotary, "rope_tables", unexpected)
    with pytest.raises(ValueError, match="process 0 needs .* including scratch"):
        Decoder(path, max_pos=512, max_tokens=64, prefill_rows=128, processes=1)


def test_fp16_stage_setup_closes_the_session_on_mapping_failure(fp16_bundle, monkeypatch):
    import tilelang.hexagon.runtime.session as runtime

    session = Mock()
    session.buffer.side_effect = [Mock(), RuntimeError("map failed")]
    monkeypatch.setattr(runtime, "Session", Mock(MAX_PROCESSES=runtime.Session.MAX_PROCESSES, return_value=session))
    monkeypatch.setattr(decode_fp16, "make_decode", Mock())
    monkeypatch.setattr(decode_fp16, "make_embedding", Mock())
    monkeypatch.setattr(bundle, "load_part", Mock())
    with pytest.raises(RuntimeError, match="map failed"):
        Decoder(fp16_bundle("lfm3"), max_pos=512, max_tokens=64, prefill_rows=None, processes=2)
    session.close.assert_called_once_with()
    session.pipeline.assert_not_called()


def test_stage_pipeline_preserves_processes_steps_and_device_time():
    from tilelang.hexagon.runtime.session import Session

    session = Mock(kernels=["d0", "d1", "p0", "p1"], STEP=Session.STEP)
    session.last_run_seconds.side_effect = [0.25, 0.5, 1.0]
    parts = [stages.Stage(0, range(2), 1, True, False), stages.Stage(1, range(2, 3), 0, False, True)]
    args = [["x", 9], ["y", 9]]
    assert stages.run_pipeline(session, parts, 2, args, 257) == 1.75
    assert args == [["x", 9], ["y", 9]]
    calls = [call.args for call in session.pipeline.call_args_list]
    assert [n for _, n in calls] == [128, 128, 1]
    for (batch, _), start in zip(calls, (0, 128, 256), strict=True):
        assert [(k, p, a[:-1], a[-1].first) for k, p, a in batch] == [("p0", 1, args[0], start), ("p1", 0, args[1], start)]


def test_fp16_embeds_row_major_where_it_takes_no_process_more(fp16_bundle, monkeypatch):
    """The copy maps in the first of several stages instead of the head, and
    in one stage beside the head only if both fit a process."""
    header = bundle.read_header(fp16_bundle("lfm3"))
    c = Config.from_dict(header["config"])
    one, two = [range(4)], [range(2), range(2, 4)]
    head = header["tensors"]["head"]["nbytes"]
    alone = stages.stage_bytes(c, header, 256, range(4))
    assert stages.stage_bytes(c, header, 256, range(4), True) == alone + stages.embedding_nbytes(c)
    assert stages.stage_bytes(c, header, 256, range(2)) == stages.stage_bytes(c, header, 256, range(2), True)
    assert stages.embedding_nbytes(c) == head
    for budget, rows in ((alone + head, True), (alone + head - 1, False)):
        monkeypatch.setattr(stages, "PROCESS_BUDGET", budget)
        assert stages.row_major_embedding(c, header, 256, one) is rows
        assert stages.row_major_embedding(c, header, 256, two)


@pytest.mark.parametrize("cooperative", [False, True])
def test_fp16_stages_split_the_layers(cooperative, fp16_bundle):
    """A model over several DSP processes: each stage a run of the layers, the
    largest as small as can be; the embedding in the first, the head in the
    last, and the residual handed on between."""
    path = fp16_bundle("lfm3")
    header = bundle.read_header(path)
    c = Config.from_dict(header["config"])
    assert stages.plan_stages(c, header, 256) == [range(4)]
    assert stages.plan_stages(c, header, 256, 2) == [range(2), range(2, 4)]
    assert stages.plan_stages(c, header, 256, 4) == [range(i, i + 1) for i in range(4)]
    target = determine_target(FP16_SOURCE_TARGET, return_object=True)
    options = {} if cooperative else {"cooperative": False}
    for layers in (range(2), range(1, 3), range(2, 4), range(1), range(1, 2), range(3, 4)):
        with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
            art = tilelang.lower(
                decode_fp16.make_decode(c, 256, 64, layers, **options),
                target=target,
                enable_host_codegen=False,
                enable_device_compile=False,
            )
        barrier = "tl_cooperative_checkpoint(" if cooperative else "tl_grid_sync("
        minimum = 4 * len(layers) + (layers.stop == c.layers)
        assert art.kernel_source.count(barrier) >= minimum
        # Conv-only, full-only and sliding-only stages must all retain uniform
        # checkpoints, including stages without the embedding or the LM head.
        ((_, stage_source, _, _),) = lower_kernels(
            [(prefill_fp16.make_prefill(c, 128, 256, 64, layers, **options), [])], target=FP16_SOURCE_TARGET
        )
        assert ("TL_HEXAGON_USES_COOPERATIVE" in stage_source) is cooperative
    ((_, source, _, _),) = lower_kernels(
        [(prefill_fp16.make_prefill(c, 128, 256, 64, range(1, 3), **options), [])], target=FP16_SOURCE_TARGET
    )
    assert source.count("for (int32_t layer = 0; layer < 2; ++layer)") == 1


# Runs over DSP processes: the tiny LFM3's layers two a stage, and the tiny
# LFM2's one a stage, of which the first and the last have no attention and
# the middle one neither the embedding nor the head.
STAGES = [
    ("lfm2", 1),
    ("lfm3", 1),
    pytest.param("lfm3", 2, marks=MULTI_PROCESS),
    pytest.param("lfm2", 3, marks=MULTI_PROCESS),
]


@DEVICE
@pytest.mark.parametrize(("model", "processes"), STAGES)
def test_fp16_decode_matches_the_reference(model, processes, fp16_bundle):
    path = fp16_bundle(model)
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    torch.manual_seed(2)
    # Past the tiny LFM3's sliding window of 48 positions.
    prompt = torch.randint(0, c.vocab, (60,)).tolist()
    n_forced, n = len(prompt), len(prompt) + 8 - 1
    with torch.no_grad():
        ref_tokens, ref_logits, ref_scores = _reference(ref, prompt, n, n_forced)
    decoder = Decoder(path, max_pos=256, max_tokens=128, processes=processes)
    assert len(decoder.stages) == processes
    try:
        tokens, logits = decoder.run(prompt, 0, n, n_forced)
        assert tokens == ref_tokens
        torch.testing.assert_close(logits, ref_logits, rtol=0, atol=2e-3 * ref_logits.abs().max().item())
        # The log-probabilities of the prompt's tokens, every one forced.
        scores = decoder.score(prompt)
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(ref_scores), rtol=2e-3, atol=2e-3)
    finally:
        decoder.close()


@DEVICE
@pytest.mark.parametrize(
    ("processes", "blocks"), [(1, None), (1, 32), pytest.param(2, None, marks=MULTI_PROCESS), pytest.param(2, 32, marks=MULTI_PROCESS)]
)
def test_fp16_embedding_is_the_head_row_major(processes, blocks, fp16_bundle, monkeypatch):
    """The Decoder writes the embedding row-major from the head's tiles
    (decode_fp16.make_embedding): from the head the first process maps, or
    from the bundle a part at a time; in one call, or (`blocks`) several."""
    if blocks is not None:
        monkeypatch.setattr(decode_fp16, "embedding_blocks", lambda c: blocks)
    path = fp16_bundle("lfm3")
    c, w = convert.read_weights(path)
    decoder = Decoder(path, max_pos=256, max_tokens=128, prefill_rows=None, processes=processes)
    try:
        assert len(decoder.stages) == processes
        rows = torch.frombuffer(bytearray(decoder.embedding.read()), dtype=torch.float16).view(c.vocab, c.dim)
        assert torch.equal(rows, w["model.embed_tokens.weight"].half())
    finally:
        decoder.close()


def _assert_prefill_norm_path(source, direct=False):
    if not direct:
        assert re.search(r"\bvoid\* rows =", source)
        assert "tl_crouton_copy" in source
        return
    # Both paths scale FP32 values, round once to FP16 and store a whole
    # physical register into a, with no intermediate row-major buffer.
    assert not re.search(r"\bvoid\* rows =", source)
    stores = [line for line in source.splitlines() if re.search(r"\*\(half(?:32|64)\*\)\(a_w \+", line)]
    # A stored value or row scale may be bound to a register first.
    defined = dict(re.findall(r"^\s*\w+ (\w+) = (.*);$", source, re.M))

    def expanded(line):
        for _ in range(3):
            line = re.sub(r"\b(value\w*|scalar\w*)\b", lambda m: "(" + defined.get(m.group(1), m.group(1)) + ")", line)
        return line

    assert stores and all("nw" in expanded(line) and "ss" in expanded(line) for line in stores), stores
    assert not re.search(r"a_w\[[^\]]*\] =", source)


@pytest.mark.parametrize(("model", "arch", "cooperative"), FP16_ARCH_COOPERATIVE)
def test_fp16_prefill_is_one_loop_over_the_layers(model, arch, cooperative, fp16_bundle):
    c = Config.from_dict(bundle.read_header(fp16_bundle(model))["config"])
    target = {"kind": "hexagon", "mcpu": f"hexagon{arch}"}
    options = {} if cooperative else {"cooperative": False}
    ((_, source, _, _),) = lower_kernels([(prefill_fp16.make_prefill(c, 128, 256, 64, **options), [])], target=target)
    # A loop at run time, whatever the depth; the projections are calls of
    # the HMX GEMM.
    assert source.count(f"for (int32_t layer = 0; layer < {c.layers}; ++layer)") == 1
    assert "tl_hexagon_hmx_gemm<" in source
    assert ("#define TL_HEXAGON_USES_COOPERATIVE 1" in source) is cooperative
    if cooperative:
        assert "tl_cooperative_parallel_for<true>" in source
        assert re.search(r"tl_cooperative_checkpoint\(\w+, tl_dma_async\)", source)
        assert "tl_grid_sync(" not in source
    _assert_prefill_norm_path(source)


@pytest.mark.parametrize("model", ["lfm2", "lfm3"])
@pytest.mark.parametrize("phase", ["decode", "prefill"])
@pytest.mark.parametrize("row_major", [True, False])
def test_fp16_kernels_lower_v73_dma_descriptors(model, phase, row_major, fp16_bundle):
    c = Config.from_dict(bundle.read_header(fp16_bundle(model))["config"])
    options = {"row_major_embedding": row_major}
    kernel = decode_fp16.make_decode(c, 256, 64, **options) if phase == "decode" else prefill_fp16.make_prefill(c, 128, 256, 64, **options)
    ((_, source, _, _),) = lower_kernels([(kernel, [])], target={"kind": "hexagon", "mcpu": "hexagonv73"})
    calls = [line for line in source.splitlines() if "tl_hexagon_dma_async_submit(" in line]
    geometry = [
        tuple(map(int, match.groups()))
        for line in calls
        if (match := re.search(r"\(uint32_t\)(\d+), \(uint32_t\)(\d+), \(uint32_t\)(\d+), \(uint32_t\)(\d+), \d+\)\)", line))
    ]
    assert len(geometry) == len(calls) and calls
    # The embedding is a row of the row-major copy (make_embedding), D fp16,
    # or D / 2 rows of a token's pair from the head's tiles.
    if row_major:
        assert (2 * c.dim, 2 * c.dim, 2 * c.dim, 1) in geometry
    else:
        assert (4, 128, 4, c.dim // 2) in geometry
    for dst_stride, src_stride, width, rows in geometry:
        if rows > 1:
            assert 0 < width <= min(dst_stride, src_stride) <= max(dst_stride, src_stride) <= 65535
            assert rows <= 65535
        else:
            assert rows == 1 and dst_stride == src_stride == width
    assert "tl_hexagon_dma_async_wait(" in source


def _kv_errors(decoder, state, n, rel) -> list:
    """The relative errors of each attention layer's keys and values in the
    device's caches against the reference's, at the positions of [0, n) the
    caches hold: all of them, or a sliding window's ring's."""
    errors = []
    for ai, (k, v, positions) in enumerate(decoder.kv_positions(n)):
        errors += [rel(k, state.k[ai][:, positions]), rel(v, state.v[ai][:, positions])]
    return errors


# The prefill tests' Decoders (512 positions and tokens, 128-row prefill), by
# (model, processes, row-major embedding): one built per configuration and
# shared by the tests that use it. The value of the module-scoped parameter
# groups those tests together, and pytest closes a Decoder before it builds
# the next, so one is open at a time.
PREFILL_DECODERS = [
    pytest.param((*stage.values, row_major), marks=stage.marks, id=f"{row_major}-{stage.values[0]}-{stage.values[1]}")
    for row_major in (True, False)
    for stage in (entry if hasattr(entry, "marks") else pytest.param(*entry) for entry in STAGES)
]
# The Decoder's own choice for the first three stage plans is the row-major
# copy (checked by the test that takes the default).
DEFAULT_PREFILL_DECODERS = [pytest.param(*p.values, marks=p.marks, id=p.id.split("-", 1)[1]) for p in PREFILL_DECODERS[:3]]


@pytest.fixture(scope="module")
def prefill_decoder(request, fp16_bundle):
    model, processes, row_major = request.param
    path = fp16_bundle(model)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stages, "row_major_embedding", lambda *args: row_major)
        decoder = Decoder(path, max_pos=512, max_tokens=512, prefill_rows=128, processes=processes)
    assert decoder.row_major_embedding is row_major
    try:
        yield SimpleNamespace(decoder=decoder, model=model, processes=processes, row_major=row_major, path=path)
    finally:
        decoder.close()


@DEVICE
@pytest.mark.parametrize("prefill_decoder", PREFILL_DECODERS, indirect=True)
def test_fp16_prefill_matches_the_reference(prefill_decoder):
    """The prefill, then the decode, against the reference: the first stage
    embeds from the row-major copy, or from the head's tiles where the copy
    would take a process more (stages.row_major_embedding)."""
    decoder, model, path = prefill_decoder.decoder, prefill_decoder.model, prefill_decoder.path
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    torch.manual_seed(1)
    # The tiny LFM2 ends in a convolution. A final chunk of one token keeps
    # one token from its previous state. The LFM3 runs past its sliding window.
    n = 129 if model == "lfm2" else 200
    prompt = torch.randint(0, c.vocab, (n,))
    assert decoder.row_major_embedding is prefill_decoder.row_major
    decoder.reset()
    decoder.prefill(prompt.tolist())
    state = ref.new_state()
    with torch.no_grad():
        ref.run(prompt, state)

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max()).item()

    errors = _kv_errors(decoder, state, n, rel)
    conv = decoder.conv_states()
    errors += [rel(conv[ci], state.conv[ci]) for ci in range(conv.shape[0])]
    assert max(errors) < 1e-2, errors
    # The decode goes on from the prefilled context.
    with torch.no_grad():
        want = ref.generate(prompt, 8)
    assert decoder.generate(prompt.tolist(), 8) == want


@pytest.mark.parametrize("rows", [None, 128])
def test_chat_reuses_only_consumed_state(rows):
    class TrackingDecoder(Decoder):
        def __init__(self):
            self.prefill_rows, self.fp16, self.max_pos, self.max_tokens = rows, False, 4096, 5
            self.calls = []
            self.reset()

        def reset(self):
            self._chat_tokens = None
            self.state = []

        def _copy_chat_conv(self, *, restore):
            if restore:
                self.state = self.saved.copy()
            else:
                self.saved = self.state.copy()

        def prefill(self, tokens, pos0=0):
            assert pos0 == len(self.state) and len(tokens) <= self.max_tokens
            self._chat_tokens = None
            self.calls.append((pos0, len(tokens)))
            self.state.extend(tokens)

        def _decode(self, tokens, pos0, n, n_forced, temperature=0.0, seed=0):
            assert pos0 == len(self.state) and n + 1 <= self.max_tokens
            self._chat_tokens = None
            self.calls.append((pos0, n))
            result = list(tokens)
            for i in range(n):
                self.state.append(result[i])
                if i + 1 >= n_forced:
                    result.append((sum(self.state) + len(self.state)) % 101)
            self.output = result

        def _read_tokens(self, first, count):
            return self.output[first : first + count]

    d = TrackingDecoder()
    prompt = [2, 5, 7, 11]
    stream = d.stream(prompt, 16, chunk=4, reuse=True)
    predicted = next(stream)
    assert d.state == prompt + predicted[:-1]
    stream.close()  # The caller can stop in the middle of the first result.

    def turn(tokens, start):
        d.calls.clear()
        (actual,) = d.stream(tokens, 1, reuse=True)
        assert d.calls[0][0] == start
        assert d.state == tokens
        reference = TrackingDecoder()
        (expected,) = reference.stream(tokens, 1, reuse=True)
        assert actual == expected

    # A chunk's final prediction has not advanced KV or the convolution.
    more = prompt + predicted + [1, 3]
    turn(more, len(prompt) + 3)
    # The template changed the just-consumed final prompt token. The input
    # before it is exactly the previous prefill checkpoint.
    changed = more[:-1] + [6, 7]
    turn(changed, len(more) - 1)
    # Early EOS discards multiple predictions that the DSP already consumed.
    chunk = next(d.stream(changed + [9, 10], 16, chunk=4, reuse=True))
    trimmed = changed + [9, 10, chunk[0], (chunk[1] + 1) % 101, 23]
    turn(trimmed, len(changed) + 1)
    turn([99, 87, 33], 0)  # Re-rendering changed even the saved prefix.
    d.reset()
    turn([99, 87, 33, 19], 0)


def test_chat_checkpoint_cannot_restore_overwritten_sliding_keys():
    from types import SimpleNamespace

    d = Decoder.__new__(Decoder)
    d.fp16, d.c = True, SimpleNamespace(window=48)
    limit = kv.ring(d.c) - d.c.window
    saved = 2200
    called = []
    d._chat_saved_pos = saved
    d._copy_chat_conv = lambda *, restore: called.append("restore")
    d.reset = lambda: called.append("reset")
    prompt = [2] * saved + [8, 3]
    for length, result in ((limit, saved), (limit + 1, 0)):
        d._chat_tokens = [2] * saved + [5] * length
        assert d._chat_position(prompt) == result
    assert called == ["restore", "reset"]


@DEVICE
@pytest.mark.parametrize("model,processes", [("quantized", 1), ("default", 1), ("lfm2", 1), pytest.param("lfm3", 2, marks=MULTI_PROCESS)])
def test_chat_continuation_matches_full_replay(model, processes, tiny_bundle, fp16_bundle):
    # "quantized" opts the Q4 bundle out of W8A8 for the 4-bit prefill;
    # "default" runs its default, the W8A8 prefill on the device's workers.
    path = tiny_bundle[-1] if model in ("quantized", "default") else fp16_bundle(model)
    w8a8 = None if model == "default" else False
    decoder = Decoder(path, max_pos=512, max_tokens=256, prefill_rows=128, processes=processes, w8a8=w8a8)
    first = list(range(24, 84))
    try:
        assert decoder.w8a8 == (model == "default")
        predictions = next(decoder.stream(first, 16, chunk=8, reuse=True))
        # Treat the second returned ID as EOS. The remaining IDs in the
        # result still advanced the resident state despite the caller's break.
        second = first + predictions[:1] + [(predictions[1] + 1) % decoder.c.vocab, 53, 77]
        timings = []
        (actual,) = decoder.stream(second, 1, reuse=True, timings=timings)
        logits = torch.frombuffer(bytearray(decoder.logits.read()), dtype=torch.float32)
        assert timings[0][:2] == ("prefill", len(second) - len(first))
        # At a chunk boundary the whole consumed prefix matches. Only the
        # prediction and the next user input still need to run.
        third = second + actual + [55, 79]
        timings.clear()
        (third_token,) = decoder.stream(third, 1, reuse=True, timings=timings)
        third_logits = torch.frombuffer(bytearray(decoder.logits.read()), dtype=torch.float32)
        assert timings[0][:2] == ("prefill", 2)
        for prompt, token, actual_logits in ((second, actual, logits), (third, third_token, third_logits)):
            (expected,) = decoder.stream(prompt, 1)
            reference = torch.frombuffer(bytearray(decoder.logits.read()), dtype=torch.float32)
            assert token == expected
            # Resumed, the predictions' state comes from the decode; replayed,
            # from the prefill. The 4-bit prefill matches the decode to 4.3e-3,
            # W8A8 only to its activation quantization (3.2% of the largest
            # logit measured on v79; the token-batch test allows 6%).
            tolerance = 0.06 if decoder.w8a8 else 0.01
            torch.testing.assert_close(actual_logits, reference, rtol=0, atol=tolerance * reference.abs().max().item())
    finally:
        decoder.close()


@pytest.mark.parametrize(
    ("pos0", "n", "capacity", "calls"),
    [
        (128, 65, 65, [(1, 128, 65, 1)]),
        (255, 1, 1, [(0, 255, 1, 1)]),
        (120, 136, 136, [(1, 120, 128, 1), (0, 248, 8, 8)]),
    ],
)
def test_fp16_prefill_only_decodes_chunks_that_cross_the_cache_end(pos0, n, capacity, calls):
    from types import SimpleNamespace

    decoder = Decoder.__new__(Decoder)
    decoder.fp16, decoder.max_pos, decoder.max_tokens, decoder.prefill_rows = True, 256, capacity, 128
    decoder.c = SimpleNamespace(vocab=4096)
    writes, actual = [], []
    decoder.tokens = SimpleNamespace(write=lambda ids: writes.extend(ids.tolist()))
    decoder.stages = [SimpleNamespace(prefill=[], decode=[])]
    decoder.seconds = 99.0

    def pipeline(first, args, steps):
        actual.append((first, *args[0], steps))
        decoder.seconds = 1.0

    decoder._pipeline = pipeline
    ids = list(range(n))
    decoder.prefill(ids, pos0)
    assert writes == ids and actual == calls
    assert decoder.last_run_seconds() == len(calls)
    with pytest.raises(AssertionError):
        decoder.prefill([1], decoder.max_pos)
    assert writes == ids and actual == calls


@DEVICE
def test_fp16_incremental_prefill_at_context_end(fp16_bundle):
    path = fp16_bundle("lfm3")
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    seq = torch.randint(c.vocab, (256,), generator=torch.Generator().manual_seed(3))
    # The suffix ends inside the cache but its last physical 128-row chunk
    # would extend beyond it. The final decode consumes the last legal slot.
    with torch.no_grad():
        want, state = ref.prefill(seq)
    decoder = Decoder(path, max_pos=256, max_tokens=256, prefill_rows=128, processes=1)
    try:
        decoder.prefill(seq[:120].tolist())
        decoder.prefill(seq[120:-1].tolist(), 120)
        _, logits = decoder.run(seq[-1:].tolist(), 255, 1, 1)

        def relative(a, b):
            return ((a - b).abs().max() / b.abs().max()).item()

        errors = _kv_errors(decoder, state, len(seq), relative)
        states = decoder.conv_states()
        errors.extend(relative(got, expected) for got, expected in zip(states, state.conv))
        errors.append(relative(logits, want))
        assert all(error < 1e-2 for error in errors), errors
    finally:
        decoder.close()


@DEVICE
@pytest.mark.parametrize("prefill_decoder", DEFAULT_PREFILL_DECODERS, indirect=True)
def test_fp16_prefill_after_decode_steps(prefill_decoder):
    """A chat's second turn: a prefill, decode steps, then a prefill from where
    they stopped. The second prefill's attention reads by DMA the keys and
    values the decode wrote with scalar stores, which the write-through cache
    wrote back as they were written."""
    decoder, path = prefill_decoder.decoder, prefill_decoder.path
    c, w = convert.read_weights(path)
    header = bundle.read_header(path)
    # The configuration a Decoder chooses itself.
    ranges = stages.plan_stages(c, header, decoder.max_pos, prefill_decoder.processes)
    assert stages.row_major_embedding(c, header, decoder.max_pos, ranges) is decoder.row_major_embedding
    ref = convert.DeviceModel(c, w)
    torch.manual_seed(3)
    seq = torch.randint(0, c.vocab, (150,))
    first, steps = 60, 20
    decoder.reset()
    decoder.prefill(seq[:first].tolist())
    decoder.run(seq[first : first + steps].tolist(), first, steps, steps)
    decoder.prefill(seq[first + steps :].tolist(), first + steps)
    state = ref.new_state()
    with torch.no_grad():
        ref.run(seq, state)

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max()).item()

    n = len(seq)
    errors = _kv_errors(decoder, state, n, rel)
    conv = decoder.conv_states()
    errors += [rel(conv[ci], state.conv[ci]) for ci in range(conv.shape[0])]
    assert max(errors) < 1e-2, errors


@DEVICE
@MULTI_PROCESS
def test_fp16_stages_compute_what_one_process_does(fp16_bundle):
    """The tiny LFM3 over two DSP processes against one, after a prefill and
    greedy decode steps, and through forced decode steps: the same tokens,
    and caches and logits within about an fp16 step of each other, where a
    residual or a token that crossed wrong would move them by its whole size.
    Distinct stage kernels may round differently. In #220, adding a barrier
    exposed spilled qfloat temporaries in a Crouton reduction; changing
    worker order inside the same binary did not reproduce that difference."""
    path = fp16_bundle("lfm3")
    c = Config.from_dict(bundle.read_header(path)["config"])
    torch.manual_seed(7)
    prompt = torch.randint(0, c.vocab, (200,)).tolist()
    steps = 8
    runs = []
    for processes in (1, 2):
        decoder = Decoder(path, max_pos=512, max_tokens=512, prefill_rows=128, processes=processes)
        try:
            decoder.prefill(prompt[:-1])
            tokens, _ = decoder.run(prompt[-1:], len(prompt) - 1, steps, 1)
            caches = [t for k, v, _ in decoder.kv_positions(len(prompt) + steps - 1) for t in (k, v)]
            caches.append(decoder.conv_states())
            decoder.reset()
            _, logits = decoder.run(prompt[:41], 0, 40, 41)
            runs.append((tokens, caches, logits))
        finally:
            decoder.close()
    (tokens, caches, logits), (tokens2, caches2, logits2) = runs
    assert tokens == tokens2

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max()).item()

    errors = [rel(a, b) for a, b in zip(caches2, caches)] + [rel(logits2, logits)]
    assert len(caches) == 2 * len(c.attention_layers) + 1 and max(errors) < 2e-3, errors


@DEVICE
def test_fp16_prefill_and_decode_run_past_the_ring(fp16_bundle):
    """The sliding-window layers' caches are rings of 1024 positions
    (kv.ring): a prompt past one, and decode steps after it, read
    the window from the ring."""
    path = fp16_bundle("lfm3")
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    assert kv.ring(c) == 1024
    torch.manual_seed(5)
    n, max_pos = 1300, 2048
    prompt = torch.randint(0, c.vocab, (n,))
    decoder = Decoder(path, max_pos=max_pos, max_tokens=max_pos, prefill_rows=128)
    try:
        decoder.reset()
        decoder.prefill(prompt.tolist())
        state = ref.new_state()
        with torch.no_grad():
            ref.run(prompt, state)

        def rel(a, b):
            return ((a - b).abs().max() / b.abs().max()).item()

        errors = _kv_errors(decoder, state, n, rel)
        assert max(errors) < 1e-2, errors
        with torch.no_grad():
            want = ref.generate(prompt, 8)
        assert decoder.generate(prompt.tolist(), 8) == want
    finally:
        decoder.close()


@DEVICE
def test_fp16_prefill_from_decode_steps_wraps_the_ring(fp16_bundle):
    """A prefill that starts where decode steps stopped, at a position no
    chunk boundary: its first chunk's rows run past the ring's end, and its
    write goes again from the ring's start (prefill_fp16.store_kv)."""
    path = fp16_bundle("lfm3")
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    torch.manual_seed(6)
    seq = torch.randint(0, c.vocab, (1310,))
    first, steps, max_pos = 1000, 10, 2048
    assert (first + steps) % kv.ring(c) + 128 > kv.ring(c)
    decoder = Decoder(path, max_pos=max_pos, max_tokens=max_pos, prefill_rows=128)
    try:
        decoder.reset()
        decoder.prefill(seq[:first].tolist())
        decoder.run(seq[first : first + steps].tolist(), first, steps, steps)
        decoder.prefill(seq[first + steps :].tolist(), first + steps)
        state = ref.new_state()
        with torch.no_grad():
            ref.run(seq, state)

        def rel(a, b):
            return ((a - b).abs().max() / b.abs().max()).item()

        errors = _kv_errors(decoder, state, len(seq), rel)
        assert max(errors) < 1e-2, errors
    finally:
        decoder.close()


@pytest.mark.parametrize(("arch", "cooperative"), ARCH_COOPERATIVE)
def test_prefill_is_one_loop_over_the_layers(tiny_bundle, arch, cooperative):
    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)
    shapes = {k: tuple(v["shape"]) for k, v in header["tensors"].items()}
    target = determine_target({"kind": "hexagon", "mcpu": f"hexagon{arch}"}, return_object=True)
    options = {} if cooperative else {"cooperative": False}
    ((_, source, _, _),) = lower_kernels([(make_prefill(c, shapes, 128, 256, 64, target=target, **options), [])], target=target)
    # A loop at run time, whatever the depth; the projections are calls of
    # the HMX GEMM, and the kernel's own pass configs give it fast math.
    assert source.count(f"for (int32_t layer = 0; layer < {c.layers}; ++layer)") == 1
    assert "tl_hexagon_hmx_gemm_blockscaled<" in source
    assert "tl_hvx_exp2_fast(" in source and "tl_hvx_exp2(" not in source
    assert ("#define TL_HEXAGON_USES_COOPERATIVE 1" in source) is cooperative
    _assert_prefill_norm_path(source)


@DEVICE
def test_prefill_matches_the_reference(tiny_bundle):
    c, _, _, path = tiny_bundle
    ref = BundleModel(path)
    plain = Model(ref.c, ref.w)  # the bundle's weights, fp32 activations
    torch.manual_seed(1)
    n, max_pos = 200, 512  # a chunk of 128 rows and part of another
    prompt = torch.randint(0, c.vocab, (n,))
    La, KVH, HD = len(c.attention_layers), c.kv_heads, c.head_dim
    decoder = Decoder(path, max_pos=max_pos, max_tokens=max_pos, prefill_rows=128, w8a8=False)
    try:
        decoder.reset()
        decoder.prefill(prompt.tolist())
        state = plain.new_state()
        with torch.no_grad():
            plain.run(prompt, state)

        def rel(a, b):
            return ((a - b).abs().max() / b.abs().max()).item()

        k = torch.frombuffer(bytearray(decoder.kv_k.read()), dtype=torch.float32).view(La, KVH, max_pos, HD)
        v = torch.frombuffer(bytearray(decoder.kv_v.read()), dtype=torch.float32).view(La, KVH, max_pos, HD)
        conv = torch.frombuffer(bytearray(decoder.conv_state.read()), dtype=torch.float32).view(-1, 2, c.dim)
        for ai in range(La):
            assert rel(k[ai, :, :n], state.k[ai]) < 5e-3 and rel(v[ai, :, :n], state.v[ai]) < 5e-3
        for ci in range(conv.shape[0]):
            assert rel(conv[ci], state.conv[ci]) < 5e-3
        # The decode goes on from the prefilled context.
        with torch.no_grad():
            want = ref.generate(prompt, 8)
        assert decoder.generate(prompt.tolist(), 8) == want
    finally:
        decoder.close()


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("arch,dim", [(None, 2048), (73, 2048), (75, 2048), (79, 2048), (81, 2048), (79, 1024)])
def test_prefill_normalization_uses_explicit_target_and_qualified_width(fp16, arch, dim, monkeypatch):
    # Factory defaults never derive optimization eligibility from the process
    # environment. Only the explicit compilation target enables the large map.
    monkeypatch.setenv("HEXAGON_DSP_ARCH", "v79")
    c = Config(vocab=4096, dim=dim, ff=2048, heads=dim // 64, kv_heads=8, head_dim=64, layer_types=(CONV, FULL, CONV))
    target = None if arch is None else determine_target({"kind": "hexagon", "mcpu": f"hexagonv{arch}"}, return_object=True)
    if fp16:
        kernel = prefill_fp16.make_prefill(c, 128, 256, 64, target=target)
    else:
        shapes = {
            "conv.in_proj": (2, 1, 3 * dim, dim),
            "attn.qkv": (1, 1, dim + 1024, dim),
            "out_proj": (3, 1, dim, dim),
            "ffn.w13": (3, 1, 4096, dim),
            "ffn.w2": (3, 1, dim, 2048),
        }
        kernel = make_prefill(c, shapes, 128, 256, 64, target=target)
    compile_target = target if target is not None else FP16_SOURCE_TARGET
    ((_, source, _, _),) = lower_kernels([(kernel, [])], target=compile_target)
    _assert_prefill_norm_path(source, direct=arch == 79 and dim >= 2048)


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("arch", [73, 79])
def test_decoder_passes_one_resolved_target_to_factory_and_session(fp16, arch, monkeypatch, fp16_bundle):
    from engine.runtime import decoder as decode
    import tilelang.backend.target as target_module
    import tilelang.hexagon.runtime.session as session_module

    target = determine_target({"kind": "hexagon", "mcpu": f"hexagonv{arch}"}, return_object=True)
    observed = []

    def resolve(value, return_object):
        assert value == "hexagon" and return_object
        observed.append("resolve")
        return target

    def factory(*args, **kwargs):
        assert kwargs["target"] is target
        observed.append("factory")
        return "prefill"

    class StopBeforeTransport(Exception):
        pass

    def session(kernels, **kwargs):
        assert kwargs["target"] is target
        assert any(kernel == "prefill" for kernel, _ in kernels)
        observed.append("session")
        raise StopBeforeTransport

    monkeypatch.setattr(target_module, "determine_target", resolve)
    session.MAX_PROCESSES = session_module.Session.MAX_PROCESSES
    monkeypatch.setattr(session_module, "Session", session)
    decoder = Decoder.__new__(Decoder)
    decoder.c = Config(vocab=4096, dim=2048, ff=2048, heads=32, kv_heads=8, head_dim=64, layer_types=(CONV, FULL, CONV))
    decoder.header = {"tensors": {}}
    decoder.max_pos, decoder.max_tokens, decoder.prefill_rows = 256, 64, 128
    if fp16:
        decoder.header = bundle.read_header(fp16_bundle("lfm2"))
        decoder.c = Config.from_dict(decoder.header["config"])
        monkeypatch.setattr(decode_fp16, "make_decode", lambda *args, **kwargs: "decode")
        monkeypatch.setattr(prefill_fp16, "make_prefill", factory)
        with pytest.raises(StopBeforeTransport):
            decoder._open_fp16("unused", None, 1)
    else:
        monkeypatch.setattr(decode, "make_decode", lambda *args: "decode")
        monkeypatch.setattr(decode, "make_prefill", factory)
        monkeypatch.setattr(bundle, "has_normal_scales", lambda *args: False)
        with pytest.raises(StopBeforeTransport):
            decoder._open_4bit("unused", None)
    assert observed == ["resolve", "factory", "session"]


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("capability", ["width", "aligned_only"])
def test_prefill_factory_keeps_staging_for_unqualified_vector_capability(fp16, capability):
    c = Config(vocab=4096, dim=2048, ff=2048, heads=32, kv_heads=8, head_dim=64, layer_types=(CONV, FULL, CONV))
    attrs = {"kind": "hexagon", "mcpu": "hexagonv79"}
    if capability == "width":
        attrs.update(min_vector_bits=512, max_vector_bits=512)
    else:
        attrs["supports_unaligned_vector_access"] = False
    target = tvm.target.Target(attrs)
    if fp16:
        original = prefill_fp16.make_prefill(c, 128, 256, 64)
        candidate = prefill_fp16.make_prefill(c, 128, 256, 64, target=target)
    else:
        shapes = {
            "conv.in_proj": (2, 1, 6144, 2048),
            "attn.qkv": (1, 1, 3072, 2048),
            "out_proj": (3, 1, 2048, 2048),
            "ffn.w13": (3, 1, 4096, 2048),
            "ffn.w2": (3, 1, 2048, 2048),
        }
        original = make_prefill(c, shapes, 128, 256, 64)
        candidate = make_prefill(c, shapes, 128, 256, 64, target=target)
    tvm.ir.assert_structural_equal(original, candidate)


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


def test_token_batch_projection_integer_rounding():
    import numpy as np
    from engine.weights.evaluate import PrefillProjection
    from engine.weights.w8a8 import quantize_rows

    # Positive and negative half-ties, a zero row and a different scale in part two.
    a = torch.tensor([[127.0, 0.5, -0.5, -127.0], [0.0] * 4])
    q, scale = quantize_rows(a.numpy())
    np.testing.assert_array_equal(q, [[255, 129, 127, 1], [128] * 4])
    weights = torch.tensor([[[127, 1, 2, -128], [-127, 1, -1, 0]]] * 2, dtype=torch.int8)
    shifts = torch.tensor([[1, 3], [3, 0]])
    sw = torch.tensor([[0.5, 0.25], [2.0, 1.0]])
    proj = PrefillProjection(weights, sw, "ffn.w2", packed_q4=(None, None), shifts=shifts)
    residual = torch.full((2, 2), 3.0)
    got = proj.linear(torch.cat((a, 2 * a), -1), residual=residual)
    dot = (torch.from_numpy(q).long() - 128) @ weights[0].long().T
    want = torch.zeros_like(residual)
    for i in range(2):
        step = 2 ** shifts[i]
        codes = torch.div(dot + step // 2, step, rounding_mode="floor").short()
        want = want + codes.float() * torch.from_numpy(scale) * (i + 1) * (sw[i] * step)
    torch.testing.assert_close(got, residual + want, rtol=0, atol=0)

    # Adding these two half-ulp contributions separately would lose both.
    ones = torch.ones((2, 1, 1), dtype=torch.int8)
    split = PrefillProjection(ones, torch.ones(2, 1), "ffn.w2", packed_q4=(None, None), shifts=torch.zeros(2, 1, dtype=torch.int32))
    large = torch.tensor([[2**24]], dtype=torch.float32)
    torch.testing.assert_close(split.linear(torch.ones(1, 2), residual=large), large + 2, rtol=0, atol=0)


def _run_lfm_map(tmp_path, arch, kernel, main, data):
    import subprocess

    from test_tilelang_hexagon_dequant_sim import _tool

    if os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1":
        pytest.skip("set TL_HEXAGON_SIMULATOR_TEST=1 to run the Hexagon SDK simulator")
    ((_, src, _, _),) = lower_kernels([(kernel, [])], target={"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    # Standalone simulator processes supply their own aligned VTCM arena.
    header = tmp_path / "tl_templates/hexagon/vtcm.h"
    header.parent.mkdir(parents=True)
    header.write_text("#pragma once\n")
    driver = tmp_path / "quantize.cc"
    driver.write_text(
        """
#include <cstdio>
#include <tl_templates/hexagon/common.h>
alignas(2048) static uint8_t arena[4096];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_shared_high_water;
"""
        + src
        + main
    )
    exe = tmp_path / "quantize"
    flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
    subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", tmp_path, "-I", LFM.parents[2] / "src", driver, "-o", exe],
        check=True,
        timeout=180,
    )
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.write_bytes(data)
    subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", inputs, outputs], cwd=tmp_path, check=True, timeout=180
    )
    return outputs.read_bytes()


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_token_batch_quant_multipliers_on_simulator(tmp_path, arch):
    import numpy as np
    from engine.kernels.common.w8a8 import quant_multipliers
    from engine.weights.w8a8 import quant_multiplier

    @T.prim_func
    def reciprocal(X: T.Tensor((64,), "float32"), Rows: T.Tensor((64,), "float32"), Weights: T.Tensor((64,), "float32")):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            quant_multipliers(X, Rows, 0)
            quant_multipliers(X, Weights, 5)

    main = """
alignas(128) static float x[64], row[64], weight[64];
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 1;
  while (fread(x, sizeof x, 1, in) == 1) {
    if (reciprocal_kernel(x, row, weight) || fwrite(row, sizeof row, 1, out) != 1 ||
        fwrite(weight, sizeof weight, 1, out) != 1) return 2;
  }
  return fclose(out);
}
"""
    # All positive finite half maxima, the zero-channel clamp, random positive
    # binary32 maxima, and the exponent and half-ulp boundaries around 127/64.
    halves = np.arange(1, 0x7C00, dtype="uint16").view("float16").astype("float32")
    random = np.random.default_rng(817).integers(1, 0x7F800000, size=8192, dtype="uint32").view("float32")
    boundaries = np.array([1, 0x007FFFFF, 0x00800000, 0x3FFDFFFF, 0x3FFE0000, 0x3FFE0001, 0x7F7FFFFF], dtype="uint32").view("float32")
    x = np.concatenate(([np.float32(1e-30)], halves, random, boundaries))
    x = np.pad(x, (0, -len(x) % 64), mode="edge")
    raw = _run_lfm_map(tmp_path, arch, reciprocal, main, x.tobytes())
    actual = np.frombuffer(raw, dtype="float32").reshape(-1, 2, 64)
    with np.errstate(over="ignore"):
        for i, numerator in enumerate((127, 4064)):
            expected = (numerator / x.astype("float64")).astype("float32")
            got = actual[:, i, :].ravel()
            np.testing.assert_array_equal(got.view("uint32"), quant_multiplier(x, 5 * i).view("uint32"))
            np.testing.assert_array_max_ulp(got, expected, maxulp=1)


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_token_batch_hidden_codes_on_simulator(tmp_path, arch):
    import numpy as np
    from engine.kernels.common.w8a8 import quantize_hidden
    from engine.weights.w8a8 import quant_multiplier, quantize_rows

    @T.prim_func
    def codes(X: T.Tensor((1, 8, 256), "float16"), R: T.Tensor((8,), "float32"), Q: T.Tensor((8, 256), "uint8")):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            quantize_hidden(X, 0, R, Q)

    main = """
alignas(128) static half x[8*256];
alignas(128) static float r[8];
alignas(128) static uint8_t q[8*256];
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(x, sizeof x, 1, in) != 1 || fread(r, sizeof r, 1, in) != 1) return 1;
  if (codes_kernel(x, r, q) || fwrite(q, sizeof q, 1, out) != 1) return 2;
  return fclose(out);
}
"""
    # Adjacent half peaks on either side of the largest half multiplier,
    # a subnormal row and an all-zero row in the same eight-row tile.
    edge = np.float16(127 / 65504)
    peaks = np.array([0, 2**-20, np.nextafter(edge, np.float16(0)), edge, np.nextafter(edge, np.float16(1)), 1, 127, 65504], np.float32)
    x = (np.random.default_rng(79).uniform(-1, 1, (8, 256)) * peaks[:, None]).astype(np.float16)
    x[:, 0], x[:, 1] = peaks, -peaks
    x[6, 2:6] = [-1.5, -0.5, 0.5, 1.5]
    rec = quant_multiplier(np.where(peaks > 0, peaks, np.float32(1)), 0)
    assert (rec > 65504).any() and (rec <= 65504).any()
    raw = _run_lfm_map(tmp_path, arch, codes, main, x.tobytes() + rec.tobytes())
    expected, _ = quantize_rows(x, token_batch=True, hidden=True)
    np.testing.assert_array_equal(np.frombuffer(raw, np.uint8).reshape(x.shape), expected)


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_token_batch_gate_scale_guard_on_simulator(arch, tmp_path):
    import numpy as np
    from engine.kernels.common.profile_prefill import COUNTERS, FALLBACK_CHUNKS, FAST_CHUNKS
    from engine.kernels.lfm.prefill_w8a8 import gate_epilogue, gate_scales, swiglu
    from engine.weights.w8a8 import backend_half_tables

    @T.prim_func
    def gate(
        G: T.Tensor((64, 64), "int16"),
        U: T.Tensor((64, 64), "int16"),
        A: T.Tensor((64,), "float32"),
        W: T.Tensor((64,), "float32"),
        V: T.Tensor((64,), "float32"),
        H: T.Tensor((64, 64), "float16"),
        Ref: T.Tensor((64, 64), "float16"),
        Counts: T.Tensor((2,), "int64"),
        valid: T.int32,
        use_half: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            hg = T.alloc_shared((64,), "float16")
            hu = T.alloc_shared((64,), "float16")
            ok = T.alloc_shared((1,), "int32")
            gate_scales(W, V, hg, hu, ok)
            cycles = T.alloc_local((len(COUNTERS),), "int64")
            cycles[FAST_CHUNKS] = T.int64(0)
            cycles[FALLBACK_CHUNKS] = T.int64(0)
            gate_epilogue(G, U, A, 0, W, V, hg, hu, ok, H, 0, valid, cycles)
            Counts[0] = cycles[FAST_CHUNKS]
            Counts[1] = cycles[FALLBACK_CHUNKS]
            if use_half != 0:
                ha = T.alloc_shared((64,), "float16")
                T.copy(A, ha)
                swiglu(G, U, ha, 0, hg, hu, Ref, 0)
            else:
                swiglu(G, U, A, 0, W, V, Ref, 0)

    main = """
alignas(128) static int16_t g[4096], u[4096];
alignas(128) static float a[64], w[64], v[64];
alignas(128) static half h[4096], ref[4096];
alignas(128) static int64_t counts[2];
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(g, sizeof g, 1, in) != 1 || fread(u, sizeof u, 1, in) != 1) return 1;
  int valid, use_half;
  while (fread(&valid, sizeof valid, 1, in) == 1) {
    if (fread(&use_half, sizeof use_half, 1, in) != 1 || fread(a, sizeof a, 1, in) != 1 || fread(w, sizeof w, 1, in) != 1 ||
        fread(v, sizeof v, 1, in) != 1 || gate_kernel(g, u, a, w, v, h, ref, counts, valid, use_half) ||
        counts[0] != use_half || counts[1] != 1 - use_half ||
        fwrite(h, sizeof h, 1, out) != 1 || fwrite(ref, sizeof ref, 1, out) != 1) return 2;
  }
  return fclose(out);
}
"""
    rng = np.random.default_rng(79)
    g, u = rng.integers(-32768, 32768, size=(2, 64, 64), dtype="int16")
    data = bytearray(g.tobytes() + u.tobytes())
    cases = []

    # An unsafe column or row switches both projections to FP32. A large
    # row scale paired with a small weight would overflow a half intermediate.
    def scaled(dot, row_scale, weight, dtype):
        return (dot.astype(dtype) * row_scale.astype(dtype)[:, None] * weight.astype(dtype)).astype("float16")

    for valid, row, col in [(64, 0.03, 0.004), (64, 2**-14, 1), (63, 0.03, 0.004), (64, 32, 0.004), (64, 2**-20, 8192), (64, 0.03, 0)]:
        a = rng.uniform(0.02, 0.04, 64).astype("float32")
        w = rng.uniform(0.002, 0.004, 64).astype("float32")
        v = rng.uniform(0.003, 0.005, 64).astype("float32")
        a[0], w[0] = row, col
        if col == 8192:
            # Keep all outputs finite while checking the large column fallback.
            a.fill(2**-20)
        dtype = np.float16 if valid == 64 and 2**-14 <= row <= 1 and 2**-14 <= col <= 1 else np.float32

        data.extend(np.array([valid, dtype == np.float16], dtype="int32").tobytes() + a.tobytes() + w.tobytes() + v.tobytes())
        cases.append((scaled(g, a, w, dtype), scaled(u, a, v, dtype)))
    raw = _run_lfm_map(tmp_path, arch, gate, main, data)
    sigmoid = backend_half_tables(arch)[0].numpy()
    with np.errstate(over="ignore"):
        expected = np.stack([(gg * sigmoid[gg.view("uint16")]) * uu for gg, uu in cases])
    got, forced = np.frombuffer(raw, "float16").reshape(len(cases), 2, 64, 64).transpose(1, 0, 2, 3)
    np.testing.assert_array_equal(got, forced)
    # The SDK and NumPy can round subnormal intermediates differently.
    np.testing.assert_allclose(got.astype("float32"), expected.astype("float32"), rtol=0, atol=np.finfo(np.float16).tiny)


@pytest.mark.parametrize(
    "rows,capacity,max_tokens,error,attempts",
    [
        ("auto", 8 << 20, 1024, None, [1024]),
        ("auto", 6 << 20, 1024, "simultaneous VTCM arenas", [1024, 512]),
        ("auto", 0, 1024, None, [512]),
        ("auto", 8 << 20, 1023, None, [512]),
        ("auto", 8 << 20, 1024, "unrelated failure", [1024]),
        (1024, 6 << 20, 1024, "simultaneous VTCM arenas", [1024]),
    ],
)
def test_token_batch_schedule_selection(tiny_bundle, monkeypatch, rows, capacity, max_tokens, error, attempts):
    from types import SimpleNamespace

    from engine.runtime import decoder as decode
    from engine import kernels as prefill_int8
    import tilelang.backend.target as targets
    import tilelang.hexagon.runtime.session as sessions
    from tvm.error import InternalError

    target = SimpleNamespace(attrs={"vtcm-capacity": capacity})
    monkeypatch.setattr(targets, "determine_target", lambda *args, **kwargs: target)
    monkeypatch.setattr(decode, "make_decode", lambda *args: "decode")
    monkeypatch.setattr(prefill_int8, "make_prefill", lambda c, shapes, tb, *args, **kwargs: tb)
    observed = []

    class ReachedWeightLoad(Exception):
        pass

    def session(kernels, **kwargs):
        tb = kernels[-1][0]
        observed.append(tb)
        if tb == 1024 and error:
            raise InternalError(error)

    def load(*args):
        raise ReachedWeightLoad

    monkeypatch.setattr(sessions, "Session", session)
    monkeypatch.setattr(sessions, "device_worker_capacity", lambda target: 6)
    monkeypatch.setattr(bundle, "load", load)
    expected = InternalError if error and len(attempts) == 1 else ReachedWeightLoad
    with pytest.raises(expected):
        Decoder(tiny_bundle[-1], prefill_rows=rows, max_tokens=max_tokens, w8a8=True)
    assert observed == attempts


def _header_of(kind, tiny_bundle):
    header = bundle.read_header(tiny_bundle[-1])
    if kind == "fp16":
        return {**header, "quant": {}}
    if kind == "group-128":
        quant = {name: dict(q) for name, q in header["quant"].items()}
        quant["ffn.w2"]["group"] = 128
        return {**header, "quant": quant}
    return header


@pytest.mark.parametrize(
    "kind,rows,w8a8,expected",
    [
        # By default, W8A8 wherever the bundle and the prefill allow it.
        ("q4", "auto", None, True),
        ("q4", 128, None, True),
        ("q4", 1024, None, True),
        ("q4", None, None, False),
        ("fp16", "auto", None, False),
        ("group-128", "auto", None, False),
        ("q4", 64, None, "multiple of 128 rows, got 64"),
        # Opting out always runs the bundle's own prefill.
        ("q4", "auto", False, False),
        ("q4", 64, False, False),
        ("fp16", "auto", False, False),
        # Requiring W8A8 fails where the default would fall back.
        ("q4", "auto", True, True),
        ("q4", None, True, "unavailable: prefill_rows=None runs prompts through the decode"),
        ("fp16", 256, True, "unavailable: the fp16 bundle has no Q4 projections"),
        ("group-128", "auto", True, "unavailable: Q4 prefill requires signed int4 with 64-column groups for ffn.w2"),
    ],
)
def test_w8a8_prefill_is_the_default_where_the_bundle_supports_it(tiny_bundle, kind, rows, w8a8, expected):
    from engine.runtime.placement import select_w8a8

    header = _header_of(kind, tiny_bundle)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=re.escape(expected)):
            select_w8a8(header, rows, w8a8)
    else:
        assert select_w8a8(header, rows, w8a8) is expected


@pytest.mark.parametrize(
    "requested,capacity,expected",
    [(None, 6, 6), (None, 4, 4), (None, 1, 1), (4, 6, 4), (4, 4, 4), (1, 4, 1), (6, 4, "1 to 4 workers"), (0, 6, "1 to 6 workers")],
)
def test_w8a8_prefill_workers_default_to_the_dsp_capacity(requested, capacity, expected):
    from engine.runtime.placement import prefill_worker_count

    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            prefill_worker_count(requested, capacity)
    else:
        assert prefill_worker_count(requested, capacity) == expected


@pytest.mark.parametrize("requested,capacity", [(None, 6), (None, 4), (3, 4), (6, 4)])
def test_decoder_builds_the_w8a8_prefill_for_the_device_workers(tiny_bundle, monkeypatch, requested, capacity):
    from engine.runtime import decoder as decode
    from engine import kernels as prefill_int8
    import tilelang.hexagon.runtime.session as sessions

    built, asked = [], []

    class ReachedSession(Exception):
        pass

    def session(kernels, **kwargs):
        raise ReachedSession

    monkeypatch.setattr(decode, "make_decode", lambda *args: "decode")
    monkeypatch.setattr(prefill_int8, "make_prefill", lambda *args, workers, **kwargs: built.append(workers))
    monkeypatch.setattr(sessions, "device_worker_capacity", lambda target: asked.append(target) or capacity)
    monkeypatch.setattr(sessions, "Session", session)
    if requested is not None and requested > capacity:
        monkeypatch.setattr(decode, "make_decode", lambda *args: pytest.fail("built decode before checking capacity"))
        with pytest.raises(ValueError, match=f"1 to {capacity} workers"):
            Decoder(tiny_bundle[-1], max_pos=256, max_tokens=256, prefill_workers=requested)
        assert built == []
        return
    with pytest.raises(ReachedSession):
        Decoder(tiny_bundle[-1], max_pos=256, max_tokens=256, prefill_workers=requested)
    assert built == [capacity if requested is None else requested] and len(asked) == 1


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"w8a8": False, "prefill_workers": 4}, "--workers requires W8A8 prefill"),
        ({"prefill_rows": None, "prefill_workers": 4}, "--workers requires W8A8 prefill"),
        ({"w8a8": False, "profile_prefill": True}, "--profile-prefill requires W8A8 prefill"),
    ],
)
def test_decoder_rejects_w8a8_options_without_the_w8a8_prefill(tiny_bundle, monkeypatch, kwargs, message):
    import tilelang.hexagon.runtime.session as sessions

    def unreachable(*args, **kwargs):
        raise AssertionError("a rejected decoder must not reach the device")

    monkeypatch.setattr(sessions, "Session", unreachable)
    monkeypatch.setattr(sessions, "device_worker_capacity", unreachable)
    with pytest.raises(ValueError, match=message):
        Decoder(tiny_bundle[-1], **kwargs)


class _StopAtDecoder(Exception):
    pass


def _decoder_kwargs(monkeypatch, module, argv):
    seen = {}

    def decoder(*args, **kwargs):
        seen.update(kwargs)
        raise _StopAtDecoder

    monkeypatch.setattr(module, "Decoder", decoder)
    if hasattr(module, "Text"):
        monkeypatch.setattr(
            module,
            "Text",
            lambda *_: SimpleNamespace(
                chat=lambda messages: [1],
                encode=lambda text: [1] * 1024,
                tokenizer=SimpleNamespace(token_to_id=lambda token: 1),
                bos_token="<s>",
            ),
        )
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(_StopAtDecoder):
        module.main()
    return seen


@pytest.mark.parametrize(
    "flags,w8a8,workers",
    [([], None, None), (["--no-w8a8"], False, None), (["--w8a8"], True, None), (["--workers", "4"], None, 4)],
)
@pytest.mark.parametrize("script", ["bench", "generate"])
def test_cli_prefills_w8a8_by_default_on_the_device_workers(monkeypatch, script, flags, w8a8, workers):
    import importlib

    module = importlib.import_module(script)
    argv = [f"{script}.py", "host", "device"] + (["checkpoint", "--prompt", "hi"] if script == "generate" else [])
    kwargs = _decoder_kwargs(monkeypatch, module, argv + flags)
    assert kwargs["w8a8"] is w8a8 and kwargs["prefill_workers"] == workers


@pytest.mark.parametrize("script", ["bench", "generate"])
def test_cli_w8a8_flags_exclude_each_other(monkeypatch, script, capsys):
    import importlib

    module = importlib.import_module(script)
    argv = [f"{script}.py", "host", "device"] + (["checkpoint", "--prompt", "hi"] if script == "generate" else [])
    monkeypatch.setattr(sys, "argv", argv + ["--w8a8", "--no-w8a8"])
    with pytest.raises(SystemExit):
        module.main()
    assert "not allowed with argument" in capsys.readouterr().err


def test_ppl_still_scores_with_the_decode(monkeypatch, tmp_path):
    import ppl

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("text")
    kwargs = _decoder_kwargs(monkeypatch, ppl, ["ppl.py", "host", "device", "checkpoint", "--text", str(corpus)])
    # Perplexity is the decode's, every token forced: no prefill, so no W8A8.
    assert kwargs == {"prefill_rows": None}


@pytest.mark.parametrize(
    "w8a8,fp16,rows,workers,expected",
    [
        (True, False, 512, 6, "W8A8, 6 workers"),
        (False, False, 128, None, "4-bit"),
        (False, True, 256, None, "fp16"),
        (False, False, None, None, "none"),
    ],
)
def test_bench_reports_the_prefill_it_runs(w8a8, fp16, rows, workers, expected):
    import bench

    decoder = SimpleNamespace(w8a8=w8a8, fp16=fp16, prefill_rows=rows, prefill_workers=workers)
    assert bench.prefill_name(decoder).startswith(expected)


@pytest.mark.parametrize("n,count", [(511, 1), (512, 1), (513, 2), (1023, 2), (1024, 1), (1025, 2), (2049, 3)])
def test_token_batch_adaptive_profile(n, count):
    from types import SimpleNamespace

    from engine.kernels.common.profile_prefill import COUNTERS, PHASES, PROFILE_WORDS, profile_batches

    decoder = Decoder.__new__(Decoder)
    decoder.adaptive_prefill = decoder.profile_prefill = True
    decoder.prefill_rows = 1024
    decoder.profile_shape = (profile_batches(n, 1024, True), 2, 3, PROFILE_WORDS)
    words = torch.arange(math.prod(decoder.profile_shape), dtype=torch.int64).view(decoder.profile_shape)
    decoder.phase_times = SimpleNamespace(read=lambda size: words.numpy().tobytes()[:size])
    phases, totals = decoder.prefill_profile(n, details=True)
    assert decoder.profile_shape[0] >= count and phases.shape == (count, 2, 3, len(PHASES))
    assert torch.all(phases == 1)
    torch.testing.assert_close(totals.flatten(-2), words[:count, ..., len(PHASES) + 1 :])
    assert totals.shape[-1] == len(COUNTERS)


def _inline_outlined(src):
    """The kernel source with each outlined function's body in place of its call."""
    pattern = re.compile(
        r"^static __attribute__\(\(noinline\)\) (?:TL_HEXAGON_IEEE_ARITHMETIC )?void (\w+)\(.*?\) \{\n(.*?)^\}\n", re.M | re.S
    )
    bodies = {m.group(1): m.group(2) for m in pattern.finditer(src)}
    src = pattern.sub("", src)
    for name, body in bodies.items():
        src, count = re.subn(rf"\b{name}\([^;]*\);", lambda _, body=body: body, src)
        assert count == 1, name
    return src


@pytest.mark.parametrize("rows,workers,profile", [(128, 6, False), (128, 6, True), (1024, 1, True)])
def test_token_batch_prefill_lowering(tiny_bundle, rows, workers, profile):
    from engine.kernels import make_prefill as token_batch

    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}
    capacity = max(rows, 256)
    kernel = token_batch(c, shapes, rows, capacity, capacity, workers=workers, adaptive=rows == 1024, profile=profile)
    ((_, src, _, _),) = lower_kernels([(kernel, [])], target=FP16_SOURCE_TARGET)
    # The order checks below read the program in order: the outlined nests
    # (hexagon.outline) in place of their calls.
    src = _inline_outlined(src)
    # The second weight panel and residual DMA use one independent grid root.
    assert "tl_exclusive(shared_projection)" in src
    for buf in ("up_weight", "xcol"):
        assert re.search(rf"void\* {buf} = [^;]*projection", src)
    for buf in ("staging", "up", "codes"):
        assert f"void* {buf} = tl_exclusive(" in src
    assert src.count("tl_hexagon_hmx_gemm_int_requant<") == 6
    assert re.search(r"tl_hexagon_hmx_gemm_int_requant<[^;]+;\s+tl_hexagon_hmx_gemm_int_requant<", src)
    assert "tl_hexagon_hmx_gemm_int<" not in src
    assert "tl_hvx_sigmoid_fast(" in src
    assert "tl_hexagon_dma_async_wait(tl_dma_async, 1)" in src
    # In the FFN, each hidden write collects two 64-row maps.
    ffn = src.rsplit("tl_hvx_sigmoid_fast(", 1)[1]
    assert f"(uint32_t){max(c.ff, c.dim) * 2}, (uint32_t)128, (uint32_t)128, (uint32_t)128, 4)" in ffn
    # Whole-column strided reads and writes at each supported batch span.
    width = 64 * 4
    for dst_stride, src_stride, direction in [(width, c.dim * 4, 3), (c.dim * 4, width, 4)]:
        for extent in (128, 512, 1024) if rows == 1024 else (128,):
            descriptor = f"(uint32_t){dst_stride}, (uint32_t){src_stride}, (uint32_t){width}, (uint32_t){extent}, {direction})"
            assert descriptor in src
            if extent <= 512:
                assert descriptor in ffn
    if rows == 1024:
        # The next panel and scales may stay pending in both schedules. A
        # second residual input can stay pending when two short columns fit.
        for pending in (2, 3):
            assert f"tl_hexagon_dma_async_wait(tl_dma_async, {pending})" in src
    # A worker fetches its first down panel while its last gate/up tiles run.
    assert "(int8_t*)w2_w_w + " in src.rsplit("tl_hvx_sigmoid_fast(", 1)[0]
    # Down leaves each residual writeback in flight behind the next column;
    # only the barrier after the last column drains it.
    store = f"(uint32_t){c.dim * 4}, (uint32_t){width}, (uint32_t){width}, "
    after = ffn.rsplit(store, 1)[1]
    after = after[: after.index("tl_cooperative_checkpoint(")]
    assert after.count("tl_hexagon_dma_async_wait(") == 1
    assert "}" not in after.split("tl_hexagon_dma_async_wait(tl_dma_async, 0)")[1]
    assert "double" not in src
    if profile:
        assert src.count("HAP_perf_get_pcycles()") > 9
    else:
        assert "HAP_perf_get_pcycles()" not in src


@DEVICE
@pytest.mark.parametrize("rows", [128, 1024])
def test_token_batch_prefill_state_and_continuation(tiny_bundle, rows, tmp_path, monkeypatch):
    from engine.weights import q4 as quantize
    from engine.kernels.common.profile_prefill import COUNTERS, PHASES
    from tilelang.hexagon.target import hexagon_arch

    c, weights, codes, path = tiny_bundle
    capacity = rows + 128
    if rows == 1024:
        # Both down row slabs must consume all K slices before the residual write.
        monkeypatch.setattr(quantize, "SLICE", c.dim)
        tensors, meta = build_tensors(c, weights, codes)
        path = str(tmp_path / "sliced.bundle")
        bundle.write(path, c.to_dict(), tensors, meta)
    arch = hexagon_arch(determine_target("hexagon", return_object=True))
    ref = BundleModel(path, token_batch=True, arch=arch)
    rng = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, c.vocab, (rows + 1,), generator=rng)
    # Enter prefill from decode with a non-aligned cache prefix. One row of
    # batch two must advance the three-tap convolution by exactly one.
    prefix = [11, 23, 19]
    state = ref.new_state()
    for token in prefix:
        ref.decode(token, state)
    h0 = ref.run(prompt[:rows], state)
    h1 = ref.run(prompt[rows:], state)
    pos = state.pos
    k = torch.stack(state.k)
    v = torch.stack(state.v)
    conv = torch.stack(state.conv)
    continuation = [333]
    for _ in range(4):
        continuation.append(int(ref.decode(continuation[-1], state).argmax()))

    def compare(got, want, tolerance):
        error = (got - want).abs().amax()
        assert error <= tolerance * want.abs().amax().clamp_min(1e-8), float(error)

    decoder = Decoder(path, max_pos=capacity, max_tokens=capacity, prefill_rows=rows, profile_prefill=True)
    try:
        assert decoder.w8a8 and decoder.prefill_workers == decoder.session.worker_capacity

        def hidden(rows):
            return torch.frombuffer(bytearray(decoder.batch_x.read(rows * c.dim * 4)), dtype=torch.float32).reshape(rows, c.dim)

        for split in (False, True):
            decoder.reset()
            decoder.run(prefix, 0, len(prefix), len(prefix))
            previous = [buf.read() for buf in (decoder.kv_k, decoder.kv_v)]
            if split:
                decoder.prefill(prompt[:rows].tolist(), len(prefix))
                compare(hidden(rows), h0, 0.06)
                decoder.prefill(prompt[rows:].tolist(), len(prefix) + rows)
            else:
                decoder.prefill(prompt.tolist(), len(prefix))
            phases, counters = decoder.prefill_profile(1 if split else len(prompt), details=True)
            assert phases.shape[:3] == (1 if split else 2, c.layers, decoder.prefill_workers)
            assert (phases > 0).all()
            for phase, counter in (("operator norm", "quantize"), ("gate/up", "GEMM"), ("down + residual", "prepare")):
                assert (counters[..., PHASES.index(phase), COUNTERS.index(counter)].sum(dim=2) > 0).all()
            gate = counters[:, :, :, PHASES.index("gate/up")].sum(dim=2)
            for i, valid in enumerate([1] if split else [rows, 1]):
                chunks = gate[i, :, COUNTERS.index("FP16 chunks")] + gate[i, :, COUNTERS.index("FP32 chunks")]
                assert (chunks == ((valid + 127) // 128) * 2 * (c.ff // 64)).all()
                if valid == 1:
                    assert (gate[i, :, COUNTERS.index("FP16 chunks")] == 0).all()
            assert (gate[..., COUNTERS.index("hidden submit")] > 0).all()
            assert (gate[..., COUNTERS.index("hidden peak")] == 0).all()
            down = counters[..., PHASES.index("down + residual"), COUNTERS.index("hidden peak")].sum(dim=2)
            assert (down > 0).all()
            flash = counters[:, list(c.attention_layers), :, PHASES.index("attention")].sum(dim=2)
            for name in ("QK GEMM", "softmax", "PV GEMM", "attention wait"):
                assert (flash[..., COUNTERS.index(name)] > 0).all()
            compare(hidden(1), h1, 0.06)
            for buf, expected, before in zip((decoder.kv_k, decoder.kv_v), (k, v), previous):
                actual = torch.frombuffer(bytearray(buf.read()), dtype=torch.float32).view(
                    len(c.attention_layers), c.kv_heads, capacity, 64
                )
                original = torch.frombuffer(bytearray(before), dtype=torch.float32).view_as(actual)
                assert torch.equal(actual[:, :, : len(prefix)], original[:, :, : len(prefix)])
                assert torch.equal(actual[:, :, pos:], original[:, :, pos:])
                compare(actual[:, :, :pos], expected, 0.035)
            actual = torch.frombuffer(bytearray(decoder.conv_state.read()), dtype=torch.float32).view_as(conv)
            for got, want in zip(actual, conv):
                compare(got, want, 0.04)
            got, _ = decoder.run(continuation[:1], pos, 4, 1)
            assert got == continuation
    finally:
        decoder.close()
