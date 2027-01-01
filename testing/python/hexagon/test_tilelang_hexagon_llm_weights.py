"""LLM bundle I/O, Q4 quantization and FP16 projection layouts."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tilelang.hexagon.intrinsics.panel import unpack_panel

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from engine.weights import bundle  # noqa: E402
from engine.weights import fp16 as convert, panels  # noqa: E402
from engine.model.config import CONV, FULL, Config  # noqa: E402
from engine.model.reference import LazyWeights  # noqa: E402
from engine.weights.evaluate import BundleModel, StreamedBundleModel  # noqa: E402
from engine.weights.gptq import gptq  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from engine.weights.q4_layout import row_scales  # noqa: E402
from engine.model.tiny import random_weights, tiny_lfm3  # noqa: E402
from engine.weights.rtn import rtn  # noqa: E402
from engine.weights.tiny_q4 import tiny_qwen3  # noqa: E402
from llm_test_utils import tiny_bundle as tiny_bundle  # noqa: E402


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


@pytest.mark.parametrize("calibrated", [False, True])
def test_all_zero_group_gets_the_smallest_normal_scale(tmp_path, calibrated):
    """An all-zero group's levels are all 0, so any scale is exact. The
    packer stores 2^-14, which keeps normal_scales, for RTN and GPTQ alike."""
    c = Config(vocab=128, dim=128, ff=128, heads=2, kv_heads=1, head_dim=64, layer_types=(CONV, FULL))
    weights = random_weights(c)
    key = "model.layers.0.conv.in_proj.weight"
    weights[key][5, 64:] = 0  # row 5's second group of 64 columns
    q = None
    if calibrated:
        q = {name: rtn(t, 4, 64) for name, t in weights.items() if name.endswith("_proj.weight") or ".feed_forward." in name}
        q["lm_head.weight"] = rtn(weights["lm_head.weight"], 8, None)
    path = str(tmp_path / "zero.bundle")
    header = bundle.write(path, c.to_dict(), *build_tensors(c, weights, q))
    assert header["quant"]["conv.in_proj"]["normal_scales"] and bundle.has_normal_scales(path, header)
    expected = rtn(weights[key], 4, 64)[1].half()
    assert expected[5, 1] == 0  # RTN's clamped scale rounds to an fp16 zero
    expected[5, 1] = 2**-14
    assert torch.equal(row_scales(bundle.read_tensor(path, header, "conv.in_proj.scale"))[0, 0], expected)
    assert torch.equal(BundleModel(path).w[key][5, 64:], torch.zeros(64))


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


def test_decode_input_rounds_as_the_kernels_do():
    import numpy as np

    from engine.weights.evaluate import _DecodeModel, quantize_int16
    from llm_test_utils import rounding_rows

    rows = rounding_rows()
    codes, scale = quantize_int16(rows)
    # amax 32767: each product is its input, k + 0.5 goes away from zero.
    exact = rows[:2].double()
    expected = exact.sign() * (exact.abs() + 0.5).floor()
    # The largest float below 0.5 plus 0.5 rounds to 1 in fp32.
    below_half = rows[:2].abs() == torch.tensor(0.5).nextafter(torch.tensor(0.0))
    expected[below_half] = exact.sign()[below_half]
    assert torch.equal(codes[:2], expected.short()) and torch.equal(scale[:2], torch.ones(2, 1))
    assert codes[0, 1].item() == 1 and codes[1, 1].item() == -1  # 0.5 and -0.5
    # With amax 2.896484375, fp32 rounds the product of 0.873046875 up to 9876.5.
    assert codes[2, 0] == 32767 and (codes[2, 1::2] == -9877).all() and (codes[2, 2::2] == 9877).all()
    # Each step in fp32, the division rounded once.
    x = rows.numpy()
    amax = np.maximum(np.abs(x).max(-1, keepdims=True), np.float32(1e-30))
    v = x * (np.float32(32767) / amax)
    assert np.array_equal(codes.numpy(), np.trunc(v + np.copysign(np.float32(0.5), v)).astype(np.int16))
    assert np.array_equal(scale.numpy(), amax / np.float32(32767))
    assert torch.equal(_DecodeModel._round_input(rows), codes * scale)


def test_streamed_lfm2_bundle(tiny_bundle, tmp_path):
    c, w, _, path = tiny_bundle
    streamed = tmp_path / "rtn.bundle"
    bundle.write(streamed, c.to_dict(), *build_tensors(c, w))
    assert streamed.read_bytes() == Path(path).read_bytes()
    ids = torch.tensor([11, 23, 19])
    assert StreamedBundleModel(streamed).generate(ids, 3) == BundleModel(path).generate(ids, 3)


@pytest.mark.parametrize("bits,slices,group,block", [(4, 3, 64, 128), (8, 1, 256, 64)])
def test_q4_layout_round_trip(tmp_path, bits, slices, group, block):
    from engine.weights.q4_layout import SPAN, Q4Layout, dequantize, row_scales, unpack_levels

    # Two layers of whole blocks, more than one span of rows, and 256-column
    # slices: an int4 projection, or an int8 head with one scale per row.
    rows, width = 17 * 128, 256
    layout = Q4Layout(2, slices, rows, width, bits, group, block)
    half = 2 ** (bits - 1)
    torch.manual_seed(bits)
    levels = torch.randint(-half, half, (2, rows, slices * width), dtype=torch.int8)
    scales = torch.rand(2, rows, slices * width // group).half()
    if bits == 4:
        scales[..., ::2].neg_()
    tensors = {
        "w": (lambda: map(layout.pack, levels), f"int{bits}", layout.shape, "panel"),
        "w.scale": (lambda: map(layout.pack_scales, scales), "float16", layout.scale_shape, "row_major"),
    }
    path = tmp_path / "layout.bundle"
    header = bundle.write(path, {}, tensors, {"w": layout.quant})
    assert Q4Layout.of(header, "w") == layout
    raw, stored = bundle.read_tensor(path, header, "w"), bundle.read_tensor(path, header, "w.scale")

    # Codes [layer, slice, row, column] in the panel layout, and the scale
    # [l, s, n // block, c // group, n % block] of column s * width + c of row n.
    by_slice = levels.view(2, rows, slices, width).transpose(1, 2)
    assert torch.equal(unpack_panel(raw, layout.shape, bits, True), by_slice.long())
    for l, s, n, c in ((0, 0, 0, 0), (1, slices - 1, rows - 1, width - 1), (1, slices // 2, 300, 100)):
        assert stored[l, s, n // block, c // group, n % block] == scales[l, n, (s * width + c) // group]
    assert torch.equal(unpack_levels(layout.row_bytes(raw), bits), by_slice)
    assert torch.equal(row_scales(stored), scales.view(2, rows, slices, -1).transpose(1, 2))
    expanded = by_slice.float() * row_scales(stored).float().repeat_interleave(group, -1)
    assert torch.equal(dequantize(by_slice, row_scales(stored)).flatten(-2), expanded)

    # Expansions that start on a panel and may end inside one.
    for start, stop in ((0, None), (32, rows - 5), (SPAN, SPAN + 33)):
        spans = []
        for span, block_levels in layout.expand(layout.row_bytes(raw)[1], start, stop):
            assert torch.equal(block_levels, by_slice[1, :, span])
            spans.append(span)
        assert spans[0].start == start and spans[-1].stop == (rows if stop is None else stop)
        assert all(span.stop - span.start <= SPAN for span in spans) and all(a.stop == b.start for a, b in zip(spans, spans[1:]))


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


def test_q4_rtn_codes_and_scales():
    groups = torch.randn(16, 3, 64, generator=torch.Generator().manual_seed(42))
    groups[0, 0] = 0
    groups[0, 1] *= 1e-9
    codes, scales, _, _ = rtn(groups.flatten(1), 4, 64)
    step = (2 * groups.abs().amax(-1) / 15).clamp_min(1e-8)
    expected = (groups / step[..., None]).round().add(8).clamp(0, 15)
    assert codes.dtype == torch.uint8 and scales.dtype == torch.float32
    assert torch.equal(scales.view(torch.int32), step.view(torch.int32))
    assert torch.equal(codes, expected.byte().flatten(1))


def test_gptq_signed_groups():
    # Both extrema can use code -8, with opposite signs in adjacent groups.
    row = torch.arange(-8, 8).float().repeat(4) / 16
    w = torch.cat((row, -row, torch.zeros_like(row)))[None]
    codes, scales = gptq(w, torch.eye(w.shape[1]), 4, 64)
    assert codes[0, 0] == codes[0, 64] == 0
    assert scales[0, 0] > 0 and scales[0, 1] < 0
    assert (codes[:, 128:] == 8).all() and scales[0, 2] > 0
    assert torch.equal((codes.float() - 8) * scales.repeat_interleave(64, 1), w)


def test_gptq_group_error():
    # A diagonal Hessian isolates the scale choice from GPTQ error feedback.
    rng = torch.Generator().manual_seed(42)
    w = torch.randn(256, 192, generator=rng)
    energy = torch.rand(192, generator=rng)
    codes, scales = gptq(w, energy.diag(), 4, 64)
    groups = w.view(256, 3, 64)
    step = 2 * groups.abs().amax(-1, keepdim=True) / 15
    levels = (groups / step).round().clamp(-8, 7)

    def error(reconstructed):
        return ((groups - reconstructed).square() * energy.view(3, 64)).sum(-1)

    fitted = error((codes.view_as(groups).float() - 8) * scales[..., None])
    reference = error(levels * step)
    assert (fitted <= reference).all() and (fitted < reference).any()


def test_gptq_scale_uses_input_energy():
    # Each row has a step that fits all 63 small weights exactly.
    w = torch.tensor([[0.3], [0.4]]).repeat(1, 64)
    w[:, 0] = -1
    h = torch.eye(64)
    for importance, target in [(0.01, [0.1, 2 / 15]), (100.0, [0.125, 0.125])]:
        h[0, 0] = importance
        _, scale = gptq(w, h, 4, 64)
        assert scale[:, 0].tolist() == pytest.approx(target)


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
        scales = bundle.read_tensor(path, header, name + ".scale")
        assert scales.min() < 0 < scales.max()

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
