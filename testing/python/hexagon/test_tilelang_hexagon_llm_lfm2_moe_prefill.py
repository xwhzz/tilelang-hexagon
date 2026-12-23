"""The LFM2-MoE W8A8 prefill (engine/kernels/lfm/prefill_moe_w8a8.py): its
shapes and lowering, and its host emulation (BundleModel and
StreamedW8A8Model with token_batch).

The simulator tests (..._prefill_sim.py) check the HVX and DMA parts; the
simulator has no HMX, so the whole kernel runs only on the device.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tilelang.hexagon.runtime.session import lower_kernels

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.kernels.lfm import prefill_moe_w8a8 as pk  # noqa: E402
from engine.model.tiny import tiny_lfm2_moe_decode  # noqa: E402
from engine.weights import bundle, evaluate  # noqa: E402
from engine.weights.evaluate import BundleModel, StreamedW8A8Model  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from test_tilelang_hexagon_llm_lfm2_moe_decode import _real_config, real_shapes  # noqa: E402

ROWS, MAX_POS = 128, 512
N = 300  # three batches of up to 128 rows, the last partial


@pytest.fixture(scope="module")
def moe_bundle(tmp_path_factory):
    """The tiny LFM2-MoE (tiny_lfm2_moe_decode), rounded to nearest into a Q4 bundle."""
    c, w = tiny_lfm2_moe_decode()
    path = str(tmp_path_factory.mktemp("lfm2_moe_prefill") / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w))
    return c, path


def _prompt(c, n=N) -> list:
    return torch.randint(0, c.vocab, (n,), generator=torch.Generator().manual_seed(17)).tolist()


def _half_tables(monkeypatch):
    """Exact fp16 sigmoid and exp2 in place of the simulator's tables."""
    values = torch.arange(65536).short().view(torch.float16)
    monkeypatch.setattr(evaluate, "backend_half_tables", lambda arch: (values.sigmoid(), values.exp2()))


# ---------------------------------------------------------------- shapes


@pytest.mark.parametrize("tb", [512, 1024])
def test_phone_stage_shapes(tb):
    """The phone's stages of LFM2-8B-A1B, cut at 13: the dense w2 in 128-row
    passes of its eight K-slices, the experts' in passes of up to 512 rows,
    both in 1024 packed rows; and the batch's scratch."""
    c = _real_config()
    shapes = real_shapes(c)
    first, second = range(13), range(13, 24)
    plan = pk.schedule(c, shapes, first, tb)
    assert (plan.parts, plan.fq, plan.parts_e, plan.fq_e) == (8, 896, 2, 896)
    assert (plan.slab, plan.slab_e, plan.aq_rows) == (128, 512, 1024)
    assert plan.slots == 4 * tb + 512
    a = pk.prefill_shapes(c, shapes, first, tb, 4096, 4096)
    b = pk.prefill_shapes(c, shapes, second, tb, 4096, 4096)
    assert list(a) == list(pk.BUFFER_ARGS)
    assert a["hid"] == ((tb, 7168), "float16") and b["hid"] == ((tb, 2048), "float16")
    assert a["queries"] == ((32, tb, 64), "float16") and a["codes"] == ((tb, 2048), "uint8")
    assert b["expert_out"] == ((4 * tb + 512, 2048), "float32") and b["batch_x"] == ((tb, 2048), "float32")
    assert a["moe.w13"] == ((352, 1, 3584, 2048), "int4") and b["kv_k"] == ((3, 8, 4096, 64), "float32")
    assert a["embed"] == ((65536, 2048), "int8") and b["embed"] == ((1, 128), "int8")
    # A stage of dense layers alone has no MoE scratch.
    dense = pk.prefill_shapes(c, shapes, range(2), tb, 4096, 4096)
    assert dense["codes"] == ((1, 128), "uint8") and dense["expert_out"] == ((1, 32), "float32")
    with pytest.raises(ValueError, match="whole 128-position blocks"):
        pk.prefill_shapes(c, shapes, first, tb, 4032, 4096)
    with pytest.raises(ValueError, match="multiple of 128 rows"):
        pk.schedule(c, shapes, first, 100)


@pytest.mark.parametrize(("arch", "workers"), [("v73", 4), ("v79", 6)])
def test_tiny_stages_lower(moe_bundle, arch, workers):
    """Every barrier unconditional: per layer five, a dense FFN's four and a
    MoE FFN's seven, and the first stage's embedding one; the router's
    accurate sigmoid beside SwiGLU's fast one; the VTCM budget."""
    c, path = moe_bundle
    shapes = {k: tuple(t["shape"]) for k, t in bundle.read_header(path)["tensors"].items()}
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    for layers, meetings in ((range(5), 1 + 5 + 4 + 7), (range(3, 5), 5 + 7), (range(1), 1 + 5 + 4)):
        func = pk.make_prefill(c, shapes, ROWS, MAX_POS, MAX_POS, layers, workers=workers)
        ((name, src, _, _),) = lower_kernels([(func, [])], target=target)
        assert name == f"prefill_lfm2_moe_{layers.start}_{layers.stop}_kernel"
        assert src.count("tl_cooperative_checkpoint(") == meetings, layers
        arena, shared = map(int, re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src).groups())
        assert workers * arena + shared <= 8 << 20
        assert not re.search(r"[^_a-z]exp\(", src)
        if c.is_moe_layer(layers.stop - 1):
            assert "tl_hvx_sigmoid(" in src and "tl_hvx_sigmoid_fast(" in src and "(double)" in src
        else:
            assert "tl_hvx_sigmoid(" not in src


# ---------------------------------------------------------------- host emulation


def test_streamed_emulation_matches_eager(moe_bundle, monkeypatch):
    """StreamedW8A8Model, a layer of converted panels at a time, gives
    BundleModel's prefill arithmetic bit for bit, in the same batches; the
    continuation is the decode's."""
    c, path = moe_bundle
    _half_tables(monkeypatch)
    eager = BundleModel(path, token_batch=True, rows=ROWS)
    streamed = StreamedW8A8Model(path, rows=ROWS)
    ids = torch.tensor(_prompt(c))
    with torch.no_grad():
        s1, s2 = eager.new_state(), streamed.new_state()
        h1, h2 = eager.run(ids, s1), streamed.run(ids, s2)
        assert torch.equal(h1, h2) and s1.pos == s2.pos == N
        for a, b in zip(s1.k + s1.v + s1.conv, s2.k + s2.v + s2.conv):
            assert torch.equal(a, b)
        # Layer-major windows take the same batches.
        assert torch.equal(streamed.layer_major([ids])[0], h1)
        assert streamed.generate(ids, 3) == eager.generate(ids, 3)
    assert eager.batches(300) == [(0, 128), (128, 256), (256, 300)]
    adaptive = BundleModel(path, token_batch=True)
    assert adaptive.batches(1000) == [(0, 512), (512, 1000)] and adaptive.batches(1500) == [(0, 1024), (1024, 1500)]


def test_emulated_moe_ffn_is_the_decodes_within_int8_rounding(moe_bundle, monkeypatch):
    """A MoE layer's prefill FFN on the decode's routes: within the W8A8
    rounding of the decode's, and its rows' experts summed in top-k order."""
    c, path = moe_bundle
    _half_tables(monkeypatch)
    prefill = BundleModel(path, token_batch=True, rows=ROWS)
    decode = BundleModel(path).decode_model
    layer = c.moe_layers[0]
    torch.manual_seed(1)
    x = torch.randn(200, c.dim)
    with torch.no_grad():
        h = prefill.normalize(x, prefill.w[f"model.layers.{layer}.ffn_norm.weight"], c.eps)
        got = prefill._moe_prefill(layer, h, x) - x
        want = decode._moe(layer, h)
    assert (got - want).abs().max() <= 0.04 * want.abs().max()
    # Zero routing weights leave the residual.
    monkeypatch.setattr(BundleModel, "_route", lambda self, layer, x: (decode._route(layer, x)[0], torch.zeros(len(x), c.moe.top_k)))
    assert torch.equal(prefill._moe_prefill(layer, h, x), x)


def test_moe_bundles_have_no_fp16_prefill(moe_bundle):
    with pytest.raises(ValueError, match="no fp16 prefill"):
        BundleModel(moe_bundle[1], prefill_int8="all")


def test_quantize_eval_w8a8(moe_bundle, monkeypatch, tmp_path, capsys):
    """quantize.py --eval --w8a8 scores LFM2-MoE with the streamed prefill
    emulation; --prefill has no LFM2-MoE arithmetic."""
    import quantize

    c, path = moe_bundle
    _half_tables(monkeypatch)
    windows = [torch.tensor(_prompt(c, 64))]
    monkeypatch.setattr(quantize, "text_windows", lambda *args: windows)
    monkeypatch.setattr(sys, "argv", ["quantize", "--model", "ckpt", "--eval", path, "--text", "text", "--windows", "1", "--w8a8"])
    quantize.main()
    ppl = float(capsys.readouterr().out.rsplit("ppl ", 1)[1])
    model = StreamedW8A8Model(path)
    assert np.isfinite(ppl) and ppl == round(evaluate.perplexity(model, windows), 4)
    monkeypatch.setattr(sys, "argv", ["quantize", "--model", "ckpt", "--eval", path, "--text", "text", "--prefill"])
    with pytest.raises(SystemExit):
        quantize.main()
    assert "LFM2-MoE support --w8a8 or streamed decode" in capsys.readouterr().err
