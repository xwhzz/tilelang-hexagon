"""Sliced Qwen3 W8A8 projections and streamed arithmetic."""

import re
import sys
from pathlib import Path

import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import lower_kernels
from test_tilelang_hexagon_qwen3_decode import _shapes, _wide

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
import bundle  # noqa: E402
import prefill_qwen3 as pp  # noqa: E402
import quantize  # noqa: E402
from tiny import tiny_qwen3  # noqa: E402


def test_streamed_token_batch(tmp_path, monkeypatch):
    c, w, _ = tiny_qwen3(vocab=1409)
    path = tmp_path / "tiny.bundle"
    tensors, quant = quantize.build_tensors(c, w)
    bundle.write(path, c.to_dict(), tensors, quant)
    values = torch.arange(65536).short().view(torch.float16)
    monkeypatch.setattr(quantize, "backend_half_tables", lambda arch: (values.sigmoid(), values.exp2()))
    eager = quantize.BundleModel(path, token_batch=True)
    streamed = quantize.StreamedW8A8Model(path)
    ids = torch.tensor([0, 1408, 15, 783, 260])
    want = eager.layer_major([ids])[0]
    state = streamed.new_state()
    got = streamed.run(ids, state)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    for cache in state.k + state.v:
        assert torch.equal(cache, cache.half().float())
    torch.testing.assert_close(streamed.logits(got), eager.logits(want))
    assert streamed.generate(ids, 2) == eager.generate(ids, 2)


def test_sliced_preparations():
    c = _wide(36)
    sh = _shapes(c)
    for tb in (512, 1024):
        plan = pp.schedule(c, sh, tb, 4)
        assert plan.parts == plan.pair == 2 and plan.passes == 3
        counts = [
            (c.heads + 2 * c.kv_heads) * 2 * plan.parts,
            c.dim // pp.B * plan.parts,
            c.ff // pp.B * 2 * plan.parts,
            c.dim // pp.B * plan.pair * plan.passes,
        ]
        assert counts == [192, 128, 768, 384] and sum(counts) == 1472
    with pytest.raises(ValueError, match="at most 512"):
        pp.schedule(c, sh, 1024, 6)


def _ffn(c, sh, tb, workers):
    plan = pp.schedule(c, sh, tb, workers)

    @T.prim_func
    def ffn(
        W: T.Tensor(sh["ffn.w13"], "int4"),
        S: T.Tensor(sh["ffn.w13.scale"], "float16"),
        Down: T.Tensor(sh["ffn.w2"], "int4"),
        Sc: T.Tensor(sh["ffn.w2.scale"], "float16"),
        Norm: T.Tensor((1, c.dim), "float32"),
        X: T.Tensor((tb, c.dim), "float32"),
        Hid: T.Tensor((tb, c.ff), "float16"),
        Partial: T.Tensor((tb, c.dim), "float32"),
        valid: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(workers, num_workers=workers, cooperative=True) as w:
            T.annotate_dma_only(X, Hid, Partial)
            bf = pp.buffers(plan, w, X, Hid, Partial, c.eps, False)
            T.annotate_layout(pp.layouts(bf, (W, Down)))
            pp.pack_rows(bf, X, 0, Norm, 0, valid, plan.parts, plan.d, True)
            T.sync_grid()
            pp.gate_up(bf, W, S, 0, valid)
            T.sync_grid()
            pp.down_projection(bf, Down, Sc, 0, valid)

    return ffn


@pytest.mark.parametrize(("arch", "workers", "tb"), [("v79", 6, 512), ("v73", 4, 512), ("v73", 4, 1024), ("v79", 4, 1024)])
def test_sliced_arena(arch, workers, tb):
    c = _wide(1)
    fn = _ffn(c, _shapes(c), tb, workers)
    ((_, src, _, _),) = lower_kernels([(fn, [])], target={"kind": "hexagon", "mcpu": "hexagon" + arch})
    assert src.count("tl_hexagon_hmx_gemm_int_requant<") == 6
    worker = int(re.search(r"tl_vtcm_worker_arenas\((\d+)u,", src)[1])
    assert worker * workers + 2 * tb * (2048 + 4) <= 8 << 20
