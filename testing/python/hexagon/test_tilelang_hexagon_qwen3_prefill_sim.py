"""SDK instruction tests of the integer maps and FP32 epilogues, independent of HMX."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout, pack_panel
from test_tilelang_hexagon_qwen3_decode_sim import _simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
import prefill_qwen3 as pp  # noqa: E402
from w8a8 import backend_half_tables, quantize_rows, requantize_block  # noqa: E402

pytestmark = [
    pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator"),
    pytest.mark.parametrize("arch", ["v73", "v79"]),
]


def test_slice_quantization(arch, tmp_path):
    @T.prim_func
    def pack(
        X: T.Tensor((128, 4096), "float32"),
        Norm: T.Tensor((1, 4096), "float32"),
        Y: T.Tensor((128, 4096), "float16"),
        A: T.Tensor((256, 2048), "uint8"),
        S: T.Tensor((256,), "float32"),
        B: T.Tensor((256, 2048), "uint8"),
        TOut: T.Tensor((256,), "float32"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            plan = SimpleNamespace(tb=128, workers=1)
            work = T.alloc_shared((pp.PRIVATE_BYTES,), "uint8", align=2048)
            bf = SimpleNamespace(work=work, profile=False, worker=0, plan=plan, aq=A, sa=S, eps=1e-6)
            pp.pack_rows(bf, X, 0, Norm, 0, 128, 2, 2048, True)
            hidden = SimpleNamespace(work=work, profile=False, worker=0, plan=plan, aq=B, sa=TOut)
            pp.pack_rows(hidden, Y, 0, None, 0, 128, 2, 2048, False)

    torch.manual_seed(110)
    # Powers of two separate the slice maxima and keep codes away from ties.
    x = torch.randint(0, 2, (128, 4096)).float() * 2 - 1
    norm = torch.ones(4096)
    norm[2048:] *= 8
    y = torch.randn(128, 4096).half()
    y[:8, 2048:] *= 0.0001
    y[8:16, :2048] = 0
    codes, scale = torch.empty(256, 2048, dtype=torch.uint8), torch.empty(256)
    ((a, sa, b, sb),) = _simulate(tmp_path, arch, pack, [[x, norm, y, codes, scale, codes, scale]], 4)
    for rows, q, s, half in ((x * norm, a, sa, False), (y.float(), b, sb, True)):
        want, peak = quantize_rows(torch.cat(rows.chunk(2, -1)).numpy(), token_batch=True, hidden=half)
        assert torch.equal(q, torch.from_numpy(want))
        torch.testing.assert_close(s, torch.from_numpy(peak).flatten(), rtol=1e-5, atol=1e-8)


def test_panel_requantization(arch, tmp_path):
    @T.prim_func
    def convert(
        W: T.Tensor((1, 2, 128, 2048), "int4"),
        S: T.Tensor((1, 2, 1, 32, 128), "float16"),
        Q: T.Tensor((64, 2048), "int8"),
        Scale: T.Tensor((64,), "float32"),
        Bias: T.Tensor((64,), "int32"),
        Shift: T.Tensor((64,), "int32"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            work = T.alloc_shared((pp.PRIVATE_BYTES,), "uint8", align=2048)
            tile = pp.weight_tile(work, 0, 2048)
            T.annotate_layout(
                {
                    W: make_hvx_panel_layout(W),
                    tile.raw: make_hvx_panel_layout(tile.raw),
                    Q: make_hvx_panel_layout(Q, paired=True),
                    tile.w: make_hvx_panel_layout(tile.w, paired=True),
                }
            )
            bf = SimpleNamespace(profile=False)
            pp.fetch_panel(bf, W, S, 0, 1, 64, tile, 1)
            pp.wait(bf)
            pp.prepare(bf, tile, 1, tile.w, Scale, Bias, Shift, 2048)
            T.copy(tile.w, Q)

    torch.manual_seed(11)
    raw = torch.randint(-8, 8, (2, 128, 2048), dtype=torch.int8)
    scales = torch.rand(2, 128, 32).half() / 32
    scales[1, 64] = 0
    scales[1, 65] *= 0.001
    raw[1, 66] = -8
    args = [pack_panel(raw, 4), scales.transpose(1, 2), torch.empty(64, 2048, dtype=torch.uint8), torch.empty(64)]
    args += [torch.empty(64, dtype=torch.int32)] * 2
    ((q, s, bias, shift),) = _simulate(tmp_path, arch, convert, [args], 4)
    want, scale = requantize_block(raw[1, 64:].numpy(), scales[1, 64:].numpy(), token_batch=True)
    assert torch.equal(q.flatten(), pack_panel(torch.from_numpy(want), 8, paired=True))
    bound = torch.from_numpy(want).int().abs().sum(1) * 128
    expected = (torch.frexp(bound.double()).exponent - 15).clamp_min(0)
    assert torch.equal(shift, expected)
    assert torch.equal(bias, ((1 << expected) >> 1) - 128 * torch.from_numpy(want).int().sum(1))
    torch.testing.assert_close(s, torch.from_numpy(scale) * (1 << expected), rtol=1e-6, atol=0)


def test_gate_and_six_slice_down(arch, tmp_path):
    @T.prim_func
    def consume(
        Dots: T.Tensor((10, 64, 64), "int16"),
        Sw: T.Tensor((4, 64), "float32"),
        Sa: T.Tensor((128,), "float32"),
        Partial: T.Tensor((64, 64), "float32"),
        Hid: T.Tensor((64, 64), "float16"),
        X: T.Tensor((64, 64), "float32"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            work = T.alloc_shared((pp.PRIVATE_BYTES,), "uint8", align=2048)
            plan = SimpleNamespace(tb=64, parts=2, pair=2, passes=3)
            narrow = [T.alloc_shared((64, 64), "int16") for _ in range(4)]
            scales = [T.alloc_shared((64,), "float32") for _ in range(4)]
            bf = SimpleNamespace(
                work=work,
                profile=False,
                plan=plan,
                sa=Sa,
                sw=scales,
                narrow=narrow,
                acc=T.alloc_shared((64, 64), "float32"),
                residual=T.alloc_shared((64, 64), "float32"),
                x=X,
                hid=Hid,
                partial=Partial,
            )
            for p in list(range(4)):
                T.copy(Dots[p, :, :], narrow[p])
                T.copy(Sw[p, :], scales[p])
            pp.gate_chunk(bf, 0, 0)
            pp.wait(bf)
            for step in T.serial(3):
                for p in list(range(2)):
                    T.copy(Dots[4 + 2 * step + p, :, :], narrow[p])
                pp.add_chunk(bf, 0, 0, step, True)
                pp.wait(bf)

    torch.manual_seed(27)
    dots = torch.randint(-31000, 31000, (10, 64, 64), dtype=torch.int16)
    sw = torch.full((4, 64), 2.0**-8)
    sw[0, ::2] = 2.0**-16
    sa = torch.full((128,), 2.0**-7)
    sa[64:] *= 2
    x = torch.randn(64, 64)
    # All six contributions together change the residual, separately they vanish.
    x[0, 1] = 2**24
    dots[4:, 0, 1] = 16384
    ((hid, got),) = _simulate(tmp_path, arch, consume, [[dots, sw, sa, torch.zeros_like(x), x.half(), x]], 2)
    parts = [d.float() * sa.reshape(2, 64, 1)[p % 2] * sw[p if p < 4 else p % 2] for p, d in enumerate(dots)]
    gate, up = (parts[0] + parts[1]).half(), (parts[2] + parts[3]).half()
    sigmoid = backend_half_tables(arch)[0][gate.view(torch.int16).int() & 65535]
    torch.testing.assert_close(hid, gate * sigmoid * up, rtol=0, atol=0)
    torch.testing.assert_close(got, x + sum(parts[4:]), rtol=0, atol=0)
