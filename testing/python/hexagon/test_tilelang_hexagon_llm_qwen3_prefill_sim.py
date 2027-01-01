"""SDK instruction tests of the integer maps and FP32 epilogues, independent of HMX."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout, pack_panel
from test_tilelang_hexagon_llm_qwen3_decode_sim import _simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.kernels.qwen3 import prefill_w8a8 as pp  # noqa: E402
from engine.weights.w8a8 import backend_half_tables, quantize_rows, requantize_block  # noqa: E402

pytestmark = [
    pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator"),
    pytest.mark.parametrize("arch", ["v73", "v79"]),
]


def test_slice_quantization(arch, tmp_path):
    @T.prim_func
    def pack(
        X: T.Tensor((256, 4096), "float32"),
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
            bf = SimpleNamespace(work=work, profile=False, worker=0, plan=plan, aq=A, sa=S, eps=1e-6, x_base=128)
            pp.pack_rows(bf, X, 0, Norm, 0, 128, 2, 2048, True)
            hidden = SimpleNamespace(work=work, profile=False, worker=0, plan=plan, aq=B, sa=TOut)
            pp.pack_rows(hidden, Y, 0, None, 0, 128, 2, 2048, False)

    torch.manual_seed(110)
    # Powers of two separate the slice maxima and keep codes away from ties.
    x = torch.randint(0, 2, (128, 4096)).float() * 2 - 1
    x[:, 2048:] *= 2
    norm = torch.ones(4096)
    norm[2048:] *= 4
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * norm
    y = torch.randn(128, 4096).half()
    y[:8, 2048:] *= 0.0001
    y[8:16, :2048] = 0
    codes, scale = torch.empty(256, 2048, dtype=torch.uint8), torch.empty(256)
    # Exercise both the initial DMA and lookahead from the second slot.
    ring = torch.cat((torch.zeros_like(x), x))
    ((a, sa, b, sb),) = _simulate(tmp_path, arch, pack, [[ring, norm, y, codes, scale, codes, scale]], 4)
    for rows, q, s, half in ((normalized, a, sa, False), (y.float(), b, sb, True)):
        want, peak = quantize_rows(torch.cat(rows.chunk(2, -1)).numpy(), token_batch=True, hidden=half)
        assert torch.equal(q, torch.from_numpy(want))
        torch.testing.assert_close(s, torch.from_numpy(peak).flatten(), rtol=1e-5, atol=1e-8)


def test_panel_requantization(arch, tmp_path):
    size = pp.PRIVATE_BYTES - (pp.V_BYTES if arch == "v73" else 0)

    @T.prim_func
    def convert(
        W: T.Tensor((1, 2, 128, 2048), "int4"),
        S: T.Tensor((1, 2, 1, 32, 128), "float16"),
        Q: T.Tensor((4, 64, 2048), "int8"),
        Scale: T.Tensor((4, 64), "float32"),
        Bias: T.Tensor((4, 64), "int32"),
        Shift: T.Tensor((4, 64), "int32"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            work = T.alloc_shared((size,), "uint8", align=2048)
            panels = pp._panels(work, 2048, 4)
            tile = panels.tile
            scales = [T.alloc_shared((64,), "float32") for _ in range(4)]
            biases = [T.alloc_shared((64,), "int32") for _ in range(4)]
            shifts = [T.alloc_shared((64,), "int32") for _ in range(4)]
            layouts = {W: make_hvx_panel_layout(W), tile.raw: make_hvx_panel_layout(tile.raw), Q: make_hvx_panel_layout(Q, paired=True)}
            for weight in panels.w:
                layouts[weight] = make_hvx_panel_layout(weight, paired=True)
            T.annotate_layout(layouts)
            bf = SimpleNamespace(profile=False)
            pp.fetch_panel(bf, W, S, 0, 0, 0, tile, 0)
            for p in list(range(4)):
                if p + 1 < 4:
                    pp.fetch_panel(bf, W, S, 0, (p + 1) % 2, (p + 1) // 2 * 64, tile, (p + 1) % 2)
                    pp.wait(bf, 2)
                else:
                    pp.wait(bf)
                pp.prepare(bf, tile, p % 2, panels.w[p], scales[p], biases[p], shifts[p], 2048)
            # A QKV epilogue needs two fp32 tiles and one fp16 tile.
            # All four converted weights must survive until the next GEMM.
            scratch = pp.workspace_view(work, (2, 64, 128), "float32", pp.EPILOGUE_OFFSET)
            result = pp.workspace_view(work, (64, 128), "float16", pp.RESULT_OFFSET)
            T.fill(scratch, 42)
            T.fill(result, 17)
            for p in list(range(4)):
                T.copy(panels.w[p], Q[p, :, :])
                T.copy(scales[p], Scale[p, :])
                T.copy(biases[p], Bias[p, :])
                T.copy(shifts[p], Shift[p, :])

    convert = convert.with_attr("hexagon.batch_panel_loads", 1)
    torch.manual_seed(11)
    raw = torch.randint(-8, 8, (2, 128, 2048), dtype=torch.int8)
    scales = torch.rand(2, 128, 32).half() / 32
    scales[:, ::64] = 0
    scales[:, 1::64] *= 0.001
    scales[:, :, ::2].neg_()  # A positive extreme can map to the -8 code.
    raw[:, 2::64] = -8
    raw[:, 3::64] = 7
    args = [pack_panel(raw, 4), scales.transpose(1, 2), torch.empty(4, 64, 2048, dtype=torch.uint8), torch.empty(4, 64)]
    args += [torch.empty(4, 64, dtype=torch.int32)] * 2
    ((q, s, bias, shift),) = _simulate(tmp_path, arch, convert, [args], 4)
    for p in range(4):
        rows = slice(p // 2 * 64, (p // 2 + 1) * 64)
        want, scale = requantize_block(raw[p % 2, rows].numpy(), scales[p % 2, rows].numpy(), token_batch=True)
        assert torch.equal(q[p].flatten(), pack_panel(torch.from_numpy(want), 8, paired=True))
        bound = torch.from_numpy(want).int().abs().sum(1) * 128
        expected = (torch.frexp(bound.double()).exponent - 15).clamp_min(0)
        assert torch.equal(shift[p], expected)
        assert torch.equal(bias[p], ((1 << expected) >> 1) - 128 * torch.from_numpy(want).int().sum(1))
        torch.testing.assert_close(s[p], torch.from_numpy(scale) * (1 << expected), rtol=1e-6, atol=0)


def test_gate_and_six_slice_down(arch, tmp_path):
    @T.prim_func
    def consume(
        Dots: T.Tensor((10, 64, 64), "int16"),
        Sw: T.Tensor((4, 64), "float32"),
        Sa: T.Tensor((128,), "float32"),
        Partial: T.Tensor((64, 64), "float32"),
        Hid: T.Tensor((64, 128), "float16"),
        X: T.Tensor((128, 128), "float32"),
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
                gate_out=pp.workspace_view(work, (64, 64), "float16", pp.EPILOGUE_OFFSET),
                acc=pp.workspace_view(work, (64, 64), "float32", pp.EPILOGUE_OFFSET),
                residual=pp.workspace_view(work, (64, 64), "float32", pp.EPILOGUE_OFFSET + 64 * 64 * 4),
                x=X,
                x_base=64,
                tp=True,
                d_col=64,
                f_col=64,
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
    # Large negative gates and large up values occur together in layer 2.
    # A minimum-normal sigmoid here would leave a spurious value near -0.56.
    sw[0, 3] = sw[2, 3] = 0.5
    dots[0, 0, 3], dots[1, 0, 3] = -24576, 0
    dots[2, 0, 3], dots[3, 0, 3] = 24576, 0
    # Write only rank one's half and index the partial buffer locally.
    ring = torch.full((128, 128), 7.0)
    ring[64:, 64:] = x
    initial = torch.full((64, 128), 9.0, dtype=torch.float16)
    ((hid, got),) = _simulate(tmp_path, arch, consume, [[dots, sw, sa, torch.zeros_like(x), initial, ring]], 2)
    parts = [d.float() * sa.reshape(2, 64, 1)[p % 2] * sw[p if p < 4 else p % 2] for p, d in enumerate(dots)]
    gate, up = (parts[0] + parts[1]).half(), (parts[2] + parts[3]).half()
    sigmoid = backend_half_tables(arch)[0][gate.view(torch.int16).int() & 65535]
    assert hid[0, 67] == 0
    assert (hid[:, :64] == 9).all()
    torch.testing.assert_close(hid[:, 64:], gate * sigmoid * up, rtol=0, atol=0)
    assert torch.equal(got[:64], ring[:64])
    assert (got[:, :64] == 7).all()
    torch.testing.assert_close(got[64:, 64:], x + sum(parts[4:]), rtol=0, atol=0)


def test_valid_tiled_append(arch, tmp_path):
    from engine.weights.panels import crouton_weight

    @T.prim_func
    def append(
        Data: T.Tensor((64, 128), "float16"),
        Pos: T.Tensor((2,), "int32"),
        K: T.Tensor((1, 1536, 128), "float16"),
        V: T.Tensor((1, 1536, 128), "float16"),
    ):
        with T.Kernel(1):
            T.annotate_layout(pp.kv_layouts(K, V))
            pp.store_valid(K, 0, Pos[0], 0, Pos[1], Data)
            pp.store_valid(V, 0, Pos[0], 0, Pos[1], Data)

    torch.manual_seed(37)
    data = torch.randn(64, 128).half()
    before = torch.randn(1536, 128).half()
    positions = [(0, 1), (7, 64), (127, 1), (128, 63), (255, 3), (511, 64), (1023, 5), (1479, 57), (1535, 1)]
    cases = [[data, torch.tensor(p, dtype=torch.int32), crouton_weight(before), crouton_weight(before.T)] for p in positions]
    for (start, count), (k, v) in zip(positions, _simulate(tmp_path, arch, append, cases, 2), strict=True):
        want = before.clone()
        want[start : start + count] = data[:count]
        assert torch.equal(k, crouton_weight(want))
        assert torch.equal(v, crouton_weight(want.T))


def test_flash_kv_dma(arch, tmp_path):
    from engine.weights.panels import crouton_weight

    split_v = pp.split_v_dma(4608, {"kind": "hexagon", "mcpu": "hexagon" + arch})
    work_bytes = pp.PRIVATE_BYTES - pp.V_BYTES if split_v else pp.PRIVATE_BYTES

    # Three layers of 1536 rows put V panels 294912 bytes apart. A v73
    # 2D descriptor cannot encode the stride, so the four 8 KiB pieces
    # must still land next to one another in the actual flash workspace.
    @T.prim_func
    def fetch(
        K: T.Tensor((1, 4608, 128), "float16"),
        V: T.Tensor((1, 4608, 128), "float16"),
        Keys: T.Tensor((2, 128, 128), "float16"),
        Values: T.Tensor((2, 128, 128), "float16"),
    ):
        with T.Kernel(1):
            work = T.alloc_shared((work_bytes,), "uint8", align=2048)
            fa = pp.flash_workspace(work, 2, split_v)
            io = SimpleNamespace(k=K, v=V)
            T.annotate_layout({**pp.kv_layouts(K, V), **pp.kv_layouts(fa.k, fa.v)})
            for b in T.serial(2):
                pp.fetch_kv(io, fa, 2, 0, b, 1536)
            T.dma_wait()
            for b, i, j in T.Parallel(2, 128, 128):
                Keys[b, i, j] = fa.k[b, i, j]
                Values[b, i, j] = fa.v[b, i, j]

    torch.manual_seed(53)
    k, v = torch.randn(2, 4608, 128).half()
    blank = torch.empty(2, 128, 128).half()
    ((keys, values),) = _simulate(tmp_path, arch, fetch, [[crouton_weight(k), crouton_weight(v.T), blank, blank]], 2)
    torch.testing.assert_close(keys, k[3072:3328].view_as(keys), rtol=0, atol=0)
    torch.testing.assert_close(values, v[3072:3328].view_as(values), rtol=0, atol=0)


def test_mask_and_online_softmax(arch, tmp_path):
    from engine.weights.panels import crouton_weight

    @T.prim_func
    def softmax(
        Scores: T.Tensor((2, 128, 128), "float16"),
        Pos: T.Tensor((2,), "int32"),
        K: T.Tensor((2, 128, 128), "float16"),
        V: T.Tensor((2, 128, 128), "float16"),
        Prob: T.Tensor((128, 128), "float16"),
        Den: T.Tensor((128,), "float32"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            work = T.alloc_shared((pp.PRIVATE_BYTES,), "uint8", align=2048)
            fa = pp.flash_workspace(work, 1)
            T.annotate_layout({**pp.kv_layouts(K, V), fa.s: pp.make_hmx_activation_layout(fa.s), fa.p: pp.make_hmx_activation_layout(fa.p)})
            tiles = SimpleNamespace(k=K, v=V)
            pp.clear_tail(tiles, 1, Pos[1])
            for kb in T.serial(2):
                T.copy(Scores[kb, :, :], fa.s)
                pp.flash_softmax(fa, 0, kb, Pos[0], 128, 128, first_block_init=True)
            T.copy(fa.p, Prob)
            T.copy(fa.ls[0, :], Den)

    torch.manual_seed(45)
    scores = torch.randn(2, 128, 128).half()
    # A common maximum isolates the backend's alpha(0) polynomial.
    scores.clamp_max_(4)
    scores[0, :, 0] = 5
    cases, expected = [], []
    for base, end in ((1, 1), (123, 124), (127, 127), (128, 128)):
        tile = torch.randn_like(scores)
        tile[1, end:] = float("nan")
        cases.append(
            [
                scores,
                torch.tensor([base, end], dtype=torch.int32),
                crouton_weight(tile),
                crouton_weight(tile.mT),
                scores[0],
                torch.empty(128),
            ]
        )
        tile[1, end:] = 0
        expected.append((base, crouton_weight(tile), crouton_weight(tile.mT)))
    exp2 = backend_half_tables(arch)[1]
    for (base, k, v), (got_k, got_v, p, den) in zip(expected, _simulate(tmp_path, arch, softmax, cases, 4), strict=True):
        assert torch.equal(got_k, k) and torch.equal(got_v, v)
        qpos = base + torch.arange(128)[:, None]
        cols = torch.arange(256).reshape(2, 1, 128)
        delta = scores.masked_fill(cols > qpos, -65504) - 5
        prob = exp2[delta.view(torch.int16).int() & 65535]
        assert torch.equal(p, prob[1])
        sums = prob.float().sum(-1)
        torch.testing.assert_close(den, sums[0] * 0.9999280741 + sums[1], rtol=1e-5, atol=1e-5)


def test_sliced_norm_rope_and_qkv_order(arch, tmp_path):
    from engine.weights.panels import crouton_weight

    @T.prim_func
    def heads(
        Dots: T.Tensor((4, 64, 64), "int16"),
        Sw: T.Tensor((4, 64), "float32"),
        Sa: T.Tensor((128,), "float32"),
        Norm: T.Tensor((1, 128), "float32"),
        Cos: T.Tensor((256, 64), "float32"),
        Sin: T.Tensor((256, 64), "float32"),
        Q: T.Tensor((1, 64, 128), "float16"),
        K: T.Tensor((1, 256, 128), "float16"),
        V: T.Tensor((1, 256, 128), "float16"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            T.annotate_layout(pp.kv_layouts(K, V))
            work = T.alloc_shared((pp.PRIVATE_BYTES,), "uint8", align=2048)
            plan = SimpleNamespace(tb=64, parts=2)
            narrow = [T.alloc_shared((64, 64), "int16") for _ in range(4)]
            scales = [T.alloc_shared((64,), "float32") for _ in range(4)]
            bf = SimpleNamespace(work=work, profile=False, plan=plan, sa=Sa, sw=scales, narrow=narrow, eps=1e-6)
            io = SimpleNamespace(k=K, v=V, queries=Q, cos=Cos, sin=Sin, span=0, q_norm=Norm, k_norm=Norm)
            for p in list(range(4)):
                T.copy(Dots[p, :, :], narrow[p])
                T.copy(Sw[p, :], scales[p])
            for head in T.serial(3):
                pp.head_chunk(bf, 0, head * 128, io, 0, 219, 37)

    torch.manual_seed(235)
    dots = torch.randint(-30000, 30000, (4, 64, 64), dtype=torch.int16)
    sw = torch.rand(4, 64) / 512
    sa = torch.rand(128) / 32
    norm = torch.rand(1, 128) + 0.5
    angles = torch.randn(256, 64)
    blank = torch.zeros(256, 128, dtype=torch.float16)
    args = [dots, sw, sa, norm, angles.cos(), angles.sin(), blank[:64], blank, blank]
    ((q, k, v),) = _simulate(tmp_path, arch, heads, [args], 3)
    z = dots.float() * sa.reshape(2, 64, 1).repeat(2, 1, 1) * sw[:, None, :]
    head = torch.cat([z[0] + z[1], z[2] + z[3]], -1)
    h = head * torch.rsqrt(head.square().mean(-1, keepdim=True) + 1e-6) * norm
    lo, hi = h[:37].chunk(2, dim=-1)
    co, si = angles[219:].cos(), angles[219:].sin()
    rot = torch.cat([lo * co - hi * si, hi * co + lo * si], -1)
    keys, values = blank.clone(), blank.clone()
    keys[219:] = rot
    values[219:] = head[:37]
    torch.testing.assert_close(q[:37], (rot * (pp.LOG2E / 128**0.5)).half(), rtol=0.002, atol=1e-5)
    torch.testing.assert_close(k.flatten(), crouton_weight(keys).flatten(), rtol=0.002, atol=1e-4)
    torch.testing.assert_close(v.flatten(), crouton_weight(values.T).flatten(), rtol=0.002, atol=1e-4)


def test_value_cache_rounding(arch, tmp_path, monkeypatch):
    """Two 512-row calls sharing tiled KV. Read back the prefix via flash DMA."""
    from engine.weights.panels import crouton_weight, from_crouton_weight

    split_v = pp.split_v_dma(1024, {"kind": "hexagon", "mcpu": "hexagon" + arch})
    size = pp.PRIVATE_BYTES - (pp.V_BYTES if split_v else 0)

    def heads():
        @T.prim_func
        def run(
            Dots: T.Tensor((2, 8, 4, 64, 64), "int16"),
            Sw: T.Tensor((4, 64), "float32"),
            Sa: T.Tensor((1024,), "float32"),
            K: T.Tensor((1, 1024, 128), "float16"),
            V: T.Tensor((1, 1024, 128), "float16"),
            Keys: T.Tensor((8, 128, 128), "float16"),
            Values: T.Tensor((8, 128, 128), "float16"),
        ):
            T.annotate_pass_configs({"tl.enable_fast_math": True})
            with T.Kernel(1):
                work = T.alloc_shared((size,), "uint8", align=2048)
                fa = pp.flash_workspace(work, 4, split_v)
                T.annotate_layout({**pp.kv_layouts(K, V), **pp.kv_layouts(fa.k, fa.v)})
                plan = SimpleNamespace(tb=512, parts=2)
                narrow = [T.alloc_shared((64, 64), "int16") for _ in range(4)]
                scales = [T.alloc_shared((64,), "float32") for _ in range(4)]
                bf = SimpleNamespace(work=work, profile=False, plan=plan, sa=Sa, sw=scales, narrow=narrow, eps=1e-6)
                io = SimpleNamespace(k=K, v=V, queries=V, cos=V)
                for p in list(range(4)):
                    T.copy(Sw[p, :], scales[p])
                for batch in T.serial(2):
                    for chunk in T.serial(8):
                        for p in list(range(4)):
                            T.copy(Dots[batch, chunk, p, :, :], narrow[p])
                        pp.head_chunk(bf, chunk * 64, 256, io, 0, batch * 512, 512)
                    # At base 512 all four earlier KV blocks must still be
                    # visible, followed by four blocks of the new batch.
                    for kb in T.serial((batch + 1) * 4):
                        pp.fetch_kv(io, fa, 0, 0, kb, 1024)
                        T.dma_wait()
                        for i, j in T.Parallel(128, 128):
                            Keys[kb, i, j] = fa.k[kb % 2, i, j]
                            Values[kb, i, j] = fa.v[kb % 2, i, j]

        return run

    # Place fp16 halfway values at the two observed first divergent
    # residual rows. Use different signs in each batch to catch stale KV.
    dots = torch.full((1024, 4, 64), 1024, dtype=torch.int16)
    dots[20:512, ::2] += 1
    dots[793:, ::2] += 1
    dots[512:] *= -1
    dots[:, :, 1::2] *= -1
    chunks = dots.view(2, 8, 64, 4, 64).transpose(2, 3)
    keys = torch.arange(1024).half()[:, None].expand(1024, 128).contiguous()
    blank = torch.full_like(keys, float("nan"))
    args = [chunks, torch.ones(4, 64), torch.full((1024,), 1 / 2048), crouton_weight(keys), blank, blank, blank]

    def run(label):
        path = tmp_path / label
        path.mkdir()
        ((v, fetched_k, fetched_v),) = _simulate(path, arch, heads(), [args], 3)
        values = from_crouton_weight(v, (1024, 128)).T.contiguous()
        assert torch.equal(fetched_k, keys)
        assert torch.equal(fetched_v, values)
        return values.view(torch.int16)

    with monkeypatch.context() as m:
        m.setattr(pp, "EPILOGUE_OFFSET", 652 * 1024)
        m.setattr(pp, "RESULT_OFFSET", 716 * 1024)
        expected = run("previous")
    actual = run("current")
    assert (expected[:20, 0] == 0x3C00).all()
    assert (expected[512:793, 0] == -0x4400).all()
    assert torch.equal(actual, expected)


def test_stage_cut_quantization(arch, tmp_path):
    """Compare both activation quantizers as emitted by two full 8B stages."""
    import re
    import subprocess

    from tilelang.hexagon.runtime.session import lower_kernels
    from test_tilelang_hexagon_dequant_sim import _tool
    from llm_test_utils import _shapes, _wide

    # A stand-alone pack_rows trace cannot catch a helper getting folded
    # back into the large worker. Extract both helpers from each real cut
    # and compile separate translation units so LLVM cannot merge the cuts.
    c = _wide(36)
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch, "vtcm-capacity": 8 << 20}
    units = []
    names = []
    for layers in (4, 11):
        fn = pp.make_prefill(c, _shapes(c), 512, 33024, 33024, range(layers), workers=6 if arch == "v79" else 4, target=target)
        ((_, src, _, _),) = lower_kernels([(fn, [])], target=target)
        helpers = re.findall(r"^static [^\n]+\{.*?^}", src, re.MULTILINE | re.DOTALL)
        packers = [body for body in helpers if "float128" in body and "uint8_t128" in body and "half128" not in body]
        assert len(packers) == 2, "expected separate QKV and FFN activation quantizers"
        unit = tmp_path / f"cut{layers}.cc"
        for body in packers:
            names.append(re.search(r"void (\w+)\(", body)[1])
        unit.write_text(
            "#include <tl_templates/hexagon/common.h>\n#include <tl_templates/hexagon/hvx_lanes.h>\n"
            + "\n".join(body.replace("static ", 'extern "C" ', 1) for body in packers)
        )
        units.append(unit)

    # In the v79 11-layer worker the multiply at column 256 used to
    # spill before adding 0.5. The 4-layer worker kept extended precision.
    # Exercise both signs and both slices, with non-tie controls as well.
    declarations = "\n".join(f'extern "C" void {name}(float*, int32_t, uint8_t*);' for name in names)
    driver = tmp_path / "compare.cc"
    driver.write_text(f"""
#include <hexagon_standalone.h>
#include <stdint.h>
#include <string.h>
{declarations}
alignas(2048) static uint8_t work[{pp.PRIVATE_BYTES}];
alignas(128) static uint8_t ref[8 * 2048];
alignas(128) static float rec[32];
int main() {{
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  auto* rows = reinterpret_cast<float*>(work + 8 * 8 * 4096);
  auto* codes = work + 12 * 8 * 4096;
  for (int i = 0; i < 8 * 4096; ++i) {{
    float x = (i % 512 == 0) ? 1.0f : 0xc.bc7f4p-9f;
    rows[i] = (i & 1) ? -x : x;
  }}
  for (float &r : rec) r = 20.1f;
  void (*pack[])(float*, int32_t, uint8_t*) = {{{", ".join(names)}}};
  for (int p = 0; p < 2; ++p) {{
    for (int k = 0; k < 4; ++k) {{
      memset(codes, k, sizeof(ref));
      pack[k](rec, p, work);
      if (codes[0] != 148 || codes[256] < 128 || codes[256] > 129) return 1;
      if (k == 0) memcpy(ref, codes, sizeof(ref));
      else if (memcmp(ref, codes, sizeof(ref))) return 2;
    }}
  }}
  return 0;
}}
""")
    exe = tmp_path / "compare"
    flags = [
        "-mhvx",
        "-mhvx-length=128B",
        "-O2",
        "-std=c++17",
        "-mllvm",
        "-enable-xqf-gen=true",
        "-mllvm",
        "--disable-handle-qfp",
        "-mllvm",
        "-hexagon-insert=false",
    ]
    root = Path(__file__).resolve().parents[3]
    subprocess.run([_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", root / "src", *units, driver, "-o", exe], check=True, timeout=180)
    subprocess.run([_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe], cwd=tmp_path, check=True, timeout=180)
