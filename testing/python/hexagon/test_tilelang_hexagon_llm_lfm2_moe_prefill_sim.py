"""The HVX and DMA parts of the LFM2-MoE W8A8 prefill (prefill_moe_w8a8.py) on
the SDK's instruction simulator, which has no HMX: the routing pass, the
routing table, the gather waves, the experts' hidden rows with their routing
weights, their stores and the combine, against NumPy.

One program runs each macro once a worker in turn, so that every worker's
share is covered. A DMA copy happens at the first wait that retires it
(test_tilelang_hexagon_llm_qwen3_decode_sim._simulate), so that a wrong
wait count reads stale data.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from test_tilelang_hexagon_llm_qwen3_decode_sim import _simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.kernels.common.moe import route, router_logits  # noqa: E402
from engine.kernels.lfm import prefill_moe_w8a8 as pk  # noqa: E402
from engine.kernels.common.w8a8 import ATT, R  # noqa: E402
from engine.kernels.lfm.prefill_w8a8 import DOWN_ROWS, GATE_ROWS, gate_scales, quantize_down, write_gate_chunk  # noqa: E402
from engine.weights import moe  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from engine.weights.w8a8 import quantize_rows, requantize_block  # noqa: E402
from llm_test_utils import LOGIT_ERROR, ROUTE_TIE, SIGMOID_ERROR, logit_error, near_tie_routes  # noqa: E402

pytestmark = [
    pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator"),
    pytest.mark.parametrize("arch", ["v73", "v79"]),
]

TB, D, E, K = 128, 512, 32, 4
EPS = 1e-5
WORKERS = 3  # each macro runs once for each of three workers' shares


def _scalar(value):
    """A kernel's int32 scalar argument, for _simulate."""
    return torch.tensor(value, dtype=torch.int32)


def _ties(router, bias):
    """Experts 3, 7 and 19 score alike for every row, above the others: the
    same router row and a bias 2 above the others'. The lower expert comes
    first."""
    router[[7, 19]] = router[3]
    bias[[3, 7, 19]] = bias.max() + 2


def test_router_rows_and_routes(arch, tmp_path):
    """Eight rows at a time: the decode's router logits (HVX dot products in
    qf32) within LOGIT_ERROR of weights.moe.router_logits, and the decode's
    routing macro on them: from the device's own scores the model's routes
    bit for bit, from the model's logits the same but for near ties."""
    rows = 64

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, D), "float32"),
        router: T.Tensor((E, D), "float32"),
        bias: T.Tensor((1, E), "float32"),
        logits: T.Tensor((rows, E), "float32"),
        scores: T.Tensor((rows, E), "float32"),
        sel: T.Tensor((rows, K), "int32"),
        wts: T.Tensor((rows, K), "float32"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            rt = pk.routing_state(rows, E, D, K)
            group = T.alloc_shared((pk.ROUTE_ROWS, D), "float32")
            logit = T.alloc_shared((pk.ROUTE_ROWS, E), "float32")
            T.copy(router, rt.rv)
            for g in T.serial(rows // 8):
                T.copy(X[g * 8 : g * 8 + 8, :], group)
                router_logits(rt.rv, group, logit)
                for r in T.serial(8):
                    for e in T.Parallel(E):
                        logits[g * 8 + r, e] = logit[r, e]
                    route(
                        lambda j, r=r: logit[r, j],
                        lambda j: bias[0, j],
                        rt.s,
                        rt.score,
                        rt.idx,
                        rt.best,
                        rt.besti,
                        rt.sel_r,
                        rt.wts_r,
                        E,
                        K,
                    )
                    for e in T.Parallel(E):
                        scores[g * 8 + r, e] = rt.s[0, e]
                    for k in T.unroll(K):
                        sel[g * 8 + r, k] = rt.sel_r[k]
                        wts[g * 8 + r, k] = rt.wts_r[k]

    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, (rows, D)).astype(np.float32)
    router = (rng.normal(0, 1, (E, D)) / D**0.5).astype(np.float32)
    bias = rng.normal(0, 0.05, E).astype(np.float32)
    _ties(router, bias)
    # Saturated and tiny scores.
    x[1] *= 40
    x[2] *= -40
    args = [torch.from_numpy(t) for t in (x, router, bias[None])]
    args += [torch.zeros(rows, E), torch.zeros(rows, E), torch.zeros(rows, K, dtype=torch.int32), torch.zeros(rows, K)]
    ((logits, scores, sel, wts),) = _simulate(tmp_path, arch, kernel, [args], 4)
    want = moe.router_logits(x, router)
    error = logit_error(logits.numpy(), want, x, router)
    assert error <= LOGIT_ERROR, error
    s = scores.numpy()
    assert np.abs(s - moe.sigmoid(logits.numpy())).max() <= SIGMOID_ERROR
    own_sel, own_wts, _ = moe.route(s, bias, K)
    assert np.array_equal(sel.numpy(), own_sel) and np.array_equal(wts.numpy().view(np.int32), own_wts.view(np.int32))
    # Equal router rows give equal logits: the tie goes to the lower expert.
    assert (sel.numpy()[:, :3] == [3, 7, 19]).all()
    ref_sel, _, ref_score = moe.route(moe.sigmoid(want), bias, K)
    ties = near_tie_routes(sel.numpy(), ref_sel, ref_score, ROUTE_TIE)
    print(f"\n{arch}: {rows} rows routed, logits within {error:.2e} of the model's, {ties} near ties")


def _norm_route_kernel(valid_rows):
    @T.prim_func
    def kernel(
        X: T.Tensor((TB, D), "float32"),
        norm: T.Tensor((1, D), "float32"),
        router: T.Tensor((1, E, D), "float32"),
        bias: T.Tensor((1, E), "float32"),
        codes: T.Tensor((TB, D), "uint8"),
        sa: T.Tensor((TB,), "float32"),
        sel: T.Tensor((TB, K), "int32"),
        wts: T.Tensor((TB, K), "float32"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            T.annotate_dma_only(X, codes)
            rt = pk.routing_state(TB, E, D, K)
            work = T.alloc_shared((pk.route_bytes(D, E),), "uint8", align=2048)
            T.copy(router[0, :, :], rt.rv)
            for w in list(range(WORKERS)):
                bf = SimpleNamespace(worker=w, profile=False, work=work, x=X, codes=codes, eps=EPS)
                pk.norm_route(bf, rt, norm, 0, bias, 0, valid_rows, D, WORKERS)
            T.copy(rt.sa, sa)
            T.copy(rt.sel, sel)
            T.copy(rt.wts, wts)

    return kernel


def test_norm_route_pass(arch, tmp_path):
    """The FFN-norm pass of a MoE layer: each row's codes and scale as the
    dense prefill's quantize gives them, and its routes; against the host's
    normalized rows, whose sums run in another order."""
    valid = 100
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, (TB, D)).astype(np.float32)
    norm = (1 + 0.1 * rng.normal(0, 1, D)).astype(np.float32)
    router = (rng.normal(0, 1, (E, D)) / D**0.5).astype(np.float32)
    bias = rng.normal(0, 0.05, E).astype(np.float32)
    _ties(router, bias)
    args = [torch.from_numpy(t) for t in (x, norm[None], router[None], bias[None])]
    args += [torch.zeros(TB, D, dtype=torch.uint8), torch.zeros(TB), torch.zeros(TB, K, dtype=torch.int32), torch.zeros(TB, K)]
    ((codes, sa, sel, wts),) = _simulate(tmp_path, arch, _norm_route_kernel(valid), [args], 4)
    # The host's normalization of the prefill: its fast rsqrt, with the sums
    # in another order.
    model = SimpleNamespace(half_math=True)
    rows = BundleModel.normalize(model, torch.from_numpy(x), torch.from_numpy(norm), EPS).numpy()
    want, scale = quantize_rows(rows, token_batch=True)
    # Whole 128-row groups are coded, the rows past valid too.
    np.testing.assert_allclose(sa.numpy(), scale[:, 0], rtol=4e-6, atol=0)
    diff = codes.numpy().astype(np.int32) - want
    assert np.abs(diff).max() <= 1 and (diff != 0).mean() < 1e-3, (np.abs(diff).max(), (diff != 0).mean())
    logits = moe.router_logits(rows, router)
    ref_sel, ref_wts, ref_score = moe.route(moe.sigmoid(logits), bias, K)
    # The rows differ from the host's by the norm's rounding: near ties only.
    ties = near_tie_routes(sel.numpy(), ref_sel, ref_score, ROUTE_TIE)
    same = (sel.numpy() == ref_sel).all(-1)
    np.testing.assert_allclose(wts.numpy()[same], ref_wts[same], rtol=1e-5, atol=1e-7)
    assert (sel.numpy()[:, :3] == [3, 7, 19]).all()
    print(f"\n{arch}: codes off by one {(diff != 0).sum()} of {diff.size}, near ties {ties}")


def test_routing_table(arch, tmp_path):
    """The counting sort of the valid rows' routes: each expert's rows in token
    order, their weights, and each (row, k)'s place; routes past valid count
    for nothing. Each group's counts (count_routes), then each worker's
    share of the table, as the routing pass and the table phase build them."""
    tb = 64

    @T.prim_func
    def kernel(
        sel: T.Tensor((tb, K), "int32"),
        wts: T.Tensor((tb, K), "float32"),
        offsets: T.Tensor((E + 1,), "int32"),
        toks: T.Tensor((tb * K,), "int32"),
        tw: T.Tensor((tb * K,), "float32"),
        pos: T.Tensor((tb, K), "int32"),
        valid: T.int32,
    ):
        with T.Kernel(1):
            rt = pk.routing_state(tb, E, 64, K)
            T.copy(sel, rt.sel)
            T.copy(wts, rt.wts)
            for g in T.serial(tb // pk.ROUTE_ROWS):
                pk.count_routes(rt, g, valid)
            for w in list(range(WORKERS)):
                pk.route_table(rt, valid, w, WORKERS)
            T.copy(rt.offsets, offsets)
            T.copy(rt.toks, toks)
            T.copy(rt.tw, tw)
            T.copy(rt.pos, pos)

    rng = np.random.default_rng(3)
    cases = []
    for valid in (tb, 45, 1):
        # Every token picks expert 30, in any place, and none expert 0.
        others = [e for e in range(1, E) if e != 30]
        sel = np.stack([rng.permutation([30, *rng.choice(others, K - 1, replace=False)]) for _ in range(tb)]).astype(np.int32)
        wts = rng.random((tb, K)).astype(np.float32)
        # Rows past valid hold garbage.
        sel[valid:] = 99
        args = [torch.from_numpy(sel), torch.from_numpy(wts), torch.zeros(E + 1, dtype=torch.int32)]
        args += [
            torch.full((tb * K,), -1, dtype=torch.int32),
            torch.zeros(tb * K),
            torch.full((tb, K), -1, dtype=torch.int32),
            _scalar(valid),
        ]
        cases.append(args)
    results = _simulate(tmp_path, arch, kernel, cases, 5)
    for args, (offsets, toks, tw, pos, _) in zip(cases, results):
        sel, wts, valid = args[0].numpy(), args[1].numpy(), int(args[-1])
        count = np.bincount(sel[:valid].ravel(), minlength=E)
        assert np.array_equal(offsets.numpy(), np.concatenate([[0], np.cumsum(count)]))
        assert count[0] == 0 and count[30] == valid
        n = valid * K
        order = [(e, t, k) for e in range(E) for t in range(valid) for k in range(K) if sel[t, k] == e]
        assert np.array_equal(toks.numpy()[:n], [t for _, t, _ in order])
        assert np.array_equal(tw.numpy()[:n], [wts[t, k] for _, t, k in order])
        place = np.full((args[0].shape[0], K), -1)
        for j, (_, t, k) in enumerate(order):
            place[t, k] = j
        assert np.array_equal(pos.numpy()[:valid], place[:valid])


def _gather_kernel():
    @T.prim_func
    def kernel(
        codes: T.Tensor((TB, D), "uint8"),
        scales: T.Tensor((TB,), "float32"),
        toks: T.Tensor((TB * K,), "int32"),
        rows: T.Tensor((TB, D), "uint8"),
        sa: T.Tensor((TB,), "float32"),
        at: T.int32,
        count: T.int32,
    ):
        with T.Kernel(1):
            T.annotate_dma_only(codes)
            rt = pk.routing_state(TB, E, 64, K)
            aq = T.alloc_global((TB, D), "uint8", scope="global.vtcm")
            sa_e = T.alloc_global((TB,), "float32", scope="global.vtcm")
            work = T.alloc_shared((2 * pk.GATHER * D,), "uint8", align=2048)
            T.annotate_layout({aq: make_hmx_activation_layout(aq)})
            T.copy(scales, rt.sa)
            T.copy(toks, rt.toks)
            T.clear(aq)
            T.clear(sa_e)
            for w in list(range(WORKERS)):
                bf = SimpleNamespace(worker=w, profile=False, work=work, codes=codes, aq=aq, sa=sa_e)
                pk.gather(bf, rt, at, count, D, WORKERS)
            T.copy(aq, rows)
            T.copy(sa_e, sa)

    return kernel


def test_gather_waves(arch, tmp_path):
    """An expert's rows into the HMX activation layout by DMA waves of eight,
    over the workers' shares: full and partial waves, one row, and an expert
    at the end of the table. A last partial wave repeats the last row."""
    rng = np.random.default_rng(9)
    codes = torch.from_numpy(rng.integers(0, 256, (TB, D), dtype=np.uint8))
    scales = torch.from_numpy(rng.random(TB).astype(np.float32))
    toks = torch.from_numpy(rng.integers(0, TB, TB * K).astype(np.int32))
    cases = []
    for at, count in ((0, 128), (5, 45), (300, 1), (TB * K - 61, 61), (17, 24)):
        cases.append([codes, scales, toks, torch.zeros(TB, D, dtype=torch.uint8), torch.zeros(TB), _scalar(at), _scalar(count)])
    results = _simulate(tmp_path, arch, _gather_kernel(), cases, 4)
    for args, (rows, sa, _, _) in zip(cases, results):
        at, count = int(args[-2]), int(args[-1])
        padded = -(-count // pk.GATHER) * pk.GATHER
        picked = toks[[min(at + j, at + count - 1) for j in range(padded)]].long()
        assert torch.equal(rows[:padded], codes[picked]) and torch.equal(sa[:padded], scales[picked])
        assert not rows[padded:].any() and not sa[padded:].any()


def test_gate_chunks_in_64_row_blocks(arch, tmp_path):
    """The experts' gate/up epilogue in 64-row blocks (write_gate_chunk with
    span R), each block's hidden rows stored from a two-slot ring: the rows
    LFM2's 128-row blocks give, bit for bit, and none past the last block."""
    valid, F, n = 300, 128, 384

    @T.prim_func
    def kernel(
        gate: T.Tensor((n, 64), "int16"),
        up: T.Tensor((n, 64), "int16"),
        sa: T.Tensor((n,), "float32"),
        by128: T.Tensor((n, F), "float16"),
        by64: T.Tensor((n, F), "float16"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            T.annotate_dma_only(by128, by64)
            sa_v = T.alloc_global((n,), "float32", scope="global.vtcm")
            narrow = T.alloc_shared((R, 64), "int16")
            up_v = T.alloc_shared((R, 64), "int16")
            sg = T.alloc_shared((64,), "float32")
            su = T.alloc_shared((64,), "float32")
            hg = T.alloc_shared((64,), "float16")
            hu = T.alloc_shared((64,), "float16")
            ok = T.alloc_shared((1,), "int32")
            T.copy(sa, sa_v)
            for j in T.Parallel(64):
                sg[j] = T.float32(2**-12)
                su[j] = T.float32(2**-11)
            gate_scales(sg, su, hg, hu, ok)
            for span, hid in ((ATT, by128), (R, by64)):
                bf = SimpleNamespace(worker=0, profile=False, out_ring=T.alloc_shared((2 * GATE_ROWS, 64), "float16"), hid=hid)
                for c in T.serial(T.ceildiv(valid, span) * (span // R)):
                    T.copy(gate[c * R : c * R + R, :], narrow)
                    T.copy(up[c * R : c * R + R, :], up_v)
                    write_gate_chunk(bf, narrow, up_v, sa_v, c * R, sg, su, hg, hu, ok, c, 0, valid, span)
                T.dma_wait()

    rng = np.random.default_rng(23)
    gate, up = (torch.from_numpy(rng.integers(-20000, 20000, (n, 64)).astype(np.int16)) for _ in range(2))
    # Rows of the fp16 path, and two chunks of the fp32 one: a scale too
    # large for half in each.
    sa = torch.full((n,), 2.0**-6)
    sa[[70, 200]] = 4.0
    blank = torch.full((n, F), 7.0, dtype=torch.float16)
    ((by128, by64),) = _simulate(tmp_path, arch, kernel, [[gate, up, sa, blank, blank.clone()]], 2)
    assert not torch.equal(by128[:valid, :64], blank[:valid, :64])
    assert torch.equal(by64[:valid, :64].view(torch.int16), by128[:valid, :64].view(torch.int16))
    # The 64-row blocks end at row 320; the 128-row blocks wrote to 384.
    assert torch.equal(by64[320:], blank[320:]) and not torch.equal(by128[320:384, :64], blank[320:384, :64])


@pytest.mark.parametrize(("rows", "span"), [(100, ATT), (40, R)])
def test_hidden_rows_with_routing_weights(arch, tmp_path, rows, span):
    """An expert's hidden rows for w2, two K-slices each with its own scale,
    the routing weight folded into it: (peak / 127) * weight; in blocks of
    `span` rows, so the rows past the last block keep their scales."""
    F, parts, slab = 512, 2, 128
    fq = F // parts

    @T.prim_func
    def kernel(
        hid: T.Tensor((TB, F), "float16"),
        tw: T.Tensor((TB * K,), "float32"),
        codes: T.Tensor((parts * slab, fq), "uint8"),
        sa: T.Tensor((parts * slab,), "float32"),
        at: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            T.annotate_dma_only(hid)
            rt = pk.routing_state(TB, E, 64, K)
            aq = T.alloc_global((parts * slab, fq), "uint8", scope="global.vtcm")
            sa_e = T.alloc_global((parts * slab,), "float32", scope="global.vtcm")
            column = T.alloc_shared((2 * DOWN_ROWS * F * 2,), "uint8", align=2048)
            T.annotate_layout({aq: make_hmx_activation_layout(aq)})
            T.copy(tw, rt.tw)
            T.clear(sa_e)
            for w in list(range(WORKERS)):
                bf = SimpleNamespace(
                    worker=w,
                    profile=False,
                    hid=hid,
                    aq=aq,
                    sa=sa_e,
                    down_ring=T.Tensor((2, DOWN_ROWS, F), "float16", data=column.data, scope="shared.dyn"),
                    down_codes=T.alloc_shared((DOWN_ROWS, fq), "uint8"),
                )
                quantize_down(bf, 0, rows, slab, parts, fq, WORKERS, lambda i: rt.tw[T.min(at + i, TB * K - 1)], span)
            T.copy(aq, codes)
            T.copy(sa_e, sa)

    rng = np.random.default_rng(13)
    hid = (rng.normal(0, 1, (TB, F)) * rng.choice([1e-3, 1, 30], (TB, 1))).astype(np.float16)
    hid[3] = 0
    tw = rng.random(TB * K).astype(np.float32)
    at = 77
    args = [
        torch.from_numpy(hid),
        torch.from_numpy(tw),
        torch.zeros(parts * slab, fq, dtype=torch.uint8),
        torch.zeros(parts * slab),
        _scalar(at),
    ]
    ((codes, sa, _),) = _simulate(tmp_path, arch, kernel, [args], 3)
    for part in range(parts):
        want, scale = quantize_rows(hid[:rows, part * fq : (part + 1) * fq].astype(np.float32), token_batch=True, hidden=True)
        assert np.array_equal(codes.numpy()[part * slab : part * slab + rows], want)
        weighted = scale[:, 0] * tw[at : at + rows]
        assert np.array_equal(sa.numpy()[part * slab : part * slab + rows].view(np.int32), weighted.view(np.int32))
        # The last block's rows past valid get scales too, the rows after it none.
        end = part * slab - (-rows // span) * span
        got = sa.numpy()
        assert (got[part * slab + rows : end] > 0).all() and not got[end : (part + 1) * slab].any()


def test_w2_panel_conversion(arch, tmp_path):
    """An expert's w2 panel of 896 columns, converted in line from Q4 to
    int8 as expert_down converts it, with and without the grouped
    conversion (hexagon.batch_panel_loads): the NumPy requantization's
    bytes, scales, biases and shifts either way."""
    from engine.kernels.common.w8a8 import B as Bw, prepare, weight_tile
    from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout, pack_panel

    K, rows = 896, 128

    def kernel(grouped):
        @T.prim_func
        def convert(
            W: T.Tensor((1, 1, rows, K), "int4"),
            S: T.Tensor((1, 1, 1, K // 64, rows), "float16"),
            Q: T.Tensor((2, Bw, K), "int8"),
            Scale: T.Tensor((2, Bw), "float32"),
            Bias: T.Tensor((2, Bw), "int32"),
            Shift: T.Tensor((2, Bw), "int32"),
        ):
            T.annotate_pass_configs({"tl.enable_fast_math": True})
            with T.Kernel(1):
                work = T.alloc_shared(((2 * Bw + 6) * 2048,), "uint8", align=2048)
                tile = weight_tile(work, 0, K)
                scale = T.alloc_shared((Bw,), "float32")
                bias = T.alloc_shared((Bw,), "int32")
                shift = T.alloc_shared((Bw,), "int32")
                T.annotate_layout(
                    {
                        W: make_hvx_panel_layout(W),
                        tile.raw: make_hvx_panel_layout(tile.raw),
                        tile.w: make_hvx_panel_layout(tile.w, paired=True),
                        Q: make_hvx_panel_layout(Q, paired=True),
                    }
                )
                bf = SimpleNamespace(profile=False)
                for p in list(range(2)):
                    pk.fetch_panel(bf, W, S, 0, 0, p * Bw, tile, p)
                T.dma_wait()
                for p in list(range(2)):
                    prepare(bf, tile, p, tile.w, scale, bias, shift, K, outline=False)
                    T.copy(tile.w, Q[p, :, :])
                    T.copy(scale, Scale[p, :])
                    T.copy(bias, Bias[p, :])
                    T.copy(shift, Shift[p, :])

        return convert.with_attr("hexagon.batch_panel_loads", 1) if grouped else convert

    torch.manual_seed(5)
    raw = torch.randint(-8, 8, (rows, K), dtype=torch.int8)
    scales = torch.rand(rows, K // 64).half() / 32
    scales[::64] = 0
    raw[2::64] = -8
    args = [pack_panel(raw[None], 4), scales.t()[None, None, None], torch.empty(2, 64, K, dtype=torch.uint8), torch.empty(2, 64)]
    args += [torch.empty(2, 64, dtype=torch.int32)] * 2
    results = []
    for grouped in (False, True):
        (tmp_path / str(grouped)).mkdir()
        results.append(_simulate(tmp_path / str(grouped), arch, kernel(grouped), [args], 4)[0])
    for got in results:
        q, s, bias, shift = got
        for p in range(2):
            want, scale = requantize_block(raw[p * 64 : (p + 1) * 64].numpy(), scales[p * 64 : (p + 1) * 64].numpy(), token_batch=True)
            assert torch.equal(q[p].flatten(), pack_panel(torch.from_numpy(want), 8, paired=True))
            bound = torch.from_numpy(want).int().abs().sum(1) * 128
            expected = (torch.frexp(bound.double()).exponent - 15).clamp_min(0)
            assert torch.equal(shift[p], expected)
            assert torch.equal(bias[p], ((1 << expected) >> 1) - 128 * torch.from_numpy(want).int().sum(1))
            torch.testing.assert_close(s[p], torch.from_numpy(scale) * (1 << expected), rtol=1e-6, atol=0)
    assert all(torch.equal(a, b) for a, b in zip(*results))


def test_expert_row_stores(arch, tmp_path):
    """A w2 pass's 64 columns to an expert's rows: the smallest whole span that
    covers them, the rows before untouched."""
    slab, slots = 512, 2048

    @T.prim_func
    def kernel(src: T.Tensor((slab, 64), "float32"), out: T.Tensor((slots, 128), "float32"), at: T.int32, count: T.int32):
        with T.Kernel(1):
            T.annotate_dma_only(out)
            ycol = T.alloc_shared((slab, 64), "float32")
            T.copy(src, ycol)
            pk.store_rows(ycol, out, at, 64, count, slab)
            T.dma_wait()

    src = torch.randn(slab, 64)
    cases = [
        [src, torch.full((slots, 128), 7.0), _scalar(at), _scalar(count)]
        for at, count in ((3, 1), (130, 128), (1000, 129), (9, 300), (1200, 512))
    ]
    results = _simulate(tmp_path, arch, kernel, cases, 3)
    for args, (out, _, _) in zip(cases, results):
        at, count = int(args[2]), int(args[3])
        span = next(s for s in pk._spans(slab) if s >= count)
        want = torch.full((slots, 128), 7.0)
        want[at : at + span, 64:] = src[:span]
        assert torch.equal(out, want), (at, count)


def test_combine_in_top_k_order(arch, tmp_path):
    """Each valid row of the residual plus its experts' rows, in top-k order,
    bit for bit; the rows past valid in the last pair may change."""
    slots = TB * K + 64

    @T.prim_func
    def kernel(x: T.Tensor((TB, D), "float32"), y: T.Tensor((slots, D), "float32"), pos: T.Tensor((TB, K), "int32"), valid: T.int32):
        with T.Kernel(1):
            T.annotate_dma_only(x, y)
            rt = pk.routing_state(TB, E, 64, K)
            work = T.alloc_shared((2 * pk.COMBINE * (K + 1) * D * 4,), "uint8", align=2048)
            T.copy(pos, rt.pos)
            for w in list(range(WORKERS)):
                bf = SimpleNamespace(worker=w, profile=False, work=work, x=x, expert_out=y)
                pk.combine_rows(bf, rt, valid, D, WORKERS)

    rng = np.random.default_rng(21)
    x = rng.normal(0, 1, (TB, D)).astype(np.float32)
    # Values whose sum depends on its order.
    y = (rng.normal(0, 1, (slots, D)) * rng.choice([1e-4, 1, 1e4], (slots, 1))).astype(np.float32)
    pos = rng.permutation(TB * K).reshape(TB, K).astype(np.int32)
    cases = [[torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(pos), _scalar(valid)] for valid in (TB, 77)]
    results = _simulate(tmp_path, arch, kernel, cases, 4)
    for args, (got, _, _, _) in zip(cases, results):
        valid = int(args[-1])
        want = x[:valid] + (((y[pos[:valid, 0]] + y[pos[:valid, 1]]) + y[pos[:valid, 2]]) + y[pos[:valid, 3]])
        assert np.array_equal(got.numpy()[:valid].view(np.int32), want.view(np.int32))
        assert np.array_equal(got.numpy()[-(-valid // 2) * 2 :], x[-(-valid // 2) * 2 :])
