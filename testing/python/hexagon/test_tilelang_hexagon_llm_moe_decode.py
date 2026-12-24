"""The decode's MoE macros (kernels/common/moe.py) against the NumPy device model.

The simulator tests run one program, which takes every selection slot in
turn; the simulator's DMA copies at the first wait that guarantees
completion, so a wrong wait count reads stale ring slots. Lowering at the
real shapes checks four cooperative workers and the VTCM budget.
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import lower_kernels

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/hexagon/llm"))
from engine.kernels.common.moe import Experts, combine, route  # noqa: E402
from engine.kernels.common.norm import rms_norm  # noqa: E402
from engine.kernels.common.q4 import DEPTH  # noqa: E402
from engine.kernels.common.stream import Phase, Projection, Stream, gemv_block, quantize  # noqa: E402
from engine.weights import moe as model  # noqa: E402
from engine.weights.q4_layout import BLOCK, GROUP, Q4Layout, scale_shape  # noqa: E402
from llm_test_utils import LOGIT_ERROR, SIGMOID_ERROR, logit_error, near_tie_routes  # noqa: E402

SIMULATOR = pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
EPS = 1e-5  # the FFN norm's


def _target(arch):
    return {"kind": "hexagon", "mcpu": "hexagon" + arch}


# ---------------------------------------------------------------- kernels


def _routing_kernel(rows, E, top_k, fast):
    """Route each row of logits: the sigmoid scores, experts and weights."""

    @T.prim_func
    def routing(
        logit: T.Tensor((rows, E), "float32"),
        bias: T.Tensor((1, E), "float32"),
        s_out: T.Tensor((rows, E), "float32"),
        sel_out: T.Tensor((rows, top_k), "int32"),
        wts_out: T.Tensor((rows, top_k), "float32"),
    ):
        if fast:
            T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            s = T.alloc_fragment((1, E), "float32")
            score = T.alloc_fragment((1, E), "float32")
            idx = T.alloc_fragment((1, E), "float32")
            best = T.alloc_fragment((1,), "float32")
            besti = T.alloc_fragment((1,), "float32")
            sel = T.alloc_local((top_k,), "int32")
            wts = T.alloc_local((top_k,), "float32")
            for r in T.serial(rows):
                route(lambda j, r=r: logit[r, j], lambda j: bias[0, j], s, score, idx, best, besti, sel, wts, E, top_k)
                for j in T.Parallel(E):
                    s_out[r, j] = s[0, j]
                for k in T.unroll(top_k):
                    sel_out[r, k] = sel[k]
                    wts_out[r, k] = wts[k]

    return routing


@T.macro
def _dense_rows(b, rw, rs, k, xq, sa, acc, D: int, dst, off):
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, GROUP, True)
    for j in T.Parallel(BLOCK):
        dst[0, off + b * BLOCK + j] = acc[0, j]


def _moe_kernel(D, F, E, top_k, stack, layers, nw, slices=2):
    """MoE FFNs of `layers` (indices into `stack` stacked layers), each after a
    dense phase whose last blocks prefetch the next one's across the experts,
    as an out_proj phase does the next layer's operator. Every program routes;
    program w takes selection slots [w * k / nw, (w + 1) * k / nw)."""
    n, DW, per = len(layers), D // nw, top_k // nw
    s13, s2, sd = (stack * E, 1, 2 * F, D), (stack * E, slices, D, F // slices), (1, 1, (n + 1) * D, D)

    @T.prim_func
    def moe_phase(
        x: T.Tensor((1, D), "float32"),
        g: T.Tensor((stack, D), "float32"),
        router: T.Tensor((stack, E, D), "float32"),
        bias: T.Tensor((stack, E), "float32"),
        w13: T.Tensor(s13, "int4"),
        w13_s: T.Tensor(scale_shape(s13), "float16"),
        w2: T.Tensor(s2, "int4"),
        w2_s: T.Tensor(scale_shape(s2), "float16"),
        wd: T.Tensor(sd, "int4"),
        wd_s: T.Tensor(scale_shape(sd), "float16"),
        part: T.Tensor((top_k, D), "float32"),
        dense: T.Tensor((1, (n + 1) * D), "float32"),
        hfs: T.Tensor((n, D), "float32"),
        logits: T.Tensor((n, E), "float32"),
        scores: T.Tensor((n, E), "float32"),
        routes: T.Tensor((n, 2, top_k), "float32"),
        hq: T.Tensor((n, top_k, F), "int16"),
        sh: T.Tensor((n, top_k), "float32"),
        y: T.Tensor((n, D), "float32"),
    ):
        with T.Kernel(nw, num_workers=nw if nw > 1 else None, cooperative=nw > 1) as w:
            xf = T.alloc_fragment((1, D), "float32")
            hf = T.alloc_fragment((1, D), "float32")
            sq = T.alloc_fragment((1, D), "float32")
            xq = T.alloc_fragment((1, D), "int16")
            xd = T.alloc_fragment((1, D), "int16")
            s1 = T.alloc_fragment((1,), "float32")
            sa = T.alloc_fragment((1,), "float32")
            sad = T.alloc_fragment((1,), "float32")
            amax = T.alloc_fragment((1,), "float32")
            acc = T.alloc_fragment((1, BLOCK), "float32")

            moe = Experts(w13, w13_s, w2, w2_s, router, bias, top_k)
            pd = Projection(wd, wd_s)
            st = Stream([Phase.rows(pd, 0, i * D + w * DW, DW // BLOCK) for i in range(n + 1)], DEPTH)
            experts = [[moe.stream(layer, w * per + j) for j in range(per)] for layer in layers]
            T.annotate_layout({**st.layouts(), **moe.layouts()})

            T.copy(x, xf)
            quantize(xf, xd, sad, amax, D)
            st.prologue()
            for i in list(range(n)):
                layer = layers[i]
                moe.load_router(layer, w, nw)
                st.run(i, lambda b, rw, rs, k, i=i: _dense_rows(b, rw, rs, k, xd, sad, acc, D, dense, i * D + w * DW))
                if nw > 1:
                    T.sync_grid()
                T.copy(x, xf)
                rms_norm(xf, lambda k, layer=layer: g[layer, k], hf, sq, s1, D, EPS)
                quantize(hf, xq, sa, amax, D)
                moe.route(layer, hf)
                for j in list(range(per)):
                    moe.run(experts[i][j], w * per + j, xq, sa, part)
                    for f in T.Parallel(F):
                        hq[i, w * per + j, f] = moe.hq[0, f]
                    sh[i, w * per + j] = moe.sh[0]
                if nw > 1:
                    T.sync_grid()
                combine(x, part, x, w * DW, DW, top_k)
                for j in T.Parallel(DW):
                    y[i, w * DW + j] = x[0, w * DW + j]
                if w == 0:
                    for j in T.Parallel(D):
                        hfs[i, j] = hf[0, j]
                    for e in T.Parallel(E):
                        logits[i, e] = moe.logit[0, e]
                        scores[i, e] = moe.s[0, e]
                    for k in T.unroll(top_k):
                        routes[i, 0, k] = T.Cast("float32", moe.sel[k])
                        routes[i, 1, k] = moe.wts[k]
                if nw > 1:
                    T.sync_grid()
            st.run(n, lambda b, rw, rs, k: _dense_rows(b, rw, rs, k, xd, sad, acc, D, dense, n * D + w * DW))

    return moe_phase


# ---------------------------------------------------------------- data


def _q4(rng, count, rows, cols):
    """Random 4-bit levels [count, rows, cols] and fp16 scales [count, rows, cols / GROUP]."""
    levels = rng.integers(-8, 8, (count, rows, cols)).astype(np.int8)
    scales = (rng.integers(1, 9, (count, rows, cols // GROUP)) * 2.0**-9).astype(np.float16)
    return levels, scales


def _pack(layout, levels, scales):
    """The bundle's codes and scales of `levels.shape[0]` stacked projections."""
    codes = torch.stack([layout.pack(torch.from_numpy(lv)) for lv in levels])
    blocked = torch.stack([layout.pack_scales(torch.from_numpy(sc).float()) for sc in scales])
    return codes, blocked


def _weights(levels, scales):
    return levels.astype(np.float64) * np.repeat(scales.astype(np.float64), GROUP, axis=-1)


def _rms_norm(x, g):
    x = x.astype(np.float64)
    return (x / np.sqrt((x * x).mean() + EPS) * g).astype(np.float32)


def _routing_cases(rows, calls, E, rng):
    """Random logits, then calls with ties the expert bias cannot break."""
    logits = rng.normal(0, 2.5, (calls, rows, E)).astype(np.float32)
    bias = rng.normal(0, 0.05, (calls, 1, E)).astype(np.float32)
    # Exact ties, equal logits with equal biases: three for the top places.
    bias[0, 0, [7, 19]] = bias[0, 0, 3]
    for r in range(0, rows, 4):
        logits[0, r, [3, 7, 19]] = logits[0, r].max() + 1
    bias[1] = 0
    last = logits[1]
    last[0] = 0.5  # all equal
    last[1] = -1
    last[1, [10, 20]] = 5
    last[1, [2, 3, 4]] = 1  # three tie for the last two places
    last[2] = -1
    last[2, [31, 0]] = 9  # ties at the top
    last[3] = -90  # sigmoid near zero, and saturated at one
    last[3, 5:11] = 40
    last[4] = -20  # the 1e-6 in the sum dominates the weights
    last[5] = rng.uniform(-24, -14, E)
    return logits, bias


# ---------------------------------------------------------------- host


def test_model_routes_ties_and_normalization():
    rng = np.random.default_rng(3)
    s = model.sigmoid(rng.normal(0, 2, (500, 32)).astype(np.float32))
    bias = rng.normal(0, 0.05, 32).astype(np.float32)
    sel, wts, score = model.route(s, bias, 4)
    # A plain fp64 transcription of Lfm2MoeTopKRouter, ties to the lower expert.
    for r in range(len(s)):
        want = sorted(range(32), key=lambda e: (-float(score[r, e]), e))[:4]
        assert sel[r].tolist() == want
        picked = s[r, want].astype(np.float64)
        np.testing.assert_allclose(wts[r], picked / (picked.sum() + 1e-6), rtol=3e-7)
    # Equal scores take the lower experts; 1e-6 dominates tiny sums.
    sel, wts, _ = model.route(np.full((1, 32), 1e-9, np.float32), np.zeros(32, np.float32), 4)
    assert sel.tolist() == [[0, 1, 2, 3]]
    np.testing.assert_allclose(wts, 1e-9 / (4e-9 + 1e-6), rtol=1e-6)
    # The sum runs in top-k order: s0 + s1 + s2 + s3 + 1e-6, one fp32 step each.
    s = np.array([[0.75, 2.0**-25, 1.0, 2.0**-25]], np.float32)
    _, wts, _ = model.route(s, np.zeros(4, np.float32), 4)
    total = np.float32(np.float32(np.float32(np.float32(1.0) + np.float32(0.75)) + np.float32(2.0**-25)) + np.float32(2.0**-25)) + model.EPS
    assert np.array_equal(wts[0], s[0, [2, 0, 1, 3]] / total)


def test_model_router_sums_in_device_order():
    rng = np.random.default_rng(5)
    hf = rng.normal(0, 1, 2048).astype(np.float32)
    router = rng.normal(0, 0.05, (32, 2048)).astype(np.float32)
    got = model.router_logits(hf, router)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, router.astype(np.float64) @ hf.astype(np.float64), rtol=0, atol=2e-5)
    # Lane j sums columns j, j + 32, ... in turn, then pairs of lanes add.
    lanes = np.zeros(32, np.float32)
    for c in range(0, 2048, 32):
        lanes = lanes + router[5, c : c + 32] * hf[c : c + 32]
    while len(lanes) > 1:
        lanes = lanes[0::2] + lanes[1::2]
    assert got[5] == lanes[0]
    # Rows are independent: a batch sums each as alone.
    rows = np.stack([hf, hf[::-1]])
    assert np.array_equal(model.router_logits(rows, router), np.stack([got, model.router_logits(hf[::-1], router)]))


def test_model_moe_ffn_follows_the_checkpoint_math():
    """moe_ffn against a plain fp64 MoE block (Lfm2MoeSparseMoeBlock's math):
    the same experts, and outputs within the int16 inputs' rounding."""
    rng = np.random.default_rng(9)
    D, F, E = 256, 128, 8
    levels13, scales13 = _q4(rng, E, 2 * F, D)
    levels2, scales2 = _q4(rng, E, D, F)
    w13 = [_weights(levels13[e], scales13[e]) for e in range(E)]
    w2 = [_weights(levels2[e], scales2[e]) for e in range(E)]
    x = rng.normal(0, 1, D).astype(np.float32)
    hf = rng.normal(0, 1, D).astype(np.float32)
    router = rng.normal(0, 0.1, (E, D)).astype(np.float32)
    bias = rng.normal(0, 0.05, E).astype(np.float32)
    y, sel, wts, _ = model.moe_ffn(x, hf, router, bias, lambda e: (w13[e], w2[e]), 4)
    s = 1 / (1 + np.exp(-(router.astype(np.float64) @ hf)))
    want = np.argsort(-(s + bias), kind="stable")[:4]
    assert sel.tolist() == want.tolist()
    np.testing.assert_allclose(wts, s[want] / (s[want].sum() + 1e-6), rtol=1e-6)
    out = x.astype(np.float64)
    for e in want:
        a, b = np.split(w13[e] @ hf, 2)
        out = out + s[e] / (s[want].sum() + 1e-6) * (w2[e] @ (a / (1 + np.exp(-a)) * b))
    np.testing.assert_allclose(y, out, rtol=0, atol=2e-4 * np.abs(out).max())


@pytest.mark.parametrize("arch", ["v79", "v73"])
def test_routing_stays_accurate_under_fast_math(arch):
    """The accurate HVX sigmoid and the exact division, with no libm call."""
    ((_, src, _, _),) = lower_kernels([(_routing_kernel(4, 32, 4, True), [])], target=_target(arch))
    assert "tl_hvx_sigmoid(" in src and "tl_hvx_sigmoid_fast" not in src and not re.search(r"[^_]exp\(", src)
    # fp64 operands keep the division exact: an IEEE fp32 division in the end.
    assert "tl_hvx_div_fast" not in src and "((double)" in src


@pytest.mark.parametrize("arch", ["v79", "v73"])
def test_moe_lowers_at_real_shapes(arch):
    """Four cooperative workers, one expert each, two of 22 stacked layers,
    within the 8 MiB VTCM of both targets."""
    func = _moe_kernel(2048, 1792, 32, 4, 22, [20, 21], 4)
    ((_, src, _, _),) = lower_kernels([(func, [])], target=_target(arch))
    # The arenas follow the router the workers share.
    arena, shared = map(int, re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src).groups())
    depth = int(re.search(r"tl_hexagon_dma_async_context<(\d+), \d+>", src)[1])
    print(f"\n{arch}: worker arena {arena} B after {shared} B shared, DMA queue {depth} groups")
    assert shared == 32 * 2048 * 4 and 4 * arena + shared <= 8 << 20


# ---------------------------------------------------------------- simulator


def _simulate(tmp_path, arch, func, cases, outputs):
    # The Qwen3 decode's simulator driver, imported when a test runs.
    from test_tilelang_hexagon_llm_qwen3_decode_sim import _simulate as simulate

    return simulate(tmp_path, arch, func, cases, outputs)


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("fast", [False, True], ids=["ieee", "fast_math"])
def test_routing_matches_the_model(arch, fast, tmp_path):
    rows, calls, E, top_k = 128, 10, 32, 4
    logits, bias = _routing_cases(rows, calls, E, np.random.default_rng(32))
    cases = [
        [
            torch.from_numpy(logits[c]),
            torch.from_numpy(bias[c]),
            torch.zeros(rows, E),
            torch.zeros(rows, top_k, dtype=torch.int32),
            torch.zeros(rows, top_k),
        ]
        for c in range(calls)
    ]
    out = _simulate(tmp_path, arch, _routing_kernel(rows, E, top_k, fast), cases, 3)
    s = np.stack([o[0].numpy() for o in out])
    sel = np.stack([o[1].numpy() for o in out])
    wts = np.stack([o[2].numpy() for o in out])
    want = model.sigmoid(logits)
    assert np.abs(s.astype(np.float64) - want).max() <= SIGMOID_ERROR
    # From the device's own scores, the bias, the lower expert of a tie, the
    # sum in top-k order, the 1e-6 and the exact division are the model's
    # bit for bit.
    own = [model.route(s[c], bias[c, 0], top_k) for c in range(calls)]
    assert np.array_equal(sel, np.stack([r[0] for r in own]))
    assert np.array_equal(wts.view(np.int32), np.stack([r[1] for r in own]).view(np.int32))
    # From the model's own scores, the routes differ only at near ties.
    ref = [model.route(want[c], bias[c, 0], top_k) for c in range(calls)]
    ties = near_tie_routes(sel, np.stack([r[0] for r in ref]), np.stack([r[2] for r in ref]))
    print(f"\n{arch}: {ties} of {rows * calls} routes differ from the model's, at near ties")


def check_moe_phase(arch, tmp_path, seed=11, calls=3):
    """Run 2 stacked layers of D=512, F=256, E=32, k=4 in one program, each
    call with new activations and routers, and check them against the model,
    each layer from the device's residual and normed vector. From the device's
    own sigmoid scores the routes must be the model's bit for bit, and from
    the model's own they may differ only at near ties. Returns the largest
    residual differences, the hidden codes off by one and the near ties."""
    D, F, E, top_k, stack, slices = 512, 256, 32, 4, 2, 2
    layers = [0, 1]
    rng = np.random.default_rng(seed)
    levels13, scales13 = _q4(rng, stack * E, 2 * F, D)
    levels2, scales2 = _q4(rng, stack * E, D, F)
    levelsd, scalesd = _q4(rng, 1, 3 * D, D)
    w13, w13_s = _pack(Q4Layout(stack * E, 1, 2 * F, D), levels13, scales13)
    w2, w2_s = _pack(Q4Layout(stack * E, slices, D, F // slices), levels2, scales2)
    wd, wd_s = _pack(Q4Layout(1, 1, 3 * D, D), levelsd, scalesd)
    data, cases = [], []
    for _ in range(calls):
        x = rng.normal(0, 1, (1, D)).astype(np.float32)
        g = (1 + 0.1 * rng.normal(size=(stack, D))).astype(np.float32)
        router = (0.08 * rng.normal(size=(stack, E, D))).astype(np.float32)
        bias = (0.02 * rng.normal(size=(stack, E))).astype(np.float32)
        data.append((x, g, router, bias))
        t = torch.from_numpy
        outputs = [torch.zeros(1, 3 * D), *(torch.zeros(2, n) for n in (D, E, E)), torch.zeros(2, 2, top_k)]
        outputs += [torch.zeros(2, top_k, F, dtype=torch.int16), torch.zeros(2, top_k), torch.zeros(2, D)]
        cases.append([t(x), t(g), t(router), t(bias), w13, w13_s, w2, w2_s, wd, wd_s, torch.zeros(top_k, D), *outputs])
    func = _moe_kernel(D, F, E, top_k, stack, layers, 1, slices)
    out = _simulate(tmp_path, arch, func, cases, 8)
    weights = {}

    def experts(layer):
        def get(e):
            i = layer * E + e
            if i not in weights:
                weights[i] = _weights(levels13[i], scales13[i]), _weights(levels2[i], scales2[i])
            return weights[i]

        return get

    dense_w = _weights(levelsd[0], scalesd[0])
    selections = set()
    stats = dict(forced=0.0, residual=0.0, logits=0.0, flips=0, ties=0)
    for (x, g, router, bias), (dense, hfs, logits, scores, routes, hq, sh, y) in zip(data, out):
        # The dense phases around the experts read their prefetched blocks.
        want = model.linear(dense_w, *model.quantize(x[0]))
        assert np.abs(dense[0].numpy() - want).max() <= 1e-6 * np.abs(want).max()
        residual = x[0]
        for i, layer in enumerate(layers):
            hf = hfs[i].numpy()
            np.testing.assert_allclose(hf, _rms_norm(residual, g[layer]), rtol=0, atol=2e-6 * np.abs(hf).max())
            # From here on, teacher-forced with the device's normed vector:
            # the model sums the router in the device's order, rounding each
            # step where the device's qf32 lanes round once.
            error = logit_error(logits[i].numpy(), model.router_logits(hf, router[layer]), hf, router[layer])
            assert error <= LOGIT_ERROR, error
            stats["logits"] = max(stats["logits"], error)
            s, ref_s = scores[i].numpy(), model.sigmoid(logits[i].numpy())
            assert np.abs(s.astype(np.float64) - ref_s).max() <= SIGMOID_ERROR
            sel, wts = routes[i, 0].numpy().astype(int), routes[i, 1].numpy()
            own_sel, own_wts, _ = model.route(s, bias[layer], top_k)
            assert np.array_equal(sel, own_sel) and np.array_equal(wts.view(np.int32), own_wts.view(np.int32))
            ref_sel, _, ref_score = model.route(model.sigmoid(model.router_logits(hf, router[layer])), bias[layer], top_k)
            stats["ties"] += near_tie_routes(sel, ref_sel, ref_score)
            # The model alone, routed as the device: its own weights of the
            # device's experts.
            ref_y = model.experts_ffn(residual, hf, experts(layer), sel, model.weights(ref_s, sel))
            selections.add(tuple(sel))
            got = y[i].numpy()
            stats["residual"] = max(stats["residual"], np.abs(got - ref_y).max() / np.abs(ref_y).max())
            # The hidden codes are the model's, or a step off where the
            # device's sigmoid moved h across a rounding boundary.
            xq, sa = model.quantize(hf)
            hiddens = []
            for k, e in enumerate(sel):
                codes, scale = model.hidden(experts(layer)(e)[0], xq, sa)
                dev = hq[i, k].numpy()
                assert np.abs(dev.astype(np.int32) - codes).max() <= 1 and abs(sh[i, k].item() - scale) <= 4e-6 * scale
                stats["flips"] += int((dev != codes).sum())
                hiddens.append((dev, np.float32(sh[i, k].item())))
            # With the device's routes and hidden codes, the rest is the
            # model's up to the projections' fp32 accumulation.
            want = model.experts_ffn(residual, hf, experts(layer), sel, wts, hiddens)
            stats["forced"] = max(stats["forced"], np.abs(got - want).max() / np.abs(want).max())
            residual = got
    # Different experts within a call and across calls exercise the rings.
    assert len(selections) == len(layers) * calls
    return stats


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_moe_phase_matches_the_model(arch, tmp_path):
    stats = check_moe_phase(arch, tmp_path)
    print(f"\n{arch}: " + ", ".join(f"{k} {v:.2e}" if isinstance(v, float | np.floating) else f"{k} {v}" for k, v in stats.items()))
    # With the device's hidden codes, only the projections' fp32 sums differ.
    assert stats["forced"] <= 5e-7
    # The model alone, routed as the device: the HVX sigmoid, in the SwiGLU
    # and the routing weights, is within about 1e-6 of the model's, enough
    # to move a few hidden values across an int16 rounding boundary (5 and 6
    # codes over the 24 expert runs here). One flipped code moves every w2
    # output row, up to 2.1e-6 of the residual here (v73).
    assert stats["residual"] <= 1e-5
