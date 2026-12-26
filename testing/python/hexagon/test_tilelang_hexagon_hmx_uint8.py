"""Saturating integer HMX outputs with per-column fixed-point scales."""

import numpy as np
import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout, pack_panel
from tilelang.hexagon.runtime.session import Session
from test_tilelang_hexagon_gemm_int import DEVICE, _lower


def _kernel(paired=True, packed=True, mode="normal"):
    m, n, k = 128, 128, 64
    rows = m - int(mode == "partial")
    cap = 2048 if mode == "early" else 4096
    max_shift = 19 if mode == "exponent" else 18
    max_gain = 2048 if mode == "multiplier" else 2047

    @T.prim_func
    def product(
        X: T.Tensor((4, m, k), "uint8"),
        W: T.Tensor((4, n, k), "int8"),
        P: T.Tensor((4, 3, n), "int32"),
        Y: T.Tensor((4, m, n), "uint8"),
    ):
        with T.Kernel(4, num_workers=4) as worker:
            a = T.alloc_shared((m, k), "uint8")
            b = T.alloc_shared((n, k), "int8")
            bias = T.alloc_shared((n,), "int32")
            shift = T.alloc_shared((n,), "int32")
            gain = T.alloc_shared((n,), "int32")
            acc = T.alloc_shared((m, n), "int32")
            q = T.alloc_shared((m, n), "uint8")
            dst = T.alloc_shared((m, n), "uint8", align=2048)
            T.annotate_layout({W: make_hvx_panel_layout(W, paired=paired), b: make_hvx_panel_layout(b, paired=paired)})
            if packed:
                T.annotate_layout({dst: make_hmx_activation_layout(dst)})
            T.copy(X[worker, :, :], a)
            T.copy(W[worker, :, :], b)
            T.copy(P[worker, 0, :], bias)
            T.copy(P[worker, 1, :], shift)
            T.copy(P[worker, 2, :], gain)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            for i, j in T.Parallel(rows, n):
                x = T.max(0, acc[i, j] + bias[i if mode == "row" else j])
                s = T.clamp(shift[(j + 1) % n if mode == "rotated" else j], 0, max_shift)
                g = T.clamp(gain[j], 1024, max_gain)
                v = (T.min(x, 1 << 26) << 4) >> s
                z = (g * T.min(v, cap)) >> 14
                if mode == "wrap":
                    q[i, j] = T.Cast("uint8", z)
                else:
                    q[i, j] = T.Cast("uint8", T.min(z, 255))
            if packed:
                T.copy(q, dst)
                T.copy(dst, Y[worker, :, :])
            else:
                T.copy(q, Y[worker, :, :])
            if mode == "observe":
                Y[worker, 0, 0] = q[0, 1]
            if mode == "extra":
                Y[worker, 0, 0] = T.Cast("uint8", acc[0, 0])

    return product


@pytest.mark.parametrize("paired,packed", [(True, True), (False, False), (False, True), (True, False)])
def test_uint8_lowering(paired, packed):
    src = _lower(_kernel(paired, packed)).kernel_source
    call = next(line for line in src.splitlines() if "tl_hexagon_hmx_gemm_int_requant<" in line)
    assert int(call.split(">(")[1].split(", ")[4]) == (0 if packed else 128)
    assert "tl_hexagon_hmx_gemm_int<" not in src
    assert "void* acc =" not in src
    if packed:
        assert "void* q =" not in src


def test_uint8_keeps_observable_rows():
    src = _lower(_kernel(mode="observe")).kernel_source
    call = next(line for line in src.splitlines() if "tl_hexagon_hmx_gemm_int_requant<" in line)
    assert int(call.split(">(")[1].split(", ")[4]) == 128
    assert "void* q =" in src


@pytest.mark.parametrize("mode", ["rotated", "row", "early", "wrap", "exponent", "multiplier", "partial", "extra"])
def test_uint8_near_miss(mode):
    src = _lower(_kernel(mode=mode)).kernel_source
    assert "tl_hexagon_hmx_gemm_int<" in src
    assert "tl_hexagon_hmx_gemm_int_requant<" not in src


def _reference(x, s, g):
    return ((((x.astype(np.int64) << 4) >> s.clip(0, 18)) * g.clip(1024, 2047)) >> 14).clip(0, 255).astype(np.uint8)


def test_all_byte_scales():
    # For each scale test both neighbors of the first positive and first
    # saturated output. Also sample across the signed word domain.
    rng = np.random.default_rng(79)
    s, g = np.indices((19, 1024))
    g += 1024
    word = ((24 - s) << 10) + g - 1024
    assert np.unique(word).size == 19 * 1024
    values = [np.iinfo(np.int32).min, -1, 0, 1, (1 << 26) - 1, 1 << 26, (1 << 26) + 1, np.iinfo(np.int32).max]
    for level in (1, 127, 255):
        first = (((((level << 14) + g - 1) // g) << s) + 15) >> 4
        values.extend([first - 1, first, first + 1])
    values.extend(rng.integers(-(1 << 31), 1 << 31, (8, *s.shape)))
    for value in values:
        x = np.broadcast_to(value, s.shape).astype(np.int32)
        shifted = (x.clip(0, 1 << 26) << 4) >> s.astype(np.int32)
        y = (shifted.clip(0, 4096) * g.astype(np.int32)) >> 14
        np.testing.assert_array_equal(y.clip(0, 255), _reference(x, 24 - (word >> 10), 1024 + (word & 1023)))


def _inputs(paired):
    rng = np.random.default_rng(73)
    a = rng.integers(256, size=(4, 128, 64), dtype=np.uint8)
    b = rng.integers(-128, 128, size=(4, 128, 64), dtype=np.int8)
    dot = a.astype(np.int32) @ b.transpose(0, 2, 1)
    params = rng.integers(-100000, 100000, (4, 3, 128), dtype=np.int32)
    bias, shift, gain = params.transpose(1, 0, 2)
    shift[:] = np.arange(128) % 21 - 1
    gain[:] = rng.integers(1024, 2048, gain.shape)
    gain[:, ::5] = 1024
    gain[:, 1::5] = 2047
    gain[:, 2::5] = -1
    gain[:, 3::5] = 2048
    bias[0, :] = np.iinfo(np.int32).max
    bias[1, :] = np.iinfo(np.int32).min
    bias[2, :] = (1 << 26) - dot[2, 0, :]
    # With natural biases one band takes the exact branch, the next uses
    # the saturating converter. Include every shift and both endpoint gains.
    bias[3, :] = np.arange(128) - dot[3, 0, :]
    bias[3, 0] = np.iinfo(np.int32).min + 1
    bias[3, 1] = np.iinfo(np.int32).max - 1
    bias[2, 64:] = np.arange(64) * 17 - dot[2, 0, 64:]
    ref = _reference(dot + bias[:, None, :], shift[:, None, :], gain[:, None, :])
    weights = pack_panel(torch.from_numpy(b), 8, paired=paired).view(torch.int8)
    return (a, weights, params), ref


@DEVICE
def test_uint8_device():
    cases = [(True, True), (False, False), (False, True), (True, False)]
    with Session([(_kernel(*case), [3]) for case in cases]) as session:
        for kernel, (paired, packed) in zip(session.kernels, cases, strict=True):
            values, ref = _inputs(paired)
            inputs = [session.buffer(x.nbytes) for x in values]
            for buf, value in zip(inputs, values, strict=True):
                buf.write(value)
            out = session.buffer(ref.nbytes)
            session.pipeline([(kernel, 0, (*inputs, out))], 1)
            actual = np.frombuffer(out.read(), np.uint8).reshape(ref.shape)
            np.testing.assert_array_equal(actual, ref, err_msg=f"{paired=} {packed=}")
