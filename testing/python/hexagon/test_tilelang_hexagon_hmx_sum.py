"""A two-input byte map following an integer product."""

import numpy as np
import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout, pack_panel
from tilelang.hexagon.runtime.session import Session
from test_tilelang_hexagon_gemm_int import DEVICE, _lower


def _kernel(paired, mode="sum"):
    m, n, k = 128, 128, 64
    upper = 32768 if mode == "gain" else 32767
    rounding = 15 if mode == "round" else 16
    limit = 13 if mode == "shift" else 12

    @T.prim_func
    def product(
        X: T.Tensor((4, m, k), "uint8"),
        W: T.Tensor((4, n, k), "int8"),
        P: T.Tensor((4, 4, n), "int32"),
        S: T.Tensor((4, m, n), "uint8"),
        Y: T.Tensor((4, m, n), "uint8"),
    ):
        with T.Kernel(4, num_workers=4) as worker:
            a = T.alloc_shared((m, k), "uint8")
            b = T.alloc_shared((n, k), "int8")
            p = T.alloc_shared((4, n), "int32")
            acc = T.alloc_shared((m, n), "int32")
            q = T.alloc_shared((m, n), "uint8")
            add = T.alloc_shared((m, n), "uint8")
            residual = T.alloc_shared((m, n), "uint8", align=2048)
            dst = T.alloc_shared((m, n), "uint8", align=2048)
            T.annotate_layout(
                {
                    W: make_hvx_panel_layout(W, paired=paired),
                    b: make_hvx_panel_layout(b, paired=paired),
                    residual: make_hmx_activation_layout(residual),
                    dst: make_hmx_activation_layout(dst),
                }
            )
            T.copy(X[worker, :, :], a)
            T.copy(W[worker, :, :], b)
            T.copy(P[worker, :, :], p)
            T.copy(S[worker, :, :], residual)
            T.copy(residual, add)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            for i, j in T.Parallel(m, n):
                shifted = (acc[i, j] + p[0, j]) >> T.clamp(p[1, j], 0, limit)
                value = (shifted & 255) + (T.clamp(shifted >> 8, 0, 255) << 8) - 32768
                gain = T.clamp(p[2, j], 0, upper)
                factor = T.clamp(p[3, j], 0, 32767)
                first = (value * gain + 16384) >> 15
                second = (T.Cast("int32", add[i, (j + 1) % n if mode == "rotate" else j]) * factor + 128) >> 8
                q[i, j] = T.Cast("uint8", T.clamp((first + second + rounding) >> 5, 0, 255))
            T.copy(q, dst)
            T.copy(dst, Y[worker, :, :])
            if mode == "observe":
                Y[worker, 0, 0] = add[0, 0]

    return product


@pytest.mark.parametrize("paired", [False, True])
def test_hmx_sum(paired):
    src = _lower(_kernel(paired)).kernel_source
    assert "tl_hexagon_hmx_gemm_int_requant<" in src


@pytest.mark.parametrize("mode", ["observe", "gain", "shift", "rotate", "round"])
def test_hmx_sum_near_miss(mode):
    src = _lower(_kernel(True, mode)).kernel_source
    assert "tl_hexagon_hmx_gemm_int_requant<" not in src


def test_sum_rounding_domains():
    # Undo the 32768 bias by toggling the sign bit of the high byte.
    words = np.arange(1 << 16, dtype=np.int32)
    np.testing.assert_array_equal((words ^ 32768).astype(np.int16), words - 32768)
    # A Q15 multiply on the byte shifted left by seven must round exactly
    # like the DSL at every byte input and every allowed factor.
    factors = np.arange(1 << 15, dtype=np.int32)
    for byte in range(256):
        np.testing.assert_array_equal(((byte << 7) * factors + 16384) >> 15, (byte * factors + 128) >> 8)
    # The rounded terms each fit int16. Check every possible sum, including
    # the final rounding thresholds and saturation of the intermediate.
    total = np.arange(-32768, 65536, dtype=np.int32)
    expected = np.clip((total + 16) >> 5, 0, 255)
    actual = np.clip((total.clip(-32768, 32767) + 16) >> 5, 0, 255)
    np.testing.assert_array_equal(actual, expected)


def _inputs(paired):
    rng = np.random.default_rng(103)
    a = rng.integers(0, 256, (4, 128, 64), dtype=np.uint8)
    b = rng.integers(-128, 128, (4, 128, 64), dtype=np.int8)
    other = rng.integers(0, 256, (4, 128, 128), dtype=np.uint8)
    p = rng.integers(0, 32768, (4, 4, 128), dtype=np.int32)
    bias, shift, gain, factor = p.transpose(1, 0, 2)
    dot = a.astype(np.int32) @ b.transpose(0, 2, 1).astype(np.int32)
    shift[:] = np.arange(128) % 13
    bias[:] = (32768 << shift) - dot[:, 0, :]
    bias[0, :64] = np.iinfo(np.int32).min
    bias[1, 64:] = np.iinfo(np.int32).max
    bias[2] = np.array([-1, 0, 1, 255, 256, 65535, 65536, 65537] * 16, dtype=np.int32) * (1 << shift[2]) - dot[2, 0]
    gain[:, ::4] = 32767
    factor[:, ::4] = 32767
    gain[:, 1::4] = 0
    factor[:, 2::4] = 0
    v = (dot + bias[:, None, :]) >> shift[:, None, :]
    signed = (v & 255) + np.clip(v >> 8, 0, 255) * 256 - 32768
    x = (signed * gain[:, None, :] + 16384) >> 15
    y = (other.astype(np.int32) * factor[:, None, :] + 128) >> 8
    ref = np.clip((x + y + 16) >> 5, 0, 255).astype(np.uint8)
    weights = pack_panel(torch.from_numpy(b), 8, paired=paired).view(torch.int8)
    return (a, weights, p, other), ref


@DEVICE
def test_hmx_sum_device():
    with Session([(_kernel(paired), [4]) for paired in (False, True)]) as session:
        for kernel, paired in zip(session.kernels, (False, True), strict=True):
            values, ref = _inputs(paired)
            inputs = [session.buffer(v.nbytes) for v in values]
            for buf, v in zip(inputs, values, strict=True):
                buf.write(v)
            out = session.buffer(ref.nbytes)
            session.pipeline([(kernel, 0, (*inputs, out))], 1)
            np.testing.assert_array_equal(np.frombuffer(out.read(), np.uint8).reshape(ref.shape), ref)
