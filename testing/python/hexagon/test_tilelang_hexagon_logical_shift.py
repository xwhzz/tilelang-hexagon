"""Unsigned HVX shifts must keep the lane width and zero-fill the high bits."""

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session
from test_tilelang_hexagon_dequant_sim import DEVICE
from test_tilelang_hexagon_vectorize import _source


def _shifts(bits, n):
    storage = f"int{bits}"
    dtype = f"uint{bits}"

    @T.prim_func
    def shifts(A: T.Tensor((n,), storage), B: T.Tensor((n,), storage), C: T.Tensor((bits + 2, n), storage)):
        with T.Kernel(1):
            x = T.view(A, dtype=dtype)
            counts = T.view(B, dtype=dtype)
            out = T.view(C, dtype=dtype)
            for i in T.Parallel(n):
                # A signed average gives the wrong answer as soon as the sum has its high bit set.
                out[0, i] = (x[i] + T.Cast(dtype, 1)) >> T.Cast(dtype, 1)
            for i in T.Parallel(n):
                out[1, i] = x[i] >> counts[i]
            for shift in T.serial(bits):
                for i in T.Parallel(n):
                    out[shift + 2, i] = x[i] >> T.Cast(dtype, shift)

    return shifts


@pytest.mark.parametrize("bits", [8, 16, 32, 64])
def test_unsigned_vector_shift(bits):
    src = _source(_shifts(bits, 512))
    assert f"uint{bits}_t{1024 // bits}" in src and " >> " in src


@DEVICE
def test_unsigned_vector_shift_device():
    widths = (8, 16, 32, 64)
    n = 512
    with Session([(_shifts(bits, n), [2]) for bits in widths]) as session:
        for bits, kernel in zip(widths, session.kernels, strict=True):
            dtype = np.dtype(f"uint{bits}")
            high = 1 << (bits - 1)
            boundary = [0, 1, 2, high - 2, high - 1, high, high + 1, 2 * high - 1]
            x = np.repeat(np.array(boundary, dtype=dtype), n // len(boundary))
            counts = (np.arange(n) % bits).astype(dtype)
            a, b = session.buffer(x.nbytes), session.buffer(x.nbytes)
            out = session.buffer((bits + 2) * x.nbytes)
            a.write(x)
            b.write(counts)
            kernel(a, b, out)
            actual = np.frombuffer(out.read(), dtype).reshape(-1, n)
            for buf in (a, b, out):
                buf.free()
            np.testing.assert_array_equal(actual[0], (x + 1) >> 1)
            np.testing.assert_array_equal(actual[1], x >> counts)
            np.testing.assert_array_equal(actual[2:], x[None, :] >> np.arange(bits, dtype=dtype)[:, None])
