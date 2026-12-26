"""A computed shift count must not cause Simplify to discard saturation."""

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session
from test_tilelang_hexagon_gemm_int import DEVICE, _lower


def _kernel(bounded):
    @T.prim_func
    def scale(X: T.Tensor((128,), "int32"), W: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "uint8")):
        with T.Kernel(1):
            for i in T.Parallel(128):
                count = 24 - (W[i] >> 10)
                value = T.clamp(X[i], 0, 1 << 30)
                if bounded:
                    shifted = value >> T.clamp(count, 0, 31)
                    Y[i] = T.Cast("uint8", T.min(255, shifted))
                else:
                    shifted = value >> count
                    Y[i] = T.Cast("uint8", T.min(255, shifted))

    return scale


@pytest.mark.parametrize("bounded", [True, False])
def test_computed_shift(bounded):
    source = _lower(_kernel(bounded)).kernel_source
    # With W == 24576 the shift is zero and X == 256 must give 255.
    assert "255" in source


@DEVICE
def test_computed_shift_device():
    counts = np.tile(np.arange(32, dtype=np.int32), 4)
    words = (24 - counts) * 1024
    rng = np.random.default_rng(12)
    with Session([(_kernel(bounded), [2]) for bounded in (False, True)]) as session:
        x, w, y = (session.buffer(n) for n in (512, 512, 128))
        w.write(words)
        for values in (
            np.repeat(np.array([256, 255, -1, 1 << 30], dtype=np.int32), 32),
            rng.integers(-(1 << 30), 1 << 31, size=128, dtype=np.int32),
        ):
            x.write(values)
            ref = np.minimum(255, np.clip(values, 0, 1 << 30) >> counts)
            for kernel in session.kernels:
                session.pipeline([(kernel, 0, (x, w, y))], 1)
                np.testing.assert_array_equal(np.frombuffer(y.read(), np.uint8), ref)
