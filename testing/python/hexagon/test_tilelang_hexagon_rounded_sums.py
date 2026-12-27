"""Unsigned rounded shifts and unseeded byte products."""

import os

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


def _half(wrap):
    @T.prim_func
    def halve(raw: T.Tensor((65536,), "int16"), result: T.Tensor((65536,), "int16")):
        with T.Kernel(1):
            x = T.view(raw, dtype="uint16")
            y = T.view(result, dtype="uint16")
            for i in T.Parallel(65536):
                if wrap:
                    y[i] = (x[i] + T.uint16(1)) >> T.uint16(1)
                else:
                    y[i] = (x[i] >> T.uint16(1)) + (x[i] & T.uint16(1))

    return halve


@pytest.mark.parametrize("wrap", [False, True])
def test_rounded_source(wrap):
    [(_, src, *_)] = lower_kernels([(_half(wrap), [1])])
    assert ("tl_hvx_ceil_half(" in src) != wrap


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device and SDK")
def test_all_halfwords():
    x = np.arange(65536, dtype="uint16")
    with Session([(_half(False), [1])]) as s:
        inp = s.buffer(x.nbytes)
        inp.write(x)
        out = s.buffer(x.nbytes)
        s.kernels[0](inp, out)
        result = np.frombuffer(out.read(), dtype="uint16")
        np.testing.assert_array_equal(result, (x.astype("uint32") + 1) // 2)
        inp.free()
        out.free()
