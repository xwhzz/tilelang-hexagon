"""Widened FP16 products preserve zeros and NaNs through the lane shuffle."""

import os

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


def _half(width):
    @T.prim_func
    def half_product(
        x: T.Tensor((65536,), "float16"),
        y: T.Tensor((65536,), "float16"),
        acc: T.Tensor((65536,), "float32"),
        out: T.Tensor((65536,), "float32"),
    ):
        with T.Kernel(1):
            for row in T.serial(65536 // width):
                for lane in T.Parallel(width):
                    i = row * width + lane
                    out[i] = acc[i] + T.Cast("float32", x[i]) * T.Cast("float32", y[i])

    return half_product


@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("arch", ["v73", "v75", "v79", "v81"])
def test_half_source(width, arch):
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    [(_, src, *_)] = lower_kernels([(_half(width), [3])], target=target)
    assert ("tl_hvx_half_product(" in src) == (arch == "v79")


def _evaluate(session, kernel, args, reference):
    buffers = []
    for v in (*args, np.zeros_like(reference)):
        buf = session.buffer(v.nbytes)
        buf.write(np.ascontiguousarray(v))
        buffers.append(buf)
    kernel(*buffers)
    output = np.frombuffer(buffers[-1].read(), reference.dtype).copy()
    for b in buffers:
        b.free()
    return output


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device and SDK")
def test_half_device():
    x = np.arange(65536, dtype="uint16").view("float16")
    rng = np.random.default_rng(217)
    y = rng.choice(np.array([0.0, -0.0, 0.25, -1.0, 2.0, 65504.0, -65504.0, 2**-24], dtype="float16"), x.shape)
    acc = rng.standard_normal(x.shape, dtype="float32")
    acc[::3] = 0
    acc[1::3] = -0.0
    with np.errstate(invalid="ignore"):
        ref = x.astype("float32") * y.astype("float32") + acc
    with Session([(_half(w), [3]) for w in [64, 128]]) as s:
        for fn in s.kernels:
            got = _evaluate(s, fn, (x, y, acc), ref)
            np.testing.assert_array_equal(got, ref)
            zeros = ref == 0
            np.testing.assert_array_equal(np.signbit(got[zeros]), np.signbit(ref[zeros]))
