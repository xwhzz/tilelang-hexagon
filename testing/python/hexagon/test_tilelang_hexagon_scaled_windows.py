"""Aligned product windows with an additional uniform multiplier."""

import os

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


def _window(delta):
    @T.prim_func
    def windows(
        x: T.Tensor((192,), "float16"),
        y: T.Tensor((256,), "float16"),
        scale: T.Tensor((1,), "float16"),
        out: T.Tensor((16, 128), "float16"),
    ):
        with T.Kernel(1):
            for i in T.serial(16):
                for j in T.Parallel(128):
                    k = i * 4 + j // 32
                    out[i, j] = x[k] * y[k + delta] * scale[0]

    return windows


@pytest.mark.parametrize("delta,windows", [(64, 0), (68, 2), (65, 1)])
def test_sources(delta, windows):
    [(_, src, *_)] = lower_kernels([(_window(delta), [3])])
    assert "tl_hvx_repeat_product" in src
    assert src.count("tl_hvx_aligned_half_window(") == windows


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device and SDK")
def test_device():
    rng = np.random.default_rng(94)
    x = rng.uniform(-16, 16, 192).astype("float16")
    y = rng.uniform(-16, 16, 256).astype("float16")
    scale = np.array([0.703125], "float16")
    k = np.arange(16)[:, None] * 4 + np.arange(128) // 32
    with Session([(_window(64), [3])]) as s:
        ref = x[k] * y[k + 64] * scale[0]
        buffers = []
        for arr in (x, y, scale, np.zeros_like(ref)):
            b = s.buffer(arr.nbytes)
            b.write(arr)
            buffers.append(b)
        s.kernels[0](*buffers)
        np.testing.assert_array_equal(np.frombuffer(buffers[-1].read(), "float16").reshape(ref.shape), ref)
        for b in buffers:
            b.free()


def test_stateful_offset():
    from tvm import arith, tirx
    from tilelang.hexagon.transform.widening_products import _scaled_repeat

    x = tirx.decl_buffer((128,), "float16")
    i = tirx.call_extern("int32", "next_index") * 4
    window = tirx.call_pure_extern("float16x64", "tl_hvx_aligned_half_window", tirx.address_of(x[i]))
    product = tirx.call_pure_extern("float16x128", "tl_hvx_repeat_product<32, 128>", window * window)
    expr = product * tirx.Broadcast(tirx.FloatImm("float16", 0.5), 128)
    assert _scaled_repeat(expr, arith.Analyzer()) is None
