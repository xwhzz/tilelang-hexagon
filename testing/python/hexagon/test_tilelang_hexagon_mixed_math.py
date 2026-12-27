"""Half casts around vector math must preserve the order of distinct lanes."""

import os

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels

FUNCTIONS = ("exp", "exp2", "log", "log2", "sqrt", "rsqrt", "tanh", "sigmoid", "erf", "abs", "div")
LANES = 128


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_widen_before_multiply_device():
    @T.prim_func
    def scaled_exp(x: T.Tensor((128,), "float32"), y: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(128):
                y[i] = T.exp(T.Cast("float32", T.Cast("float16", x[i])) * T.float32(0.125))

    x = np.linspace(-8, 8, 128, dtype="f")
    with Session([(scaled_exp, [1])]) as s:
        a, b = s.buffer(x.nbytes), s.buffer(x.nbytes)
        a.write(x)
        s.kernels[0](a, b)
        expected = np.exp(x.astype("e").astype("f") * 0.125)
        np.testing.assert_allclose(np.frombuffer(b.read(), "f"), expected, rtol=1e-5, atol=1e-6)


def _ratio(x):
    return x / (x + 1)


def _mixed(fast, names):
    ops = [_ratio if name == "div" else getattr(T, name) for name in names]
    rows = len(ops)

    @T.prim_func
    def mixed(x: T.Tensor((rows, LANES), "float32"), h: T.Tensor((rows, LANES), "float16"), y: T.Tensor((rows, 8, LANES), "float32")):
        T.annotate_pass_configs({"tl.enable_fast_math": fast})
        with T.Kernel(1):
            for r, op in enumerate(ops):
                # A float input and output leave a half register live inside a 32-lane map.
                for i in T.Parallel(LANES):
                    y[r, 0, i] = T.Cast("float32", T.Cast("float16", x[r, i])) * T.float32(0.125)
                for i in T.Parallel(LANES):
                    z = T.Cast("float32", T.Cast("float16", x[r, i])) * T.float32(0.125)
                    y[r, 1, i] = op(z)
                for i in T.Parallel(LANES):
                    z = T.Cast("float32", T.Cast("float16", x[r, i])) * T.float32(0.125)
                    y[r, 2, i] = T.Cast("float32", T.Cast("float16", op(z)))
                for i in T.Parallel(LANES):
                    y[r, 3, i] = T.Cast("float32", T.Cast("float16", op(x[r, i] * T.float32(0.125))))
                for i in T.Parallel(LANES):
                    y[r, 4, i] = op(T.Cast("float32", h[r, i]) * T.float32(0.125))
                for i in T.Parallel(LANES):
                    y[r, 5, i] = T.Cast("float32", T.Cast("float16", op(T.Cast("float32", h[r, i]) * T.float32(0.125))))
                for i in T.Parallel(LANES):
                    y[r, 6, i] = T.Cast("float32", op(h[r, i] * T.float16(0.125)))
                for i in T.Parallel(LANES):
                    y[r, 7, i] = T.Cast("float32", op(T.Cast("float16", x[r, i]) * T.float16(0.125)))

    return mixed


def test_mixed_map_widths():
    ((_, source, _, _),) = lower_kernels([(_mixed(False, ("exp",)), [2])])
    assert "tl_hvx_exp(" in source
    assert "(float32)((half32)" in source
    assert "(float64)*(half64*)" in source


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_mixed_math_device():
    import torch

    rng = np.random.default_rng(34)
    x = rng.uniform(-10, 10, (len(FUNCTIONS), LANES)).astype("f")
    for row, name in enumerate(FUNCTIONS):
        if name in ("log", "log2", "sqrt", "rsqrt", "div"):
            x[row] = rng.uniform(1, 32, LANES)
    h = x.astype("e")
    actual = np.full((len(FUNCTIONS), 8, LANES), np.nan, "f")
    with Session([(_mixed(fast, FUNCTIONS), [2]) for fast in (False, True)]) as s:
        a, b, c = (s.buffer(t.nbytes) for t in (x, h, actual))
        a.write(x)
        b.write(h)
        for fast, kernel in zip((False, True), s.kernels, strict=True):
            c.write(actual)
            kernel(a, b, c)
            got = np.frombuffer(c.read(), "f").reshape(actual.shape)
            for i, name in enumerate(FUNCTIONS):
                op = _ratio if name == "div" else getattr(torch, name)
                scaled = torch.from_numpy(h[i]).double() * 0.125
                expected = op(scaled).numpy()
                unrounded = op(torch.from_numpy(x[i]).double() * 0.125).numpy()
                np.testing.assert_allclose(got[i, 0], scaled.numpy(), rtol=1e-6)
                for j in range(1, 8):
                    # Fast half sigmoid has an absolute error bound of 0.0012.
                    atol = 0.0012 if fast and j >= 6 and name == "sigmoid" else 0.0002 if fast else 1e-5
                    rtol = 0.001 if j in (2, 3, 5, 6, 7) else 0.0002 if fast else 1e-5
                    np.testing.assert_allclose(
                        got[i, j], unrounded if j == 3 else expected, atol=atol, rtol=rtol, err_msg=f"{name} {fast=} {j=}"
                    )
