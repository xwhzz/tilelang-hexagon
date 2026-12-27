"""Narrowing maps can stage word loads in separate HVX registers."""

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session
from test_tilelang_hexagon_gemm_int import DEVICE, _lower


def _map(op, width=32, size=4096):
    @T.prim_func
    def narrow(X: T.Tensor((size,), "int32"), P: T.Tensor((256,), "int32"), Y: T.Tensor((size,), "uint8")):
        with T.Kernel(1):
            x = T.alloc_shared((size,), "int32")
            p = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((size,), "uint8")
            T.copy(X, x)
            T.copy(P, p)
            for i in T.Parallel(size):
                col = i // width % 2 * 128 + i % width
                if op == "shift":
                    y[i] = T.Cast("uint8", x[i] >> (p[col] & 15))
                elif op == "clip":
                    value = x[i] + p[col]
                    y[i] = T.Cast("uint8", T.min(T.max(value, 0), 255))
                elif op == "guard":
                    if p[0] > i:
                        y[i] = T.Cast("uint8", x[i] + p[col])
                else:
                    y[i] = T.Cast("uint8", x[i] + p[col])
            T.copy(y, Y)

    return narrow


@pytest.mark.parametrize("op", ["add", "shift", "clip"])
def test_separate_word_loads(op):
    src = _lower(_map(op)).kernel_source
    assert " < 4096;" not in src
    assert "int32_t32*" in src and "uint8_t128*" in src
    assert "int32_t128*" in src


@pytest.mark.parametrize("op,width,size", [("add", 16, 4096), ("add", 32, 192), ("guard", 32, 4096)])
def test_keep_narrowing_constraints(op, width, size):
    src = _lower(_map(op, width, size)).kernel_source
    assert "int32_t128*" not in src


@DEVICE
def test_narrow_map_device():
    rng = np.random.default_rng(127)
    x = rng.integers(-32768, 32768, 4096, dtype=np.int32)
    p = rng.integers(-2048, 2048, 256, dtype=np.int32)
    lanes = np.arange(x.size)
    coeff = p[lanes // 32 % 2 * 128 + lanes % 32]
    x[:512] = (lanes[:512] - 128) - coeff[:512]
    expected = [x + coeff, x >> (coeff & 15), np.clip(x + coeff, 0, 255)]
    with Session([(_map(op), [2]) for op in ("add", "shift", "clip")]) as session:
        data, params, out = (session.buffer(size) for size in (x.nbytes, p.nbytes, x.size))
        data.write(x)
        params.write(p)
        for kernel, ref in zip(session.kernels, expected, strict=True):
            session.pipeline([(kernel, 0, (data, params, out))], 1)
            np.testing.assert_array_equal(np.frombuffer(out.read(), np.uint8), ref.astype(np.uint8))
