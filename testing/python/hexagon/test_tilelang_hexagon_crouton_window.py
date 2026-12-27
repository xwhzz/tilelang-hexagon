"""Maxima of neighboring uint8 rows between Crouton layout copies."""

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.runtime.session import Session
from test_tilelang_hexagon_gemm_int import DEVICE, _lower

# columns, taps, stride, look behind, extra input rows
_CASES = (
    (32, 2, 1, 0, 1),
    (64, 2, 1, 1, 0),
    (96, 2, 2, 0, 0),
    (64, 2, 2, 1, 0),
    (32, 3, 1, 0, 0),
    (32, 3, 1, 0, 1),
    (64, 3, 1, 0, 2),
    (96, 3, 1, 1, 0),
    (64, 3, 2, 0, 1),
    (64, 3, 2, 0, 0),
    (32, 3, 2, 1, 0),
    (64, 3, 2, 1, 0),
    (96, 3, 2, 1, 0),
)


def _kernel(cols=64, taps=3, stride=2, left=1, extra=0, mode="window"):
    size = 48
    height = size * stride + extra
    start = 1 if mode == "offset" else 4
    last = 2 if mode == "tap" else 2 - left

    @T.prim_func
    def window(X: T.Tensor((128, cols), "uint8"), Y: T.Tensor((128, cols), "uint8")):
        with T.Kernel(1):
            a = T.alloc_shared((128, cols), "uint8")
            b = T.alloc_shared((128, cols), "uint8")
            src = T.alloc_shared((height, cols), "uint8")
            out = T.alloc_shared((size, cols), "uint8")
            T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hmx_activation_layout(b)})
            T.copy(X, a)
            T.copy(X, b)
            for k in T.serial(2):
                T.copy(a[:height, :], src)
                for i in T.serial(size):
                    for j in T.Parallel(cols):
                        if taps == 2:
                            out[i, j] = T.max(src[T.max(0, i * stride - left), j], src[T.min(height - 1, i * stride + 1 - left), j])
                        else:
                            out[i, j] = T.max(
                                T.max(src[T.min(height - 1, i * stride + 1 - left), j], src[T.max(0, i * stride - left), j]),
                                src[T.min(height - 1, i * stride + last), j],
                            )
                if mode == "alias":
                    T.copy(out, a[k * size + start : k * size + start + size, :])
                else:
                    T.copy(out, b[k * size + start : k * size + start + size, :])
            if mode == "alias":
                T.copy(a, Y)
            else:
                T.copy(b, Y)
            if mode == "observe":
                Y[0, 0] = out[0, 0]

    return window


@pytest.mark.parametrize("case", _CASES)
def test_window_copy_fusion(case):
    assert "tl_crouton_window_max(" in _lower(_kernel(*case)).kernel_source


@pytest.mark.parametrize("mode", ["tap", "offset", "observe", "alias"])
def test_keep_other_windows(mode):
    assert "tl_crouton_window_max(" not in _lower(_kernel(mode=mode)).kernel_source


@DEVICE
def test_crouton_window_device():
    rng = np.random.default_rng(105)
    with Session([(_kernel(*case), [1]) for case in _CASES]) as session:
        for kernel, (cols, taps, stride, left, extra) in zip(session.kernels, _CASES, strict=True):
            inp = session.buffer(128 * cols)
            out = session.buffer(128 * cols)
            increasing = np.broadcast_to(np.arange(128, dtype=np.uint8)[:, None], (128, cols)).copy()
            for x in (rng.integers(0, 256, (128, cols), dtype=np.uint8), increasing, 255 - increasing):
                height = 48 * stride + extra
                # Bytes outside the input copy must never enter a boundary maximum.
                x[height:] = 255
                expected = x.copy()
                rows = np.arange(48)[:, None] * stride + np.arange(taps) - left
                y = x[rows.clip(0, height - 1)].max(axis=1)
                expected[4:100] = np.tile(y, (2, 1))
                inp.write(x)
                session.pipeline([(kernel, 0, (inp, out))], 1)
                np.testing.assert_array_equal(np.frombuffer(out.read(), np.uint8).reshape(x.shape), expected)
            inp.free()
            out.free()
