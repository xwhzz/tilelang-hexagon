"""Fold a gather of shifted byte tiles into paired HMX multiplies."""

import numpy as np
import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout, pack_panel
from tilelang.hexagon.runtime.env import current_environment
from tilelang.hexagon.runtime.session import Session
from test_tilelang_hexagon_gemm_int import DEVICE, _lower


def _slices(mode):
    start = 128 if mode == "misaligned" else 0
    size = 192 * 64 + start

    @T.prim_func
    def product(
        X: T.Tensor((size,), "uint8"), W: T.Tensor((128, 192), "int8"), P: T.Tensor((3, 128), "int32"), Y: T.Tensor((64, 128), "uint8")
    ):
        with T.Kernel(1, num_workers=1):
            raw = T.alloc_global((size,), "uint8", scope="global.vtcm")
            a = T.alloc_shared((64, 192), "uint8")
            b = T.alloc_shared((128, 192), "int8")
            params = T.alloc_shared((3, 128), "int32")
            acc = T.alloc_shared((64, 128), "int32")
            q = T.alloc_shared((64, 128), "uint8")
            x = T.make_tensor_from_addr(T.address_of(raw[start]), (192, 64), "uint8", storage_scope="shared.dyn")
            T.annotate_layout(
                {x: make_hmx_activation_layout(x), W: make_hvx_panel_layout(W, paired=True), b: make_hvx_panel_layout(b, paired=True)}
            )
            result = T.make_tensor_from_addr(T.address_of(raw[0]), (64, 128), "uint8", storage_scope="shared.dyn")
            if mode == "alias":
                T.annotate_layout({result: make_hmx_activation_layout(result)})
            T.copy(X, raw)
            T.copy(W, b)
            T.copy(P, params)
            for i, j in T.Parallel(64, 192):
                a[i, j] = x[i + 1 + (j // 64) * 63 + (j % 2 if mode == "vary" else 0), (j + 1) % 64 if mode == "rotate" else j % 64]
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            for i, j in T.Parallel(64, 128):
                v = (T.clamp(acc[i, j] + params[0, j], 0, 1 << 26) << 4) >> T.clamp(params[1, j], 0, 18)
                z = (T.min(v, 4096) * T.clamp(params[2, j], 1024, 2047)) >> 14
                q[i, j] = T.Cast("uint8", T.min(255, z))
            if mode == "alias":
                # The first output pair overwrites rows still needed by the
                # second pair. Keep the full gather before either store.
                T.copy(q, result)
                T.copy(result, Y)
            else:
                T.copy(q, Y)
            if mode == "extra":
                Y[0, 0] = a[2, 1]

    return product


@pytest.mark.parametrize("mode", ["normal", "misaligned", "vary", "rotate", "extra", "alias"])
def test_window_lowering(mode):
    src = _lower(_slices(mode)).kernel_source
    assert "tl_hexagon_hmx_gemm_int_requant<" in src
    if mode == "alias":
        # Check the overlapping view really is the direct destination.
        assert "result" in next(line for line in src.splitlines() if "tl_hexagon_hmx_gemm_int_requant<" in line)
    shifted = current_environment().get("HEXAGON_DSP_ARCH") == "v73" and mode == "normal"
    assert (", 64, 1, 64, 127>(64, 128, 192," in src) == shifted


@DEVICE
def test_window_device():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 256, (192, 64), dtype=np.uint8)
    w = rng.integers(-7, 8, (128, 192), dtype=np.int8)
    p = np.repeat(np.array([16384, 8, 1024], "i")[:, None], 128, axis=1)
    tiles = x.reshape(3, 16, 4, 2, 32).transpose(0, 3, 1, 4, 2).copy()
    weights = pack_panel(torch.from_numpy(w), 8, paired=True).view(torch.int8)
    a = np.concatenate([x[i : i + 64] for i in (1, 64, 127)], axis=1)
    expected = np.clip((a.astype("i") @ w.T + p[0]) >> 8, 0, 255).astype("uint8")
    with Session([(_slices("normal"), [3])]) as session:
        buffers = [session.buffer(v.nbytes) for v in (tiles, weights, p, expected)]
        for buf, value in zip(buffers[:3], (tiles, weights, p), strict=True):
            buf.write(value)
        session.pipeline([(session.kernels[0], 0, tuple(buffers))], 1)
        assert buffers[3].read() == expected.tobytes()
