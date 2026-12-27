"""Zero-padded rows packed from global memory into fp16 activation tiles."""

import re

import numpy as np
import pytest

from tilelang.hexagon import language as T
from test_tilelang_hexagon_crouton import DEVICE, KINDS
from test_tilelang_hexagon_crouton_regions import _source


def _kernel(case="plain"):
    kind = "activation_t" if case == "transposed" else "activation"
    fill = 1.0 if case == "one" else -0.0 if case == "negative_zero" else 0.0

    @T.prim_func
    def kernel(X: T.Tensor((97, 128), "float32"), Y: T.Tensor((64, 192), "float16"), offset: T.int32):
        with T.Kernel(1):
            base = T.max(offset, 0)
            tiles = T.alloc_shared((64, 192), "float16")
            values = T.alloc_shared((64, 128), "float32")
            T.annotate_layout({tiles: KINDS[kind](tiles)})
            T.copy(Y, tiles)
            if case != "guarded" or base < 97:
                for i, j in T.Parallel(64, 128):
                    col = 127 - j if case == "reversed" else j
                    values[i, j] = T.if_then_else(base + i < 97, X[base + i, col], T.float32(fill))
                T.copy(values, tiles[:, 32:160])
            T.copy(tiles, Y)
            if case == "live":
                Y[0, 0] = T.cast(values[0, 0], "float16")

    return kernel


def _blocks(carry):
    # Four-row guard groups after simplification. An unpack may safely
    # reuse the stage. Reading a previous iteration's stage may not.
    @T.prim_func
    def kernel(X: T.Tensor((100, 128), "float32"), Y: T.Tensor((128, 128), "float32")):
        with T.Kernel(1):
            tiles = T.alloc_shared((64, 128), "float16")
            values = T.alloc_shared((64, 128), "float32")
            T.annotate_layout({tiles: KINDS["activation"](tiles)})
            for b in T.serial(2):
                if carry and b > 0:
                    Y[b - 1, 0] = values[0, 0]
                for i, j in T.Parallel(64, 128):
                    values[i, j] = T.if_then_else(64 * b + i < 100, X[64 * b + i, j], T.float32(0))
                T.copy(values, tiles)
                if carry:
                    T.copy(tiles, Y[b * 64 : b * 64 + 64, :])
                else:
                    T.copy(tiles, values)
                    T.copy(values, Y[b * 64 : b * 64 + 64, :])

    return kernel


def _direct(src):
    return re.search(r"tl_crouton_copy<true, false>\([^;]*\bX\[", src) is not None


@pytest.mark.parametrize("case", ["plain", "guarded"])
def test_packs_global_rows(case):
    assert _direct(_source(_kernel(case)))
    assert not _direct(_source(_kernel(case), "v79"))


@pytest.mark.parametrize("case", ["live", "one", "negative_zero", "reversed", "transposed"])
def test_retains_staging(case):
    assert not _direct(_source(_kernel(case)))


@pytest.mark.parametrize("carry", [True, False])
def test_staging_buffer_across_iterations(carry):
    assert _direct(_source(_blocks(carry))) != carry


@DEVICE
def test_prefix_and_tail():
    from tilelang.hexagon.runtime.env import current_environment
    from tilelang.hexagon.runtime.session import Session

    x = np.random.default_rng(501).uniform(-2, 2, (97, 128)).astype(np.float32)
    x[:, :8] = [-0.0, 0.0, 65504.0, -65504.0, 2.0**-24, 2.0**-14, 1 + 2.0**-11, 1 + 3 * 2.0**-11]
    guard = bytes([0xA5]) * 128
    with Session([(_kernel(), [])], target="hexagon") as session:
        source = session.buffer(x.nbytes + len(guard))
        source.write(x.tobytes() + guard)
        seed = np.full((64, 192), -3.0, dtype=np.float16)
        result = session.buffer(seed.nbytes + len(guard))
        for base in (0, 33, 34, 64, 65, 66, 95, 96, 97):
            expected = seed.copy()
            expected[:, 32:160] = 0
            expected[: 97 - base, 32:160] = x[base : base + 64]
            # v79's existing Qfloat pack adds +0 before conversion.
            if current_environment().get("HEXAGON_DSP_ARCH") == "v79":
                expected[: 97 - base, 32] = 0
            result.write(seed.tobytes() + guard)
            session.kernels[0](source, result, base)
            assert result.read() == expected.tobytes() + guard, base
        assert source.read() == x.tobytes() + guard
