"""Folding column broadcasts into full Crouton tile moves."""

import numpy as np
import pytest
from tilelang.hexagon import language as T
from test_tilelang_hexagon_crouton import DEVICE, KINDS
from test_tilelang_hexagon_crouton_regions import _source


def _kernel(rows, cols, kind, case="plain"):
    src_kind = "weight" if kind == "activation_t" else "activation"
    offset = 16 if case == "partial" else 32

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, cols + 64), "float16"),
        B: T.Tensor((cols + 64,), "float32"),
        Y: T.Tensor((rows, cols + 64), "float16"),
        Save: T.Tensor((rows, cols), "float32"),
    ):
        with T.Kernel(1):
            x = T.alloc_shared((rows, cols + 64), "float16")
            dst = T.alloc_shared((rows, cols + 64), "float16")
            temp = T.alloc_shared((rows, cols), "float32")
            T.annotate_layout({x: KINDS[src_kind](x), dst: KINDS[kind](dst)})
            T.copy(X, x)
            T.copy(Y, dst)
            T.copy(x[:, offset : offset + cols], temp)
            for i, j in T.Parallel(rows, cols):
                k = i if case == "row" else j
                temp[i, j] = temp[i, j] + B[k + 32]
            if case == "overlap" or case == "inplace":
                pos = 0 if case == "overlap" else offset
                T.copy(temp, x[:, pos : pos + cols])
                T.copy(x, Y)
            else:
                T.copy(temp, dst[:, 32 : 32 + cols])
                T.copy(dst, Y)
            if case == "observed":
                T.copy(temp, Save)

    return kernel


CASES = [(32, 96, "activation"), (64, 32, "activation_t"), (64, 96, "weight"), (128, 64, "weight_t")]


@pytest.mark.parametrize("rows,cols,kind", CASES)
def test_full_tiles(rows, cols, kind):
    fn = _kernel(rows, cols, kind)
    assert "tl_crouton_bias_tiles<" in _source(fn, "v73")
    assert "tl_crouton_bias_tiles<" not in _source(fn, "v79")


@pytest.mark.parametrize("case", ["partial", "row", "overlap", "observed"])
def test_keep_unfused(case):
    assert "tl_crouton_bias_tiles<" not in _source(_kernel(64, 96, "activation", case))


def test_transpose_needs_a_pair_of_tiles():
    assert "tl_crouton_bias_tiles<" not in _source(_kernel(32, 96, "weight_t"))


def test_exact_inplace():
    assert "tl_crouton_bias_tiles<" in _source(_kernel(64, 96, "activation", "inplace"))


@DEVICE
def test_bitwise_bias():
    from tilelang.hexagon.runtime.session import Session

    # Saving the intermediate forces the original unpack / add / pack.
    cases = CASES + [(64, 96, "activation")]
    jobs = [
        (_kernel(r, c, k, case), [])
        for i, (r, c, k) in enumerate(cases)
        for case in ("observed", "inplace" if i == len(cases) - 1 else "plain")
    ]
    rng = np.random.default_rng(174)
    guard = bytes([0xA5]) * 128
    with Session(jobs, target="hexagon") as s:
        for i, (r, c, _) in enumerate(cases):
            x = rng.standard_normal((r, c + 64)).astype("float16")
            b = rng.uniform(-1, 1, c + 64).astype("float32")
            x[:, 32:40] = [0.0, -0.0, 1.0, 1.0, 65504.0, -65504.0, 2**-24, 2**-14]
            b[32:40] = [0.0, -0.0, 2**-11, 3 * 2**-11, -1.0, 1.0, -(2**-24), 2**-25]
            values = [x.tobytes(), b.tobytes(), np.full_like(x, -4.0).tobytes(), bytes(4 * r * c)]
            buffers = [s.buffer(len(raw) + 128) for raw in values]
            results = []
            for j in range(2):
                for buf, raw in zip(buffers, values):
                    buf.write(raw + guard)
                s.kernels[2 * i + j](*buffers)
                results.append(buffers[2].read())
                for buf, raw in zip(buffers[:2], values[:2]):
                    assert buf.read() == raw + guard
            a, w = (np.frombuffer(v[:-128], "float16").reshape(x.shape) for v in results)
            assert all(v[-128:] == guard for v in results)
            assert a[:, 32:-32].tobytes() == w[:, 32:-32].tobytes()
            untouched = x if i == len(cases) - 1 else np.full_like(x, -4.0)
            assert np.array_equal(w[:, :32], untouched[:, :32])
            assert np.array_equal(w[:, -32:], untouched[:, -32:])
            assert np.allclose(w[:, 32:-32], x[:, 32:-32].astype("f") + b[32:-32], rtol=0.001, atol=1e-6)
            for buf in buffers:
                buf.free()
