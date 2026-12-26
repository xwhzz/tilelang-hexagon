"""Scalar loop optimizations preserve serial dependences and guarded memory."""

import os
import re

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


def _map(op="sigmoid", n=137, depends=False):
    @T.prim_func
    def reduce_map(x: T.Tensor((n, 5), "float32"), y: T.Tensor((n,), "float32")):
        with T.Kernel(1):
            values = T.alloc_local((n,), "float32")
            high = T.alloc_local((1,), "float32")
            if depends:
                values[0] = T.float32(0)
            for i in T.serial(n):
                high[0] = x[i, 0]
                for j in T.serial(1, 5):
                    high[0] = T.max(high[0], x[i, j])
                if depends:
                    values[i] = T.sigmoid(high[0] + values[0])
                elif op == "sigmoid":
                    values[i] = T.sigmoid(high[0])
                else:
                    values[i] = T.exp(high[0])
            for i in T.serial(n):
                y[i] = values[i]

    return reduce_map


def _angles(rewrite=False, conditional=False):
    @T.prim_func
    def angles(x: T.Tensor((9,), "float32"), y: T.Tensor((8,), "float32"), stop: T.int32):
        with T.Kernel(1):
            a = T.alloc_local((1,), "float32")
            a[0] = x[0]
            for i in T.serial(8):
                if rewrite:
                    a[0] = x[i + 1]
                if conditional:
                    if i < stop:
                        y[i] = x[i + 1] * T.sin(a[0]) + T.cos(a[0])
                else:
                    y[i] = x[i + 1] * T.sin(a[0]) + T.cos(a[0])

    return angles


def _paths(vary=False):
    @T.prim_func
    def paths(x: T.Tensor((8, 6, 12, 2), "float32"), y: T.Tensor((5, 6, 12, 2), "float32"), row: T.int32, block: T.int32):
        with T.Kernel(1):
            delta = T.alloc_local((2,), "float32")
            for m in T.serial(6):
                delta[0] = T.float32(0)
                delta[1] = T.float32(0)
                for j in T.serial(12):
                    if vary:
                        delta[0] += x[row + m, m, j, 0]
                    else:
                        delta[0] += x[row, m, j, 0]
                    delta[1] += x[row, m, j, 1]
                    y[block, m, j, 0] = delta[0]
                    y[block, m, j, 1] = delta[1]

    return paths


def _source(fn):
    return lower_kernels([(fn, [1])])[0][1]


@pytest.mark.parametrize("op", ["sigmoid", "exp"])
def test_local_activation_source(op):
    src = _source(_map(op))
    assert f"tl_hvx_{op}(*(float32*)" in src, src
    assert f"tl_hvx_{op}(values[" in src, src


@pytest.mark.parametrize("n,depends", [(29, False), (137, True)])
def test_short_or_loop_carried(n, depends):
    src = _source(_map(n=n, depends=depends))
    assert "tl_hvx_sigmoid(*(float32*)" not in src


@pytest.mark.parametrize("rewrite,conditional", [(False, False), (True, False), (False, True)])
def test_invariant_trigonometry(rewrite, conditional):
    src = _source(_angles(rewrite, conditional))
    loop = src.index("for (int32_t i =")
    for op in ("cosf(", "sinf("):
        assert (src.index(op) < loop) == (not rewrite and not conditional), src


@pytest.mark.parametrize("vary", [False, True])
def test_common_bounds(vary):
    src = _source(_paths(vary))
    assert bool(re.search(r"if \([^\n]*row[^\n]*block", src)) == (not vary), src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_scalar_loops_device():
    rng = np.random.default_rng(588)
    with Session([(fn, [1]) for fn in [_map(), _map("exp"), _map(depends=True), _angles(), _paths()]]) as session:

        def run(i, x, shape, *args):
            data = np.full(shape, -31, np.float32)
            a, b = session.buffer(x.nbytes), session.buffer(data.nbytes)
            try:
                a.write(x)
                b.write(data)
                session.kernels[i](a, b, *args)
                return np.frombuffer(b.read(), np.float32).reshape(shape).copy()
            finally:
                a.free()
                b.free()

        x = rng.standard_normal((137, 5), dtype=np.float32)
        peaks = x.max(axis=1)
        sigmoid = 1 / (1 + np.exp(-peaks))
        carried = 1 / (1 + np.exp(-(peaks + sigmoid[0])))
        carried[0] = sigmoid[0]
        for i, ref in enumerate((sigmoid, np.exp(peaks), carried)):
            np.testing.assert_allclose(run(i, x, ref.shape), ref, rtol=3e-6, atol=2e-6)
        angles = rng.standard_normal(9, dtype=np.float32)
        ref = angles[1:] * np.sin(angles[0]) + np.cos(angles[0])
        np.testing.assert_allclose(run(3, angles, (8,), 8), ref, rtol=1e-6, atol=1e-6)

        paths = rng.integers(-100, 101, size=(8, 6, 12, 2)).astype(np.float32)
        for row, block in [(0, 0), (7, 4), (-1, 3), (8, 1), (5, -1), (3, 5), (-1, 5)]:
            ref = np.full((5, 6, 12, 2), -31, np.float32)
            if 0 <= block < 5:
                ref[block] = np.cumsum(paths[row], axis=1) if 0 <= row < 8 else 0
            np.testing.assert_array_equal(run(4, paths, ref.shape, row, block), ref)


def test_stores_through_escaped_or_volatile_memory_stay_scalar():
    from tvm import IRModule, ir, target, tirx, transform
    from tilelang.hexagon.transform import BatchScalarActivations

    local = tirx.decl_buffer((65,), "float32", "local", scope="local")
    i = tirx.Var("i", "int32")
    value = tirx.Call("float32", ir.Op.get("tl.hexagon_sigmoid"), [tirx.Cast("float32", i)])
    loop = tirx.For(i, 0, 65, tirx.ForKind.SERIAL, tirx.BufferStore(local, value, [i]))
    alloc = tirx.AllocBuffer(local)
    arch = target.Target({"kind": "hexagon", "mcpu": "hexagonv79"})

    def apply(body, disabled=False):
        fn = tirx.PrimFunc([], body).with_attr("target", arch)
        with transform.PassContext(config={"tirx.disable_vectorize": disabled}):
            return BatchScalarActivations()(IRModule({"main": fn}))["main"].body

    body = tirx.SeqStmt([alloc, loop])
    assert not apply(body).same_as(body)
    assert apply(body, True).same_as(body)
    volatile = tirx.SeqStmt([alloc, tirx.AttrStmt(local.data, "volatile_scope", 1, loop)])
    assert apply(volatile).same_as(volatile)
    escaped = tirx.SeqStmt([alloc, tirx.Evaluate(tirx.address_of(local[0])), loop])
    assert apply(escaped).same_as(escaped)
