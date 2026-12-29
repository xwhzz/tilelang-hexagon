"""Widening vector multiplies with byte broadcasts and FP16 pairs."""

import os

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


def _products(d, k, result, seed=True, length=128):
    adapter = "int16" if result == "uint16" else result

    @T.prim_func
    def products(
        x: T.Tensor((4, length), d), coeff: T.Tensor((4,), k), raw_acc: T.Tensor((length,), adapter), raw_out: T.Tensor((length,), adapter)
    ):
        with T.Kernel(1):
            acc = T.view(raw_acc, dtype=result)
            out = T.view(raw_out, dtype=result)
            for j in T.Parallel(length):
                a = T.Cast(result, x[0, j]) * T.Cast(result, coeff[0])
                b = T.Cast(result, x[1, j]) * T.Cast(result, coeff[1])
                c = T.Cast(result, x[2, j]) * T.Cast(result, coeff[2])
                z = T.Cast(result, x[3, j]) * T.Cast(result, coeff[3])
                if seed:
                    out[j] = acc[j] + a + b + c + z
                else:
                    out[j] = a + b + c + z

    return products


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


_CASES = [
    ("uint8", "uint8", "uint16", False),
    ("uint8", "uint8", "uint16", True),
    ("uint8", "int8", "int16", True),
    ("int8", "uint8", "int16", True),
    ("int8", "int8", "int16", True),
    ("uint8", "uint8", "uint32", True),
    ("uint8", "int8", "int32", True),
    ("int8", "uint8", "int32", True),
    ("int8", "int8", "int32", False),
]


@pytest.mark.parametrize("case", _CASES)
def test_byte_source(case):
    [(_, src, *_)] = lower_kernels([(_products(*case), [3])])
    paired = case == ("uint8", "uint8", "uint16", False)
    assert ("tl_hvx_four_byte_sum(" in src) == paired
    assert ("tl_hvx_byte_sum(" in src) != paired


def test_wide_factor_fallback():
    for params in [("uint8", "uint16", "uint16"), ("int8", "int32", "int32"), ("uint8", "uint8", "uint16", True, 16)]:
        [(_, src, *_)] = lower_kernels([(_products(*params), [3])])
        assert "tl_hvx_byte_sum(" not in src
        assert "tl_hvx_four_byte_sum(" not in src


@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("arch", ["v73", "v75", "v79", "v81"])
def test_half_source(width, arch):
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    [(_, src, *_)] = lower_kernels([(_half(width), [3])], target=target)
    assert ("tl_hvx_half_madd(" in src) == (arch in ("v73", "v75"))
    assert ("tl_hvx_half_product(" in src) == (arch == "v79")


def _bounded(low, high):
    @T.prim_func
    def bounded(x: T.Tensor((4, 129), "uint8"), word: T.Tensor((1,), "int32"), out: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            for j in T.Parallel(128):
                a = T.Cast("int32", x[0, j + 1]) * low
                b = high * T.Cast("int32", x[1, j + 1])
                c = T.Cast("int32", x[2, j + 1]) * (word[0] & 255)
                d = T.Cast("int32", x[3, j + 1]) * ((word[0] >> 8) & 255)
                out[j] = a + b + c + d

    return bounded


def test_coefficient_limits():
    for low, high, match in [(-128, 255, True), (-129, 256, False)]:
        [(_, src, *_)] = lower_kernels([(_bounded(low, high), [2])])
        assert ("tl_hvx_byte_sum(" in src) == match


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
def test_byte_device():
    rng = np.random.default_rng(512)
    cases = [(_products(*case), [3]) for case in _CASES]
    with Session(cases + [(_bounded(-128, 255), [2])]) as s:
        for fn, (d, k, t, seed) in zip(s.kernels[:-1], _CASES, strict=True):
            for trial in range(4):
                x = rng.integers(0, 256, size=(4, 128), dtype=np.uint8).view(d)
                x[:, 0] = np.iinfo(d).max
                x[:, 1] = np.iinfo(d).min
                x[:, 2] = 1
                low, high = np.iinfo(k).min, np.iinfo(k).max
                coeff = np.array([[high] * 4, [low] * 4, [0, 1, high, low], [low + 1, high - 1, 3, 4]][trial], k)
                acc = np.arange(128, dtype=t)
                acc[0] = np.iinfo(t).max
                acc[1] = np.iinfo(t).min
                expected = (x.astype("int64") * coeff.astype("int64")[:, None]).sum(axis=0)
                if seed:
                    expected += acc.astype("int64")
                ref = expected.astype(t)
                actual = _evaluate(s, fn, (x, coeff, acc), ref)
                np.testing.assert_array_equal(actual, ref)

        unaligned = rng.integers(0, 256, size=(4, 129), dtype=np.uint8)
        word = np.array([-12345], np.int32)
        weights = np.array([-128, 255, int(word[0]) & 255, (int(word[0]) >> 8) & 255], np.int32)
        ref = weights @ unaligned[:, 1:].astype("int32")
        np.testing.assert_array_equal(_evaluate(s, s.kernels[-1], (unaligned, word), ref), ref)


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


def test_guarded_transform():
    import tvm
    from tvm import tirx
    from tilelang.hexagon.transform import WideningProducts

    x = tirx.decl_buffer((256,), "uint8")
    out = tirx.decl_buffer((128,), "int32")
    lanes = tirx.Ramp(0, 1, 128)
    value = tirx.Cast("int32x128", x[lanes]) * tirx.Broadcast(tirx.IntImm("int32", 19), 128) + out[lanes]
    store = tirx.BufferStore(out, value, [lanes])
    body = tirx.SeqStmt([tirx.AllocBuffer(x), tirx.AllocBuffer(out), store])
    target = tvm.target.Target({"kind": "hexagon", "mcpu": "hexagonv79"})

    def apply(stmt, disabled=False):
        fn = tirx.PrimFunc([], stmt).with_attr("target", target)
        with tvm.transform.PassContext(config={"tirx.disable_vectorize": disabled}):
            return WideningProducts()(tvm.IRModule({"main": fn}))["main"].body

    assert "tl_hvx_byte_sum" in str(apply(body))
    assert apply(body, True).same_as(body)
    scope = tirx.AttrStmt(x.data, "volatile_scope", 1, body)
    assert apply(scope).same_as(scope)


def _repeat(n, k, m, a=63, b=127):
    @T.prim_func
    def repeat(x: T.Tensor((192,), "float16"), y: T.Tensor((192,), "float16"), out: T.Tensor((n,), "float16")):
        with T.Kernel(1):
            for i in T.Parallel(n):
                out[i] = x[a + i // k] * y[b + i // m]

    return repeat


@pytest.mark.parametrize("n,k,m,fold", [(64, 8, 8, True), (128, 32, 32, True), (128, 8, 16, False), (128, 4, 4, False)])
def test_equal_repeats(n, k, m, fold):
    [(_, src, *_)] = lower_kernels([(_repeat(n, k, m), [2])])
    assert ("tl_hvx_repeat_product<" in src) == fold
    assert "tl_hvx_aligned_half_window(" not in src


@pytest.mark.parametrize("b,aligned", [(127, 1), (124, 2)])
def test_aligned_repeats(b, aligned):
    [(_, src, *_)] = lower_kernels([(_repeat(128, 32, 32, 60, b), [2])])
    assert src.count("tl_hvx_aligned_half_window(") == aligned
    assert src.count("tl_hvx_load_lanes<64>") == 2 - aligned


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device and SDK")
def test_repeats_device():
    rng = np.random.default_rng(340)
    x, y = rng.standard_normal((2, 192)).astype(np.float16)
    cases = [(n, k, 63, 127) for n in (64, 128) for k in (8, 16, 32, 64) if k < n]
    cases += [(128, 32, 60, 127), (128, 32, 60, 124), (64, 8, 56, 184)]
    with Session([(_repeat(n, k, k, a, b), [2]) for n, k, a, b in cases]) as s:
        for fn, (n, k, a, b) in zip(s.kernels, cases, strict=True):
            offsets = np.arange(n) // k
            expected = x[a + offsets] * y[b + offsets]
            np.testing.assert_array_equal(_evaluate(s, fn, (x, y), expected), expected)
