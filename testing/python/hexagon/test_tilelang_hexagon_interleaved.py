"""Fixed interleaved loads and stores, including unaligned first and last lanes."""

import os

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


def _rotate(group, rows, dtype, alias=False):
    total = rows * group + 7

    @T.prim_func
    def rotate(x: T.Tensor((total,), dtype), y: T.Tensor((total,), dtype), bias: T.Tensor((rows,), dtype)):
        with T.Kernel(1):
            if alias:
                T.annotate_restrict_buffers(x, y)
            for i in T.serial(rows):
                y[group * i + 1] = x[group * i + 4] + bias[i]
                y[group * i + 2] = x[group * i + 3] - bias[i]
                if group >= 3:
                    y[group * i + 3] = x[group * i + 5]
                if group == 4:
                    y[group * i + 4] = x[group * i + 6]

    return rotate


def _split(group, rows, dtype):
    @T.prim_func
    def split(x: T.Tensor((rows * group,), dtype), a: T.Tensor((rows,), dtype), b: T.Tensor((rows,), dtype)):
        with T.Kernel(1):
            for i in T.unroll(rows):
                a[i] = x[i * group]
                b[i] = x[i * group + group - 1]

    return split


def _pack(group, rows, dtype):
    @T.prim_func
    def pack(x: T.Tensor((rows,), dtype), y: T.Tensor((rows,), dtype), dst: T.Tensor((rows * group + 1,), dtype)):
        with T.Kernel(1):
            for i in T.serial(rows):
                dst[group * i] = x[i]
                dst[group * i + 1] = y[i]
                if group >= 3:
                    dst[group * i + 2] = x[i]
                if group == 4:
                    dst[group * i + 3] = y[i]

    return pack


def _negative(in_place):
    @T.prim_func
    def skip(x: T.Tensor((120,), "float32"), y: T.Tensor((120,), "float32")):
        with T.Kernel(1):
            for i in T.serial(24):
                if in_place:
                    y[2 * i + 1] = y[2 * i]
                    y[2 * i] = y[2 * i + 1]
                else:
                    y[i] = x[5 * i]

    return skip


@pytest.mark.parametrize("group", [2, 3, 4])
@pytest.mark.parametrize(("dtype", "rows"), [("float32", 43), ("float16", 79)])
def test_interleaved_source(group, dtype, rows):
    kernels = [(_rotate(group, rows, dtype), [1]), (_split(group, rows, dtype), [1, 2])]
    for _, src, *_ in lower_kernels(kernels):
        assert "__builtin_shufflevector" in src and "tl_hvx_load_lanes" in src
        assert "tl_hvx_store_lanes" in src


def test_unsupported_source():
    kernels = [(_negative(False), [1]), (_negative(True), [1]), (_rotate(2, 19, "float32", True), [1])]
    for _, src, *_ in lower_kernels(kernels):
        assert "tl_hvx_store_lanes" not in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_interleaved_device():
    rng = np.random.default_rng(173)
    cases = [(g, n, d) for g in (2, 3, 4) for n, d in ((19, "float32"), (64, "float32"), (79, "float16"))]
    kernels = []
    for group, rows, dtype in cases:
        kernels.extend([(_rotate(group, rows, dtype), [1]), (_split(group, rows, dtype), [1, 2])])
    with Session(kernels) as s:
        for i, (group, rows, dtype) in enumerate(cases):
            total = rows * group
            x = rng.integers(-128, 128, size=total + 7).astype(dtype)
            bias = rng.integers(-128, 128, size=rows).astype(dtype)
            y = np.full_like(x, -999)
            expected = y.copy()
            data = x[3 : 3 + total].reshape(rows, group)
            rotated = expected[1 : 1 + total].reshape(rows, group)
            rotated[:] = data
            rotated[:, 0] = data[:, 1] + bias
            rotated[:, 1] = data[:, 0] - bias
            a, b, c = [s.buffer(v.nbytes) for v in (x, y, bias)]
            a.write(x)
            b.write(y)
            c.write(bias)
            s.kernels[2 * i](a, b, c)
            np.testing.assert_array_equal(np.frombuffer(b.read(), dtype), expected)
            s.kernels[2 * i + 1](a, b, c)
            for buf, col in ((b, 0), (c, -1)):
                np.testing.assert_array_equal(np.frombuffer(buf.read(), dtype)[:rows], x[:total].reshape(rows, group)[:, col])
            for buf in (a, b, c):
                buf.free()


@pytest.mark.parametrize(("dtype", "rows"), [("float32", 33), ("float16", 65)])
def test_pack_source(dtype, rows):
    [(_, src, *_)] = lower_kernels([(_pack(2, rows, dtype), [2])])
    assert "tl_hvx_store_lanes" in src and "__builtin_shufflevector" in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_pack_device():
    cases = [(2, 33, "float32"), (2, 65, "float16"), (3, 65, "float16"), (4, 66, "float16"), (3, 15, "float32")]
    with Session([(_pack(g, n, d), [2]) for g, n, d in cases]) as s:
        for kernel, (group, rows, dtype) in zip(s.kernels, cases, strict=True):
            x = np.arange(1, rows + 1, dtype=dtype)
            y = -x
            out = np.full(rows * group + 1, -444, dtype=dtype)
            bufs = []
            for v in (x, y, out):
                buf = s.buffer(v.nbytes)
                buf.write(v)
                bufs.append(buf)
            kernel(*bufs)
            out[:-1] = np.column_stack([x, y, x, y][:group]).ravel()
            np.testing.assert_array_equal(np.frombuffer(bufs[-1].read(), dtype), out)
            for buf in bufs:
                buf.free()


def _planes(pitch):
    @T.prim_func
    def planes(x: T.Tensor((117,), "float32"), y: T.Tensor((150,), "float32")):
        with T.Kernel(1):
            for i in T.serial(39):
                y[i] = x[3 * i]
                y[i + pitch] = x[3 * i + 1]
                y[i + 2 * pitch] = x[3 * i + 2]

    return planes


def test_split_planes():
    for pitch in (38, 39, 47):
        [(_, src, *_)] = lower_kernels([(_planes(pitch), [1])])
        assert ("tl_hvx_store_lanes" in src) == (pitch >= 39)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_planes_device():
    x = np.arange(1, 118, dtype="float32")
    expected = np.full(150, -2, dtype="float32")
    with Session([(_planes(47), [1])]) as s:
        a, b = s.buffer(x.nbytes), s.buffer(expected.nbytes)
        a.write(x)
        b.write(expected)
        s.kernels[0](a, b)
        for i in range(3):
            expected[47 * i : 47 * i + 39] = x[i::3]
        np.testing.assert_array_equal(np.frombuffer(b.read(), "float32"), expected)


def _expand(rows, copies):
    @T.prim_func
    def expand(
        x: T.Tensor((2 * rows,), "float32"),
        z: T.Tensor(((rows + copies - 1) // copies,), "float32"),
        out: T.Tensor((3 * rows + 4,), "float32"),
    ):
        with T.Kernel(1):
            for i in T.unroll(rows):
                out[3 * i + 2] = x[2 * i]
                out[3 * i + 3] = x[2 * i + 1]
                out[3 * i + 4] = z[i // copies]

    return expand


def test_repeated_field_source():
    for copies in (2, 3, 4):
        [(_, src, *_)] = lower_kernels([(_expand(15, copies), [2])])
        assert "tl_hvx_duplicate_lanes" in src and "tl_hvx_store_lanes" in src


def test_duplicated_source():
    # An earlier shuffle sequence lost both copies of the first input.
    [(_, src, *_)] = lower_kernels([(_pack(3, 15, "float32"), [2])])
    assert "tl_hvx_store_lanes" not in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_repeated_field_device():
    with Session([(_expand(15, g), [2]) for g in (2, 3, 4)]) as s:
        for g, k in zip((2, 3, 4), s.kernels, strict=True):
            x = np.arange(1, 31, dtype="float32")
            z = np.arange(1, 1 + (15 + g - 1) // g, dtype="float32") + 61
            out = np.full(49, -1, dtype="float32")
            a, b, c = [s.buffer(v.nbytes) for v in (x, z, out)]
            a.write(x)
            b.write(z)
            c.write(out)
            k(a, b, c)
            out[2:-2] = np.column_stack([x.reshape(15, 2), np.repeat(z, g)[:15]]).ravel()
            np.testing.assert_array_equal(np.frombuffer(c.read(), "float32"), out)
            for buf in (a, b, c):
                buf.free()


def _swap(group, rows, dtype, broadcast):
    @T.prim_func
    def swap(x: T.Tensor((4 * rows + 6,), dtype), y: T.Tensor((4 * rows + 6,), dtype), z: T.Tensor((rows,), dtype)):
        with T.Kernel(1):
            for i in T.serial(rows):
                y[group * i + 1] = x[group * i + 3]
                if broadcast:
                    y[group * i + 2] = z[0]
                else:
                    y[group * i + 2] = x[group * i + 2]
                y[group * i + 3] = x[group * i + 4]
                if group == 4:
                    y[group * i + 4] = x[group * i + 5]

    return swap


def test_swap_source():
    [(_, src, *_)] = lower_kernels([(_swap(3, 33, "float32", False), [1])])
    assert "tl_hvx_keep_lanes" in src and "tl_hvx_store_lanes" in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_swap_device():
    # When two shuffles were composed the compiler lost one or two
    # lanes past row 32 (FP32) or row 64 (FP16).
    cases = [
        (3, 33, "float32", False),
        (3, 41, "float32", False),
        (3, 41, "float32", True),
        (4, 73, "float16", False),
        (4, 73, "float16", True),
    ]
    with Session([(_swap(*case), [1]) for case in cases]) as session:
        for kernel, (group, rows, dtype, broadcast) in zip(session.kernels, cases, strict=True):
            x = np.arange(1, 4 * rows + 7, dtype=dtype)
            y = np.full_like(x, -34)
            z = np.full(rows, -11, dtype=dtype)
            bufs = []
            for v in (x, y, z):
                b = session.buffer(v.nbytes)
                b.write(v)
                bufs.append(b)
            kernel(*bufs)
            dst = y[1 : group * rows + 1].reshape(rows, group)
            dst[:] = x[2 : group * rows + 2].reshape(rows, group)
            dst[:, :2] = dst[:, [1, 0]]
            if broadcast:
                dst[:, 1] = z[0]
            np.testing.assert_array_equal(np.frombuffer(bufs[1].read(), dtype), y)
            for b in bufs:
                b.free()


def _words(group, dtype, arithmetic=False):
    rows = 45

    @T.prim_func
    def pack_words(src: T.Tensor((4, rows), "int32"), raw: T.Tensor((group * rows + 2,), "int32")):
        with T.Kernel(1):
            planes = T.view(src, dtype=dtype)
            dst = T.view(raw, dtype=dtype)
            for i in T.serial(rows):
                base = T.Cast("int64", i) * T.int64(group) + T.int64(1)
                if arithmetic:
                    dst[base] = planes[0, i] + planes[1, i]
                else:
                    dst[base] = planes[0, i]
                dst[base + 1] = planes[1, i]
                if group >= 3:
                    dst[base + 2] = planes[2, i]
                if group == 4:
                    dst[base + 3] = planes[3, i]

    return pack_words


@pytest.mark.parametrize("group,dtype", [(2, "uint32"), (3, "int32"), (4, "int32")])
def test_pack_word_source(group, dtype):
    [(_, src, *_)] = lower_kernels([(_words(group, dtype), [1])])
    assert "__builtin_shufflevector" in src and "tl_hvx_store_lanes" in src


def test_arithmetic_words_stay_scalar():
    [(_, src, *_)] = lower_kernels([(_words(2, "int32", arithmetic=True), [1])])
    assert "__builtin_shufflevector" not in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device and SDK")
def test_pack_word_device():
    cases = [(g, d) for g in (2, 3, 4) for d in ("int32", "uint32")]
    rng = np.random.default_rng(345)
    src = rng.integers(0, 2**32, (4, 45), dtype=np.uint32)
    src[:, :4] = [0x7F800001, 0x80000000, 0xFFFFFFFF, 1]
    with Session([(_words(g, d), [1]) for g, d in cases]) as s:
        inp = s.buffer(src.nbytes)
        inp.write(src)
        for fn, (g, _) in zip(s.kernels, cases, strict=True):
            expected = np.full(45 * g + 2, 0xAABBCCDD, dtype=np.uint32)
            out = s.buffer(expected.nbytes)
            out.write(expected)
            fn(inp, out)
            expected[1:-1] = src[:g].T.ravel()
            np.testing.assert_array_equal(np.frombuffer(out.read(), "uint32"), expected)
            out.free()
