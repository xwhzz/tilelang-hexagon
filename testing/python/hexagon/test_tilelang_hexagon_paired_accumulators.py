"""Private sums of widening products can keep the native word order."""

import os

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


def _accumulate(width, copy=False, tail=False, seed=False):
    @T.prim_func
    def kernel(
        x: T.Tensor((5, width), "float16"),
        y: T.Tensor((5, width), "float16"),
        out: T.Tensor((width,), "float32"),
    ):
        with T.Kernel(1):
            sums = T.alloc_shared((width,), "float32")
            saved = T.alloc_shared((width,), "float32")
            for j in T.Parallel(width):
                if seed:
                    sums[j] = out[j]
                else:
                    sums[j] = T.float32(0)
            for i in T.serial(5):
                for j in T.Parallel(width):
                    sums[j] += T.Cast("float32", x[i, j]) * T.Cast("float32", y[i, j])
                if copy:  # noqa: SIM102 - compile-time selection of the copy loop
                    if i == 2:
                        for j in T.Parallel(width):
                            saved[j] = sums[j]
                        for j in T.Parallel(width):
                            sums[j] = saved[j]
            if tail:
                sums[0] = T.float32(5)
            for j in T.Parallel(width):
                out[j] = sums[j]

    return kernel


@pytest.mark.parametrize("arch", ["v73", "v75", "v79", "v81"])
@pytest.mark.parametrize("copy", [False, True])
def test_paired_source(arch, copy):
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    [(_, src, *_)] = lower_kernels([(_accumulate(128, copy), [2])], target=target)
    assert ("tl_hvx_half_madd<true>" in src) == (arch in ("v73", "v75"))
    assert ("tl_hvx_half_product<true>" in src) == (arch == "v79")
    assert ("tl_hvx_unpair" in src) == (arch != "v81")


def test_partial_write():
    [(_, src, *_)] = lower_kernels([(_accumulate(128, tail=True), [2])])
    assert "tl_hvx_unpair" not in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device and SDK")
def test_paired_device():
    cases = [(64, False), (128, True), (256, True)]
    rng = np.random.default_rng(21)
    with Session(
        [(_accumulate(width, copy, seed=width == 256).with_attr("global_symbol", f"paired_{width}"), [2]) for width, copy in cases]
    ) as s:
        for fn, (width, _) in zip(s.kernels, cases, strict=True):
            x = rng.integers(-180, 180, (5, width)).astype("float16") / np.float16(8)
            y = rng.integers(-180, 180, (5, width)).astype("float16") / np.float16(4)
            ref = (x.astype("float32") * y.astype("float32")).sum(axis=0)
            seed = np.arange(width, dtype="float32") if width == 256 else np.zeros_like(ref)
            ref += seed
            buffers = []
            for arr in (x, y, seed):
                b = s.buffer(arr.nbytes)
                b.write(arr)
                buffers.append(b)
            fn(*buffers)
            np.testing.assert_array_equal(np.frombuffer(buffers[-1].read(), "float32"), ref)
            for b in buffers:
                b.free()


def test_pair_boundaries():
    from tvm import tirx
    from tilelang.hexagon.transform.paired_accumulators import keep_accumulator_pairs

    buf = tirx.decl_buffer((128,), "float32", scope="local")
    seed = tirx.decl_buffer((128,), "float32")
    x = tirx.decl_buffer((128,), "float16")
    lanes = tirx.Ramp(64, 1, 64)
    product = tirx.call_pure_extern("float32x64", "tl_hvx_half_product", x[lanes], x[lanes])
    update = tirx.BufferStore(buf, buf[lanes] + product, [lanes])
    init = tirx.BufferStore(buf, seed[lanes], [lanes])
    result = tirx.BufferStore(seed, buf[lanes], [lanes])
    ops = [tirx.AllocBuffer(buf), init, update, result]
    matched = str(keep_accumulator_pairs(tirx.SeqStmt(ops)))
    assert "tl_hvx_pair_order<true>" in matched
    assert "tl_hvx_half_product<true>" in matched
    assert "tl_hvx_pair_order<false>" in matched
    for bad in (
        tirx.Evaluate(tirx.address_of(buf[0])),
        tirx.Evaluate(buf[1]),
        tirx.Evaluate(buf[tirx.Ramp(tirx.call_extern("int32", "next_index") * 32, 1, 32)]),
        tirx.Evaluate(buf[tirx.Ramp(0, 2, 64)]),
        tirx.Evaluate(buf[tirx.Ramp(32, 1, 64)]),
        tirx.AttrStmt(buf.data, "volatile_scope", 1, result),
    ):
        original = tirx.SeqStmt([*ops, bad])
        assert keep_accumulator_pairs(original).same_as(original)
