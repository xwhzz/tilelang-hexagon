"""An in-place map with live fp16 output followed by a Crouton row sum."""

import os

import pytest

import tilelang
from tilelang import tvm
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_output_layout


def _kernel(cols, op, rows=64):
    @T.prim_func
    def run(
        X: T.Tensor((rows, cols), "float16"),
        Scale: T.Tensor((rows,), "float16"),
        Y: T.Tensor((rows, cols), "float16"),
        Out: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(1):
            x = T.alloc_shared((rows, cols), "float16")
            factor = T.alloc_shared((rows,), "float16")
            sums = T.alloc_shared((rows,), "float32")
            T.annotate_layout({x: make_hmx_output_layout(x)})
            T.copy(X, x)
            T.copy(Scale, factor)
            if op == "accumulate":
                T.fill(sums, 1.0)
            if op == "exp2":
                for i, j in T.Parallel(rows, cols):
                    x[i, j] = T.exp2((x[i, j] - factor[i]) * T.float16(0.125))
            elif op == "other_read":
                for i, j in T.Parallel(rows, cols):
                    x[i, j] = (x[i, j] + X[i, j]) * factor[i]
            else:
                for i, j in T.Parallel(rows, cols):
                    x[i, j] = x[i, j] * factor[i]
            if op == "max":
                T.reduce_max(x, sums, dim=1)
            else:
                T.reduce_sum(x, sums, dim=1, clear=op != "accumulate")
            T.copy(x, Y)
            if op == "reuse":
                T.copy(sums, Out)
            else:
                for i in T.Parallel(rows):
                    Out[i] = sums[i] + T.Cast("float32", factor[i])

    return run


def _source(arch, cols, op):
    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    with target, tvm.transform.PassContext(opt_level=3):
        result = tilelang.lower(_kernel(cols, op), target=target, enable_host_codegen=False, enable_device_compile=False)
    return result.kernel_source


@pytest.mark.parametrize(
    ("cols", "op"), [(640, "mul"), (672, "mul"), (704, "exp2"), (736, "mul"), (768, "exp2"), (960, "exp2"), (2016, "mul"), (2080, "mul")]
)
def test_row_sum_uses_the_stored_vector(cols, op):
    source = _source("v73", cols, op)
    loops = 1 + int(cols // 32 % 5 != 0)
    assert source.count("tl_crouton_sum_accumulate(") == loops
    assert "tl_crouton_sum_finish(" in source
    assert "tl_crouton_reduce<TL_REDUCE_SUM" not in source
    assert " = mapped;" in source
    if op == "exp2":
        assert source.count("tl_hvx_exp2(") == loops


@pytest.mark.parametrize(
    ("arch", "cols", "op"),
    [
        ("v79", 640, "mul"),
        ("v75", 640, "mul"),
        ("v73", 128, "mul"),
        ("v73", 608, "mul"),
        ("v73", 640, "accumulate"),
        ("v73", 640, "max"),
        ("v73", 640, "reuse"),
        ("v73", 640, "other_read"),
    ],
)
def test_keep_separate_row_reduction(arch, cols, op):
    source = _source(arch, cols, op)
    assert "tl_crouton_sum_accumulate(" not in source
    assert "tl_crouton_reduce<" in source


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a Hexagon device and SDK")
@pytest.mark.parametrize("cols", [672, 960, 2048])
def test_stored_values_and_sums_on_device(cols):
    import torch

    rng = torch.Generator().manual_seed(91356)
    x = torch.randint(-16, 17, (64, cols), generator=rng).half()
    scale = torch.randint(-4, 5, (64,), generator=rng).half()
    expected = x * scale[:, None]
    kernel = tilelang.compile(_kernel(cols, "mul"), out_idx=[2, 3], target="hexagon")
    try:
        y, sums = kernel(x, scale)
    finally:
        kernel.adapter.close()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    torch.testing.assert_close(sums, expected.float().sum(1) + scale.float(), rtol=0, atol=0)
