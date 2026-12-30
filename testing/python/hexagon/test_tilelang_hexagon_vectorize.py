"""Hexagon maps vectorize through the standard lowering onto whole HVX registers."""

import re

import pytest

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon import language as T


def _source(func, fast_math=False, target="hexagon"):
    target = determine_target(target, return_object=True)
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3, config={"tl.enable_fast_math": fast_math}):
        return str(tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


@pytest.mark.parametrize("workers", [None, 2])
@pytest.mark.parametrize("allow_alias", [False, True])
def test_map_pointer_alias_contract(workers, allow_alias):
    @T.prim_func
    def add(A: T.Tensor((2, 64), "float32"), B: T.Tensor((2, 64), "float32"), C: T.Tensor((2, 64), "float32")):
        with T.Kernel(2, num_workers=workers) as bx:
            if allow_alias:
                T.annotate_restrict_buffers(A, C)
            for j in T.Parallel(64):
                C[bx, j] = A[bx, j] + B[bx, j]

    src = _source(add)
    signature = next(line for line in src.splitlines() if line.startswith("int32_t add_kernel("))
    for name in ("A", "B", "C"):
        exclusive = name == "B" or not allow_alias
        assert (f"* __restrict__ {name}" in signature) == exclusive
        if workers:
            assert (f"tl_exclusive({name})" in src) == exclusive


@pytest.mark.parametrize("dtype,vector", [("float16", "half64"), ("float32", "float32"), ("int8", "int8_t128")])
def test_maps_use_whole_hvx_registers(dtype, vector):
    @T.prim_func
    def add(A: T.Tensor((4, 512), dtype), B: T.Tensor((4, 512), dtype), C: T.Tensor((4, 512), dtype)):
        with T.Kernel(4) as bx:
            for j in T.Parallel(512):
                C[bx, j] = A[bx, j] + B[bx, j]

    source = _source(add)
    # One 1024-bit register per vector, as clang ext_vector arithmetic.
    assert f"*({vector}*)(C + " in source
    assert f"(*({vector}*)(A + " in source


def test_noop_keeps_single_store_vector_width():
    def make(with_noop):
        @T.prim_func
        def narrow(A: T.Tensor((128,), "int16"), B: T.Tensor((128,), "int8")):
            with T.Kernel(1):
                values = T.alloc_fragment((128,), "int16")
                T.copy(A, values)
                for i in T.Parallel(128):
                    if with_noop:
                        T.evaluate(0)
                    B[i] = T.Cast("int8", values[i])

        return narrow

    source = _source(make(False))
    assert "*(int8_t128*)(B + 0)" in source
    assert _source(make(True)) == source


@pytest.mark.parametrize("n,vector,tail", [(31, False, False), (32, True, False), (33, True, True), (1000, True, True)])
def test_nondivisible_sigmoid_uses_a_whole_vector_prefix(n, vector, tail):
    @T.prim_func
    def activate(x: T.Tensor((n,), "float32"), y: T.Tensor((n,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(n):
                y[i] = T.sigmoid(x[i])

    source = _source(activate)
    assert ("tl_hvx_sigmoid(*(float32*)" in source) == vector
    assert ("tl_hvx_sigmoid(x[" in source) == (tail or not vector)


def test_vector_prefix_honors_an_unaligned_subregion_in_place():
    @T.prim_func
    def increment(x: T.Tensor((264,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(257):
                x[i + 3] = x[i + 3] + T.float32(1)

    source = _source(increment)
    assert "tl_hvx_vec_loadu<float32>" in source and "tl_hvx_vec_storeu(" in source
    assert "x[259] =" in source


@pytest.mark.parametrize("case", ["shifted", "reversed", "predicate", "scalar_math"])
def test_vector_prefix_keeps_other_odd_maps_scalar(case):
    @T.prim_func
    def update(x: T.Tensor((66,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(65):
                if case == "shifted":
                    x[i + 1] = x[i] + T.float32(1)
                elif case == "reversed":
                    x[i] = x[64 - i]
                elif case == "predicate":
                    if x[i] > T.float32(1):
                        x[i] = T.float32(0)
                else:
                    x[i] = T.floor(x[i])

    source = _source(update)
    assert "float32*" not in source and "tl_hvx_vec_" not in source


@pytest.mark.parametrize("dtype,vector", [("float16", "half64"), ("int8", "int8_t128")])
def test_vector_prefix_uses_the_element_width(dtype, vector):
    @T.prim_func
    def add(x: T.Tensor((257,), dtype), y: T.Tensor((257,), dtype)):
        with T.Kernel(1):
            for i in T.Parallel(257):
                y[i] = x[i] + T.cast(1, dtype)

    source = _source(add)
    assert f"*({vector}*)(y +" in source
    assert "y[256] =" in source


@pytest.mark.parametrize("arch,n,vector", [(73, 255, False), (73, 257, True), (79, 33, True)])
def test_small_arithmetic_prefix_cost(arch, n, vector):
    @T.prim_func
    def add(x: T.Tensor((n,), "int32"), y: T.Tensor((n,), "int32")):
        with T.Kernel(1):
            for i in T.Parallel(n):
                y[i] = x[i] + 1

    source = _source(add, target={"kind": "hexagon", "mcpu": f"hexagonv{arch}"})
    assert ("*(int32_t32*)" in source) == vector


@pytest.mark.parametrize("width", [1, 4])
def test_vector_prefix_respects_explicit_coalesced_width(width):
    @T.prim_func
    def activate(x: T.Tensor((65,), "float32"), y: T.Tensor((65,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(65, coalesced_width=tvm.tirx.IntImm("int32", width)):
                y[i] = T.sigmoid(x[i])

    source = _source(activate)
    assert "i < 65" in source and "float32*" not in source


def test_vector_prefix_honors_disabled_vectorization():
    @T.prim_func
    def activate(x: T.Tensor((65,), "float32"), y: T.Tensor((65,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(65):
                y[i] = T.sigmoid(x[i])

    target = determine_target("hexagon", return_object=True)
    with target, tvm.transform.PassContext(config={"tirx.disable_vectorize": True}):
        source = tilelang.lower(activate, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source
    assert "i < 65" in source and "float32*" not in source


def test_a_narrow_input_fills_whole_registers():
    @T.prim_func
    def widen(A: T.Tensor((4, 512), "uint8"), B: T.Tensor((4, 512), "float16")):
        with T.Kernel(4) as bx:
            for j in T.Parallel(512):
                B[bx, j] = T.Cast("float16", A[bx, j])

    source = _source(widen)
    # 128 uint8 lanes fill one register; the fp16 result takes two.
    assert "*(uint8_t128*)(A + " in source
    assert "((half128)*(uint8_t128*)" in source
    assert "uint8_t64" not in source


def test_a_loop_too_short_for_a_register_is_scalar():
    @T.prim_func
    def widen(A: T.Tensor((64,), "uint8"), B: T.Tensor((64,), "float16")):
        with T.Kernel(1):
            for j in T.Parallel(64):
                B[j] = T.Cast("float16", A[j])

    source = _source(widen)
    # 64 uint8 lanes are half a register, which HVX cannot operate on.
    assert "uint8_t64" not in source
    assert "half64" not in source


@pytest.mark.parametrize("dtype,vector", [("float32", "float32"), ("float16", "half64")])
def test_vector_division_uses_the_hvx_reciprocal(dtype, vector):
    @T.prim_func
    def divide(A: T.Tensor((4, 256), dtype), B: T.Tensor((4, 256), dtype), C: T.Tensor((4, 256), dtype)):
        with T.Kernel(4) as bx:
            for j in T.Parallel(256):
                C[bx, j] = A[bx, j] / B[bx, j]
            # A scalar division stays a C division.
            C[bx, 0] = A[bx, 0] / B[bx, 1]

    source = _source(divide)
    assert f"tl_hvx_div(*({vector}*)(A + " in source
    assert "(A[(bx * 256)] / B[((bx * 256) + 1)])" in source


def test_fp32_vector_division_keeps_the_broadcast_divisor_scalar():
    @T.prim_func
    def divide(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), scale: T.float32):
        with T.Kernel(1):
            for j in T.Parallel(64):
                B[j] = A[j] / scale

    source = _source(divide)
    assert re.search(r"tl_hvx_div\(.*?, scale\)", source)


@pytest.mark.parametrize("dtype,vector", [("float32", "float32"), ("float16", "half64"), ("int8", "int8_t128")])
def test_vector_min_and_max_are_hvx_instructions(dtype, vector):
    @T.prim_func
    def clamp(A: T.Tensor((4, 256), dtype), B: T.Tensor((4, 256), dtype)):
        with T.Kernel(4) as bx:
            for j in T.Parallel(256):
                B[bx, j] = T.min(T.max(A[bx, j], T.cast(0, dtype)), T.cast(1, dtype))
            # A scalar min stays a C conditional.
            B[bx, 0] = T.min(A[bx, 1], A[bx, 2])

    source = _source(clamp)
    assert f"tl_vec_min(tl_vec_max(*({vector}*)(A + " in source
    assert ") < (" in source


@pytest.mark.parametrize("fn", ["floor", "ceil", "round", "trunc", "sin", "cos"])
def test_scalar_math_fallback_keeps_neighboring_map_vectorized(fn):
    op = getattr(T, fn)

    @T.prim_func
    def kernel(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), C: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            for j in T.Parallel(64):
                B[j] = op(A[j])
            for j in T.Parallel(64):
                C[j] = T.erf(A[j])

    source = _source(kernel)
    assert f"{fn}f(A[" in source
    assert "tl_hvx_erf(*(float32*)(A + " in source


@pytest.mark.parametrize("key", ["hexagon.FLowerIntrinsic", "hexagon.FLegalize"])
def test_scalar_math_fallback_respects_target_rules(key):
    @T.prim_func
    def kernel(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        with T.Kernel(1):
            for j in T.serial(32):
                B[j] = T.sin(A[j])

    op = tvm.ir.Op.get("tirx.sin")
    previous = op.get_attr(key) if op.has_attr(key) else None
    op.set_attr(key, lambda call: tvm.tirx.call_pure_extern(call.dtype, "custom_sin", *call.args), 99)
    try:
        assert "custom_sin(A[" in _source(kernel)
    finally:
        op.reset_attr(key)
        if previous is not None:
            op.set_attr(key, previous)


# DSL function: the hvx_math.h function it prints as.
MATH = {fn: f"tl_hvx_{fn}" for fn in ["exp", "exp2", "log", "log2", "sqrt", "rsqrt", "tanh", "sigmoid", "erf"]}
MATH["abs"] = "tl_hvx_fabs"


@pytest.mark.parametrize("fn", sorted(MATH))
@pytest.mark.parametrize("dtype,vector", [("float32", "float32"), ("float16", "half64")])
def test_math_vectorizes_to_hvx_functions(fn, dtype, vector):
    op = getattr(T, fn)

    @T.prim_func
    def math(A: T.Tensor((4, 256), dtype), B: T.Tensor((4, 256), dtype)):
        with T.Kernel(4) as bx:
            for j in T.Parallel(256):
                B[bx, j] = op(A[bx, j])
            # A scalar runs the same HVX kernel.
            B[bx, 0] = op(A[bx, 1])

    source = _source(math)
    assert f"{MATH[fn]}(*({vector}*)(A + " in source
    scalar_arg = "static_cast<half>(A[" if (fn, dtype) == ("exp", "float16") else "A["
    assert f"{MATH[fn]}({scalar_arg}" in source
    # No libm call, scalar or vector.
    for libm in ("expf", "exp2f", "logf", "log2f", "sqrtf", "tanhf", "erff", "fabsf"):
        assert f"{libm}(" not in source


@pytest.mark.parametrize("dtype,vector", [("float32", "float32"), ("float16", "half64")])
def test_fast_math_prints_the_fast_functions_and_division(dtype, vector):
    @T.prim_func
    def kernel(A: T.Tensor((4, 256), dtype), B: T.Tensor((4, 256), dtype)):
        with T.Kernel(4) as bx:
            for j in T.Parallel(256):
                B[bx, j] = T.exp(A[bx, j]) / (T.abs(A[bx, j]) + T.cast(1, dtype))

    source = _source(kernel, fast_math=True)
    assert f"tl_hvx_div_fast(tl_hvx_exp_fast(*({vector}*)(A + " in source
    # |x| is exact: no fast variant.
    assert "tl_hvx_fabs(" in source
    accurate = _source(kernel)
    assert "_fast(" not in accurate
    assert f"tl_hvx_div(tl_hvx_exp(*({vector}*)(A + " in accurate


def test_heavy_maps_unroll_by_two():
    @T.prim_func
    def kernel(A: T.Tensor((128, 128), "float32"), B: T.Tensor((128, 128), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128, 128), "float32")
            T.copy(A, a)
            for i, j in T.Parallel(128, 128):
                a[i, j] = a[i, j] * T.sigmoid(a[i, j])
            for i, j in T.Parallel(128, 128):
                a[i, j] = a[i, j] * a[i, j]
            T.copy(a, B)

    lines = _source(kernel).splitlines()
    # Only the map that computes a math function, two chains an iteration.
    (pragma,) = [i for i, line in enumerate(lines) if "#pragma clang loop unroll_count(2)" in line]
    assert lines[pragma + 1].strip().startswith("for (")
    assert "tl_hvx_sigmoid(" in lines[pragma + 2]


def _partial_map():
    @T.prim_func
    def kernel(A: T.Tensor((70, 32), "float32"), B: T.Tensor((70, 32), "float32")):
        with T.Kernel(3, num_workers=3) as bx:
            for i in T.serial(T.min(32, 70 - bx * 32)):
                for j in T.Parallel(32):
                    B[bx * 32 + i, j] = T.sigmoid(A[bx * 32 + i, j])

    return kernel


def test_heavy_map_with_partial_last_tile():
    lines = _source(_partial_map()).splitlines()
    (pragma,) = [i for i, line in enumerate(lines) if "#pragma clang loop unroll_count(2)" in line]
    assert lines[pragma + 1].strip().startswith("for (")
    assert "tl_hvx_sigmoid(" in lines[pragma + 2]


@pytest.mark.skipif(__import__("os").environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_partial_map_matches_torch():
    import torch

    kernel = tilelang.compile(_partial_map(), out_idx=[1], target="hexagon")
    try:
        x = torch.linspace(-4, 4, 70 * 32).reshape(70, 32)
        torch.testing.assert_close(kernel(x), x.sigmoid(), rtol=2e-4, atol=2e-5)
    finally:
        kernel.adapter.close()


def test_fast_division_by_a_constant_multiplies():
    @T.prim_func
    def kernel(A: T.Tensor((4, 256), "float32"), B: T.Tensor((4, 256), "float32")):
        with T.Kernel(4) as bx:
            for j in T.Parallel(256):
                B[bx, j] = A[bx, j] / T.float32(8)

    source = _source(kernel, fast_math=True)
    assert "tl_hvx_div" not in source
    assert "0x1p-3f" in source


# ---------------------------------------------------------------------------
# Per-row scalars broadcast from registers (BroadcastFromRegisters).
# ---------------------------------------------------------------------------


def _row_map(rows, cols, row_dtype):
    """S[i, j] = exp(S[i, j] - r[i]) in fp32 over an fp16 tile, as in softmax."""

    @T.prim_func
    def kernel(X: T.Tensor((rows, cols), "float16"), R: T.Tensor((rows,), row_dtype), Y: T.Tensor((rows, cols), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((rows, cols), "float16")
            r = T.alloc_shared((rows,), row_dtype)
            T.copy(X, s)
            T.copy(R, r)
            for i, j in T.Parallel(rows, cols):
                s[i, j] = T.cast(T.exp(T.cast(s[i, j], "float32") - T.cast(r[i], "float32")), "float16")
            T.copy(s, Y)

    return kernel


def test_row_scalars_come_from_one_register_per_strip():
    source = _source(_row_map(64, 64, "float32"))
    # Strips of 32 rows: one register of fp32 scalars each, broadcast per row.
    assert "for (int32_t i_strip = 0; i_strip < 2; ++i_strip) {" in source
    assert "float32 r_lanes = tl_hvx_load_lanes<32>((&(((float*)r)[(i_strip * 32)])), 32);" in source
    assert "for (int32_t i_lane = 0; i_lane < 32; ++i_lane) {" in source
    assert "tl_hvx_broadcast_lane<32, 1>(r_lanes, i_lane)" in source
    # Past the strip's register, the row loop reads no scalar of r.
    assert "((float*)r)[" not in source.split("r_lanes = tl_hvx_load_lanes")[1].split(";", 1)[1]


def test_fp16_row_scalars_fill_a_strip_of_64_rows():
    source = _source(_row_map(128, 64, "float16"))
    assert "half64 r_lanes = tl_hvx_load_lanes<64>((&(((half*)r)[(i_strip * 64)])), 64);" in source


def test_the_last_strip_loads_only_its_rows():
    source = _source(_row_map(70, 64, "float32"))
    assert "for (int32_t i_strip = 0; i_strip < 3; ++i_strip) {" in source
    assert "int32_t v_ = 70 - (i_strip * 32);" in source
    assert "tl_hvx_load_lanes<32>((&(((float*)r)[(i_strip * 32)])), ((32) < (v_) ? (32) : (v_)));" in source


def test_rows_of_several_registers_split_into_rows_and_columns():
    # 4096 fp16 columns are 64 registers per row: T.Parallel fuses them into
    # one loop over all the vectors, which splits back into rows of 64.
    source = _source(_row_map(64, 4096, "float32"))
    assert "for (int32_t i_strip = 0; i_strip < 2; ++i_strip) {" in source
    assert "for (int32_t i_lane = 0; i_lane < 32; ++i_lane) {" in source
    assert "for (int32_t i_col = 0; i_col < 64; ++i_col) {" in source
    assert "tl_hvx_broadcast_lane<32, 1>(r_lanes, i_lane)" in source


def test_rows_of_a_few_registers_unroll():
    # 256 fp16 columns are 4 registers per row: the row unrolls, so that the
    # loop over the strip's rows is the innermost.
    source = _source(_row_map(64, 256, "float32"))
    lanes = source.split("for (int32_t i_lane = 0; i_lane < 32; ++i_lane) {")[1].split("tl_crouton")[0]
    assert "i_col" not in source
    assert lanes.count("tl_hvx_broadcast_lane<32, 1>(r_lanes, i_lane)") == 4


def test_scalars_that_do_not_step_with_the_row_stay_loads():
    @T.prim_func
    def kernel(X: T.Tensor((64, 64), "float32"), R: T.Tensor((128,), "float32"), Y: T.Tensor((64, 64), "float32")):
        with T.Kernel(1):
            s = T.alloc_shared((64, 64), "float32")
            r = T.alloc_shared((128,), "float32")
            T.copy(X, s)
            T.copy(R, r)
            for i, j in T.Parallel(64, 64):
                s[i, j] = s[i, j] * r[i * 2]
            T.copy(s, Y)

    source = _source(kernel)
    assert "tl_hvx_broadcast_lane" not in source


@pytest.mark.skipif(__import__("os").environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
@pytest.mark.parametrize(
    "rows,cols,row_dtype", [(64, 64, "float32"), (70, 64, "float32"), (128, 64, "float16"), (100, 64, "float16"), (48, 256, "float32")]
)
def test_row_broadcast_maps_match_torch(rows, cols, row_dtype):
    import torch

    kernel = tilelang.compile(_row_map(rows, cols, row_dtype), out_idx=[2], target="hexagon")
    try:
        gen = torch.Generator().manual_seed(3)
        x = (torch.randn(rows, cols, generator=gen) * 0.5).half()
        r = torch.randn(rows, generator=gen).to(getattr(torch, row_dtype))
        y = kernel(x, r)
        expected = torch.exp(x.float() - r.float()[:, None]).half()
        torch.testing.assert_close(y, expected, rtol=2e-3, atol=2e-3)
    finally:
        kernel.adapter.close()


@pytest.mark.skipif(__import__("os").environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
@pytest.mark.parametrize("arch", ["v73", "v75", "v79"])
def test_row_broadcast_exp_matches_torch_on_simulator(arch, tmp_path):
    # The device test's 64 x 64 case, built with the device kernel flags. On
    # v79 register pressure there spilled a qf32 value of exp's exponent
    # reduction; under --disable-handle-qfp it reloaded changed, and the second
    # register of the strip's second row came out at twice or half its value.
    import subprocess
    from pathlib import Path

    import numpy as np
    import torch
    from test_tilelang_hexagon_convert_sim import _tool

    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    with target, tvm.transform.PassContext(opt_level=3):
        source = str(
            tilelang.lower(_row_map(64, 64, "float32"), target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source
        )
    assert "tl_hvx_broadcast_lane<32, 1>(r_lanes, i_lane)" in source
    # A standalone arena in place of the QURT VTCM allocator.
    source = source.replace("#include <tl_templates/hexagon/vtcm.h>", "")
    prelude = """
#include <stdio.h>
#include <hexagon_standalone.h>
alignas(128) static uint8_t arena[8448];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_shared_high_water;
"""
    main = """
alignas(128) static half X[64 * 64], Y[64 * 64];
alignas(128) static float R[64];
int main(int argc, char **argv) {
  if (argc != 3) return 1;
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 2;
  if (fread(X, sizeof(X), 1, in) != 1 || fread(R, sizeof(R), 1, in) != 1) return 3;
  if (kernel_kernel(X, R, Y)) return 4;
  if (fwrite(Y, sizeof(Y), 1, out) != 1) return 5;
  fclose(in); return fclose(out);
}
"""
    program, executable, inputs, output = (tmp_path / name for name in ("row_map.cc", "row_map", "input.bin", "output.bin"))
    program.write_text(prelude + source + main)
    gen = torch.Generator().manual_seed(3)
    x = (torch.randn(64, 64, generator=gen) * 0.5).half()
    r = torch.randn(64, generator=gen)
    inputs.write_bytes(x.numpy().tobytes() + r.numpy().tobytes())
    root = Path(__file__).resolve().parents[3]
    flags = ["-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]  # as fastrpc.py builds kernels
    compiled = subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", "-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", *flags]
        + ["-I", str(root / "src"), str(program), "-o", str(executable)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    simulated = subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", str(executable), "--", str(inputs), str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert simulated.returncode == 0, simulated.stdout + simulated.stderr
    y = torch.from_numpy(np.frombuffer(output.read_bytes(), np.float16).reshape(64, 64).copy())
    torch.testing.assert_close(y, torch.exp(x.float() - r[:, None]).half(), rtol=2e-3, atol=2e-3)


# Accesses off register boundaries (vmemu).


def _shifted_map(M, N, load_shift, store_shift, dtype):
    """y[i, j + store_shift] = 2 x[i, j + load_shift], in VTCM: rows of N +
    shift elements, so most rows start off a register boundary."""

    @T.prim_func
    def kernel(X: T.Tensor((M, N + load_shift), dtype), Y: T.Tensor((M, N + store_shift), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((M, N + load_shift), dtype)
            y = T.alloc_shared((M, N + store_shift), dtype)
            T.copy(X, x)
            T.clear(y)
            for i, j in T.Parallel(M, N):
                y[i, j + store_shift] = x[i, j + load_shift] * T.cast(2, dtype)
            T.copy(y, Y)

    return kernel


def test_loads_off_register_boundaries_are_unaligned_vector_loads():
    source = _source(_shifted_map(64, 64, 3, 0, "float16"))
    # x's rows are 67 fp16 apart, y's 64: the loads take vmemu, the stores vmem.
    assert re.search(
        r"\*\(half64\*\)\(\(\(half\*\)y\) \+ \(i_\d+ \* 64\)\) = \(tl_hvx_vec_loadu<half64>\(\(&\(\(\(half\*\)x\)\[\(\(i_\d+ \* 67\) \+ 3\)\]\)\)\)",
        source,
    )
    assert "tl_hvx_vec_storeu" not in source


def test_stores_off_register_boundaries_are_unaligned_vector_stores():
    source = _source(_shifted_map(64, 64, 0, 5, "float16"))
    assert re.search(r"tl_hvx_vec_storeu\(\(&\(\(\(half\*\)y\)\[\(\(i_\d+ \* 69\) \+ 5\)\]\)\), \(\*\(half64\*\)\(\(\(half\*\)x\)", source)
    assert "tl_hvx_vec_loadu" not in source


def test_rows_of_odd_length_vectorize():
    @T.prim_func
    def kernel(X: T.Tensor((8, 200), "float16"), Y: T.Tensor((8, 192), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((8, 200), "float16")
            T.copy(X, x)
            for i, j in T.Parallel(8, 192):
                Y[i, j] = x[i, j] + x[i, j + 8]

    source = _source(kernel)
    # Row i starts 400 bytes after row i - 1; Y's rows are whole registers.
    (line,) = [line.strip() for line in source.splitlines() if "tl_hvx_vec_loadu" in line]
    assert line.startswith("*(half64*)(Y + (i_1 * 64)) = (tl_hvx_vec_loadu<half64>((&(x[(((i_1 / 3) * 200) + ((i_1 % 3) * 64))])))")
    assert "tl_hvx_vec_loadu<half64>((&(x[((((i_1 / 3) * 200) + ((i_1 % 3) * 64)) + 8)])))" in line


@pytest.mark.skipif(__import__("os").environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
@pytest.mark.parametrize("load_shift, store_shift", [(3, 0), (0, 5), (7, 1), (64, 64)])
@pytest.mark.parametrize("dtype", ["float16", "float32", "int8"])
def test_shifted_maps_match_torch(dtype, load_shift, store_shift):
    import torch

    M, N = 32, 128
    kernel = tilelang.compile(_shifted_map(M, N, load_shift, store_shift, dtype), out_idx=[1], target="hexagon")
    try:
        torch_dtype = getattr(torch, dtype)
        if dtype == "int8":
            x = torch.randint(-50, 50, (M, N + load_shift), dtype=torch_dtype)
        else:
            x = torch.randn(M, N + load_shift).to(torch_dtype)
        expected = torch.zeros(M, N + store_shift, dtype=torch_dtype)
        expected[:, store_shift:] = x[:, load_shift:] * 2
        torch.testing.assert_close(kernel(x), expected, rtol=0, atol=0)
    finally:
        kernel.adapter.close()


def _table_rows(rows, positions):
    """Y[i, d] = X[i, d] * table[base + i, d % 32]: rows of a table at a run-time
    base, which the kernel cannot prove in bounds, as RoPE reads its tables."""

    @T.prim_func
    def kernel(
        table: T.Tensor((positions, 32), "float32"), X: T.Tensor((rows, 64), "float32"), Y: T.Tensor((rows, 64), "float32"), base: T.int32
    ):
        with T.Kernel(1):
            x = T.alloc_shared((rows, 64), "float32")
            y = T.alloc_shared((rows, 64), "float32")
            T.copy(X, x)
            for i, d in T.Parallel(rows, 64):
                y[i, d] = x[i, d] * table[base + i, d % 32]
            T.copy(y, Y)

    return kernel


def test_guarded_vector_loads_select_instead_of_branching():
    source = _source(_table_rows(128, 2048))
    # The guard reads from the table's start when it fails, and selects: no
    # branch around the load.
    (load,) = [line.strip() for line in source.splitlines() if "guarded = " in line]
    assert load.startswith("float32 guarded = *(float32*)(table + (((0 <= ((i_1 >> 1) + base)) && (((i_1 >> 1) + base) < 2048)) ? ")
    assert load.endswith(": (int64_t)0));")
    assert " ? guarded : " in source
    assert "condval" not in source


@pytest.mark.skipif(__import__("os").environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_guarded_loads_read_zeros_out_of_bounds():
    import torch

    kernel = tilelang.compile(_table_rows(128, 256), out_idx=[2], target="hexagon")
    gen = torch.Generator().manual_seed(5)
    table, x = torch.randn(256, 32, generator=gen), torch.randn(128, 64, generator=gen)
    # Rows from 200 on: the last 72 are past the table's end, and read zeros.
    out = kernel(table, x, 200)
    ref = x * torch.cat([table, torch.zeros(72, 32)])[200:328].repeat(1, 2)
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("case", ["direct", "user_width", "annotated", "scalar", "broadcast", "partial_group", "composite"])
def test_only_unconstrained_full_fp32_division_maps_group_registers(case):
    size = 160 if case == "partial_group" else 256

    @T.prim_func
    def divide(a: T.Tensor((size,), "float32"), b: T.Tensor((size,), "float32"), c: T.Tensor((size,), "float32")):
        with T.Kernel(1):
            if case == "scalar":
                for i in T.serial(size):
                    c[i] = a[i] / b[i]
            elif case == "user_width":
                for i in T.Parallel(size, coalesced_width=T.int32(32)):
                    c[i] = a[i] / b[i]
            elif case == "annotated":
                for i in T.Parallel(size, annotations={"user_hint": T.int32(1)}):
                    c[i] = a[i] / b[i]
            else:
                for i in T.Parallel(size):
                    if case == "broadcast":
                        c[i] = a[i] / b[0]
                    elif case == "composite":
                        c[i] = (a[i] + b[i]) / b[i]
                    else:
                        c[i] = a[i] / b[i]

    source = _source(divide)
    assert ("tl_hvx_try_div_map(" in source) == (case == "direct")
    assert "// compute resources: none" in source
    if case == "direct":
        assert "#pragma clang loop unroll_count(2)" in source
        assert "tl_hvx_div(*(float32*)" in source
