"""Elementwise maps and K reductions of ordinary and paired integer panels."""

from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

import tilelang
import tilelang.language as T
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout, pack_panel, unpack_panel
from test_tilelang_hexagon_dequant_sim import DEVICE, SIMULATOR, _tool
from test_tilelang_hexagon_hmx_int import _gemm
from test_tilelang_hexagon_vectorize import _source

N, K, G = 128, 2048, 64


def _requant():
    @T.prim_func
    def requant(
        Q: T.Tensor((N, K), "int4"),
        S: T.Tensor((K // G, N), "float16"),
        W: T.Tensor((N, K), "int8"),
        Scale: T.Tensor((N,), "float32"),
        Sums: T.Tensor((N,), "int32"),
        Factors: T.Tensor((K // G, N), "int16"),
    ):
        with T.Kernel(1):
            q = T.alloc_shared((N, K), "int4")
            w = T.alloc_shared((N, K), "int8")
            s = T.alloc_shared((K // G, N), "float16")
            sa = T.alloc_shared((K // G, N), "uint16")
            max_bits = T.alloc_shared((N,), "uint16")
            scale_bits = T.view(s, dtype="uint16")
            max_half = T.view(max_bits, dtype="float16")
            m = T.alloc_shared((N,), "float32")
            reciprocal = T.alloc_shared((N,), "float32")
            f = T.alloc_shared((K // G, N), "int16")
            cs = T.alloc_shared((N,), "int32")
            T.annotate_layout({Q: make_hvx_panel_layout(Q), W: make_hvx_panel_layout(W, paired=True)})
            T.copy(Q, q)
            T.copy(S, s)
            for g, n in T.Parallel(K // G, N):
                # Finite nonnegative binary16 values have the same order as their bits.
                sa[g, n] = scale_bits[g, n] & T.uint16(0x7FFF)
            T.reduce_max(sa, max_bits, dim=0)
            for n in T.Parallel(N):
                m[n] = T.Cast("float32", max_half[n])
            for n in T.Parallel(N):
                reciprocal[n] = T.float32(4064) / T.max(m[n], T.float32(1e-30))
            for g, n in T.Parallel(K // G, N):
                value = T.Cast("float32", s[g, n]) * reciprocal[n]
                f[g, n] = T.Cast("int16", value + T.Select(value < 0, T.float32(-0.5), T.float32(0.5)))
            for n, k in T.Parallel(N, K):
                w[n, k] = T.Cast("int8", (T.Cast("int16", q[n, k]) * f[k // G, n] + T.int16(128)) >> 8)
            T.reduce_sum(w, cs, dim=1)
            for n in T.Parallel(N):
                Scale[n] = m[n] * T.float32(8 / 127)
            T.copy(cs, Sums)
            T.copy(w, W)
            T.copy(f, Factors)

    return requant


def _map(dtype, paired, per_row):
    rows, cols = 64, 128

    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), dtype), B: T.Tensor((cols // 8, rows), "int16"), C: T.Tensor((rows, cols), "int8")):
        with T.Kernel(1):
            T.annotate_layout({A: make_hvx_panel_layout(A), C: make_hvx_panel_layout(C, paired=paired)})
            for r, c in T.Parallel(rows, cols):
                C[r, c] = T.Cast("int8", T.Cast("int16", A[r, c]) + B[0 if per_row else c // 8, r])

    return kernel


def _float_factors():
    @T.prim_func
    def kernel(A: T.Tensor((64, 96), "uint4"), B: T.Tensor((4, 64), "float32"), C: T.Tensor((64, 96), "int8")):
        with T.Kernel(1):
            T.annotate_layout({A: make_hvx_panel_layout(A), C: make_hvx_panel_layout(C, paired=True)})
            for r, c in T.Parallel(64, 96):
                C[r, c] = T.Cast("int8", T.Cast("float32", A[r, c]) + B[c // 24, r])

    return kernel


def _as_float(paired, rows=64, cols=128):
    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), "int8"), B: T.Tensor((rows, cols), "float32")):
        with T.Kernel(1):
            T.annotate_layout({A: make_hvx_panel_layout(A, paired=paired)})
            for r, c in T.Parallel(rows, cols):
                B[r, c] = T.Cast("float32", A[r, c])

    return kernel


def _sum(paired, clear=True, reduce_max=False, absolute=False, dtype="int8"):
    @T.prim_func
    def kernel(W: T.Tensor((64, 128), dtype), Initial: T.Tensor((64,), "int32"), Sums: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            w = T.alloc_shared((64, 128), dtype)
            s = T.alloc_shared((64,), "int32")
            T.annotate_layout({W: make_hvx_panel_layout(W, paired=paired)})
            T.copy(W, w)
            T.copy(Initial, s)
            if absolute:
                T.reduce_abssum(w, s, dim=1)
            elif reduce_max:
                T.reduce_max(w, s, dim=1)
            else:
                T.reduce_sum(w, s, dim=1, clear=clear)
            T.copy(s, Sums)

    return kernel


def _inputs():
    rng = np.random.default_rng(912)
    codes = rng.integers(-8, 8, (N, K), dtype=np.int8)
    scales = (rng.standard_normal((K // G, N)) * 0.02).astype(np.float16)
    scales[:, 0] = 0
    scales[:, 1] = np.float16(-0.0)
    # Subnormal half, maximum finite half, and exact half-integer factors.
    scales[:, 2] = np.resize(np.array([0, 1, 0x3FF, 0x8001], np.uint16).view(np.float16), K // G)
    scales[:, 3] = np.resize(np.array([65504, -32752, 0], np.float16), K // G)
    # The approximate vector reciprocal on both targets moves 91.5 below
    # its tie. For code 7 this also changes the final byte.
    scales[:3, 5] = [1524, 34.3125, -34.3125]
    scales[:3, 4] = [1, -1 / 64, 3 / 64]
    return codes, scales


def _check_requant(codes, scales, weights, scale, sums, factors):
    # Check the actual factor before shifting away its low bits. Two Newton
    # steps in fast math may move a quotient across a nearby half integer.
    s = scales.astype(np.float64)
    maximum = np.abs(s).max(axis=0)
    ideal = s * (4064 / np.maximum(maximum, 1e-30))
    expected = np.copysign(np.floor(np.abs(ideal) + 0.5), ideal)
    error = np.abs(factors - expected)
    assert error.max() <= 1
    changed = error != 0
    assert changed.mean() < 0.005
    distance_to_tie = np.abs(np.abs(ideal) % 1 - 0.5)
    assert np.all(distance_to_tie[changed] < 0.04)

    # The fixed-point map, reduction and per-channel scale each have an
    # independent exact check, including rows whose scale is zero.
    expected_weights = (codes.astype(np.int32) * factors.T.repeat(G, axis=1) + 128) >> 8
    np.testing.assert_array_equal(weights, expected_weights)
    assert np.max(np.abs(weights.astype(np.int32))) <= 127
    np.testing.assert_array_equal(sums, weights.sum(axis=1, dtype=np.int32))
    np.testing.assert_array_equal(scale.view(np.uint32), (maximum.astype(np.float32) * np.float32(8 / 127)).view(np.uint32))
    # Half an output step from rounding the byte, plus at most 8 * 0.54 / 256
    # steps from rounding the factor, including the fast quotient error.
    reconstructed = weights * scale.astype(np.float64)[:, None]
    original = codes * s.T.repeat(G, axis=1)
    assert np.all(np.abs(reconstructed - original) <= 0.52 * scale[:, None])


def test_requant_source():
    src = _source(_requant())
    assert "tl_hvx_load_widened_nibbles(" in src and "tl_hvx_load_repeat<4, 128" in src
    assert "tl_hvx_div(" in src and "roundf(" not in src
    # The map that stores the weights also sums them (FusePanelSumsIntoMaps).
    assert "tl_panel_sum_accumulate(" in src and "tl_panel_sum<" not in src and "tl_load_nibble(" not in src
    assert "tl_hvx_mul_round_high_bytes<int8_t>(tl_hvx_load_widened_nibbles(" in src and "*(int8_t128*)" in src


@pytest.mark.parametrize("dtype", ["uint4", "int4"])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("per_row", [False, True])
def test_panel_map_source(dtype, paired, per_row):
    src = _source(_map(dtype, paired, per_row))
    assert "tl_hvx_load_widened_nibbles(" in src and "tl_hvx_load_repeat<4, 128" in src
    assert "*(int8_t128*)" in src and "tl_load_nibble(" not in src


def _rounded_products(dtype, rounding=128, shift=8, panel=True):
    """Cast(int8, (int16(a) * b + rounding) >> shift): a nibble panel times
    per-row factors of eight columns, or plain 8-bit and int16 matrices."""
    rows, cols = 64, 128
    b_shape = (cols // 8, rows) if panel else (rows, cols)

    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), dtype), B: T.Tensor(b_shape, "int16"), C: T.Tensor((rows, cols), "int8")):
        with T.Kernel(1):
            if panel:
                T.annotate_layout({A: make_hvx_panel_layout(A), C: make_hvx_panel_layout(C, paired=True)})
            for r, c in T.Parallel(rows, cols):
                b = B[c // 8, r] if panel else B[r, c]
                C[r, c] = T.Cast("int8", (T.Cast("int16", A[r, c]) * b + T.int16(rounding)) >> shift)

    return kernel


@pytest.mark.parametrize("dtype", ["int4", "uint4", "int8", "uint8"])
def test_rounded_byte_products_use_one_multiply(dtype):
    src = _source(_rounded_products(dtype, panel=dtype.endswith("4")))
    assert "tl_hvx_mul_round_high_bytes<int8_t>(" in src and "tl_hvx_high_bytes" not in src
    if dtype.endswith("4"):
        # The lookup table holds the nibble values times 128.
        assert "tl_hvx_load_widened_nibbles(" in src and ", 7)," in src


@pytest.mark.parametrize("rounding, shift", [(127, 8), (128, 7), (0, 8)])
def test_other_rounded_shifts_keep_high_bytes(rounding, shift):
    src = _source(_rounded_products("int4", rounding, shift))
    assert "tl_hvx_mul_round_high_bytes" not in src


@pytest.mark.parametrize("overwrite", [False, True])
def test_rounded_products_of_a_bound_byte(overwrite):
    rows, cols = 64, 128

    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), "int8"), B: T.Tensor((rows, cols), "int16"), C: T.Tensor((rows, cols), "int8")):
        with T.Kernel(1):
            for r, c in T.Parallel(rows, cols):
                a = T.Cast("int16", A[r, c])
                if overwrite:
                    A[r, c] = T.int8(0)
                C[r, c] = T.Cast("int8", (a * B[r, c] + T.int16(128)) >> 8)

    src = _source(kernel)
    # The product recomputes the bound value, unless the loop writes what it read.
    assert ("tl_hvx_mul_round_high_bytes<int8_t>(" in src) == (not overwrite)


def test_group_of_24_repeats_word_factors_across_four_registers():
    src = _source(_float_factors())
    assert "tl_hvx_load_repeat<4, 128" in src and "tl_hvx_load_widened_nibbles(" in src
    assert "*(int8_t128*)" in src and "tl_load_nibble(" not in src


@pytest.mark.parametrize("paired", [False, True])
def test_byte_panel_to_float_source(paired):
    src = _source(_as_float(paired))
    assert "tl_hvx_load_groups<8," in src and "*(float32*)" in src
    assert "for (int32_t vec" not in src


def test_plain_byte_buffer_keeps_cast_staging():
    from tilelang import tvm
    from tilelang.backend.target import determine_target

    @T.prim_func
    def kernel(A: T.Tensor((32, 4), "int8"), B: T.Tensor((32,), "float32")):
        for i in T.vectorized(32):
            B[i] = T.Cast("float32", A[i, 0])

    target = determine_target("hexagon", return_object=True)
    mod = tvm.IRModule.from_expr(kernel.with_attr("target", target))
    lowered = tilelang.transform.DecoupleTypeCast()(mod)
    assert 'T.sblock("decoupled_cast")' in lowered.script()


@pytest.mark.parametrize("paired", [False, True])
def test_panel_sum_source(paired):
    assert f"tl_panel_sum<{str(paired).lower()}>" in _source(_sum(paired, clear=False))
    assert f"tl_panel_sum<{str(paired).lower()}>" in _source(_sum(paired, absolute=True))
    with pytest.raises(Exception, match="summed along K"):
        _source(_sum(paired, reduce_max=True))


@DEVICE
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("absolute,dtype", [(False, "int8"), (True, "int8"), (True, "uint8")])
def test_panel_sum_device(paired, absolute, dtype):
    kernel = tilelang.compile(_sum(paired, clear=False, absolute=absolute, dtype=dtype), target="hexagon", out_idx=[2])
    rng = torch.Generator().manual_seed(42)
    weights = torch.randint(-128, 128, (64, 128), dtype=torch.int8, generator=rng)
    weights[:, 0] = -128
    weights = weights.to(getattr(torch, dtype))
    initial = torch.arange(64, dtype=torch.int32)
    try:
        got = kernel(pack_panel(weights, 8, paired=paired).view(weights.dtype), initial)
        want = weights.int().abs().sum(1) if absolute else weights.int().sum(1) + initial
        assert torch.equal(got, want)
    finally:
        kernel.adapter.close()


@DEVICE
@pytest.mark.parametrize("fast_math", [False, True])
def test_requant_and_hmx_device(fast_math):
    codes, scales = _inputs()
    kernel = tilelang.compile(_requant(), target="hexagon", out_idx=[2, 3, 4, 5], pass_configs={"tl.enable_fast_math": fast_math})
    try:
        packed, scale, sums, factors = kernel(pack_panel(torch.from_numpy(codes), 4), torch.from_numpy(scales))
    finally:
        kernel.adapter.close()
    w = unpack_panel(packed, (N, K), 8, signed=True, paired=True)
    _check_requant(codes, scales, w.numpy(), scale.numpy(), sums.numpy(), factors.numpy())
    gemm = tilelang.compile(_gemm(64, N, K, paired=True), target="hexagon", out_idx=[2])
    try:
        a = torch.randint(0, 256, (1, 64, K), dtype=torch.uint8, generator=torch.Generator().manual_seed(4))
        raw = gemm(a, packed.view(1, N, K))
        assert torch.equal(raw[0].long() - 128 * sums.long(), (a[0].long() - 128) @ w.long().T)
    finally:
        gemm.adapter.close()


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("fast_math", [False, True])
def test_requant_generated_kernel_on_simulator(arch, fast_math, tmp_path):
    from test_tilelang_hexagon_crouton_regions import _source as arch_source

    # Run the emitted kernel. Standalone simulator programs have no QuRT
    # allocator or DMA service, so model the arena and synchronous transfers.
    header = tmp_path / "tl_templates" / "hexagon" / "dma.h"
    header.parent.mkdir(parents=True)
    (header.parent / "vtcm.h").write_text("#pragma once\n")
    header.write_text("""
#pragma once
#include <string.h>
template<int D, int G> struct tl_hexagon_dma_async_context { int status = 0; };
template<class Q> int tl_hexagon_dma_async_submit(Q &, void *dst, const void *src,
    unsigned ds, unsigned ss, unsigned bytes, unsigned rows, int) {
  for (unsigned r = 0; r < rows; ++r)
    memcpy((char *)dst + r * ds, (const char *)src + r * ss, bytes);
  return 0;
}
template<class Q> int tl_hexagon_dma_async_commit(Q &) { return 0; }
template<class Q> int tl_hexagon_dma_async_wait(Q &, int) { return 0; }
""")
    import tvm

    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    source = _source(_requant(), fast_math=fast_math, target=target)
    row_map = arch_source(_as_float(True, N, K), arch)
    cpp = tmp_path / "panel.cc"
    cpp.write_text(
        """
#include <stdio.h>
#include <tl_templates/hexagon/common.h>
alignas(2048) static uint8_t arena[2 << 20];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_arena_bytes() { return sizeof(arena); }
static unsigned tl_vtcm_shared_high_water;
"""
        + source
        + row_map
        + f"""
alignas(128) static int8_t q[{N * K // 2}], w[{N * K}];
alignas(128) static half s[{K // G * N}];
alignas(128) static float sw[{N}], logical[{N * K}];
alignas(128) static int32_t cs[{N}];
alignas(128) static int16_t factors[{N * K // G}];
int main(int argc, char **argv) {{
  if (argc != 3) return 1;
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(q, sizeof q, 1, in) != 1 || fread(s, sizeof s, 1, in) != 1) return 2;
  if (requant_kernel(q, s, w, sw, cs, factors) || kernel_kernel(w, logical)) return 3;
  if (fwrite(w, sizeof w, 1, out) != 1 || fwrite(sw, sizeof sw, 1, out) != 1 ||
      fwrite(cs, sizeof cs, 1, out) != 1 || fwrite(factors, sizeof factors, 1, out) != 1 || fwrite(logical, sizeof logical, 1, out) != 1) return 4;
  return fclose(out);
}}
"""
    )
    exe = tmp_path / "panel"
    compile_cmd = [
        _tool("hexagon-clang++"),
        f"-m{arch}",
        "-mhvx",
        "-mhvx-length=128B",
        "-O2",
        "-std=c++17",
        "-mllvm",
        "--disable-handle-qfp",
        "-mllvm",
        "-hexagon-insert=false",
        "-I",
        str(tmp_path),
        "-I",
        str(Path(__file__).resolve().parents[3] / "src"),
        str(cpp),
        "-o",
        str(exe),
    ]
    subprocess.run(compile_cmd, check=True, timeout=180)
    codes, scales = _inputs()
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.write_bytes(pack_panel(torch.from_numpy(codes), 4).numpy().tobytes() + scales.tobytes())
    subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", str(exe), "--", str(inputs), str(outputs)],
        cwd=tmp_path,
        check=True,
        timeout=180,
    )
    data = outputs.read_bytes()
    packed = np.frombuffer(data[: N * K], dtype=np.uint8)
    w = unpack_panel(torch.from_numpy(packed.copy()).view(torch.int8), (N, K), 8, signed=True, paired=True).numpy()
    scale = np.frombuffer(data, "<f4", N, N * K)
    sums = np.frombuffer(data, "<i4", N, N * K + 4 * N)
    factors = np.frombuffer(data, "<i2", N * K // G, N * K + 8 * N).reshape(K // G, N)
    _check_requant(codes, scales, w, scale, sums, factors)
    logical = np.frombuffer(data, "<f4", offset=N * K + 8 * N + factors.nbytes).reshape(N, K)
    np.testing.assert_array_equal(logical, w)


def _sum_and_abssum(paired, *, same_dst=False, dtype="int8"):
    @T.prim_func
    def kernel(W: T.Tensor((64, 256), dtype), Sums: T.Tensor((64,), "int32"), L1: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            w = T.alloc_shared((64, 256), dtype)
            s = T.alloc_shared((64,), "int32")
            a = T.alloc_shared((64,), "int32")
            T.annotate_layout({W: make_hvx_panel_layout(W, paired=paired)})
            T.copy(W, w)
            T.reduce_sum(w, s, dim=1)
            if same_dst:
                T.reduce_sum(w, s, dim=1, clear=False)
            else:
                T.reduce_abssum(w, a, dim=1)
            for j in T.Parallel(64):
                Sums[j] = s[j]
                L1[j] = a[j]

    return kernel


def _panel_sum_calls(src):
    return [line.strip() for line in src.splitlines() if "tl_panel_sum<" in line]


@pytest.mark.parametrize("paired", [False, True])
def test_adjacent_panel_sums_share_one_pass(paired):
    (call,) = _panel_sum_calls(_source(_sum_and_abssum(paired)))
    # dst, src, rows, cols, clear, absolute, then the second dst, clear, absolute.
    assert call.count(",") == 8 and "(bool)1, (bool)0," in call and call.endswith("(bool)1, (bool)1);")


def test_panel_sums_into_one_buffer_stay_separate():
    # The second sum accumulates onto the first one's result.
    assert len(_panel_sum_calls(_source(_sum_and_abssum(True, same_dst=True)))) == 2


def _map_and_sums(paired, dtype="int8", *, cols=256, partial=False, overwrite=False):
    """A byte map into a panel, then its sum (onto initial values) and its
    magnitude sum."""
    rows = 64

    @T.prim_func
    def kernel(
        A: T.Tensor((rows, cols), dtype),
        Initial: T.Tensor((rows,), "int32"),
        C: T.Tensor((rows, cols), dtype),
        Sums: T.Tensor((rows,), "int32"),
        L1: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(1):
            w = T.alloc_shared((rows, cols), dtype)
            s = T.alloc_shared((rows,), "int32")
            a = T.alloc_shared((rows,), "int32")
            T.annotate_layout({A: make_hvx_panel_layout(A, paired=paired), C: make_hvx_panel_layout(C, paired=paired)})
            T.copy(Initial, s)
            for r, c in T.Parallel(rows, cols // 2 if partial else cols):
                w[r, c] = A[r, c] ^ T.Cast(dtype, 0x55)
            if overwrite:
                w[0, 0] = T.Cast(dtype, 1)
            T.reduce_sum(w, s, dim=1, clear=False)
            T.reduce_abssum(w, a, dim=1)
            T.copy(w, C)
            for j in T.Parallel(rows):
                Sums[j] = s[j]
                L1[j] = a[j]

    return kernel


@pytest.mark.parametrize("paired", [False, True])
def test_panel_sums_ride_in_the_producing_map(paired):
    src = _source(_map_and_sums(paired))
    assert "tl_panel_sum_accumulate(" in src and "tl_panel_sum<" not in src


@pytest.mark.parametrize("case", ["partial", "overwrite"])
def test_panel_sums_of_a_partly_mapped_panel_stay_separate(case):
    # The map stores half of the panel, or a store follows it.
    src = _source(_map_and_sums(True, partial=case == "partial", overwrite=case == "overwrite"))
    assert "tl_panel_sum_accumulate(" not in src and len(_panel_sum_calls(src)) == 1


def _run_standalone(tmp_path, arch, sources, main, data):
    # Standalone simulator programs supply the VTCM arena and synchronous DMA.
    header = tmp_path / "tl_templates" / "hexagon" / "dma.h"
    header.parent.mkdir(parents=True, exist_ok=True)
    (header.parent / "vtcm.h").write_text("#pragma once\n")
    header.write_text("""
#pragma once
#include <string.h>
template<int D, int G> struct tl_hexagon_dma_async_context { int status = 0; };
template<class Q> int tl_hexagon_dma_async_submit(Q &, void *dst, const void *src,
    unsigned ds, unsigned ss, unsigned bytes, unsigned rows, int) {
  for (unsigned r = 0; r < rows; ++r)
    memcpy((char *)dst + r * ds, (const char *)src + r * ss, bytes);
  return 0;
}
template<class Q> int tl_hexagon_dma_async_commit(Q &) { return 0; }
template<class Q> int tl_hexagon_dma_async_wait(Q &, int) { return 0; }
""")
    cpp = tmp_path / "standalone.cc"
    cpp.write_text(
        """
#include <stdio.h>
#include <tl_templates/hexagon/common.h>
alignas(2048) static uint8_t arena[1 << 20];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_arena_bytes() { return sizeof(arena); }
static unsigned tl_vtcm_shared_high_water;
"""
        + "".join(sources)
        + main
    )
    exe = tmp_path / "standalone"
    flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
    src_dir = str(Path(__file__).resolve().parents[3] / "src")
    subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", str(tmp_path), "-I", src_dir, str(cpp), "-o", str(exe)],
        check=True,
        timeout=180,
    )
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.write_bytes(data)
    subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", str(exe), "--", str(inputs), str(outputs)],
        cwd=tmp_path,
        check=True,
        timeout=300,
    )
    return outputs.read_bytes()


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_fused_panel_sums_on_simulator(arch, paired, dtype, tmp_path):
    import tvm

    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    source = _source(_sum_and_abssum(paired, dtype=dtype), target=target)
    assert len(_panel_sum_calls(source)) == 1
    main = """
alignas(128) static int8_t w[64 * 256];
alignas(128) static int32_t sums[64], l1[64];
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(w, sizeof w, 1, in) != 1) return 2;
  if (kernel_kernel((decltype(&w[0]))w, sums, l1)) return 3;
  if (fwrite(sums, sizeof sums, 1, out) != 1 || fwrite(l1, sizeof l1, 1, out) != 1) return 4;
  return fclose(out);
}
""".replace("decltype(&w[0])", "uint8_t *" if dtype == "uint8" else "int8_t *")
    rng = torch.Generator().manual_seed(7)
    weights = torch.randint(-128, 128, (64, 256), dtype=torch.int8, generator=rng)
    weights[:, :4] = torch.tensor([-128, 127, 0, -1], dtype=torch.int8)
    weights[3] = -128
    weights = weights.to(getattr(torch, dtype))
    data = _run_standalone(tmp_path, arch, [source], main, pack_panel(weights, 8, paired=paired).numpy().tobytes())
    got = np.frombuffer(data, "<i4").reshape(2, 64)
    np.testing.assert_array_equal(got[0], weights.int().sum(1).numpy())
    np.testing.assert_array_equal(got[1], weights.int().abs().sum(1).numpy())


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize(
    "case", ["int4-high-bytes", "uint4-narrow", "int4-narrow-paired", "uint4-float", "int4-round", "uint4-round-paired"]
)
def test_widened_nibble_maps_on_simulator(arch, case, tmp_path):
    """Widened nibbles in each consumer: high bytes, a narrowing cast and a float cast."""
    import tvm

    rows, cols = 64, 128
    dtype = case.split("-")[0]
    paired = case.endswith("paired") or case.endswith("float")

    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), dtype), B: T.Tensor((cols // 8, rows), "int16"), C: T.Tensor((rows, cols), "int8")):
        with T.Kernel(1):
            T.annotate_layout({A: make_hvx_panel_layout(A), C: make_hvx_panel_layout(C, paired=paired)})
            for r, c in T.Parallel(rows, cols):
                v = T.Cast("int16", A[r, c])
                if case == "int4-high-bytes":
                    C[r, c] = T.Cast("int8", (v * B[c // 8, r] - T.int16(77)) >> 8)
                elif "round" in case:
                    C[r, c] = T.Cast("int8", (v * B[c // 8, r] + T.int16(128)) >> 8)
                elif case == "uint4-float":
                    C[r, c] = T.Cast("int8", T.Cast("float32", A[r, c]) * T.float32(-3) + T.Cast("float32", B[c // 8, r] % T.int16(5)))
                else:
                    C[r, c] = T.Cast("int8", (v ^ B[c // 8, r]) + v * T.int16(3))

    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    source = _source(kernel, target=target)
    assert "tl_hvx_load_widened_nibbles(" in source
    assert ("tl_hvx_mul_round_high_bytes" in source) == ("round" in case)
    main = f"""
alignas(128) static int8_t a[{rows * cols // 2}], c[{rows * cols}];
alignas(128) static int16_t b[{cols // 8 * rows}];
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(a, sizeof a, 1, in) != 1 || fread(b, sizeof b, 1, in) != 1) return 2;
  if (kernel_kernel(({"uint8_t" if dtype == "uint4" else "int8_t"} *)a, b, c)) return 3;
  if (fwrite(c, sizeof c, 1, out) != 1) return 4;
  return fclose(out);
}}
"""
    rng = np.random.default_rng(11)
    lo, hi = (-8, 8) if dtype == "int4" else (0, 16)
    codes = rng.integers(lo, hi, (rows, cols))
    factors = rng.integers(-4064, 4065, (cols // 8, rows)).astype(np.int16)
    if "round" in case:
        # Products that wrap int16, and the extreme factors.
        factors = rng.integers(-32768, 32768, (cols // 8, rows)).astype(np.int16)
        factors[0, :4] = [-32768, 32767, -1, 0]
    data = _run_standalone(tmp_path, arch, [source], main, pack_panel(torch.from_numpy(codes), 4).numpy().tobytes() + factors.tobytes())
    got = unpack_panel(torch.frombuffer(bytearray(data), dtype=torch.int8), (rows, cols), 8, signed=True, paired=paired).numpy()
    v = codes.astype(np.int16)
    f = factors.T.repeat(8, axis=1)
    if case == "int4-high-bytes":
        want = ((v * f - np.int16(77)) >> 8).astype(np.int8)
    elif "round" in case:
        # The int16 arithmetic of the kernel, which wraps.
        want = ((v * f + np.int16(128)) >> 8).astype(np.int8)
    elif case == "uint4-float":
        want = (codes.astype(np.float32) * np.float32(-3) + np.mod(f, 5).astype(np.float32)).astype(np.int8)
    else:
        want = ((v ^ f) + v * np.int16(3)).astype(np.int8)
    np.testing.assert_array_equal(got, want)


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_rounded_byte_products_on_simulator(arch, dtype, tmp_path):
    """Cast(int8, (int16(a) * b + 128) >> 8) for 8-bit a in plain row-major buffers."""
    import tvm

    rows, cols = 64, 128
    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    source = _source(_rounded_products(dtype, panel=False), target=target)
    assert "tl_hvx_mul_round_high_bytes<int8_t>(" in source
    ctype = "uint8_t" if dtype == "uint8" else "int8_t"
    main = f"""
alignas(128) static {ctype} a[{rows * cols}];
alignas(128) static int16_t b[{rows * cols}];
alignas(128) static int8_t c[{rows * cols}];
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(a, sizeof a, 1, in) != 1 || fread(b, sizeof b, 1, in) != 1) return 2;
  if (kernel_kernel(a, b, c)) return 3;
  if (fwrite(c, sizeof c, 1, out) != 1) return 4;
  return fclose(out);
}}
"""
    rng = np.random.default_rng(5)
    lo, hi = (-128, 128) if dtype == "int8" else (0, 256)
    a = rng.integers(lo, hi, (rows, cols)).astype(dtype)
    b = rng.integers(-32768, 32768, (rows, cols)).astype(np.int16)
    # The extremes of both operands, whose products wrap int16.
    a[0, :4] = [lo, hi - 1, lo, hi - 1]
    b[0, :4] = [-32768, -32768, 32767, 32767]
    data = _run_standalone(tmp_path, arch, [source], main, a.tobytes() + b.tobytes())
    got = np.frombuffer(data, np.int8).reshape(rows, cols)
    want = ((a.astype(np.int16) * b + np.int16(128)) >> 8).astype(np.int8)
    np.testing.assert_array_equal(got, want)


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_panel_sums_in_the_producing_map_on_simulator(arch, paired, dtype, tmp_path):
    import tvm

    rows, cols = 64, 256
    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    source = _source(_map_and_sums(paired, dtype), target=target)
    assert "tl_panel_sum_accumulate(" in source and "tl_panel_sum<" not in source
    ctype = "uint8_t" if dtype == "uint8" else "int8_t"
    main = f"""
alignas(128) static {ctype} a[{rows * cols}], c[{rows * cols}];
alignas(128) static int32_t initial[{rows}], sums[{rows}], l1[{rows}];
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(a, sizeof a, 1, in) != 1 || fread(initial, sizeof initial, 1, in) != 1) return 2;
  if (kernel_kernel(a, initial, c, sums, l1)) return 3;
  if (fwrite(c, sizeof c, 1, out) != 1 || fwrite(sums, sizeof sums, 1, out) != 1 || fwrite(l1, sizeof l1, 1, out) != 1) return 4;
  return fclose(out);
}}
"""
    rng = torch.Generator().manual_seed(11)
    codes = torch.randint(-128, 128, (rows, cols), dtype=torch.int8, generator=rng)
    # Bytes that map to the ends of both ranges: -128 and 127, 0 and 255.
    codes[:, :4] = torch.tensor([-128 ^ 0x55, 127 ^ 0x55, 0x55, -1 ^ 0x55], dtype=torch.int8)
    codes[5] = -128 ^ 0x55
    codes = codes.to(getattr(torch, dtype))
    initial = torch.arange(rows, dtype=torch.int32) * 1000 - 7
    data = _run_standalone(
        tmp_path, arch, [source], main, pack_panel(codes, 8, paired=paired).numpy().tobytes() + initial.numpy().tobytes()
    )
    mapped = codes ^ 0x55
    got = unpack_panel(
        torch.frombuffer(bytearray(data[: rows * cols]), dtype=getattr(torch, dtype)),
        (rows, cols),
        8,
        signed=dtype == "int8",
        paired=paired,
    )
    assert torch.equal(got.to(mapped.dtype), mapped)
    sums = np.frombuffer(data, "<i4", 2 * rows, rows * cols).reshape(2, rows)
    np.testing.assert_array_equal(sums[0], (mapped.int().sum(1) + initial).numpy())
    np.testing.assert_array_equal(sums[1], mapped.int().abs().sum(1).numpy())
