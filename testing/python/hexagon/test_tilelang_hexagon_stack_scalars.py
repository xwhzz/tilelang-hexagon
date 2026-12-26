"""Small shared buffers that the scalar core reads stay on the stack, out of VTCM.

A scalar load of VTCM stalls for tens of cycles (``KeepScalarBuffersOnStack``).
A buffer moves only when it qualifies: one tile program's, small, read as a
scalar, and only accessed element by element or through a helper that works
on any memory. Each test below breaks one condition and checks that the
buffer stays in the arena.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import tilelang
import tilelang.hexagon.transform as hexagon_transform
from tilelang import tvm
from tilelang.hexagon import language as T
from tilelang.hexagon.transform import KeepScalarBuffersOnStack

ROOT = Path(__file__).resolve().parents[3]
SIMULATOR = pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="set TL_HEXAGON_SIMULATOR_TEST=1 to run the Hexagon SDK simulator"
)
R, N = 8, 256


def _source(kernel, arch="v79"):
    # Not lower_kernels: its cache of lowered sources would not see the
    # tests that change the pass's limits.
    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    with target, tvm.transform.PassContext(opt_level=3):
        return str(tilelang.lower(kernel, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


def _on_stack(source, name):
    return re.search(rf"\b\w+ {name}\[\d+\] __attribute__\(\(aligned\(128\)\)\);", source) is not None


def _in_arena(source, name):
    # One of several arena buffers, or the arena's only buffer.
    view = rf"void\* {name} = (tl_exclusive\()?\(\(void\*\)\(\(char\*\)buf_dyn_shmem \+ \d+\)\)"
    whole = rf"\w+\* {name} = \(\w+\*\)\(?(tl_vtcm_arena\(\)|tl_arena)"
    return re.search(view, source) is not None or re.search(whole, source) is not None


def _kernel(workers=1):
    """Row peaks (a reduction result) and flags (stored by a map) that a row
    loop reads as scalars, next to a tile that stays in VTCM."""

    @T.prim_func
    def kernel(X: T.Tensor((workers, R, N), "float32"), Y: T.Tensor((workers, R, N), "float32"), P: T.Tensor((workers, R), "float32")):
        with T.Kernel(workers, num_workers=workers) as w:
            x = T.alloc_shared((R, N), "float32")
            peak = T.alloc_shared((R,), "float32")
            flag = T.alloc_shared((R,), "int32")
            T.copy(X[w, :, :], x)
            T.reduce_absmax(x, peak, dim=1)
            for i in T.Parallel(R):
                flag[i] = T.Select(peak[i] > 1, 1, 0)
            for i in T.serial(R):
                P[w, i] = peak[i]
                if flag[i] > 0:
                    for j in T.Parallel(N):
                        x[i, j] = x[i, j] * T.float32(0.5)
            T.copy(x, Y[w, :, :])

    return kernel


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_scalar_read_buffers_move_to_the_stack(arch):
    source = _source(_kernel(), arch)
    for name in ("peak", "flag"):
        assert _on_stack(source, name) and not _in_arena(source, name), source
    # The tile is large and read as vectors: it stays in VTCM.
    assert _in_arena(source, "x"), source
    # The reduction helper writes the stack array.
    assert "tl_hvx_reduce_rows<TL_REDUCE_ABSMAX, float, true>((&(peak[0]))" in source, source


def test_worker_buffers_move_to_each_workers_stack():
    source = _source(_kernel(workers=2))
    assert "tl_parallel_for" in source or "parallel_for" in source, source
    assert _on_stack(source, "peak") and _on_stack(source, "flag"), source
    # Declared inside the worker's lambda: one copy a worker.
    lambda_at = source.index("[&](")
    assert source.index("peak[8]") > lambda_at and source.index("flag[8]") > lambda_at


def test_a_buffer_read_only_as_vectors_stays_in_vtcm():
    @T.prim_func
    def kernel(X: T.Tensor((R, N), "float32"), S: T.Tensor((32,), "float32"), Y: T.Tensor((R, N), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((R, N), "float32")
            scale = T.alloc_shared((32,), "float32")
            T.copy(X, x)
            T.copy(S, scale)
            for i, j in T.Parallel(R, N):
                x[i, j] = x[i, j] * scale[j % 32]
            T.copy(x, Y)

    source = _source(kernel)
    assert _in_arena(source, "scale") and not _on_stack(source, "scale"), source


def _scalar_reader(size, dma=False, view=False, stride=5):
    # Strides two through four become vector field loads. Keep a
    # genuinely scalar reader for the size, DMA and alias checks.
    @T.prim_func
    def kernel(A: T.Tensor((size,), "float32"), B: T.Tensor((R,), "float32")):
        with T.Kernel(1):
            buf = T.alloc_shared((size,), "float32")
            if dma:
                T.dma_copy(A, buf)
                T.dma_wait()
            else:
                T.copy(A, buf)
            if view:
                alias = T.make_tensor_from_addr(T.address_of(buf[0]), (size,), "float32", storage_scope="shared.dyn")
                # Read as scalars directly too: only the view keeps it in VTCM.
                for i in T.serial(R):
                    B[i] = alias[i * stride] + buf[i * stride + 1]
            else:
                for i in T.serial(R):
                    B[i] = buf[i * stride]

    return kernel


def test_a_stride_three_vector_read_stays_in_vtcm():
    source = _source(_scalar_reader(64, stride=3))
    assert "tl_hvx_load_lanes" in source and "__builtin_shufflevector" in source, source
    assert _in_arena(source, "buf") and not _on_stack(source, "buf"), source


def test_a_small_scalar_read_buffer_moves():
    source = _source(_scalar_reader(64))
    assert _on_stack(source, "buf") and not _in_arena(source, "buf"), source


def test_a_buffer_over_the_size_cap_stays_in_vtcm():
    # 1 KiB moves; one more vector does not.
    assert _on_stack(_source(_scalar_reader(256)), "buf")
    source = _source(_scalar_reader(288))
    assert _in_arena(source, "buf") and not _on_stack(source, "buf"), source


def test_a_dma_buffer_stays_in_vtcm():
    source = _source(_scalar_reader(64, dma=True))
    assert re.search(r"tl_hexagon_dma_\w*submit\(", source), source
    assert _in_arena(source, "buf") and not _on_stack(source, "buf"), source


def test_a_viewed_buffer_stays_in_vtcm():
    source = _source(_scalar_reader(64, view=True))
    assert _in_arena(source, "buf") and not _on_stack(source, "buf"), source


def test_a_buffer_shared_by_the_programs_stays_in_vtcm():
    @T.prim_func
    def kernel(A: T.Tensor((2, 32), "float32"), B: T.Tensor((2, R), "float32")):
        grid = T.alloc_global((32,), "float32", scope="global.vtcm")
        with T.Kernel(2, num_workers=2) as w:
            for i in T.Parallel(32):
                grid[i] = A[w, i]
            T.sync_grid()
            for i in T.serial(R):
                B[w, i] = grid[i]

    source = _source(kernel)
    assert not _on_stack(source, "grid"), source


def test_an_hmx_operand_stays_in_vtcm(monkeypatch):
    # HMX operands are whole 2 KiB tiles, over the default cap: raise the cap
    # so that only their HMX use keeps them in VTCM.
    uncapped = KeepScalarBuffersOnStack(max_bytes=1 << 20, budget_bytes=1 << 20)
    monkeypatch.setattr(hexagon_transform, "KeepScalarBuffersOnStack", lambda: uncapped)

    @T.prim_func
    def kernel(
        A: T.Tensor((32, 32), "float16"), B: T.Tensor((32, 32), "float16"), C: T.Tensor((32, 32), "float32"), D: T.Tensor((32,), "float32")
    ):
        with T.Kernel(1):
            a = T.alloc_shared((32, 32), "float16")
            b = T.alloc_shared((32, 32), "float16")
            c = T.alloc_shared((32, 32), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, clear_accum=True)
            for i in T.serial(32):
                D[i] = T.Cast("float32", a[i, 0]) + T.Cast("float32", b[0, i])
            T.copy(c, C)

    source = _source(kernel)
    assert "tl_hexagon_hmx_gemm" in source, source
    for name in ("a", "b"):
        assert _in_arena(source, name) and not _on_stack(source, name), source


def test_the_stack_budget_takes_the_smallest_buffers_first(monkeypatch):
    monkeypatch.setattr(hexagon_transform, "KeepScalarBuffersOnStack", lambda: KeepScalarBuffersOnStack(budget_bytes=384))

    @T.prim_func
    def kernel(A: T.Tensor((32,), "float32"), B: T.Tensor((R,), "float32")):
        with T.Kernel(1):
            big = T.alloc_shared((64,), "float32")  # 256 bytes
            s1 = T.alloc_shared((8,), "float32")  # 128 bytes on the stack
            s2 = T.alloc_shared((8,), "float32")
            for i in T.Parallel(64):
                big[i] = A[i % 32]
            for i in T.Parallel(8):
                s1[i] = A[i] + 1
                s2[i] = A[i] + 2
            for i in T.serial(R):
                B[i] = big[i * 7] + s1[i] + s2[i]

    source = _source(kernel)
    assert _on_stack(source, "s1") and _on_stack(source, "s2"), source
    assert _in_arena(source, "big") and not _on_stack(source, "big"), source


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_stack_buffers_compute_the_same_values(tmp_path, arch):
    from test_tilelang_hexagon_dequant_sim import _tool

    workers = 1
    source = _source(_kernel(workers), arch)
    assert _on_stack(source, "peak") and _on_stack(source, "flag")
    header = tmp_path / "tl_templates/hexagon/vtcm.h"
    header.parent.mkdir(parents=True)
    header.write_text("#pragma once\n")
    driver = tmp_path / "stack.cc"
    driver.write_text(
        """
#include <cstdio>
#include <tl_templates/hexagon/common.h>
alignas(2048) static uint8_t arena[65536];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_arena_bytes() { return sizeof(arena); }
static unsigned tl_vtcm_shared_high_water;
"""
        + source
        + f"""
alignas(128) static float x[{R * N}], y[{R * N}], p[{R}];
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (argc != 3 || !in || !out || fread(x, sizeof x, 1, in) != 1) return 1;
  if (kernel_kernel(x, y, p) || fwrite(y, sizeof y, 1, out) != 1 || fwrite(p, sizeof p, 1, out) != 1) return 2;
  return fclose(out);
}}
"""
    )
    exe = tmp_path / "stack"
    flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
    compiler = [_tool("hexagon-clang++"), f"-m{arch}", *flags]
    subprocess.run([*compiler, "-I", tmp_path, "-I", ROOT / "src", driver, "-o", exe], check=True, timeout=180)
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((R, N)) * 0.4).astype(np.float32)
    x[1, 7] = -3.0  # rows 1 and 5 have peaks over 1
    x[5, 200] = 2.5
    (tmp_path / "inputs").write_bytes(x.tobytes())
    subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", "inputs", "outputs"], cwd=tmp_path, check=True, timeout=180
    )
    got = np.frombuffer((tmp_path / "outputs").read_bytes(), np.float32)
    peak = np.abs(x).max(axis=1)
    expected = np.where((peak > 1)[:, None], x * np.float32(0.5), x)
    np.testing.assert_array_equal(got[: R * N].reshape(R, N), expected)
    np.testing.assert_array_equal(got[R * N :], peak)


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
@pytest.mark.parametrize("workers", [1, 2])
def test_stack_buffers_on_device(workers):
    import torch

    kernel = tilelang.compile(_kernel(workers), out_idx=[1, 2], target="hexagon")
    try:
        assert _on_stack(kernel.get_kernel_source(), "peak")
        x = torch.randn((workers, R, N), generator=torch.Generator().manual_seed(7)) * 0.4
        x[:, 1, 7] = -3.0
        x[-1, 5, 200] = 2.5
        y, p = kernel(x)
        peak = x.abs().amax(dim=2)
        expected = torch.where((peak > 1)[:, :, None], x * 0.5, x)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        torch.testing.assert_close(p, peak, rtol=0, atol=0)
    finally:
        kernel.adapter.close()
