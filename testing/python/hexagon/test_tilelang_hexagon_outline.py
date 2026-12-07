"""A compute nest marked ``hexagon.outline`` prints as a noinline function.

The function takes what the nest uses as parameters: scalars by value, the
pointers that are objects of their own as ``__restrict__`` parameters, and the
pointers formed from others again inside, from those others. The marker does
not change the lowering: with the outlining disabled (or no marker) the source
is the same.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import tilelang
from tilelang import tvm
from tilelang.hexagon import language as T
from tvm import tirx

ROOT = Path(__file__).resolve().parents[3]
SIMULATOR = pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="set TL_HEXAGON_SIMULATOR_TEST=1 to run the Hexagon SDK simulator"
)
OUTLINE = "hexagon.outline"
R, N = 8, 256
FUNCTION = re.compile(r"^static __attribute__\(\(noinline\)\) (?:TL_HEXAGON_IEEE_ARITHMETIC )?void (\w+)\((.*?)\) \{$", re.M)


def _target(arch):
    return tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})


def _source(kernel, arch="v79", **config):
    with _target(arch), tvm.transform.PassContext(opt_level=3, config={"tl.enable_fast_math": True, **config}):
        return str(tilelang.lower(kernel, target=_target(arch), enable_host_codegen=False, enable_device_compile=False).kernel_source)


def _body(source, start):
    opening = source.index("{", start)
    depth, end = 1, opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[opening + 1 : end - 1]


def _kernel(workers=None, mark=True):
    """An RMS norm, an int8 code and a gated half map of rows: the norm's
    scaling map and the row loop of the codes are marked."""
    marker = {OUTLINE: 1} if mark else None
    programs = workers or 1

    @T.prim_func
    def kernel(
        X: T.Tensor((programs, R, N), "float32"),
        W: T.Tensor((N,), "float32"),
        Q: T.Tensor((programs, R, N), "uint8"),
        H: T.Tensor((programs, R, N), "float16"),
    ):
        with T.Kernel(programs, num_workers=workers) as p:
            x = T.alloc_shared((R, N), "float32")
            weight = T.alloc_shared((N,), "float32")
            rows = T.alloc_shared((R, N), "float32")
            stats = T.alloc_shared((R,), "float32")
            q = T.alloc_shared((R, N), "uint8")
            h = T.alloc_shared((R, N), "float16")
            T.copy(X[p, :, :], x)
            T.copy(W, weight)
            for i, k in T.Parallel(R, N):
                rows[i, k] = x[i, k] * x[i, k]
            T.reduce_sum(rows, stats, dim=1)
            for i, k in T.Parallel(R, N, annotations=marker):
                rows[i, k] = x[i, k] * T.rsqrt(stats[i] * T.float32(1 / N) + T.float32(1e-6)) * weight[k]
            for i in T.serial(R, annotations=marker):
                for k in T.Parallel(N):
                    v = rows[i, k] * T.float32(16)
                    rounded = T.Cast("int32", v + T.Select(v < 0, T.float32(-0.5), T.float32(0.5)))
                    q[i, k] = T.Cast("uint8", T.min(T.max(rounded, -127), 127) + 128)
                    g = T.Cast("float16", rows[i, k])
                    h[i, k] = g * T.sigmoid(g)
            T.copy(q, Q[p, :, :])
            T.copy(h, H[p, :, :])

    return kernel


@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("workers", [None, 2])
def test_marked_nests_print_as_functions(arch, workers):
    source = _source(_kernel(workers), arch)
    functions = FUNCTION.findall(source)
    assert len(functions) == 2, source
    kernel = source.index("int32_t kernel_kernel(")
    for name, params in functions:
        assert name.startswith("kernel_kernel_"), name
        # Defined before the kernel, called once from it, with no closure.
        assert source.index(f"void {name}(") < kernel
        assert len(re.findall(rf"\b{name}\(", source[kernel:])) == 1, source
        body = _body(source, source.index(f"void {name}("))
        assert "for (" in body and "tl_exclusive(" not in body and "tl_escape(" not in body, body
        assert "[&]" not in body and "tl_dma" not in body, body
        # The program's exclusive buffers are restrict; only the arena, which
        # the views that are not exclusive are formed from, is not.
        pointers = [p for p in params.split(", ") if "*" in p]
        assert any("__restrict__" in p for p in pointers), params
        assert all("__restrict__" in p or "buf_dyn_shmem" in p for p in pointers), params
    if workers:
        lambda_body = _body(source, source.index("[&]("))
        for name, _ in functions:
            assert re.search(rf"\b{name}\(", lambda_body), lambda_body


@pytest.mark.parametrize("workers", [None, 2])
def test_the_marker_does_not_change_the_lowering(workers):
    marked = _source(_kernel(workers), **{"tl.hexagon_disable_outline": True})
    plain = _source(_kernel(workers, mark=False))
    assert marked == plain
    assert "noinline" not in plain


def _direct(marked=True):
    """A loop that stores through a pointer formed from a parameter, with a
    scalar parameter in its index."""
    data = tirx.decl_buffer((1024,), "float32", name="data")
    slot = tirx.Var("slot", "int32")
    view = tirx.Var("view", tvm.ir.PointerType(tvm.ir.PrimType("float32")))
    half = tirx.decl_buffer((512,), "float32", name="half", data=view)
    column = tirx.Var("column", "int32")
    ramp = tirx.Ramp(slot * 128 + column * 32, 1, 32)
    store = tirx.BufferStore(half, tirx.BufferLoad(half, [ramp]) * tirx.Broadcast(tirx.FloatImm("float32", 2), 32), [ramp])
    loop = tirx.For(column, 0, 4, tirx.ForKind.SERIAL, store, annotations={OUTLINE: 1} if marked else None)
    offset = tirx.call_intrin("handle", "tirx.handle_add_byte_offset", data.data, 2048)
    body = tirx.SeqStmt([tirx.Bind(view, offset), loop])
    return tirx.PrimFunc([data.data, slot], body).with_attr("global_symbol", "direct").with_attr("tirx.noalias", True)


def test_formed_pointers_are_formed_in_the_function():
    build = tvm.get_global_func("target.build.tilelang_hexagon")
    source = build(tvm.IRModule({"direct": _direct()}), _target("v79")).inspect_source()
    ((name, params),) = FUNCTION.findall(source)
    # The parameter pointer is restrict, the scalar by value; `view` is not a
    # parameter but formed from the parameter again.
    assert re.fullmatch(r"float\* __restrict__ data\w*, int32_t slot\w*", params), params
    body = _body(source, source.index(f"void {name}("))
    assert re.search(r"\bview\w* = \(float\*\)\(?.*\bdata\w*", body), body
    assert re.search(rf"\b{name}\(\(float\*\)data, slot\);", source), source


def test_a_marked_loop_must_be_a_compute_nest():
    @T.prim_func
    def kernel(X: T.Tensor((4, N), "float32"), Y: T.Tensor((4, N), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((N,), "float32")
            for i in T.serial(4, annotations={OUTLINE: 1}):
                T.dma_copy(X[i, :], x)
                for k in T.Parallel(N):
                    x[k] = x[k] * T.float32(2)
                T.dma_copy(x, Y[i, :])

    with pytest.raises(Exception, match="is marked hexagon.outline but is not a compute nest"):
        _source(kernel)


def _run(tmp_path, source, arch, x, w):
    from test_tilelang_hexagon_dequant_sim import _tool

    header = tmp_path / "tl_templates/hexagon/vtcm.h"
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text("#pragma once\n")
    driver = tmp_path / "outline.cc"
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
alignas(128) static float x[{R * N}], w[{N}];
alignas(128) static uint8_t q[{R * N}];
alignas(128) static __fp16 h[{R * N}];
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (argc != 3 || !in || !out || fread(x, sizeof x, 1, in) != 1 || fread(w, sizeof w, 1, in) != 1) return 1;
  if (kernel_kernel(x, w, q, (half *)h) || fwrite(q, sizeof q, 1, out) != 1 || fwrite(h, sizeof h, 1, out) != 1) return 2;
  return fclose(out);
}}
"""
    )
    exe = tmp_path / "outline"
    flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
    subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", tmp_path, "-I", ROOT / "src", driver, "-o", exe], check=True, timeout=180
    )
    (tmp_path / "inputs").write_bytes(x.tobytes() + w.tobytes())
    subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", "inputs", "outputs"], cwd=tmp_path, check=True, timeout=180
    )
    raw = (tmp_path / "outputs").read_bytes()
    return np.frombuffer(raw[: R * N], np.uint8).reshape(R, N), np.frombuffer(raw[R * N :], np.float16).reshape(R, N)


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_outlined_nests_compute_the_same_values(tmp_path, arch):
    rng = np.random.default_rng(5)
    x = (rng.standard_normal((R, N)) * 0.5).astype(np.float32)
    w = (rng.uniform(0.5, 1.5, N)).astype(np.float32)
    outlined = _source(_kernel(), arch)
    inline = _source(_kernel(), arch, **{"tl.hexagon_disable_outline": True})
    assert "noinline" in outlined and "noinline" not in inline
    q, h = _run(tmp_path / "outlined", outlined, arch, x, w)
    q_inline, h_inline = _run(tmp_path / "inline", inline, arch, x, w)
    # Bit-identical to the same nests printed in place.
    np.testing.assert_array_equal(q, q_inline)
    np.testing.assert_array_equal(h.view(np.uint16), h_inline.view(np.uint16))
    # And close to the reference (fast rsqrt and sigmoid).
    rows = x / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-6) * w
    codes = np.clip(np.trunc(rows * 16 + np.where(rows < 0, -0.5, 0.5)), -127, 127) + 128
    assert np.abs(q.astype(np.int32) - codes.astype(np.int32)).max() <= 1
    gated = rows / (1 + np.exp(-rows))
    np.testing.assert_allclose(h.astype(np.float32), gated, rtol=2e-2, atol=2e-2)
