"""UnswitchInvariantSelects: a row loop whose vector select picks on a scalar
fixed for the loop becomes one loop per value, without a branch inside."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import tilelang
from tilelang import tvm
from tilelang.hexagon import language as T

R = B = 64


def _source(func, arch="v79"):
    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    with target, tvm.transform.PassContext(opt_level=3):
        return str(tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


def _accumulate(condition="part"):
    """acc = q * s[i] * w[j], or acc + that: a partial sum of an int GEMM epilogue."""

    @T.prim_func
    def kernel(
        q: T.Tensor((R, B), "int16"),
        s: T.Tensor((R,), "float32"),
        w: T.Tensor((B,), "float32"),
        acc: T.Tensor((R, B), "float32"),
        part: T.int32,
        last: T.int32,
    ):
        with T.Kernel(1):
            for i in T.serial(R, annotations={"hexagon.unroll_count": 4}):
                for j in T.Parallel(B):
                    v = T.Cast("float32", q[i, j]) * s[i] * w[j]
                    if condition == "part":
                        acc[i, j] = T.if_then_else(part == 0, v, acc[i, j] + v)
                    elif condition == "two":
                        total = T.if_then_else(part == 0, v, acc[i, j] + v)
                        acc[i, j] = T.if_then_else(last == 1, total * T.float32(0.5), total)
                    elif condition == "row":
                        acc[i, j] = T.if_then_else(i < part, v, acc[i, j] + v)
                    elif condition == "written":
                        # Reads the buffer the loop writes: not invariant.
                        acc[i, j] = T.if_then_else(acc[0, 0] > T.float32(0), v, acc[i, j] + v)
                    else:
                        # Reads memory: a view may share bytes with acc.
                        acc[i, j] = T.if_then_else(s[0] > T.float32(0), v, acc[i, j] + v)

    return kernel


def _row_loops(source):
    """The bodies of the row loops, each up to the next row loop or the end."""
    return re.split(r"for \(int32_t i_lane\w* = 0;", source)[1:]


def test_invariant_select_becomes_one_loop_per_value():
    source = _source(_accumulate())
    assert re.search(r"if \(\(?part == 0\)?\)", source)
    loops = _row_loops(source)
    assert len(loops) == 2
    assert not any(" ? " in body for body in loops)
    # Each version keeps only its arm: one adds the accumulator, one does not.
    assert sum("acc_local_cast + 0) +" in body or "acc_row" in body.split(") = ", 1)[-1] for body in loops) >= 1


def test_two_conditions_give_four_versions():
    loops = _row_loops(_source(_accumulate("two")))
    assert len(loops) == 4
    assert not any(" ? " in body for body in loops)


@pytest.mark.parametrize("condition", ["row", "written", "loaded"])
def test_varying_conditions_stay_selects(condition):
    loops = _row_loops(_source(_accumulate(condition)))
    assert len(loops) == 1
    assert " ? " in loops[0]


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_unswitched_accumulation_matches_numpy_on_simulator(arch, tmp_path):
    from test_tilelang_hexagon_convert_sim import _tool

    source = _source(_accumulate("two"), arch).replace("#include <tl_templates/hexagon/vtcm.h>", "")
    prelude = """
#include <stdio.h>
#include <hexagon_standalone.h>
alignas(2048) static uint8_t arena[4096];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_shared_high_water;
"""
    main = """
alignas(128) static int16_t Q[64 * 64];
alignas(128) static float S[64], W[64], A[64 * 64];
int main(int argc, char **argv) {
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 2;
  if (fread(Q, sizeof(Q), 1, in) != 1 || fread(S, sizeof(S), 1, in) != 1 || fread(W, sizeof(W), 1, in) != 1) return 3;
  for (int part = 0; part < 3; ++part)
    if (kernel_kernel(Q, S, W, A, part, part == 2)) return 4;
  if (fwrite(A, sizeof(A), 1, out) != 1) return 5;
  fclose(in); return fclose(out);
}
"""
    program, executable, inputs, output = (tmp_path / n for n in ("map.cc", "map", "input.bin", "output.bin"))
    program.write_text(prelude + source + main)
    rng = np.random.default_rng(4)
    q = rng.integers(-30000, 30000, (R, B), dtype=np.int16)
    s = rng.uniform(1e-3, 1e-2, R).astype(np.float32)
    w = rng.uniform(1e-3, 1e-2, B).astype(np.float32)
    inputs.write_bytes(q.tobytes() + s.tobytes() + w.tobytes())
    root = Path(__file__).resolve().parents[3]
    flags = ["-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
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
    v = q.astype(np.float32) * s[:, None] * w[None, :]
    expected = (v + v + v) * np.float32(0.5)
    np.testing.assert_allclose(np.frombuffer(output.read_bytes(), np.float32).reshape(R, B), expected, rtol=1e-5, atol=1e-6)


def test_view_declared_in_the_loop_is_declared_once_per_version():
    # The view of `raw` is used only in the row loop, so its declaration lands
    # in the loop body: each version of the loop declares a Buffer of its own,
    # or the function is not SSA ("buffer acc has already been defined").
    @T.prim_func
    def kernel(q: T.Tensor((R, B), "float16"), out: T.Tensor((R, B), "float16"), part: T.int32):
        with T.Kernel(1):
            raw = T.alloc_shared((R * B * 2,), "uint8")
            acc = T.Tensor((R, B), "float16", data=raw.data, scope="shared.dyn")
            for i in T.serial(R):
                for j in T.Parallel(B):
                    acc[i, j] = T.if_then_else(part == 0, q[i, j], acc[i, j] + q[i, j])
                    out[i, j] = acc[i, j]

    source = _source(kernel)
    assert re.search(r"if \(\(?part == 0\)?\)", source)
    assert source.count("for (int32_t i") == 2
    assert " ? " not in source
