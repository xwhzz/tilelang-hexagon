"""MergeBroadcastStrips: the column tiles of a row of Crouton tiles broadcast
the same rows' scalars, so they share one register load and one row loop."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import tilelang
from tilelang import tvm
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout

R = C = 128
LAYOUTS = {"activation": make_hmx_activation_layout, "weight": make_hmx_weight_layout}


def _source(func, arch="v79", merge=True):
    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    import tilelang.hexagon.transform as transform

    saved = transform.MergeBroadcastStrips
    if not merge:
        transform.MergeBroadcastStrips = lambda: lambda mod: mod
    try:
        with target, tvm.transform.PassContext(opt_level=3):
            return str(tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)
    finally:
        transform.MergeBroadcastStrips = saved


def _exp_map(layout="activation", dtype="float16", columns=False):
    """p = exp2(s - m[i]) (+ c[j]) over a Crouton matrix."""

    @T.prim_func
    def kernel(S: T.Tensor((R, C), dtype), M: T.Tensor((R,), dtype), Cv: T.Tensor((C,), dtype), P: T.Tensor((R, C), dtype)):
        with T.Kernel(1):
            s = T.alloc_shared((R, C), dtype)
            p = T.alloc_shared((R, C), dtype)
            m = T.alloc_shared((R,), dtype)
            c = T.alloc_shared((C,), dtype)
            T.annotate_layout({s: LAYOUTS[layout](s), p: LAYOUTS[layout](p)})
            T.copy(S, s)
            T.copy(M, m)
            T.copy(Cv, c)
            for i, j in T.Parallel(R, C):
                if columns:
                    p[i, j] = T.exp2(s[i, j] - m[i]) + c[j]
                else:
                    p[i, j] = T.exp2(s[i, j] - m[i])
            T.copy(p, P)

    return kernel


def test_column_tiles_share_one_row_loop():
    source = _source(_exp_map())
    # One register of m per row of four tiles, one loop over their 64 row pairs.
    assert re.search(r"half64 m_lanes = tl_hvx_load_lanes<64>\(\(&\(\(\(half\*\)m\)\[\(\w+ \* 32\)\]\)\), 32\);", source), source
    assert re.search(r"for \(int32_t \w+ = 0; \w+ < 64; \+\+\w+\)", source)
    # Row pair v of m's 16 row pairs repeated over the register: no v % 16.
    assert re.search(r"tl_hvx_broadcast_lane<64, 2>\(tl_hvx_broadcast_lane<64, 32>\(m_lanes, 0\), \w+\)", source), source
    assert "& 15" not in source
    assert "< 16; ++j_lane)" not in source


def test_column_scalars_keep_one_loop_per_tile():
    # c[j] differs between the column tiles: each keeps its row loop.
    source = _source(_exp_map(columns=True))
    assert "j_lane < 16;" in source


def test_column_tile_order_keeps_one_loop_per_tile():
    # In a weight layout consecutive tiles are in different rows of tiles.
    source = _source(_exp_map("weight"))
    assert "j_lane < 16;" in source


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize(
    "layout,dtype,columns", [("activation", "float16", False), ("activation", "float32", False), ("activation", "float16", True)]
)
def test_merged_strips_compute_the_same_values_on_simulator(arch, layout, dtype, columns, tmp_path):
    from test_tilelang_hexagon_convert_sim import _tool

    ctype = "__fp16" if dtype == "float16" else "float"
    prelude = """
#include <stdio.h>
#include <hexagon_standalone.h>
alignas(2048) static uint8_t arena[1 << 18];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_shared_high_water;
"""
    sources = []
    for merge in (False, True):
        source = _source(_exp_map(layout, dtype, columns), arch, merge).replace("#include <tl_templates/hexagon/vtcm.h>", "")
        sources.append(source.replace("kernel_kernel(", f"kernel_{int(merge)}("))
    assert sources[0] != sources[1] or columns
    main = f"""
alignas(128) static {ctype} S[{R * C}], M[{R}], Cv[{C}], P0[{R * C}], P1[{R * C}];
int main(int argc, char **argv) {{
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 2;
  if (fread(S, sizeof(S), 1, in) != 1 || fread(M, sizeof(M), 1, in) != 1 || fread(Cv, sizeof(Cv), 1, in) != 1) return 3;
  if (kernel_0(S, M, Cv, P0) || kernel_1(S, M, Cv, P1)) return 4;
  if (fwrite(P0, sizeof(P0), 1, out) != 1 || fwrite(P1, sizeof(P1), 1, out) != 1) return 5;
  fclose(in); return fclose(out);
}}
"""
    # One static arena and its high-water mark for both kernels.
    second = re.sub(r"\n#include[^\n]*", "", sources[1])
    program, executable, inputs, output = (tmp_path / n for n in ("map.cc", "map", "input.bin", "output.bin"))
    program.write_text(prelude + sources[0] + second + main)
    rng = np.random.default_rng(6)
    np_dtype = np.float16 if dtype == "float16" else np.float32
    s = rng.uniform(-20, 4, (R, C)).astype(np_dtype)
    m = rng.uniform(-2, 2, R).astype(np_dtype)
    c = rng.uniform(-1, 1, C).astype(np_dtype)
    inputs.write_bytes(s.tobytes() + m.tobytes() + c.tobytes())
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
    both = np.frombuffer(output.read_bytes(), np.uint16 if dtype == "float16" else np.uint32).reshape(2, R, C)
    np.testing.assert_array_equal(both[1], both[0])
    # And they are exp2(s - m) (+ c), within the fast exp2's error.
    expected = np.exp2(s.astype(np.float64) - m[:, None]) + (c[None, :] if columns else 0)
    actual = both[1].view(np_dtype).astype(np.float64)
    np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=3e-3)
