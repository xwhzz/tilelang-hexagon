"""NarrowLaneCompares: a vector map that compares its lane indices with a
scalar bound (a causal mask) compares in int16 lanes, with the same result."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import tilelang
from tilelang import tvm
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout

R = C = 128
NEG = -65504.0


def _source(func, arch="v79"):
    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    with target, tvm.transform.PassContext(opt_level=3):
        return str(tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


def _mask(layout="crouton", dtype="float16", cond="causal"):
    """s[i, j] where key kb * C + j is visible to row base + i, else NEG."""

    @T.prim_func
    def kernel(S: T.Tensor((R, C), dtype), O: T.Tensor((R, C), dtype), kb: T.int32, base: T.int32):
        with T.Kernel(1):
            s = T.alloc_shared((R, C), dtype)
            if layout == "crouton":
                T.annotate_layout({s: make_hmx_activation_layout(s)})
            T.copy(S, s)
            for i, j in T.Parallel(R, C):
                if cond == "causal":
                    keep = kb * C + j <= base + i
                elif cond == "scaled":
                    # The lane part of j * kb depends on kb: not constant.
                    keep = j * kb <= base + i
                elif cond == "wide":
                    # Lanes 2048 apart: past int16.
                    keep = j * 2048 <= base + i
                else:
                    keep = kb * C + j != base + i
                s[i, j] = T.if_then_else(keep, s[i, j], T.Cast(dtype, NEG))
            T.copy(s, O)

    return kernel


@pytest.mark.parametrize("layout", ["crouton", "rows"])
def test_lane_compares_narrow_to_int16(layout):
    source = _source(_mask(layout))
    assert "(int16_t64)" in source
    assert not re.search(r"\(int32_t64\)\(\(\(kb", source)
    # The bound clamps in int64, once per vector.
    assert "int64_t" in source


@pytest.mark.parametrize("cond", ["scaled", "wide"])
def test_other_compares_keep_their_lanes(cond):
    source = _source(_mask(cond=cond))
    assert "(int16_t64)" not in source


def test_fp32_selects_keep_int32_lanes():
    # 32 lanes of int32 are one register already.
    source = _source(_mask("rows", "float32"))
    assert "(int16_t" not in source


SIMULATOR = pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")

# (kb, base): the diagonal, partial and empty blocks, and bounds past int16
# on either side.
CASES = [(0, 0), (1, 100), (2, 256), (1, 0), (0, 127), (3, 200), (0, -40000), (0, 40000), (300, 5), (7, 2**30)]


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("layout,cond", [("crouton", "causal"), ("rows", "causal"), ("crouton", "ne")])
def test_narrowed_masks_match_numpy_on_simulator(arch, layout, cond, tmp_path):
    from test_tilelang_hexagon_convert_sim import _tool

    source = _source(_mask(layout, cond=cond), arch).replace("#include <tl_templates/hexagon/vtcm.h>", "")
    assert "(int16_t64)" in source
    prelude = """
#include <stdio.h>
#include <hexagon_standalone.h>
alignas(2048) static uint8_t arena[65536];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_shared_high_water;
"""
    main = f"""
alignas(128) static __fp16 S[{R * C}], O[{R * C}];
int main(int argc, char **argv) {{
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  static const int cases[][2] = {{{", ".join(f"{{{kb}, {base}}}" for kb, base in CASES)}}};
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 2;
  if (fread(S, sizeof(S), 1, in) != 1) return 3;
  for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {{
    if (kernel_kernel(S, O, cases[c][0], cases[c][1])) return 4;
    if (fwrite(O, sizeof(O), 1, out) != 1) return 5;
  }}
  fclose(in); return fclose(out);
}}
"""
    program, executable, inputs, output = (tmp_path / n for n in ("mask.cc", "mask", "input.bin", "output.bin"))
    program.write_text(prelude + source + main)
    s = np.random.default_rng(5).uniform(-4, 4, (R, C)).astype(np.float16)
    inputs.write_bytes(s.tobytes())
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
    actual = np.frombuffer(output.read_bytes(), np.float16).reshape(len(CASES), R, C)
    i, j = np.arange(R)[:, None], np.arange(C)[None, :]
    for c, (kb, base) in enumerate(CASES):
        key, row = kb * C + j, base + i
        keep = key <= row if cond == "causal" else key != row
        np.testing.assert_array_equal(actual[c], np.where(keep, s, np.float16(NEG)), err_msg=f"kb={kb} base={base}")
