"""LFM W8A8 prefill integer maps on the SDK instruction simulator."""

import os
import sys
from pathlib import Path

import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import lower_kernels

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))


def _run_lfm_map(tmp_path, arch, kernel, main, data):
    import subprocess

    from test_tilelang_hexagon_dequant_sim import _tool

    if os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1":
        pytest.skip("set TL_HEXAGON_SIMULATOR_TEST=1 to run the Hexagon SDK simulator")
    ((_, src, _, _),) = lower_kernels([(kernel, [])], target={"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    # Standalone simulator processes supply their own aligned VTCM arena.
    header = tmp_path / "tl_templates/hexagon/vtcm.h"
    header.parent.mkdir(parents=True)
    header.write_text("#pragma once\n")
    driver = tmp_path / "quantize.cc"
    driver.write_text(
        """
#include <cstdio>
#include <tl_templates/hexagon/common.h>
alignas(2048) static uint8_t arena[4096];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_shared_high_water;
"""
        + src
        + main
    )
    exe = tmp_path / "quantize"
    flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
    subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", tmp_path, "-I", LFM.parents[2] / "src", driver, "-o", exe],
        check=True,
        timeout=180,
    )
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.write_bytes(data)
    subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", inputs, outputs], cwd=tmp_path, check=True, timeout=180
    )
    return outputs.read_bytes()


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_token_batch_quant_multipliers_on_simulator(tmp_path, arch):
    import numpy as np
    from engine.kernels.common.w8a8 import quant_multipliers
    from engine.weights.w8a8 import quant_multiplier

    @T.prim_func
    def reciprocal(X: T.Tensor((64,), "float32"), Rows: T.Tensor((64,), "float32"), Weights: T.Tensor((64,), "float32")):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            quant_multipliers(X, Rows, 0)
            quant_multipliers(X, Weights, 5)

    main = """
alignas(128) static float x[64], row[64], weight[64];
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 1;
  while (fread(x, sizeof x, 1, in) == 1) {
    if (reciprocal_kernel(x, row, weight) || fwrite(row, sizeof row, 1, out) != 1 ||
        fwrite(weight, sizeof weight, 1, out) != 1) return 2;
  }
  return fclose(out);
}
"""
    # All positive finite half maxima, the zero-channel clamp, random positive
    # binary32 maxima, and the exponent and half-ulp boundaries around 127/64.
    halves = np.arange(1, 0x7C00, dtype="uint16").view("float16").astype("float32")
    random = np.random.default_rng(817).integers(1, 0x7F800000, size=8192, dtype="uint32").view("float32")
    boundaries = np.array([1, 0x007FFFFF, 0x00800000, 0x3FFDFFFF, 0x3FFE0000, 0x3FFE0001, 0x7F7FFFFF], dtype="uint32").view("float32")
    x = np.concatenate(([np.float32(1e-30)], halves, random, boundaries))
    x = np.pad(x, (0, -len(x) % 64), mode="edge")
    raw = _run_lfm_map(tmp_path, arch, reciprocal, main, x.tobytes())
    actual = np.frombuffer(raw, dtype="float32").reshape(-1, 2, 64)
    with np.errstate(over="ignore"):
        for i, numerator in enumerate((127, 4064)):
            expected = (numerator / x.astype("float64")).astype("float32")
            got = actual[:, i, :].ravel()
            np.testing.assert_array_equal(got.view("uint32"), quant_multiplier(x, 5 * i).view("uint32"))
            np.testing.assert_array_max_ulp(got, expected, maxulp=1)


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_token_batch_hidden_codes_on_simulator(tmp_path, arch):
    import numpy as np
    from engine.kernels.common.w8a8 import quantize_hidden
    from engine.weights.w8a8 import quant_multiplier, quantize_rows

    @T.prim_func
    def codes(X: T.Tensor((1, 8, 256), "float16"), R: T.Tensor((8,), "float32"), Q: T.Tensor((8, 256), "uint8")):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            quantize_hidden(X, 0, R, Q)

    main = """
alignas(128) static half x[8*256];
alignas(128) static float r[8];
alignas(128) static uint8_t q[8*256];
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(x, sizeof x, 1, in) != 1 || fread(r, sizeof r, 1, in) != 1) return 1;
  if (codes_kernel(x, r, q) || fwrite(q, sizeof q, 1, out) != 1) return 2;
  return fclose(out);
}
"""
    # Adjacent half peaks on either side of the largest half multiplier,
    # a subnormal row and an all-zero row in the same eight-row tile.
    edge = np.float16(127 / 65504)
    peaks = np.array([0, 2**-20, np.nextafter(edge, np.float16(0)), edge, np.nextafter(edge, np.float16(1)), 1, 127, 65504], np.float32)
    x = (np.random.default_rng(79).uniform(-1, 1, (8, 256)) * peaks[:, None]).astype(np.float16)
    x[:, 0], x[:, 1] = peaks, -peaks
    x[6, 2:6] = [-1.5, -0.5, 0.5, 1.5]
    rec = quant_multiplier(np.where(peaks > 0, peaks, np.float32(1)), 0)
    assert (rec > 65504).any() and (rec <= 65504).any()
    raw = _run_lfm_map(tmp_path, arch, codes, main, x.tobytes() + rec.tobytes())
    expected, _ = quantize_rows(x, token_batch=True, hidden=True)
    np.testing.assert_array_equal(np.frombuffer(raw, np.uint8).reshape(x.shape), expected)


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_token_batch_gate_scale_guard_on_simulator(arch, tmp_path):
    import numpy as np
    from engine.kernels.common.profile_prefill import COUNTERS, FALLBACK_CHUNKS, FAST_CHUNKS
    from engine.kernels.lfm.prefill_w8a8 import gate_epilogue, gate_scales, swiglu
    from engine.weights.w8a8 import backend_half_tables

    @T.prim_func
    def gate(
        G: T.Tensor((64, 64), "int16"),
        U: T.Tensor((64, 64), "int16"),
        A: T.Tensor((64,), "float32"),
        W: T.Tensor((64,), "float32"),
        V: T.Tensor((64,), "float32"),
        H: T.Tensor((64, 64), "float16"),
        Ref: T.Tensor((64, 64), "float16"),
        Counts: T.Tensor((2,), "int64"),
        valid: T.int32,
        use_half: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            hg = T.alloc_shared((64,), "float16")
            hu = T.alloc_shared((64,), "float16")
            ok = T.alloc_shared((1,), "int32")
            gate_scales(W, V, hg, hu, ok)
            cycles = T.alloc_local((len(COUNTERS),), "int64")
            cycles[FAST_CHUNKS] = T.int64(0)
            cycles[FALLBACK_CHUNKS] = T.int64(0)
            gate_epilogue(G, U, A, 0, W, V, hg, hu, ok, H, 0, valid, cycles)
            Counts[0] = cycles[FAST_CHUNKS]
            Counts[1] = cycles[FALLBACK_CHUNKS]
            if use_half != 0:
                ha = T.alloc_shared((64,), "float16")
                T.copy(A, ha)
                swiglu(G, U, ha, 0, hg, hu, Ref, 0)
            else:
                swiglu(G, U, A, 0, W, V, Ref, 0)

    main = """
alignas(128) static int16_t g[4096], u[4096];
alignas(128) static float a[64], w[64], v[64];
alignas(128) static half h[4096], ref[4096];
alignas(128) static int64_t counts[2];
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out || fread(g, sizeof g, 1, in) != 1 || fread(u, sizeof u, 1, in) != 1) return 1;
  int valid, use_half;
  while (fread(&valid, sizeof valid, 1, in) == 1) {
    if (fread(&use_half, sizeof use_half, 1, in) != 1 || fread(a, sizeof a, 1, in) != 1 || fread(w, sizeof w, 1, in) != 1 ||
        fread(v, sizeof v, 1, in) != 1 || gate_kernel(g, u, a, w, v, h, ref, counts, valid, use_half) ||
        counts[0] != use_half || counts[1] != 1 - use_half ||
        fwrite(h, sizeof h, 1, out) != 1 || fwrite(ref, sizeof ref, 1, out) != 1) return 2;
  }
  return fclose(out);
}
"""
    rng = np.random.default_rng(79)
    g, u = rng.integers(-32768, 32768, size=(2, 64, 64), dtype="int16")
    data = bytearray(g.tobytes() + u.tobytes())
    cases = []

    # An unsafe column or row switches both projections to FP32. A large
    # row scale paired with a small weight would overflow a half intermediate.
    def scaled(dot, row_scale, weight, dtype):
        return (dot.astype(dtype) * row_scale.astype(dtype)[:, None] * weight.astype(dtype)).astype("float16")

    for valid, row, col in [(64, 0.03, 0.004), (64, 2**-14, 1), (63, 0.03, 0.004), (64, 32, 0.004), (64, 2**-20, 8192), (64, 0.03, 0)]:
        a = rng.uniform(0.02, 0.04, 64).astype("float32")
        w = rng.uniform(0.002, 0.004, 64).astype("float32")
        v = rng.uniform(0.003, 0.005, 64).astype("float32")
        a[0], w[0] = row, col
        if col == 8192:
            # Keep all outputs finite while checking the large column fallback.
            a.fill(2**-20)
        dtype = np.float16 if valid == 64 and 2**-14 <= row <= 1 and 2**-14 <= col <= 1 else np.float32

        data.extend(np.array([valid, dtype == np.float16], dtype="int32").tobytes() + a.tobytes() + w.tobytes() + v.tobytes())
        cases.append((scaled(g, a, w, dtype), scaled(u, a, v, dtype)))
    raw = _run_lfm_map(tmp_path, arch, gate, main, data)
    sigmoid = backend_half_tables(arch)[0].numpy()
    with np.errstate(over="ignore"):
        expected = np.stack([(gg * sigmoid[gg.view("uint16")]) * uu for gg, uu in cases])
    got, forced = np.frombuffer(raw, "float16").reshape(len(cases), 2, 64, 64).transpose(1, 0, 2, 3)
    np.testing.assert_array_equal(got, forced)
    # The SDK and NumPy can round subnormal intermediates differently.
    np.testing.assert_allclose(got.astype("float32"), expected.astype("float32"), rtol=0, atol=np.finfo(np.float16).tiny)
