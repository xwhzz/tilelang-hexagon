"""Projection selection and NumPy reference for the Q4 prefill's integer maps."""

import numpy as np

from ..model.config import Config
from .q4_layout import GROUP, LFM_PROJECTIONS, PROJECTIONS

KINDS = frozenset(LFM_PROJECTIONS)


def projection_kinds(value):
    if isinstance(value, str):
        value = KINDS if value == "all" else value.split(",")
    kinds = frozenset(value)
    if kinds - KINDS:
        raise ValueError(f"unknown W8A8 projection {sorted(kinds - KINDS)}, expected {sorted(KINDS)} or all")
    return kinds


def validate_q4(header, config=None):
    if config is None:
        config = Config.from_dict(header["config"])
    if config.model_type == "qwen3" and config.tied:
        raise ValueError("tied Qwen3 supports host decode evaluation only. W8A8 requires untied Qwen3")
    kinds = PROJECTIONS if config.model_type == "qwen3" else LFM_PROJECTIONS
    if config.is_moe:
        # The dense FFN's stacks are absent without dense layers.
        kinds = [name for name in (*LFM_PROJECTIONS, "moe.w13", "moe.w2") if name in header["tensors"]]
    for name in sorted(kinds):
        quant = header["quant"].get(name, {})
        if (quant.get("bits"), quant.get("group")) != (4, GROUP):
            raise ValueError(f"Q4 prefill requires signed int4 with 64-column groups for {name}")


def _round_signed(x):
    return np.trunc(x + np.copysign(np.float32(0.5), x))


def quant_multiplier(den, shift):
    """FP32 quotient digit and residual used by the token-batch kernel."""
    bits = den.view(np.uint32)
    m = ((bits & np.uint32(0x7FFFFF)) | np.uint32(0x3F800000)).view(np.float32)
    d = np.trunc(m * np.float32(2048)) * np.float32(1 / 2048)
    h = np.trunc(np.float32(2032) / d) * np.float32(1 / 16)
    rem = (np.float32(127) - h * d) - h * (m - d)
    inv = h * np.float32(1 / 127)
    q = h + rem * (inv * (np.float32(2) - m * inv))
    exponent = np.uint32(127 + shift) - (bits >> 23)
    return np.minimum(q.view(np.uint32) + (exponent << 23), np.uint32(0x7F800000)).view(np.float32)


def quantize_rows(x, *, token_batch=False, hidden=False):
    """Last axis is one complete activation row (or one w2 slice)."""
    x = np.asarray(x, dtype=np.float32)
    maximum = np.max(np.abs(x), axis=-1, keepdims=True)
    den = np.where(maximum > 0, maximum, np.float32(1))
    rec = quant_multiplier(den, 0) if token_batch else np.float32(127) / den
    codes = _round_signed(x * rec)
    if token_batch and hidden:
        use_half = rec[..., 0] <= np.finfo(np.float16).max
        scaled = x[use_half].astype(np.float16) * rec[use_half].astype(np.float16)
        codes[use_half] = np.trunc(scaled + np.copysign(np.float16(0.5), scaled))
    return (codes.clip(-127, 127) + 128).astype(np.uint8), maximum * np.float32(1 / 127)


def requantize_block(codes, scales, *, token_batch=False):
    """Signed Q4 rows [N,K] with binary16 group scales [N,K/64]."""
    scales = np.asarray(scales, dtype=np.float16).astype(np.float32)
    maximum = np.max(np.abs(scales), axis=-1, keepdims=True)
    den = np.maximum(maximum, np.float32(1e-30))
    reciprocal = quant_multiplier(den, 5) if token_batch else np.float32(4064) / den
    factors = _round_signed(scales * reciprocal).astype(np.int16)
    groups = np.asarray(codes, dtype=np.int16).reshape(*factors.shape, GROUP)
    return ((groups * factors[..., None] + 128) >> 8).astype(np.int8).reshape(codes.shape), maximum[:, 0] * np.float32(8 / 127)


def backend_half_tables(arch):
    """Evaluate the backend's binary16 sigmoid and exp2 for every input in the SDK simulator."""
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    import torch

    if arch not in ("v73", "v75", "v79"):
        raise ValueError(f"unsupported Hexagon architecture {arch}")
    tools = Path(os.environ["HEXAGON_TOOLS_ROOT"]) / "Tools/bin"
    src = Path(__file__).resolve().parents[5] / "src"
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        driver = work / "half_math.cc"
        driver.write_text("""
#include <cstdio>
#include <hexagon_standalone.h>
#include <tl_templates/hexagon/common.h>
#include <tl_templates/hexagon/hvx_math.h>
int main(int argc, char **argv) {
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  FILE *f = fopen(argv[1], "wb");
  if (!f) return 1;
  for (int op = 0; op < 2; ++op) {
    for (int base = 0; base < 65536; base += 64) {
      alignas(128) unsigned short bits[64];
      for (int i = 0; i < 64; ++i) bits[i] = base + i;
      vec_type<half,64> x;
      __builtin_memcpy(&x, bits, sizeof(x));
      auto y = op == 0 ? tl_hvx_sigmoid_fast(x) : tl_hvx_exp2_fast(x);
      if (fwrite(&y, sizeof(y), 1, f) != 1) return 2;
    }
  }
  return fclose(f);
}
""")
        program, output = work / "half_math", work / "table"
        subprocess.run(
            [
                tools / "hexagon-clang++",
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
                src,
                driver,
                "-o",
                program,
            ],
            check=True,
        )
        subprocess.run(
            [tools / "hexagon-sim", f"-m{arch}", "--simulated_returnval", program, "--", output],
            cwd=work,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return torch.from_numpy(np.fromfile(output, np.float16).reshape(2, 65536))
