"""Measure scalar fp16 math with its rounded result widened to fp32."""

import os

import torch
import tilelang
from tilelang.hexagon import language as T


ELEMENTS = 512


@T.prim_func
def scalar_exp_widen(
    A: T.Tensor((ELEMENTS,), "float16"),
    B: T.Tensor((ELEMENTS,), "float32"),
    Cycles: T.Tensor((1,), "float32"),
):
    with T.Kernel(1):
        T.import_source("#include <HAP_perf.h>\n")
        start = T.call_extern("uint64", "HAP_perf_get_pcycles")
        for i in T.serial(ELEMENTS):
            B[i] = T.Cast("float32", T.exp(A[i]))
        Cycles[0] = T.Cast("float32", T.call_extern("uint64", "HAP_perf_get_pcycles") - start)


def main():
    if os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1":
        raise RuntimeError("set TL_HEXAGON_DEVICE_TEST=1 to run on a Hexagon device")

    kernel = tilelang.compile(scalar_exp_widen, out_idx=[1, 2], target="hexagon")
    try:
        # exp(0) is exactly representable in fp16 and fp32, so both the
        # original and rounded scalar paths produce the same observed value.
        values = torch.zeros(ELEMENTS, dtype=torch.float16)
        for _ in range(2):
            output, _ = kernel(values)
            torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)
        runs = [kernel(values) for _ in range(10)]
        for output, _ in runs:
            torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)
        samples = [float(cycles[0]) for _, cycles in runs]
        print(f"scalar fp16 exp widened to fp32: {min(samples) / ELEMENTS:.3f} cycles/element")
    finally:
        kernel.adapter.close()


if __name__ == "__main__":
    main()
