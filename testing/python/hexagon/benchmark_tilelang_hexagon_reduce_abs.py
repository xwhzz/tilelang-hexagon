"""Device timing for signed-byte absolute row reductions.

Run explicitly with
TL_HEXAGON_DEVICE_TEST=1 python -m pytest testing/python/hexagon/benchmark_tilelang_hexagon_reduce_abs.py -s -q

Set TL_HEXAGON_REDUCE_BENCH_CYCLES=1 to measure repeated reductions on the DSP.
"""

import os
from statistics import median

import pytest

import tilelang
from tilelang.hexagon import language as T


DEVICE = pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1",
    reason="requires a configured Hexagon device and SDK",
)
_CYCLE_REPEATS = 1024


def _make_kernel(op, dst_dtype, measure_cycles=False):
    reduce_rows = T.reduce_absmax if op == "absmax" else T.reduce_abssum
    output_dtype = "int32" if measure_cycles or dst_dtype == "uint16" else "uint8"
    output_size = 5 if measure_cycles else 4

    @T.prim_func
    def kernel(A: T.Tensor((4, 128), "int8"), B: T.Tensor((output_size,), output_dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((4, 128), "int8")
            dst = T.alloc_shared((4,), dst_dtype)
            T.copy(A, src)
            if measure_cycles:
                T.import_source("#include <HAP_perf.h>\n")
                start = T.call_extern("uint64", "HAP_perf_get_pcycles")
                for _ in T.serial(_CYCLE_REPEATS):
                    reduce_rows(src, dst, dim=1)
                    # Keep the input load and result store in each repetition.
                    T.evaluate(T.call_extern("void", "tl_escape", T.access_ptr(src[0, 0], "rw", 512)))
                    T.evaluate(T.call_extern("void", "tl_escape", T.access_ptr(dst[0], "rw", 4)))
                B[4] = T.cast(T.call_extern("uint64", "HAP_perf_get_pcycles") - start, "int32")
            else:
                reduce_rows(src, dst, dim=1)
            if output_dtype == "uint8":
                T.copy(dst, B)
            else:
                for row in T.serial(4):
                    B[row] = T.cast(dst[row], "int32")

    return kernel


@DEVICE
@pytest.mark.parametrize("op", ["absmax", "abssum"])
@pytest.mark.parametrize("dst_dtype", ["uint8", "uint16"])
def test_signed_byte_abs_reduction_latency(op, dst_dtype):
    import torch

    measure_cycles = os.environ.get("TL_HEXAGON_REDUCE_BENCH_CYCLES") == "1"
    values = torch.zeros((4, 128), dtype=torch.int8)
    values[:, :4] = torch.tensor([4, 1, 2, 3], dtype=torch.int8)
    expected_value = 4 if op == "absmax" else 10
    output_dtype = torch.int32 if measure_cycles or dst_dtype == "uint16" else torch.uint8
    expected = torch.full((4,), expected_value, dtype=output_dtype)
    kernel = tilelang.compile(_make_kernel(op, dst_dtype, measure_cycles), out_idx=1, target="hexagon")

    try:
        torch.testing.assert_close(kernel(values)[:4], expected, rtol=0, atol=0)

        for _ in range(10):
            kernel(values)

        device_session = kernel.adapter._device
        samples = []
        for _ in range(100):
            result = kernel(values)
            if measure_cycles:
                samples.append(result[4].item() / _CYCLE_REPEATS)
            else:
                samples.append(device_session.last_run_seconds() * 1000)

        if measure_cycles:
            print(f"int8 -> {dst_dtype} {op}: median {median(samples):.2f} DSP cycles/reduction")
        else:
            print(f"int8 -> {dst_dtype} {op}: median {median(samples):.6f} ms/device call")
    finally:
        kernel.adapter.close()
