"""Every kernel's FastRPC session votes for the DSP clocks."""

import os

import pytest

import tilelang
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import fastrpc

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")


def _session(source):
    """The skel's open and close of a kernel source."""
    skel = fastrpc.gen_dsp("tl_probe", "probe_kernel", source, [])
    assert "#include <tl_templates/hexagon/power.h>" in skel

    def body(name):
        start = skel.index(f"AEEResult {name}(")
        return skel[start : skel.index("\n}\n", start)]

    return body("tl_probe_open"), body("tl_probe_close")


def _helper(name):
    """The body of a resource helper every skel carries (fastrpc.RUN_KERNEL)."""
    start = fastrpc.RUN_KERNEL.index(f"static inline int {name}(void) {{")
    return fastrpc.RUN_KERNEL[start : fastrpc.RUN_KERNEL.index("\n}\n", start)]


def test_every_session_votes_for_clocks():
    opening, closing = _session("int32_t probe_kernel() { return 0; }")
    assert "tl_hexagon_open()" in opening
    assert "tl_hexagon_close();" in closing
    assert "tl_power_vote();" in _helper("tl_hexagon_open")
    assert "tl_power_unvote();" in _helper("tl_hexagon_close")


def test_hmx_sessions_start_after_the_vote_and_end_before_its_removal():
    # For kernels that use HMX, the skel takes it after the vote and gives it
    # up before the vote goes.
    opening, closing = _helper("tl_hexagon_open"), _helper("tl_hexagon_close")
    assert opening.index("tl_power_vote();") < opening.index("#if defined(TL_HEXAGON_USES_HMX)") < opening.index("tl_hmx_session_init();")
    assert closing.index("tl_hmx_session_deinit();") < closing.index("tl_power_unvote();")
    # A failed open gives up what it took.
    assert opening.index("tl_hexagon_take() == TL_OK") < opening.rindex("tl_hexagon_close();")


def _power_function(name):
    """The body of a function of power.h."""
    from tilelang.env import TILELANG_TEMPLATE_PATH

    with open(os.path.join(TILELANG_TEMPLATE_PATH, "tl_templates", "hexagon", "power.h")) as f:
        header = f.read()
    start = header.index(f"void {name}(")
    return header[start : header.index("\n}\n", start)]


def test_v79_votes_for_ddr_performance_mode():
    # DMA-bound kernels need DDR performance mode. The request exists from v79
    # on; the vote's removal turns it off.
    guarded = "#if __HEXAGON_ARCH__ >= 79\n  HAP_set_ddr_perf_mode(&req, {});\n#endif\n  HAP_power_set(&tl_power_ctx, &req);"
    assert guarded.format(1) in _power_function("tl_power_vote")
    assert guarded.format(0) in _power_function("tl_power_unvote")


def _clock_probe(with_hmx):
    """The cycles and microseconds of a fixed HVX loop; with an HMX gemm or not."""

    @T.prim_func
    def probe(X: T.Tensor((64, 64), "float16"), t: T.Tensor((2,), "float32")):
        with T.Kernel(1):
            T.import_source("#include <HAP_perf.h>\n")
            x = T.alloc_shared((64, 64), "float16")
            y = T.alloc_shared((64, 64), "float16")
            T.copy(X, x)
            if with_hmx:
                a = T.alloc_shared((32, 32), "float16")
                b = T.alloc_shared((32, 32), "float16")
                c = T.alloc_shared((32, 32), "float16")
                T.fill(a, 0)
                T.fill(b, 0)
                T.gemm(a, b, c, clear_accum=True)
            cycles = T.call_extern("uint64", "HAP_perf_get_pcycles")
            us = T.call_extern("uint64", "HAP_perf_get_time_us")
            for _ in T.serial(20000):
                T.copy(x, y)
            t[0] = T.Cast("float32", T.call_extern("uint64", "HAP_perf_get_pcycles") - cycles)
            t[1] = T.Cast("float32", T.call_extern("uint64", "HAP_perf_get_time_us") - us)

    return probe


@DEVICE
def test_hvx_and_hmx_kernels_run_at_the_same_clock():
    import torch

    x = torch.randn(64, 64).half()
    mhz = {}
    for with_hmx in (False, True):
        kernel = tilelang.compile(_clock_probe(with_hmx), out_idx=[1], target="hexagon")
        try:
            # The best of a few calls: the clock may ramp up after the vote.
            mhz[with_hmx] = max(float(t[0] / t[1]) for t in (kernel(x) for _ in range(5)))
        finally:
            kernel.adapter.close()
    assert abs(mhz[False] / mhz[True] - 1) < 0.1, mhz
