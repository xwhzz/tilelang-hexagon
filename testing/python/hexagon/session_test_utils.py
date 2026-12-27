"""Shared Session test kernels, offline SDK checks and probe selection.

Set TL_HEXAGON_HEAVY_TEST=1 on an individual stress test or benchmark.
This also enables offline builds of the instrumented IOVA agent and gang
sweep. Device tests still require TL_HEXAGON_DEVICE_TEST and any explicit
board case selector.
"""

import os
from pathlib import Path
import statistics
import subprocess

import pytest

from tilelang.engine.param import KernelParam
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import fastrpc, session

ARCH = os.environ.get("HEXAGON_DSP_ARCH")
N = 4096


def heavy_if(condition):
    return pytest.mark.skipif(
        condition and os.environ.get("TL_HEXAGON_HEAVY_TEST") != "1",
        reason="large allocation, benchmark or instrumented probe. Set TL_HEXAGON_HEAVY_TEST=1 to opt in",
    )


HEAVY = heavy_if(True)


def build_offline(tmp_path, lowered):
    """Build the real Session skel and agent serially without opening a device."""
    from tilelang.hexagon.runtime.build import build_cmake_fastrpc
    from tilelang.hexagon.runtime.env import HexagonSDK, HexagonEnvError
    from tilelang.hexagon.runtime.linux_build import validate_dsp_artifact

    if ARCH not in ("v73", "v79"):
        pytest.skip("requires a v73 or v79 build environment")
    try:
        sdk = HexagonSDK().validate()
    except HexagonEnvError as exc:
        pytest.skip(str(exc))
    kernels = [(name, src, fastrpc._plan(params, [])) for name, src, params, _ in lowered]
    project, iface = session.write_project(str(tmp_path), kernels)
    # The SDK can launch Ninja directly, bypassing CMAKE_BUILD_PARALLEL_LEVEL.
    cmake = tmp_path / "CMakeLists.txt"
    cmake.write_text("set_property(GLOBAL PROPERTY JOB_POOLS serial=1)\nset(CMAKE_JOB_POOL_COMPILE serial)\n" + cmake.read_text())
    products = build_cmake_fastrpc(project, iface, sdk=sdk, dsp_arch=ARCH)
    validate_dsp_artifact(products.dsp_skel, ARCH)
    assert Path(products.agent_exe).read_bytes()[18:20] == b"\xb7\0"
    symbols = subprocess.check_output(["readelf", "--dyn-syms", "--wide", products.dsp_skel], text=True, timeout=30)
    imports = {line.split()[-1] for line in symbols.splitlines() if " UND " in line}
    for name in ("HAP_mmap", "HAP_munmap"):
        assert (name in imports) == (ARCH == "v73")
        assert (name + "2" in imports) == (ARCH == "v79")
    assert {"HAP_mmap_get", "HAP_mmap_put"} <= imports
    return products.dsp_skel


@T.prim_func
def dma_step(a: T.Tensor((N,), "float32"), out: T.Tensor((N,), "float32")):
    """out = a + 1 through VTCM, its DDR buffers moved by DMA alone: data that
    crosses DSP processes, whose caches are their own."""
    with T.Kernel(1):
        T.annotate_dma_only(a, out)
        s = T.alloc_shared((N,), "float32")
        T.dma_copy(a, s)
        T.dma_wait()
        for i in T.Parallel(N):
            s[i] = s[i] + T.float32(1)
        T.dma_copy(s, out)
        T.dma_wait()


@T.prim_func
def stamp(step: T.int32, out: T.Tensor((128,), "int32")):
    """out[step] = step + 1: a pipeline stage's step index."""
    with T.Kernel(1):
        out[step] = step + 1


MIB = 1 << 20
LAYER = 104 * MIB


def streamed_kernels():
    vector = KernelParam("int32", [32])
    step = KernelParam("int32", [])
    return [
        (
            "advance",
            """int advance(int32_t* weight, int32_t* state, int32_t step) {
  state[step] = 3 * state[step] + weight[0] + step;
  return TL_OK;
}""",
            [vector, vector, step],
            [1],
        ),
        (
            "save",
            """int save(int32_t* state, int32_t* output, int32_t step) {
  output[step] = state[step];
  return TL_OK;
}""",
            [vector, vector, step],
            [1],
        ),
        (
            "load_layer",
            """
#define TL_HEXAGON_USES_VTCM 1
#include <tl_templates/hexagon/dma.h>
#include <tl_templates/hexagon/worker.h>
int load_layer(uint8_t* src) {
  constexpr int depth = 8, chunk = 65536, bytes = 104 * 1048576 / 4;
  return tl_parallel_for<tl_worker_scope, true>(
      4, 4, tl_vtcm_worker_arenas(depth * chunk), [&](int id, uint8_t* dst) {
        tl_hexagon_dma_compact_load_context<depth, depth> dma;
        if (dma.status) return TL_ERR_DMA;
        for (int i = 0; i < bytes / chunk; ++i) {
          if (dma.wait(depth - 1) ||
              dma.submit(dst + i % depth * chunk, src + id * bytes + i * chunk,
                         chunk, chunk, chunk, 1, TL_HEXAGON_DMA_DDR_TO_VTCM_UNWRITTEN) ||
              dma.commit()) return TL_ERR_DMA;
        }
        return dma.finish() ? TL_ERR_DMA : TL_OK;
      });
}
""",
            [KernelParam("uint8", [LAYER])],
            [],
        ),
    ]


def measure_model(s):
    load = s.kernels[2]
    layers = [s.buffer(LAYER, streamed=i >= 20) for i in range(44)]
    stages = [(load, 0, [layer]) for layer in layers]

    def measure(plan, prefetch):
        s.pipeline(plan, 1, prefetch=prefetch)
        times = []
        for _ in range(5):
            s.pipeline(plan, 20, prefetch=prefetch)
            times.append(s.last_run_seconds() * 1000 / 20)
        assert min(times) > 0
        return statistics.median(times)

    reference = measure(stages[:20], False) * 44 / 20
    inline = measure(stages, False)
    ahead = measure(stages, True)
    print(f"4576 MiB ms/step: resident_scaled={reference:.3f} inline={inline:.3f} prefetch={ahead:.3f}")
