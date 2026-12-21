"""Offline Session builds and opt-in streamed pipeline checks on one cDSP."""

import os
from pathlib import Path
import statistics
import struct
import subprocess

import pytest

from tilelang.engine.param import KernelParam
from tilelang.hexagon.runtime import fastrpc, session

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a Hexagon device")
ARCH = os.environ.get("HEXAGON_DSP_ARCH")
MIB = 1 << 20
LAYER = 104 * MIB


def _kernels():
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


def test_streamed_project_builds_offline(tmp_path):
    """Run once per configured SDK/HLOS pair, with no device transport."""
    _build_offline(tmp_path, _kernels())


def _build_offline(tmp_path, lowered):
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
    symbols = subprocess.check_output(["readelf", "--dyn-syms", "--wide", products.dsp_skel], text=True)
    imports = {line.split()[-1] for line in symbols.splitlines() if " UND " in line}
    for name in ("HAP_mmap", "HAP_munmap"):
        assert (name in imports) == (ARCH == "v73")
        assert (name + "2" in imports) == (ARCH == "v79")
    assert {"HAP_mmap_get", "HAP_mmap_put"} <= imports


@DEVICE
def test_streamed_pipeline_device():
    # Four page-sized fds, only two may be live at a time. Views start
    # one vector in to catch a stale or incorrectly offset argument.
    with session.Session.of_lowered(_kernels(), streamed_budget=8192) as s:
        advance, save, _ = s.kernels
        state = s.buffer(128)
        weights = [s.buffer(4096, streamed=True).at(128, 128) for _ in range(3)]
        output = s.buffer(4096, streamed=True, writable=True).at(128, 128)
        stages = [(advance, 0, [w, state, s.STEP]) for w in weights] + [(save, 0, [state, output, s.STEP])]
        # Keep the original inline -> prefetch transition, then isolate
        # changes to just one weight with and without changing the mapper.
        previous = [None] * 3
        for prefetch, values in [(False, [2, 5, 11]), (True, [2, 5, 12]), (True, [2, 7, 12]), (False, [3, 7, 12]), (False, [3, 7, 13])]:
            for weight, x, old in zip(weights, values, previous):
                if x != old:
                    weight.write(struct.pack("<i", x))
            previous = values
            state.write(bytes(128))
            s.pipeline(stages, 32, prefetch=prefetch)
            expected = [9 * values[0] + 3 * values[1] + values[2] + 13 * step for step in range(32)]
            assert list(struct.unpack("<32i", output.read())) == expected, (prefetch, values)


@DEVICE
def test_streamed_invalidate_cost_device():
    """Paired agent wall times for a host-reloaded and unchanged 104 MiB fd."""
    with session.Session.of_lowered(_kernels(), streamed_budget=LAYER) as s:
        weight = s.buffer(LAYER, streamed=True)
        state = s.buffer(128)
        plan = [(s.kernels[0], 0, [weight.at(0, 128), state, s.STEP])]

        def sample(reload):
            if reload:
                assert weight.load("/dev/zero") == LAYER
            s.pipeline(plan, 1, prefetch=False)
            return 1e6 * s.last_run_seconds()

        sample(False)
        changed, unchanged = [], []
        for i in range(8):
            for reload in (False, True) if i % 2 else (True, False):
                (changed if reload else unchanged).append(sample(reload))
        assert state.read() == bytes(128)
        delta = statistics.median(x - y for x, y in zip(changed, unchanged))
        print(
            f"104 MiB us/call: reloaded={statistics.median(changed):.1f} unchanged={statistics.median(unchanged):.1f} paired_delta={delta:.1f}"
        )


@DEVICE
@pytest.mark.skipif(ARCH != "v79", reason="v73 retains IOVA across DSP unmaps")
def test_streamed_model_device():
    """E6 shape. Run separately with at least 4576 MiB free for rpcmem."""
    with session.Session.of_lowered(_kernels(), streamed_budget=2 * LAYER) as s:
        _measure_model(s)


def _measure_model(s):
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


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_stage_mapper_on_host(tmp_path, arch):
    """Use real dispatch, mapping and join code, replacing device primitives."""
    import shutil

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a native C++ compiler")
    harness = Path(__file__).with_name("session_stream_host.cc")
    params = [KernelParam("int32", [32]), KernelParam("int32", []), KernelParam("int32", [])]
    skel = session.gen_dsp("stream_test", [("work", "", fastrpc._plan(params, []))])
    dispatch = skel[skel.index(fastrpc.RUN_KERNEL) : skel.index("// The DSP address")]
    scheduling = skel[skel.index("#define TL_STAGE_PARAMS") : skel.index("#ifdef __cplusplus", skel.index("#define TL_STAGE_PARAMS"))]
    source = tmp_path / "stream.cc"
    wait = skel[skel.index("#define TL_TURN_SPINS") : skel.index("#define TL_STAGE_PARAMS")]
    wait = wait.replace("tl_turn_wait(", "test_wait(").replace('asm volatile("pause(#255)")', "(void)0")
    source.write_text(harness.read_text().replace("// GENERATED_WAIT", wait).replace("// GENERATED_STREAM", dispatch + scheduling))
    exe = tmp_path / "stream"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-O2",
            "-I",
            str(harness.parent),
            "-I",
            str(harness.parents[3] / "src"),
            f"-D__HEXAGON_ARCH__={arch[1:]}",
            str(source),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=30,
    )
    for mode in ("inline", "ahead"):
        for fault in (
            "none",
            "single",
            "range",
            "range_bad",
            "range_keep",
            "range_duplicate",
            "range_peer",
            "range_error",
            "range_kernel",
            "first",
            "next",
            "kernel",
            "budget",
            "take",
            "cache",
            "invalidate",
            "unmap",
            "peer",
            "timeout",
            "create",
        ):
            if mode == "inline" and fault == "create":
                continue
            subprocess.run([str(exe), mode, fault], check=True, timeout=5)
        if arch == "v73":
            for fault in ("none", "first", "next", "kernel", "cache", "invalidate", "unmap", "iova_timeout"):
                subprocess.run([str(exe), mode, fault, "recycle"], check=True, timeout=5)
