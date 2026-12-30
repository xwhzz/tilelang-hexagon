"""Offline Session builds and opt-in streamed pipeline checks on one cDSP."""

import os
from pathlib import Path
import statistics
import struct
import subprocess

import pytest

from tilelang.engine.param import KernelParam
from tilelang.hexagon.runtime import fastrpc, session
from session_test_utils import ARCH, HEAVY, LAYER, build_offline as _build_offline, measure_model, streamed_kernels as _kernels

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a Hexagon device")


def test_streamed_project_builds_offline(tmp_path):
    """Run once per configured SDK/HLOS pair, with no device transport."""
    _build_offline(tmp_path, _kernels())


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
def test_streamed_file_reload_device():
    """Prime both ends of a read-only fd before replacing it from a file."""
    with session.Session.of_lowered(_kernels(), streamed_budget=8192) as s:
        weight, state = s.buffer(8192, streamed=True), s.buffer(128)
        plan = [(s.kernels[0], 0, [weight.at(offset, 128), state, i]) for i, offset in enumerate((0, weight.nbytes - 128))]

        def check(first, last):
            state.write(bytes(128))
            s.pipeline(plan, 1)
            assert struct.unpack("<2i", state.read(8)) == (first, last + 1)

        weight.write(struct.pack("<i", 17))
        weight.write(struct.pack("<i", 43), weight.nbytes - 128)
        check(17, 43)
        assert weight.load("/dev/zero") == weight.nbytes
        check(0, 0)


@DEVICE
@HEAVY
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
@HEAVY
@pytest.mark.skipif(ARCH != "v79", reason="v73 retains IOVA across DSP unmaps")
def test_streamed_model_device():
    """E6 shape. Run separately with at least 4576 MiB free for rpcmem."""
    with session.Session.of_lowered(_kernels(), streamed_budget=2 * LAYER) as s:
        measure_model(s)


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_stage_mapper_on_host(tmp_path, arch):
    """Use real dispatch, mapping and join code, replacing device primitives."""
    import shutil

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a native C++ compiler")
    harness = Path(__file__).with_name("session_stream_host.cc")
    params = [KernelParam("int32", [32]), KernelParam("int32", []), KernelParam("int32", [])]
    kernels = [
        ("work", "", fastrpc._plan(params, [])),
        ("pair", "", fastrpc._plan([params[0], params[0]], [1])),
        ("stop", "", fastrpc._plan([params[2]], [])),
    ]
    kernels = [(name, session._GeneratedSource(fastrpc.MANAGED_RESOURCES), args) for name, _, args in kernels]
    kernels.append(("plain", session._GeneratedSource(fastrpc.NO_RESOURCES), []))
    skel = session.gen_dsp("stream_test", kernels)
    dispatch = skel[skel.index(fastrpc.RUN_KERNEL) : skel.index("// The DSP address")]
    scheduling = skel[skel.index("#define TL_STAGE_PARAMS") : skel.index("#ifdef __cplusplus", skel.index("#define TL_STAGE_PARAMS"))]
    source = tmp_path / "stream.cc"
    wait = skel[skel.index("#define TL_TURN_SPINS") : skel.index("#define TL_STAGE_PARAMS")]
    wait = wait.replace("tl_turn_wait(", "test_wait(").replace('asm volatile("pause(#255)")', "(void)0")
    addresses = skel[skel.index("// The DSP address") : skel.index("// A pipeline's turn word")]
    cleanup = skel[skel.index("AEEResult stream_test_release(") : skel.index("// The worker pool's capacity")]
    resident = skel[skel.index("AEEResult stream_test_pipeline(") : skel.rindex("#ifdef __cplusplus")]
    source.write_text(
        harness.read_text()
        .replace("// GENERATED_ADDRESSES", addresses)
        .replace("// GENERATED_WAIT", wait)
        .replace("// GENERATED_STREAM", dispatch + scheduling + cleanup + resident)
    )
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
    subprocess.run([str(exe), "inline", "roots"], check=True, timeout=5)
    for mode in ("direct", "worker"):
        subprocess.run([str(exe), mode, "list"], check=True, timeout=5)
    stops = ("stop", "stop_wrap", "stop_map", "stop_kernel", "stop_retire")
    guards = ("guard", "guard_keep")
    for mode in ("inline", "ahead"):
        for fault in (
            "none",
            *stops,
            *guards,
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
            "stuck",
            "peer",
            "timeout",
            "create",
        ):
            if mode == "inline" and fault == "create":
                continue
            subprocess.run([str(exe), mode, fault], check=True, timeout=5)
        if arch == "v73":
            for fault in (
                "none",
                *stops,
                *guards,
                "stop_iova",
                "first",
                "next",
                "kernel",
                "cache",
                "invalidate",
                "unmap",
                "stuck",
                "iova_timeout",
            ):
                subprocess.run([str(exe), mode, fault, "recycle"], check=True, timeout=5)


@DEVICE
def test_streamed_free_device():
    """Acknowledge both unused and retired fds before reusing the slot."""
    with session.Session.of_lowered(_kernels(), streamed_budget=4096) as s:
        state = s.buffer(128)
        unused = s.buffer(4096, streamed=True)
        slot = unused.id
        unused.free()
        for value in (17, 43):
            weight = s.buffer(4096, streamed=True).at(128, 128)
            assert weight.id == slot
            weight.write(struct.pack("<i", value))
            state.write(bytes(128))
            s.pipeline([(s.kernels[0], 0, [weight, state, s.STEP])], 1)
            assert struct.unpack("<i", state.read(4)) == (value,)
            weight.free()
            with pytest.raises(ValueError, match="no longer live"):
                weight.read(4)
