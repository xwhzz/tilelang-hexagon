"""Opt-in SA8650 test for concurrent host IOVA recycling in one Session PD."""

import os
from pathlib import Path
import statistics
import struct

import pytest

from tilelang.engine.param import KernelParam
from tilelang.hexagon.runtime import session
from tilelang.hexagon.runtime.config import hlos

BOARD = os.environ.get("HEXAGON_DSP_ARCH") == "v73" and hlos() == "linux"
MIB = 1 << 20


def _kernels():
    page = KernelParam("int32", [1024])
    return [
        (
            "touch",
            """
int touch(int32_t* page, int32_t* weight, int32_t* tail) {
  page[64] = weight[0];
  page[65] = tail[31];
  return TL_OK;
}
""",
            [page, KernelParam("int32", [32]), KernelParam("int32", [32])],
            [0],
        ),
        (
            "spin",
            r"""
#include <HAP_perf.h>
int spin(int32_t* page) {
  volatile int32_t* phase = page;
  volatile int32_t* ack = page + 32;
  uint64_t start = HAP_perf_get_qtimer_count();
  *phase = 1;
  asm volatile("dccleaninva(%0)\n\tsyncht" :: "r"(phase) : "memory");
  while (HAP_perf_get_qtimer_count() - start < 19200000ULL)
    asm volatile("pause(#255)");
  // A host operation serialized behind this RPC cannot contribute to ack.
  asm volatile("dcinva(%0)" :: "r"(ack) : "memory");
  page[1] = *ack;
  page[2] = (int32_t)(HAP_perf_get_qtimer_count() - start);
  *phase = 2;
  asm volatile("dccleaninva(%0)\n\tsyncht" :: "r"(phase) : "memory");
  return TL_OK;
}
""",
            [page],
            [0],
        ),
    ]


@pytest.fixture
def probe_agent(monkeypatch):
    # Instrument just this test's generated agent. Keep the Session wire,
    # registration, DSP stage dispatch, mapper and cleanup in the real path.
    generate = session.gen_agent
    probe = Path(__file__).with_name("session_iova_probe.c").read_text()

    def instrument(iface, kernels):
        src = generate(iface, kernels)
        marker = "static int launch_pipeline("
        call = "run_stage(&st[0]);"
        main = "int main(int argc, char** argv) {"
        assert src.count(marker) == src.count(call) == src.count(main) == 1
        src = src.replace(marker, probe + "\n" + marker).replace(call, "probe_run(&st[0]);")
        # Bound even an unresponsive driver, join or shutdown. Process exit
        # leaves teardown to the OS without trying to unmap live RPC buffers.
        return src.replace(main, main + "\n  signal(SIGALRM, SIG_DFL); alarm(15);")

    monkeypatch.setattr(session, "gen_agent", instrument)
    monkeypatch.setattr(session, "CALL_TIMEOUT", 20.0)


@pytest.mark.skipif(not BOARD, reason="requires the v73 Linux SDK")
def test_iova_probe_offline(tmp_path, probe_agent):
    from testing.python.hexagon.test_tilelang_hexagon_streamed import _build_offline

    _build_offline(tmp_path, _kernels())


def _probe_samples(mib, count):
    print(f"Opening domain 3, one Session PD, {mib} MiB delayed fd", flush=True)
    with session.Session.of_lowered(_kernels(), domain=3, processes=1, prefetch=False, ready_timeout=10) as s:
        # Isolate the BSP calls in this instrumented agent. The production
        # recycler and the probe must never manage the same registration.
        s._recycle_iova = False
        touch, spin = s.kernels
        page = s.buffer(4096)
        weight = s.buffer(mib * MIB, streamed=True)
        tail = weight.at(weight.nbytes - 128)
        assert (page.id, weight.id) == (0, 1)
        samples = []
        for _ in range(count):
            page.write(bytes(4096))
            weight.write(struct.pack("<i", 17))
            weight.write(struct.pack("<i", 43), weight.nbytes - 4)
            print("Starting touch, retire and one-second spin in one stages RPC", flush=True)
            s.pipeline([(touch, 0, [page, weight, tail]), (spin, 0, [page])], steps=1)
            wall = s.last_run_seconds()
            words = struct.unpack("<1024i", page.read())
            phase, seen, ticks = words[:3]
            ack, unmap, ue, us, up, remap, me, ms, mp, delay = words[32:42]
            print(
                f"agent={wall:.6f}s DSP={ticks / 19.2e6:.6f}s phase={phase} host_start_us={delay} host_ack={ack} dsp_saw={seen}", flush=True
            )
            print(f"munmap rc={unmap} errno={ue} us={us} phase={up} | mmap DELAYED rc={remap} errno={me} us={ms} phase={mp}", flush=True)
            assert (phase, words[64:66]) == (2, (17, 43)) and ticks >= 19200000
            assert ack == 2 and unmap == remap == 0
            # Even if the BSP serialized the calls, consume the new registration
            # before close. A never-DSP-mapped delayed fd cannot be unmapped here.
            weight.write(struct.pack("<i", 29))
            weight.write(struct.pack("<i", 71), weight.nbytes - 4)
            s.pipeline([(touch, 0, [page, weight, tail])], steps=1)
            assert struct.unpack("<2i", page.read(8, 256)) == (29, 71)
            assert seen == 2 and up == mp == 1, "recycle did not complete during the DSP spin"
            samples.append((us, ms))
    return samples


@pytest.mark.skipif(
    not BOARD or os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_IOVA_PROBE") != "1",
    reason="explicit opt-in for the SA8650 registration probe",
)
def test_iova_probe_device(probe_agent):
    _probe_samples(64, 1)
    print("IOVA probe verified and closed", flush=True)


@pytest.mark.skipif(
    not BOARD or os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_IOVA_PROBE") != "cost",
    reason="explicit opt-in for the SA8650 registration sweep",
)
@pytest.mark.parametrize("mib", [1, 16, 64, 104, 256, 512])
def test_iova_cost_device(probe_agent, mib):
    first, *warm = _probe_samples(mib, 4)
    release, register = (statistics.median(column) for column in zip(*warm, strict=True))
    print(
        f"{mib} MiB us first munmap={first[0]} mmap={first[1]} warm median of 3 munmap={release} mmap={register} verified and closed",
        flush=True,
    )


def _case(name):
    return pytest.mark.skipif(
        not BOARD or os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_IOVA_CASE") != name,
        reason=f"select the SA8650 {name} case explicitly",
    )


@_case("tiny")
def test_iova_tiny_device(monkeypatch):
    from testing.python.hexagon.test_tilelang_hexagon_streamed import _kernels as streamed_kernels

    monkeypatch.setattr(session, "CALL_TIMEOUT", 30.0)
    with session.Session.of_lowered(streamed_kernels(), domain=3, streamed_budget=2 * MIB, iova_budget=2 * MIB) as s:
        assert s._recycle_iova
        advance, save, _ = s.kernels
        state = s.buffer(128)
        weights = [s.buffer(MIB, streamed=True).at(128, 128) for _ in range(7)]
        output = s.buffer(MIB, streamed=True, writable=True).at(128, 128)
        plan = [(advance, 0, [w, state, s.STEP]) for w in weights] + [(save, 0, [state, output, s.STEP])]
        for i, w in enumerate(weights):
            w.write(struct.pack("<i", i + 1))
        for prefetch in (False, True):
            print(f"8 MiB streamed through 2 MiB IOVA, prefetch={prefetch}", flush=True)
            weights[-1].write(struct.pack("<i", 7 + prefetch))
            state.write(bytes(128))
            output.write(bytes(128))
            s.pipeline(plan, steps=32, prefetch=prefetch)
            expected = [0] * 32
            for i in range(7):
                expected = [3 * x + i + 1 + int(i == 6 and prefetch) + k for k, x in enumerate(expected)]
            assert list(struct.unpack("<32i", output.read())) == expected
            print(f"verified all 32 steps, agent {s.last_run_seconds() * 1000:.3f} ms", flush=True)
    print("IOVA tiny verified and closed", flush=True)


@_case("gang")
def test_iova_gang_device(monkeypatch):
    from testing.python.hexagon.test_tilelang_hexagon_streamed import _kernels as streamed_kernels

    monkeypatch.setattr(session, "CALL_TIMEOUT", 30.0)
    with session.Session.of_lowered(streamed_kernels(), domains=[3, 4], processes=2, iova_budget=8192) as s:
        assert s._recycle_iova
        state = [s.buffer(128, [p]) for p in range(2)]
        plan = []
        for v in (2, 5, 11):
            weight = s.buffer(4096, streamed=True)
            weight.write(struct.pack("<i", v))
            plan.append([(s.kernels[0], p, [weight, state[p], s.STEP + p]) for p in range(2)])
        print("Three streamed gang stages on domains 3 and 4", flush=True)
        s.pipeline(plan, steps=8)
        for p in range(2):
            assert struct.unpack("<8i", state[p].read(32, 4 * p)) == tuple(44 + 13 * (k + p) for k in range(8))
    print("IOVA gang verified and closed", flush=True)


@_case("model")
def test_iova_model_device(monkeypatch):
    from testing.python.hexagon.test_tilelang_hexagon_streamed import LAYER, _measure_model
    from testing.python.hexagon.test_tilelang_hexagon_streamed import _kernels as streamed_kernels

    monkeypatch.setattr(session, "CALL_TIMEOUT", 60.0)
    print("Allocating 44 x 104 MiB on domain 3, 20 resident and 24 streamed", flush=True)
    with session.Session.of_lowered(streamed_kernels(), domain=3, streamed_budget=2 * LAYER, iova_budget=2 * LAYER) as s:
        assert s._recycle_iova
        _measure_model(s)
    print("IOVA model completed and closed", flush=True)


@pytest.mark.parametrize(
    ("system", "arch", "enabled"), [("linux", "v73", True), ("android", "v73", False), ("android", "v79", False), ("linux", "v79", False)]
)
def test_iova_capability(monkeypatch, system, arch, enabled):
    monkeypatch.setattr(session.iova, "hlos", lambda: system)
    assert session.iova.needs_recycling(arch) is enabled
