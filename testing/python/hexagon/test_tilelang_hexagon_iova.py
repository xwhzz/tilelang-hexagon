"""Opt-in SA8650 test for concurrent host IOVA recycling in one Session PD."""

import os
from pathlib import Path
import struct

import pytest

from tilelang.engine.param import KernelParam
from tilelang.hexagon.runtime import session
from tilelang.hexagon.runtime.config import hlos

BOARD = os.environ.get("HEXAGON_DSP_ARCH") == "v73" and hlos() == "linux"
SIZE = 64 << 20


def _kernels():
    page = KernelParam("int32", [1024])
    return [
        (
            "touch",
            """
int touch(int32_t* page, int32_t* weight) {
  page[64] = weight[0];
  page[65] = weight[(64 << 18) - 1];
  return TL_OK;
}
""",
            [page, KernelParam("int32", [SIZE // 4])],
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


@pytest.mark.skipif(
    not BOARD or os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_IOVA_PROBE") != "1",
    reason="explicit opt-in for the SA8650 registration probe",
)
def test_iova_probe_device(probe_agent):
    print("Opening domain 3, one Session PD, 64 MiB delayed fd", flush=True)
    with session.Session.of_lowered(_kernels(), domain=3, processes=1, prefetch=False, ready_timeout=10) as s:
        touch, spin = s.kernels
        page = s.buffer(4096)
        weight = s.buffer(SIZE, streamed=True)
        assert (page.id, weight.id) == (0, 1)
        weight.write(struct.pack("<i", 17))
        weight.write(struct.pack("<i", 43), SIZE - 4)
        print("Starting touch, retire and one-second spin in one stages RPC", flush=True)
        s.pipeline([(touch, 0, [page, weight]), (spin, 0, [page])], steps=1)
        wall = s.last_run_seconds()
        words = struct.unpack("<1024i", page.read())
        phase, seen, ticks = words[:3]
        ack, unmap, ue, us, up, remap, me, ms, mp, delay = words[32:42]
        print(f"agent={wall:.6f}s DSP={ticks / 19.2e6:.6f}s phase={phase} host_start_us={delay} host_ack={ack} dsp_saw={seen}", flush=True)
        print(f"munmap rc={unmap} errno={ue} us={us} phase={up} | mmap DELAYED rc={remap} errno={me} us={ms} phase={mp}", flush=True)
        assert (phase, words[64:66]) == (2, (17, 43)) and ticks >= 19200000
        assert ack == 2 and unmap == remap == 0
        # Even if the BSP serialized the calls, consume the new registration
        # before close. A never-DSP-mapped delayed fd cannot be unmapped here.
        weight.write(struct.pack("<i", 29))
        weight.write(struct.pack("<i", 71), SIZE - 4)
        s.pipeline([(touch, 0, [page, weight])], steps=1)
        assert struct.unpack("<2i", page.read(8, 256)) == (29, 71)
        assert seen == 2 and up == mp == 1, "recycle did not complete during the DSP spin"
    print("IOVA probe verified and closed", flush=True)
