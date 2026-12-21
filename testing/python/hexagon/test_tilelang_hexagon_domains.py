"""SA8650 two-cDSP checks. Select exactly one live case with TL_HEXAGON_DOMAIN_CASE."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
import struct
from threading import Barrier
import time

import pytest
import torch

from tilelang.hexagon.runtime import session
from tilelang.hexagon.runtime.config import hlos

CASES = ("open", "trivial", "handoff", "concurrent", "pipeline")
DOMAINS = (3, 4)
ROWS, K, GROUP, STEPS = 8192, 4096, 128, 4
WEIGHT_BYTES = ROWS * K // 2 + 2 * ROWS * (K // GROUP)


def _kernels(case):
    # Keep the same code paths as the single-domain Session and GEMV tests.
    if case == "open":
        return []
    if case == "trivial":
        from testing.python.hexagon.test_tilelang_hexagon_session import stamp

        return [(stamp, [1])]
    if case == "handoff":
        from testing.python.hexagon.test_tilelang_hexagon_session import dma_step

        return [(dma_step, [1])]
    from examples.hexagon.example_gemv_w4a16 import make_gemv

    return [(make_gemv(ROWS, K, GROUP, 128, 4, 3), [3])]


@pytest.mark.skipif(os.environ.get("HEXAGON_DSP_ARCH") != "v73" or hlos() != "linux", reason="requires the v73 Linux SDK")
@pytest.mark.parametrize("case", ["open", "trivial", "handoff", "pipeline"])
def test_domains_offline(tmp_path, case):
    """Build each distinct skel and its agent, without a device transport."""
    from testing.python.hexagon.test_tilelang_hexagon_streamed import _build_offline

    _build_offline(tmp_path, session.lower_kernels(_kernels(case)))


def _trivial(s):
    assert s.worker_capacities == (4, 4)
    print(f"capacities {s.worker_capacities}", flush=True)
    for p, domain in enumerate(s.domains):
        print(f"running stamp on domain {domain}", flush=True)
        out = s.buffer(128 * 4, [p])
        s.kernels[0](domain, out, process=p)
        expected = [0] * 128
        expected[domain] = domain + 1
        assert out.read() == struct.pack("<128i", *expected)


def _handoff(s):
    from testing.python.hexagon.test_tilelang_hexagon_session import N

    src, shared, out = s.buffer(N * 4, [0]), s.buffer(N * 4, [0, 1]), s.buffer(N * 4, [1])
    src.write(torch.arange(N, dtype=torch.float32))
    k = s.kernels[0]
    print(f"passing {N * 4} bytes by DMA from domain 3 to 4", flush=True)
    s.pipeline([(k, 0, [src, shared]), (k, 1, [shared, out])], 1)
    assert out.read() == struct.pack(f"<{N}f", *range(2, N + 2))
    assert shared.read() == struct.pack(f"<{N}f", *range(1, N + 1))


def _gemv_buffers(s, process):
    # The constant signed int4 code +1 packs to 0x11 in every panel byte.
    # Opposite signs distinguish the two outputs without a large reference GEMV.
    sign = 1.0 if s.domains[process] == 3 else -1.0
    x = s.buffer(4 * K, [process])
    w = s.buffer(ROWS * K // 2, [process])
    scales = s.buffer(2 * ROWS * (K // GROUP), [process])
    out = s.buffer(4 * ROWS, [process])
    x.write(torch.full((K,), sign))
    w.write(b"\x11" * w.nbytes)
    scales.write(torch.ones(ROWS * (K // GROUP), dtype=torch.float16))
    return x, w, scales, out


def _check_gemv(outputs):
    for sign, out in zip((1.0, -1.0), outputs, strict=True):
        actual = torch.frombuffer(bytearray(out.read()), dtype=torch.float32)
        torch.testing.assert_close(actual, torch.full((ROWS,), sign * K), rtol=1e-4, atol=0)


def _concurrent(lowered):
    # Compile and open sequentially. Only the two independent Sessions run
    # concurrently, with one owner per control socket.
    with ExitStack() as stack:
        sessions = [stack.enter_context(session.Session.of_lowered(lowered, domain=d)) for d in DOMAINS]
        buffers = [_gemv_buffers(s, 0) for s in sessions]
        gate = Barrier(2, timeout=45)

        def run(i):
            s = sessions[i]
            total = 0.0
            try:
                for _ in range(STEPS):
                    gate.wait()
                    s.kernels[0](*buffers[i])
                    total += s.last_run_seconds()
            except BaseException:
                gate.abort()
                raise
            return total

        print("two agents ready, starting independent GEMVs", flush=True)
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            times = list(pool.map(run, range(2)))
        _report(time.monotonic() - start, times)
        _check_gemv([args[-1] for args in buffers])


def _pipeline(s):
    buffers = [_gemv_buffers(s, p) for p in range(2)]
    stages = [(s.kernels[0], p, args) for p, args in enumerate(buffers)]
    print("one agent ready, starting strictly alternating GEMVs", flush=True)
    start = time.monotonic()
    s.pipeline(stages, STEPS)
    _report(time.monotonic() - start, [s.last_run_seconds()])
    _check_gemv([args[-1] for args in buffers])


def _report(wall, agent_times):
    # Concurrent totals are separate sums of FastRPC times per domain.
    # Pipeline timing is one agent interval covering both domains.
    rate = 2 * WEIGHT_BYTES * STEPS / wall / 1e9
    print(f"{STEPS} steps, host {wall * 1e3:.2f} ms, {rate:.2f} GB/s including transport, agent ms {[t * 1e3 for t in agent_times]}")


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.environ.get("TL_HEXAGON_DOMAIN_CASE"),
    reason="select one device case explicitly",
)
def test_domains_device(monkeypatch):
    case = os.environ["TL_HEXAGON_DOMAIN_CASE"]
    assert case in CASES and hlos() == "linux" and os.environ.get("HEXAGON_DSP_ARCH") == "v73"
    monkeypatch.setattr(session, "CALL_TIMEOUT", 45.0)
    print(f"{case} lowering", flush=True)
    lowered = session.lower_kernels(_kernels(case))
    print(f"{case} opening", flush=True)
    if case == "concurrent":
        _concurrent(lowered)
    else:
        with session.Session.of_lowered(lowered, processes=2, domains=DOMAINS) as s:
            print(f"{case} opened {s.domains}", flush=True)
            if case != "open":
                {"trivial": _trivial, "handoff": _handoff, "pipeline": _pipeline}[case](s)
    print(f"{case} verified and closed", flush=True)
