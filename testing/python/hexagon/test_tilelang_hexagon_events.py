"""Build the event helpers offline. Live tests require an explicit device and case."""

import math
import os
import statistics
import struct
import time

import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import session
from tilelang.hexagon.runtime.config import hlos
from session_test_utils import ARCH, build_offline


CANCEL_LIMIT_MS = 60

DELAY = """
static inline int32_t event_delay(int32_t ms) {
  uint64_t start = HAP_perf_get_qtimer_count();
  while (HAP_perf_get_qtimer_count() - start < 19200ULL * ms)
    asm volatile("pause(#64)");
  return 0;
}
"""


@T.prim_func
def emit(output: T.Tensor((128,), "int32"), step: T.int32, tag: T.int32, burst: T.int32, delay: T.int32):
    with T.Kernel(1):
        T.import_source(DELAY)
        for i in T.serial(burst):
            T.evaluate(T.call_extern("int32", "tl_sched_emit", tag, step * burst + i))
        T.evaluate(T.call_extern("int32", "event_delay", delay))
        output[step] = T.call_extern("int32", "tl_sched_cancelled")


def test_events_offline(tmp_path):
    lowered = session.lower_kernels([(emit, [0])])
    assert all(name in lowered[0][1] for name in ("tl_sched_emit(", "tl_sched_cancelled()"))
    build_offline(tmp_path, lowered)


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.environ.get("TL_HEXAGON_EVENT_CASE"),
    reason="select one event case explicitly",
)
def test_events_device():
    case = os.environ["TL_HEXAGON_EVENT_CASE"]
    board = ARCH == "v73" and hlos() == "linux"
    assert board or (ARCH == "v79" and hlos() == "android")
    assert case in (("gang", "ring", "cancel", "latency") if board else ("single", "strict", "cancel", "backpressure", "latency"))
    domains = [3, 4] if board and case != "latency" else ([3, 3] if case == "strict" else [3])
    with session.Session([(emit, [0])], processes=len(domains), domains=domains) as s:
        outputs = [s.buffer(512, [p]) for p in range(len(domains))]
        delay = 5 if case in ("cancel", "latency") else 0
        burst = 1024 if case == "backpressure" else 1
        stages = [(s.kernels[0], p, [out, s.STEP, -7 - p, burst, delay if not p else 0]) for p, out in enumerate(outputs)]
        if case == "gang":
            plan = [stages]
        elif case == "ring":
            plan = [s.Stage(stages[0], ring_depth=2), stages[1]]
        else:
            plan = stages

        def run(cancel_at=None):
            steps = 64
            seen, arrivals = [], []
            for out in outputs:
                out.write(b"\xff" * out.nbytes)

            def callback(event):
                arrivals.append(time.perf_counter())
                seen.append(event)
                if case == "backpressure" and len(seen) == 1:
                    time.sleep(0.25)
                return event.process == 0 and event.step == cancel_at

            start = time.perf_counter()
            result = s.pipeline(plan, steps, on_event=callback)
            if cancel_at is None:
                assert result == session.PipelineResult(steps, False)
            else:
                # Allow for transport delay while the agent is streaming events.
                extra_steps = result.steps - cancel_at - 1
                print(
                    f"cancel at step={cancel_at} completed={result.steps} extra_steps={extra_steps} cancel_latency_ms={extra_steps * delay}"
                )
                assert result.cancelled and result.stopped
                assert 0 <= extra_steps <= math.ceil(CANCEL_LIMIT_MS / delay)
            for p, out in enumerate(outputs):
                stage = 0 if case == "gang" else p
                local = [e for e in seen if e.process == p]
                assert len(local) == result.steps * burst
                for i, event in enumerate(local):
                    assert event == (p, i // burst, stage, -7 - p, i)
                flags = struct.unpack("<128i", out.read())
                assert flags[result.steps :] == (-1,) * (128 - result.steps)
                assert all(v in (0, 1) for v in flags[: result.steps])
                # A cancel between strict stages can miss the first PD.
                if p == len(outputs) - 1:
                    assert flags[result.steps - 1] == int(result.cancelled)
            if case == "latency" and cancel_at is None:
                gaps = [(b - a) * 1000 for a, b in zip(arrivals, arrivals[1:])]
                p90 = statistics.quantiles(gaps, n=10, method="inclusive")[8]
                print(f"T={delay} ms first={(arrivals[0] - start) * 1000:.3f} ms")
                print(f"inter-arrival ms median={statistics.median(gaps):.3f} p90={p90:.3f} max={max(gaps):.3f}")

        if case != "cancel":
            run()
        if case in ("cancel", "latency"):
            run(cancel_at=4)
    print(f"{case} verified and closed")
