"""Offline build and explicitly selected device cases for dynamic pipelines."""

import os
import statistics
import struct
import time

import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import session
from tilelang.hexagon.runtime.config import hlos
from session_test_utils import ARCH, build_offline


@T.prim_func
def mark(output: T.Tensor((1024,), "int32"), step: T.int32, stop: T.int32):
    with T.Kernel(1):
        output[step] = step
        if step == stop:
            T.evaluate(T.call_extern("int32", "tl_sched_stop"))


def test_stop_offline(tmp_path):
    lowered = session.lower_kernels([(mark, [0])])
    assert "tl_sched_stop()" in lowered[0][1]
    build_offline(tmp_path, lowered)


def _probe(s, plan):
    # One warmup pair, then alternate which path goes first.
    samples = {"agent": [[], []], "host": [[], []]}
    for i in range(7):
        for dynamic in (bool(i % 2), not bool(i % 2)):
            start = time.perf_counter()
            result = s.pipeline(plan, 1000, dynamic=dynamic)
            wall = time.perf_counter() - start
            agent = s.last_run_seconds()
            assert result == session.PipelineResult(1000, False) and agent > 0
            if i:
                samples["host"][dynamic].append(wall * 1e6 / 1000)
                samples["agent"][dynamic].append(agent * 1e6 / 1000)
    for scope, (plain, enabled) in samples.items():
        delta = statistics.median(b - a for a, b in zip(plain, enabled, strict=True))
        print(f"{scope} us/step plain={statistics.median(plain):.3f} dynamic={statistics.median(enabled):.3f} paired_delta={delta:+.3f}")


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.environ.get("TL_HEXAGON_STOP_CASE"),
    reason="select one stop case explicitly",
)
def test_stop_device():
    case = os.environ["TL_HEXAGON_STOP_CASE"]
    board = ARCH == "v73" and hlos() == "linux"
    assert board or (ARCH == "v79" and hlos() == "android")
    assert case in (("strict", "gang", "ring", "probe") if board else ("single", "strict", "stream", "probe"))
    domains = [3, 4] if board else ([3] if case in ("single", "stream") else [3, 3])
    with session.Session([(mark, [0])], processes=len(domains), domains=domains) as s:
        streamed = case == "stream"
        buffers = [s.buffer(4096, [p], streamed=streamed, writable=streamed) for p in (0, len(domains) - 1)]

        def first(stop):
            return s.kernels[0], 0, [buffers[0], s.STEP, stop]

        def last(stop):
            return s.kernels[0], len(domains) - 1, [buffers[1], s.STEP, stop]

        if case == "probe":
            _probe(s, [first(-1), last(-1)])
            for buf in buffers:
                assert struct.unpack("<1000i", buf.read(4000)) == tuple(range(1000))
            return

        def check(stop, dynamic):
            steps = 8
            for buf in buffers:
                buf.write(b"\xff" * buf.nbytes)
            if case == "gang":
                plan = [[first(-1), last(stop)]]
            elif case == "ring":
                plan = [s.Stage(first(-1), ring_depth=2), last(stop)]
            else:
                plan = [first(stop), last(-1)]
            result = s.pipeline(plan, steps, dynamic=dynamic)
            requested = dynamic and stop >= 0
            done = stop + 1 if requested else steps
            assert result == session.PipelineResult(done, requested)
            for i, buf in enumerate(buffers):
                values = struct.unpack("<1024i", buf.read())
                assert values[:done] == tuple(range(done))
                # Only the producer can be one slot ahead at depth two.
                end = min(steps, done + 1) if case == "ring" and i == 0 else done
                assert all(value == -1 for value in values[end:])

        for stop in (0, 3, 7):
            check(stop, True)
            check(stop, False)
            check(-1, True)
    print(f"{case} verified and closed")
