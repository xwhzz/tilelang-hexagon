"""Offline builds and opt-in device probes for guards and resident words."""

import os
import statistics
import struct

import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import session
from tilelang.hexagon.runtime.config import hlos
from session_test_utils import ARCH, build_offline


@T.prim_func
def publish(state: T.Tensor((32,), "int32"), step: T.int32):
    with T.Kernel(1):
        T.annotate_dma_only(state)
        tile = T.alloc_shared((32,), "int32")
        for i in T.Parallel(32):
            tile[i] = T.if_then_else(i == 0, step % 2, step * 3 + 7)
        T.dma_copy(tile, state)
        T.dma_wait()


@T.prim_func
def stamp(output: T.Tensor((128,), "int32"), step: T.int32, position: T.int32):
    with T.Kernel(1):
        output[step] = step
        output[step + 64] = position


@T.prim_func
def empty():
    with T.Kernel(1):
        T.evaluate(0)


KERNELS = [(publish, [0]), (stamp, [0]), (empty, [])]


def test_guards_offline(tmp_path):
    lowered = session.lower_kernels(KERNELS)
    assert len(lowered) == 3
    build_offline(tmp_path, lowered)


def _probe(s, state):
    plan = [s.Stage((s.kernels[2], 0, []), when=s.Word(state, 0))]
    samples = [[], []]
    for i in range(7):
        for run in (i % 2, 1 - i % 2):
            state.write(struct.pack("<i", run))
            result = s.pipeline(plan, 1000)
            assert result == session.PipelineResult(1000, False)
            elapsed = s.last_run_seconds()
            assert elapsed > 0
            if i:
                samples[run].append(elapsed * 1e6 / 1000)
    skip, run = samples
    delta = statistics.median(r - k for r, k in zip(run, skip, strict=True))
    print(f"agent us/stage skipped={statistics.median(skip):.3f} run={statistics.median(run):.3f} paired_delta={delta:+.3f}")


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.environ.get("TL_HEXAGON_GUARD_CASE"),
    reason="select one guard case explicitly",
)
def test_guards_device():
    case = os.environ["TL_HEXAGON_GUARD_CASE"]
    board = ARCH == "v73" and hlos() == "linux"
    assert board or (ARCH == "v79" and hlos() == "android")
    assert case in (("gang", "ring", "probe") if board else ("strict", "position", "probe"))
    domains = [3] if case == "probe" else ([3, 4] if board else [3, 3])
    with session.Session(KERNELS, processes=len(domains), domains=domains) as s:
        state = s.buffer(128)
        if case == "probe":
            _probe(s, state)
            return
        flag, pos = s.Word(state, 0), s.Word(state, 8)
        producer = (s.kernels[0], 0, [state, s.STEP])
        readers = [0, 1] if case == "gang" else ([1, 1] if case == "strict" else [1])
        outputs = [s.buffer(512, [p]) for p in readers]
        for out in outputs:
            out.write(b"\xff" * out.nbytes)
        calls = [(s.kernels[1], p, [out, s.STEP, pos]) for p, out in zip(readers, outputs, strict=True)]
        if case == "strict":
            plan = [producer, s.Stage(calls[0], when=flag), s.Stage(calls[1], unless=flag)]
        elif case == "position":
            plan = [producer, calls[0]]
        elif case == "gang":
            plan = [producer, s.Stage(calls, when=flag)]
        else:
            # The last edge back to PD 0 protects the single state word
            # from being overwritten while the depth-two consumer reads it.
            plan = [s.Stage(producer, ring_depth=2), s.Stage(calls[0], ring_depth=2, when=flag), (s.kernels[2], 0, [])]
        events = []
        steps = 32
        result = s.pipeline(plan, steps, debug_words=True, on_event=events.append)
        assert result == session.PipelineResult(steps, False)
        for i, out in enumerate(outputs):
            values = struct.unpack("<128i", out.read())
            parity = 1 - i if case == "strict" else 1
            for k in range(64):
                ran = k < steps and (case == "position" or k % 2 == parity)
                assert values[k] == (k if ran else -1)
                assert values[k + 64] == (k * 3 + 7 if ran else -1)
        for p in set(readers):
            expected = []
            for k in range(steps):
                for stage in [1, 2] if case == "strict" else [1]:
                    if case != "position":
                        expected.append((p, k, stage, s.GUARD_TAG, k % 2))
                    expected.append((p, k, stage, s.WORD_TAG, k * 3 + 7))
            assert [e for e in events if e.process == p] == expected
        assert all(e.process in readers for e in events)
    print(f"{case} verified and closed")
