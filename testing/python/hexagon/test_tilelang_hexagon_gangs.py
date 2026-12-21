"""Gang and ring schedules. Each live SA8650 case is an explicit opt-in."""

import os
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np
import pytest

from tilelang.engine.param import KernelParam
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.config import hlos
from tilelang.hexagon.runtime import fastrpc, session


def test_concurrent_scheduler_on_host(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a native C++ compiler")
    harness = Path(__file__).with_name("session_gang_host.cc")
    skel = session.gen_dsp("gang_test", [("work", "", fastrpc._plan([KernelParam("int32", [])], []))])
    start = skel.index("#define TL_STAGE_PARAMS")
    scheduler = skel[start : skel.index("#ifdef __cplusplus", start)]
    source, exe = tmp_path / "gang.cc", tmp_path / "gang"
    source.write_text(harness.read_text().replace("// GENERATED_SCHEDULER", scheduler))
    subprocess.run(
        [compiler, "-std=c++17", "-pthread", "-O2", "-I", harness.parent, "-I", harness.parents[3] / "src", source, "-o", exe],
        check=True,
        timeout=30,
    )
    subprocess.run([exe], check=True, timeout=15)


WORKERS = 4
N = 4096
STRIPE = N // WORKERS
STEPS = 64
CHUNK = 65536
DEPTH = 4
BATCHES = 4
ROUNDS = 4
INTERVAL = WORKERS * CHUNK * DEPTH * BATCHES
WEIGHTS = ROUNDS * INTERVAL


def _latency(count):
    @T.prim_func
    def latency(control: T.Tensor((1024,), "int32"), ticks: T.Tensor((count,), "int32")):
        with T.Kernel(1):
            for i in T.serial(count):
                ticks[i] = T.call_extern("int32", "tl_gang_barrier_ticks", control.access_ptr("rw"))

    return latency


@T.prim_func
def prime(peer: T.Tensor((N,), "int32"), seen: T.Tensor((N,), "int32")):
    # Deliberate ordinary cached reads in a separate kernel. Do not sync the
    # peer buffer from the host between these loads and the DMA exchange.
    with T.Kernel(1):
        for i in T.Parallel(N):
            seen[i] = peer[i] + 1


@T.prim_func
def exchange(
    control: T.Tensor((1024,), "int32"),
    own: T.Tensor((WORKERS, STRIPE), "int32"),
    peer: T.Tensor((WORKERS, STRIPE), "int32"),
    output: T.Tensor((STEPS, WORKERS, STRIPE), "int32"),
    rank: T.int32,
    step: T.int32,
):
    with T.Kernel(WORKERS, num_workers=WORKERS, cooperative=True) as w:
        T.annotate_dma_only(own, peer, output)
        a = T.alloc_shared((STRIPE,), "int32")
        b = T.alloc_shared((STRIPE,), "int32")
        for i in T.Parallel(STRIPE):
            a[i] = (step + 1) * N + w * STRIPE + i + rank
        T.dma_copy(a, own[w, :])
        T.dma_wait()
        T.sync_grid()
        if w == 0:
            T.evaluate(T.call_extern("int32", "tl_gang_barrier", control.access_ptr("rw")))
        T.sync_grid()
        if T.call_extern("int32", "tl_gang_ok") != 0:
            T.dma_copy(peer[w, :], b)
            T.dma_wait()
            for i in T.Parallel(STRIPE):
                a[i] = a[i] + b[i]
            T.dma_copy(a, output[step % STEPS, w, :])
            T.dma_wait()


@T.prim_func
def stream(
    control: T.Tensor((1024,), "int32"),
    weight: T.Tensor((ROUNDS, WORKERS, BATCHES, DEPTH, CHUNK), "uint8"),
    sample: T.Tensor((ROUNDS, WORKERS, BATCHES, DEPTH), "int32"),
    together: T.int32,
):
    with T.Kernel(WORKERS, num_workers=WORKERS, cooperative=True) as w:
        T.annotate_dma_only(weight)
        tile = T.alloc_shared((DEPTH, CHUNK), "uint8")
        for r in T.serial(ROUNDS):
            for j in T.serial(BATCHES):
                for d in T.unroll(DEPTH):
                    T.dma_copy(weight[r, w, j, d, :], tile[d, :])
                T.dma_wait()
                for d in T.unroll(DEPTH):
                    sample[r, w, j, d] = T.Cast("int32", tile[d, 0])
            T.sync_grid()
            if w == 0 and together != 0:
                T.evaluate(T.call_extern("int32", "tl_gang_barrier", control.access_ptr("rw")))
            T.sync_grid()


@T.prim_func
def produce(ring: T.Tensor((2, N), "int32"), step: T.int32):
    with T.Kernel(1):
        T.annotate_dma_only(ring)
        tile = T.alloc_shared((N,), "int32")
        for i in T.Parallel(N):
            tile[i] = step * N + i
        T.dma_copy(tile, ring[step % 2, :])
        T.dma_wait()


@T.prim_func
def consume(ring: T.Tensor((2, N), "int32"), output: T.Tensor((STEPS, N), "int32"), step: T.int32):
    with T.Kernel(1):
        T.annotate_dma_only(ring, output)
        tile = T.alloc_shared((N,), "int32")
        T.dma_copy(ring[step % 2, :], tile)
        T.dma_wait()
        for i in T.Parallel(N):
            tile[i] = tile[i] + 1
        T.dma_copy(tile, output[step % STEPS, :])
        T.dma_wait()


def _kernels(case):
    if case == "smoke":
        return [(_latency(1), [1])]
    if case == "latency":
        return [(_latency(10000), [1])]
    if case in ("exchange_one", "exchange", "primed"):
        return [(prime, [1]), (exchange, [1, 3])]
    if case == "stream":
        return [(stream, [2])]
    if case == "ring":
        return [(produce, [0]), (consume, [1])]
    raise ValueError(f"unknown gang case {case}")


@pytest.mark.skipif(os.environ.get("HEXAGON_DSP_ARCH") != "v73" or hlos() != "linux", reason="requires the v73 Linux SDK")
@pytest.mark.parametrize("case", ["smoke", "latency", "exchange", "stream", "ring"])
def test_gangs_offline(tmp_path, case):
    from testing.python.hexagon.test_tilelang_hexagon_streamed import _build_offline

    lowered = session.lower_kernels(_kernels(case))
    if case == "exchange":
        cached, dma = (entry[1] for entry in lowered)
        assert "dma_async_submit" not in cached and "peer +" in cached
        before, after = dma.split("tl_gang_barrier(")
        assert before.index("dma_async_wait") < before.index("tl_cooperative_checkpoint")
        assert after.index("tl_cooperative_checkpoint") < after.index("dma_async_submit")
    _build_offline(tmp_path, lowered)


def _ints(buf):
    return np.frombuffer(buf.read(), dtype="<i4")


def _latencies(s, page, count):
    ticks = [s.buffer(count * 4, [p]) for p in range(2)]
    members = [(s.kernels[0], p, [page, ticks[p]]) for p in range(2)]
    s.pipeline([members], 1, control=page)
    for p, buf in enumerate(ticks):
        samples = _ints(buf) / 19.2
        assert np.all(samples > 0)
        median, p99 = np.percentile(samples, [50, 99])
        print(f"domain {s.domains[p]} n={count} barrier us median={median:.3f} p99={p99:.3f}")


def _all_reduce(s, page, steps, primed):
    partial = [s.buffer(N * 4) for _ in range(2)]
    output = [s.buffer(N * 4 * STEPS, [p]) for p in range(2)]
    seen = [s.buffer(N * 4, [p]) for p in range(2)]
    for p in range(2):
        partial[p].write(np.full(N, -100 - p, dtype="<i4"))
    if primed:
        for p in range(2):
            s.kernels[0](partial[1 - p], seen[p], process=p)
    members = [(s.kernels[1], p, [page, partial[p], partial[1 - p], output[p], p, s.STEP]) for p in range(2)]
    s.pipeline([members], steps, control=page)
    elapsed = s.last_run_seconds()
    assert elapsed > 0
    expected = 2 * (np.arange(steps * N, dtype="<i4") + N) + 1
    for p in range(2):
        if primed:
            np.testing.assert_array_equal(_ints(seen[p]), np.full(N, -100 + p))
        np.testing.assert_array_equal(_ints(output[p])[: steps * N], expected)
    print(f"16 KiB all-reduce, {steps} steps, primed={primed}, agent {elapsed * 1e6 / steps:.2f} us/step")


def _measure(s, plan, steps, page, check):
    times = []
    for _ in range(4):
        s.pipeline(plan, steps, control=page)
        times.append(s.last_run_seconds())
        check()
    assert min(times) > 0
    return statistics.median(times[1:])


def _weights(s, page):
    count = WEIGHTS // CHUNK
    weights = [s.buffer(WEIGHTS, [p]) for p in range(2)]
    samples = [s.buffer(4 * count, [p]) for p in range(2)]
    markers = [(np.arange(count, dtype=np.uint8) + p + 1) for p in range(2)]
    for p in range(2):
        weights[p].write(np.repeat(markers[p], CHUNK))

    def check(procs):
        for p in procs:
            np.testing.assert_array_equal(_ints(samples[p]), markers[p])
            samples[p].write(bytes(4 * count))

    def member(p, together):
        return s.kernels[0], p, [page, weights[p], samples[p], together]

    steps = 16
    one = _measure(s, [member(0, 0)], steps, None, lambda: check([0]))
    both = _measure(s, [[member(0, 1), member(1, 1)]], steps, page, lambda: check([0, 1]))
    size = steps * WEIGHTS / 1e9
    print(f"barrier every {INTERVAL >> 20} MiB per DSP, GB/s one={size / one:.2f} gang={2 * size / both:.2f} speedup={2 * one / both:.3f}")


def _ring(s, page):
    ring = s.buffer(2 * N * 4)
    output = s.buffer(STEPS * N * 4, [1])
    a = s.kernels[0], 0, [ring, s.STEP]
    b = s.kernels[1], 1, [ring, output, s.STEP]
    expected = np.arange(1, STEPS * N + 1, dtype="<i4").tobytes()

    def check():
        assert output.read() == expected
        output.write(bytes(len(expected)))
        ring.write(bytes(ring.nbytes))

    strict = _measure(s, [a, b], STEPS, None, check)
    overlap = _measure(s, [s.Stage(a, ring_depth=2), b], STEPS, page, check)
    print(f"ring depth 2, steps/s strict={STEPS / strict:.1f} overlapped={STEPS / overlap:.1f} speedup={strict / overlap:.3f}")


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.environ.get("TL_HEXAGON_GANG_CASE"),
    reason="select one SA8650 gang case explicitly",
)
def test_gangs_device(monkeypatch):
    case = os.environ["TL_HEXAGON_GANG_CASE"]
    assert hlos() == "linux" and os.environ.get("HEXAGON_DSP_ARCH") == "v73"
    monkeypatch.setattr(session, "CALL_TIMEOUT", 45.0)
    print(f"{case} lowering and opening", flush=True)
    with session.Session(_kernels(case), processes=2, domains=[3, 4]) as s:
        page = s.buffer(s.control_bytes(2))
        print(f"{case} starting on {s.domains}", flush=True)
        if case in ("smoke", "latency"):
            _latencies(s, page, 1 if case == "smoke" else 10000)
        elif case in ("exchange_one", "exchange", "primed"):
            _all_reduce(s, page, 1 if case == "exchange_one" else STEPS, case == "primed")
        elif case == "stream":
            _weights(s, page)
        else:
            _ring(s, page)
    print(f"{case} verified and closed", flush=True)
