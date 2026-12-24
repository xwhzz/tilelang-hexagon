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
from tilelang.hexagon.runtime import fastrpc, session
from tilelang.hexagon.runtime.config import hlos
from session_test_utils import HEAVY, build_offline, heavy_if


def test_concurrent_scheduler_on_host(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a native C++ compiler")
    harness = Path(__file__).with_name("session_gang_host.cc")
    params = [KernelParam("int32", []), KernelParam("int32", [32])]
    skel = session.gen_dsp("gang_test", [("work", "", fastrpc._plan(params, []))])
    start = skel.index("#define TL_TURN_SPINS")
    scheduler = skel[start : skel.index("#ifdef __cplusplus", start)].replace('asm volatile("pause(#255)")', "(void)0")
    layout = "\n".join(
        f"static_assert(tl_sched::{key.lower()} == {value});" for key, value in vars(session._SchedulePage).items() if key.isupper()
    )
    layout += f"\n#define TEST_LINE_BYTES {session._ALIGN}\n"
    source, exe = tmp_path / "gang.cc", tmp_path / "gang"
    source.write_text(harness.read_text().replace("// GENERATED_SCHEDULER", scheduler + layout))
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
SWEEP_MIB = (64, 256, 512)
SWEEP_WORKERS = (4, 2)
SWEEP_BYTES = max(SWEEP_MIB) << 20
SWEEP_CHUNKS = SWEEP_BYTES // CHUNK


BARRIER_TIMER = """
// Time one round trip in 19.2 MHz qtimer ticks, without timing the store
// of the sample into a kernel output buffer.
static inline int32_t tl_gang_barrier_ticks(void *control) {
  uint64_t start = HAP_perf_get_qtimer_count();
  if (tl_gang_barrier(control))
    return -1;
  return (int32_t)(HAP_perf_get_qtimer_count() - start);
}
"""


def _latency(count):
    @T.prim_func
    def latency(control: T.Tensor((1024,), "int32"), ticks: T.Tensor((count,), "int32")):
        with T.Kernel(1):
            T.import_source(BARRIER_TIMER)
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
def seed_weights(weight: T.Tensor((SWEEP_CHUNKS, CHUNK), "uint8"), rank: T.int32):
    # Initialize on the board once. Nonzero chunk markers also distinguish
    # an unwritten sample from a successful read on either domain.
    with T.Kernel(1):
        T.annotate_dma_only(weight)
        tile = T.alloc_shared((CHUNK,), "uint8")
        for i in T.serial(SWEEP_CHUNKS):
            for j in T.Parallel(CHUNK):
                tile[j] = T.Cast("uint8", (i + rank) % 255 + 1)
            T.dma_copy(tile, weight[i, :])
            T.dma_wait()


def _sweep_kernel(workers):
    # Keep stream's 4 MiB layout and four 64 KiB DMA requests per batch.
    # Only the number of batches per worker changes with worker count.
    batches = INTERVAL // (workers * DEPTH * CHUNK)
    capacity = SWEEP_BYTES // INTERVAL

    @T.prim_func
    def sweep(
        control: T.Tensor((1024,), "int32"),
        weight: T.Tensor((capacity, workers, batches, DEPTH, CHUNK), "uint8"),
        sample: T.Tensor((capacity, workers, batches, DEPTH), "int32"),
        ticks: T.Tensor((workers, 2), "int64"),
        rounds: T.int32,
        barrier_mib: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers, cooperative=True) as w:
            T.annotate_dma_only(weight)
            tile = T.alloc_shared((DEPTH, CHUNK), "uint8")
            ticks[w, 0] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_qtimer_count"))
            for r in T.serial(T.min(rounds, capacity)):
                for j in T.serial(batches):
                    for d in T.unroll(DEPTH):
                        T.dma_copy(weight[r, w, j, d, :], tile[d, :])
                    T.dma_wait()
                    for d in T.unroll(DEPTH):
                        sample[r, w, j, d] = T.Cast("int32", tile[d, 0])
                if barrier_mib == 4 or (barrier_mib == 32 and r % 8 == 7):
                    T.sync_grid()
                    if w == 0:
                        T.evaluate(T.call_extern("int32", "tl_gang_barrier", control.access_ptr("rw")))
                    T.sync_grid()
            ticks[w, 1] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_qtimer_count"))

    return sweep.with_attr("global_symbol", f"sweep_{workers}")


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


@T.prim_func
def halves(control: T.Tensor((1024,), "int32"), x: T.Tensor((N,), "int32"), rank: T.int32, add: T.int32):
    """Read all of x, meet the peer, then replace this rank's half."""
    with T.Kernel(WORKERS, num_workers=WORKERS, cooperative=True) as w:
        T.annotate_dma_only(x)
        whole = T.alloc_shared((N,), "int32")
        out = T.alloc_shared((STRIPE // 2,), "int32")
        T.dma_copy(x, whole)
        T.dma_wait()
        T.sync_grid()
        if w == 0:
            T.evaluate(T.call_extern("int32", "tl_gang_barrier", control.access_ptr("rw")))
        T.sync_grid()
        at = T.max(0, T.min(rank, 1)) * (N // 2) + w * (STRIPE // 2)
        for i in T.Parallel(STRIPE // 2):
            out[i] = whole[at + i] * 3 + add
        T.dma_copy(out, x[at : at + STRIPE // 2])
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
    if case == "sweep":
        return [(seed_weights, [0])] + [(_sweep_kernel(w), [2, 3]) for w in SWEEP_WORKERS]
    if case == "pairs":
        return [(halves, [1])]
    if case == "ring":
        return [(produce, [0]), (consume, [1])]
    raise ValueError(f"unknown gang case {case}")


@pytest.mark.skipif(os.environ.get("HEXAGON_DSP_ARCH") != "v73" or hlos() != "linux", reason="requires the v73 Linux SDK")
@pytest.mark.parametrize("case", ["smoke", "latency", "exchange", "stream", "pairs", "ring", pytest.param("sweep", marks=HEAVY)])
def test_gangs_offline(tmp_path, case):
    lowered = session.lower_kernels(_kernels(case))
    if case == "exchange":
        cached, dma = (entry[1] for entry in lowered)
        assert "dma_async_submit" not in cached and "peer +" in cached
        before, after = dma.split("tl_gang_barrier(")
        assert before.index("dma_async_wait") < before.index("tl_cooperative_checkpoint")
        assert after.index("tl_cooperative_checkpoint") < after.index("dma_async_submit")
    build_offline(tmp_path, lowered)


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


def _sweep(s, page):
    # Reuse the same two private 512 MiB buffers for all 30 measurements.
    weights = [s.buffer(SWEEP_BYTES, [p]) for p in range(2)]
    samples = [s.buffer(4 * SWEEP_CHUNKS, [p]) for p in range(2)]
    ticks = [s.buffer(16 * max(SWEEP_WORKERS), [p]) for p in range(2)]
    markers = [(np.arange(SWEEP_CHUNKS) + p) % 255 + 1 for p in range(2)]
    for p in range(2):
        s.kernels[0](weights[p], p, process=p)

    def measure(kernel, workers, mib, procs, barrier):
        size = mib << 20
        count = size // CHUNK
        gang = len(procs) == 2
        members = [(kernel, p, [page, weights[p], samples[p], ticks[p], size // INTERVAL, barrier]) for p in procs]
        wall = []
        spans = {p: [] for p in procs}
        for _ in range(4):  # one warmup, then three independent full passes
            s.pipeline([members] if gang else members, 1, control=page if gang else None)
            wall.append(s.last_run_seconds())
            if gang:
                # gang.h stores the two final kernel epochs on lines 2 and 3.
                epochs = _ints(page)[64:128:32]
                np.testing.assert_array_equal(epochs, [mib // barrier if barrier else 0] * 2)
            for p in procs:
                # Measure each DSP from first worker start to last worker
                # finish. Never subtract timestamps from different domains.
                stamps = np.frombuffer(ticks[p].read(workers * 16), dtype="<i8").reshape(workers, 2)
                assert np.all(stamps[:, 1] > stamps[:, 0]) and np.all(stamps[:, 0] > 0)
                spans[p].append((stamps[:, 1].max() - stamps[:, 0].min()) / 19.2e6)
                values = _ints(samples[p])
                np.testing.assert_array_equal(values[:count], markers[p][:count])
                assert not values[count:].any()
                samples[p].write(bytes(samples[p].nbytes))
                ticks[p].write(bytes(ticks[p].nbytes))
        assert min(wall) > 0
        rates = {p: size / 1e9 / statistics.median(spans[p][1:]) for p in procs}
        aggregate = len(procs) * size / 1e9 / statistics.median(wall[1:])
        return rates, aggregate

    print("Median of 3 in GB/s. d3/d4 use kernel time. Aggregate and speedups use agent time including launch and join.", flush=True)
    for mib in SWEEP_MIB:
        for workers, kernel in zip(SWEEP_WORKERS, s.kernels[1:], strict=True):
            solo = []
            prefix = f"{mib} MiB/DSP workers={workers}"
            for p in range(2):
                rates, total = measure(kernel, workers, mib, (p,), 0)
                solo.append(total)
                print(f"{prefix} solo d{s.domains[p]}={rates[p]:.2f} aggregate={total:.2f}", flush=True)
            for barrier in (4, 32, 0):
                rates, total = measure(kernel, workers, mib, (0, 1), barrier)
                label = f"{barrier}MiB" if barrier else "none"
                print(
                    f"{prefix} gang barrier={label} d3={rates[0]:.2f} d4={rates[1]:.2f} aggregate={total:.2f} "
                    f"vs_d3={total / solo[0]:.3f}x vs_d4={total / solo[1]:.3f}x",
                    flush=True,
                )


def _pairs(s):
    """Two gangs in turn, on one process pair and then on two. A wrong order, a
    stale read of the residual or a lost epoch changes the final values."""
    page = s.buffer(s.control_bytes(2))
    x = s.buffer(N * 4)
    init = np.arange(N, dtype="<i4")
    steps = 500
    want = init.astype(np.uint32)
    for _ in range(steps):
        for add in (1, 2):
            want = want * np.uint32(3) + np.uint32(add)
    for pairs in (1, 2):
        plan = [[(s.kernels[0], 2 * (g % pairs) + r, [page, x, r, g + 1]) for r in range(2)] for g in range(2)]

        def check():
            np.testing.assert_array_equal(_ints(x), want.astype("<i4"))
            x.write(init.tobytes())

        x.write(init.tobytes())
        seconds = _measure(s, plan, steps, page, check)
        print(f"pairs={pairs} stages=2 {seconds * 1e6 / steps:.2f} us/step")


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
@heavy_if(os.environ.get("TL_HEXAGON_GANG_CASE") == "sweep")
def test_gangs_device(monkeypatch):
    case = os.environ["TL_HEXAGON_GANG_CASE"]
    assert hlos() == "linux" and os.environ.get("HEXAGON_DSP_ARCH") == "v73"
    monkeypatch.setattr(session, "CALL_TIMEOUT", 45.0)
    print(f"{case} lowering and opening", flush=True)
    pairs = 2 if case == "pairs" else 1
    with session.Session(_kernels(case), processes=2 * pairs, domains=[3, 4] * pairs) as s:
        page = s.buffer(s.control_bytes(2))
        print(f"{case} starting on {s.domains}", flush=True)
        if case in ("smoke", "latency"):
            _latencies(s, page, 1 if case == "smoke" else 10000)
        elif case in ("exchange_one", "exchange", "primed"):
            _all_reduce(s, page, 1 if case == "exchange_one" else STEPS, case == "primed")
        elif case == "stream":
            _weights(s, page)
        elif case == "sweep":
            _sweep(s, page)
        elif case == "pairs":
            _pairs(s)
        else:
            _ring(s, page)
    print(f"{case} verified and closed", flush=True)
