"""Optional worker-local tensor-parallel cycle counters. Only the final totals go to DDR."""

from tilelang.hexagon import language as T

PHASES = ("embed", "qkv", "attention", "out", "gate/up", "down", "head")
FIELDS = ("total", "weight_wait", "gemv", "local_sync", "barrier", "exchange_dma")
TOTAL, WAIT, GEMV, SYNC, BARRIER, DMA = range(len(FIELDS))


def enabled(requested, tensor_parallel, *, error="decode profiling requires tensor parallelism"):
    """Only a tensor-parallel decode has per-rank counter buffers."""
    if requested and not tensor_parallel:
        raise ValueError(error)
    return requested


def shape(steps, workers):
    """One rank's counter buffer, shared by the planner, kernel and reader."""
    return steps, workers, len(PHASES), len(FIELDS)


class Clock:
    def __init__(self):
        self.words = T.alloc_local((len(PHASES), len(FIELDS)), "int64")
        self.stamp = T.alloc_local((2,), "int64")
        self.phase = 0

    def select(self, phase):
        self.phase = PHASES.index(phase)


@T.macro
def start(clock, slot: int = 0):
    if clock is not None:
        clock.stamp[slot] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))


@T.macro
def stop(clock, field: int, slot: int = 0):
    if clock is not None:
        end = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
        clock.words[clock.phase, field] += end - clock.stamp[slot]


@T.macro
def phase(clock, name):
    if clock is not None:
        stop(clock, TOTAL, 1)
        clock.select(name)
        start(clock, 1)


@T.macro
def sync(clock):
    start(clock)
    T.sync_grid()
    stop(clock, SYNC)
