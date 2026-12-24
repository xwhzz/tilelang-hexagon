"""Cross-cDSP synchronization for tensor-parallel stages."""

from tilelang.hexagon import language as T

from . import profile_decode as prof


@T.macro
def gang_barrier(control, w, clock, pending: int = 0):
    """Publish completed writes, with one participant per cDSP even on error.
    The worker's newest `pending` DMA groups may stay in flight: loads that it
    submitted after its last write to a shared buffer."""
    T.dma_wait(pending)
    prof.stop(clock, prof.DMA)
    prof.sync(clock)
    if w == 0:
        prof.start(clock)
        T.evaluate(T.call_extern("int32", "tl_gang_barrier", control.access_ptr("rw")))
        prof.stop(clock, prof.BARRIER)
    prof.sync(clock)
    prof.start(clock)


def ready(bf, active=True):
    """`active`, and in a gang (bf.tp) no failed barrier. After a failure a
    worker skips the DMA and compute that depend on the peer, but still
    reaches the same cooperative checkpoints, as idle workers do."""
    if not bf.tp:
        return active
    ok = T.call_extern("int32", "tl_gang_ok") != 0
    return ok if active is True else T.And(active, ok)


@T.macro
def gather(shared, start, width: int, local, control, w, pending: int = 0):
    """Load columns [start, start + width) of a shared row, once every worker
    of both cDSPs has published its own. `pending` as for gang_barrier."""
    gang_barrier(control, w, None, pending)
    if T.call_extern("int32", "tl_gang_ok") != 0:
        T.dma_copy(shared[:, start : start + width], local)
        T.dma_wait()
