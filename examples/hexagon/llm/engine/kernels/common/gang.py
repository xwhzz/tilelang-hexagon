"""Cross-cDSP synchronization for tensor-parallel stages."""

from tilelang.hexagon import language as T

from . import decode_profile as prof


@T.macro
def gang_barrier(control, w, clock):
    """Publish completed writes, with one participant per cDSP even on error."""
    T.dma_wait()
    prof.stop(clock, prof.DMA)
    prof.sync(clock)
    if w == 0:
        prof.start(clock)
        T.evaluate(T.call_extern("int32", "tl_gang_barrier", control.access_ptr("rw")))
        prof.stop(clock, prof.BARRIER)
    prof.sync(clock)
    prof.start(clock)
