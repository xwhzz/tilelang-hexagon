"""End a strict decode step by publishing its prediction."""

from tilelang import tvm
from tilelang.hexagon import language as T

MAX_STOPS = 8


def make_control(max_tokens: int, *, cached_tokens: bool = False):
    """Read the head's output on its own process, including the stopping token."""
    writeback = tvm.ir.Op.get("tl.hexagon_cache_writeback")

    @T.prim_func
    def control(
        tokens: T.Tensor((max_tokens,), "int32"),
        stops: T.Tensor((MAX_STOPS,), "int32"),
        t: T.int32,
        n_forced: T.int32,
        n_new: T.int32,
    ):
        with T.Kernel(1):
            token = T.alloc_shared((1,), "int32")
            ids = T.alloc_shared((MAX_STOPS,), "int32")
            if cached_tokens:
                T.annotate_dma_only(stops)
            else:
                T.annotate_dma_only(stops, tokens)
            if t + 1 >= n_forced and t + 1 < max_tokens:
                at = T.max(0, T.min(t + 1, max_tokens - 1))
                if cached_tokens:
                    # Single-process LFM reads its own cached stores. Publish
                    # this word before the read-only DMA load bypasses L2.
                    T.evaluate(T.call_intrin("int32", writeback, tokens.access_ptr("r", offset=at, extent=1), 4, 1, 4))
                T.dma_copy(tokens[at : at + 1], token[0:1])
                T.dma_copy(stops, ids)
                T.dma_wait()
                T.evaluate(T.call_extern("int32", "tl_sched_emit", 0, token[0]))
                if t + 2 - n_forced >= n_new or tvm.tirx.any(*[token[0] == ids[i] for i in range(MAX_STOPS)]):
                    T.evaluate(T.call_extern("int32", "tl_sched_stop"))

    return control
