"""The mixture-of-experts FFN of the Q4 decode (LFM2-MoE): routing and the expert phase.

Every worker routes the token itself. All of them compute the same routes
from the same data, so they exchange nothing:

- the fp32 logits of the E experts, from the fp32 FFN-normed vector and the
  layer's router, which the workers bring into VTCM they share, E / NW rows
  each, while the operator phase streams (``Experts.load_router``). Each
  expert keeps 32 running lanes over the columns and reduces them once: in
  hexagon-sim that takes 14.3k cycles on v79 and 17.6k on v73 at D = 2048,
  against 24.5k or more for a reduction per 128 columns on either;
- the sigmoid of each logit in fp64, rounded to fp32, which is
  weights.moe.sigmoid bit for bit, so that a host reference using it routes
  as the device does. Then the expert's fp32 bias;
- the top k by repeated maxima, the lowest expert first among equal scores;
- the weights, each selected sigmoid over their sum plus 1e-6.

Each selection slot's expert then streams in a ``Stream`` of its own, on the
worker that owns the slot (``Experts.run``): its w1 and w3 blocks, SwiGLU,
the hidden vector quantized to int16 with the expert's own scale, and its w2
blocks over the K-slices, whose rows it stores times the routing weight.
After a grid sync the residual adds the k weighted outputs, summed in top-k
order (``combine``), the order the prefill sums them in too.

The experts' streams have rings of their own, so the dense stream keeps its
next blocks in flight in its rings while the experts run: those groups are
older than the experts', and a wait completes the oldest groups first.

Two rules make the routed expert index correct:
- clamp it into [0, E) with T.max/T.min. DMA lowering proves every copy's
  region in bounds, and it cannot see that a routed index is.
- pass it inline (``Experts.stream`` does). A name assigned in the kernel
  body binds its value there, before the router has run.
"""

from __future__ import annotations

from tilelang import tvm
from tilelang.hexagon import language as T

from ...weights.q4_layout import BLOCK, GROUP
from .q4 import DEPTH
from .stream import Phase, Projection, Stream, gemv_block, quantize

LANES = 32  # fp32 lanes of an HVX register: the router's columns a step
# The accurate HVX sigmoid (route's exact=False), also under
# tl.enable_fast_math, which turns T.sigmoid into the fast one.
_SIGMOID = tvm.ir.Op.get("tl.hexagon_sigmoid")
_MASKED = -3.0e38  # a selected expert's score, below every other
_NOT_BEST = 3.0e38  # above every expert index


@T.macro
def router_logits(rv, hf, lanes, logit, E: int, D: int):
    """logit[e] = sum_c rv[e, c] hf[0, c] in fp32 for the E rows of rv [E, D]:
    lane j of `lanes` [E, LANES] sums columns j, j + LANES, ..., then the lanes
    are reduced. weights.moe.router_logits sums in the same order."""
    T.clear(lanes)
    for c in T.serial(D // LANES):
        for e, j in T.Parallel(E, LANES):
            lanes[e, j] = lanes[e, j] + rv[e, c * LANES + j] * hf[0, c * LANES + j]
    T.reduce_sum(lanes, logit, dim=1)


def _sum(values):
    """values[0] + values[1] + ..., added in that order."""
    total = values[0]
    for v in values[1:]:
        total = total + v
    return total


@T.macro
def route(logit, bias, s, score, idx, best, besti, sel, wts, E: int, top_k: int, exact: bool = True):
    """The experts sel[0 : top_k], best first, and their weights wts, from the
    fp32 logits logit(j) and biases bias(j) of the E experts: s = sigmoid,
    the top k of s + bias, then s[sel] / (sum of s[sel] + 1e-6). s, score
    and idx are [1, E] and best, besti [1] fragments; sel and wts are local.

    `exact` takes the sigmoid in fp64, rounded to fp32: weights.moe.sigmoid
    bit for bit. Otherwise it is the accurate HVX sigmoid, within about 1e-6
    of that, so near ties can break unlike the host's. Fast math changes
    neither."""
    if exact:
        # A libm exp a logit. In hexagon-sim that adds about 9k cycles a
        # route (4.4 us) to the HVX sigmoid's; the decode's router path, about
        # 13 us then, still ends under the ~27 us of DMA that the dense stream
        # keeps in flight across it.
        for j in T.serial(E):
            s[0, j] = T.Cast("float32", T.float64(1) / (T.float64(1) + T.exp(-T.Cast("float64", logit(j)))))
    else:
        for j in T.Parallel(E):
            s[0, j] = T.call_intrin("float32", _SIGMOID, logit(j))
    for j in T.Parallel(E):
        score[0, j] = s[0, j] + bias(j)
    for k in T.unroll(top_k):
        T.reduce_max(score, best, dim=1)
        # The lowest expert at the maximum.
        for i, j in T.Parallel(1, E):
            idx[i, j] = T.if_then_else(score[i, j] == best[0], T.Cast("float32", j), T.float32(_NOT_BEST))
        T.reduce_min(idx, besti, dim=1)
        # NaN scores leave no expert at the maximum. Keep the lookup in s
        # within bounds then.
        sel[k] = T.max(0, T.min(T.Cast("int32", besti[0]), E - 1))
        wts[k] = s[0, sel[k]]
        for i, j in T.Parallel(1, E):
            score[i, j] = T.if_then_else(j == sel[k], T.float32(_MASKED), score[i, j])
    total = _sum([wts[k] for k in range(top_k)]) + T.float32(1e-6)
    for k in T.unroll(top_k):
        # Fast math turns an fp32 division into an approximate one, not an
        # fp64 one. Rounded to fp32, the fp64 quotient of two floats is their
        # correctly rounded fp32 quotient (53 >= 2 * 24 + 2 bits).
        wts[k] = T.Cast("float32", T.Cast("float64", wts[k]) / T.Cast("float64", total))


@T.macro
def swiglu_block(b, rw, rs, k, xq, sa, acc, D: int, gate, h):
    """An expert's w13 block b: w1 (even b) or w3 (odd) of hidden block b // 2.
    After w3, silu(w1 x) * (w3 x) into h."""
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, GROUP, True)
    if b % 2 == 0:
        for j in T.Parallel(BLOCK):
            gate[0, j] = acc[0, j]
    else:
        for j in T.Parallel(BLOCK):
            h[0, b // 2 * BLOCK + j] = gate[0, j] * T.sigmoid(gate[0, j]) * acc[0, j]


@T.macro
def weighted_rows(b, rw, rs, k, hq, sh, acc, cols: int, slices: int, part, slot, weight):
    """An expert's w2 block b: K-slice b % slices of row block b // slices.
    After the last slice, the rows times the routing weight into part[slot]."""
    gemv_block(hq, sh, rw, rs, k, acc, (b % slices) * cols, cols, GROUP, b % slices == 0)
    if b % slices == slices - 1:
        for j in T.Parallel(BLOCK):
            part[slot, b // slices * BLOCK + j] = weight * acc[0, j]


@T.macro
def combine(x, part, y, row0, rows: int, top_k: int):
    """Rows [row0, row0 + rows) of the residual after the experts: x plus the
    weighted expert outputs part [top_k, D], summed in top-k order. y may be x."""
    for j in T.Parallel(rows):
        y[0, row0 + j] = x[0, row0 + j] + _sum([part[k, row0 + j] for k in range(top_k)])


@T.macro
def _load_rows(router, layer, rv, r0, rows: int):
    T.dma_copy(router[layer, r0 : r0 + rows, :], rv[r0 : r0 + rows, :])


class Experts:
    """A stage's MoE layers in the bundle's layout, and the routing and expert
    state of one worker. Build it in the kernel body: it allocates that state.

    w13 [L·E, 1, 2F, D] and w2 [L·E, S, D, F / S] stack the Q4 experts of the
    L layers, expert e of layer l at l·E + e: w1's rows then w3's, and w2 in S
    K-slices, each with its fp16 scales. router [L, E, D] and bias [L, E] are
    fp32. Each worker routes; the routes are in ``sel`` and ``wts`` (local).
    """

    def __init__(self, w13, w13_s, w2, w2_s, router, bias, top_k: int):
        L, E, D = (int(n) for n in router.shape)
        stacked, s13, rows13, cols13 = (int(n) for n in w13.shape)
        stacked2, S, rows2, cols2 = (int(n) for n in w2.shape)
        F = rows13 // 2
        if tuple(int(n) for n in bias.shape) != (L, E) or stacked != L * E or stacked2 != L * E:
            raise ValueError(
                f"router {router.shape}, bias {bias.shape}, w13 {w13.shape} and w2 {w2.shape} must stack the same {L}x{E} experts"
            )
        if s13 != 1 or cols13 != D or rows2 != D or S * cols2 != F:
            raise ValueError(f"w13 must be [L*E, 1, 2F, {D}] and w2 [L*E, S, {D}, F/S]; got {w13.shape} and {w2.shape}")
        if F % BLOCK or D % BLOCK or cols2 % GROUP or D % LANES or not 1 <= top_k <= E:
            raise ValueError(f"unsupported MoE shapes: D={D}, F={F}, {S} w2 slices, E={E}, top_k={top_k}")
        self.p13, self.p2 = Projection(w13, w13_s), Projection(w2, w2_s)
        self.router, self.bias = router, bias
        self.E, self.D, self.F, self.top_k = E, D, F, top_k
        # The layer's router, in VTCM all the workers share.
        self.rv = T.alloc_global((E, D), "float32", scope="global.vtcm")
        self.lanes = T.alloc_fragment((E, LANES), "float32")
        self.logit = T.alloc_fragment((E,), "float32")
        self.s = T.alloc_fragment((1, E), "float32")
        self.score = T.alloc_fragment((1, E), "float32")
        self.idx = T.alloc_fragment((1, E), "float32")
        self.best = T.alloc_fragment((1,), "float32")
        self.besti = T.alloc_fragment((1,), "float32")
        # Local: a fragment's accesses need one index pattern, and a route is
        # written at its rank and read at a worker's slot.
        self.sel = T.alloc_local((top_k,), "int32")
        self.wts = T.alloc_local((top_k,), "float32")
        self.acc = T.alloc_fragment((1, BLOCK), "float32")
        self.gate = T.alloc_fragment((1, BLOCK), "float32")
        self.h = T.alloc_fragment((1, F), "float32")
        self.hq = T.alloc_fragment((1, F), "int16")
        self.sh = T.alloc_fragment((1,), "float32")
        self.amax = T.alloc_fragment((1,), "float32")
        # The experts' rings, which every expert Stream of this worker shares.
        self.rings = {}
        self.streams = []

    def index(self, layer: int, slot):
        """The stacked index of the expert in selection slot `slot` of the
        stack's layer `layer`, clamped so that DMA lowering can bound it."""
        return layer * self.E + T.max(0, T.min(self.sel[slot], self.E - 1))

    def stream(self, layer: int, slot) -> Stream:
        """The Stream of the expert in slot `slot` (an int, or the worker's
        index) of the stack's layer `layer`: its w1/w3 blocks, then its w2
        blocks. Build every one before T.annotate_layout, and run it after
        ``route``."""
        e = self.index(layer, slot)
        F = self.F
        st = Stream(
            [Phase(self.p13, e, 2 * F // BLOCK, lambda b: b % 2 * F + b // 2 * BLOCK), Phase.rows(self.p2, e, 0, self.D // BLOCK)],
            DEPTH,
            rings=self.rings,
        )
        self.streams.append(st)
        return st

    def layouts(self) -> dict:
        """The layouts of the expert stacks and rings, for T.annotate_layout."""
        out = {}
        for st in self.streams:
            out.update(st.layouts())
        return out

    def load_router(self, layer: int, w, nw: int):
        """Submit worker w's E / nw rows of layer `layer`'s router to the
        shared VTCM: one DMA group, which the worker's next waits complete.
        A grid sync then publishes all of them before ``route``."""
        if self.E % nw:
            raise ValueError(f"{nw} workers cannot share the rows of {self.E} experts")
        rows = self.E // nw
        _load_rows(self.router, layer, self.rv, w * rows, rows)

    def route(self, layer: int, hf):
        """The routes of hf [1, D], the fp32 FFN-normed vector, by layer
        `layer`'s router (``load_router``): sel and wts."""
        router_logits(self.rv, hf, self.lanes, self.logit, self.E, self.D)
        logit, bias = self.logit, self.bias
        route(
            lambda j: logit[j],
            lambda j: bias[layer, j],
            self.s,
            self.score,
            self.idx,
            self.best,
            self.besti,
            self.sel,
            self.wts,
            self.E,
            self.top_k,
        )

    def run(self, st: Stream, slot, xq, sa, part, clock=None):
        """The expert of `st` (``stream``) on the int16 FFN input (xq, sa):
        w1 and w3, SwiGLU, the hidden vector to int16 with its own scale,
        then w2, its rows times wts[slot] into part[slot, :]."""
        p2 = self.p2
        st.prologue()
        st.run(0, lambda b, rw, rs, k: swiglu_block(b, rw, rs, k, xq, sa, self.acc, self.D, self.gate, self.h), clock)
        quantize(self.h, self.hq, self.sh, self.amax, self.F)
        st.run(
            1,
            lambda b, rw, rs, k: weighted_rows(b, rw, rs, k, self.hq, self.sh, self.acc, p2.cols, p2.slices, part, slot, self.wts[slot]),
            clock,
        )
