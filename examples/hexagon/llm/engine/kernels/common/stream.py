"""The weight streams of the megakernels, and the decode's w4a16 GEMV blocks.

A decode step reads every weight once, in an order fixed ahead: phase by
phase, block by block. Each worker program streams its share of the blocks
into a ring of VTCM slots with ``T.dma_copy``, ``depth`` blocks ahead of the
one it multiplies, across phase boundaries: the first blocks of a phase
arrive while the workers still finish the last one and meet at
``T.sync_grid()``.

A block is ``block`` rows (output channels) of one slice of a projection's
columns (its K), contiguous in the bundle (``weights/bundle.py``), so one DMA brings
it: a 4-bit ``Projection``'s codes in the panel layout and their scales (two
DMA groups), or fp16 ``Weights`` in Crouton tiles (one). The schedule is
planned in Python while the kernel is traced: a ``Stream`` knows every phase
of the step, so the blocks a loop submits at its end are the next phase's.
Blocks of one shape share a ring. A step that a loop repeats, a token of a
generation, is a cycle: its last blocks submit the first ones of the next
round. The prefill streams each layer's phases in two streams that share their
rings, for the layer its loop is at.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

from ...weights.q4_layout import BLOCK, GROUP, HEAD_BLOCK, scale_block
from . import profile_decode as prof


@dataclass
class Projection:
    """A stacked projection of the bundle: codes [L, S, N, cols] in the panel
    layout, S slices of its columns, and their fp16 scales
    [L, S, N / block, cols / group, block]. A block's ring slots are its
    codes' and its scales'."""

    w: object
    s: object
    group: int = GROUP
    block: int = BLOCK
    bits: int = 4
    # DMA groups a block takes.
    groups = 2

    @classmethod
    def head(cls, w, s):
        return cls(w, s, int(w.shape[3]), HEAD_BLOCK, bits=8)

    @property
    def cols(self) -> int:
        return int(self.w.shape[3])

    @property
    def slices(self) -> int:
        return int(self.w.shape[1])

    def key(self):
        return (self.bits, self.block, self.cols, self.group)

    def rings(self, depth: int) -> tuple:
        return (
            T.alloc_shared((depth, self.block, self.cols), f"int{self.bits}"),
            T.alloc_shared((depth, *scale_block(self.cols, self.block, self.group)), "float16"),
        )

    def layouts(self, rings) -> dict:
        """The codes keep the panel layout they stream in."""
        return {self.w: make_hvx_panel_layout(self.w), rings[0]: make_hvx_panel_layout(rings[0])}

    def submit(self, rings, layer, sl, row, k):
        submit(self.w, self.s, *rings, layer, sl, row, k, self.block)


@dataclass
class Weights:
    """An fp16 projection of the bundle as the HMX weight operand, w [K, N] in
    Crouton tiles, or a stack of them [L, K, N]: a block is `block` of its N
    (whole panels of 32) by a slice of `cols` of its K (whole tiles), in the
    first `cols` of a ring slot of that layout. A slot holds `ring_cols` of K
    (`cols` by default), so that projections of different K share a ring."""

    w: object
    block: int
    cols: int
    ring_cols: int | None = None
    groups = 1

    @property
    def slices(self) -> int:
        return int(self.w.shape[-2]) // self.cols

    @property
    def slot_cols(self) -> int:
        return self.ring_cols or self.cols

    def key(self):
        return ("float16", self.block, self.slot_cols)

    def rings(self, depth: int) -> tuple:
        return (T.alloc_shared((depth, self.slot_cols, self.block), "float16"),)

    def layouts(self, rings) -> dict:
        return {self.w: make_hmx_weight_layout(self.w), rings[0]: make_hmx_weight_layout(rings[0])}

    def submit(self, rings, layer, sl, row, k):
        submit_tiles(self.w, rings[0], layer, sl, row, k, self.cols, self.block, len(self.w.shape) == 3)


@dataclass
class Phase:
    """One worker's share of a GEMV of the step: `blocks` blocks of layer
    `layer` (a Python or a TIR index), block b being rows [row(b), row(b) +
    proj.block) of slice slice(b). `row` and `slice` take a Python or a TIR
    index."""

    proj: Projection
    layer: int
    blocks: int
    row: Callable
    slice: Callable = lambda b: 0

    @classmethod
    def rows(cls, proj: Projection, layer: int, row0, blocks: int) -> Phase:
        """Consecutive blocks of rows from row0, all slices of each in turn."""
        S = proj.slices
        return cls(proj, layer, blocks * S, lambda b: row0 + b // S * proj.block, lambda b: b % S)


@T.macro
def submit(w, s, ring_w, ring_s, layer, sl, row, k, rows: int):
    """The codes and the scales of rows [row, row + rows) of slice sl: two DMA
    groups."""
    T.dma_copy(w[layer, sl, row : row + rows, :], ring_w[k, :, :])
    T.dma_copy(s[layer, sl, row // rows, :, :], ring_s[k, :, :])


@T.macro
def submit_tiles(w, ring, layer, sl, row, k, cols: int, block: int, stacked: bool):
    """Columns [row, row + block) of slice sl of w's K (of layer `layer` of a
    stack), whole Crouton tiles: one DMA group."""
    if stacked:
        T.dma_copy(w[layer, sl * cols : (sl + 1) * cols, row : row + block], ring[k, 0:cols, :])
    else:
        T.dma_copy(w[sl * cols : (sl + 1) * cols, row : row + block], ring[k, 0:cols, :])


@T.macro
def steady(ph: Phase, rings, base, n: int, depth: int, consume, clock):
    """Blocks [0, n) of phase ph, the first in ring position `base`: each waits
    for itself, is consumed, and submits the block `depth` later of the same
    phase."""
    p = ph.proj
    for b in T.serial(n):
        prof.start(clock)
        T.dma_wait(p.groups * (depth - 1))
        prof.stop(clock, prof.WAIT)
        consume(b, *rings, (base + b) % depth)
        p.submit(rings, ph.layer, ph.slice(b + depth), ph.row(b + depth), (base + b + depth) % depth)


@T.macro
def last(b: int, rings, k, pending: int, consume, clock):
    prof.start(clock)
    T.dma_wait(pending)
    prof.stop(clock, prof.WAIT)
    consume(b, *rings, k)


class Stream:
    """A worker's DMA schedule over the phases of a step. With `cycle`, the
    index of the loop that repeats the step (a TIR variable), the last blocks
    of a round submit the first ones of the next. Streams that run one after
    another, each drained before the next begins, can share their rings:
    pass the same dict as `rings`."""

    def __init__(self, phases: list, depth: int, cycle=None, rings: dict | None = None):
        self.phases = phases
        self.depth = depth
        self.cycle = cycle
        # One ring per block shape, `depth` slots of each of its buffers.
        self.rings = {} if rings is None else rings
        for ph in phases:
            key = self._key(ph)
            if key not in self.rings:
                self.rings[key] = ph.proj.rings(depth)
        # The ring position of each phase's first block in a round, and the
        # blocks of a round per ring.
        self.base, self.count = [], {}
        for ph in phases:
            key = self._key(ph)
            self.base.append(self.count.get(key, 0))
            self.count[key] = self.count.get(key, 0) + ph.blocks
        self.items = [(i, b) for i, ph in enumerate(phases) for b in range(ph.blocks)]

    def layouts(self) -> dict:
        """The layouts of the projections and of their rings, for
        T.annotate_layout."""
        out = {}
        for ph in self.phases:
            out.update(ph.proj.layouts(self.rings[self._key(ph)]))
        return out

    @staticmethod
    def _key(ph: Phase):
        return ph.proj.key()

    def _base(self, i: int, round_=None):
        """The ring position of phase i's first block, in round `round_` (the
        current one by default) of a cycle."""
        if self.cycle is None:
            return self.base[i]
        r = self.cycle if round_ is None else round_
        return r * self.count[self._key(self.phases[i])] + self.base[i]

    def _submit(self, i: int, b: int, round_=None):
        ph = self.phases[i]
        ph.proj.submit(self.rings[self._key(ph)], ph.layer, ph.slice(b), ph.row(b), (self._base(i, round_) + b) % self.depth)

    def _pending(self, item: int, in_flight: int) -> int:
        """The DMA groups of the `in_flight - 1` blocks after `item`, which
        may stay in flight while it is consumed."""
        n = len(self.items)
        return sum(self.phases[self.items[(item + j) % n][0]].proj.groups for j in range(1, in_flight))

    @property
    def prologue_groups(self) -> int:
        """The DMA groups that `prologue` submits."""
        return sum(self.phases[i].proj.groups for i, _ in self.items[: self.depth])

    def prologue(self):
        """Submit the first `depth` blocks of the step (of round 0 of a cycle)."""
        for i, b in self.items[: self.depth]:
            self._submit(i, b, 0)

    def begin(self, cycle):
        """Start the rounds of a cycle: `cycle` is the loop's index."""
        self.cycle = cycle

    def _next(self, offset: int):
        """Prefetch one block of the next round."""
        self._submit(*self.items[offset], self.cycle + 1)

    def newer(self, i: int) -> int:
        """The DMA groups that run(i) submits after its `publish`."""
        ahead = sum(q.blocks for q in self.phases[: i + 1]) - 1 + self.depth
        return self.phases[self.items[ahead][0]].proj.groups if ahead < len(self.items) else 0

    def run(self, i: int, consume, clock=None, publish=None):
        """Phase i: `consume(b, *rings, k)` each block b, in slot k of the
        rings (a projection's codes and scales, or its weights), once it
        arrives, keeping `depth` blocks in flight.

        `publish()` submits copies of the phase's results between the last
        block's use and the prefetch that replaces it. A wait for the copies
        can then leave that prefetch in flight (``newer``)."""
        ph = self.phases[i]
        d = self.depth
        first = sum(q.blocks for q in self.phases[:i])
        rings = self.rings[self._key(ph)]
        n = max(0, ph.blocks - d)
        if n > 0:
            steady(ph, rings, self._base(i), n, d, consume, clock)
        # The last blocks submit the next phases' first ones, of the next round
        # past the end of a cycle's.
        for b in range(n, ph.blocks):
            item = first + b
            ahead = item + d
            in_flight = d if self.cycle is not None else min(d, len(self.items) - item)
            last(b, rings, (self._base(i) + b) % d, self._pending(item, in_flight), consume, clock)
            if publish is not None and b == ph.blocks - 1:
                publish()
            if ahead < len(self.items):
                self._submit(*self.items[ahead])
            elif self.cycle is not None:
                self._next(ahead - len(self.items))


@T.macro
def _quantize_element(src, xq, amax, i, k):
    # Divide in this order and round halves away from zero on both schedules.
    # weights.evaluate.quantize_int16 is the host reference's copy.
    v = src[i, k] * (T.float32(32767) / T.max(amax[0], T.float32(1e-30)))
    xq[i, k] = T.Cast("int16", v + T.if_then_else(v >= T.float32(0), T.float32(0.5), T.float32(-0.5)))


@T.macro
def quantize(src, xq, sa, amax, K: int, grouped: bool = False):
    """Quantize a row to int16 with a single fp32 scale. The grouped
    schedule keeps four 64-lane casts together in the Qwen3 layer loop."""
    T.reduce_absmax(src, amax, dim=1)
    if grouped:
        for block in T.serial(K // 256):
            for group in list(range(4)):
                for j in T.Parallel(64):
                    k = block * 256 + group * 64 + j
                    _quantize_element(src, xq, amax, 0, k)
    else:
        for i, k in T.Parallel(1, K):
            _quantize_element(src, xq, amax, i, k)
    sa[0] = T.max(amax[0], T.float32(1e-30)) / T.float32(32767)


@T.macro
def gemv_block(xq, sa, ring_w, ring_s, k, acc, c0, cols: int, G: int, clear, clock=None):
    """acc[0, j] (+)= sa[0] sum_g ring_s[k, g, j] sum_{c in g} ring_w[k, j, c] xq[0, c0 + c]:
    the block in slot k, a slice of `cols` columns from c0, with its fp16
    scales per G columns; `clear` starts acc over."""
    prof.start(clock)
    T.gemm_blockscaled(
        xq[:, c0 : c0 + cols],
        ring_w[k, :, :],
        acc,
        sa,
        ring_s[k, :, :],
        transpose_B=True,
        clear_accum=clear,
        k_start=0,
        sf_a_granularity_k=cols,
        sf_b_granularity_k=G,
    )
    prof.stop(clock, prof.GEMV)
