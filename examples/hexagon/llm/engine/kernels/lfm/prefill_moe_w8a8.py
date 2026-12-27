"""LFM2-MoE W8A8 prefill: a batch of prompt rows through a stage, a
contiguous range of the layers, a call.

The staged decode (decode_moe_q4.py) runs a token through a stage a call.
This kernel runs a batch through the same stage, on the same weights, KV
cache and conv state, as Qwen3's staged prefill (qwen3/prefill_w8a8.py) runs
its stages, a batch a pipeline step:

- the first stage embeds the batch's tokens;
- the fp32 residual of the batch crosses stages by DMA, in ``batch_x``;
- each stage writes its layers' KV cache and conv state, from which the
  decode continues.

The stage's layers run in a loop, as LFM2's token-batch prefill
(lfm/prefill_w8a8.py) runs LFM2's. The conv and attention operators and the
dense FFN of the first layers are that kernel's, on its macros. A MoE
layer's FFN groups the batch's rows by expert:

- the FFN-norm pass normalizes each row, computes its router logits in fp32
  from the layer's router in VTCM and routes it, eight rows at a time, with
  the decode's macros (common/moe.py), and quantizes it, the codes to DDR
  (``codes``);
- the workers build the routing table, a counting sort of the routes: each
  expert's count and offset, its rows' tokens and weights, and the slot of
  each token's k-th expert, each worker the rows it routed;
- each expert with rows gathers them from ``codes`` by DMA, eight a wave,
  and runs the dense FFN's panel loops over them: w1 and w3, SwiGLU, the
  hidden rows quantized with the routing weight folded into their scale,
  and w2, whose rows go to the expert's slots of ``expert_out``;
- each token then adds its experts' rows to the residual in top-k order,
  the decode's sum (common/moe.combine).

Data-dependent DMA follows the rules of common/moe.py: every routed index
is clamped, and every copy loop of a data-dependent count waits inside it.

In a two-cDSP gang (``tensor_parallel``) both members run every layer, each on
its half of the output columns of every projection and expert, its KV heads
and its channels' conv state: the weights and state of the tensor-parallel
decode. A column's arithmetic does not change, so the results equal the layer
split's bit for bit. The members exchange whole rows by DMA, at five gang
barriers a MoE layer:

- the operator's output, in hid;
- the residual after out_proj, in x;
- the FFN input's codes, in codes, with each row's scale and routes, in
  routes. Each member normalizes and routes every other 32 rows;
- the hidden rows of all the experts, in hidden: an expert's scale needs a
  complete row. So one loop runs every expert's w1 and w3, and after the
  barrier another runs every w2;
- the residual after the experts, in x.

A dense layer has four: its hidden rows go through hid, which out_proj has
read by then, and it quantizes the whole FFN input on both members. A buffer
is written again only after another exchange, whose barrier the peer enters
once it has read the buffer.
"""

from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout
from tilelang.hexagon.target import hexagon_arch

from ...model.config import Config
from ..common.attention import KEYS
from ..common.gang import gang_barrier, ready
from ..common.moe import route, router_logits
from ..common.profile_prefill import (
    BARRIER,
    EPILOGUE,
    GEMM,
    MOE_COUNTERS,
    MOE_PHASES,
    QUANTIZE,
    ROUTER_LOGITS,
    ROUTES,
    WEIGHT_WAIT,
    finish,
    moe_profile_words,
    profile_batches,
    start,
    wait,
)
from ..common.w8a8 import ATT, B, OUTLINE, R, activation_code, quant_multipliers, weight_tile, workspace_view
from . import decode_moe_q4 as stage
from .prefill_w8a8 import DOWN_ROWS, GATE_ROWS, convolve, down, fetch_panel, flash, flash_workspace, gate_up, prepare, project
from .prefill_w8a8 import gemm_chunk, qkv, quantize, quantize_down, residual, shared_col

# The kernel's buffer arguments, in order: the decode's weights, KV cache and
# conv state (decode_moe_q4.stage_shapes), then the prefill's own. The scalars
# pos0, n and batch, the pipeline step, follow.
SCRATCH = ("batch_x", "hid", "queries", "codes", "expert_out")
BUFFER_ARGS = (*stage.STACKS, "embed", "embed.scale", "cos", "sin", "kv_k", "kv_v", "conv_state", *SCRATCH, "tokens")
# A gang's: its members share batch_x, hid, codes, hidden and routes, and meet
# at the control page. The member's rank follows, before pos0. A profiled
# kernel's profile comes before the control page.
SHARED = ("batch_x", "hid", "codes", "hidden", "routes")
GANG_ARGS = (*BUFFER_ARGS[:-1], "hidden", "routes", "tokens", "control")
MEMBERS = stage.MEMBERS
GATHER = 8  # expert rows a gather wave: one DMA each
NORM_BYTES = 108  # a norm pass's workspace, a column: 8-row ring, rows, codes and weight (LFM2's quantize)
ROUTE_ROWS = 8  # rows a routing step takes: LFM2's norm pass's group
SLAB = 512  # rows of a w2 pass, whose fp32 sums each worker holds
ROUTE_SPAN = ROUTE_ROWS * stage.NW  # consecutive rows that a gang member's workers route
COMBINE = 2  # rows a combine wave: each with its top-k expert rows
# A worker's profile timestamps after the three that profile_prefill.start
# keeps (_clock): the last barrier's exit, and the current expert's start.
MARK, EXPERT = 3, 4


@dataclass(frozen=True)
class Plan:
    """The stage's shapes and row spans for `tb`-row batches."""

    tb: int
    parts: int  # K-slices of the dense w2 (0 without dense layers)
    fq: int  # their width
    parts_e: int  # K-slices of an expert's w2
    fq_e: int
    slab: int  # rows of a dense w2 pass
    slab_e: int  # rows of an expert's w2 pass
    aq_rows: int  # packed activation rows: the batch, or a w2 pass's slices
    top_k: int

    @property
    def slots(self) -> int:
        """Rows of expert_out: top_k a row, then room for a w2 pass's last
        store, which covers whole spans of rows."""
        return self.tb * self.top_k + self.slab_e

    @property
    def hidden_rows(self) -> int:
        """Rows of a gang's hidden: top_k a row, then room for the last
        expert's last store, which covers a whole 64-row block."""
        return self.tb * self.top_k + R


def schedule(c: Config, shapes: dict, layers: range, tb: int) -> Plan:
    """Check the bundle's slices for the prefill of stage `layers` and choose
    its row spans: the experts' w2 in passes of up to SLAB rows, the dense
    w2 in passes whose K-slices fit the packed rows of that."""
    if tb <= 0 or tb % ATT:
        raise ValueError(f"the LFM2-MoE prefill's batch must be a positive multiple of {ATT} rows, got {tb}")
    m = c.moe
    if c.head_dim != B or m.ff % B or c.dim % B or (c.heads * B) % c.dim:
        raise ValueError("the LFM2-MoE prefill needs 64-wide heads and whole 64-column panels")
    dense = sum(not c.is_moe_layer(i) for i in layers)
    _, parts_e, rows_e, fq_e = shapes["moe.w2"]
    if parts_e * fq_e != m.ff or rows_e != c.dim or parts_e < 2:
        raise ValueError(f"the experts' w2 must be [L*E, S, {c.dim}, {m.ff}/S] in at least two K-slices, got {shapes['moe.w2']}")
    slab_e = min(tb, SLAB)
    aq_rows = max(tb, parts_e * slab_e)
    parts = fq = slab = 0
    if dense:
        _, parts, _, fq = shapes["ffn.w2"]
        # A dense pass's slices share the packed rows of an expert pass.
        fits = [rows for rows in range(ATT, tb + 1, ATT) if tb % rows == 0 and parts * rows <= aq_rows]
        slab = max(fits, default=ATT)
        aq_rows = max(aq_rows, parts * slab)
    return Plan(tb, parts, fq, parts_e, fq_e, slab, slab_e, aq_rows, m.top_k)


_BITS = {**stage._BITS, "uint8": 8}


def _placeholder(dtype: str) -> tuple:
    """128 bytes: an argument that the stage never reads."""
    return (1, 1024 // _BITS[dtype]), dtype


def _route_words(E: int, top_k: int) -> list:
    """The int32 words of ROUTE_SPAN rows in routes, whole 128-byte lines
    each: their scales, experts, weights, and counts by expert
    (count_routes)."""
    return [ROUTE_SPAN, ROUTE_SPAN * top_k, ROUTE_SPAN * top_k, ROUTE_SPAN // ROUTE_ROWS * E]


def prefill_shapes(
    c: Config, shapes: dict, layers: range, tb: int, max_pos: int, max_tokens: int, *, tensor_parallel: bool = False
) -> dict:
    """The shape and dtype of each buffer argument of the prefill of stage
    `layers` (BUFFER_ARGS): the decode's (decode_moe_q4.stage_shapes) for the
    weights, KV cache and conv state, then the batch's scratch, a 128-byte
    placeholder where the stage has no use for it:

    - batch_x [tb, dim] fp32: the residual, which the stages pass on;
    - hid [tb, hidden] fp16: the operator's and the FFNs' hidden rows;
    - queries [heads, tb, 64] fp16: the attention's;
    - codes [tb, dim] uint8: a MoE layer's quantized FFN input;
    - expert_out [slots, dim] fp32: the experts' outputs, by expert.

    With `tensor_parallel`, those of a gang member (GANG_ARGS): its halves of
    the weights and state, of the queries' heads and expert_out's columns, and

    - hidden [hidden_rows, expert hidden] fp16: the experts' hidden rows, by
      expert;
    - routes [tb / 64, 2 * words] int32: the members' rows' scales and routes
      (exchange_routes)."""
    a = stage.stage_shapes(c, shapes, layers, max_pos, max_tokens, tensor_parallel=tensor_parallel)
    if max_pos % KEYS:
        raise ValueError(f"the LFM2-MoE prefill needs a context of whole {KEYS}-position blocks, got {max_pos}")
    plan = schedule(c, shapes, layers, tb)
    members = MEMBERS if tensor_parallel else 1
    D, H = c.dim, c.heads // members
    if tensor_parallel and c.moe.experts % ROUTE_ROWS:
        raise ValueError(f"the tensor-parallel LFM2-MoE prefill needs a multiple of {ROUTE_ROWS} experts, got {c.moe.experts}")
    dense = any(not c.is_moe_layer(i) for i in layers)
    moe = any(map(c.is_moe_layer, layers))
    out = {name: a[name] for name in (*stage.STACKS, "embed", "embed.scale", "cos", "sin", "kv_k", "kv_v", "conv_state")}
    out["batch_x"] = ((tb, D), "float32")
    out["hid"] = ((tb, max(D, c.ff if dense else 0, c.moe.ff)), "float16")
    out["queries"] = ((H, tb, B), "float16") if any(map(c.is_attention, layers)) else _placeholder("float16")
    out["codes"] = ((tb, D), "uint8") if moe else _placeholder("uint8")
    out["expert_out"] = ((plan.slots, D // members), "float32") if moe else _placeholder("float32")
    if tensor_parallel:
        out["hidden"] = ((plan.hidden_rows, c.moe.ff), "float16") if moe else _placeholder("float16")
        words = sum(_route_words(c.moe.experts, plan.top_k))
        out["routes"] = ((tb // (MEMBERS * ROUTE_SPAN), MEMBERS * words), "int32") if moe else _placeholder("int32")
    out["tokens"] = a["tokens"]
    if tensor_parallel:
        out["control"] = a["control"]
    for name, arg in out.items():
        if prod(arg[0]) * _BITS[arg[1]] // 8 >= 1 << 31:
            raise ValueError(f"the prefill's {name} takes more than a buffer's 2 GiB")
    return out


def profile_shape(c: Config, layers: range, tb: int, max_tokens: int, workers: int, adaptive: bool) -> tuple:
    """The int64 phase profile of stage `layers`, the argument after
    BUFFER_ARGS of a profiled kernel: [batch, layer, worker, word], each
    worker's words a layer as profile_prefill.moe_profile_words lays them out."""
    return profile_batches(max_tokens, tb, adaptive), len(layers), workers, moe_profile_words(c.moe.experts)


def routing_state(tb: int, E: int, D: int, top_k: int) -> SimpleNamespace:
    """The routing state of a batch of tb rows, in a kernel body: the layer's
    router (rv) and the rows' scales (sa), routes (sel, wts), each group of
    ROUTE_ROWS rows' counts of routes by expert (groups) and routing table
    (offsets, toks, tw, pos) in the VTCM that every worker reads, and a
    worker's routing fragments."""
    return SimpleNamespace(
        rv=T.alloc_global((E, D), "float32", scope="global.vtcm"),
        sa=T.alloc_global((tb,), "float32", scope="global.vtcm"),
        sel=T.alloc_global((tb, top_k), "int32", scope="global.vtcm"),
        wts=T.alloc_global((tb, top_k), "float32", scope="global.vtcm"),
        pos=T.alloc_global((tb, top_k), "int32", scope="global.vtcm"),
        toks=T.alloc_global((tb * top_k,), "int32", scope="global.vtcm"),
        tw=T.alloc_global((tb * top_k,), "float32", scope="global.vtcm"),
        offsets=T.alloc_global((E + 1,), "int32", scope="global.vtcm"),
        groups=T.alloc_global((tb // ROUTE_ROWS, E), "int32", scope="global.vtcm"),
        s=T.alloc_fragment((1, E), "float32"),
        score=T.alloc_fragment((1, E), "float32"),
        idx=T.alloc_fragment((1, E), "float32"),
        best=T.alloc_fragment((1,), "float32"),
        besti=T.alloc_fragment((1,), "float32"),
        sel_r=T.alloc_local((top_k,), "int32"),
        wts_r=T.alloc_local((top_k,), "float32"),
    )


def _clock(profile: bool) -> dict:
    """A worker's profile fields, in a kernel body: its timestamps, the three
    of profile_prefill.start and then MARK and EXPERT, and its counters
    (MOE_COUNTERS), which the shared macros and LFM2's prefill macros add
    to. Without the profile, none."""
    if not profile:
        return {}
    return {"names": MOE_COUNTERS, "start": T.alloc_local((5,), "int64"), "cycles": T.alloc_local((len(MOE_COUNTERS),), "int64")}


def _sum(values):
    total = values[0]
    for v in values[1:]:
        total = total + v
    return total


def _clamp(v, hi):
    return T.max(0, T.min(v, hi))


def route_bytes(D: int, E: int) -> int:
    """A routing pass's workspace: LFM2's norm pass's, then the router
    logits of a group of rows."""
    return NORM_BYTES * D + ROUTE_ROWS * E * 4


@T.macro
def attention_inputs(bf, W, S, ai, base, valid, H: int, KVH: int, max_pos: int, nw: int):
    """An attention layer's queries, keys and values, a head a worker in
    turn: LFM2's prefill's QKV phase. H and KVH count this cDSP's heads."""
    K = int(W.shape[3])
    for wave in T.serial(T.ceildiv(H + 2 * KVH, nw)):
        head = wave * nw + bf.worker
        if head < H + 2 * KVH:
            project(
                bf, W, S, ai, 0, head * B, wave, head + nw < H + 2 * KVH, (head + nw) * B, K, valid,
                qkv, (ai, head, base, valid, H, KVH, max_pos),
            )  # fmt: skip


@T.macro
def conv_inputs(bf, W, S, taps_w, state, ci, valid, D: int, nw: int):
    """A conv layer's in_proj and short conv, 64 columns a worker in turn,
    from and to its conv state: LFM2's prefill's conv phase. D counts this
    cDSP's channels."""
    tb = int(bf.x.shape[0])
    K = int(W.shape[3])
    for wave in T.serial(T.ceildiv(D // B, nw)):
        col = (wave * nw + bf.worker) * B
        if col < D:
            bx = workspace_view(bf.work, (tb + 2, B), "float32")
            taps = T.alloc_shared((3, B), "float32")
            T.copy(state[ci, :, col : col + B], bx[0:2, :])
            T.copy(taps_w[ci, :, shared_col(bf, col) : shared_col(bf, col) + B], taps)
            for which in T.serial(3):
                project(
                    bf, W, S, ci, 0, col + (which * 2 % 3) * D, wave * 3 + which,
                    (which < 2) | (col + nw * B < D),
                    T.Select(which < 2, col + ((which + 1) * 2 % 3) * D, col + nw * B), K, valid,
                    convolve, (which, bx, taps, shared_col(bf, col)),
                )  # fmt: skip
            T.copy(bx[valid : valid + 2, :], state[ci, :, col : col + B])


@T.macro
def norm_route(bf, rt, norm, layer, bias, mi, valid, K: int, nw: int):
    """The FFN-norm pass of a MoE layer, eight rows of the residual a wave:
    each row normalized, routed (rt.sel, rt.wts) and quantized, its codes to
    bf.codes and its scale to rt.sa. LFM2's quantize normalizes and codes the
    rows alike."""
    nrows = ROUTE_ROWS
    E = int(rt.rv.shape[0])
    top_k = int(rt.sel.shape[1])
    src = bf.x
    ring = workspace_view(bf.work, (2, nrows, K), "float32")
    rows = workspace_view(bf.work, (nrows, K), "float32", 8 * nrows * K)
    qrows = workspace_view(bf.work, (nrows, K), "uint8", 12 * nrows * K)
    weight = workspace_view(bf.work, (K,), "float32", 13 * nrows * K)
    # The router logits, behind LFM2's quantize's buffers.
    logit = workspace_view(bf.work, (nrows, E), "float32", NORM_BYTES * K)
    T.copy(norm[layer, :], weight)
    stats = T.alloc_shared((nrows,), "float32")
    den = T.alloc_shared((32,), "float32")
    scales = T.alloc_shared((32,), "float32")
    rec = T.alloc_shared((32,), "float32")
    groups = T.ceildiv(valid, ATT) * (ATT // nrows)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        first = T.min(bf.worker * nrows, int(src.shape[0]) - nrows)
        T.dma_copy(src[first : first + nrows, :K], ring[0, :, :])
    for wave in T.serial(waves):
        row = T.min((wave * nw + bf.worker) * nrows, int(src.shape[0]) - nrows)
        slot = wave % 2
        if wave + 1 < waves:
            after = T.min(row + nw * nrows, int(src.shape[0]) - nrows)
            T.dma_copy(src[after : after + nrows, :K], ring[(wave + 1) % 2, :, :])
            # The last wave's codes store completes too: qrows is free.
            wait(bf, 1)
        else:
            wait(bf)
        # The norm and the codes count as quantize, as in LFM2's pass.
        start(bf, 0)
        for i, k in T.Parallel(nrows, K):
            rows[i, k] = ring[slot, i, k] * ring[slot, i, k]
        T.reduce_sum(rows, stats, dim=1)
        for i in T.Parallel(32):
            rec[i] = T.rsqrt(stats[i % nrows] * T.float32(1 / K) + T.float32(bf.eps))
        for i, k in T.Parallel(nrows, K):
            rows[i, k] = ring[slot, i, k] * rec[i] * weight[k]
        finish(bf, 0, QUANTIZE)
        start(bf, 0)
        router_logits(rt.rv, rows, logit)
        finish(bf, 0, ROUTER_LOGITS)
        start(bf, 0)
        for r in T.serial(nrows):
            route(
                lambda j, r=r: logit[r, j],
                lambda j: bias[mi, j],
                rt.s,
                rt.score,
                rt.idx,
                rt.best,
                rt.besti,
                rt.sel_r,
                rt.wts_r,
                E,
                top_k,
            )
            for k in T.unroll(top_k):
                rt.sel[row + r, k] = rt.sel_r[k]
                rt.wts[row + r, k] = rt.wts_r[k]
        count_routes(rt, row // nrows, valid)
        finish(bf, 0, ROUTES)
        start(bf, 0)
        T.reduce_absmax(rows, stats, dim=1)
        for i in T.Parallel(32):
            peak = stats[i % nrows]
            den[i] = T.Select(peak > 0, peak, T.float32(1))
            scales[i] = peak * T.float32(1 / 127)
        T.copy(scales[:nrows], rt.sa[row : row + nrows])
        quant_multipliers(den, rec, 0)
        for i, k in T.Parallel(nrows, K, annotations={OUTLINE: 1}):
            v = rows[i, k] * rec[i]
            qrows[i, k] = activation_code(v, "float32", "int32")
        T.dma_copy(qrows, bf.codes[row : row + nrows, :])
        finish(bf, 0, QUANTIZE)
    wait(bf)


@T.macro
def count_routes(rt, g, valid):
    """rt.groups[g, e]: how many routes of row group g's valid rows go to
    expert e, for the routing table."""
    E = int(rt.groups.shape[1])
    counts = T.alloc_local((E,), "int32")
    for e in T.vectorized(E):
        counts[e] = 0
    for r in T.serial(ROUTE_ROWS):
        if g * ROUTE_ROWS + r < valid:
            for k in T.unroll(int(rt.sel.shape[1])):
                e = _clamp(rt.sel[g * ROUTE_ROWS + r, k], E - 1)
                counts[e] = counts[e] + 1
    for e in T.vectorized(E):
        rt.groups[g, e] = counts[e]


def _route_fields(rt) -> list:
    """The routing state that a gang exchanges, as int32 [tb / 64, 2 * words]
    views, a member's words after the other's; and the first word of each
    among a member's in routes."""
    E, top_k = int(rt.groups.shape[1]), int(rt.sel.shape[1])
    pairs = int(rt.sel.shape[0]) // (MEMBERS * ROUTE_SPAN)
    fields, at = [], 0
    for buf, words in zip((rt.sa, rt.sel, rt.wts, rt.groups), _route_words(E, top_k), strict=True):
        fields.append((T.view(buf, (pairs, MEMBERS * words), dtype="int32"), at, words))
        at += words
    return fields


@T.macro
def exchange_routes(rt, routes, member, w, nw: int, publish: bool):
    """Copy the rows that `member` routed from VTCM to routes, or back: a
    field of _route_fields a worker. The members route alternate ROUTE_SPAN
    rows, so each DMA row is whole cache lines of either."""
    total = int(routes.shape[1]) // MEMBERS
    for i, (field, at, words) in list(enumerate(_route_fields(rt))):
        if w == i % nw:
            own, there = member * words, member * total + at
            if publish:
                T.dma_copy(field[:, own : own + words], routes[:, there : there + words])
            else:
                T.dma_copy(routes[:, there : there + words], field[:, own : own + words])


@T.macro
def route_table(rt, valid, worker, nw: int):
    """The routing table of the batch's routes (count_routes' groups), the
    workers sharing it: each expert's count and the offset of its rows,
    which are in token order; the token (toks) and the weight (tw) of each
    row; and the row of each token's k-th expert (pos). Each worker places
    the rows of the groups it routed, g = worker + i * nw, each expert's
    from its offset plus the earlier groups' counts."""
    E = int(rt.groups.shape[1])
    top_k = int(rt.sel.shape[1])
    last = int(rt.toks.shape[0]) - 1
    groups = T.ceildiv(valid, ROUTE_ROWS)
    begin = T.alloc_local((E + 1,), "int32")
    fill = T.alloc_local((E,), "int32")
    for e in T.vectorized(E):
        fill[e] = 0
    for g in T.serial(groups):
        for e in T.vectorized(E):
            fill[e] = fill[e] + rt.groups[g, e]
    begin[0] = 0
    for e in T.serial(E):
        begin[e + 1] = begin[e] + fill[e]
        fill[e] = begin[e]
    if worker == 0:
        for e in T.serial(E + 1):
            rt.offsets[e] = begin[e]
    for g in T.serial(groups):
        if g % nw == worker:
            for r in T.serial(ROUTE_ROWS):
                t = g * ROUTE_ROWS + r
                if t < valid:
                    for k in T.serial(top_k):
                        e = _clamp(rt.sel[t, k], E - 1)
                        p = T.min(fill[e], last)
                        rt.toks[p] = t
                        rt.tw[p] = rt.wts[t, k]
                        rt.pos[t, k] = p
                        fill[e] = fill[e] + 1
        else:
            for e in T.vectorized(E):
                fill[e] = fill[e] + rt.groups[g, e]


@T.macro
def gather(bf, rt, offset, count, K: int, nw: int):
    """Rows [0, count) of bf.aq and bf.sa: the codes and scales of an
    expert's rows, tokens rt.toks[offset : offset + count], by DMA waves of
    GATHER single-row copies into a two-slot ring. A last partial wave
    repeats the expert's last row."""
    G = GATHER
    tb = int(bf.codes.shape[0])
    ring = workspace_view(bf.work, (2, G, K), "uint8")
    last = offset + count - 1
    groups = T.ceildiv(count, G)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        for i in T.unroll(G):
            tok = _clamp(rt.toks[_clamp(T.min(offset + bf.worker * G + i, last), int(rt.toks.shape[0]) - 1)], tb - 1)
            T.dma_copy(bf.codes[tok, :K], ring[0, i, :])
    for wave in T.serial(waves):
        g = wave * nw + bf.worker
        if wave + 1 < waves:
            for i in T.unroll(G):
                tok = _clamp(rt.toks[_clamp(T.min(offset + (g + nw) * G + i, last), int(rt.toks.shape[0]) - 1)], tb - 1)
                T.dma_copy(bf.codes[tok, :K], ring[(wave + 1) % 2, i, :])
            wait(bf, G)
        else:
            wait(bf)
        row = T.min(g * G, tb - G)
        T.copy(ring[wave % 2, :, :], bf.aq[row : row + G, :K])
        for i in T.serial(G):
            bf.sa[row + i] = rt.sa[_clamp(rt.toks[_clamp(T.min(offset + g * G + i, last), int(rt.toks.shape[0]) - 1)], tb - 1)]


def _spans(span: int) -> list:
    """The row counts of store_rows' copies: ATT * 2^i below span, then span."""
    return [ATT << i for i in range(span.bit_length()) if ATT << i < span] + [span]


def _covers(count, spans: list, i: int):
    """Whether spans[i] is the smallest of `spans` that covers count rows."""
    above = count > spans[i - 1] if i else count > 0
    return T.And(above, count <= spans[i]) if i + 1 < len(spans) else above


@T.macro
def store_rows(src, out, at, col, count, span: int):
    """Rows [at, at + count) of out's 64 columns from col, from src's first
    rows: one copy of the smallest span (_spans) that covers them. DMA
    extents are static, so the rows past count are written too: out has
    room for them, and a later expert's rows overwrite them."""
    spans = _spans(span)
    for i in list(range(len(spans))):
        if _covers(count, spans, i):
            first = T.min(T.max(at, 0), int(out.shape[0]) - spans[i])
            T.dma_copy(src[0 : spans[i], :], out[first : first + spans[i], col : col + B])


@T.macro
def expert_down(bf, W, S, index, first, count, col, step, has_next, next_col, slab: int, parts: int, K: int, at):
    """w2 of an expert for its rows [first, first + count) (packed by
    quantize_down), 64 output columns from col: the sums over the K-slices
    to rows at + first, ... of bf.expert_out. LFM2's down adds the same sums
    to the residual instead."""
    tile = bf.weights[K]
    acc, ycol = bf.acc, bf.down_col
    if step == 0:
        fetch_panel(bf, W, S, index, 0, col, tile, 0)
    for part in T.serial(parts):
        # Slots alternate across columns too, so the last slice of one column
        # prefetches the first panel of the next.
        slot = (step * parts + part) % 2
        if part == 0 and step > 0:
            # The previous column's store stays in flight: ycol is written
            # only in the last slice, after the next wait.
            wait(bf, 1, WEIGHT_WAIT)
        else:
            wait(bf, 0, WEIGHT_WAIT)
        if part + 1 < parts:
            fetch_panel(bf, W, S, index, part + 1, col, tile, 1 - slot)
        elif has_next:
            fetch_panel(bf, W, S, index, 0, next_col, tile, 1 - slot)
        # In line, as gate/up converts: as a function of its own the
        # conversion of an 896-column slice took 11 % more in hexagon-sim.
        prepare(bf, tile, slot, tile.w, bf.sw, bf.bias, bf.shift, K, outline=False)
        # Whole 64-row tiles: an expert's rows are rarely whole 128-row blocks.
        for chunk in T.serial(T.ceildiv(count, R)):
            row = chunk * R
            src_row = part * slab + row
            start(bf, 0)
            gemm_chunk(bf.aq, src_row, tile.w, bf.narrow, bf.bias, bf.shift, K)
            finish(bf, 0, GEMM)
            start(bf, 0)
            for i in T.serial(R, annotations={"hexagon.unroll_count": 4}):
                for j in T.Parallel(B):
                    v = T.Cast("float32", bf.narrow[i, j]) * bf.sa[src_row + i] * bf.sw[j]
                    total = T.if_then_else(part == 0, v, acc[row + i, j] + v)
                    if part + 1 == parts:
                        ycol[row + i, j] = total
                    else:
                        acc[row + i, j] = total
            finish(bf, 0, EPILOGUE)
    # The caller drains the last store before its barrier.
    start(bf, 0)
    store_rows(ycol, bf.expert_out, at + first, col, count, slab)
    finish(bf, 0, EPILOGUE)


def _columns(first, D: int) -> slice:
    return slice(None) if first is None else slice(first, first + D)


@T.macro
def combine_rows(bf, rt, valid, D: int, nw: int, first=None):
    """Each valid row t of the residual plus its experts' rows, in top-k
    order: x[t] + (((y[pos[t, 0]] + y[pos[t, 1]]) + y[pos[t, 2]]) + ...),
    COMBINE rows a wave, the next wave's rows by DMA while a wave adds. A
    gang member adds its D columns of the residual, those from `first`."""
    G = COMBINE
    top_k = int(rt.pos.shape[1])
    x, out = bf.x, bf.expert_out
    tb = int(x.shape[0])
    xin = workspace_view(bf.work, (2, G, D), "float32")
    yin = workspace_view(bf.work, (2, G * top_k, D), "float32", 2 * G * D * 4)
    groups = T.ceildiv(valid, G)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        row = T.min(bf.worker * G, tb - G)
        T.dma_copy(x[row : row + G, _columns(first, D)], xin[0, :, :])
        for i in T.unroll(G):
            for k in T.unroll(top_k):
                T.dma_copy(out[_clamp(rt.pos[T.min(row + i, valid - 1), k], int(out.shape[0]) - 1), :], yin[0, i * top_k + k, :])
    for wave in T.serial(waves):
        row = T.min((wave * nw + bf.worker) * G, tb - G)
        slot = wave % 2
        # This wave's rows, and the store of the last wave's from the other slot.
        wait(bf)
        if wave + 1 < waves:
            after = T.min(row + nw * G, tb - G)
            T.dma_copy(x[after : after + G, _columns(first, D)], xin[(wave + 1) % 2, :, :])
            for i in T.unroll(G):
                for k in T.unroll(top_k):
                    T.dma_copy(
                        out[_clamp(rt.pos[T.min(after + i, valid - 1), k], int(out.shape[0]) - 1), :], yin[(wave + 1) % 2, i * top_k + k, :]
                    )
        start(bf, 0)
        for i, j in T.Parallel(G, D):
            xin[slot, i, j] = xin[slot, i, j] + _sum([yin[slot, i * top_k + k, j] for k in range(top_k)])
        finish(bf, 0, EPILOGUE)
        T.dma_copy(xin[slot, :, :], x[row : row + G, _columns(first, D)])
    wait(bf)


def make_prefill(
    c: Config,
    shapes: dict,
    tb: int,
    max_pos: int,
    max_tokens: int,
    layers: range | None = None,
    *,
    workers: int,
    adaptive: bool = False,
    profile: bool = False,
    tensor_parallel: bool = False,
    target=None,
):
    """The prefill kernel of stage `layers` (all of them by default) of config
    c, for the bundle's tensor `shapes`: batch `batch` of the n rows from
    tokens[0], at positions pos0 + ..., a call, on a cooperative grid of
    `workers` programs, with prefill_shapes' arguments. The batches are tb
    rows; an adaptive kernel (tb 1024) runs batches of 512 rows for n below
    1024. Prompt rows past n are never stored.

    With `profile`, an int64 argument of profile_shape follows them: each
    worker's cycles a layer, by phase (profile_prefill.MOE_PHASES, each from
    one barrier to the next, the wait at the barrier included) and counter
    (MOE_COUNTERS), and each expert's rows and cycles.

    With `tensor_parallel`, the kernel of both members of the stage's gang,
    which takes GANG_ARGS and the member's rank before pos0."""
    layers = range(c.layers) if layers is None else layers
    tp = tensor_parallel
    # The expert gate loads scales in the loop. Four rows spill unrounded
    # products on v79. On v73 the same schedule is lossless and faster.
    expert_gate_unroll = 4 if hexagon_arch(target) == "v73" else 1
    a = prefill_shapes(c, shapes, layers, tb, max_pos, max_tokens, tensor_parallel=tp)
    plan = schedule(c, shapes, layers, tb)
    if adaptive and tb != 1024:
        raise ValueError("an adaptive prefill uses a 1024-row arena")
    if workers < 1:
        raise ValueError("the prefill needs at least one worker")
    if tp and workers != stage.NW:
        raise ValueError(f"the tensor-parallel LFM2-MoE prefill needs {stage.NW} workers per cDSP, got {workers}")
    first = layers.start == 0
    members = MEMBERS if tp else 1
    D, F, H, KVH, V = c.dim, c.ff, c.heads, c.kv_heads, c.vocab
    m = c.moe
    E, top_k, Fe = m.experts, m.top_k, m.ff
    # This cDSP's columns of each output, and its heads.
    LD, LF, LFe, LH, LKVH = (n // members for n in (D, F, Fe, H, KVH))
    l0, L = layers.start, len(layers)
    attention = [i - l0 for i in layers if c.is_attention(i)]
    La, Lc = len(attention), L - len(attention)
    Ld = sum(not c.is_moe_layer(i) for i in layers)  # the dense layers come first
    Lm = L - Ld
    parts, fq, parts_e, fq_e = plan.parts, plan.fq, plan.parts_e, plan.fq_e
    width = max(D, fq, fq_e)
    # The body's `and` and `or` build TIR conditions: decide these here.
    widths = sorted({D, fq_e} | ({fq} if Ld else set()))
    fq_d = fq if Ld else fq_e
    both = La > 0 and Lc > 0
    group = H // KVH
    # As LFM2's prefill: worker-local scratch behind the packed rows, flash
    # anywhere in them between barriers.
    column_rows = max(tb, 2 * min(tb, 512))
    x_pitch = max(n for n in (ATT, 512, tb) if 2 * n <= column_rows)
    phase_bytes = max((tb + 2) * B * 4, column_rows * B * 4, NORM_BYTES * D, 12 * R * B, route_bytes(D, E) if Lm else 0)
    phase_bytes = -(-phase_bytes // 2048) * 2048
    flash_bytes = group * ATT * B * 4 + (group * ATT * B + 2 * KEYS * B + ATT * KEYS) * 2
    flash_bytes = -(-flash_bytes // 2048) * 2048
    grid_bytes = max(plan.aq_rows * width, tb * width + workers * phase_bytes, workers * flash_bytes)
    slab_max = max(plan.slab, plan.slab_e)
    projection_bytes = max(B * D, ATT * KEYS * 2 + 4 * KEYS * B * 4, slab_max * B * 4)
    hidden = max(F if Ld else 0, Fe)
    column_bytes = max(slab_max * B * 4, 2 * DOWN_ROWS * hidden * 2)
    assert 2 * COMBINE * (top_k + 1) * D * 4 <= phase_bytes and phase_bytes >= 2 * GATHER * D

    def attends(layer):
        cond = layer == attention[0]
        for i in attention[1:]:
            cond = T.Or(cond, layer == i)
        return cond

    def before(layer):
        # The stage's attention layers before `layer`.
        return _sum([T.Select(layer > i, 1, 0) for i in attention])

    phase = {name: i for i, name in enumerate(MOE_PHASES)}
    P, C = len(MOE_PHASES), len(MOE_COUNTERS)
    rows_word, cycles_word = P * (1 + C), P * (1 + C) + E

    @T.macro
    def meet(bf, times, batch, layer, index: int, page=None):
        """A grid barrier, the gang's with its control page, which ends phase
        `index`: with the profile, the cycles since the last barrier go to it,
        with its counters."""
        start(bf, 1)
        if page is not None:
            gang_barrier(page, bf.worker, None)
        else:
            T.sync_grid()
        finish(bf, 1, BARRIER)
        if profile:
            now = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
            times[batch, layer, bf.worker, index] += now - bf.start[MARK]
            bf.start[MARK] = now
            for k in T.unroll(C):
                times[batch, layer, bf.worker, P + index * C + k] += bf.cycles[k]
                bf.cycles[k] = T.int64(0)

    @T.macro
    def boundary(bf, times, batch, layer, index: int, page=None):
        wait(bf)
        meet(bf, times, batch, layer, index, page)

    @T.macro
    def settle(bf):
        """In a gang, end a phase's transfers under its ready(). The queue's
        plan does not relate that condition to a later wait, and would carry
        the copies through the layer loop."""
        if bf.tp:
            wait(bf)

    # `at` is the expert's first row in expert_out. In a gang (bf.tp) also in
    # bf.hid, which then holds every expert's hidden rows.
    @T.macro
    def gate_expert(bf, rt, W, S, index, at, valid, times, batch, layer):
        """An expert's `valid` rows from codes, then its hidden rows."""
        if ready(bf, valid > 0):
            gather(bf, rt, at, valid, D, workers)
            settle(bf)
        boundary(bf, times, batch, layer, phase["gather"])
        if ready(bf, valid > 0):
            for wave in T.serial(T.ceildiv(LFe // B, workers)):
                col = (wave * workers + bf.worker) * B
                if col < LFe:
                    # 64-row blocks: an expert has 32 rows at
                    # the median, and padding them to 128
                    # computed 2.27 rows for each at 512.
                    gate_up(bf, W, S, index, col, wave, valid, D, LFe, workers, None, R, at if tp else None, bf.f_col)
            settle(bf)
        boundary(bf, times, batch, layer, phase["gate/up"])

    @T.macro
    def down_expert(bf, rt, W, S, index, at, valid, batch_valid, times, batch, layer):
        """An expert's `valid` weighted output rows from its hidden rows, in a
        batch of `batch_valid` rows."""
        for stripe in T.serial(T.ceildiv(batch_valid, plan.slab_e)):
            row0 = T.min(stripe * plan.slab_e, tb - plan.slab_e)
            rows = T.min(valid - row0, plan.slab_e)
            if ready(bf, rows > 0):
                quantize_down(
                    bf, row0, rows, plan.slab_e, parts_e, fq_e, workers,
                    lambda i, at=at, row0=row0: rt.tw[_clamp(at + row0 + i, tb * top_k - 1)], R, at if tp else None,
                )  # fmt: skip
                settle(bf)
            boundary(bf, times, batch, layer, phase["hidden quantize"])
            if ready(bf, rows > 0):
                for wave in T.serial(T.ceildiv(LD // B, workers)):
                    col = (wave * workers + bf.worker) * B
                    if col < LD:
                        expert_down(
                            bf, W, S, index, row0, rows, col, wave, col + workers * B < LD, col + workers * B,
                            plan.slab_e, parts_e, fq_e, at,
                        )  # fmt: skip
                settle(bf)
            boundary(bf, times, batch, layer, phase["down"])

    @T.prim_func
    def prefill_moe(
        in_w: T.Tensor(*a["conv.in_proj"]),
        in_s: T.Tensor(*a["conv.in_proj.scale"]),
        qkv_w: T.Tensor(*a["attn.qkv"]),
        qkv_s: T.Tensor(*a["attn.qkv.scale"]),
        out_w: T.Tensor(*a["out_proj"]),
        out_s: T.Tensor(*a["out_proj.scale"]),
        w13_w: T.Tensor(*a["ffn.w13"]),
        w13_s: T.Tensor(*a["ffn.w13.scale"]),
        w2_w: T.Tensor(*a["ffn.w2"]),
        w2_s: T.Tensor(*a["ffn.w2.scale"]),
        e13_w: T.Tensor(*a["moe.w13"]),
        e13_s: T.Tensor(*a["moe.w13.scale"]),
        e2_w: T.Tensor(*a["moe.w2"]),
        e2_s: T.Tensor(*a["moe.w2.scale"]),
        router: T.Tensor(*a["moe.router"]),
        bias: T.Tensor(*a["moe.bias"]),
        op_norm: T.Tensor(*a["op_norm"]),
        ffn_norm: T.Tensor(*a["ffn_norm"]),
        q_norm: T.Tensor(*a["q_norm"]),
        k_norm: T.Tensor(*a["k_norm"]),
        conv_w: T.Tensor(*a["conv"]),
        embed: T.Tensor(*a["embed"]),
        embed_s: T.Tensor(*a["embed.scale"]),
        rope_cos: T.Tensor(*a["cos"]),
        rope_sin: T.Tensor(*a["sin"]),
        kv_k: T.Tensor(*a["kv_k"]),
        kv_v: T.Tensor(*a["kv_v"]),
        conv_state: T.Tensor(*a["conv_state"]),
        x: T.Tensor(*a["batch_x"]),
        hid: T.Tensor(*a["hid"]),
        queries: T.Tensor(*a["queries"]),
        codes: T.Tensor(*a["codes"]),
        expert_out: T.Tensor(*a["expert_out"]),
        hidden: T.Tensor(*(a["hidden"] if tp else _placeholder("float16"))),
        routes: T.Tensor(*(a["routes"] if tp else _placeholder("int32"))),
        tokens: T.Tensor(*a["tokens"]),
        times: T.Tensor(profile_shape(c, layers, tb, max_tokens, workers, adaptive) if profile else (1, 1, 1, 1), "int64"),
        control: T.Tensor((1024,), "int32"),
        rank: T.int32,
        pos0: T.int32,
        n: T.int32,
        batch: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(workers, num_workers=workers, cooperative=True) as w:
            if tp:
                T.annotate_dma_only(x, hid, queries, codes, expert_out, hidden, routes)
                # Within bounds that DMA lowering can prove.
                member = T.max(0, T.min(rank, 1))
            else:
                T.annotate_dma_only(x, hid, queries, codes, expert_out)
            page = control if tp else None
            aq = T.alloc_global((-(-grid_bytes // (R * width)) * R, width), "uint8", scope="global.vtcm")
            sa = T.alloc_global((plan.aq_rows,), "float32", scope="global.vtcm")
            work = T.make_tensor_from_addr(
                T.handle_add_byte_offset(T.address_of(aq[tb, 0]), w * phase_bytes), (phase_bytes,), "uint8", storage_scope="shared.dyn"
            )
            flash_work = T.make_tensor_from_addr(
                T.handle_add_byte_offset(T.address_of(aq[0, 0]), w * flash_bytes), (flash_bytes,), "uint8", storage_scope="shared.dyn"
            )
            shared_projection = T.alloc_global((workers, projection_bytes), "uint8", scope="global.vtcm")
            projection = T.make_tensor_from_addr(
                T.handle_add_byte_offset(T.address_of(shared_projection[0, 0]), w * projection_bytes),
                (projection_bytes,),
                "uint8",
                storage_scope="shared.dyn",
            )
            weight_work = T.alloc_shared(((2 * B + 6) * width,), "uint8", align=2048)
            weights = {k: weight_tile(weight_work, 0, k) for k in widths}
            up_weight = workspace_view(projection, (B, D), "int8")
            column = T.alloc_shared((column_bytes,), "uint8", align=2048)
            acc = T.Tensor((slab_max, B), "float32", data=column.data, scope="shared.dyn")
            out_ring = T.alloc_shared((2 * GATE_ROWS, B), "float16")
            fa = flash_workspace(group, kv_k, kv_v, flash_work, projection, out_ring)
            # The stage's projections; the others are placeholders.
            used = [(in_w, Lc), (qkv_w, La), (out_w, True), (w13_w, Ld), (w2_w, Ld), (e13_w, Lm), (e2_w, Lm)]
            layouts = {v: make_hvx_panel_layout(v) for v, uses in used if uses}
            for tile in weights.values():
                layouts[tile.raw] = make_hvx_panel_layout(tile.raw)
                layouts[tile.w] = make_hvx_panel_layout(tile.w, paired=True)
            layouts[up_weight] = make_hvx_panel_layout(up_weight, paired=True)
            layouts[aq] = make_hmx_activation_layout(aq)
            if La:
                layouts[fa.s] = make_hmx_activation_layout(fa.s)
            T.annotate_layout(layouts)
            bf = SimpleNamespace(
                worker=w,
                tp=tp,
                expert_gate_unroll=expert_gate_unroll,
                # The first of this cDSP's columns of a shared row.
                d_col=member * LD if tp else 0,
                f_col=member * LF if tp else 0,
                profile=profile,
                **_clock(profile),
                work=work,
                out_ring=out_ring,
                x_col=workspace_view(work, (column_rows, B), "float32"),
                x_pitch=x_pitch,
                narrow=T.alloc_shared((R, B), "int16"),
                x=x,
                hid=hid,
                queries=queries,
                codes=codes,
                expert_out=expert_out,
                kv_k=kv_k,
                kv_v=kv_v,
                cos=rope_cos,
                sin=rope_sin,
                q_norm=q_norm,
                k_norm=k_norm,
                weights=weights,
                up_weight=up_weight,
                acc=acc,
                down_col=workspace_view(projection, (slab_max, B), "float32"),
                down_ring=T.Tensor((2, DOWN_ROWS, F), "float16", data=column.data, scope="shared.dyn") if Ld else None,
                down_codes=T.alloc_shared((DOWN_ROWS, fq_d), "uint8"),
                aq=aq,
                sa=sa,
                eps=c.eps,
                sw=T.alloc_shared((B,), "float32"),
                bias=T.alloc_shared((B,), "int32"),
                shift=T.alloc_shared((B,), "int32"),
            )
            if Lm:
                rt = routing_state(tb, E, D, top_k)
                # The experts' hidden rows, in their own K-slices of w2.
                ring_e = T.Tensor((2, DOWN_ROWS, Fe), "float16", data=column.data, scope="shared.dyn")
                codes_e = T.alloc_shared((DOWN_ROWS, fq_e), "uint8") if fq_e != fq_d else bf.down_codes
                own = {"down_ring": ring_e, "down_codes": codes_e}
                if tp:
                    own.update(hid=hidden, f_col=member * LFe)
                be = SimpleNamespace(**{**vars(bf), **own})
            batch_rows = T.Select(n < 1024, 512, 1024) if adaptive else tb
            base = pos0 + batch * batch_rows
            valid = T.min(n - batch * batch_rows, batch_rows)
            if first:
                for wave in T.serial(T.ceildiv(T.ceildiv(valid, ATT) * ATT - w, workers)):
                    row = T.min(wave * workers + w, tb - 1)
                    token = T.min(T.max(tokens[T.min(batch * batch_rows + row, n - 1)], 0), V - 1)
                    if token // (V // members) == member if tp else True:
                        local = token % (V // members) if tp else T.meta_var(token)
                        ew = workspace_view(work, (D,), "int8")
                        erow = workspace_view(work, (D,), "float32", D)
                        T.copy(embed[local, :], ew)
                        for k in T.Parallel(D):
                            erow[k] = T.Cast("float32", ew[k]) * embed_s[local]
                        T.dma_copy(erow, x[row, :])
                    T.dma_wait()
                if tp:
                    gang_barrier(page, w, None)
                else:
                    T.sync_grid()
            for layer in T.serial(L):
                ai = _clamp(before(layer), La - 1) if La else 0
                ci = _clamp(layer - before(layer) if La else layer, max(Lc - 1, 0))
                if profile:
                    for k in T.serial(moe_profile_words(E)):
                        times[batch, layer, w, k] = T.int64(0)
                    for k in T.unroll(C):
                        bf.cycles[k] = T.int64(0)
                    bf.start[MARK] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
                if ready(bf):
                    quantize(bf, x, 0, op_norm, layer, valid, D, True, workers)
                    settle(bf)
                boundary(bf, times, batch, layer, phase["operator norm"])
                if ready(bf):
                    if both:
                        if attends(layer):
                            attention_inputs(bf, qkv_w, qkv_s, ai, base, valid, LH, LKVH, max_pos, workers)
                        else:
                            conv_inputs(bf, in_w, in_s, conv_w, conv_state, ci, valid, LD, workers)
                    elif La:
                        attention_inputs(bf, qkv_w, qkv_s, ai, base, valid, LH, LKVH, max_pos, workers)
                    else:
                        conv_inputs(bf, in_w, in_s, conv_w, conv_state, ci, valid, LD, workers)
                    settle(bf)
                boundary(bf, times, batch, layer, phase["conv or QKV"])
                # A Python-valued operand of `and` decides at trace time.
                if La and ready(bf, attends(layer)):
                    flash(bf, fa, ai, base, valid, group, LKVH, workers, max_pos)
                    settle(bf)
                boundary(bf, times, batch, layer, phase["attention"], page)
                if ready(bf):
                    quantize(bf, hid, 0, op_norm, layer, valid, D, False, workers)
                    settle(bf)
                boundary(bf, times, batch, layer, phase["operator quant"])
                if Lm and layer >= Ld and w == 0:
                    # The FFN norm's routing reads it after out_proj's barrier.
                    T.dma_copy(router[_clamp(layer - Ld, Lm - 1), :, :], rt.rv)
                if ready(bf):
                    for wave in T.serial(T.ceildiv(LD // B, workers)):
                        col = (wave * workers + w) * B
                        if col < LD:
                            project(
                                bf,
                                out_w,
                                out_s,
                                layer,
                                0,
                                col,
                                wave,
                                col + workers * B < LD,
                                col + workers * B,
                                D,
                                valid,
                                residual,
                                (wave, valid),
                                True,
                            )
                    settle(bf)
                boundary(bf, times, batch, layer, phase["out + residual"], page)
                if Ld and layer < Ld:
                    di = _clamp(layer, Ld - 1)
                    if ready(bf):
                        quantize(bf, x, 0, ffn_norm, layer, valid, D, True, workers)
                        settle(bf)
                    boundary(bf, times, batch, layer, phase["FFN norm"])
                    if ready(bf):
                        for wave in T.serial(T.ceildiv(LF // B, workers)):
                            col = (wave * workers + w) * B
                            if col < LF:
                                gate_up(bf, w13_w, w13_s, di, col, wave, valid, D, LF, workers, None, out_col=bf.f_col)
                        settle(bf)
                    boundary(bf, times, batch, layer, phase["gate/up"], page)
                    for stripe in T.serial(T.ceildiv(valid, plan.slab)):
                        row0 = T.min(stripe * plan.slab, tb - plan.slab)
                        count = T.min(valid - row0, plan.slab)
                        if ready(bf):
                            quantize_down(bf, row0, count, plan.slab, parts, fq, workers)
                            settle(bf)
                        boundary(bf, times, batch, layer, phase["hidden quantize"])
                        if ready(bf):
                            for wave in T.serial(T.ceildiv(LD // B, workers)):
                                col = (wave * workers + w) * B
                                if col < LD:
                                    down(
                                        bf, w2_w, w2_s, di, row0, count, col, wave, col + workers * B < LD, col + workers * B,
                                        plan.slab, parts, fq, True,
                                    )  # fmt: skip
                            settle(bf)
                        boundary(bf, times, batch, layer, phase["down"])
                    if tp:
                        # The next layer reads the peer's columns.
                        meet(bf, times, batch, layer, phase["down"], page)
                if Lm and layer >= Ld:
                    mi = _clamp(layer - Ld, Lm - 1)
                    if tp:
                        if ready(bf):
                            # Eight workers share the rows.
                            norm_route(
                                SimpleNamespace(**{**vars(bf), "worker": member * workers + w}),
                                rt, ffn_norm, layer, bias, mi, valid, D, members * workers,
                            )  # fmt: skip
                            settle(bf)
                        # A field holds rows of every worker.
                        start(bf, 1)
                        T.sync_grid()
                        finish(bf, 1, BARRIER)
                        if ready(bf):
                            exchange_routes(rt, routes, member, w, workers, True)
                            settle(bf)
                        boundary(bf, times, batch, layer, phase["norm and route"], page)
                        if ready(bf):
                            exchange_routes(rt, routes, 1 - member, w, workers, False)
                            settle(bf)
                        wait(bf)
                        start(bf, 1)
                        T.sync_grid()
                        finish(bf, 1, BARRIER)
                    else:
                        norm_route(bf, rt, ffn_norm, layer, bias, mi, valid, D, workers)
                        boundary(bf, times, batch, layer, phase["norm and route"])
                    if ready(bf):
                        route_table(rt, valid, w, workers)
                    meet(bf, times, batch, layer, phase["routing table"])
                    # Every worker meets at every barrier, whatever an
                    # expert's count: the grid's control flow must not
                    # depend on data. An expert without rows does nothing.
                    for e in T.serial(E):
                        # An expert takes a row at most once: at most tb rows.
                        count = T.min(rt.offsets[e + 1] - rt.offsets[e], tb)
                        at = rt.offsets[e]
                        index = _clamp(mi * E + e, Lm * E - 1)
                        if profile:
                            bf.start[EXPERT] = bf.start[MARK]
                        gate_expert(be if tp else bf, rt, e13_w, e13_s, index, at, count, times, batch, layer)
                        if not tp:
                            down_expert(be, rt, e2_w, e2_s, index, at, count, valid, times, batch, layer)
                        if profile:
                            times[batch, layer, w, rows_word + e] = T.Cast("int64", count)
                            times[batch, layer, w, cycles_word + e] = bf.start[MARK] - bf.start[EXPERT]
                    if tp:
                        # An expert's stores cover whole 64-row blocks and so
                        # write into the next experts' rows. Those experts
                        # store later, after a grid barrier, and the peer
                        # writes other columns: here every row is complete.
                        meet(bf, times, batch, layer, phase["gate/up"], page)
                        for e in T.serial(E):
                            count = T.min(rt.offsets[e + 1] - rt.offsets[e], tb)
                            at = rt.offsets[e]
                            index = _clamp(mi * E + e, Lm * E - 1)
                            if profile:
                                bf.start[EXPERT] = bf.start[MARK]
                            down_expert(be, rt, e2_w, e2_s, index, at, count, valid, times, batch, layer)
                            if profile:
                                times[batch, layer, w, cycles_word + e] += bf.start[MARK] - bf.start[EXPERT]
                    if ready(bf):
                        combine_rows(bf, rt, valid, LD, workers, bf.d_col if tp else None)
                        settle(bf)
                    boundary(bf, times, batch, layer, phase["combine"], page)

    # Only the arguments that this kernel has: the others would change its
    # source and cache key.
    names = [*GANG_ARGS[:-1], "times", "control", "rank", "pos0", "n", "batch"]
    unused = (() if profile else ("times",)) + (() if tp else ("hidden", "routes", "control", "rank"))
    if unused:
        params, dropped = [], []
        for name, param in zip(names, prefill_moe.params, strict=True):
            (dropped if name in unused else params).append(param)
        buffers = {k: v for k, v in prefill_moe.buffer_map.items() if not any(k.same_as(p) for p in dropped)}
        prefill_moe = type(prefill_moe)(params, prefill_moe.body, prefill_moe.ret_type, buffers, prefill_moe.attrs)
    # Qwen3's grouped Q4 panel conversion (#570, BatchMapLoads): each
    # conversion computes eight vectors before it stores them. The same bytes.
    prefill_moe = prefill_moe.with_attr("hexagon.batch_panel_loads", 1)
    # The Session compiles a placement's kernels in one translation unit:
    # their outlined helpers take the kernel's name.
    return prefill_moe.with_attr("global_symbol", f"prefill_lfm2_moe{'_tp' if tp else ''}_{layers.start}_{layers.stop}")
