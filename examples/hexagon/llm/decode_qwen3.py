"""Qwen3 Q4 decode. One invocation runs one token through a contiguous stage.

The caller supplies layer-local slices of the bundle stacks, including the
scales. Only the first stage embeds and only the last reads the untied head.
Between them xs carries an fp32 residual by DMA. The token buffer is shared
by the two ends. The final scalar is the pipeline step, relative to pos0.

In a two-cDSP gang both members run every layer. Each computes disjoint
output rows over all K slices, then gathers the complete vector by DMA.
KV and the paired query heads stay local throughout.
"""

from dataclasses import replace
from math import prod

from tilelang.hexagon import language as T

import decode_profile as prof
from decode import BLOCK, DEPTH, HEAD_BLOCK, NW, add_gumbel, residual_block, rms_norm
from decode_fp16 import POS_BLOCK, TILE, RopeLayout, attend, kv_layouts, norm_rope
from model import FULL, Config
from stream import Phase, Projection, Stream, gemv_block

PROJECTIONS = ("attn.qkv", "out_proj", "ffn.w13", "ffn.w2")
STACKS = tuple(key for p in PROJECTIONS for key in (p, p + ".scale")) + ("op_norm", "ffn_norm", "q_norm", "k_norm")
BUNDLE_ARGS = (*STACKS, "embed", "embed.scale", "head", "head.scale", "final_norm")
LAYER_ARGS = (*STACKS, "kv_k", "kv_v")
BUFFER_ARGS = (*BUNDLE_ARGS, "cos", "sin", "kv_k", "kv_v", "x", "mix", "ff", "cand", "tokens", "logits", "scores", "sampling", "xs")
GANG_ARGS = (*BUFFER_ARGS[:-1], "control")


def gang_workers(c: Config) -> int:
    """Workers per cDSP. A worker owns whole GQA groups and row blocks."""
    return NW if c.kv_heads % (2 * NW) == 0 and c.ff % (2 * NW * BLOCK) == 0 else NW // 2


def lower_stage(func, target="hexagon"):
    """Lower a role once for Session.of_lowered.

    Panel and Crouton layouts need static bounds. Only the outer axis
    varies, so changing its extent leaves every stride intact. Register
    the one-layer minimum with Session. The stage binder checks the full
    spans for each invocation, including unequal stages sharing a role.
    """
    from tilelang.hexagon.runtime.session import lower_kernels

    ((name, src, params, out),) = lower_kernels([(func, [])], target)
    limit = params[0].shape[0]
    for i, key in enumerate(BUFFER_ARGS):
        if key in LAYER_ARGS:
            n, *rest = params[i].shape
            params[i] = replace(params[i], shape=[n // limit, *rest])
    return name, src, params, out


def stage_shapes(c: Config, shapes: dict, layers: range, *, tensor_parallel=False) -> dict:
    """Check the full bundle shapes and return the stage's weight extents.

    Absent endpoints use small, unread arguments. No layer has a conv stack.
    """
    D, F, V, HD = c.dim, c.ff, c.vocab, c.head_dim
    c.require_device_model(fp16=False)
    if c.rope.get(FULL, (None, None))[1] != 1.0:
        raise ValueError("Qwen3 requires default whole-head RoPE")
    if layers.step != 1 or not 0 <= layers.start < layers.stop <= c.layers:
        raise ValueError(f"invalid Qwen3 stage {layers}")
    if (
        c.model_type != "qwen3"
        or set(c.layer_types) != {FULL}
        or c.sandwich_norm
        or c.head_gate
        or HD != 128
        or c.heads * HD != D
        or c.kv_heads <= 0
        or c.kv_heads % NW
        or c.heads % c.kv_heads
        or D % (NW * BLOCK)
        or F % (NW * BLOCK)
        or min(D, F, V) <= 0
    ):
        raise ValueError("Qwen3 decode needs untied FULL layers, HD128, whole KV groups and whole blocks per worker")

    def check(name, expected):
        if tuple(shapes.get(name, ())) != expected:
            raise ValueError(f"{name} shape {shapes.get(name)} should be {expected}")

    for name, rows, cols in zip(PROJECTIONS, (D + 2 * c.kv_heads * HD, D, 2 * F, D), (D, D, D, F), strict=True):
        shape = shapes.get(name, ())
        if len(shape) != 4 or not 0 < shape[3] <= 2048 or shape[3] % 64 or cols % shape[3]:
            raise ValueError(f"{name} needs whole group-64 slices of at most 2048 columns")
        width = shape[3]
        check(name, (c.layers, cols // width, rows, width))
        check(name + ".scale", (c.layers, cols // width, rows // BLOCK, width // 64, BLOCK))
    for name in ("op_norm", "ffn_norm", "q_norm", "k_norm"):
        check(name, (c.layers, HD if name in ("q_norm", "k_norm") else D))
    padded = (V + 511) // 512 * 512
    check("head", (1, 1, padded, D))
    check("head.scale", (1, 1, padded // HEAD_BLOCK, 1, HEAD_BLOCK))
    check("embed", (V, D))
    check("embed.scale", (V,))
    check("final_norm", (D,))
    local = {name: tuple(shapes[name]) for name in BUNDLE_ARGS}
    if tensor_parallel:
        if layers != range(c.layers):
            raise ValueError("both Qwen3 gang members must run every layer")
        for name in (*PROJECTIONS, "head"):
            for key in (name, name + ".scale"):
                count, slices, rows, *rest = local[key]
                local[key] = (count, slices, rows // 2, *rest)
        # Match the padded head split. The last embedding rows are unread.
        local["embed"], local["embed.scale"] = (padded // 2, D), (padded // 2,)
        return local
    for name in STACKS:
        local[name] = (len(layers), *local[name][1:])
    if layers.start:
        local["embed"], local["embed.scale"] = (1, 128), (32,)
    if layers.stop != c.layers:
        local["head"], local["head.scale"] = (1, 1, 1, 128), (1, 1, 1, 1, HEAD_BLOCK)
        local["final_norm"] = (32,)
    return local


@T.macro
def quantize(src, xq, sa, amax, K: int):
    """stream.quantize with the unrolled kernel's four-vector grouping.

    A runtime loop changes VTCM reuse, so BatchMapLoads may leave these
    casts unbatched. On v79 that can change rounding near a half-integer.
    Both D and F are multiples of NW * BLOCK (512).
    """
    T.reduce_absmax(src, amax, dim=1)
    for block in T.serial(K // 256):
        for group in list(range(4)):
            for j in T.Parallel(64):
                k = block * 256 + group * 64 + j
                v = src[0, k] * (T.float32(32767) / T.max(amax[0], T.float32(1e-30)))
                xq[0, k] = T.Cast("int16", v + T.if_then_else(v >= T.float32(0), T.float32(0.5), T.float32(-0.5)))
    sa[0] = T.max(amax[0], T.float32(1e-30)) / T.float32(32767)


@T.macro
def store_block(b, rw, rs, k, xq, sa, acc, cols: int, slices: int, dst, off, clock=None):
    """Complete all K slices of a Q, K or V block before publishing it."""
    gemv_block(xq, sa, rw, rs, k, acc, (b % slices) * cols, cols, 64, b % slices == 0, clock)
    if b % slices == slices - 1:
        for j in T.Parallel(BLOCK):
            dst[0, off + b // slices * BLOCK + j] = acc[0, j]


@T.macro
def glu_block(b, rw, rs, k, xq, sa, acc, cols: int, slices: int, gate, ff, row0, clock=None):
    """Finish a gate block, then its up block, before applying SwiGLU."""
    gemv_block(xq, sa, rw, rs, k, acc, (b % slices) * cols, cols, 64, b % slices == 0, clock)
    if b % slices == slices - 1:
        row = b // slices
        if row % 2 == 0:
            for j in T.Parallel(BLOCK):
                gate[0, j] = acc[0, j]
        else:
            for j in T.Parallel(BLOCK):
                ff[0, row0 + row // 2 * BLOCK + j] = gate[0, j] * T.sigmoid(gate[0, j]) * acc[0, j]


@T.macro
def head_block(
    b,
    rw,
    rs,
    k,
    xq,
    sa,
    acc,
    D: int,
    V: int,
    logits,
    first,
    pos,
    sampling,
    run_m,
    run_s,
    best,
    besti,
    bm,
    bs,
    bi,
    ex,
    idx,
    hx,
    hy,
    cooperative: bool,
    local: bool,
    clock,
):
    """Merge a 64-row block into this worker's log-sum-exp and proposal.

    Only real logits go to the caller. Padding contributes neither probability nor
    a proposal, including for sampling. All workers reach the same barriers.
    """
    v0 = first + b * HEAD_BLOCK
    if v0 < V:
        gemv_block(xq, sa, rw, rs, k, acc, 0, D, D, True, clock)
        for j in T.Parallel(HEAD_BLOCK):
            if v0 + j < V:
                logits[0, b * HEAD_BLOCK + j if local else v0 + j] = acc[0, j]
            else:
                acc[0, j] = -T.infinity("float32")
        T.reduce_max(acc, bm, dim=1)
        for i, j in T.Parallel(1, HEAD_BLOCK):
            ex[i, j] = T.if_then_else(v0 + j < V, T.exp(acc[i, j] - T.max(run_m[0], bm[0])), T.float32(0))
        T.reduce_sum(ex, bs, dim=1)
        run_s[0] = run_s[0] * T.exp(run_m[0] - T.max(run_m[0], bm[0])) + bs[0]
        run_m[0] = T.max(run_m[0], bm[0])
        if sampling[0] > T.float32(0):
            add_gumbel(acc, sampling[0], T.Cast("int32", sampling[1]), pos, v0, hx, hy)
            for i, j in T.Parallel(1, HEAD_BLOCK):
                acc[i, j] = T.if_then_else(v0 + j < V, acc[i, j], -T.infinity("float32"))
            T.reduce_max(acc, bm, dim=1)
        for i, j in T.Parallel(1, HEAD_BLOCK):
            idx[i, j] = T.if_then_else(acc[i, j] == bm[0], T.Cast("float32", j), T.float32(3.0e38))
        T.reduce_min(idx, bi, dim=1)
        if bm[0] > best[0]:
            best[0] = bm[0]
            besti[0] = bi[0] + T.Cast("float32", v0)
    if cooperative and (b + 1) % 16 == 0:
        prof.sync(clock)


@T.macro
def propose(
    st, phase: int, w, xq, sa, logits, cand, pos, sampling, D: int, V: int, VW: int, cooperative: bool, local: bool = False, clock=None
):
    """Publish the winning ID and unperturbed softmax statistics for worker w."""
    acc_h = T.alloc_fragment((1, HEAD_BLOCK), "float32")
    ex = T.alloc_fragment((1, HEAD_BLOCK), "float32")
    hx = T.alloc_fragment((1, HEAD_BLOCK), "uint32")
    hy = T.alloc_fragment((1, HEAD_BLOCK), "uint32")
    idx = T.alloc_fragment((1, HEAD_BLOCK), "float32")
    bm = T.alloc_fragment((1,), "float32")
    bs = T.alloc_fragment((1,), "float32")
    bi = T.alloc_fragment((1,), "float32")
    run_m = T.alloc_fragment((1,), "float32")
    run_s = T.alloc_fragment((1,), "float32")
    best = T.alloc_fragment((1,), "float32")
    besti = T.alloc_fragment((1,), "float32")
    run_m[0] = -T.infinity("float32")
    best[0] = -T.infinity("float32")
    run_s[0] = T.float32(0)
    besti[0] = T.float32(0)
    st.run(phase, lambda b, rw, rs, k: head_block(
        b, rw, rs, k, xq, sa, acc_h, D, V, logits, w * VW, pos, sampling,
        run_m, run_s, best, besti, bm, bs, bi, ex, idx, hx, hy, cooperative, local, clock,
    ), clock)  # fmt: skip
    cand[w, 0] = best[0]
    cand[w, 1] = besti[0]
    cand[w, 2] = run_m[0]
    cand[w, 3] = run_s[0]


@T.macro
def finish_head(cand, tokens, logits, scores, t, n_forced, V: int, max_tokens: int, workers: int = NW, dma: bool = False):
    """Worker zero combines the proposals in vocabulary order. Score before noise."""
    best = T.alloc_fragment((1,), "float32")
    besti = T.alloc_fragment((1,), "float32")
    best[0] = cand[0, 0]
    besti[0] = cand[0, 1]
    for v in list(range(1, workers)):
        better = cand[v, 0] > best[0]
        besti[0] = T.if_then_else(better, cand[v, 1], besti[0])
        best[0] = T.if_then_else(better, cand[v, 0], best[0])
    if t + 1 < max_tokens:
        tv = T.alloc_shared((32,), "int32") if dma else None
        lv = T.alloc_shared((1, 32), "float32") if dma else None
        at = T.max(0, T.min(t + 1, max_tokens - 1)) if dma else None
        if t + 1 >= n_forced:
            if dma:
                tv[0] = T.Cast("int32", besti[0])
                T.dma_copy(tv[0:1], tokens[at : at + 1])
                T.dma_wait()
            else:
                tokens[t + 1] = T.Cast("int32", besti[0])
        else:
            top = cand[0, 2]
            for v in list(range(1, workers)):
                top = T.max(top, cand[v, 2])
            total = cand[0, 3] * T.exp(cand[0, 2] - top)
            for v in list(range(1, workers)):
                total = total + cand[v, 3] * T.exp(cand[v, 2] - top)
            if dma:
                T.dma_copy(tokens[at : at + 1], tv[0:1])
                T.dma_wait()
            token = tv[0] if dma else tokens[t + 1]
            if token >= 0 and token < V:
                if dma:
                    col = T.max(0, T.min(token, V - 1))
                    T.dma_copy(logits[:, col : col + 1], lv[:, 0:1])
                    T.dma_wait()
                    scores[t] = lv[0, 0] - top - T.log(total)
                else:
                    scores[t] = logits[0, token] - top - T.log(total)
            else:
                scores[t] = -T.infinity("float32")


def gate_phase(w13, layer, w, F: int, workers=NW):
    """One worker's pairs of gate and up blocks, slices innermost."""
    fw, slices = F // workers, w13.slices

    def row(b):
        r = b // slices
        return r % 2 * F + w * fw + r // 2 * BLOCK

    return Phase(w13, layer, 2 * (fw // BLOCK) * slices, row, lambda b: b % slices)


class LayerStream(Stream):
    """Repeat one layer's phases, preserving the position of each ring.

    The prologue starts layer zero. Only the final DEPTH submissions need
    to decide between another layer and the (separately drained) head.
    """

    def __init__(self, phases, count, head):
        super().__init__(phases, DEPTH)
        self.count_layers = count
        self.head = Stream([head], DEPTH) if head is not None else None

    def layouts(self):
        return super().layouts() | (self.head.layouts() if self.head else {})

    def begin(self, layer):
        super().begin(layer)
        for phase in self.phases:
            phase.layer = layer

    def _next(self, offset):
        i, b = self.items[offset]
        ph = self.phases[i]
        layer = self.cycle + 1
        slot = (self._base(i, layer) + b) % self.depth
        next_block(ph, self.rings[self._key(ph)], layer, self.count_layers, b, slot, self.head, offset)


@T.macro
def next_block(ph, rings, layer, count, b: int, slot, head, offset: int):
    if layer < count:
        ph.proj.submit(rings, layer, ph.slice(b), ph.row(b), slot)
    else:
        if head is not None:
            if offset < len(head.items):
                head._submit(0, offset)
            elif offset == len(head.items) and offset < DEPTH - 1:
                # A short head leaves a hole before the final W2 consume.
                # Its cyclic wait would still count two groups for that hole.
                T.dma_wait()
        elif offset == 0:
            # No replacements. Finish the outstanding blocks before the
            # remaining waits assume a full pipeline.
            T.dma_wait()


@T.macro
def fetch_layer(kv_k, kv_v, kb, vb, block, blocks: int, planes, b, slot):
    """K stacks layers per head. V stacks layers per 32-column panel."""
    at = T.max(T.min(block(b), blocks - 1), 0) * POS_BLOCK
    T.dma_copy(kv_k[planes[0], at : at + POS_BLOCK, :], kb[slot, :, :])
    for j in list(range(128 // TILE)):
        T.dma_copy(kv_v[planes[1 + j], at : at + POS_BLOCK, :], vb[slot, :, j * TILE : (j + 1) * TILE])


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


@T.macro
def exchange(local, shared, width: int, gang, reload: bool = True):
    """Each worker publishes its rows. A different exchange separates reuses."""
    if gang is not None:
        control, w, worker, clock = gang
        start = worker * width
        prof.start(clock)
        T.dma_copy(local[:, start : start + width], shared[:, start : start + width])
        gang_barrier(control, w, clock)
        if T.call_extern("int32", "tl_gang_ok") != 0:
            T.dma_copy(shared, local)
            T.dma_wait()
        prof.stop(clock, prof.DMA)
    else:
        T.sync_grid()
        if reload:
            T.copy(shared, local)


def make_decode(
    c: Config,
    shapes: dict,
    max_pos: int,
    max_tokens: int,
    layers: range | None = None,
    *,
    cooperative: bool = True,
    tensor_parallel: bool = False,
    profile: bool = False,
    streamed_kv: bool = False,
):
    """One Qwen3 step. shapes describes the unsplit bundle from quantize.py.

    The caller checks the prompt IDs and position bounds, supplies a token
    slot for each step and starts each stage at the same absolute position.
    """
    layers = range(c.layers) if layers is None else layers
    tp = tensor_parallel
    if profile and not tp:
        raise ValueError("decode profiling requires tensor parallelism")
    sh = stage_shapes(c, shapes, layers, tensor_parallel=tp)
    if not 0 < max_pos <= 40960 or max_pos % POS_BLOCK or max_tokens <= 0:
        raise ValueError("Qwen3 needs a positive token capacity and 256-aligned context up to 40960")
    first, last = layers.start == 0, layers.stop == c.layers
    D, F, V, HD = c.dim, c.ff, c.vocab, c.head_dim
    nw = gang_workers(c) if tp else NW
    members = 2 if tp else 1
    workers = members * nw
    local_d, local_f, kv_heads = D // members, F // members, c.kv_heads // members
    padded = shapes["head"][2]
    DW, FW, VW = D // workers, F // workers, padded // workers
    KH, group = kv_heads // nw, c.heads // c.kv_heads
    KW = KH * HD
    eps = c.eps
    rope = RopeLayout(c)
    span = rope.spans[FULL]
    # Static layout bounds, independent of the stage cut. Each KV buffer
    # fits one fd and every logical element index fits a signed int32.
    limit = (2**31 - 1) // max(kv_heads * max_pos * HD * 2, *(prod(sh[k][1:]) for k in STACKS))
    if len(layers) > limit:
        raise ValueError(f"Qwen3 stage exceeds {limit} addressable layers")
    for name in STACKS:
        sh[name] = (limit, *sh[name][1:])
    vl = padded if tp else V if last else 32

    @T.prim_func
    def decode(
        qkv_w: T.Tensor(sh["attn.qkv"], "int4"),
        qkv_s: T.Tensor(sh["attn.qkv.scale"], "float16"),
        out_w: T.Tensor(sh["out_proj"], "int4"),
        out_s: T.Tensor(sh["out_proj.scale"], "float16"),
        w13_w: T.Tensor(sh["ffn.w13"], "int4"),
        w13_s: T.Tensor(sh["ffn.w13.scale"], "float16"),
        w2_w: T.Tensor(sh["ffn.w2"], "int4"),
        w2_s: T.Tensor(sh["ffn.w2.scale"], "float16"),
        op_norm: T.Tensor(sh["op_norm"], "float32"),
        ffn_norm: T.Tensor(sh["ffn_norm"], "float32"),
        q_norm: T.Tensor(sh["q_norm"], "float32"),
        k_norm: T.Tensor(sh["k_norm"], "float32"),
        embed: T.Tensor(sh["embed"], "int8"),
        embed_s: T.Tensor(sh["embed.scale"], "float32"),
        head_w: T.Tensor(sh["head"], "int8"),
        head_s: T.Tensor(sh["head.scale"], "float16"),
        final_norm: T.Tensor(sh["final_norm"], "float32"),
        rope_cos: T.Tensor(rope.shape(max_pos), "float32"),
        rope_sin: T.Tensor(rope.shape(max_pos), "float32"),
        kv_k: T.Tensor((limit * kv_heads, max_pos, HD), "float16"),
        kv_v: T.Tensor((limit * kv_heads * (HD // TILE), max_pos, TILE), "float16"),
        x: T.Tensor((1, D), "float32"),
        mix: T.Tensor((1, D), "float32"),
        ff: T.Tensor((1, F), "float32"),
        cand: T.Tensor((workers, 4), "float32"),
        tokens: T.Tensor((max_tokens,), "int32"),
        logits: T.Tensor((1, vl), "float32"),
        scores: T.Tensor((max_tokens,), "float32"),
        sampling: T.Tensor((2,), "float32"),
        # A gang has no inter-stage residual. Bind its control page here.
        xs: T.Tensor((1024,) if tp else (1, D), "int32" if tp else "float32"),
        times: T.Tensor((max_tokens, nw, len(prof.PHASES), len(prof.FIELDS)), "int64"),
        rank: T.int32,
        count: T.int32,
        pos0: T.int32,
        n_forced: T.int32,
        t: T.int32,
    ):
        with T.Kernel(nw, num_workers=nw, cooperative=cooperative) as w:
            # w indexes local weights and KV. bx is the global block index
            # for activation stripes, proposal slots and vocabulary offsets.
            bx = T.max(0, T.min(rank, 1)) * nw + w if tp else w
            clock = prof.Clock() if profile else None
            gang = (xs, w, bx, clock) if tp else None
            qkv_p = Projection(qkv_w, qkv_s, 64, BLOCK)
            out_p = Projection(out_w, out_s, 64, BLOCK)
            w13 = Projection(w13_w, w13_s, 64, BLOCK)
            w2 = Projection(w2_w, w2_s, 64, BLOCK)
            head = Projection(head_w, head_s, D, HEAD_BLOCK, bits=8) if last else None

            xf = T.alloc_shared((1, D), "float32") if tp else T.alloc_fragment((1, D), "float32")
            hf = T.alloc_shared((1, D), "float32") if tp else T.alloc_fragment((1, D), "float32")
            sq = T.alloc_fragment((1, D), "float32")
            xq = T.alloc_fragment((1, D), "int16")
            ffx = T.alloc_shared((1, F), "float32") if tp else T.alloc_fragment((1, F), "float32")
            ffq = T.alloc_fragment((1, F), "int16")
            s1 = T.alloc_fragment((1,), "float32")
            sa = T.alloc_fragment((1,), "float32")
            amax = T.alloc_fragment((1,), "float32")
            acc = T.alloc_fragment((1, BLOCK), "float32")
            gate = T.alloc_fragment((1, BLOCK), "float32")
            tv = T.alloc_shared((32,), "int32") if first else None
            erow = T.alloc_shared((1, D), "int8") if first else None
            xv = T.alloc_shared((1, D), "float32") if not (first and last) else None
            qkv = T.alloc_shared((1, DW + 2 * KW), "float32")
            att = T.alloc_fragment((1, DW), "float16")
            tmp = T.alloc_shared((1, HD), "float32")
            sq_hd = T.alloc_fragment((1, HD), "float32")
            qg = T.alloc_fragment((group, HD), "float16")
            kb = T.alloc_shared((2, POS_BLOCK, HD), "float16")
            vb = T.alloc_shared((2, POS_BLOCK, HD), "float16")
            sc = T.alloc_fragment((group, POS_BLOCK), "float32")
            pr = T.alloc_fragment((group, POS_BLOCK), "float32")
            pr16 = T.alloc_fragment((group, POS_BLOCK), "float16")
            o = T.alloc_fragment((group, HD), "float32")
            m = T.alloc_fragment((group,), "float32")
            mb = T.alloc_fragment((group,), "float32")
            ls = T.alloc_fragment((group,), "float32")
            lb = T.alloc_fragment((group,), "float32")
            alpha = T.alloc_fragment((group,), "float32")

            # All slices of a row block travel together. W13 alternates
            # complete gate and up blocks from the two halves of the stack.
            S = w13.slices
            phases = [
                Phase.rows(qkv_p, 0, w * DW, DW // BLOCK),
                Phase.rows(qkv_p, 0, local_d + w * KW, KW // BLOCK),
                Phase.rows(qkv_p, 0, local_d + kv_heads * HD + w * KW, KW // BLOCK),
                Phase.rows(out_p, 0, w * DW, DW // BLOCK),
                gate_phase(w13, 0, w, local_f, nw),
                Phase.rows(w2, 0, w * DW, DW // BLOCK),
            ]
            n_layers = T.max(1, T.min(count, limit))
            st = LayerStream(phases, n_layers, Phase.rows(head, 0, w * VW, VW // HEAD_BLOCK) if last else None)
            T.annotate_layout({**st.layouts(), **kv_layouts(kv_k, kv_v), **kv_layouts(kb, vb)})
            if tp:
                T.annotate_dma_only(x, mix, ff, tokens, cand, logits)
            else:
                T.annotate_dma_only(xs)
            if last and not tp:
                T.annotate_write_through(kv_k, kv_v, tokens)
            else:
                T.annotate_write_through(kv_k, kv_v)
            if profile:
                for p in T.unroll(len(prof.PHASES)):
                    for j in T.unroll(len(prof.FIELDS)):
                        clock.words[p, j] = T.int64(0)
                prof.start(clock, 1)
            st.prologue()
            pos = pos0 + t
            if first:
                at = T.max(T.min(t, max_tokens - 1), 0)
                T.dma_copy(tokens[at : at + 1], tv[0:1])
                T.dma_wait()
                token = T.max(T.min(tv[0], V - 1), 0)
                if tp:
                    prof.start(clock)
                    if w == 0 and token // (padded // 2) == rank:
                        row = token % (padded // 2)
                        T.dma_copy(embed[row : row + 1, :], erow)
                        T.dma_wait()
                        for i, j in T.Parallel(1, D):
                            xf[i, j] = T.Cast("float32", erow[i, j]) * embed_s[row]
                        T.dma_copy(xf, x)
                    gang_barrier(xs, w, clock)
                    if T.call_extern("int32", "tl_gang_ok") != 0:
                        T.dma_copy(x, xf)
                        T.dma_wait()
                    prof.stop(clock, prof.DMA)
                else:
                    T.dma_copy(embed[token : token + 1, :], erow)
                    T.dma_wait()
                    for i, j in T.Parallel(1, D):
                        xf[i, j] = T.Cast("float32", erow[i, j]) * embed_s[token]
            else:
                T.dma_copy(xs, xv)
                T.dma_wait()
                T.copy(xv, xf)
            if not tp:
                for j in T.Parallel(DW):
                    x[0, w * DW + j] = xf[0, w * DW + j]

            if profile:
                prof.stop(clock, prof.TOTAL, 1)
                clock.select("qkv")
            for i in T.serial(n_layers):
                prof.start(clock, 1)
                st.begin(i)
                if not tp and i > 0:
                    T.copy(x, xf)
                rms_norm(xf, lambda j, i=i: op_norm[i, j], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                for part, off in ((0, 0), (1, DW), (2, DW + KW)):
                    st.run(
                        part,
                        lambda b, rw, rs, k, off=off: store_block(b, rw, rs, k, xq, sa, acc, qkv_p.cols, qkv_p.slices, qkv, off, clock),
                        clock,
                    )
                prof.phase(clock, "attention")
                # Q, K and V are concatenated, unlike the interleaved FP16
                # projection. Each worker owns complete GQA groups.
                coeffs = (rope_cos, rope_sin, span, rope.width, pos, tmp, sq_hd, s1, HD, eps)
                for h in list(range(KH)):
                    kvh = w * KH + h
                    q0 = h * group * HD
                    for q in list(range(group)):
                        norm_rope(qkv, q0 + q * HD, lambda d, i=i: q_norm[i, d], *coeffs)
                    norm_rope(qkv, DW + h * HD, lambda d, i=i: k_norm[i, d], *coeffs)
                    key = kvh * n_layers + i
                    panels = [(kvh * (HD // TILE) + j) * n_layers + i for j in range(HD // TILE)]
                    for d in T.Parallel(HD):
                        kv_k[key, pos, d] = T.Cast("float16", qkv[0, DW + h * HD + d])
                    for j in list(range(HD // TILE)):
                        for d in T.Parallel(TILE):
                            kv_v[panels[j], pos, d] = T.Cast("float16", qkv[0, DW + KW + h * HD + j * TILE + d])
                    attend(
                        qkv, q0, kv_k, kv_v, lambda b: b, max_pos // POS_BLOCK,
                        [key, *panels], pos, 0, att, q0, lambda q: T.float32(1), group, HD, qg, kb, vb, sc, pr, pr16,
                        o, m, mb, ls, lb, alpha, cooperative, True, fetch_layer, 1 + HD // TILE, clock,
                    )  # fmt: skip
                # In a gang the full VTCM vectors also hold each worker's
                # output stripe. No cached read or store touches the exchange.
                for j in T.Parallel(DW):
                    if tp:
                        hf[0, bx * DW + j] = T.Cast("float32", att[0, j])
                    else:
                        mix[0, w * DW + j] = T.Cast("float32", att[0, j])
                exchange(hf, mix, DW, gang)
                prof.phase(clock, "out")
                quantize(hf, xq, sa, amax, D)
                st.run(
                    3,
                    lambda b, rw, rs, k: residual_block(
                        b, rw, rs, k, xq, sa, acc, out_p.cols, out_p.slices, xf if tp else x, bx * DW, clock
                    ),
                    clock,
                )
                exchange(xf, x, DW, gang)
                prof.phase(clock, "gate/up")
                rms_norm(xf, lambda j, i=i: ffn_norm[i, j], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                st.run(
                    4,
                    lambda b, rw, rs, k: glu_block(b, rw, rs, k, xq, sa, acc, w13.cols, S, gate, ffx if tp else ff, bx * FW, clock),
                    clock,
                )
                exchange(ffx, ff, FW, gang)
                prof.phase(clock, "down")
                quantize(ffx, ffq, sa, amax, F)
                st.run(
                    5,
                    lambda b, rw, rs, k: residual_block(b, rw, rs, k, ffq, sa, acc, w2.cols, w2.slices, xf if tp else x, bx * DW, clock),
                    clock,
                )
                exchange(xf, x, DW, gang, reload=False)
                prof.stop(clock, prof.TOTAL, 1)

            if last:
                if profile:
                    clock.select("head")
                    prof.start(clock, 1)
                if not tp:
                    T.copy(x, xf)
                rms_norm(xf, lambda j: final_norm[j], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                if tp:
                    # Keep global IDs for masking and Gumbel noise. Publish
                    # raw logits and proposals together before worker 0 scores.
                    raw = T.alloc_shared((1, VW), "float32")
                    proposals = T.alloc_shared((workers, 4), "float32")
                    T.clear(raw)
                    propose(st.head, 0, bx, xq, sa, raw, proposals, pos, sampling, D, V, VW, cooperative, True, clock)
                    prof.start(clock)
                    T.dma_copy(raw, logits[:, bx * VW : bx * VW + VW])
                    T.dma_copy(proposals[bx, :], cand[bx, :])
                    gang_barrier(xs, w, clock)
                    if bx == 0 and T.call_extern("int32", "tl_gang_ok") != 0:
                        T.dma_copy(cand, proposals)
                        T.dma_wait()
                        prof.stop(clock, prof.DMA)
                        finish_head(proposals, tokens, logits, scores, t, n_forced, V, max_tokens, workers, True)
                    if profile:
                        prof.stop(clock, prof.TOTAL, 1)
                        for p in T.unroll(len(prof.PHASES)):
                            for j in T.unroll(len(prof.FIELDS)):
                                times[t, w, p, j] = clock.words[p, j]
                    # The pipeline joins both members before the next token.
                else:
                    propose(st.head, 0, w, xq, sa, logits, cand, pos, sampling, D, V, VW, cooperative)
                    T.sync_grid()
                    if w == 0:
                        finish_head(cand, tokens, logits, scores, t, n_forced, V, max_tokens)
            else:
                if w == 0:
                    T.copy(x, xv)
                    T.dma_copy(xv, xs)
                    T.dma_wait()

            if streamed_kv:
                # Only the new position is stored through cache. fetch_layer
                # reads the prefix by DMA. Cover the whole physical tile in
                # each K head and V panel of every local layer.
                tile = pos // TILE
                if w == 0:
                    T.evaluate(
                        T.call_extern("void", "tl_stream_cache_range", kv_k.data, tile * TILE * HD * 2, TILE * HD * 2, max_pos * HD * 2)
                    )
                    T.evaluate(
                        T.call_extern(
                            "void", "tl_stream_cache_range", kv_v.data, tile * TILE * TILE * 2, TILE * TILE * 2, max_pos * TILE * 2
                        )
                    )

    if profile:
        return decode
    # Keep the original signatures and cache keys for unprofiled kernels.
    params = list(decode.params)
    times = params.pop(len(GANG_ARGS))
    buffers = {k: v for k, v in decode.buffer_map.items() if not k.same_as(times)}
    decode = type(decode)(params, decode.body, decode.ret_type, buffers, decode.attrs)
    return decode if tp else decode.specialize({decode.params[-5]: 0})
