"""Qwen3 Q4 decode. One invocation runs one token through a contiguous stage.

The caller supplies layer-local slices of the bundle stacks, including the
scales. Only the first stage embeds and only the last reads the untied head.
Between them xs carries an fp32 residual by DMA. The token buffer is shared
by the two ends. The final scalar is the pipeline step, relative to pos0.
"""

from tilelang.hexagon import language as T

from decode import BLOCK, DEPTH, HEAD_BLOCK, NW, add_gumbel, residual_block, rms_norm
from decode_fp16 import POS_BLOCK, RopeLayout, attend, kv_layouts, kv_plan, norm_rope
from model import FULL, Config
from stream import Phase, Projection, Stream, gemv_block, quantize

PROJECTIONS = ("attn.qkv", "out_proj", "ffn.w13", "ffn.w2")
STACKS = tuple(key for p in PROJECTIONS for key in (p, p + ".scale")) + ("op_norm", "ffn_norm", "q_norm", "k_norm")
BUNDLE_ARGS = (*STACKS, "embed", "embed.scale", "head", "head.scale", "final_norm")


def stage_shapes(c: Config, shapes: dict, layers: range) -> dict:
    """Check the full bundle shapes and return the stage's weight extents.

    Absent endpoints use small, unread arguments. No layer has a conv stack.
    """
    D, F, V, HD = c.dim, c.ff, c.vocab, c.head_dim
    if layers.step != 1 or not 0 <= layers.start < layers.stop <= c.layers:
        raise ValueError(f"invalid Qwen3 stage {layers}")
    if (
        c.tied
        or set(c.layer_types) != {FULL}
        or c.sandwich_norm
        or c.head_gate
        or c.rope[FULL][1] != 1.0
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
    for name in STACKS:
        local[name] = (len(layers), *local[name][1:])
    if layers.start:
        local["embed"], local["embed.scale"] = (1, 128), (32,)
    if layers.stop != c.layers:
        local["head"], local["head.scale"] = (1, 1, 1, 128), (1, 1, 1, 1, HEAD_BLOCK)
        local["final_norm"] = (32,)
    return local


@T.macro
def store_block(b, rw, rs, k, xq, sa, acc, cols: int, slices: int, dst, off):
    """Complete all K slices of a Q, K or V block before publishing it."""
    gemv_block(xq, sa, rw, rs, k, acc, (b % slices) * cols, cols, 64, b % slices == 0)
    if b % slices == slices - 1:
        for j in T.Parallel(BLOCK):
            dst[0, off + b // slices * BLOCK + j] = acc[0, j]


@T.macro
def glu_block(b, rw, rs, k, xq, sa, acc, cols: int, slices: int, gate, ff, row0):
    """Finish a gate block, then its up block, before applying SwiGLU."""
    gemv_block(xq, sa, rw, rs, k, acc, (b % slices) * cols, cols, 64, b % slices == 0)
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
):
    """Merge a 64-row block into this worker's log-sum-exp and proposal.

    Only real logits go to DDR. Padding contributes neither probability nor
    a proposal, including for sampling. All workers reach the same barriers.
    """
    v0 = first + b * HEAD_BLOCK
    if v0 < V:
        gemv_block(xq, sa, rw, rs, k, acc, 0, D, D, True)
        for j in T.Parallel(HEAD_BLOCK):
            if v0 + j < V:
                logits[0, v0 + j] = acc[0, j]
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
        T.sync_grid()


@T.macro
def propose(st, phase: int, w, xq, sa, logits, cand, pos, sampling, D: int, V: int, VW: int, cooperative: bool):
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
        run_m, run_s, best, besti, bm, bs, bi, ex, idx, hx, hy, cooperative,
    ))  # fmt: skip
    cand[w, 0] = best[0]
    cand[w, 1] = besti[0]
    cand[w, 2] = run_m[0]
    cand[w, 3] = run_s[0]


@T.macro
def finish_head(cand, tokens, logits, scores, t, n_forced, V: int, max_tokens: int):
    """Worker zero combines the proposals in vocabulary order. Score before noise."""
    best = T.alloc_fragment((1,), "float32")
    besti = T.alloc_fragment((1,), "float32")
    best[0] = cand[0, 0]
    besti[0] = cand[0, 1]
    for v in list(range(1, NW)):
        better = cand[v, 0] > best[0]
        besti[0] = T.if_then_else(better, cand[v, 1], besti[0])
        best[0] = T.if_then_else(better, cand[v, 0], best[0])
    if t + 1 < max_tokens:
        if t + 1 >= n_forced:
            tokens[t + 1] = T.Cast("int32", besti[0])
        else:
            top = cand[0, 2]
            for v in list(range(1, NW)):
                top = T.max(top, cand[v, 2])
            total = cand[0, 3] * T.exp(cand[0, 2] - top)
            for v in list(range(1, NW)):
                total = total + cand[v, 3] * T.exp(cand[v, 2] - top)
            token = tokens[t + 1]
            if token >= 0 and token < V:
                scores[t] = logits[0, token] - top - T.log(total)
            else:
                scores[t] = -T.infinity("float32")


def gate_phase(w13, layer, w, F: int):
    """One worker's pairs of gate and up blocks, slices innermost."""
    fw, slices = F // NW, w13.slices

    def row(b):
        r = b // slices
        return r % 2 * F + w * fw + r // 2 * BLOCK

    return Phase(w13, layer, 2 * (fw // BLOCK) * slices, row, lambda b: b % slices)


def make_decode(c: Config, shapes: dict, max_pos: int, max_tokens: int, layers: range | None = None, *, cooperative: bool = True):
    """One Qwen3 step. shapes describes the unsplit bundle from quantize.py.

    The caller checks the prompt IDs and position bounds, supplies a token
    slot for each step and starts each stage at the same absolute position.
    """
    layers = range(c.layers) if layers is None else layers
    sh = stage_shapes(c, shapes, layers)
    if not 0 < max_pos <= 40960 or max_pos % POS_BLOCK or max_tokens <= 0:
        raise ValueError("Qwen3 needs a positive token capacity and 256-aligned context up to 40960")
    first, last = layers.start == 0, layers.stop == c.layers
    D, F, V, HD, L = c.dim, c.ff, c.vocab, c.head_dim, len(layers)
    DW, FW, VW = D // NW, F // NW, shapes["head"][2] // NW
    KH, group = c.kv_heads // NW, c.heads // c.kv_heads
    KW = KH * HD
    eps = c.eps
    rope = RopeLayout(c)
    span = rope.spans[FULL]
    rows = kv_plan(c, max_pos, layers)[2]
    vl = V if last else 32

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
        kv_k: T.Tensor((c.kv_heads, rows, HD), "float16"),
        kv_v: T.Tensor((c.kv_heads, rows, HD), "float16"),
        x: T.Tensor((1, D), "float32"),
        mix: T.Tensor((1, D), "float32"),
        ff: T.Tensor((1, F), "float32"),
        cand: T.Tensor((NW, 4), "float32"),
        tokens: T.Tensor((max_tokens,), "int32"),
        logits: T.Tensor((1, vl), "float32"),
        scores: T.Tensor((max_tokens,), "float32"),
        sampling: T.Tensor((2,), "float32"),
        xs: T.Tensor((1, D), "float32"),
        pos0: T.int32,
        n_forced: T.int32,
        t: T.int32,
    ):
        with T.Kernel(NW, num_workers=NW, cooperative=cooperative) as w:
            qkv_p = Projection(qkv_w, qkv_s, 64, BLOCK)
            out_p = Projection(out_w, out_s, 64, BLOCK)
            w13 = Projection(w13_w, w13_s, 64, BLOCK)
            w2 = Projection(w2_w, w2_s, 64, BLOCK)
            head = Projection(head_w, head_s, D, HEAD_BLOCK, bits=8) if last else None

            xf = T.alloc_fragment((1, D), "float32")
            hf = T.alloc_fragment((1, D), "float32")
            sq = T.alloc_fragment((1, D), "float32")
            xq = T.alloc_fragment((1, D), "int16")
            ffx = T.alloc_fragment((1, F), "float32")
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
            phases = []
            for i in list(range(L)):
                phases.append(Phase.rows(qkv_p, i, w * DW, DW // BLOCK))
                phases.append(Phase.rows(qkv_p, i, D + w * KW, KW // BLOCK))
                phases.append(Phase.rows(qkv_p, i, D + c.kv_heads * HD + w * KW, KW // BLOCK))
                phases.append(Phase.rows(out_p, i, w * DW, DW // BLOCK))
                phases.append(gate_phase(w13, i, w, F))
                phases.append(Phase.rows(w2, i, w * DW, DW // BLOCK))
            if last:
                phases.append(Phase.rows(head, 0, w * VW, VW // HEAD_BLOCK))
            st = Stream(phases, DEPTH)
            T.annotate_layout({**st.layouts(), **kv_layouts(kv_k, kv_v), **kv_layouts(kb, vb)})
            T.annotate_dma_only(xs)
            if last:
                T.annotate_write_through(kv_k, kv_v, tokens)
            else:
                T.annotate_write_through(kv_k, kv_v)
            st.prologue()
            pos = pos0 + t
            if first:
                at = T.max(T.min(t, max_tokens - 1), 0)
                T.dma_copy(tokens[at : at + 1], tv[0:1])
                T.dma_wait()
                token = T.max(T.min(tv[0], V - 1), 0)
                T.dma_copy(embed[token : token + 1, :], erow)
                T.dma_wait()
                for i, j in T.Parallel(1, D):
                    xf[i, j] = T.Cast("float32", erow[i, j]) * embed_s[token]
            else:
                T.dma_copy(xs, xv)
                T.dma_wait()
                T.copy(xv, xf)
            for j in T.Parallel(DW):
                x[0, w * DW + j] = xf[0, w * DW + j]

            for i in list(range(L)):
                if i > 0:
                    T.copy(x, xf)
                rms_norm(xf, lambda j, i=i: op_norm[i, j], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                for part, off in ((0, 0), (1, DW), (2, DW + KW)):
                    st.run(
                        6 * i + part,
                        lambda b, rw, rs, k, off=off: store_block(b, rw, rs, k, xq, sa, acc, qkv_p.cols, qkv_p.slices, qkv, off),
                    )
                # Q, K and V are concatenated, unlike the interleaved FP16
                # projection. Each worker owns complete GQA groups.
                coeffs = (rope_cos, rope_sin, span, rope.width, pos, tmp, sq_hd, s1, HD, eps)
                for h in list(range(KH)):
                    kvh = w * KH + h
                    q0 = h * group * HD
                    for q in list(range(group)):
                        norm_rope(qkv, q0 + q * HD, lambda d, i=i: q_norm[i, d], *coeffs)
                    norm_rope(qkv, DW + h * HD, lambda d, i=i: k_norm[i, d], *coeffs)
                    for d in T.Parallel(HD):
                        kv_k[kvh, i * max_pos + pos, d] = T.Cast("float16", qkv[0, DW + h * HD + d])
                        kv_v[kvh, i * max_pos + pos, d] = T.Cast("float16", qkv[0, DW + KW + h * HD + d])
                    attend(
                        qkv, q0, kv_k, kv_v, lambda b, i=i: i * (max_pos // POS_BLOCK) + b, rows // POS_BLOCK,
                        kvh, pos, 0, att, q0, lambda q: T.float32(1), group, HD, qg, kb, vb, sc, pr, pr16,
                        o, m, mb, ls, lb, alpha, cooperative, True,
                    )  # fmt: skip
                for j in T.Parallel(DW):
                    mix[0, w * DW + j] = T.Cast("float32", att[0, j])
                T.sync_grid()
                T.copy(mix, hf)
                quantize(hf, xq, sa, amax, D)
                st.run(6 * i + 3, lambda b, rw, rs, k: residual_block(b, rw, rs, k, xq, sa, acc, out_p.cols, out_p.slices, x, w * DW))
                T.sync_grid()
                T.copy(x, xf)
                rms_norm(xf, lambda j, i=i: ffn_norm[i, j], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                st.run(6 * i + 4, lambda b, rw, rs, k: glu_block(b, rw, rs, k, xq, sa, acc, w13.cols, S, gate, ff, w * FW))
                T.sync_grid()
                T.copy(ff, ffx)
                quantize(ffx, ffq, sa, amax, F)
                st.run(6 * i + 5, lambda b, rw, rs, k: residual_block(b, rw, rs, k, ffq, sa, acc, w2.cols, w2.slices, x, w * DW))
                T.sync_grid()

            if last:
                T.copy(x, xf)
                rms_norm(xf, lambda j: final_norm[j], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                propose(st, 6 * L, w, xq, sa, logits, cand, pos, sampling, D, V, VW, cooperative)
                T.sync_grid()
                if w == 0:
                    finish_head(cand, tokens, logits, scores, t, n_forced, V, max_tokens)
            else:
                if w == 0:
                    T.copy(x, xv)
                    T.dma_copy(xv, xs)
                    T.dma_wait()

    return decode
