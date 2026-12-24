"""LFM2 decode on Hexagon: every token of a generation in one kernel call.

The kernel runs on NW worker programs that meet at ``T.sync_grid()`` between
the phases of a token. Each worker owns matching shares of every layer:

- a slice of the model dimension, whose rows of every projection that writes
  the residual it multiplies, and whose conv channels it convolves;
- its query heads and the KV heads they read, so attention needs no other
  worker;
- a slice of the FFN's hidden units, both of whose projections (w1, w3) it
  multiplies, so SwiGLU needs no other worker;
- a slice of the vocabulary, whose argmax it proposes.

A token has two phases a layer (the operator, then the FFN, each ending in
its residual add), plus the LM head: the weights of all of them stream by DMA
through one cycle of the worker's ``Stream``, the next token's first blocks
arriving while the head's last ones are multiplied. Activations pass between
workers through small DDR buffers; each worker quantizes a phase's input to
int16 itself. The KV cache and the conv state stay on the device between
calls, with the weights.

``tokens[t]`` feeds step t; from step ``n_forced - 1`` on, each step's argmax
is written to ``tokens[t + 1]`` and feeds the next.
"""

import torch

from tilelang.hexagon import language as T

from ...model.config import Config, is_lfm2
from ...weights.q4_layout import BLOCK, GROUP, HEAD_BLOCK, LFM_PROJECTIONS, scale_shape
from ..common.norm import rms_norm
from ..common.q4 import DEPTH, NW, residual_block
from ..common.sampling import add_gumbel
from ..common.stream import Phase, Projection, Stream, gemv_block, quantize

POS_BLOCK = 64  # KV positions per attention step
MAX_STOPS = 8


def _state_channel(c0, state0, b):
    """Where the conv state keeps channel c0, the first of in_proj block b."""
    return c0 if state0 is None else state0 + b // 3 * BLOCK


@T.macro
def conv_block(b, rw, rs, k, xq, sa, acc, D: int, bcx, conv_w, state, mix, ci, ch0, state0=None):
    """in_proj block b: B, C or x (b % 3) of channel block b // 3 from ch0; after
    x, the conv of those channels, its state and the gated output. A state that
    holds only some of the channels has channel ch0 at state0."""
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, GROUP, True)
    for j in T.Parallel(BLOCK):
        bcx[b % 3, j] = acc[0, j]
    if b % 3 == 2:
        c0 = ch0 + b // 3 * BLOCK
        for j in T.Parallel(BLOCK):
            bx = bcx[0, j] * bcx[2, j]
            y = (
                conv_w[ci, 0, c0 + j] * state[ci, 0, _state_channel(c0, state0, b) + j]
                + conv_w[ci, 1, c0 + j] * state[ci, 1, _state_channel(c0, state0, b) + j]
                + conv_w[ci, 2, c0 + j] * bx
            )
            state[ci, 0, _state_channel(c0, state0, b) + j] = state[ci, 1, _state_channel(c0, state0, b) + j]
            state[ci, 1, _state_channel(c0, state0, b) + j] = bx
            mix[0, c0 + j] = bcx[1, j] * y


@T.macro
def store_block(b, rw, rs, k, xq, sa, acc, D: int, dst, off):
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, GROUP, True)
    for j in T.Parallel(BLOCK):
        dst[0, off + b * BLOCK + j] = acc[0, j]


@T.macro
def glu_block(b, rw, rs, k, xq, sa, acc, D: int, ga, ff, row0):
    """w13 block b: w1 (even) or w3 (odd) of hidden block b // 2 from row0;
    after w3, silu(w1 x) * (w3 x)."""
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, GROUP, True)
    if b % 2 == 0:
        for j in T.Parallel(BLOCK):
            ga[0, j] = acc[0, j]
    else:
        r0 = row0 + b // 2 * BLOCK
        for j in T.Parallel(BLOCK):
            ff[0, r0 + j] = ga[0, j] * T.sigmoid(ga[0, j]) * acc[0, j]


@T.macro
def head_block(b, rw, rs, k, xq, sa, acc, D: int, logit, cooperative: bool):
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, D, True)
    for j in T.Parallel(HEAD_BLOCK):
        logit[0, b * HEAD_BLOCK + j] = acc[0, j]
    # A Python `and`: cooperative=False drops the checkpoint at factory time.
    if cooperative and (b + 1) % 16 == 0:
        T.sync_grid()


@T.macro
def norm_rope(v, o, weight, cos, sin, pos, t64, sq, s, eps: float):
    """The head at v[0, o : o + 64]: RMS norm by weight(d), then RoPE at pos,
    rotating its halves."""
    for i, d in T.Parallel(1, 64):
        sq[i, d] = v[0, o + d] * v[0, o + d]
    T.reduce_sum(sq, s, dim=1)
    for i, d in T.Parallel(1, 64):
        t64[i, d] = v[0, o + d] * T.rsqrt(s[0] / T.float32(64) + T.float32(eps)) * weight(d)
    for i, d in T.Parallel(1, 64):
        sign = T.if_then_else(d < 32, T.float32(-1), T.float32(1))
        v[0, o + d] = t64[i, d] * cos[pos, d % 32] + sign * t64[i, (d + 32) % 64] * sin[pos, d % 32]


@T.macro
def attend(qkv, q0, kv_k, kv_v, ai, kvh, pos, mix, out0, group: int, qg, kb, vb, sc, p, o, m, mb, l, lb, alpha, cooperative: bool = False):
    """mix[0, out0 + (g * 64 + d)] = softmax(q_g K^T / 8) V over positions
    [0, pos] of KV head kvh, for the `group` query heads at qkv[0, q0 + ...]:
    blocks of POS_BLOCK positions with an online softmax."""
    for g, d in T.Parallel(group, 64):
        qg[g, d] = qkv[0, q0 + g * 64 + d] * T.float32(0.125)
    for g in T.Parallel(group):
        m[g] = T.float32(-3.0e38)
        l[g] = T.float32(0)
    for g, d in T.Parallel(group, 64):
        o[g, d] = T.float32(0)
    for pb in T.serial(T.ceildiv(pos + 1, POS_BLOCK)):
        T.copy(kv_k[ai, kvh, pb * POS_BLOCK : (pb + 1) * POS_BLOCK, :], kb)
        T.copy(kv_v[ai, kvh, pb * POS_BLOCK : (pb + 1) * POS_BLOCK, :], vb)
        # Only the final partial block has invalid V rows. Clear the local
        # copy before PV so previous cache contents cannot enter the GEMM.
        if (pb + 1) * POS_BLOCK > pos + 1:
            for j, d in T.Parallel(POS_BLOCK, 64):
                vb[j, d] = T.if_then_else(pb * POS_BLOCK + j <= pos, vb[j, d], T.float32(0))
        T.gemm(qg, kb, sc, transpose_B=True, clear_accum=True)
        for g, j in T.Parallel(group, POS_BLOCK):
            sc[g, j] = T.if_then_else(pb * POS_BLOCK + j <= pos, sc[g, j], T.float32(-3.0e38))
        T.reduce_max(sc, mb, dim=1)
        for g in T.Parallel(group):
            alpha[g] = T.exp(m[g] - T.max(m[g], mb[g]))
            m[g] = T.max(m[g], mb[g])
        for g, j in T.Parallel(group, POS_BLOCK):
            p[g, j] = T.exp(sc[g, j] - m[g])
        T.reduce_sum(p, lb, dim=1)
        for g in T.Parallel(group):
            l[g] = l[g] * alpha[g] + lb[g]
        for g, d in T.Parallel(group, 64):
            o[g, d] = o[g, d] * alpha[g]
        T.gemm(p, vb, o, clear_accum=False)
        if cooperative:
            T.sync_grid()
    for g, d in T.Parallel(group, 64):
        mix[0, out0 + g * 64 + d] = o[g, d] / l[g]


def operator_phases(c: Config, w, layer: int, index: int, p_in: Projection, p_qkv: Projection) -> list:
    """Worker w's phases of the operator of `layer`, entry `index` of its kind's
    stack: the q, k and v blocks of its query heads and KV heads, or the B, C
    and x blocks of its conv channels."""
    D, HD, KVH = c.dim, c.head_dim, c.kv_heads
    DW, QW, KW = D // NW, c.heads // NW * HD, KVH // NW * HD
    if c.is_attention(layer):
        return [
            Phase.rows(p_qkv, index, w * QW, QW // BLOCK),
            Phase.rows(p_qkv, index, D + w * KW, KW // BLOCK),
            Phase.rows(p_qkv, index, D + KVH * HD + w * KW, KW // BLOCK),
        ]
    # B, C and x of each of the worker's channel blocks.
    return [Phase(p_in, index, 3 * DW // BLOCK, lambda b: b % 3 * D + w * DW + b // 3 * BLOCK)]


def worker_heads(c: Config, w) -> tuple:
    """Worker w's KV heads and, for each, where its query heads' outputs
    start in mix: the `heads` and `outs` of ``attention``."""
    KH, QW = c.kv_heads // NW, c.heads // NW * c.head_dim
    group = c.heads // c.kv_heads
    return [w * KH + h for h in range(KH)], [w * QW + h * group * c.head_dim for h in range(KH)]


@T.macro
def attention(
    st, phase: int, xq, sa, acc, qkv, ai: int, q_norm, k_norm, rope_cos, rope_sin, pos, t64, sq64, s1, kv_k, kv_v, heads, outs, mix,
    qg, kb, vb, sc, pr, o, m, mb, ls, lb, alpha, D: int, H: int, KVH: int, eps: float, cooperative: bool,
):  # fmt: skip
    """Attention layer ai of the stacks at position pos for one worker: its q,
    k and v blocks (phases phase to phase + 2 of st, operator_phases), the
    norm and RoPE of each head, the new keys and values of its KV heads
    `heads`, and their query heads' outputs into mix from `outs`
    (worker_heads). The worker's index reaches the macro only inside those
    lists: a macro parameter would rename the variable passed to it."""
    HD = 64
    QW, KW = H // NW * HD, KVH // NW * HD
    group = H // KVH
    for part, off in ((0, 0), (1, QW), (2, QW + KW)):
        st.run(phase + part, lambda b, rw, rs, k, off=off: store_block(b, rw, rs, k, xq, sa, acc, D, qkv, off))
    for h in list(range(H // NW)):
        norm_rope(qkv, h * HD, lambda d: q_norm[ai, d], rope_cos, rope_sin, pos, t64, sq64, s1, eps)
    for h in list(range(KVH // NW)):
        norm_rope(qkv, QW + h * HD, lambda d: k_norm[ai, d], rope_cos, rope_sin, pos, t64, sq64, s1, eps)
        for d in T.Parallel(HD):
            kv_k[ai, heads[h], pos, d] = qkv[0, QW + h * HD + d]
            kv_v[ai, heads[h], pos, d] = qkv[0, QW + KW + h * HD + d]
    for h in list(range(KVH // NW)):
        attend(
            qkv, h * group * HD, kv_k, kv_v, ai, heads[h], pos, mix, outs[h], group,
            qg, kb, vb, sc, pr, o, m, mb, ls, lb, alpha, cooperative,
        )  # fmt: skip


def make_decode(
    c: Config, shapes: dict, max_pos: int, max_tokens: int, layers: range | None = None, *, cooperative: bool = True, stream: bool = False
):
    """The Q4 decode kernel for config c and the bundle's tensor shapes.
    Cooperative checkpoints preserve VTCM across resource yields, including
    inside long attention scans and between completed LM-head block batches.
    With stream=True, pass eight int32 stop IDs (padded with -1) between
    sampling and pos0. Worker zero emits each sampled ID, including EOS.
    """
    if layers is not None:
        raise ValueError("the LFM2 Q4 decode runs all layers together")
    assert is_lfm2(c), "the tied 4-bit decode runs LFM2"
    D, F, V, HD = c.dim, c.ff, c.vocab, c.head_dim
    H, KVH = c.heads, c.kv_heads
    conv_layers = [i for i in range(c.layers) if not c.is_attention(i)]
    attn_layers = list(c.attention_layers)
    Lc, La, L = len(conv_layers), len(attn_layers), c.layers
    assert HD == 64 and D % (NW * BLOCK) == 0 and F % (NW * BLOCK) == 0 and V % (NW * HEAD_BLOCK) == 0
    assert H % NW == 0 and KVH % NW == 0 and (KVH // NW * HD) % BLOCK == 0
    DW, FW, VW = D // NW, F // NW, V // NW  # a worker's share
    QW, KW = H // NW * HD, KVH // NW * HD  # its query and key rows
    group = H // KVH
    eps = c.eps
    s_in, s_qkv, s_out, s_13, s_2, s_head = (shapes[n] for n in (*LFM_PROJECTIONS, "head"))

    @T.prim_func
    def decode(
        in_w: T.Tensor(s_in, "int4"),
        in_s: T.Tensor(scale_shape(s_in), "float16"),
        qkv_w: T.Tensor(s_qkv, "int4"),
        qkv_s: T.Tensor(scale_shape(s_qkv), "float16"),
        out_w: T.Tensor(s_out, "int4"),
        out_s: T.Tensor(scale_shape(s_out), "float16"),
        w13_w: T.Tensor(s_13, "int4"),
        w13_s: T.Tensor(scale_shape(s_13), "float16"),
        w2_w: T.Tensor(s_2, "int4"),
        w2_s: T.Tensor(scale_shape(s_2), "float16"),
        head_w: T.Tensor(s_head, "int8"),
        head_s: T.Tensor(scale_shape(s_head, HEAD_BLOCK, D), "float16"),
        embed: T.Tensor((V, D), "int8"),
        embed_s: T.Tensor((V,), "float32"),
        op_norm: T.Tensor((L, D), "float32"),
        ffn_norm: T.Tensor((L, D), "float32"),
        q_norm: T.Tensor((La, HD), "float32"),
        k_norm: T.Tensor((La, HD), "float32"),
        conv_w: T.Tensor((Lc, 3, D), "float32"),
        final_norm: T.Tensor((D,), "float32"),
        rope_cos: T.Tensor((max_pos, HD // 2), "float32"),
        rope_sin: T.Tensor((max_pos, HD // 2), "float32"),
        kv_k: T.Tensor((La, KVH, max_pos, HD), "float32"),
        kv_v: T.Tensor((La, KVH, max_pos, HD), "float32"),
        conv_state: T.Tensor((Lc, 2, D), "float32"),
        x: T.Tensor((1, D), "float32"),
        mix: T.Tensor((1, D), "float32"),
        ff: T.Tensor((1, F), "float32"),
        cand: T.Tensor((NW, 4), "float32"),
        tokens: T.Tensor((max_tokens,), "int32"),
        logits: T.Tensor((1, V), "float32"),
        scores: T.Tensor((max_tokens,), "float32"),
        sampling: T.Tensor((2,), "float32"),
        stops: T.Tensor((MAX_STOPS,), "int32"),
        pos0: T.int32,
        n: T.int32,
        n_forced: T.int32,
    ):
        with T.Kernel(NW, num_workers=NW, cooperative=cooperative) as w:
            p_in = Projection(in_w, in_s)
            p_qkv = Projection(qkv_w, qkv_s)
            p_out = Projection(out_w, out_s)
            p_13 = Projection(w13_w, w13_s)
            p_2 = Projection(w2_w, w2_s)
            p_head = Projection.head(head_w, head_s)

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
            acc_h = T.alloc_fragment((1, HEAD_BLOCK), "float32")
            ga = T.alloc_fragment((1, BLOCK), "float32")
            erow = T.alloc_fragment((1, D), "int8")
            bcx = T.alloc_shared((3, BLOCK), "float32")
            qkv = T.alloc_shared((1, QW + 2 * KW), "float32")
            t64 = T.alloc_shared((1, HD), "float32")
            sq64 = T.alloc_fragment((1, HD), "float32")
            qg = T.alloc_fragment((group, HD), "float32")
            kb = T.alloc_fragment((POS_BLOCK, HD), "float32")
            vb = T.alloc_fragment((POS_BLOCK, HD), "float32")
            sc = T.alloc_fragment((group, POS_BLOCK), "float32")
            pr = T.alloc_fragment((group, POS_BLOCK), "float32")
            o = T.alloc_fragment((group, HD), "float32")
            m = T.alloc_fragment((group,), "float32")
            mb = T.alloc_fragment((group,), "float32")
            ls = T.alloc_fragment((group,), "float32")
            lb = T.alloc_fragment((group,), "float32")
            alpha = T.alloc_fragment((group,), "float32")
            logit = T.alloc_fragment((1, VW), "float32")
            ex = T.alloc_fragment((1, VW), "float32")
            se = T.alloc_fragment((1,), "float32")
            hx = T.alloc_fragment((1, VW), "uint32")
            hy = T.alloc_fragment((1, VW), "uint32")
            idx = T.alloc_fragment((1, VW), "float32")
            best = T.alloc_fragment((1,), "float32")
            besti = T.alloc_fragment((1,), "float32")
            nxt = T.alloc_fragment((1,), "int32")
            nxt[0] = 0

            # A token's phases, worker w's blocks of each, in order: one round
            # of the stream's cycle.
            phases = []
            ci = ai = 0
            for layer in list(range(L)):
                if c.is_attention(layer):
                    phases += operator_phases(c, w, layer, ai, p_in, p_qkv)
                    ai += 1
                else:
                    phases += operator_phases(c, w, layer, ci, p_in, p_qkv)
                    ci += 1
                phases.append(Phase.rows(p_out, layer, w * DW, DW // BLOCK))
                phases.append(Phase(p_13, layer, 2 * FW // BLOCK, lambda b: b % 2 * F + w * FW + b // 2 * BLOCK))
                phases.append(Phase.rows(p_2, layer, w * DW, DW // BLOCK))
            phases.append(Phase.rows(p_head, 0, w * VW, VW // HEAD_BLOCK))
            st = Stream(phases, DEPTH)
            T.annotate_layout(st.layouts())
            st.prologue()

            for t in T.serial(n):
                pos = pos0 + t
                st.begin(t)

                # The token's embedding: every worker the whole row, its slice
                # of the residual.
                token = T.if_then_else(t < n_forced, tokens[t], nxt[0])
                T.copy(embed[token : token + 1, :], erow)
                for i, k in T.Parallel(1, D):
                    xf[i, k] = T.Cast("float32", erow[i, k]) * embed_s[token]
                for k in T.Parallel(DW):
                    x[0, w * DW + k] = xf[0, w * DW + k]

                i_ph = 0
                ci = ai = 0
                for layer in list(range(L)):
                    if layer > 0:
                        T.copy(x, xf)
                    rms_norm(xf, lambda k, layer=layer: op_norm[layer, k], hf, sq, s1, D, eps)
                    quantize(hf, xq, sa, amax, D)
                    if c.is_attention(layer):
                        attention(
                            st, i_ph, xq, sa, acc, qkv, ai, q_norm, k_norm, rope_cos, rope_sin, pos, t64, sq64, s1, kv_k, kv_v,
                            *worker_heads(c, w), mix, qg, kb, vb, sc, pr, o, m, mb, ls, lb, alpha, D, H, KVH, eps, cooperative,
                        )  # fmt: skip
                        i_ph += 3
                        ai += 1
                    else:
                        st.run(
                            i_ph,
                            lambda b, rw, rs, k, ci=ci: conv_block(b, rw, rs, k, xq, sa, acc, D, bcx, conv_w, conv_state, mix, ci, w * DW),
                        )
                        i_ph += 1
                        ci += 1
                    T.sync_grid()
                    # The operator's output projection, into the residual.
                    T.copy(mix, hf)
                    quantize(hf, xq, sa, amax, D)
                    st.run(i_ph, lambda b, rw, rs, k: residual_block(b, rw, rs, k, xq, sa, acc, D, 1, x, w * DW))
                    i_ph += 1
                    T.sync_grid()
                    # The FFN.
                    T.copy(x, xf)
                    rms_norm(xf, lambda k, layer=layer: ffn_norm[layer, k], hf, sq, s1, D, eps)
                    quantize(hf, xq, sa, amax, D)
                    st.run(i_ph, lambda b, rw, rs, k: glu_block(b, rw, rs, k, xq, sa, acc, D, ga, ff, w * FW))
                    i_ph += 1
                    T.sync_grid()
                    T.copy(ff, ffx)
                    quantize(ffx, ffq, sa, amax, F)
                    S2 = F // p_2.cols
                    st.run(i_ph, lambda b, rw, rs, k, S2=S2: residual_block(b, rw, rs, k, ffq, sa, acc, p_2.cols, S2, x, w * DW))
                    i_ph += 1
                    T.sync_grid()

                # The LM head: the worker's logits, their max and sum of
                # exponentials (for the scores), and its proposal.
                T.copy(x, xf)
                rms_norm(xf, lambda k: final_norm[k], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                st.run(i_ph, lambda b, rw, rs, k: head_block(b, rw, rs, k, xq, sa, acc_h, D, logit, cooperative))
                for j in T.Parallel(VW):
                    logits[0, w * VW + j] = logit[0, j]
                T.reduce_max(logit, best, dim=1)
                for i, j in T.Parallel(1, VW):
                    ex[i, j] = T.exp(logit[i, j] - best[0])
                T.reduce_sum(ex, se, dim=1)
                cand[w, 2] = best[0]
                cand[w, 3] = se[0]
                # At temperature 1 / sampling[0], a sample is the argmax of
                # the logits over the temperature plus Gumbel noise, which
                # sampling[1] seeds; at 0, the argmax of the logits.
                if sampling[0] > T.float32(0):
                    add_gumbel(logit, sampling[0], T.Cast("int32", sampling[1]), pos, w * VW, hx, hy)
                    T.reduce_max(logit, best, dim=1)
                # Streaming moves this checkpoint past the stop decision.
                if cooperative and not stream:
                    T.sync_grid()
                for i, j in T.Parallel(1, VW):
                    idx[i, j] = T.if_then_else(logit[i, j] == best[0], T.Cast("float32", j), T.float32(3.0e38))
                T.reduce_min(idx, besti, dim=1)
                cand[w, 0] = best[0]
                cand[w, 1] = besti[0] + T.Cast("float32", w * VW)
                T.sync_grid()
                # Every worker takes the first of the largest proposals.
                best[0] = cand[0, 0]
                besti[0] = cand[0, 1]
                for v in list(range(1, NW)):
                    better = cand[v, 0] > best[0]
                    besti[0] = T.if_then_else(better, cand[v, 1], besti[0])
                    best[0] = T.if_then_else(better, cand[v, 0], best[0])
                nxt[0] = T.Cast("int32", besti[0])
                if w == 0 and t + 1 >= n_forced and t + 1 < max_tokens:
                    tokens[t + 1] = nxt[0]
                    if stream:
                        T.evaluate(T.call_extern("int32", "tl_sched_emit", 0, nxt[0]))
                        # Only forced scores need the unperturbed maximum.
                        # Reuse its shared slot for this sampled step's decision.
                        cand[0, 2] = T.Cast("float32", T.call_extern("int32", "tl_sched_cancelled"))
                        for i in list(range(MAX_STOPS)):
                            if nxt[0] == stops[i]:
                                cand[0, 2] = T.float32(1)
                # The log-probability of a forced next token.
                if w == 0 and t + 1 < n_forced:
                    top = cand[0, 2]
                    for v in list(range(1, NW)):
                        top = T.max(top, cand[v, 2])
                    total = cand[0, 3] * T.exp(cand[0, 2] - top)
                    for v in list(range(1, NW)):
                        total = total + cand[v, 3] * T.exp(cand[v, 2] - top)
                    scores[t] = logits[0, tokens[t + 1]] - top - T.log(total)
                if stream:
                    T.sync_grid()
                    if t + 1 >= n_forced and t + 1 < max_tokens and cand[0, 2] != T.float32(0):
                        break
            if stream:
                # The head has already submitted the next round's DEPTH
                # blocks. Drain each worker's queue on both exits.
                T.dma_wait(0)

    if stream:
        return decode
    # Erase the unused table from the ordinary decode ABI.
    params = list(decode.params)
    table = params.pop(-4)
    buffers = {k: v for k, v in decode.buffer_map.items() if not k.same_as(table)}
    return type(decode)(params, decode.body, decode.ret_type, buffers, decode.attrs)


def rope_tables(c: Config, max_pos: int) -> tuple:
    """cos and sin [max_pos, head_dim / 2] of RoPE's angles, as model.reference.rope computes them."""
    d = c.head_dim
    ((theta, fraction),) = c.rope.values()
    assert fraction == 1.0
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    angles = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv[None, :]
    return angles.cos().float().contiguous(), angles.sin().float().contiguous()
