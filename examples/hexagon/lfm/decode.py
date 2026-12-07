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

import math
import os
import sys
from types import SimpleNamespace

import torch

from tilelang.hexagon import language as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bundle  # noqa: E402
from model import Config, is_lfm2  # noqa: E402
from prefill import make_prefill  # noqa: E402
from stream import Phase, Projection, Stream, gemv_block, quantize  # noqa: E402

NW = 4  # workers
DEPTH = 3  # blocks in flight per worker
BLOCK = 128  # rows per block of a 4-bit projection
HEAD_BLOCK = 64  # rows per block of the 8-bit head
POS_BLOCK = 64  # KV positions per attention step


@T.macro
def rms_norm(src, weight, dst, sq, s, K: int, eps: float):
    """dst = src * rsqrt(mean(src^2) + eps) * weight(k), rows [1, K]."""
    for i, k in T.Parallel(1, K):
        sq[i, k] = src[i, k] * src[i, k]
    T.reduce_sum(sq, s, dim=1)
    for i, k in T.Parallel(1, K):
        dst[i, k] = src[i, k] * T.rsqrt(s[0] / T.float32(K) + T.float32(eps)) * weight(k)


@T.macro
def conv_block(b, rw, rs, k, xq, sa, acc, D: int, bcx, conv_w, state, mix, ci, ch0):
    """in_proj block b: B, C or x (b % 3) of channel block b // 3 from ch0; after
    x, the conv of those channels, its state and the gated output."""
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, 64, True)
    for j in T.Parallel(BLOCK):
        bcx[b % 3, j] = acc[0, j]
    if b % 3 == 2:
        c0 = ch0 + b // 3 * BLOCK
        for j in T.Parallel(BLOCK):
            bx = bcx[0, j] * bcx[2, j]
            y = conv_w[ci, 0, c0 + j] * state[ci, 0, c0 + j] + conv_w[ci, 1, c0 + j] * state[ci, 1, c0 + j] + conv_w[ci, 2, c0 + j] * bx
            state[ci, 0, c0 + j] = state[ci, 1, c0 + j]
            state[ci, 1, c0 + j] = bx
            mix[0, c0 + j] = bcx[1, j] * y


@T.macro
def store_block(b, rw, rs, k, xq, sa, acc, D: int, dst, off):
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, 64, True)
    for j in T.Parallel(BLOCK):
        dst[0, off + b * BLOCK + j] = acc[0, j]


@T.macro
def residual_block(b, rw, rs, k, xq, sa, acc, cols: int, slices: int, x, row0):
    """Block b: rows row0 + (b // slices) * BLOCK, slice b % slices of the input;
    after the last slice, the rows' sums are added to the residual x."""
    gemv_block(xq, sa, rw, rs, k, acc, (b % slices) * cols, cols, 64, b % slices == 0)
    if b % slices == slices - 1:
        r0 = row0 + b // slices * BLOCK
        for j in T.Parallel(BLOCK):
            x[0, r0 + j] = x[0, r0 + j] + acc[0, j]


@T.macro
def glu_block(b, rw, rs, k, xq, sa, acc, D: int, ga, ff, row0):
    """w13 block b: w1 (even) or w3 (odd) of hidden block b // 2 from row0;
    after w3, silu(w1 x) * (w3 x)."""
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, 64, True)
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


# The round keys of the sampling noise's hash: the digits of pi.
NOISE_KEYS = (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0, 0x082EFA98, 0xEC4E6C89)


@T.macro
def add_gumbel(logit, scale, seed, pos, first, hx, hy):
    """logit = logit * scale + Gumbel noise -log(-log(u)) for vocabulary entries
    first + j at position pos: u is uniform in (0, 1), from a hash of (seed,
    pos, index) in rounds of add, rotate and xor (Speck's round function).
    hexagon-clang 19 miscompiles a vector product shifted right, so the hash
    multiplies nothing; its state hx, hy goes through memory between rounds,
    as an expression of them all would double with each round."""
    # Keep the low 16 seed bits in the position word. Key the first round
    # with the upper eight, preserving every existing low-seed stream.
    seed_word = T.Cast("uint32", seed)
    for i, j in T.Parallel(1, logit.shape[1]):
        hx[i, j] = T.Cast("uint32", first + j)
        hy[i, j] = T.Cast("uint32", pos) ^ (seed_word << T.uint32(16))
    for r in list(range(len(NOISE_KEYS))):
        key = T.uint32(NOISE_KEYS[r]) ^ (seed_word >> T.uint32(16)) if r == 0 else T.uint32(NOISE_KEYS[r])
        for i, j in T.Parallel(1, logit.shape[1]):
            hx[i, j] = (((hx[i, j] >> T.uint32(8)) | (hx[i, j] << T.uint32(24))) + hy[i, j]) ^ key
        for i, j in T.Parallel(1, logit.shape[1]):
            hy[i, j] = ((hy[i, j] << T.uint32(3)) | (hy[i, j] >> T.uint32(29))) ^ hx[i, j]
    for i, j in T.Parallel(1, logit.shape[1]):
        # 24 bits, through int32: an unsigned conversion to float is not safe
        # on HVX (hexagon-clang 19 selects IEEE instructions v79 does not run).
        u = (T.Cast("float32", T.Cast("int32", hy[i, j] >> T.uint32(8))) + T.float32(0.5)) * T.float32(1.0 / (1 << 24))
        # The last bin midpoint rounds to 1 in fp32. Keep both logs finite.
        u = T.min(u, T.float32(1.0 - 2.0**-24))
        logit[i, j] = logit[i, j] * scale + -T.log(-T.log(u))


def make_decode(c: Config, shapes: dict, max_pos: int, max_tokens: int, *, cooperative: bool = True):
    """The decode kernel for config c and the bundle's tensor `shapes`.

    Cooperative checkpoints preserve VTCM across resource yields, including
    inside long attention scans and between completed LM-head block batches.
    """
    assert is_lfm2(c), "the 4-bit kernels run LFM2"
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
    s_in, s_qkv, s_out, s_13, s_2, s_head = (shapes[n] for n in ("conv.in_proj", "attn.qkv", "out_proj", "ffn.w13", "ffn.w2", "head"))

    def scale_shape(w, block, group_):
        L_, S_, N_, C_ = w
        return (L_, S_, N_ // block, C_ // group_, block)

    @T.prim_func
    def decode(
        in_w: T.Tensor(s_in, "int4"),
        in_s: T.Tensor(scale_shape(s_in, BLOCK, 64), "float16"),
        qkv_w: T.Tensor(s_qkv, "int4"),
        qkv_s: T.Tensor(scale_shape(s_qkv, BLOCK, 64), "float16"),
        out_w: T.Tensor(s_out, "int4"),
        out_s: T.Tensor(scale_shape(s_out, BLOCK, 64), "float16"),
        w13_w: T.Tensor(s_13, "int4"),
        w13_s: T.Tensor(scale_shape(s_13, BLOCK, 64), "float16"),
        w2_w: T.Tensor(s_2, "int4"),
        w2_s: T.Tensor(scale_shape(s_2, BLOCK, 64), "float16"),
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
        pos0: T.int32,
        n: T.int32,
        n_forced: T.int32,
    ):
        with T.Kernel(NW, num_workers=NW, cooperative=cooperative) as w:
            p_in = Projection(in_w, in_s, 64, BLOCK)
            p_qkv = Projection(qkv_w, qkv_s, 64, BLOCK)
            p_out = Projection(out_w, out_s, 64, BLOCK)
            p_13 = Projection(w13_w, w13_s, 64, BLOCK)
            p_2 = Projection(w2_w, w2_s, 64, BLOCK)
            p_head = Projection(head_w, head_s, D, HEAD_BLOCK, bits=8)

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
                    phases += [
                        Phase.rows(p_qkv, ai, w * QW, QW // BLOCK),
                        Phase.rows(p_qkv, ai, D + w * KW, KW // BLOCK),
                        Phase.rows(p_qkv, ai, D + KVH * HD + w * KW, KW // BLOCK),
                    ]
                    ai += 1
                else:
                    # B, C and x of each of the worker's channel blocks.
                    phases.append(Phase(p_in, ci, 3 * DW // BLOCK, lambda b: b % 3 * D + w * DW + b // 3 * BLOCK))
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
                        for part, off in ((0, 0), (1, QW), (2, QW + KW)):
                            st.run(i_ph + part, lambda b, rw, rs, k, off=off: store_block(b, rw, rs, k, xq, sa, acc, D, qkv, off))
                        i_ph += 3
                        for h in list(range(H // NW)):
                            norm_rope(qkv, h * HD, lambda d, ai=ai: q_norm[ai, d], rope_cos, rope_sin, pos, t64, sq64, s1, eps)
                        for h in list(range(KVH // NW)):
                            norm_rope(qkv, QW + h * HD, lambda d, ai=ai: k_norm[ai, d], rope_cos, rope_sin, pos, t64, sq64, s1, eps)
                            for d in T.Parallel(HD):
                                kv_k[ai, w * (KVH // NW) + h, pos, d] = qkv[0, QW + h * HD + d]
                                kv_v[ai, w * (KVH // NW) + h, pos, d] = qkv[0, QW + KW + h * HD + d]
                        for h in list(range(KVH // NW)):
                            attend(
                                qkv,
                                h * group * HD,
                                kv_k,
                                kv_v,
                                ai,
                                w * (KVH // NW) + h,
                                pos,
                                mix,
                                w * QW + h * group * HD,
                                group,
                                qg,
                                kb,
                                vb,
                                sc,
                                pr,
                                o,
                                m,
                                mb,
                                ls,
                                lb,
                                alpha,
                                cooperative,
                            )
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
                if cooperative:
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
                # The log-probability of a forced next token.
                if w == 0 and t + 1 < n_forced:
                    top = cand[0, 2]
                    for v in list(range(1, NW)):
                        top = T.max(top, cand[v, 2])
                    total = cand[0, 3] * T.exp(cand[0, 2] - top)
                    for v in list(range(1, NW)):
                        total = total + cand[v, 3] * T.exp(cand[v, 2] - top)
                    scores[t] = logits[0, tokens[t + 1]] - top - T.log(total)

    return decode


# The kernels' parameters from the bundle, in order.
PREFILL_ARGS = (
    "conv.in_proj", "conv.in_proj.scale", "attn.qkv", "attn.qkv.scale", "out_proj", "out_proj.scale",
    "ffn.w13", "ffn.w13.scale", "ffn.w2", "ffn.w2.scale", "embed", "embed.scale",
    "op_norm", "ffn_norm", "q_norm", "k_norm", "conv",
)  # fmt: skip
BUNDLE_ARGS = (
    "conv.in_proj", "conv.in_proj.scale", "attn.qkv", "attn.qkv.scale", "out_proj", "out_proj.scale",
    "ffn.w13", "ffn.w13.scale", "ffn.w2", "ffn.w2.scale", "head", "head.scale", "embed", "embed.scale",
    "op_norm", "ffn_norm", "q_norm", "k_norm", "conv", "final_norm",
)  # fmt: skip


def rope_tables(c: Config, max_pos: int) -> tuple:
    """cos and sin [max_pos, head_dim / 2] of RoPE's angles, as model.rope computes them."""
    d = c.head_dim
    ((theta, fraction),) = c.rope.values()
    assert fraction == 1.0
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    angles = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv[None, :]
    return angles.cos().float().contiguous(), angles.sin().float().contiguous()


def select_w8a8(header: dict, prefill_rows, w8a8: bool | None) -> bool:
    """Whether a Decoder of this bundle runs the token-batch W8A8 prefill
    (prefill_int8.py). By default (`w8a8` None) it does whenever it can: on a
    4-bit bundle whose projections are signed Q4 in groups of 64
    (w8a8.validate_q4), with a prefill (`prefill_rows` not None). Otherwise
    the 4-bit or the fp16 bundle's own prefill runs. `w8a8` True requires the
    W8A8 prefill, False opts out of it."""
    from w8a8 import validate_q4

    if w8a8 is False:
        return False
    if not header["quant"]:
        reason = "the fp16 bundle has no Q4 projections"
    elif prefill_rows is None:
        reason = "prefill_rows=None runs prompts through the decode"
    else:
        try:
            validate_q4(header)
            reason = None
        except ValueError as error:
            reason = str(error)
    if reason is not None:
        if w8a8:
            raise ValueError(f"the W8A8 prefill is unavailable: {reason}")
        return False
    if prefill_rows != "auto" and (prefill_rows <= 0 or prefill_rows % 128):
        raise ValueError(
            f"the W8A8 prefill takes chunks of a positive multiple of 128 rows, not prefill_rows={prefill_rows}; "
            "pass w8a8=False for the 4-bit prefill"
        )
    return True


def prefill_worker_count(requested: int | None, capacity: int) -> int:
    """The W8A8 prefill's workers: `requested`, or the DSP's `capacity`
    (Session.worker_capacity) when None. The kernel takes any count from 1,
    but its cooperative grid needs all of them at once, and a DSP runs at
    most `capacity` (6 on the v79 phone, 4 on the v73 board): more fail with
    TL_ERR_GRID."""
    if requested is None:
        return capacity
    if not 1 <= requested <= capacity:
        raise ValueError(f"the W8A8 prefill runs 1 to {capacity} workers on this DSP (its worker capacity), not {requested}")
    return requested


def add_prefill_arguments(parser) -> None:
    """The command line's choice of the 4-bit bundle's prefill, as the
    Decoder's `w8a8` and `prefill_workers` (prefill_options)."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--no-w8a8",
        dest="w8a8",
        action="store_const",
        const=False,
        default=None,
        help="opt out of the token-batch W8A8 prefill, the default on a group-64 Q4 bundle, for the 4-bit prefill",
    )
    group.add_argument(
        "--w8a8", dest="w8a8", action="store_const", const=True, help="require the W8A8 prefill (an error if the bundle cannot)"
    )
    parser.add_argument("--workers", type=int, default=None, help="W8A8 prefill workers (default: the DSP's worker capacity)")


def prefill_options(args) -> dict:
    return {"w8a8": args.w8a8, "prefill_workers": args.workers}


class Decoder:
    """A model on the device, in one session: its decode and prefill kernels,
    with the bundle, the KV cache and the conv state resident across calls.
    The 4-bit bundle (quantize.py) runs LFM2's kernels here; the fp16 one
    (convert.py), LFM2's or LFM3's, those of decode_fp16.py and
    prefill_fp16.py.

    The bundle is read from `device_path` on the phone when given (push it there
    once), and the host needs only its header at `bundle_path`; else it is
    written from the host. `prefill_rows` is the prefill's chunk ("auto": 512
    or 1024 rows for W8A8 depending on request length and target VTCM
    capacity, 128 for the 4-bit prefill, 256 for fp16; None: prompts run
    through the decode, a token a step). Generation uses as many calls as needed to
    fit each call in the `max_tokens` scratch slots and the full request in
    the `max_pos` context positions.

    The fp16 bundle runs on `processes` DSP processes ("auto": the fewest its
    weights and its cache of max_pos positions fit), each a stage of the
    layers (decode_fp16.plan_stages) with its slices of the weights and its
    own KV cache and conv state, and each step goes through the stages in
    turn (Session.pipeline).

    A 4-bit bundle of group-64 Q4 projections prefills with the token-batch
    W8A8 kernel (prefill_int8.py) unless `w8a8` is False (select_w8a8); True
    requires it. Its `prefill_workers` default to the DSP's worker capacity
    (prefill_worker_count); `profile_prefill` records its phases' cycles."""

    w8a8 = False

    def __init__(
        self,
        bundle_path: str,
        device_path: str | None = None,
        max_pos: int = 4096,
        max_tokens: int = 4096,
        prefill_rows: int | str | None = "auto",
        processes: int | str = "auto",
        *,
        w8a8: bool | None = None,
        prefill_workers: int | None = None,
        profile_prefill: bool = False,
    ):
        header = bundle.read_header(bundle_path)
        c = Config.from_dict(header["config"])
        self.c, self.header, self.max_pos, self.max_tokens = c, header, max_pos, max_tokens
        # The fp16 bundle has no quantized tensors.
        self.fp16 = fp16 = not header["quant"]
        self.w8a8 = w8a8 = select_w8a8(header, prefill_rows, w8a8)
        if prefill_workers is not None and not w8a8:
            raise ValueError("prefill_workers sets the W8A8 prefill's workers, but this decoder runs another prefill")
        if profile_prefill and not w8a8:
            raise ValueError("phase profiling requires W8A8 prefill")
        self.prefill_workers, self.profile_prefill = prefill_workers, profile_prefill
        self.adaptive_prefill = w8a8 and prefill_rows == "auto" and min(max_tokens, max_pos) >= 1024
        self.prefill_rows = (512 if w8a8 else 256 if fp16 else 128) if prefill_rows == "auto" else prefill_rows
        assert max_pos % POS_BLOCK == 0
        if fp16:
            self._open_fp16(bundle_path, device_path, processes)
        else:
            self._open_4bit(bundle_path, device_path)
        self._chat_backup = None
        self.reset()

    def _open_4bit(self, bundle_path: str, device_path: str | None) -> None:
        """The 4-bit bundle's session, on one DSP process: LFM2's decode and
        prefill kernels, and their buffers."""
        from tilelang.backend.target import determine_target
        from tilelang.hexagon.runtime.session import Session

        target = determine_target("hexagon", return_object=True)

        c, header, max_pos, max_tokens = self.c, self.header, self.max_pos, self.max_tokens
        shapes = {k: tuple(v["shape"]) for k, v in header["tensors"].items()}
        kernels = [(make_decode(c, shapes, max_pos, max_tokens), [])]
        if self.w8a8:
            from tvm.error import InternalError
            from prefill_int8 import PROFILE_WORDS, make_prefill as make_int8_prefill, profile_batches
            from tilelang.hexagon.runtime.session import device_worker_capacity

            # The grid's size is the kernel's: ask the DSP before compiling it.
            self.prefill_workers = prefill_worker_count(self.prefill_workers, device_worker_capacity(target))
            adaptive = self.adaptive_prefill and int(target.attrs.get("vtcm-capacity", 0)) > 0
            for tb in (1024, 512) if adaptive else (self.prefill_rows,):
                self.adaptive_prefill = adaptive and tb == 1024
                kernel = make_int8_prefill(
                    c,
                    shapes,
                    tb,
                    max_pos,
                    max_tokens,
                    workers=self.prefill_workers,
                    profile=self.profile_prefill,
                    adaptive=self.adaptive_prefill,
                )
                try:
                    self.session = Session([*kernels, (kernel, [])], target=target)
                except InternalError as error:
                    # Only the compiler's static capacity check can select the
                    # smaller automatic schedule. Surface every other failure.
                    if self.adaptive_prefill and any(
                        msg in str(error)
                        for msg in ("simultaneous VTCM arenas", "bytes of VTCM, more than the target's", "A worker's VTCM arena takes")
                    ):
                        continue
                    raise
                self.prefill_rows = tb
                break
        else:
            if self.prefill_rows:
                kernel = make_prefill(
                    c, shapes, self.prefill_rows, max_pos, max_tokens, bundle.has_normal_scales(bundle_path, header), target=target
                )
                kernels.append((kernel, []))
            self.session = Session(kernels, target=target)
        self.weights = bundle.load(self.session, bundle_path, device_path)
        La, Lc = len(c.attention_layers), c.layers - len(c.attention_layers)
        D, F, HD = c.dim, c.ff, c.head_dim

        def resident(data=None, nbytes=None):
            # Session buffers start zeroed.
            buf = self.session.buffer(nbytes if data is None else data.numel() * data.element_size())
            if data is not None:
                buf.write(data)
            return buf

        # A step writes its position of the KV cache before it attends, and the
        # positions past it are masked: zeros, never NaNs, before the first.
        self.args = [self.weights[n] for n in BUNDLE_ARGS]
        self.prefill_args = [self.weights[n] for n in PREFILL_ARGS]
        cos, sin = rope_tables(c, max_pos)
        kv = La * c.kv_heads * max_pos * HD * 4
        self.conv_state = resident(nbytes=Lc * 2 * D * 4)
        sizes = (D * 4, D * 4, F * 4, NW * 4 * 4)
        self.rope = [resident(cos), resident(sin)]
        self.kv_k, self.kv_v = resident(nbytes=kv), resident(nbytes=kv)
        self.scratch = [resident(nbytes=n) for n in sizes]
        self.tokens = resident(nbytes=max_tokens * 4)
        # The prefill's table of layers: whether each is attention, and its
        # index among the layers of its kind.
        attn = [int(c.is_attention(i)) for i in range(c.layers)]
        kinds = [[a, sum(attn[:i]) if a else i - sum(attn[:i])] for i, a in enumerate(attn)]
        self.kinds = resident(torch.tensor(kinds, dtype=torch.int32))
        self.batch_scratch = []
        if self.w8a8:
            tb = self.prefill_rows
            self.batch_x = resident(nbytes=tb * D * 4)
            self.profile_shape = (profile_batches(max_tokens, tb, self.adaptive_prefill), c.layers, self.prefill_workers, PROFILE_WORDS)
            self.phase_times = resident(nbytes=8 * (math.prod(self.profile_shape) if self.profile_prefill else 1))
            self.batch_scratch = [
                self.batch_x,
                resident(nbytes=tb * max(D, F) * 2),
                resident(nbytes=tb * c.heads * HD * 2),
                self.phase_times,
            ]
        self.logits = resident(nbytes=c.vocab * 4)
        self.scores = resident(nbytes=max_tokens * 4)
        self.sampling = resident(nbytes=2 * 4)

    def _open_fp16(self, bundle_path: str, device_path: str | None, processes) -> None:
        """The fp16 bundle's session: a stage of the layers on each DSP
        process, with its decode and prefill kernels and its buffers."""
        import decode_fp16
        import prefill_fp16
        from tilelang.backend.target import determine_target
        from tilelang.hexagon.runtime.session import Session

        target = determine_target("hexagon", return_object=True)

        c, header, max_pos, R = self.c, self.header, self.max_pos, self.prefill_rows
        D, F, HD = c.dim, c.ff, c.head_dim
        rope_layout = decode_fp16.RopeLayout(c)
        ranges = decode_fp16.plan_stages(c, header, max_pos, processes)
        P = len(ranges)
        row_major = self.row_major_embedding = decode_fp16.row_major_embedding(c, header, max_pos, ranges)
        kernels = [(decode_fp16.make_decode(c, max_pos, self.max_tokens, r, row_major_embedding=row_major), []) for r in ranges]
        if R:
            kernels += [
                (prefill_fp16.make_prefill(c, R, max_pos, self.max_tokens, r, target=target, row_major_embedding=row_major), [])
                for r in ranges
            ]
        if row_major:
            kernels.append((decode_fp16.make_embedding(c), []))
        self.session = Session(kernels, target=target, processes=P)

        # The buffers, asked for by name and then allocated the largest first,
        # as bundle.load allocates the tensors: a process's 4 GB of addresses
        # fragment under large buffers (Session.buffer). Each starts zeroed,
        # then takes its bytes, if any.
        asked = {}

        def ask(key, nbytes: int, processes=None, fill=None):
            asked[key] = (nbytes, processes, fill)

        def data(key, t: torch.Tensor, processes=None):
            ask(key, t.numel() * t.element_size(), processes, lambda buf: buf.write(t))

        def tensor(key, name: str, processes=None, start: int = 0, count: int | None = None):
            # A tensor of the bundle, or slices of its first axis; for none, a
            # placeholder of one (decode_fp16.make_decode).
            nbytes = bundle.part_nbytes(header, name, count)
            fill = lambda buf: bundle.load_part(buf, bundle_path, header, name, start, count, device_path)  # noqa: E731
            ask(key, nbytes or bundle.part_nbytes(header, name, 1), processes, fill if nbytes else None)

        # Every process maps what the stages share: the tokens, the head's
        # outputs, the residual one stage hands the next (the decode's and a
        # prefill chunk's), and the final norm. The last stage maps the head,
        # and the first the embedding: row-major (decode_fp16.make_embedding)
        # or the head's tiles (decode_fp16.row_major_embedding). Each stage
        # that attends maps the RoPE tables.
        last = P - 1
        heads = [last] if row_major else sorted({0, last})
        attends = [p for p, layers in enumerate(ranges) if any(c.is_attention(i) for i in layers)]
        for key, nbytes in (
            ("tokens", self.max_tokens * 4),
            ("logits", c.vocab * 4),
            ("scores", self.max_tokens * 4),
            ("sampling", 2 * 4),
            ("xs", D * 4),
        ):
            ask(key, nbytes)
        if R:
            ask("x", R * D * 4)
        tensor("final_norm", "final_norm")
        tensor("head", "head", heads)
        if row_major:
            ask("embed", decode_fp16.embedding_nbytes(c), [0])
        for key, t in zip(("cos", "sin"), decode_fp16.rope_tables(c, max_pos)):
            data(key, t, attends)
        for p, layers in enumerate(ranges):
            # The stage's slices of the tensors stacked over layers, its KV
            # cache [kv heads, rows, head dim] for keys and values each (a
            # run of rows an attention layer, a sliding window's a ring:
            # decode_fp16.kv_plan), its conv state, and its scratch: the
            # workers' slices of a branch's input and output, of the FFN's
            # hidden units, their sums of squares, and the head's proposals;
            # the prefill's table of the layers and a chunk's queries.
            for name, kind in decode_fp16.STACKS.items():
                if name in header["tensors"]:
                    tensor((p, name), name, [p], *decode_fp16.stack_range(c, kind, layers))
            if p not in heads:
                ask((p, "head"), decode_fp16.TILE * 2 * decode_fp16.TILE * 2, [p])
            if p != 0:
                ask((p, "embed"), decode_fp16.TILE * 2, [p])
            if p not in attends:
                for key in ("cos", "sin"):
                    ask((p, key), rope_layout.nbytes(decode_fp16.EMPTY_ROWS), [p])
            rows = decode_fp16.kv_plan(c, max_pos, layers)[2] if p in attends else decode_fp16.EMPTY_ROWS
            for key in ("kv_k", "kv_v"):
                ask((p, key), c.kv_heads * rows * HD * 2, [p])
            convs = max(decode_fp16.stack_range(c, "conv", layers)[1], 1)
            ask((p, "conv_state"), convs * (c.conv_taps - 1) * D * 4, [p])
            for i, nbytes in enumerate((D * 2, D * 4, F * 2, decode_fp16.NW * 4, decode_fp16.NW * 4 * 4)):
                ask((p, "scratch", i), nbytes, [p])
            if R:
                data((p, "kinds"), torch.tensor(prefill_fp16.kinds_table(c, max_pos, layers), dtype=torch.int32), [p])
                ask((p, "qs"), c.heads * R * HD * 2, [p])
        bufs = {}
        for key in sorted(asked, key=lambda k: -asked[k][0]):
            nbytes, procs, fill = asked[key]
            bufs[key] = self.session.buffer(nbytes, procs)
            if fill is not None:
                fill(bufs[key])

        if row_major:
            self._write_embedding(bufs["embed"], bufs["head"] if 0 in heads else None, bundle_path, device_path)
        self.embedding = bufs["embed"] if row_major else bufs["head"]

        self.tokens, self.logits, self.scores, self.sampling = (bufs[k] for k in ("tokens", "logits", "scores", "sampling"))
        shared = [self.tokens, self.logits, self.scores, self.sampling, bufs["xs"]]
        self.stages = []
        for p, layers in enumerate(ranges):
            w = {name: bufs[p, name] for name in decode_fp16.STACKS if name in header["tensors"]}
            w["final_norm"] = bufs["final_norm"]
            w["head"] = bufs["head"] if p in heads else bufs[p, "head"]
            w["embed"] = (bufs["embed"] if row_major else bufs["head"]) if p == 0 else bufs[p, "embed"]
            tables = [bufs[k] if p in attends else bufs[p, k] for k in ("cos", "sin")]
            kv = [bufs[p, "kv_k"], bufs[p, "kv_v"]]
            stage = SimpleNamespace(layers=layers, kv=kv, conv_state=bufs[p, "conv_state"])
            scratch = [bufs[p, "scratch", i] for i in range(5)]
            stage.decode = [*decode_fp16.bundle_args(c, w), *tables, *kv, stage.conv_state, *scratch, *shared]
            if R:
                stage.prefill = [
                    *prefill_fp16.prefill_args(c, w),
                    *tables,
                    *kv,
                    stage.conv_state,
                    bufs[p, "kinds"],
                    bufs["x"],
                    bufs[p, "qs"],
                    self.tokens,
                ]
            self.stages.append(stage)

    def _write_embedding(self, embed, head, bundle_path: str, device_path: str | None) -> None:
        """The row-major embedding into `embed`, on process 0, from the head
        (decode_fp16.make_embedding): a call a part of the head's blocks, read
        from `head` when process 0 maps it, else from the bundle into a
        buffer of a part."""
        import decode_fp16

        c = self.c
        blocks = decode_fp16.embedding_blocks(c)
        nbytes = blocks * decode_fp16.TILE * c.dim * 2
        kernel = self.session.kernels[-1]
        part = self.session.buffer(nbytes, [0]) if head is None else None
        for first in range(0, c.vocab // decode_fp16.TILE, blocks):
            start = first * decode_fp16.TILE * c.dim * 2
            if head is None:
                bundle.load_bytes(part, bundle_path, self.header, "head", start, nbytes, device_path)
            kernel(part if head is None else head.at(start, nbytes), embed, first, process=0)
        if part is not None:
            part.free()

    # A call to the agent may take Session's CALL_TIMEOUT (600 s), so a long
    # prompt's chunks, or a long generation's steps, go in several calls of at
    # most this many steps: at 256K positions, 128 chunks take about 150 s.
    CALL_STEPS = 128

    def _pipeline(self, first: int, args: list, steps: int) -> None:
        """`steps` steps through the fp16 stages, stage p's kernel first + p
        on its arguments args[p] and the step's index, in calls of at most
        CALL_STEPS steps; their time on the DSP into self.seconds."""
        STEP = self.session.STEP
        self.seconds = 0.0
        for s0 in range(0, steps, self.CALL_STEPS):
            stages = [(self.session.kernels[first + p], p, [*a, STEP + s0]) for p, a in enumerate(args)]
            self.session.pipeline(stages, min(self.CALL_STEPS, steps - s0))
            self.seconds += self.session.last_run_seconds()

    def _fp16_decode_steps(self, pos0: int, n: int, n_forced: int) -> None:
        self._pipeline(0, [[*st.decode, pos0, n_forced] for st in self.stages], n)

    def last_run_seconds(self) -> float:
        """How long the last run or prefill took on the DSP: its FastRPC
        calls, each timed by the agent on the device, without the host's
        round trips."""
        return self.seconds

    def kv_positions(self, n: int) -> list:
        """For tests: each attention layer's keys and values, in order, at the
        positions of [0, n) its cache holds (decode_fp16.kv_positions)."""
        import decode_fp16

        out = []
        for st in self.stages:
            if any(self.c.is_attention(i) for i in st.layers):
                k, v = (buf.read() for buf in st.kv)
                out += decode_fp16.kv_positions(self.c, self.max_pos, k, v, n, st.layers)
        return out

    def conv_states(self) -> torch.Tensor:
        """For tests: the conv layers' states [layers, taps - 1, dim], in order."""
        import decode_fp16

        parts = []
        for st in self.stages:
            count = decode_fp16.stack_range(self.c, "conv", st.layers)[1]
            state = torch.frombuffer(bytearray(st.conv_state.read()), dtype=torch.float32)
            parts.append(state.view(-1, self.c.conv_taps - 1, self.c.dim)[:count])
        return torch.cat(parts)

    def _conv_buffers(self):
        return [st.conv_state for st in self.stages] if self.fp16 else [self.conv_state]

    def _copy_chat_conv(self, *, restore: bool) -> None:
        from tilelang.hexagon.runtime.session import Copy

        states = self._conv_buffers()
        if self._chat_backup is None:
            # The agent copies all stages' convolution states in one request.
            # Only the backup needs an extra mapping, on one process.
            self._chat_backup = self.session.buffer(sum(st.nbytes for st in states), processes=[0])
        operations, offset = [], 0
        for st in states:
            if restore:
                operations.append(Copy(self._chat_backup, st, st.nbytes, src_offset=offset))
            else:
                operations.append(Copy(st, self._chat_backup, st.nbytes, dst_offset=offset))
            offset += st.nbytes
        self.session.run_sequence(operations)

    def _chat_position(self, prompt: list) -> int:
        """The number of prompt inputs the retained KV and convolution state represent."""
        seen = self._chat_tokens
        self._chat_tokens = None
        if seen is not None:
            if len(seen) < len(prompt) and prompt[: len(seen)] == seen:
                return len(seen)
            # A decode chunk can consume more than the answer displayed before
            # EOS. The prompt checkpoint precedes all of that turn's decode
            # writes. Full attention retains its KV. A ring retains its whole
            # visible window until enough new positions wrap onto that window.
            pos = self._chat_saved_pos
            if 0 < pos < len(prompt) and prompt[:pos] == seen[:pos]:
                if self.fp16 and self.c.window:
                    from decode_fp16 import ring

                    retained = len(seen) - pos <= ring(self.c) - self.c.window
                else:
                    retained = True
                if retained:
                    self._copy_chat_conv(restore=True)
                    return pos
        self.reset()
        return 0

    def reset(self) -> None:
        """Forget the context: the conv state starts from zeros."""
        self._chat_tokens = None
        for state in self._conv_buffers():
            state.write(bytes(state.nbytes))

    def _decode(self, tokens: list, pos0: int, n: int, n_forced: int, temperature: float = 0.0, seed: int = 0) -> None:
        assert 1 <= n_forced <= n + 1 <= self.max_tokens and pos0 + n <= self.max_pos and 0 <= seed < 1 << 24
        self._chat_tokens = None
        self.tokens.write(torch.tensor(list(tokens[:n_forced]), dtype=torch.int32))
        self.sampling.write(torch.tensor([1 / temperature if temperature > 0 else 0, seed], dtype=torch.float32))
        if self.fp16:
            # A token a step, through the stages in turn (decode_fp16.make_decode).
            self._fp16_decode_steps(pos0, n, n_forced)
        else:
            args = [
                *self.args,
                *self.rope,
                self.kv_k,
                self.kv_v,
                self.conv_state,
                *self.scratch,
                self.tokens,
                self.logits,
                self.scores,
                self.sampling,
            ]
            self.session.kernels[0](*args, pos0, n, n_forced)
            self.seconds = self.session.last_run_seconds()

    def _read_tokens(self, first: int, count: int) -> list:
        raw = self.tokens.read(count * 4, offset=first * 4)
        return torch.frombuffer(bytearray(raw), dtype=torch.int32).tolist()

    def run(self, tokens: list, pos0: int, n: int, n_forced: int, temperature: float = 0.0, seed: int = 0) -> tuple:
        """Steps pos0 .. pos0 + n - 1 from tokens[0 .. n_forced): the tokens of all
        n + 1 positions, and the last step's logits. Past the forced tokens,
        each step's token is the argmax of its logits, or at a temperature
        a sample of their softmax, which `seed` (below 2^24) makes
        reproducible."""
        self._decode(tokens, pos0, n, n_forced, temperature, seed)
        out = self._read_tokens(0, n + 1)
        logits = torch.frombuffer(bytearray(self.logits.read()), dtype=torch.float32)
        return out, logits

    def prefill(self, tokens: list, pos0: int = 0) -> None:
        """Positions pos0 .. pos0 + len(tokens) - 1 from `tokens`: their KV cache
        entries and the conv state they leave, in chunks of prefill_rows."""
        n, R = len(tokens), self.prefill_rows
        assert R and pos0 >= 0 and 1 <= n <= self.max_tokens and pos0 + n <= self.max_pos
        chunks = -(-n // R)
        fits = pos0 + chunks * R <= self.max_pos
        assert self.fp16 or self.w8a8 or fits
        self._chat_tokens = None
        ids = torch.tensor(list(tokens), dtype=torch.int32)
        if self.fp16:
            # A prefill step accesses R physical KV rows, even for a short last
            # chunk. Finish a chunk that would cross the cache end one token at
            # a time, using the resident decode stages and their exact KV stores.
            batched = n if fits else (chunks - 1) * R
            if batched:
                self.tokens.write(ids[:batched])
                self._pipeline(len(self.stages), [[*st.prefill, pos0, batched] for st in self.stages], -(-batched // R))
            if batched < n:
                seconds = self.seconds if batched else 0.0
                # Match the prefill embedding's token clamp. Forced decode also
                # uses the next token as an index when computing its score.
                self.tokens.write(ids[batched:].clamp_(0, self.c.vocab - 1))
                self._fp16_decode_steps(pos0 + batched, n - batched, n - batched)
                self.seconds += seconds
        else:
            self.tokens.write(ids)
            state = (*self.rope, self.kv_k, self.kv_v, self.conv_state, self.kinds)
            self.session.kernels[1](*self.prefill_args, *state, *self.batch_scratch, self.tokens, pos0, n)
            self.seconds = self.session.last_run_seconds()

    def prefill_profile(self, n, *, details=False):
        """Phase intervals and optionally their subcounters, by batch, layer and worker."""
        from prefill_int8 import COUNTERS, PHASES

        if not self.profile_prefill:
            raise ValueError("phase profiling was disabled")
        rows = 512 if self.adaptive_prefill and n < 1024 else self.prefill_rows
        count = -(-n // rows)
        shape = (count, *self.profile_shape[1:])
        ticks = torch.frombuffer(bytearray(self.phase_times.read(8 * math.prod(shape))), dtype=torch.int64)
        words = ticks.view(shape)
        phases = words[..., : len(PHASES) + 1].diff(dim=-1)
        if details:
            totals = words[..., len(PHASES) + 1 :].reshape(*shape[:-1], len(PHASES), len(COUNTERS))
            return phases, totals
        return phases

    def score(self, tokens: list) -> list:
        """From an empty context, log p(tokens[i + 1] | tokens[: i + 1]) for
        each i: the decode, every token forced."""
        self.reset()
        n = len(tokens) - 1
        self._decode(tokens, 0, n, n + 1)
        return torch.frombuffer(bytearray(self.scores.read(n * 4)), dtype=torch.float32).tolist()

    def stream(
        self,
        prompt: list,
        n_new: int,
        temperature: float = 0.0,
        seed: int = 0,
        chunk: int = 16,
        timings: list | None = None,
        *,
        reuse: bool = False,
    ):
        """The `n_new` tokens after `prompt`, in lists of
        up to `chunk`: a decode call each, so that a caller can show them as
        they come. The prefill runs the prompt but its last token, which the
        decode's first step runs and the LM head reads. `timings`, if given,
        gets (kernel, tokens, seconds on the DSP) for each call. With `reuse`,
        a matching prefix from the previous streamed turn is already on the
        device. By default every prompt starts from an empty context."""

        def timed(kernel: str, tokens: int) -> None:
            if timings is not None:
                timings.append((kernel, tokens, self.last_run_seconds()))

        if n_new < 0:
            raise ValueError("the number of new tokens must be nonnegative")
        if n_new == 0:
            return
        if len(prompt) == 0 or chunk < 1 or self.max_tokens < 2:
            raise ValueError("generation needs a prompt, a positive chunk, and token storage for an input and an output")
        if len(prompt) - 1 + n_new > self.max_pos:
            raise ValueError("the prompt and requested decode steps exceed the context")

        if reuse:
            pos = self._chat_position(prompt)
        else:
            self.reset()
            pos = 0
        end = len(prompt) - 1
        rows, capacity = self.prefill_rows, self.max_tokens
        while rows and pos < end:
            remaining = end - pos
            # Use whole prefill tiles between calls when the token buffer fits
            # them. A single call keeps its original chunk boundaries.
            n = remaining if remaining <= capacity else (capacity // rows * rows or capacity)
            if not (self.fp16 or self.w8a8) and pos + -(-n // rows) * rows > self.max_pos:
                # The quantized prefill stores full physical rows. Finish the
                # physical tail with the same forced decode path as below.
                n = (self.max_pos - pos) // rows * rows
                if not n:
                    break
            self.prefill(prompt[pos : pos + n], pos)
            timed("prefill", n)
            pos += n

        while len(prompt) - pos >= capacity:
            # The overlapping token is a forced output of this call and the
            # first input of the next. Every position advances KV exactly once.
            n = capacity - 1
            self._decode(prompt[pos : pos + capacity], pos, n, capacity, temperature, seed)
            timed("decode", n)
            pos += n

        if reuse:
            if pos < end:
                # Finish the forced suffix so the checkpoint is immediately
                # before the prompt's last token, even with no prefill kernel.
                self._decode(prompt[pos:], pos, end - pos, end - pos + 1, temperature, seed)
                timed("decode", end - pos)
            pos = end
            if pos:
                self._copy_chat_conv(restore=False)
            self._chat_saved_pos = pos
            self._chat_tokens = consumed = prompt[:pos]

        forced, done = prompt[pos:], 0
        while done < n_new:
            if reuse and self._chat_tokens is not consumed:
                raise RuntimeError("Decoder state changed between streamed chunks")
            k = min(chunk, n_new - done, capacity - len(forced))
            steps = len(forced) - 1 + k
            self._decode(forced, pos, steps, len(forced), temperature, seed)
            new = self._read_tokens(len(forced), k)
            if reuse:
                # The returned chunk's final prediction has not advanced state.
                consumed.extend(forced)
                consumed.extend(new[:-1])
                self._chat_tokens = consumed
            timed("decode", steps)
            forced, pos, done = new[-1:], pos + steps, done + k
            yield new

    def generate(self, prompt: list, n_new: int, temperature: float = 0.0, seed: int = 0) -> list:
        """The `n_new` tokens after `prompt`, from an empty context: greedy, or
        sampled at a temperature (``stream``)."""
        return [t for part in self.stream(prompt, n_new, temperature, seed, chunk=n_new) for t in part]

    def close(self) -> None:
        self.session.close()
