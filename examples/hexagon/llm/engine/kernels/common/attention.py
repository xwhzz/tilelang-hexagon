"""Online attention for tiled FP16 decode and token-batch prefill."""

from tilelang.hexagon import language as T

from ...weights.panels import TILE
from . import profile_decode as prof
from .kv import POS_BLOCK


@T.macro
def fetch_kv(kv_k, kv_v, kb, vb, block, blocks: int, kvh, b, slot):
    """Block b of KV head kvh's keys and values (attend) into slot `slot` of
    kb and vb, by DMA: in blocks and clamped, so that the copies are provably
    whole tiles in the cache, as a block past it is never used."""
    at = T.max(T.min(block(b), blocks - 1), 0) * POS_BLOCK
    T.dma_copy(kv_k[kvh, at : at + POS_BLOCK, :], kb[slot, :, :])
    T.dma_copy(kv_v[kvh, at : at + POS_BLOCK, :], vb[slot, :, :])


@T.macro
def attend(
    qkv,
    q0,
    kv_k,
    kv_v,
    block,
    blocks: int,
    kvh,
    pos,
    first,
    out,
    out0,
    gate,
    group: int,
    HD: int,
    qg,
    kb,
    vb,
    sc,
    p,
    p16,
    o,
    m,
    mb,
    ls,
    lb,
    alpha,
    cooperative: bool = False,
    mask_v_tail: bool = False,
    fetch=fetch_kv,
    fetch_groups: int = 2,
    clock=None,
):
    """out[0, out0 + g * HD + d] = gate(g) softmax(q_g K^T / sqrt(HD)) V over
    positions [first, pos] of KV head kvh, for the `group` query heads at
    qkv[0, q0 + ...]: blocks of POS_BLOCK positions with an online softmax.
    block(b) is the layer's cache block (of `blocks`) of positions block b.
    The fetch macro submits fetch_groups DMA groups per block. Qwen3
    supplies separate value panels because its layer count varies at run time.
    The blocks come into two slots of kb and vb by DMA, a block ahead, the
    cache's tiles as they are: DMA streams them at its rate, where HVX loads
    from DDR read a third of it."""
    for g, d in T.Parallel(group, HD):
        qg[g, d] = T.Cast("float16", qkv[0, q0 + g * HD + d] * T.float32(HD**-0.5))
    for g in T.Parallel(group):
        m[g] = T.float32(-3.0e38)
        ls[g] = T.float32(0)
    for g, d in T.Parallel(group, HD):
        o[g, d] = T.float32(0)
    b0 = first // POS_BLOCK
    b1 = T.ceildiv(pos + 1, POS_BLOCK)
    fetch(kv_k, kv_v, kb, vb, block, blocks, kvh, b0, 0)
    for pb in T.serial(b0, b1):
        slot = (pb - b0) % 2
        if pb + 1 < b1:
            fetch(kv_k, kv_v, kb, vb, block, blocks, kvh, pb + 1, 1 - slot)
            # This block's keys and values are in; the next's are on their way.
            T.dma_wait(fetch_groups)
        else:
            T.dma_wait()
        T.gemm(qg, kb[slot, :, :], sc, transpose_B=True, clear_accum=True)
        if pb * POS_BLOCK < first or (pb + 1) * POS_BLOCK - 1 > pos:
            for g, j in T.Parallel(group, POS_BLOCK):
                key = pb * POS_BLOCK + j
                sc[g, j] = T.if_then_else(key <= pos and key >= first, sc[g, j], T.float32(-3.0e38))
        T.reduce_max(sc, mb, dim=1)
        for g in T.Parallel(group):
            alpha[g] = T.exp(m[g] - T.max(m[g], mb[g]))
            m[g] = T.max(m[g], mb[g])
        for g, j in T.Parallel(group, POS_BLOCK):
            p[g, j] = T.exp(sc[g, j] - m[g])
            p16[g, j] = T.Cast("float16", p[g, j])
        T.reduce_sum(p, lb, dim=1)
        for g in T.Parallel(group):
            ls[g] = ls[g] * alpha[g] + lb[g]
        for g, d in T.Parallel(group, HD):
            o[g, d] = o[g, d] * alpha[g]
        if mask_v_tail and (pb + 1) * POS_BLOCK > pos + 1:
            # A zero probability cannot mask NaNs in reused cache rows.
            # Clear only the local slot, in the layout's row pairs of 32 columns.
            for tile, pair, lane in T.Parallel(HD // TILE, POS_BLOCK // 2, 2 * TILE):
                j = pair * 2 + lane % 2
                d = tile * TILE + lane // 2
                vb[slot, j, d] = T.if_then_else(pb * POS_BLOCK + j <= pos, vb[slot, j, d], T.float16(0))
        T.gemm(p16, vb[slot, :, :], o, clear_accum=False)
        if cooperative:
            # Preserve the online reduction and the prefetched KV slot only
            # after this block's GEMM has materialized its output.
            prof.sync(clock)
    # The loop's last step drained the queue; the wait tells the DMA queue's
    # bound (PlanDMAQueue), which cannot prove that the loop runs at all.
    T.dma_wait()
    for g, d in T.Parallel(group, HD):
        out[0, out0 + g * HD + d] = T.Cast("float16", o[g, d] / ls[g] * gate(g))


KEYS = 128  # KV positions per attention step
NEG = -3.0e38
NEG16 = -65504.0  # the scores' mask, in fp16
LOG2E = 1.4426950408889634  # the queries' scale folds it in: 2^(s log2 e) = e^s


@T.macro
def fetch(bf, ai, kvh, kb, max_pos: int):
    """Block kb of the KV head's keys and values into slot kb % 2, by DMA:
    clamped, so that the copies are provably in the cache, as a block
    past it is never used."""
    at = T.min(kb, max_pos // KEYS - 1) * KEYS
    T.dma_copy(bf.kv_k[ai, kvh, at : at + KEYS, :], bf.kst[kb % 2, :, :])
    T.dma_copy(bf.kv_v[ai, kvh, at : at + KEYS, :], bf.vst[kb % 2, :, :])


@T.macro
def flash_stamp(clock, phase: str = ""):
    if clock is not None:
        now = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
        if phase != "":
            clock.cycles[clock.names.index(phase)] += now - clock.start[2]
        clock.start[2] = now


@T.macro
def flash_softmax(bf, hq, kb, base, R: int, HD: int, first_block_init: bool = False):
    """Query head hq's online softmax over key block kb: bf.s's scores (in
    base 2) into probabilities bf.p, and the running max bf.m, sum bf.ls and
    output bf.acc_o rescaled."""
    # Causal: the chunk's own positions are visible to the
    # rows at or after them.
    if kb * KEYS + KEYS - 1 > base:
        for i, j in T.Parallel(R, KEYS):
            bf.s[i, j] = T.if_then_else(kb * KEYS + j <= base + i, bf.s[i, j], T.float16(NEG16))
    T.reduce_max(bf.s, bf.rmax, dim=1)
    for i in T.Parallel(R):
        if not first_block_init or kb > 0:
            bf.rmax[i] = T.max(bf.m[hq, i], bf.rmax[i])
            bf.alpha[i] = T.exp2(bf.m[hq, i] - bf.rmax[i])
        bf.m[hq, i] = bf.rmax[i]
        # The maxima of fp16 scores are fp16.
        bf.mh[i] = T.Cast("float16", bf.rmax[i])
    for i, j in T.Parallel(R, KEYS):
        bf.p[i, j] = T.exp2(bf.s[i, j] - bf.mh[i])
    T.reduce_sum(bf.p, bf.rsum, dim=1)
    if first_block_init and kb == 0:
        T.copy(bf.rsum, bf.ls[hq, :])
    else:
        for i in T.Parallel(R):
            bf.ls[hq, i] = bf.ls[hq, i] * bf.alpha[i] + bf.rsum[i]
        for i, d in T.Parallel(R, HD):
            bf.acc_o[hq, i, d] = bf.acc_o[hq, i, d] * bf.alpha[i]


@T.macro
def flash_kv_head(
    bf, ai, kvh, g, base, blocks, R: int, HD: int, group: int, max_pos: int, cooperative: bool, clock=None, first_block_init: bool = False
):
    """Online causal attention for one KV head and one tile of query rows."""
    if not first_block_init:
        for hq, i, d in T.Parallel(group, R, HD):
            bf.acc_o[hq, i, d] = T.float32(0)
        for hq, i in T.Parallel(group, R):
            bf.m[hq, i] = T.float32(NEG)
            bf.ls[hq, i] = T.float32(0)
    fetch(bf, ai, kvh, 0, max_pos)
    for kb in T.serial(blocks):
        if kb + 1 < blocks:
            fetch(bf, ai, kvh, kb + 1, max_pos)
            flash_stamp(clock)
            T.dma_wait(2)
        else:
            flash_stamp(clock)
            T.dma_wait()
        flash_stamp(clock, "attention wait")
        T.copy(bf.kst[kb % 2, :, :], bf.kblk)
        T.copy(bf.vst[kb % 2, :, :], bf.vblk)
        for hq in T.serial(group):
            flash_stamp(clock)
            T.gemm(bf.q[g, hq * R : (hq + 1) * R, :], bf.kblk, bf.s, transpose_B=True, clear_accum=True)
            flash_stamp(clock, "QK GEMM")
            flash_softmax(bf, hq, kb, base, R, HD, first_block_init)
            flash_stamp(clock, "softmax")
            T.gemm(bf.p, bf.vblk, bf.acc_o[hq, :, :], clear_accum=kb == 0 if first_block_init else False)
            flash_stamp(clock, "PV GEMM")
        if cooperative:
            T.sync_grid()


@T.macro
def normalize_flash_head(bf, hq, R: int, HD: int):
    for i in T.Parallel(R):
        bf.alpha[i] = T.float32(1) / bf.ls[hq, i]
    for i, d in T.Parallel(R, HD):
        bf.acc_o[hq, i, d] = bf.acc_o[hq, i, d] * bf.alpha[i]
