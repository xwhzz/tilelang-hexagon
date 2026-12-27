"""Layer-major Q4/W8A8 prefill. Each 64-channel weight panel serves a token batch or down-projection slab.

The residual, hidden rows and packed query heads live in resident DDR buffers.
The grid shares packed activation bytes, row scales and block maxima in VTCM.
A worker streams columns and consumes 64 rows per HMX store.
"""

import math
from types import SimpleNamespace

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

from ...model.config import is_lfm2
from ...weights.q4_layout import BLOCK, LFM_PROJECTIONS, scale_shape
from ..common.attention import KEYS, LOG2E, flash_kv_head, flash_stamp, normalize_flash_head
from ..common.profile_prefill import (
    COUNTERS,
    EPILOGUE,
    FALLBACK_CHUNKS,
    FAST_CHUNKS,
    GATE_MAP,
    GATE_WAIT,
    GEMM,
    PHASES,
    PROFILE_WORDS,
    QUANTIZE,
    WEIGHT_WAIT,
    finish,
    profile_batches,
    start,
    wait,
)
from ..common.w8a8 import (
    ATT,
    B,
    OUTLINE,
    R,
    activation_code,
    fetch_panel,
    gemm_chunk,
    hidden_peaks,
    prepare,
    quant_multipliers,
    quantize_hidden,
    store_hidden,
    weight_tile,
    workspace_view,
)

DOWN_ROWS = 4
GATE_ROWS = ATT


def shared_col(bf, col):
    """Column `col` of this cDSP's output, among the columns of a row of bf.x
    or bf.hid: in a gang (bf.tp) the member's start at bf.d_col."""
    return bf.d_col + col if bf.tp else col


def hidden_row(bf, row, rows: int, at=None):
    """Row `row` of bf.hid, or of the rows from `at` on. `at` is data, so
    DMA lowering needs the clamp to bound a copy of `rows` rows."""
    return row if at is None else T.max(0, T.min(at + row, int(bf.hid.shape[0]) - rows))


def second_residual_slot(bf, valid):
    # The adaptive arena can hold two 512-row spans or one 1024-row span.
    return True if bf.x_pitch == int(bf.x.shape[0]) else valid <= bf.x_pitch


@T.macro
def copy_residual(bf, tile, first, col, offset, rows: int, store: bool):
    base = T.min(offset, int(tile.shape[0]) - rows)
    if store:
        T.dma_copy(tile[base : base + rows, :], bf.x[first : first + rows, shared_col(bf, col) : shared_col(bf, col) + B])
    else:
        T.dma_copy(bf.x[first : first + rows, shared_col(bf, col) : shared_col(bf, col) + B], tile[base : base + rows, :])


@T.macro
def transfer_residual(bf, tile, first, col, offset, valid, span: int, store: bool):
    start(bf, 0)
    # DMA extents are static. Bound the traffic for a short final batch.
    if span > ATT and valid <= ATT:
        copy_residual(bf, tile, first, col, offset, ATT, store)
    elif span > 512 and valid <= 512:
        copy_residual(bf, tile, first, col, offset, 512, store)
    else:
        copy_residual(bf, tile, first, col, offset, span, store)
    finish(bf, 0, EPILOGUE)


@T.macro
def project(bf, W, S, layer, part, col, step, has_next, next_col, K: int, valid, consume, args, add_residual: bool = False):
    tile = bf.weights[K]
    double_buffer = second_residual_slot(bf, valid)
    if step == 0:
        fetch_panel(bf, W, S, layer, part, col, tile, 0)
    if add_residual:
        # The single slot's read follows the previous writeback in the FIFO.
        # With two slots, the previous block already issued this read.
        if step == 0 or not double_buffer:
            transfer_residual(bf, bf.x_col, 0, col, 0, valid, int(bf.x.shape[0]), False)
        if step == 0:
            wait(bf, 1, WEIGHT_WAIT)
        else:
            wait(bf, 2, WEIGHT_WAIT)
    else:
        wait(bf, 0, WEIGHT_WAIT)
    if has_next:
        fetch_panel(bf, W, S, layer, part, next_col, tile, (step + 1) % 2)
        if add_residual and double_buffer:
            transfer_residual(bf, bf.x_col, 0, next_col, ((step + 1) % 2) * bf.x_pitch, valid, int(bf.x.shape[0]), False)
    prepare(bf, tile, step % 2, tile.w, bf.sw, bf.bias, bf.shift, K)
    chunks = T.min(T.ceildiv(valid, ATT), int(bf.x.shape[0]) // ATT) * (ATT // R)
    for chunk in T.serial(chunks):
        row = chunk * R
        start(bf, 0)
        gemm_chunk(bf.aq, row, tile.w, bf.narrow, bf.bias, bf.shift, K)
        finish(bf, 0, GEMM)
        start(bf, 0)
        if add_residual and chunk == 0:
            if has_next:
                # Keep the next panel, scales and optional next input in flight.
                if double_buffer and step > 0:
                    # The current read precedes the previous slot's write.
                    wait(bf, 4)
                elif double_buffer:
                    wait(bf, 3)
                else:
                    wait(bf, 2)
            elif double_buffer and step > 0:
                wait(bf, 1)
            else:
                wait(bf)
        consume(bf, row, lambda i, j, row=row: T.Cast("float32", bf.narrow[i, j]) * bf.sa[row + i] * bf.sw[j], *args)
        finish(bf, 0, EPILOGUE)
    if add_residual:
        transfer_residual(bf, bf.x_col, 0, col, T.Select(double_buffer, (step % 2) * bf.x_pitch, 0), valid, int(bf.x.shape[0]), True)


@T.macro
def quantize(bf, src, off, norm, layer, valid, K: int, normalize: bool, nw: int):
    start(bf, 0)
    # Eight rows per strided DMA. Both input slots stay live across the wait.
    nrows = 8
    dtype = "float32" if normalize else "float16"
    size = 4 if normalize else 2
    ring = workspace_view(bf.work, (2, nrows, K), dtype)
    rows = workspace_view(bf.work, (nrows, K), "float32", 2 * size * nrows * K)
    qrows = workspace_view(bf.work, (nrows, K), "uint8", (2 * size + 4) * nrows * K)
    if normalize:
        weight = workspace_view(bf.work, (K,), "float32", (2 * size + 5) * nrows * K)
        T.copy(norm[layer, :], weight)
    stats = T.alloc_shared((nrows,), "float32")
    den = T.alloc_shared((32,), "float32")
    scales = T.alloc_shared((32,), "float32")
    rec = T.alloc_shared((32,), "float32")
    groups = T.ceildiv(valid, ATT) * (ATT // nrows)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        first = T.min(bf.worker * nrows, int(src.shape[0]) - nrows)
        T.dma_copy(src[first : first + nrows, off : off + K], ring[0, :, :])
    for wave in T.serial(waves):
        row = T.min((wave * nw + bf.worker) * nrows, int(src.shape[0]) - nrows)
        slot = wave % 2
        if wave + 1 < waves:
            after = T.min(row + nw * nrows, int(src.shape[0]) - nrows)
            T.dma_copy(src[after : after + nrows, off : off + K], ring[(wave + 1) % 2, :, :])
            wait(bf, 1)
        else:
            wait(bf)
        if normalize:
            for i, k in T.Parallel(nrows, K):
                rows[i, k] = ring[slot, i, k] * ring[slot, i, k]
            T.reduce_sum(rows, stats, dim=1)
            for i in T.Parallel(32):
                rec[i] = T.rsqrt(stats[i % nrows] * T.float32(1 / K) + T.float32(bf.eps))
            for i, k in T.Parallel(nrows, K):
                rows[i, k] = ring[slot, i, k] * rec[i] * weight[k]
            T.reduce_absmax(rows, stats, dim=1)
        else:
            hidden_peaks(bf, ring, slot, stats, nrows, 1, K)
        for i in T.Parallel(32):
            peak = stats[i % nrows]
            den[i] = T.Select(peak > 0, peak, T.float32(1))
            scales[i] = peak * T.float32(1 / 127)
        T.copy(scales[:nrows], bf.sa[row : row + nrows])
        quant_multipliers(den, rec, 0)
        if normalize:
            for i, k in T.Parallel(nrows, K, annotations={OUTLINE: 1}):
                v = rows[i, k] * rec[i]
                qrows[i, k] = activation_code(v, "float32", "int32")
        else:
            quantize_hidden(ring, slot, rec, qrows)
        T.copy(qrows, bf.aq[row : row + nrows, :K])

    finish(bf, 0, QUANTIZE)


@T.macro
def residual(bf, row, dot, step, valid):
    # Leave the column map vectorized while scheduling independent rows together.
    base = T.Select(second_residual_slot(bf, valid), (step % 2) * bf.x_pitch, 0)
    for i in T.serial(R, annotations={"hexagon.unroll_count": 4}):
        for j in T.Parallel(B):
            bf.x_col[base + row + i, j] = bf.x_col[base + row + i, j] + dot(i, j)


@T.macro
def swiglu(gate, up, sa, row, sg, su, result, out_row, fp32_unroll: int = 4):
    dtype = sa.dtype
    # Four live FP16 rows can spill an unrounded QFloat product on v79.
    unroll = 2 if dtype == "float16" else fp32_unroll
    for i in T.serial(R, annotations={"hexagon.unroll_count": unroll, OUTLINE: 1}):
        for j in T.Parallel(B):
            g = T.Cast("float16", T.Cast(dtype, gate[i, j]) * sa[row + i] * sg[j])
            u = T.Cast("float16", T.Cast(dtype, up[i, j]) * sa[row + i] * su[j])
            result[out_row + i, j] = (g * T.sigmoid(g)) * u


def half_scale_ok(x):
    # A normal scale <= 1 cannot enlarge the rounded int16 dot. Keep small
    # scales in FP32 so an early half conversion cannot erase a projection.
    return (x >= T.float32(2**-14)) & (x <= T.float32(1))


@T.macro
def gate_scales(sg, su, hg, hu, panel_ok):
    flags = T.alloc_shared((B,), "int32")
    for j in T.Parallel(B):
        flags[j] = T.Select(half_scale_ok(sg[j]) & half_scale_ok(su[j]), 1, -1)
    T.reduce_min(flags, panel_ok, dim=0)
    if panel_ok[0] > 0:
        T.copy(sg, hg)
        T.copy(su, hu)


@T.macro
def gate_epilogue(gate, up, sa, row, sg, su, hg, hu, panel_ok, result, out_row, valid, cycles=None, fp32_unroll: int = 4):
    flags = T.alloc_shared((R,), "int32")
    row_ok = T.alloc_local((1,), "int32")
    ha = T.alloc_shared((R,), "float16")
    for i in T.Parallel(R):
        flags[i] = T.Select(half_scale_ok(sa[row + i]), 1, -1)
    T.reduce_min(flags, row_ok, dim=0)
    # Full tiles make the host decision independent of padded token values.
    if panel_ok[0] > 0 and row_ok[0] > 0 and row + R <= valid:
        if cycles is not None:
            cycles[FAST_CHUNKS] += T.int64(1)
        T.copy(sa[row : row + R], ha)
        swiglu(gate, up, ha, 0, hg, hu, result, out_row)
    else:
        if cycles is not None:
            cycles[FALLBACK_CHUNKS] += T.int64(1)
        swiglu(gate, up, sa, row, sg, su, result, out_row, fp32_unroll)


@T.macro
def write_gate_chunk(bf, gate, up, sa, row, sg, su, hg, hu, panel_ok, chunk, col, valid, span: int = GATE_ROWS, at=None):
    start(bf, 0)
    # Two slots of `span` rows. Both are free after the panel waits. Drain the
    # old slot only when it will be overwritten, keeping the newer write in flight.
    start(bf, 2)
    if chunk % (span // R) == 0 and chunk >= 2 * (span // R):
        wait(bf, 1)
    else:
        # Four prefetched weight/scale groups and one older output may remain.
        wait(bf, 5)
    finish(bf, 2, GATE_WAIT)
    out_row = row % (2 * span)
    start(bf, 2)
    # Dense panels receive a vector of scales and can still use four rows.
    fp32_unroll = bf.expert_gate_unroll if span == R else 4
    cycles = bf.cycles if bf.profile else None
    gate_epilogue(gate, up, sa, row, sg, su, hg, hu, panel_ok, bf.out_ring, out_row, valid, cycles, fp32_unroll)
    finish(bf, 2, GATE_MAP)
    if (chunk + 1) % (span // R) == 0:
        block = chunk // (span // R)
        first = block * span
        begin = block % 2 * span
        store_hidden(bf, bf.out_ring[begin : begin + span, :], hidden_row(bf, first, span, at), col, span)
    finish(bf, 0, EPILOGUE)


@T.macro
def fetch_first_panel(bf, layer, W, S, col, tile):
    # Workers past the last output column have no panel to fetch.
    if col < int(W.shape[2]):
        fetch_panel(bf, W, S, layer, 0, col, tile, 0)


@T.macro
def gate_up(bf, W, S, layer, col, wave, valid, D: int, F: int, nw: int, then=None, span: int = GATE_ROWS, at=None, out_col=0):
    """`then` is the next phase's first panel (W, S, column, tile), fetched
    into the free raw slot once this worker's last panels are converted.
    The rows run in blocks of `span`, a multiple of 64: the hidden rows of
    each block go out together, and a block's rows past `valid` are computed
    too. They go to bf.hid's rows from `at` (hidden_row) and its columns from
    out_col + col: a gang member's F columns are some of the shared rows'."""
    tile = bf.weights[D]
    su = T.alloc_shared((B,), "float32")
    bias = T.alloc_shared((B,), "int32")
    shift = T.alloc_shared((B,), "int32")
    up = T.alloc_shared((R, B), "int16")
    if wave == 0:
        fetch_panel(bf, W, S, layer, 0, col, tile, 0)
        fetch_panel(bf, W, S, layer, 0, col + F, tile, 1)
    wait(bf, 2, WEIGHT_WAIT)
    prepare(bf, tile, 0, tile.w, bf.sw, bf.bias, bf.shift, D, outline=False)
    wait(bf, 0, WEIGHT_WAIT)
    after = col + nw * B
    if after < F:
        fetch_panel(bf, W, S, layer, 0, after, tile, 0)
    prepare(bf, tile, 1, bf.up_weight, su, bias, shift, D, outline=False)
    if after < F:
        fetch_panel(bf, W, S, layer, 0, after + F, tile, 1)
    elif then is not None:
        fetch_first_panel(bf, layer, *then)
    panel_ok = T.alloc_shared((1,), "int32")
    hg = T.alloc_shared((B,), "float16")
    hu = T.alloc_shared((B,), "float16")
    start(bf, 0)
    gate_scales(bf.sw, su, hg, hu, panel_ok)
    finish(bf, 0, EPILOGUE)
    for chunk in T.serial(T.ceildiv(valid, span) * (span // R)):
        row = chunk * R
        start(bf, 0)
        gemm_chunk(bf.aq, row, tile.w, bf.narrow, bf.bias, bf.shift, D)
        gemm_chunk(bf.aq, row, bf.up_weight, up, bias, shift, D)
        finish(bf, 0, GEMM)
        write_gate_chunk(bf, bf.narrow, up, bf.sa, row, bf.sw, su, hg, hu, panel_ok, chunk, out_col + col, valid, span, at)


@T.macro
def quantize_down(bf, base, valid, slab: int, parts: int, K: int, nw: int, weight=None, span: int = ATT, at=None):
    """The hidden rows [base, base + valid) for down, each K-slice with its
    own scale, in blocks of `span` rows, the rows past valid of the last too.
    weight(r), if given, multiplies the scale of row base + r: a MoE expert's
    routing weight. The rows are bf.hid's from `at` on (hidden_row)."""
    start(bf, 0)
    rows = DOWN_ROWS
    width = parts * K
    ring = bf.down_ring
    codes = bf.down_codes
    stats = T.alloc_shared((rows * parts,), "float32")
    lanes = T.ceildiv(rows * parts, 32) * 32
    den = T.alloc_shared((lanes,), "float32")
    rec = T.alloc_shared((lanes,), "float32")
    groups = T.ceildiv(valid, span) * (span // rows)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        first = hidden_row(bf, base + bf.worker * rows, rows, at)
        T.dma_copy(bf.hid[first : first + rows, :width], ring[0, :, :])
    for wave in T.serial(waves):
        local = (wave * nw + bf.worker) * rows
        row = base + local
        slot = wave % 2
        if wave + 1 < waves:
            after = hidden_row(bf, row + nw * rows, rows, at)
            T.dma_copy(bf.hid[after : after + rows, :width], ring[(wave + 1) % 2, :, :])
            wait(bf, 1)
        else:
            wait(bf)
        hidden_peaks(bf, ring, slot, stats, rows, parts, K)
        for i in T.Parallel(lanes):
            peak = stats[i % (rows * parts)]
            den[i] = T.Select(peak > 0, peak, T.float32(1))
        # The scale stores read the peaks as scalars, from a local copy.
        peaks = T.alloc_local((lanes,), "float32")
        for i in T.vectorized(lanes):
            peaks[i] = stats[i % (rows * parts)]
        quant_multipliers(den, rec, 0)
        for part in T.serial(parts):
            off = part * K
            dst = part * slab + local
            for i in T.serial(rows):
                if weight is None:
                    bf.sa[dst + i] = peaks[i * parts + part] * T.float32(1 / 127)
                else:
                    bf.sa[dst + i] = peaks[i * parts + part] * T.float32(1 / 127) * weight(local + i)
            quantize_hidden(ring, slot, rec, codes, off, parts, part)
            T.copy(codes, bf.aq[dst : dst + rows, :K])
    finish(bf, 0, QUANTIZE)


@T.macro
def down(bf, W, S, layer, base, valid, col, step, has_next, next_col, slab: int, parts: int, K: int, fetch_first=True):
    tile = bf.weights[K]
    acc, xcol = bf.acc, bf.down_col
    # Only the last K slice adds the residual. Its read is issued halfway
    # through the slices, behind the previous column's pending writeback.
    read_at = (parts - 1) // 2
    if step == 0 and fetch_first:
        fetch_panel(bf, W, S, layer, 0, col, tile, 0)
    for part in T.serial(parts):
        # Slots alternate across columns too, so the last slice of one column
        # prefetches the first panel of the next.
        slot = (step * parts + part) % 2
        if part == 0 and step > 0:
            # The previous column's writeback stays in flight.
            wait(bf, 1, WEIGHT_WAIT)
        else:
            wait(bf, 0, WEIGHT_WAIT)
        if part == read_at:
            transfer_residual(bf, xcol, base, col, 0, valid, slab, False)
        if part + 1 < parts:
            fetch_panel(bf, W, S, layer, part + 1, col, tile, 1 - slot)
        elif has_next:
            fetch_panel(bf, W, S, layer, 0, next_col, tile, 1 - slot)
        prepare(bf, tile, slot, tile.w, bf.sw, bf.bias, bf.shift, K)
        for chunk in T.serial(T.ceildiv(valid, ATT) * (ATT // R)):
            row = chunk * R
            src_row = part * slab + row
            start(bf, 0)
            gemm_chunk(bf.aq, src_row, tile.w, bf.narrow, bf.bias, bf.shift, K)
            finish(bf, 0, GEMM)
            start(bf, 0)
            if parts == 1 and chunk == 0:
                # With one slice the residual read precedes the next panel.
                if has_next:
                    wait(bf, 2)
                else:
                    wait(bf)
            for i in T.serial(R, annotations={"hexagon.unroll_count": 4}):
                for j in T.Parallel(B):
                    v = T.Cast("float32", bf.narrow[i, j]) * bf.sa[src_row + i] * bf.sw[j]
                    total = T.if_then_else(part == 0, v, acc[row + i, j] + v)
                    if part + 1 == parts:
                        xcol[row + i, j] = xcol[row + i, j] + total
                    else:
                        acc[row + i, j] = total
            finish(bf, 0, EPILOGUE)
    # The caller drains the last writeback before its barrier.
    transfer_residual(bf, xcol, base, col, 0, valid, slab, True)


@T.macro
def convolve(bf, row, dot, which, bx, taps, col):
    # Both scaled dot products can spill before conversion to float on v79.
    if which == 0:
        for i in T.serial(R, annotations={"hexagon.unroll_count": 2}):
            for j in T.Parallel(B):
                bx[row + i + 2, j] = dot(i, j)
    elif which == 1:
        for i in T.serial(R, annotations={"hexagon.unroll_count": 2}):
            for j in T.Parallel(B):
                bx[row + i + 2, j] = bx[row + i + 2, j] * dot(i, j)
    else:
        wait(bf, 1)
        start_row = row // R % 2 * R
        # Twelve fp32 products a row: four rows in flight spill qfloat registers.
        for i in T.serial(R, annotations={"hexagon.unroll_count": 2}):
            for j in T.Parallel(B):
                s = bx[row + i, j] * taps[0, j] + bx[row + i + 1, j] * taps[1, j] + bx[row + i + 2, j] * taps[2, j]
                bf.out_ring[start_row + i, j] = T.Cast("float16", s * dot(i, j))
        store_hidden(bf, bf.out_ring[start_row : start_row + R, :], row, col, R)


@T.macro
def cache_store(bf, cache, tile, ai, head, pos, remaining):
    head = T.min(T.max(head, 0), int(cache.shape[1]) - 1)
    if remaining >= R:
        at = T.min(T.max(pos, 0), int(cache.shape[2]) - R)
        T.dma_copy(tile, cache[ai, head, at : at + R, :])
    else:
        for i in T.serial(T.max(T.min(remaining, R), 0)):
            at = T.min(T.max(pos + i, 0), int(cache.shape[2]) - 1)
            T.dma_copy(tile[i, :], cache[ai, head, at, :])
            wait(bf, 1)
    wait(bf)


@T.macro
def qkv(bf, row, dot, ai, head, base, valid, H: int, KVH: int, max_pos: int):
    y = workspace_view(bf.work, (R, B), "float32")
    for i, j in T.Parallel(R, B):
        y[i, j] = dot(i, j)
    if head < H + KVH:
        square = workspace_view(bf.work, (R, B), "float32", 4 * R * B)
        weight = T.alloc_shared((B,), "float32")
        sum_sq = T.alloc_shared((R,), "float32")
        cs = workspace_view(bf.work, (R, B // 2), "float32", 8 * R * B)
        sn = workspace_view(bf.work, (R, B // 2), "float32", 10 * R * B)
        for i, d in T.Parallel(R, B // 2):
            cs[i, d] = bf.cos[T.min(base + row + i, max_pos - 1), d]
            sn[i, d] = bf.sin[T.min(base + row + i, max_pos - 1), d]
        if head < H:
            T.copy(bf.q_norm[ai, :], weight)
        else:
            T.copy(bf.k_norm[ai, :], weight)
        for i, j in T.Parallel(R, B):
            square[i, j] = y[i, j] * y[i, j]
        T.reduce_sum(square, sum_sq, dim=1)
        for i in T.Parallel(R):
            sum_sq[i] = T.rsqrt(sum_sq[i] * T.float32(1 / B) + T.float32(bf.eps))
        for i, j in T.Parallel(R, B):
            square[i, j] = y[i, j] * sum_sq[i] * weight[j]
        for i, j in T.Parallel(R, B):
            y[i, j] = (
                square[i, j] * cs[i, j % 32] + T.Select(j < 32, T.float32(-1), T.float32(1)) * square[i, (j + 32) % 64] * sn[i, j % 32]
            )
        if head < H:
            q = workspace_view(bf.work, (R, B), "float16", 4 * R * B)
            for i, j in T.Parallel(R, B):
                q[i, j] = T.Cast("float16", y[i, j] * T.float32(LOG2E / 8))
            T.dma_copy(q, bf.queries[head, row : row + R, :])
            wait(bf)
        else:
            cache_store(bf, bf.kv_k, y, ai, head - H, base + row, valid - row)
    else:
        cache_store(bf, bf.kv_v, y, ai, head - H - KVH, base + row, valid - row)


def flash_workspace(group, kv_k, kv_v, work, projection, out_ring):
    # Scores and packed KV tiles are separate from probabilities and DMA inputs.
    prob_bytes = ATT * KEYS * 2
    offset = group * ATT * B * 4

    def half_tile(shape):
        nonlocal offset
        tile = workspace_view(work, shape, "float16", offset)
        offset += math.prod(shape) * 2
        return tile

    def alloc(shape, dtype="float32"):
        return T.alloc_shared(shape, dtype)

    return SimpleNamespace(
        kv_k=kv_k,
        kv_v=kv_v,
        q=half_tile((1, group * ATT, B)),
        kblk=half_tile((KEYS, B)),
        vblk=half_tile((KEYS, B)),
        kst=workspace_view(projection, (2, KEYS, B), "float32", prob_bytes),
        vst=workspace_view(projection, (2, KEYS, B), "float32", prob_bytes + 8 * KEYS * B),
        s=half_tile((ATT, KEYS)),
        p=workspace_view(projection, (ATT, KEYS), "float16"),
        staging=out_ring,
        acc_o=workspace_view(work, (group, ATT, B), "float32"),
        m=alloc((group, ATT)),
        ls=alloc((group, ATT)),
        rmax=alloc((ATT,)),
        mh=alloc((ATT,), "float16"),
        alpha=alloc((ATT,)),
        rsum=alloc((ATT,)),
    )


@T.macro
def flash(bf, fa, ai, base, valid, group: int, heads: int, nw: int, max_pos: int):
    clock = bf if bf.profile else None
    tiles = T.ceildiv(valid, ATT)
    for wave in T.serial(T.ceildiv(heads * tiles, nw)):
        # Give the longest causal tiles to workers first, reversing each wave.
        job = wave * nw + T.if_then_else(wave % 2 == 0, bf.worker, nw - 1 - bf.worker)
        row = T.min(T.max(tiles - 1 - job // heads, 0), int(bf.x.shape[0]) // ATT - 1) * ATT
        kvh = job % heads
        if job < heads * tiles:
            staging = fa.staging
            T.dma_copy(bf.queries[kvh * group, row : row + ATT, :], staging[:ATT, :])
            for h in T.serial(group):
                if h + 1 < group:
                    nxt = (h + 1) % 2 * ATT
                    T.dma_copy(bf.queries[kvh * group + h + 1, row : row + ATT, :], staging[nxt : nxt + ATT, :])
                    flash_stamp(clock)
                    T.dma_wait(1)
                else:
                    flash_stamp(clock)
                    T.dma_wait()
                flash_stamp(clock, "attention wait")
                at = h % 2 * ATT
                T.copy(staging[at : at + ATT, :], fa.q[0, h * ATT : (h + 1) * ATT, :])
            flash_kv_head(
                fa,
                ai,
                kvh,
                0,
                base + row,
                T.ceildiv(base + T.min(valid, row + ATT), KEYS),
                ATT,
                B,
                group,
                max_pos,
                False,
                clock,
                first_block_init=True,
            )
            for h in T.serial(group):
                flash_stamp(clock)
                normalize_flash_head(fa, h, ATT, B)
                flash_stamp(clock, "softmax")
                at = h % 2 * ATT
                if h >= 2:
                    flash_stamp(clock)
                    wait(bf, 1)
                    flash_stamp(clock, "attention wait")
                T.copy(fa.acc_o[h, :, :], staging[at : at + ATT, :])
                store_hidden(bf, staging[at : at + ATT, :], row, shared_col(bf, (kvh * group + h) * B), ATT)
        # The next job reuses both query/output staging slots.
        flash_stamp(clock)
        wait(bf)
        flash_stamp(clock, "attention wait")


def make_prefill(c, shapes, tb, max_pos, max_tokens, layers=None, *, workers, profile=False, adaptive=False, target=None):
    """The prefill of `tb`-row token batches on a cooperative grid of
    `workers` programs. LFM2 accepts any worker count from 1 up to the
    DSP capacity."""
    if layers is not None:
        raise ValueError("LFM2 W8A8 prefill runs all layers")
    if not is_lfm2(c) or c.head_dim != B or c.heads * B != c.dim or c.heads % c.kv_heads:
        raise ValueError("token-batch prefill requires LFM2 with 64-wide heads")
    if tb <= 0 or tb % ATT or max_pos <= 0 or max_pos % KEYS or max_tokens < 1 or workers < 1:
        raise ValueError("batch and KV capacity must be positive multiples of 128, with at least one worker")
    D, F, H, KVH, L = c.dim, c.ff, c.heads, c.kv_heads, c.layers
    La, Lc = len(c.attention_layers), L - len(c.attention_layers)
    s_in, s_qkv, s_out, s_13, s_2 = (shapes[n] for n in LFM_PROJECTIONS)
    parts, fq = s_2[1], s_2[-1]
    if parts * fq != F or D % BLOCK or fq % BLOCK or any(s[1] != 1 or s[-1] != D for s in (s_in, s_qkv, s_out, s_13)):
        raise ValueError("unsupported Q4 projection slices")
    if adaptive and tb != 1024:
        raise ValueError("adaptive prefill uses a 1024-row arena")
    batches = profile_batches(max_tokens, tb, adaptive)
    width = max(D, fq)
    slab = max(rows for rows in range(ATT, 513, ATT) if tb % rows == 0)
    aq_rows = max(tb, parts * slab)
    group = H // KVH
    # Ordinary projections only need the first tb packed rows. Worker-local
    # scratch fits behind them. Flash can use the whole grid between barriers.
    column_rows = max(tb, 2 * min(tb, 512))
    x_pitch = max(n for n in (ATT, 512, tb) if 2 * n <= column_rows)
    phase_bytes = max((tb + 2) * B * 4, column_rows * B * 4, 108 * D, 12 * R * B)
    phase_bytes = -(-phase_bytes // 2048) * 2048
    flash_bytes = group * ATT * B * 4 + (group * ATT * B + 2 * KEYS * B + ATT * KEYS) * 2
    flash_bytes = -(-flash_bytes // 2048) * 2048
    grid_bytes = max(aq_rows * width, tb * width + workers * phase_bytes, workers * flash_bytes)
    # Up weights, flash probabilities and down residuals use the same bytes
    # in separate phases. Their grid allocation is independent of the scores,
    # primary weight panel and down accumulator, even during LLVM scheduling.
    projection_bytes = max(B * D, ATT * KEYS * 2 + 4 * KEYS * B * 4, slab * B * 4)
    # One private buffer serves the four-row ping-pong ring and the down accumulator.
    column_bytes = max(slab * B * 4, 2 * DOWN_ROWS * F * 2)

    for name in LFM_PROJECTIONS:
        if tuple(shapes[name + ".scale"]) != scale_shape(shapes[name]):
            raise ValueError(f"{name} requires group-64 scales in 128-channel blocks")

    @T.macro
    def record(bf, times, batch, layer, w, index: int):
        if profile:
            times[batch, layer, w, index] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
            for k in T.unroll(len(COUNTERS)):
                times[batch, layer, w, len(PHASES) + 1 + (index - 1) * len(COUNTERS) + k] = bf.cycles[k]
                bf.cycles[k] = T.int64(0)

    @T.macro
    def boundary(bf, times, batch, layer, w, index: int):
        wait(bf)
        T.sync_grid()
        record(bf, times, batch, layer, w, index)

    @T.prim_func
    def prefill_int8(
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
        embed: T.Tensor((c.vocab, D), "int8"),
        embed_s: T.Tensor((c.vocab,), "float32"),
        op_norm: T.Tensor((L, D), "float32"),
        ffn_norm: T.Tensor((L, D), "float32"),
        q_norm: T.Tensor((La, B), "float32"),
        k_norm: T.Tensor((La, B), "float32"),
        conv_w: T.Tensor((Lc, 3, D), "float32"),
        cos: T.Tensor((max_pos, B // 2), "float32"),
        sin: T.Tensor((max_pos, B // 2), "float32"),
        kv_k: T.Tensor((La, KVH, max_pos, B), "float32"),
        kv_v: T.Tensor((La, KVH, max_pos, B), "float32"),
        state: T.Tensor((Lc, 2, D), "float32"),
        kinds: T.Tensor((L, 2), "int32"),
        x: T.Tensor((tb, D), "float32"),
        hid: T.Tensor((tb, max(D, F)), "float16"),
        queries: T.Tensor((H, tb, B), "float16"),
        times: T.Tensor((batches, L, workers, PROFILE_WORDS) if profile else (1, 1, 1, 1), "int64"),
        tokens: T.Tensor((max_tokens,), "int32"),
        pos0: T.int32,
        n: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(workers, num_workers=workers, cooperative=True) as w:
            T.annotate_dma_only(x, hid, queries)
            aq = T.alloc_global((-(-grid_bytes // (R * width)) * R, width), "uint8", scope="global.vtcm")
            sa = T.alloc_global((aq_rows,), "float32", scope="global.vtcm")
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
            weights = {k: weight_tile(weight_work, 0, k) for k in sorted({D, fq})}
            up_weight = workspace_view(projection, (B, D), "int8")
            column = T.alloc_shared((column_bytes,), "uint8", align=2048)
            acc = T.Tensor((slab, B), "float32", data=column.data, scope="shared.dyn")
            down_ring = T.Tensor((2, DOWN_ROWS, F), "float16", data=column.data, scope="shared.dyn")
            out_ring = T.alloc_shared((2 * GATE_ROWS, B), "float16")
            fa = flash_workspace(H // KVH, kv_k, kv_v, flash_work, projection, out_ring)
            layouts = {v: make_hvx_panel_layout(v) for v in (in_w, qkv_w, out_w, w13_w, w2_w)}
            for tile in weights.values():
                layouts[tile.raw] = make_hvx_panel_layout(tile.raw)
                layouts[tile.w] = make_hvx_panel_layout(tile.w, paired=True)
            layouts[up_weight] = make_hvx_panel_layout(up_weight, paired=True)
            layouts[aq] = make_hmx_activation_layout(aq)
            layouts[fa.s] = make_hmx_activation_layout(fa.s)
            T.annotate_layout(layouts)
            bf = SimpleNamespace(
                worker=w,
                tp=False,
                profile=profile,
                names=COUNTERS,
                start=T.alloc_local((3,), "int64"),
                cycles=T.alloc_local((len(COUNTERS),), "int64"),
                work=work,
                out_ring=out_ring,
                x_col=workspace_view(work, (column_rows, B), "float32"),
                x_pitch=x_pitch,
                narrow=T.alloc_shared((R, B), "int16"),
                x=x,
                hid=hid,
                queries=queries,
                kv_k=kv_k,
                kv_v=kv_v,
                cos=cos,
                sin=sin,
                q_norm=q_norm,
                k_norm=k_norm,
                weights=weights,
                up_weight=up_weight,
                acc=acc,
                down_col=workspace_view(projection, (slab, B), "float32"),
                down_ring=down_ring,
                down_codes=T.alloc_shared((DOWN_ROWS, fq), "uint8"),
                aq=aq,
                sa=sa,
                eps=c.eps,
                sw=T.alloc_shared((B,), "float32"),
                bias=T.alloc_shared((B,), "int32"),
                shift=T.alloc_shared((B,), "int32"),
            )
            batch_rows = T.Select(n < 1024, 512, 1024) if adaptive else tb
            # Gate/up's last conversion frees its raw slots. Down's first raw slot
            # lies outside the converted gate panel when fq >= D, so a worker can
            # fetch its first down panel while its last gate/up tiles run.
            down_panel = (w2_w, w2_s, w * B, weights[fq]) if fq >= D and F >= D else None
            for batch in T.serial(T.ceildiv(n, batch_rows)):
                base = pos0 + batch * batch_rows
                valid = T.min(n - batch * batch_rows, batch_rows)
                for wave in T.serial(T.ceildiv(T.ceildiv(valid, ATT) * ATT - w, workers)):
                    row = T.min(wave * workers + w, tb - 1)
                    token = T.min(T.max(tokens[T.min(batch * batch_rows + row, n - 1)], 0), c.vocab - 1)
                    ew = workspace_view(work, (D,), "int8")
                    erow = workspace_view(work, (D,), "float32", D)
                    T.copy(embed[token, :], ew)
                    for k in T.Parallel(D):
                        erow[k] = T.Cast("float32", ew[k]) * embed_s[token]
                    T.dma_copy(erow, x[row, :])
                    T.dma_wait()
                T.sync_grid()
                for layer in T.serial(L):
                    ai = T.max(0, T.min(kinds[layer, 1], La - 1))
                    ci = T.max(0, T.min(kinds[layer, 1], Lc - 1))
                    if profile:
                        for k in T.unroll(len(COUNTERS)):
                            bf.cycles[k] = T.int64(0)
                        times[batch, layer, w, 0] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
                    quantize(bf, x, 0, op_norm, layer, valid, D, True, workers)
                    boundary(bf, times, batch, layer, w, 1)
                    if kinds[layer, 0] == 1:
                        for wave in T.serial(T.ceildiv(H + 2 * KVH, workers)):
                            head = wave * workers + w
                            if head < H + 2 * KVH:
                                project(
                                    bf,
                                    qkv_w,
                                    qkv_s,
                                    ai,
                                    0,
                                    head * B,
                                    wave,
                                    head + workers < H + 2 * KVH,
                                    (head + workers) * B,
                                    D,
                                    valid,
                                    qkv,
                                    (ai, head, base, valid, H, KVH, max_pos),
                                )
                    else:
                        for wave in T.serial(T.ceildiv(D // B, workers)):
                            col = (wave * workers + w) * B
                            if col < D:
                                bx = workspace_view(work, (tb + 2, B), "float32")
                                taps = T.alloc_shared((3, B), "float32")
                                T.copy(state[ci, :, col : col + B], bx[0:2, :])
                                T.copy(conv_w[ci, :, col : col + B], taps)
                                for which in T.serial(3):
                                    project(
                                        bf,
                                        in_w,
                                        in_s,
                                        ci,
                                        0,
                                        col + (which * 2 % 3) * D,
                                        wave * 3 + which,
                                        (which < 2) | (col + workers * B < D),
                                        T.Select(which < 2, col + ((which + 1) * 2 % 3) * D, col + workers * B),
                                        D,
                                        valid,
                                        convolve,
                                        (which, bx, taps, col),
                                    )
                                T.copy(bx[valid : valid + 2, :], state[ci, :, col : col + B])
                    boundary(bf, times, batch, layer, w, 2)
                    if kinds[layer, 0] == 1:
                        flash(bf, fa, ai, base, valid, H // KVH, KVH, workers, max_pos)
                    boundary(bf, times, batch, layer, w, 3)
                    quantize(bf, hid, 0, op_norm, layer, valid, D, False, workers)
                    boundary(bf, times, batch, layer, w, 4)
                    for wave in T.serial(T.ceildiv(D // B, workers)):
                        col = (wave * workers + w) * B
                        if col < D:
                            project(
                                bf,
                                out_w,
                                out_s,
                                layer,
                                0,
                                col,
                                wave,
                                col + workers * B < D,
                                col + workers * B,
                                D,
                                valid,
                                residual,
                                (wave, valid),
                                True,
                            )
                    boundary(bf, times, batch, layer, w, 5)
                    quantize(bf, x, 0, ffn_norm, layer, valid, D, True, workers)
                    boundary(bf, times, batch, layer, w, 6)
                    for wave in T.serial(T.ceildiv(F // B, workers)):
                        col = (wave * workers + w) * B
                        if col < F:
                            gate_up(bf, w13_w, w13_s, layer, col, wave, valid, D, F, workers, down_panel)
                    boundary(bf, times, batch, layer, w, 7)
                    for stripe in T.serial(T.ceildiv(valid, slab)):
                        # The first stripe's first panel was fetched during gate/up.
                        fetch_first = True if down_panel is None else stripe > 0
                        first = T.min(stripe * slab, tb - slab)
                        count = T.min(valid - first, slab)
                        quantize_down(bf, first, count, slab, parts, fq, workers)
                        wait(bf)
                        T.sync_grid()
                        for wave in T.serial(T.ceildiv(D // B, workers)):
                            col = (wave * workers + w) * B
                            if col < D:
                                down(
                                    bf,
                                    w2_w,
                                    w2_s,
                                    layer,
                                    first,
                                    count,
                                    col,
                                    wave,
                                    col + workers * B < D,
                                    col + workers * B,
                                    slab,
                                    parts,
                                    fq,
                                    fetch_first,
                                )
                        wait(bf)
                        T.sync_grid()
                    record(bf, times, batch, layer, w, 8)

    return prefill_int8
