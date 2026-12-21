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

from model import is_lfm2
from prefill import BLOCK, KEYS, LOG2E, flash_kv_head, flash_stamp, normalize_flash_head

B = R = 64
ATT = 128
# Compute nests that spill in the worker's lambda print as functions of their
# own (hexagon.outline): each then gets its own register allocation.
OUTLINE = "hexagon.outline"
DOWN_ROWS = 4
GATE_ROWS = ATT
PHASES = ("operator norm", "conv or QKV", "attention", "operator quant", "out + residual", "FFN norm", "gate/up", "down + residual")

COUNTERS = (
    "weight submit",
    "weight wait",
    "prepare",
    "GEMM",
    "epilogue",
    "I/O wait",
    "quantize",
    "FP16 chunks",
    "FP32 chunks",
    "gate map",
    "hidden peak",
    "hidden submit",
    "gate slot wait",
    "QK GEMM",
    "softmax",
    "PV GEMM",
    "attention wait",
)
WEIGHT_SUBMIT, WEIGHT_WAIT, PREPARE, GEMM, EPILOGUE, IO_WAIT, QUANTIZE = range(7)
FAST_CHUNKS, FALLBACK_CHUNKS, GATE_MAP, HIDDEN_PEAK, HIDDEN_SUBMIT, GATE_WAIT = range(7, 13)

PROFILE_WORDS = len(PHASES) + 1 + len(PHASES) * len(COUNTERS)


@T.macro
def start(bf, slot: int):
    if bf.profile:
        bf.start[slot] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))


@T.macro
def finish(bf, slot: int, counter: int):
    if bf.profile:
        end = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
        bf.cycles[counter] += end - bf.start[slot]


@T.macro
def wait(bf, pending: int = 0, counter: int = IO_WAIT):
    start(bf, 1)
    T.dma_wait(pending)
    finish(bf, 1, counter)


def profile_batches(n, tb, adaptive):
    """Capacity for any prefill of up to n tokens, including two short batches."""
    count = -(-n // tb)
    return max(count, -(-min(n, 1023) // 512)) if adaptive else count


def workspace_view(storage, shape, dtype, offset=0):
    """A typed view into a worker's phase-local VTCM allocation."""
    bits = {"int4": 4, "int8": 8, "int16": 16, "uint8": 8, "float16": 16, "float32": 32}[dtype]
    size = (bits * math.prod(shape) + 7) // 8
    assert offset % 128 == 0 and offset + size <= int(storage.shape[0])
    addr = T.handle_add_byte_offset(T.address_of(storage[0]), offset)
    return T.make_tensor_from_addr(addr, shape, dtype, storage_scope="shared.dyn")


@T.macro
def quant_multipliers(den, result, extra: int):
    """FP32 quotient refinement on a normalized positive row maximum."""
    lanes = int(result.shape[0])
    m = T.alloc_shared((lanes,), "float32")
    mbits = T.view(m, dtype="uint32")
    dbits = T.view(den, dtype="uint32")
    qbits = T.view(result, dtype="uint32")
    for i in T.Parallel(lanes):
        mbits[i] = (dbits[i] & T.uint32(0x7FFFFF)) | T.uint32(0x3F800000)
    for i in T.Parallel(lanes):
        # Split each operand into exactly representable FP32 digits. The
        # products in the quotient residual use at most 24 significant bits.
        d = T.Cast("float32", T.Cast("int32", m[i] * T.float32(2048))) * T.float32(1 / 2048)
        # Bias fast division upward by less than a digit. Its product with d
        # is exact, so the comparison recovers floor(2032/d) on either target.
        digit = T.Cast("float32", T.Cast("int32", T.float32(2032) / d + T.float32(0.125)))
        h = (digit - T.Select(digit * d > T.float32(2032), T.float32(1), T.float32(0))) * T.float32(1 / 16)
        rem = (T.float32(127) - h * d) - h * (m[i] - d)
        inv = h * T.float32(1 / 127)
        result[i] = h + rem * (inv * (T.float32(2) - m[i] * inv))
    for i in T.Parallel(lanes):
        # Restore the denominator's exponent and the power-of-two numerator
        # scale. Every subnormal denominator overflows for these numerators.
        exponent = T.uint32(127 + extra) - (dbits[i] >> 23)
        qbits[i] = T.min(qbits[i] + (exponent << 23), T.uint32(0x7F800000))


def weight_tile(work, offset, K):
    # Both raw slots and the paired int8 panel stay live while preparing weights.
    panel = B * K
    return SimpleNamespace(
        w=workspace_view(work, (B, K), "int8", offset),
        raw=workspace_view(work, (2, B, K), "int4", offset + panel),
        groups=workspace_view(work, (2, K // 64, B), "float16", offset + 2 * panel),
        factor=workspace_view(work, (K // 64, B), "int16", offset + 2 * panel + 4 * K),
    )


@T.macro
def fetch_panel(bf, W, S, layer, part, col, tile, slot):
    start(bf, 0)
    block = T.min(T.max(col // B, 0), int(W.shape[2]) // B - 1)
    T.dma_copy(W[layer, part, block * B : (block + 1) * B, :], tile.raw[slot, :, :])
    T.dma_copy(S[layer, part, block // 2, :, block % 2 * B : (block % 2 + 1) * B], tile.groups[slot, :, :])
    finish(bf, 0, WEIGHT_SUBMIT)


@T.macro
def prepare(bf, tile, slot, weight, scale, bias, shift, K: int, outline: bool = True):
    """Convert the resident panel while DMA fills the other raw slot."""
    start(bf, 0)
    bits = T.view(tile.groups, dtype="uint16")
    magnitude = T.view(tile.factor, dtype="uint16")
    maxima = T.alloc_shared((B,), "uint16")
    half_max = T.view(maxima, dtype="float16")
    reciprocal = T.alloc_shared((B,), "float32")
    factor = tile.factor
    for g, j in T.Parallel(K // 64, B):
        magnitude[g, j] = bits[slot, g, j] & T.uint16(0x7FFF)
    T.reduce_max(magnitude, maxima, dim=0)
    den = T.alloc_shared((B,), "float32")
    for j in T.Parallel(B):
        maximum = T.Cast("float32", half_max[j])
        scale[j] = maximum
        den[j] = T.max(maximum, T.float32(1e-30))
    quant_multipliers(den, reciprocal, 5)
    for g, j in T.Parallel(K // 64, B):
        v = T.Cast("float32", tile.groups[slot, g, j]) * reciprocal[j]
        factor[g, j] = T.Cast("int16", v + T.Select(v < 0, T.float32(-0.5), T.float32(0.5)))
    for j, k in T.Parallel(B, K, annotations={OUTLINE: 1} if outline else None):
        weight[j, k] = T.Cast("int8", (T.Cast("int16", tile.raw[slot, j, k]) * factor[k // 64, j] + T.int16(128)) >> 8)
    sums = T.alloc_shared((B,), "int32")
    l1 = T.alloc_shared((B,), "int32")
    T.reduce_sum(weight, sums, dim=1)
    T.reduce_abssum(weight, l1, dim=1)
    T.copy(l1, den)
    exponent = T.view(den, dtype="int32")
    for j in T.Parallel(B):
        # L1 is exactly representable in FP32 (K <= 2048). Its biased
        # exponent minus 134 is bit_length(128 * L1) - 15.
        p = T.max((exponent[j] >> 23) - 134, 0)
        shift[j] = p
        bias[j] = ((1 << p) >> 1) - 128 * sums[j]
        scale[j] = (scale[j] * T.Cast("float32", 1 << p)) * T.float32(8 / 127)

    finish(bf, 0, PREPARE)


def second_residual_slot(bf, valid):
    # The adaptive arena can hold two 512-row spans or one 1024-row span.
    return True if bf.x_pitch == int(bf.x.shape[0]) else valid <= bf.x_pitch


@T.macro
def copy_residual(bf, tile, first, col, offset, rows: int, store: bool):
    base = T.min(offset, int(tile.shape[0]) - rows)
    if store:
        T.dma_copy(tile[base : base + rows, :], bf.x[first : first + rows, col : col + B])
    else:
        T.dma_copy(bf.x[first : first + rows, col : col + B], tile[base : base + rows, :])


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
def gemm_chunk(aq, row, weight, narrow, bias, shift, K: int):
    acc = T.alloc_shared((R, B), "int32")
    T.gemm(aq[row : row + R, :K], weight, acc, transpose_B=True, clear_accum=True)
    for i, j in T.Parallel(R, B):
        narrow[i, j] = T.Cast("int16", (acc[i, j] + bias[j]) >> shift[j])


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


def activation_code(value, dtype, integer):
    rounded = T.Cast(integer, value + T.Select(value < 0, T.Cast(dtype, -0.5), T.Cast(dtype, 0.5)))
    return T.Cast("uint8", T.min(T.max(rounded, T.Cast(integer, -127)), T.Cast(integer, 127)) + T.Cast(integer, 128))


@T.macro
def quantize_hidden(ring, slot, rec, qrows, off=0, scale_stride=1, scale_col=0):
    # The row loop reads its multipliers as scalars. Read them from local
    # copies: a scalar load of VTCM waits for the vector stores that wrote it.
    # The half multipliers convert in one register: a scalar conversion is a
    # library call, which also spills the vectors of the row loop.
    n = int(rec.shape[0])
    assert 64 % n == 0 or n % 64 == 0
    lanes = -(-n // 64) * 64
    mult = T.alloc_local((n,), "float32")
    hmult = T.alloc_local((lanes,), "float16")
    for i in T.vectorized(n):
        mult[i] = rec[i]
    for i in T.vectorized(lanes):
        # Finite for every row. Only the rows of multipliers <= 65504 read it.
        hmult[i] = T.Cast("float16", T.min(rec[i % n], T.float32(65504)))
    for i in T.serial(int(qrows.shape[0]), annotations={OUTLINE: 1}):
        # The peak is taken from the same half row. Its largest
        # scaled magnitude is at most 127 plus half rounding error.
        if mult[i * scale_stride + scale_col] <= T.float32(65504):
            for k in T.Parallel(int(qrows.shape[1])):
                v = ring[slot, i, off + k] * hmult[i * scale_stride + scale_col]
                qrows[i, k] = activation_code(v, "float16", "int16")
        else:
            for k in T.Parallel(int(qrows.shape[1])):
                v = T.Cast("float32", ring[slot, i, off + k]) * mult[i * scale_stride + scale_col]
                qrows[i, k] = activation_code(v, "float32", "int32")


@T.macro
def hidden_peaks(bf, ring, slot, stats, rows: int, parts: int, K: int):
    # Each row/slice is contiguous in the DMA input. Take its maximum before
    # coding. A constant byte offset keeps each side of the ring contiguous.
    start(bf, 2)
    for side in list(range(2)):
        if slot == side:
            addr = T.handle_add_byte_offset(T.address_of(ring[0, 0, 0]), side * rows * parts * K * 2)
            slices = T.make_tensor_from_addr(addr, (rows * parts, K), "float16", storage_scope="shared.dyn")
            T.reduce_absmax(slices, stats, dim=1)
    finish(bf, 2, HIDDEN_PEAK)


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
def store_hidden(bf, values, row, col, count: int):
    start(bf, 2)
    T.dma_copy(values, bf.hid[row : row + count, col : col + B])
    finish(bf, 2, HIDDEN_SUBMIT)


@T.macro
def residual(bf, row, dot, step, valid):
    # Leave the column map vectorized while scheduling independent rows together.
    base = T.Select(second_residual_slot(bf, valid), (step % 2) * bf.x_pitch, 0)
    for i in T.serial(R, annotations={"hexagon.unroll_count": 4}):
        for j in T.Parallel(B):
            bf.x_col[base + row + i, j] = bf.x_col[base + row + i, j] + dot(i, j)


@T.macro
def swiglu(gate, up, sa, row, sg, su, result, out_row):
    dtype = sa.dtype
    # Four live FP16 rows can spill an unrounded QFloat product on v79.
    unroll = 2 if dtype == "float16" else 4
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
def gate_epilogue(gate, up, sa, row, sg, su, hg, hu, panel_ok, result, out_row, valid, cycles=None):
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
        swiglu(gate, up, sa, row, sg, su, result, out_row)


@T.macro
def write_gate_chunk(bf, gate, up, sa, row, sg, su, hg, hu, panel_ok, chunk, col, valid):
    start(bf, 0)
    # Two 128-row slots. Both are free after the panel waits. Drain the old
    # slot only when it will be overwritten, keeping the newer write in flight.
    start(bf, 2)
    if chunk % (GATE_ROWS // R) == 0 and chunk >= 2 * (GATE_ROWS // R):
        wait(bf, 1)
    else:
        # Four prefetched weight/scale groups and one older output may remain.
        wait(bf, 5)
    finish(bf, 2, GATE_WAIT)
    out_row = row % (2 * GATE_ROWS)
    start(bf, 2)
    gate_epilogue(gate, up, sa, row, sg, su, hg, hu, panel_ok, bf.out_ring, out_row, valid, bf.cycles if bf.profile else None)
    finish(bf, 2, GATE_MAP)
    if (chunk + 1) % (GATE_ROWS // R) == 0:
        block = chunk // (GATE_ROWS // R)
        first = block * GATE_ROWS
        begin = block % 2 * GATE_ROWS
        store_hidden(bf, bf.out_ring[begin : begin + GATE_ROWS, :], first, col, GATE_ROWS)
    finish(bf, 0, EPILOGUE)


@T.macro
def fetch_first_panel(bf, layer, W, S, col, tile):
    # Workers past the last output column have no panel to fetch.
    if col < int(W.shape[2]):
        fetch_panel(bf, W, S, layer, 0, col, tile, 0)


@T.macro
def gate_up(bf, W, S, layer, col, wave, valid, D: int, F: int, nw: int, then=None):
    """`then` is the next phase's first panel (W, S, column, tile), fetched
    into the free raw slot once this worker's last panels are converted."""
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
    for chunk in T.serial(T.ceildiv(valid, ATT) * (ATT // R)):
        row = chunk * R
        start(bf, 0)
        gemm_chunk(bf.aq, row, tile.w, bf.narrow, bf.bias, bf.shift, D)
        gemm_chunk(bf.aq, row, bf.up_weight, up, bias, shift, D)
        finish(bf, 0, GEMM)
        write_gate_chunk(bf, bf.narrow, up, bf.sa, row, bf.sw, su, hg, hu, panel_ok, chunk, col, valid)


@T.macro
def quantize_down(bf, base, valid, slab: int, parts: int, K: int, nw: int):
    start(bf, 0)
    rows = DOWN_ROWS
    width = parts * K
    ring = bf.down_ring
    codes = bf.down_codes
    stats = T.alloc_shared((rows * parts,), "float32")
    lanes = T.ceildiv(rows * parts, 32) * 32
    den = T.alloc_shared((lanes,), "float32")
    rec = T.alloc_shared((lanes,), "float32")
    groups = T.ceildiv(valid, ATT) * (ATT // rows)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        first = base + bf.worker * rows
        T.dma_copy(bf.hid[first : first + rows, :width], ring[0, :, :])
    for wave in T.serial(waves):
        local = (wave * nw + bf.worker) * rows
        row = base + local
        slot = wave % 2
        if wave + 1 < waves:
            after = row + nw * rows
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
                bf.sa[dst + i] = peaks[i * parts + part] * T.float32(1 / 127)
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
    if which == 0:
        for i in T.serial(R, annotations={"hexagon.unroll_count": 4}):
            for j in T.Parallel(B):
                bx[row + i + 2, j] = dot(i, j)
    elif which == 1:
        for i in T.serial(R, annotations={"hexagon.unroll_count": 4}):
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
                store_hidden(bf, staging[at : at + ATT, :], row, (kvh * group + h) * B, ATT)
        # The next job reuses both query/output staging slots.
        flash_stamp(clock)
        wait(bf)
        flash_stamp(clock, "attention wait")


def make_prefill(c, shapes, tb, max_pos, max_tokens, layers=None, *, workers, profile=False, adaptive=False, target=None):
    """The prefill of `tb`-row token batches on a cooperative grid of
    `workers` programs. LFM2 accepts any worker count from 1 up to the
    DSP capacity. Qwen3 runs a layer range with four or six workers."""
    c.require_device_model(fp16=False)
    if c.model_type == "qwen3":
        from prefill_qwen3 import make_prefill as qwen3_prefill

        if adaptive:
            raise ValueError("Qwen3 uses a fixed batch size per pipeline step")
        return qwen3_prefill(c, shapes, tb, max_pos, max_tokens, layers, workers=workers, profile=profile, target=target)
    if layers is not None:
        raise ValueError("LFM2 W8A8 prefill runs all layers")
    if not is_lfm2(c) or c.head_dim != B or c.heads * B != c.dim or c.heads % c.kv_heads:
        raise ValueError("token-batch prefill requires LFM2 with 64-wide heads")
    if tb <= 0 or tb % ATT or max_pos <= 0 or max_pos % KEYS or max_tokens < 1 or workers < 1:
        raise ValueError("batch and KV capacity must be positive multiples of 128, with at least one worker")
    D, F, H, KVH, L = c.dim, c.ff, c.heads, c.kv_heads, c.layers
    La, Lc = len(c.attention_layers), L - len(c.attention_layers)
    projections = ("conv.in_proj", "attn.qkv", "out_proj", "ffn.w13", "ffn.w2")
    s_in, s_qkv, s_out, s_13, s_2 = (shapes[n] for n in projections)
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

    def scale_shape(s):
        return (*s[:2], s[2] // BLOCK, s[3] // 64, BLOCK)

    for name in projections:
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
