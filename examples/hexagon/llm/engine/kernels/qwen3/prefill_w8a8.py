"""Sliced Q4/W8A8 prefill for Qwen3.

A worker owns all input slices of a 128-wide head, a gate/up pair or
one residual column block. A converted panel serves the entire token
batch, including the down projection which revisits the residual columns
once per pair of input slices.
"""

from math import prod
from types import SimpleNamespace

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout
from tilelang.hexagon.target import hexagon_arch

from ...model.config import FULL
from ...weights.panels import TILE
from ...weights.q4_layout import PROJECTIONS, SLICE
from ...weights.w8a8 import SIGMOID_MIN_INPUT
from ..common.attention import KEYS, LOG2E, flash_softmax, flash_stamp, normalize_flash_head
from ..common.gang import gang_barrier
from ..common.kv import POS_BLOCK, kv_layouts, kv_plan
from ..common.profile_prefill import (
    COUNTERS,
    EPILOGUE,
    FALLBACK_CHUNKS,
    GATE_MAP,
    GATE_WAIT,
    GEMM,
    PHASES,
    PROFILE_WORDS,
    QUANTIZE,
    WEIGHT_WAIT,
    finish,
    start,
    wait,
)
from ..common.rope import RopeLayout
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
from .decode_q4 import stage_shapes

HD = 128

# The grid retains two slices of quantized activations. Four converted
# panels, the two packed DMA slots and conversion factors take 652 KiB.
# Four independent int16 outputs need 32 KiB. Keep them private for
# HMX requantization fusion. The other 864 KiB overlay the phases.
PRIVATE_BYTES = (896 - 32) * 1024
EPILOGUE_OFFSET = 652 * 1024
RESULT_OFFSET = EPILOGUE_OFFSET + 8 * R * HD
V_BYTES = 2 * KEYS * HD * 2  # two fp16 slots


def split_v_dma(rows, target):
    """Each V panel spans 32 columns across all positions of all stage layers."""
    # Match CanUse2DDescriptor in hexagon/op/dma.cc. Use the narrow
    # limit if the caller has not fixed the target yet.
    arch = hexagon_arch(target)
    limit = 0xFFFFFF if arch and int(arch[1:]) >= 75 else 0xFFFF
    return rows * TILE * 2 > limit


def schedule(c, shapes, tb, workers):
    """Check the slice pairs and VTCM budget before tracing a stage."""
    if tb not in (128, 256, 512, 1024) or workers not in (4, 6) or (workers == 6 and tb > 512):
        raise ValueError(
            f"Qwen3 prefill requires --workers 4 or 6 and --prefill-rows 128/256/512/1024 "
            f"(at most 512 on 6 workers), got --workers {workers} --prefill-rows {tb}"
        )
    if c.heads > 4 * c.kv_heads:
        raise ValueError("Qwen3 prefill supports up to four query heads per KV head")
    d, f = min(c.dim, SLICE), min(c.ff, SLICE)
    parts, down = c.dim // d, c.ff // f
    if parts * d != c.dim or down * f != c.ff or parts not in (1, 2) or down not in (1, 2, 4, 6):
        raise ValueError("expected one or two D slices and one or paired down slices up to six")
    for key in PROJECTIONS:
        if shapes[key][-1] != (f if key == "ffn.w2" else d):
            raise ValueError(f"unexpected slice width for {key}")
    return SimpleNamespace(tb=tb, workers=workers, d=d, f=f, parts=parts, pair=min(2, down), passes=max(1, down // 2))


def _panels(work, width, count):
    tile = weight_tile(work, 0, width)
    offset = (2 * B + 6) * width
    weights = [tile.w] + [workspace_view(work, (B, width), "int8", offset + i * B * width) for i in range(count - 1)]
    return SimpleNamespace(tile=tile, w=weights)


def buffers(plan, w, x, hid, partial, eps, profile, split_v, x_base, tp, d_col, f_col):
    width = max(plan.d, plan.f)
    # A split V load has its own allocation, carved out of the same budget.
    size = PRIVATE_BYTES - V_BYTES if split_v else PRIVATE_BYTES
    work = T.alloc_shared((size,), "uint8", align=2048)
    return SimpleNamespace(
        plan=plan,
        worker=w,
        profile=profile,
        names=COUNTERS,
        start=T.alloc_local((3,), "int64"),
        cycles=T.alloc_local((len(COUNTERS),), "int64"),
        work=work,
        aq=T.alloc_global((2 * plan.tb, width), "uint8", scope="global.vtcm"),
        sa=T.alloc_global((2 * plan.tb,), "float32", scope="global.vtcm"),
        panels={k: _panels(work, k, plan.parts * 2 if k == plan.d else plan.pair) for k in sorted({plan.d, plan.f})},
        sw=[T.alloc_shared((B,), "float32") for _ in range(4)],
        bias=[T.alloc_shared((B,), "int32") for _ in range(4)],
        shift=[T.alloc_shared((B,), "int32") for _ in range(4)],
        narrow=[T.alloc_shared((R, B), "int16") for _ in range(4)],
        gate_out=workspace_view(work, (R, B), "float16", EPILOGUE_OFFSET),
        acc=workspace_view(work, (R, B), "float32", EPILOGUE_OFFSET),
        residual=workspace_view(work, (R, B), "float32", EPILOGUE_OFFSET + R * B * 4),
        eps=eps,
        x=x,
        x_base=x_base,
        tp=tp,
        d_col=d_col,
        f_col=f_col,
        hid=hid,
        partial=partial,
    )


def layouts(bf, weights):
    result = {v: make_hvx_panel_layout(v) for v in weights}
    result[bf.aq] = make_hmx_activation_layout(bf.aq)
    for p in bf.panels.values():
        result[p.tile.raw] = make_hvx_panel_layout(p.tile.raw)
        for weight in p.w:
            result[weight] = make_hvx_panel_layout(weight, paired=True)
    return result


@T.macro
def pack_rows(bf, src, col, norm, layer, valid, parts: int, K: int, normalize: bool):
    """Full-row RMSNorm before partitioning. Half inputs skip normalization."""
    start(bf, 0)
    n = 8
    nw = bf.plan.workers
    width = parts * K
    # Both ranks gather full rows directly from the shared DMA buffers.
    # Only the residual has multiple slots in a pipelined placement.
    src_base = bf.x_base if normalize else 0
    ring = workspace_view(bf.work, (2, n, width), "float32" if normalize else "float16")
    codes = workspace_view(bf.work, (n, K), "uint8", 12 * n * width)
    if normalize:
        rows = workspace_view(bf.work, (n, width), "float32", 8 * n * width)
        slices = T.view(rows, (n * parts, K))
        weight = workspace_view(bf.work, (width,), "float32", 13 * n * width)
        T.copy(norm[layer, :], weight)
        sums = T.alloc_shared((n,), "float32")
    stats = T.alloc_shared((n * parts,), "float32")
    den = T.alloc_shared((32,), "float32")
    rec = T.alloc_shared((32,), "float32")
    groups = T.ceildiv(valid, ATT) * (ATT // n)
    waves = T.ceildiv(groups - bf.worker, nw)
    if bf.worker < groups:
        first = src_base + bf.worker * n
        T.dma_copy(src[first : first + n, col : col + width], ring[0, :, :])
    for wave in T.serial(waves):
        row = T.min((wave * nw + bf.worker) * n, bf.plan.tb - n)
        slot = wave % 2
        if wave + 1 < waves:
            after = src_base + T.min(row + nw * n, bf.plan.tb - n)
            T.dma_copy(src[after : after + n, col : col + width], ring[1 - slot, :, :])
            wait(bf, 1)
        else:
            wait(bf)
        if normalize:
            for i, k in T.Parallel(n, width):
                rows[i, k] = ring[slot, i, k] * ring[slot, i, k]
            T.reduce_sum(rows, sums, dim=1)
            for i in T.Parallel(32):
                rec[i] = T.rsqrt(sums[i % n] * T.float32(1 / width) + T.float32(bf.eps))
            for i, k in T.Parallel(n, width):
                rows[i, k] = ring[slot, i, k] * rec[i] * weight[k]
            T.reduce_absmax(slices, stats, dim=1)
        else:
            hidden_peaks(bf, ring, slot, stats, n, parts, K)
        for i in T.Parallel(32):
            peak = stats[i % (n * parts)]
            den[i] = T.Select(peak > 0, peak, T.float32(1))
        peaks = T.alloc_local((32,), "float32")
        for i in T.vectorized(32):
            peaks[i] = stats[i % (n * parts)]
        quant_multipliers(den, rec, 0)
        for part in T.serial(parts):
            dst = part * bf.plan.tb + row
            for i in T.serial(n):
                bf.sa[dst + i] = peaks[i * parts + part] * T.float32(1 / 127)
            if normalize:
                # Keep the row loop as a distinct outlined helper. Flattening
                # it into the worker lets the stage cut change whether a v79
                # QFloat product spills before the half-step rounding bias.
                for i in T.serial(n, annotations={OUTLINE: 1}):
                    for k in T.Parallel(K):
                        v = rows[i, part * K + k] * rec[i * parts + part]
                        codes[i, k] = activation_code(v, "float32", "int32")
            else:
                quantize_hidden(ring, slot, rec, codes, part * K, parts, part)
            T.copy(codes, bf.aq[dst : dst + n, :K])
    finish(bf, 0, QUANTIZE)


def term(bf, row, part, panel, i, j):
    return T.Cast("float32", bf.narrow[panel][i, j]) * bf.sa[part * bf.plan.tb + row + i] * bf.sw[panel][j]


def pair_sum(bf, row, which, i, j):
    panel = which * bf.plan.parts
    value = term(bf, row, 0, panel, i, j)
    if bf.plan.parts == 2:
        value = value + term(bf, row, 1, panel + 1, i, j)
    return value


@T.macro
def project(bf, W, S, layer, first, col, stride: int, parts: int, valid, consume, args):
    """Convert one column block (or two separated by stride) across parts."""
    K = int(W.shape[3])
    panel = bf.panels[K]
    count = parts * (2 if stride else 1)
    fetch_panel(bf, W, S, layer, first, col, panel.tile, 0)
    for p in list(range(count)):
        if p + 1 < count:
            fetch_panel(bf, W, S, layer, first + (p + 1) % parts, col + (p + 1) // parts * stride, panel.tile, (p + 1) % 2)
            wait(bf, 2, WEIGHT_WAIT)
        else:
            wait(bf, 0, WEIGHT_WAIT)
        prepare(bf, panel.tile, p % 2, panel.w[p], bf.sw[p], bf.bias[p], bf.shift[p], K)
    for chunk in T.serial(T.min(T.ceildiv(valid, ATT), bf.plan.tb // ATT) * (ATT // R)):
        row = chunk * R
        start(bf, 0)
        for p in list(range(count)):
            gemm_chunk(bf.aq, p % parts * bf.plan.tb + row, panel.w[p], bf.narrow[p], bf.bias[p], bf.shift[p], K)
        finish(bf, 0, GEMM)
        start(bf, 0)
        consume(bf, row, col, *args)
        finish(bf, 0, EPILOGUE)
    wait(bf)


@T.macro
def gate_chunk(bf, row, col):
    out = bf.gate_out
    wait(bf, 0, GATE_WAIT)
    if bf.profile:
        bf.cycles[FALLBACK_CHUNKS] += T.int64(1)
    start(bf, 2)
    for i, j in T.Parallel(R, B, annotations={OUTLINE: 1}):
        g = T.Cast("float16", pair_sum(bf, row, 0, i, j))
        u = T.Cast("float16", pair_sum(bf, row, 1, i, j))
        # The fast half sigmoid floors large negative inputs at
        # 2**-14. Qwen3 has gates near -100 paired with large up
        # values. Flush the subnormal sigmoid tail before multiplying.
        sig = T.if_then_else(g < T.float16(SIGMOID_MIN_INPUT), T.float16(0), T.sigmoid(g))
        out[i, j] = (g * sig) * u
    finish(bf, 2, GATE_MAP)
    store_hidden(bf, out, row, bf.f_col + col, R)


def ready(bf, active=True):
    # On cancellation skip the dependent DMAs and compute. All workers
    # must still reach the same cooperative checkpoints, including idle ones.
    if not bf.tp:
        return active
    ok = T.call_extern("int32", "tl_gang_ok") != 0
    return ok if active is True else T.And(active, ok)


@T.macro
def gate_up(bf, W, S, layer, valid):
    F = int(W.shape[2]) // 2
    nw = bf.plan.workers
    for wave in T.serial(T.ceildiv(F // B, nw)):
        col = (wave * nw + bf.worker) * B
        if ready(bf, col < F):
            project(bf, W, S, layer, 0, T.min(col, F - B), F, bf.plan.parts, valid, gate_chunk, ())
        if wave % 4 == 3:
            T.sync_grid()


@T.macro
def add_chunk(bf, row, col, step, down: bool):
    # O starts with the residual. Down starts with slice zero, carries the
    # FP32 sum between passes in DDR, then adds the residual exactly once.
    acc = bf.acc
    x = bf.residual
    x_row = bf.x_base + row
    # A plain alias renames the original TIR variable. Keep the staged
    # kernel's column and embedding indices unchanged outside TP.
    x_col = bf.d_col + col if bf.tp else T.meta_var(col)
    last = step == bf.plan.passes - 1 if down else True
    parts = bf.plan.pair if down else bf.plan.parts
    if down and step > 0:
        # The previous chunk may still be draining this same accumulator.
        # DMA descriptors are unordered, even on the same worker.
        wait(bf)
        T.dma_copy(bf.partial[row : row + R, col : col + B], acc)
    if last:
        T.dma_copy(bf.x[x_row : x_row + R, x_col : x_col + B], x)
    wait(bf)
    if down:
        if step == 0:
            for i, j in T.Parallel(R, B):
                acc[i, j] = term(bf, row, 0, 0, i, j)
        else:
            for i, j in T.Parallel(R, B):
                acc[i, j] += term(bf, row, 0, 0, i, j)
    else:
        for i, j in T.Parallel(R, B):
            acc[i, j] = x[i, j] + term(bf, row, 0, 0, i, j)
    if parts == 2:
        for i, j in T.Parallel(R, B):
            acc[i, j] += term(bf, row, 1, 1, i, j)
    if last:
        if down:
            for i, j in T.Parallel(R, B):
                acc[i, j] += x[i, j]
        T.dma_copy(acc, bf.x[x_row : x_row + R, x_col : x_col + B])
    else:
        T.dma_copy(acc, bf.partial[row : row + R, col : col + B])


@T.macro
def residual_columns(bf, W, S, layer, valid, step, down: bool):
    D = int(W.shape[2])
    nw = bf.plan.workers
    parts = bf.plan.pair if down else bf.plan.parts
    for wave in T.serial(T.ceildiv(D // B, nw)):
        col = (wave * nw + bf.worker) * B
        if ready(bf, col < D):
            project(bf, W, S, layer, step * parts, T.min(col, D - B), 0, parts, valid, add_chunk, (step, down))
        if wave % 8 == 7:
            T.sync_grid()


@T.macro
def down_projection(bf, W, S, layer, valid):
    for step in T.serial(bf.plan.passes):
        if ready(bf):
            pack_rows(bf, bf.hid, step * bf.plan.pair * bf.plan.f, None, layer, valid, bf.plan.pair, bf.plan.f, False)
        T.sync_grid()
        residual_columns(bf, W, S, layer, valid, step, True)
        T.sync_grid()


@T.macro
def store_valid(cache, head, start, row, valid, values):
    # One worker owns the head. A partial or unaligned tile shares storage
    # with neighbouring positions, so never overwrite padded rows.
    if row + R <= valid:
        # A single writeback per block covers two or three physical tiles.
        T.copy(values, cache[head, start + row : start + row + R, :])
    else:
        for i in T.serial(R):
            if row + i < valid:
                for d in T.Parallel(HD):
                    cache[head, start + row + i, d] = values[i, d]


@T.macro
def head_chunk(bf, row, col, io, layer, base, valid):
    head = col // HD
    H = int(io.queries.shape[0])
    KH = int(io.k.shape[0])
    max_pos = int(io.cos.shape[0])
    offset = EPILOGUE_OFFSET
    values = workspace_view(bf.work, (R, HD), "float32", offset)
    squares = workspace_view(bf.work, (R, HD), "float32", offset + 4 * R * HD)
    result = workspace_view(bf.work, (R, HD), "float16", RESULT_OFFSET)
    for half in list(range(2)):
        for i, j in T.Parallel(R, B):
            values[i, half * B + j] = pair_sum(bf, row, half, i, j)
    # H is a multiple of KH. Use head % KH for the KV index so that
    # layout lowering never forms (H + KH) * layer_rows * HD at 32K.
    if head < H + KH:
        sums = T.alloc_shared((R,), "float32")
        norm = T.alloc_shared((HD,), "float32")
        if head < H:
            T.copy(io.q_norm[layer, :], norm)
        else:
            T.copy(io.k_norm[layer, :], norm)
        for i, d in T.Parallel(R, HD):
            squares[i, d] = values[i, d] * values[i, d]
        T.reduce_sum(squares, sums, dim=1)
        for i in T.Parallel(R):
            sums[i] = T.rsqrt(sums[i] * T.float32(1 / HD) + T.float32(bf.eps))
        for i, d in T.Parallel(R, HD):
            values[i, d] = values[i, d] * sums[i] * norm[d]
        for i, j in T.Parallel(R, B):
            pos = T.min(base + row + i, max_pos - 1)
            co = io.cos[pos, io.span + j]
            si = io.sin[pos, io.span + j]
            lo = values[i, j]
            hi = values[i, B + j]
            scale = T.Select(head < H, T.float32(LOG2E / HD**0.5), T.float32(1))
            result[i, j] = T.Cast("float16", (lo * co - hi * si) * scale)
            result[i, B + j] = T.Cast("float16", (hi * co + lo * si) * scale)
        if head < H:
            T.copy(result, io.queries[head, row : row + R, :])
        else:
            store_valid(io.k, head % KH, layer * max_pos + base, row, valid, result)
    else:
        T.copy(values, result)
        store_valid(io.v, head % KH, layer * max_pos + base, row, valid, result)


@T.macro
def qkv(bf, W, S, layer, valid, base, io):
    heads = int(W.shape[2]) // HD
    nw = bf.plan.workers
    for wave in T.serial(T.ceildiv(heads, nw)):
        head = wave * nw + bf.worker
        if ready(bf, head < heads):
            project(bf, W, S, layer, 0, head * HD, B, bf.plan.parts, valid, head_chunk, (io, layer, base, valid))
        if wave % 4 == 3:
            T.sync_grid()


def flash_workspace(work, group, split_v=False):
    offset = group * ATT * HD * 4

    def half(shape):
        nonlocal offset
        buf = workspace_view(work, shape, "float16", offset)
        offset += 2 * prod(shape)
        return buf

    return SimpleNamespace(
        acc_o=workspace_view(work, (group, ATT, HD), "float32"),
        q=half((group, ATT, HD)),
        k=half((2, KEYS, HD)),
        # A split DMA uses nonzero column offsets. LowerTileOp remaps
        # those through the Crouton layout for allocated buffers. An
        # address-based workspace view would advance just 32 elements
        # per descriptor instead of a whole KEYS x 32 panel.
        v=T.alloc_shared((2, KEYS, HD), "float16", align=2048) if split_v else half((2, KEYS, HD)),
        s=half((ATT, KEYS)),
        p=half((ATT, KEYS)),
        staging=half((2, ATT, HD)),
        m=T.alloc_shared((group, ATT), "float32"),
        ls=T.alloc_shared((group, ATT), "float32"),
        rmax=T.alloc_shared((ATT,), "float32"),
        mh=T.alloc_shared((ATT,), "float16"),
        alpha=T.alloc_shared((ATT,), "float32"),
        rsum=T.alloc_shared((ATT,), "float32"),
    )


@T.macro
def fetch_kv(io, fa, layer, head, block, max_pos: int):
    # Whole Crouton tiles in the stage-local layer. Bound the address for
    # the DMA planner even on speculative iterations.
    at = (layer * (max_pos // KEYS) + T.min(T.max(0, block), max_pos // KEYS - 1)) * KEYS
    T.dma_copy(io.k[head, at : at + KEYS, :], fa.k[block % 2, :, :])
    T.dma_copy(io.v[head, at : at + KEYS, :], fa.v[block % 2, :, :])


@T.macro
def clear_tail(fa, slot, end):
    # Future positions can contain NaN after reuse. The causal mask alone
    # cannot keep 0 * NaN out of PV. Only change the private DMA copy.
    if end < KEYS:
        for i, d in T.Parallel(KEYS, HD):
            fa.v[slot, i, d] = T.if_then_else(i < end, fa.v[slot, i, d], T.float16(0))
            fa.k[slot, i, d] = T.if_then_else(i < end, fa.k[slot, i, d], T.float16(0))


@T.macro
def flash(bf, io, fa, layer, base, valid, group: int, heads: int, max_pos: int):
    nw = bf.plan.workers
    clock = bf if bf.profile else None
    tiles = T.ceildiv(valid, ATT)
    for wave in T.serial(T.ceildiv(heads * tiles, nw)):
        job = wave * nw + T.if_then_else(wave % 2 == 0, bf.worker, nw - 1 - bf.worker)
        row = T.min(T.max(tiles - 1 - job // heads, 0), bf.plan.tb // ATT - 1) * ATT
        kvh = job % heads
        active = ready(bf, job < heads * tiles)
        blocks = T.ceildiv(base + T.min(valid, row + ATT), KEYS)
        if active:
            for h in T.serial(group):
                T.dma_copy(io.queries[kvh * group + h, row : row + ATT, :], fa.q[h, :, :])
            fetch_kv(io, fa, layer, kvh, 0, max_pos)
        # A worker may have no job or a shorter prefix. All workers must
        # reach the same checkpoints, each after complete HMX stores.
        for kb in T.serial(T.ceildiv(base + valid, KEYS)):
            if active and kb < blocks:
                flash_stamp(clock)
                if kb + 1 < blocks:
                    fetch_kv(io, fa, layer, kvh, kb + 1, max_pos)
                    T.dma_wait(2)
                else:
                    T.dma_wait()
                flash_stamp(clock, "attention wait")
                clear_tail(fa, kb % 2, base + valid - kb * KEYS)
                for h in T.serial(group):
                    flash_stamp(clock)
                    T.gemm(fa.q[h, :, :], fa.k[kb % 2, :, :], fa.s, transpose_B=True, clear_accum=True)
                    flash_stamp(clock, "QK GEMM")
                    flash_softmax(fa, h, kb, base + row, ATT, HD, first_block_init=True)
                    flash_stamp(clock, "softmax")
                    T.gemm(fa.p, fa.v[kb % 2, :, :], fa.acc_o[h, :, :], clear_accum=kb == 0)
                    flash_stamp(clock, "PV GEMM")
            if kb % 4 == 3:
                T.sync_grid()
        wait(bf)
        if active:
            for h in T.serial(group):
                flash_stamp(clock)
                normalize_flash_head(fa, h, ATT, HD)
                flash_stamp(clock, "softmax")
                if h >= 2:
                    wait(bf, 1)
                T.copy(fa.acc_o[h, :, :], fa.staging[h % 2, :, :])
                col = bf.d_col + (kvh * group + h) * HD
                T.dma_copy(fa.staging[h % 2, :, :], bf.hid[row : row + ATT, col : col + HD])
        wait(bf)
        T.sync_grid()


def make_prefill(c, shapes, tb, max_pos, max_tokens, layers=None, *, workers, profile=False, target=None, slots=1, tensor_parallel=False):
    """One token batch per pipeline step. Only the first stage embeds.

    Use one residual slot for strict turns or the edge's ring depth for
    overlapping steps. Each stage selects its slot by absolute batch index.
    Pass the compilation target to reuse the workspace for a single 2D
    V transfer. With no target we assume the narrower v73 stride limit.
    """
    tp = tensor_parallel
    if tp and slots != 1:
        raise ValueError("tensor-parallel prefill uses one shared batch")
    if slots < 1:
        raise ValueError("prefill needs at least one residual slot")
    layers = range(c.layers) if layers is None else layers
    sh = stage_shapes(c, shapes, layers, tensor_parallel=tp)
    if not 0 < max_pos <= 40960 or max_pos % POS_BLOCK or max_tokens <= 0:
        raise ValueError("Qwen3 needs a positive token capacity and 256-aligned context up to 40960")
    plan = schedule(c, sh, tb, workers)
    first = layers.start == 0
    ranks = 2 if tp else 1
    D, F, H, KH, L = c.dim, c.ff, c.heads // ranks, c.kv_heads // ranks, len(layers)
    group = H // KH
    rope = RopeLayout(c)
    rows = kv_plan(c, max_pos, layers)[2]
    split_v = split_v_dma(rows, target)
    batches = -(-max_tokens // tb)

    @T.macro
    def boundary(bf, times, batch, layer, index: int, page=None):
        if page is not None:
            gang_barrier(page, bf.worker, None)
        else:
            wait(bf)
            T.sync_grid()
        if profile:
            w = bf.worker
            times[batch, layer, w, index] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
            for k in T.unroll(len(COUNTERS)):
                times[batch, layer, w, len(PHASES) + 1 + (index - 1) * len(COUNTERS) + k] = bf.cycles[k]
                bf.cycles[k] = T.int64(0)

    @T.prim_func
    def prefill(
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
        rope_cos: T.Tensor(rope.shape(max_pos), "float32"),
        rope_sin: T.Tensor(rope.shape(max_pos), "float32"),
        kv_k: T.Tensor((KH, rows, HD), "float16"),
        kv_v: T.Tensor((KH, rows, HD), "float16"),
        x: T.Tensor((slots * tb, D), "float32"),
        hid: T.Tensor((tb, max(D, F)), "float16"),
        partial: T.Tensor((tb, D // ranks), "float32"),
        queries: T.Tensor((H, tb, HD), "float16"),
        times: T.Tensor((batches, L, workers, PROFILE_WORDS) if profile else (1, 1, 1, 1), "int64"),
        tokens: T.Tensor((max_tokens,), "int32"),
        control: T.Tensor((1024,), "int32"),
        rank: T.int32,
        pos0: T.int32,
        n: T.int32,
        batch: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(workers, num_workers=workers, cooperative=True) as w:
            T.annotate_dma_only(x, hid, partial)
            T.annotate_write_through(kv_k, kv_v, queries)
            # Both stages address the same slot for the entire batch. The
            # Session edge protects it through the last consumer DMA wait.
            x_base = batch % slots * tb
            # Project in rank-local coordinates. Scatter each result straight
            # into its global columns while the next chunk runs on HMX.
            member = T.max(0, T.min(rank, 1)) if tp else 0
            page = control if tp else None
            bf = buffers(plan, w, x, hid, partial, c.eps, profile, split_v, x_base, tp, member * (D // ranks), member * (F // ranks))
            io = SimpleNamespace(
                k=kv_k, v=kv_v, queries=queries, cos=rope_cos, sin=rope_sin, span=rope.spans[FULL].start, q_norm=q_norm, k_norm=k_norm
            )
            fa = flash_workspace(bf.work, group, split_v)
            mapping = layouts(bf, (qkv_w, out_w, w13_w, w2_w))
            mapping.update(kv_layouts(kv_k, kv_v))
            mapping.update(kv_layouts(fa.k, fa.v))
            for buf in (fa.s, fa.p, fa.q, queries):
                mapping[buf] = make_hmx_activation_layout(buf)
            T.annotate_layout(mapping)
            base = pos0 + batch * tb
            valid = T.min(n - batch * tb, tb)
            if first:
                ew = workspace_view(bf.work, (D,), "int8")
                erow = workspace_view(bf.work, (D,), "float32", D)
                for wave in T.serial(T.ceildiv(T.ceildiv(valid, ATT) * ATT - w, workers)):
                    row = T.min(wave * workers + w, tb - 1)
                    token = T.min(T.max(tokens[T.min(batch * tb + row, n - 1)], 0), c.vocab - 1)
                    shard = sh["embed"][0]
                    owner = token // shard == member if tp else True
                    if owner:
                        local = token % shard if tp else T.meta_var(token)
                        T.copy(embed[local, :], ew)
                        for k in T.Parallel(D):
                            erow[k] = T.Cast("float32", ew[k]) * embed_s[local]
                        T.dma_copy(erow, x[x_base + row, :])
                    # Keep the queue bounded even when only some rows belong
                    # to this embedding shard. The next row reuses erow.
                    T.dma_wait()
                if tp:
                    gang_barrier(control, w, None)
                else:
                    T.sync_grid()
            # Each gather completes before the next publication. Alternating
            # hid and x keeps either rank from overwriting a peer's input.
            for layer in T.serial(L):
                if profile:
                    for k in T.unroll(len(COUNTERS)):
                        bf.cycles[k] = T.int64(0)
                    times[batch, layer, w, 0] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
                if ready(bf):
                    pack_rows(bf, x, 0, op_norm, layer, valid, plan.parts, plan.d, True)
                boundary(bf, times, batch, layer, 1)
                qkv(bf, qkv_w, qkv_s, layer, valid, base, io)
                boundary(bf, times, batch, layer, 2)
                flash(bf, io, fa, layer, base, valid, group, KH, max_pos)
                boundary(bf, times, batch, layer, 3, page)
                if ready(bf):
                    pack_rows(bf, hid, 0, None, layer, valid, plan.parts, plan.d, False)
                boundary(bf, times, batch, layer, 4)
                residual_columns(bf, out_w, out_s, layer, valid, 0, False)
                boundary(bf, times, batch, layer, 5, page)
                if ready(bf):
                    pack_rows(bf, x, 0, ffn_norm, layer, valid, plan.parts, plan.d, True)
                boundary(bf, times, batch, layer, 6)
                gate_up(bf, w13_w, w13_s, layer, valid)
                boundary(bf, times, batch, layer, 7, page)
                down_projection(bf, w2_w, w2_s, layer, valid)
                boundary(bf, times, batch, layer, 8, page)

    # Reuse the packed loads only inside the integer panel conversion.
    # Changing the arena layout also changes floating-point worker schedules.
    prefill = prefill.with_attr("hexagon.batch_panel_loads", 1)
    # Session compiles the stages in one translation unit. Give their
    # outlined helpers distinct names even when the stage lengths match.
    if tp:
        return prefill.with_attr("global_symbol", "prefill_qwen3_tp")
    # Keep the existing staged ABI without the gang control page and rank.
    params = list(prefill.params)
    page = params[-5]
    del params[-5:-3]
    buf_map = {k: v for k, v in prefill.buffer_map.items() if not k.same_as(page)}
    prefill = type(prefill)(params, prefill.body, prefill.ret_type, buf_map, prefill.attrs)
    role = "first" if first else "last" if layers.stop == c.layers else "middle"
    return prefill.with_attr("global_symbol", f"prefill_qwen3_{role}_{L}")
