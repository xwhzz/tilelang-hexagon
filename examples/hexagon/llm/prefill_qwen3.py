"""Sliced Q4/W8A8 prefill for Qwen3.

A worker owns all input slices of a 128-wide head, a gate/up pair or
one residual column block. A converted panel serves the entire token
batch, including the down projection which revisits the residual columns
once per pair of input slices.
"""

from types import SimpleNamespace

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

from prefill_int8 import (
    ATT,
    B,
    COUNTERS,
    EPILOGUE,
    GEMM,
    OUTLINE,
    QUANTIZE,
    R,
    WEIGHT_WAIT,
    activation_code,
    fetch_panel,
    finish,
    gemm_chunk,
    hidden_peaks,
    prepare,
    quant_multipliers,
    quantize_hidden,
    start,
    wait,
    weight_tile,
    workspace_view,
)

# The grid retains two slices of quantized activations. Four converted
# panels, the two packed DMA slots and conversion factors take 652 KiB.
# Four independent int16 outputs need 32 KiB. Keep them private for
# HMX requantization fusion. The other 864 KiB overlay the phases.
PRIVATE_BYTES = (896 - 32) * 1024
EPILOGUE_OFFSET = 652 * 1024


def schedule(c, shapes, tb, workers):
    """Check the slice pairs and VTCM budget before tracing a stage."""
    if tb not in (128, 256, 512, 1024) or workers not in (4, 6) or (workers == 6 and tb > 512):
        raise ValueError("Qwen3 prefill needs 4 or 6 workers and 128/256/512/1024 rows (at most 512 on 6 workers)")
    if c.heads > 4 * c.kv_heads:
        raise ValueError("Qwen3 prefill supports up to four query heads per KV head")
    d, f = min(c.dim, 2048), min(c.ff, 2048)
    parts, down = c.dim // d, c.ff // f
    if parts not in (1, 2) or down not in (1, 2, 4, 6):
        raise ValueError("expected one or two D slices and one or paired down slices up to six")
    for key in ("attn.qkv", "out_proj", "ffn.w13", "ffn.w2"):
        if shapes[key][-1] != (f if key == "ffn.w2" else d):
            raise ValueError(f"unexpected slice width for {key}")
    return SimpleNamespace(tb=tb, workers=workers, d=d, f=f, parts=parts, pair=min(2, down), passes=max(1, down // 2))


def _panels(work, width):
    tile = weight_tile(work, 0, width)
    offset = (2 * B + 6) * width
    weights = [tile.w] + [workspace_view(work, (B, width), "int8", offset + i * B * width) for i in range(3)]
    return SimpleNamespace(tile=tile, w=weights)


def buffers(plan, w, x, hid, partial, eps, profile):
    width = max(plan.d, plan.f)
    work = T.alloc_shared((PRIVATE_BYTES,), "uint8", align=2048)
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
        panels={k: _panels(work, k) for k in sorted({plan.d, plan.f})},
        sw=[T.alloc_shared((B,), "float32") for _ in range(4)],
        bias=[T.alloc_shared((B,), "int32") for _ in range(4)],
        shift=[T.alloc_shared((B,), "int32") for _ in range(4)],
        narrow=[T.alloc_shared((R, B), "int16") for _ in range(4)],
        acc=workspace_view(work, (R, B), "float32", EPILOGUE_OFFSET),
        residual=workspace_view(work, (R, B), "float32", EPILOGUE_OFFSET + R * B * 4),
        eps=eps,
        x=x,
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
        first = bf.worker * n
        T.dma_copy(src[first : first + n, col : col + width], ring[0, :, :])
    for wave in T.serial(waves):
        row = T.min((wave * nw + bf.worker) * n, bf.plan.tb - n)
        slot = wave % 2
        if wave + 1 < waves:
            after = T.min(row + nw * n, bf.plan.tb - n)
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
                for i, k in T.Parallel(n, K, annotations={OUTLINE: 1}):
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
    out = workspace_view(bf.work, (R, B), "float16", EPILOGUE_OFFSET)
    wait(bf)
    for i in T.serial(R, annotations={"hexagon.unroll_count": 2, OUTLINE: 1}):
        for j in T.Parallel(B):
            g = T.Cast("float16", pair_sum(bf, row, 0, i, j))
            u = T.Cast("float16", pair_sum(bf, row, 1, i, j))
            out[i, j] = (g * T.sigmoid(g)) * u
    T.dma_copy(out, bf.hid[row : row + R, col : col + B])


@T.macro
def gate_up(bf, W, S, layer, valid):
    F = int(W.shape[2]) // 2
    nw = bf.plan.workers
    for wave in T.serial(T.ceildiv(F // B, nw)):
        col = (wave * nw + bf.worker) * B
        if col < F:
            project(bf, W, S, layer, 0, T.min(col, F - B), F, bf.plan.parts, valid, gate_chunk, ())
        if wave % 4 == 3:
            T.sync_grid()


@T.macro
def add_chunk(bf, row, col, step, down: bool):
    # O starts with the residual. Down starts with slice zero, carries the
    # FP32 sum between passes in DDR, then adds the residual exactly once.
    acc = bf.acc
    x = bf.residual
    last = step == bf.plan.passes - 1 if down else True
    parts = bf.plan.pair if down else bf.plan.parts
    if down and step > 0:
        T.dma_copy(bf.partial[row : row + R, col : col + B], acc)
    if last:
        T.dma_copy(bf.x[row : row + R, col : col + B], x)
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
        T.dma_copy(acc, bf.x[row : row + R, col : col + B])
    else:
        T.dma_copy(acc, bf.partial[row : row + R, col : col + B])


@T.macro
def residual_columns(bf, W, S, layer, valid, step, down: bool):
    D = int(W.shape[2])
    nw = bf.plan.workers
    parts = bf.plan.pair if down else bf.plan.parts
    for wave in T.serial(T.ceildiv(D // B, nw)):
        col = (wave * nw + bf.worker) * B
        if col < D:
            project(bf, W, S, layer, step * parts, T.min(col, D - B), 0, parts, valid, add_chunk, (step, down))
        if wave % 8 == 7:
            T.sync_grid()


@T.macro
def down_projection(bf, W, S, layer, valid):
    for step in T.serial(bf.plan.passes):
        pack_rows(bf, bf.hid, step * bf.plan.pair * bf.plan.f, None, layer, valid, bf.plan.pair, bf.plan.f, False)
        T.sync_grid()
        residual_columns(bf, W, S, layer, valid, step, True)
        T.sync_grid()
