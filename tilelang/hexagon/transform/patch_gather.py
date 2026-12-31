"""Pack a complete dense CHW image into square patches before FlattenBuffer."""

from math import isqrt

from tvm import ir, tirx
from tvm.tirx.stmt_functor import ir_transform

from tilelang.ir import get_stmt_span, stamp_stmt_spans


def _transpose(rows):
    """Transpose K x K chunks. Each stage doubles the rows per register."""
    step = 1
    while step < len(rows):
        # Pair adjacent groups of 'step' rows, splitting each run of
        # consecutive words into its left and right halves.
        half = 32 // (2 * step)
        masks = [[base + i for base in range(start, 64, 2 * half) for i in range(half)] for start in (0, half)]
        pairs = [[rows[j], rows[j + step]] for j in range(len(rows)) if j & step == 0]
        rows = [tirx.Shuffle(pair, mask) for pair in pairs for mask in masks]
        step *= 2
    return rows


def _pack(src, dst, channels, height, width, p, lanes):
    k = lanes // p
    group = tirx.Var("group", "int32")
    across = (width + lanes - 1) // lanes
    plane = height // k * across
    ch = group // plane
    row = group % plane // across
    # Right-align the last group. Only identical stores can overlap, with
    # no intervening readers in this single-store map of distinct buffers.
    col = tirx.min(group % across * k, width // p - k)
    body, rows = [], []
    for j in range(k):
        load = tirx.BufferLoad(src, [ch, row * k + j, tirx.Ramp(col * p, 1, lanes)])
        # Native shuffles accept floating vectors. Move whole words without conversion.
        var = tirx.Var("words", "float32x32")
        body.append(tirx.Bind(var, tirx.reinterpret(var.dtype, load)))
        rows.append(var)
    first = row // (p // k) * (width // p) + col
    offset = ch * (p * p) + row % (p // k) * lanes
    for j, value in enumerate(_transpose(rows)):
        vector = tirx.reinterpret(f"{dst.dtype}x{lanes}", value)
        body.append(tirx.BufferStore(dst, vector, [first + j, tirx.Ramp(offset, 1, lanes)]))
    return tirx.For(group, 0, channels * plane, tirx.ForKind.SERIAL, tirx.SeqStmt(body))


def _dense(buffer, rank):
    return (
        buffer.scope() == "shared.dyn"
        and len(buffer.shape) == rank
        and all(isinstance(d, tirx.IntImm) and d.value > 0 for d in buffer.shape)
        and not buffer.strides
        and not buffer.axis_separators
        and isinstance(buffer.elem_offset, tirx.IntImm)
        and buffer.elem_offset.value == 0
    )


def _rewrite(loop, owned):
    store = loop.body
    if not isinstance(store, tirx.BufferStore) or not isinstance(store.value, tirx.BufferLoad):
        return None
    load, i = store.value, loop.loop_var
    if (
        loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED)
        or loop.annotations
        or loop.thread_binding is not None
        or i.dtype != "int32"
        or not isinstance(loop.min, tirx.IntImm)
        or loop.min.value != 0
        or (loop.step is not None and not (isinstance(loop.step, tirx.IntImm) and loop.step.value == 1))
        or not isinstance(loop.extent, tirx.IntImm)
        or store.predicate is not None
        or load.predicate is not None
    ):
        return None
    src, dst = load.buffer, store.buffer
    lanes = {"float32": 32, "float16": 64, "uint8": 128, "int8": 128}.get(str(src.dtype))
    if not lanes or dst.dtype != src.dtype or src.data.same_as(dst.data) or not _dense(src, 3) or not _dense(dst, 2):
        return None
    for buf in (src, dst):
        alloc = owned.get(buf.data)
        if (
            alloc is None
            or alloc.dtype != buf.dtype
            or not _dense(alloc, len(buf.shape))
            or not ir.structural_equal(alloc.shape, buf.shape)
        ):
            return None
    channels, height, width = (d.value for d in src.shape)
    count = channels * height * width
    if count >= 2**31 or loop.extent.value != count:
        return None
    patches, stride = (d.value for d in dst.shape)
    p = isqrt(stride // channels)
    # K = lanes / P must divide P. Full-register patch rows already vectorize.
    if p not in (8, 16, 32) or p >= lanes or p * p % lanes or height % p or width % p or width < lanes:
        return None
    area = p * p
    if stride != channels * area or patches != height * width // area:
        return None
    band = stride * (width // p)
    # Match the canonical indices exactly, without simplifying away calls.
    channel = i % stride // area if channels > 1 else tirx.IntImm("int32", 0)
    row = i % area // p
    col = i // stride if height == p else i % band // stride
    if height > p:
        row = i // band * p + row
    indices = [i // stride, i % stride, channel, row, col * p + i % p]
    actual = [*store.indices, *load.indices]
    if len(actual) != len(indices) or not all(ir.structural_equal(a, b) for a, b in zip(actual, indices, strict=True)):
        return None
    result = _pack(src, dst, channels, height, width, p, lanes)
    stamp_stmt_spans(result, get_stmt_span(loop))
    return result


def PatchGather():
    """Replace a full shared-to-shared patch gather by HVX permutations."""

    def transform(func, _mod, ctx):
        target = func.attrs.get("target") if func.attrs else None
        if (
            ctx.config.get("tirx.disable_vectorize", False)
            or target is None
            or target.kind.name != "hexagon"
            or str(target.attrs.get("mcpu", "")) not in ("hexagonv73", "hexagonv75", "hexagonv79")
            or not target.attrs.get("supports_unaligned_vector_access", False)
            or int(target.attrs.get("min_vector_bits", 0)) != 1024
            or int(target.attrs.get("max_vector_bits", 0)) != 1024
        ):
            return func
        owned = {}
        volatile = False

        def collect(node):
            nonlocal volatile
            if isinstance(node, tirx.AllocBuffer):
                owned[node.buffer.data] = node.buffer
            elif node.attr_key in ("volatile_scope", "pragma_volatile"):
                volatile = True

        ir_transform(func.body, collect, None, ["tirx.AllocBuffer", "tirx.AttrStmt"])
        if volatile or len(owned) < 2:
            return func
        return func.with_body(ir_transform(func.body, None, lambda loop: _rewrite(loop, owned), ["tirx.For"]))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.PatchGather")
