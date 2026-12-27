"""Fuse a full in-place Crouton map with a following fp32 row sum on v73.

MergeBroadcastStrips produces one contiguous run of column tiles per row
tile. Each of the 16 registers in a tile holds two rows interleaved across
32 columns. Interchange column and row-pair loops so one accumulator stays
live, visiting columns in exactly the order used by tl_crouton_row_tree.
Keep the map's store: subsequent consumers still need the fp16 matrix.
"""

from tvm import arith, ir, tirx
from tvm.tirx.stmt_functor import ir_transform, post_order_visit, substitute

from .buffer_regions import BufferRegions
from .hoist_broadcast_scalars import call_effect
from .merge_broadcast_strips import _is_op, _strip


def _int(x):
    return x.value if isinstance(x, tirx.IntImm) else None


def _loop(loop, n):
    return (
        isinstance(loop, tirx.For)
        and loop.loop_var.dtype == "int32"
        and _int(loop.min) == 0
        and _int(loop.extent) == n
        and (loop.step is None or _int(loop.step) == 1)
        and loop.thread_binding is None
        and loop.kind in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED)
        and not loop.annotations
    )


def _local(addr, dtype, size, offset):
    """One full flat allocation in the worker's VTCM arena."""
    if not _is_op(addr, "tirx.address_of"):
        return None
    item = addr.args[0]
    if not isinstance(item, tirx.BufferLoad) or len(item.indices) != 1 or item.predicate is not None:
        return None
    b = item.buffer
    if (
        b.scope() != "shared.dyn"
        or b.dtype != dtype
        or len(b.shape) != 1
        or _int(b.shape[0]) != size
        or b.strides
        or _int(b.elem_offset) != 0
        or not arith.Analyzer().can_prove_equal(item.indices[0], offset)
    ):
        return None
    return b


def _pointwise(store, matrix, base):
    """Every read is of exactly the register being updated, with no side effects."""
    if (
        not isinstance(store, tirx.BufferStore)
        or not store.buffer.same_as(matrix)
        or len(store.indices) != 1
        or store.predicate is not None
        or store.value.dtype != "float16x64"
    ):
        return False
    index = store.indices[0]
    if not (
        isinstance(index, tirx.Ramp)
        and _int(index.stride) == 1
        and _int(index.lanes) == 64
        and arith.Analyzer().can_prove_equal(index.base, base)
    ):
        return False
    read, safe = False, True

    def check(node):
        nonlocal read, safe
        if isinstance(node, tirx.BufferLoad):
            read = True
            if (
                not node.buffer.same_as(matrix)
                or len(node.indices) != 1
                or node.predicate is not None
                or not tirx.analysis.expr_deep_equal(node.indices[0], index)
            ):
                safe = False
        elif isinstance(node, tirx.Call):
            if call_effect(node) > 1 or _is_op(node, "tirx.call_pure_extern") or _is_op(node, "tirx.address_of"):
                safe = False

    post_order_visit(store.value, check)
    return read and safe


def _match(loop, reduction, regions):
    if not isinstance(reduction, tirx.Evaluate) or not _is_op(reduction.value, "tl.hexagon_crouton_reduce"):
        return None
    kind, acc, rows, transposed, dst, src, rt, ct, stride, clear = reduction.value.args
    r, c = _int(rt), _int(ct)
    # Keep separate traversals below the measured v73 width range.
    if (
        kind.value != "TL_REDUCE_SUM"
        or rows.value != "true"
        or transposed.value != "false"
        or acc.dtype != "float32"
        or _int(stride) != 1
        or _int(clear) != 1
        or r is None
        or r <= 0
        or c is None
        or c < 20
        or not _loop(loop, r)
    ):
        return None
    matrix = _local(src, "float16", r * c * 1024, 0)
    sums = _local(dst, "float32", r * 32, 0)
    if matrix is None or sums is None or not regions.disjoint(matrix, sums):
        return None
    strip = _strip(loop)
    if strip is None:
        return None
    single, binds, run = strip
    if not _loop(single, 1) or not _loop(run, c * 16):
        return None
    # The new sum store occurs earlier. It cannot overlap a broadcast
    # source used by a later tile, including views into the same arena.
    for bind in binds:
        _, addr, count = bind.value.args
        broadcast = _local(addr, "float16", r * 32, loop.loop_var * 32)
        if _int(count) != 32 or broadcast is None or not regions.disjoint(matrix, broadcast) or not regions.disjoint(sums, broadcast):
            return None
    if _pointwise(run.body, matrix, loop.loop_var * (c * 1024) + run.loop_var * 64):
        return single, binds, run, sums, c
    return None


def _build(loop, single, binds, run, sums, cols):
    pair = tirx.Var("pair", "int32")
    total = tirx.decl_buffer((64,), "float32", scope="local", name="row_sum")
    parts = tirx.decl_buffer((16 * 32,), "float32", scope="local", name="partial")
    slot = [tirx.Ramp(0, 1, 64)]
    state = tirx.BufferLoad(total, slot)
    init = tirx.BufferStore(total, tirx.Broadcast(tirx.const(0, "float32"), 64), slot)

    # The 32 loaded halfwords repeat twice. Selecting pair (16*col + p)
    # selects pair p, so the broadcast is invariant in the column loop.
    def fixed_lane(expr):
        if _is_op(expr, "tl.hexagon_broadcast_lane") and expr.args[3].same_as(run.loop_var) and expr.args[1].value == "2":
            reg = expr.args[2]
            if (
                _is_op(reg, "tl.hexagon_broadcast_lane")
                and reg.args[1].value == "32"
                and _int(reg.args[3]) == 0
                and reg.dtype == "float16x64"
            ):
                return tirx.Call(expr.dtype, expr.op, [*expr.args[:3], pair])
        return None

    pointwise = ir_transform(run.body, None, fixed_lane, ["tirx.Call"])

    def columns(first, count, unroll):
        col = tirx.Var("column", "int32")
        value = tirx.Var("mapped", "float16x64")
        store = substitute(pointwise, {run.loop_var: (first + col) * 16 + pair})
        accum = tirx.Call("float32x64", ir.Op.get("tl.hexagon_crouton_sum_accumulate"), [state, value])
        body = tirx.SeqStmt(
            [
                tirx.Bind(value, store.value),
                tirx.BufferStore(store.buffer, value, store.indices),
                tirx.BufferStore(total, accum, slot),
            ]
        )
        return tirx.For(col, 0, count, tirx.ForKind.SERIAL, body, annotations={"hexagon.unroll_count": unroll})

    # Keep the unroll factor out of the matching rule. The tail continues
    # the same fp32 sum in column order, without padding or a second merge.
    unroll = 5
    tail = cols % unroll
    main = cols - tail
    visits = [columns(0, main, unroll)]
    if tail:
        visits.append(columns(main, tail, tail))
    merged = tirx.Call("float32x32", ir.Op.get("tl.hexagon_crouton_sum_pair"), [state])
    save = tirx.BufferStore(parts, merged, [tirx.Ramp(pair * 32, 1, 32)])
    pairs = tirx.For(pair, 0, 16, tirx.ForKind.SERIAL, tirx.SeqStmt([tirx.AllocBuffer(total), init, *visits, save]))
    dst = tirx.address_of(tirx.BufferLoad(sums, [loop.loop_var * 32]))
    src = tirx.address_of(tirx.BufferLoad(parts, [0]))
    finish = tirx.Call("handle", ir.Op.get("tl.hexagon_crouton_sum_finish"), [dst, src])
    body = tirx.SeqStmt([*binds, tirx.AllocBuffer(parts), pairs, tirx.Evaluate(finish)])
    strip = tirx.For(single.loop_var, 0, 1, single.kind, body)
    return tirx.For(loop.loop_var, 0, loop.extent, loop.kind, strip)


def fuse_crouton_sums(mod):
    """Move an adjacent clearing row sum into a complete row-broadcast map."""

    def transform(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs else None
        if target is None or target.attrs.get("mcpu") != "hexagonv73":
            return func
        regions = BufferRegions(func)

        def rewrite(seq):
            result = []
            for stmt in seq.seq:
                info = _match(result[-1], stmt, regions) if result else None
                if info is not None:
                    result[-1] = _build(result[-1], *info)
                else:
                    result.append(stmt)
            return tirx.SeqStmt(result) if len(result) < len(seq.seq) else None

        return func.with_body(ir_transform(func.body, None, rewrite, ["tirx.SeqStmt"]))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.FuseCroutonSums")(mod)
