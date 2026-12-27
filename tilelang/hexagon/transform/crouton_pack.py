"""Pack a contiguous fp32 prefix directly from global memory into fp16 Crouton.

Match after vectorization and before SelectGuardedLoads splits the guard. The
staging buffer may be reused elsewhere, so check liveness before removing a
store. Reuse the existing cs == 1 copier, including its unaligned and odd-row
paths. No change to transposed (rs == 1) packing.
"""

import math
from tvm import arith, tirx
from tvm.tirx.stmt_functor import ir_transform, post_order_visit, substitute
from tilelang.hexagon.transform.merge_broadcast_strips import _is_op, _uses

COPY = "tl.hexagon_crouton_copy"
PTR = "tirx.tvm_access_ptr"


def _int(n):
    return n.value if isinstance(n, tirx.IntImm) else None


def _copy(stmt):
    if isinstance(stmt, tirx.Evaluate) and _is_op(stmt.value, COPY):
        return stmt.value
    return None


def _flat(buf, dtype, scope):
    return buf.scope() == scope and buf.dtype == dtype and len(buf.shape) == 1 and _int(buf.elem_offset) == 0 and not buf.strides


def _direct_ptr(expr, dtype, access, n):
    if _is_op(expr, PTR):
        t, data, offset, size, mask = expr.args
        if t.dtype == dtype and _int(offset) == 0 and _int(size) == n and _int(mask) == access:
            return data
    return None


def _pure_index(expr):
    """A guard or offset can move only if it reads no memory or mutable state."""
    bad = []

    def check(n):
        if isinstance(n, (tirx.BufferLoad, tirx.Call)):
            bad.append(n)

    post_order_visit(expr, check)
    return not bad


def _match(loop, call, owners, params):
    if not isinstance(loop, tirx.For) or call.args[0].value != "true" or call.args[1].value != "false":
        return None
    _, _, tiles, rt, ct, r0, c0, rows, cols, src, rs, cs = call.args
    rt, ct, r0, c0, r, c = map(_int, (rt, ct, r0, c0, rows, cols))
    if (
        None in (rt, ct, r0, c0, r, c)
        or r <= 0
        or r0 != 0
        or r != rt * 32
        or c0 % 32
        or c0 < 0
        or c0 + c > ct * 32
        or c % 32
        or c <= 0
        or _int(rs) != c
        or _int(cs) != 1
    ):
        return None
    matrix = _direct_ptr(src, "float32", 1, r * c)
    packed = _direct_ptr(tiles, "float16", 2, rt * ct * 1024)
    if matrix in params or packed in params or matrix not in owners or packed not in owners or matrix.same_as(packed):
        return None
    if not _flat(owners[matrix], "float32", "shared.dyn") or _int(owners[matrix].shape[0]) != r * c:
        return None
    if not _flat(owners[packed], "float16", "shared.dyn") or _int(owners[packed].shape[0]) != rt * ct * 1024:
        return None
    if (
        loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED)
        or _int(loop.min) != 0
        or _int(loop.extent) != r * c // 32
        or loop.loop_var.dtype != "int32"
        or loop.annotations
        or loop.thread_binding is not None
        or (loop.step is not None and _int(loop.step) != 1)
    ):
        return None
    i = loop.loop_var
    store = loop.body
    if (
        not isinstance(store, tirx.BufferStore)
        or not store.buffer.data.same_as(matrix)
        or not _flat(store.buffer, "float32", "shared.dyn")
        or _int(store.buffer.shape[0]) != r * c
        or store.predicate is not None
    ):
        return None
    if not _is_op(store.value, "tirx.if_then_else"):
        return None
    cond, load, zero = store.value.args
    if (
        not isinstance(load, tirx.BufferLoad)
        or load.predicate is not None
        or load.buffer.data not in params
        or not _flat(load.buffer, "float32", "global")
        or not isinstance(zero, tirx.Broadcast)
        or not isinstance(zero.value, tirx.FloatImm)
        or zero.value.value != 0
        or math.copysign(1.0, zero.value.value) < 0
    ):
        return None
    dst, idx = store.indices[0], load.indices[0]
    if not all(isinstance(x, tirx.Ramp) and _int(x.lanes) == 32 and _int(x.stride) == 1 for x in (dst, idx)):
        return None
    analyzer = arith.Analyzer()
    proof = analyzer.can_prove_equal

    def origin(expr):
        return analyzer.simplify(substitute(expr, {i: tirx.const(0, "int32")}))

    start = origin(idx.base)
    if not proof(dst.base, i * 32) or not proof(idx.base, start + i * 32):
        return None
    if not isinstance(cond, tirx.LT) or _uses(cond.b, i) or cond.a.dtype != "int32":
        return None
    first = origin(cond.a)
    step = c // 32
    if not proof(cond.a, first + tirx.floordiv(i, step)):
        groups = []
        post_order_visit(cond.a, lambda n: groups.append(_int(n.b)) if isinstance(n, tirx.FloorDiv) and n.a.same_as(i) else None)
        if (
            len(groups) != 1
            or not groups[0]
            or not 0 < groups[0] <= r * c // 32
            or groups[0] % step
            or not proof(cond.a, first + tirx.floordiv(i, groups[0]))
        ):
            return None
        step = groups[0]
    if not _pure_index(cond) or not _pure_index(idx.base):
        return None
    # Simplify may have divided the guard by a common factor (e.g.
    # 64 * b + i // 8 < 900 becomes 16 * b + i // 32 < 225).
    # Widen the subtraction before clamping a dynamic prefix.
    count = analyzer.simplify(
        tirx.Cast("int32", tirx.min(tirx.max((tirx.Cast("int64", cond.b) - tirx.Cast("int64", first)) * (step // (c // 32)), 0), r))
    )
    return matrix, owners[packed], load.buffer, start, count, r, c, ct, c0


def _build(call, info):
    matrix, tiles, x, start, count, r, c, ct, c0 = info
    # A partial pair needs its second lane zeroed. Zero whole pairs first,
    # including that pair, before copying only the live rows.
    q = tirx.Var("pair", "int32")
    j = tirx.Var("tile", "int32")
    first = tirx.floordiv(count, 2)
    pair = first + q
    offset = (tirx.floordiv(pair, 16) * ct + c0 // 32 + j) * 1024 + tirx.floormod(pair, 16) * 64
    clear = tirx.BufferStore(tiles, tirx.Broadcast(tirx.const(0, "float16"), 64), [tirx.Ramp(offset, 1, 64)])
    cols = tirx.For(j, 0, c // 32, tirx.ForKind.UNROLLED, clear)
    pad = tirx.For(q, 0, r // 2 - first, tirx.ForKind.SERIAL, cols)
    args = list(call.args)
    old = args[9]
    args[7] = count
    args[9] = tirx.Call(old.dtype, old.op, [old.args[0], x.data, start, count * c, old.args[4]])
    pack = tirx.Evaluate(tirx.Call(call.dtype, call.op, args))
    return tirx.SeqStmt([pad, tirx.IfThenElse(count > 0, pack, None)])


def _touches(stmt, var):
    hit = []

    def visit(node):
        if (
            isinstance(node, tirx.Var)
            and node.same_as(var)
            or isinstance(node, (tirx.BufferLoad, tirx.BufferStore))
            and node.buffer.data.same_as(var)
        ):
            hit.append(node)

    post_order_visit(stmt, visit)
    return bool(hit)


def _unobserved(body, var, size, candidates):
    # Only flat copies can receive the temporary by address. Reject aliases
    # or opaque pointers even before the producer: a pointer could survive it.
    unsafe = []

    def visit(n):
        # These helpers do not retain pointers. Their reads still count below.
        if _is_op(n, "tl.hexagon_reduce_rows"):
            return n
        if _is_op(n, COPY):
            arg = n.args[9]
            if _is_op(arg, PTR) and arg.args[1].same_as(var):
                return n
        if (isinstance(n, tirx.Var) and n.same_as(var)) or (_is_op(n, "tirx.address_of") and _touches(n, var)):
            unsafe.append(n)
        return None

    ir_transform(body, visit, None, ["tirx.Call", "tirx.Var"])
    if unsafe:
        return False

    seen = set()

    def before(stmt, live):
        """Backward liveness at entry. A producer and its pack form one store."""

        if isinstance(stmt, tirx.SeqStmt):
            skip = False
            for child in reversed(stmt.seq):
                if skip:
                    skip = False
                    continue
                skip = child in candidates
                live = before(child, live)
            return live
        if stmt in candidates:
            seen.add(stmt)
            if live:
                unsafe.append(stmt)
            return live if isinstance(stmt, tirx.IfThenElse) else False
        if isinstance(stmt, tirx.AttrStmt):
            return before(stmt.body, live) or _touches(stmt.value, var)
        if isinstance(stmt, tirx.IfThenElse):
            yes = before(stmt.then_case, live)
            no = before(stmt.else_case, live) if stmt.else_case is not None else live
            return yes or no or _touches(stmt.condition, var)
        if isinstance(stmt, tirx.For):
            # A row can still be read by the next iteration. One propagation
            # suffices because the live state is a single bit.
            entry = before(stmt.body, live)
            if entry and not live:
                before(stmt.body, True)
            return entry or live or _touches(stmt.min, var) or _touches(stmt.extent, var)
        call = _copy(stmt)
        # An unpack that fills the staging buffer kills any prior value.
        if call is not None and call.args[0].value == "false":
            data = _direct_ptr(call.args[9], "float32", 2, size)
            nr, nc = map(_int, call.args[7:9])
            if (
                data is not None
                and data.same_as(var)
                and nr
                and nc
                and nr * nc == size
                and _int(call.args[10]) == nc
                and _int(call.args[11]) == 1
            ):
                return False
        return live or _touches(stmt, var)

    before(body, False)
    return not unsafe and seen == set(candidates)


def forward_padded_packs(mod):
    """Replace adjacent zero-padded producer and pack on v73."""

    def transform(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs else None
        if target is None or target.attrs.get("mcpu") != "hexagonv73":
            return func
        owners = {}
        volatile = []
        params = set(func.params)
        params.update(b.data for b in func.buffer_map.values())

        def gather(node):
            if isinstance(node, tirx.AttrStmt) and node.attr_key == "volatile_scope":
                volatile.append(node)
            if isinstance(node, tirx.AllocBuffer):
                owners[node.buffer.data] = node.buffer

        post_order_visit(func.body, gather)
        if volatile:
            return func
        matches = {}

        def collect(n):
            if isinstance(n, tirx.SeqStmt):
                for prod, copy in zip(n.seq, n.seq[1:]):
                    inner = copy
                    if isinstance(prod, tirx.IfThenElse) and isinstance(copy, tirx.IfThenElse):
                        if (
                            prod.else_case is not None
                            or copy.else_case is not None
                            or not _pure_index(prod.condition)
                            or not _pure_index(copy.condition)
                            or not arith.Analyzer().can_prove_equal(prod.condition, copy.condition)
                        ):
                            continue
                        prod, inner = prod.then_case, copy.then_case
                    call = _copy(inner)
                    if call is not None and (info := _match(prod, call, owners, params)) is not None:
                        matches.setdefault(info[0], {})[copy] = info

        post_order_visit(func.body, collect)
        valid = {}
        for var, items in matches.items():
            if _unobserved(func.body, var, _int(owners[var].shape[0]), items):
                valid.update(items)
        if not valid:
            return func

        def rewrite(seq):
            result = []
            for stmt in seq.seq:
                if stmt in valid:
                    if isinstance(stmt, tirx.IfThenElse):
                        result[-1] = tirx.IfThenElse(stmt.condition, _build(stmt.then_case.value, valid[stmt]), None)
                    else:
                        result[-1] = _build(stmt.value, valid[stmt])
                else:
                    result.append(stmt)
            if len(result) != len(seq.seq):
                return tirx.SeqStmt(result)
            return None

        return func.with_body(ir_transform(func.body, None, rewrite, ["tirx.SeqStmt"]))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.DirectPack")(mod)
