"""Run the strips of consecutive tiles that broadcast the same rows as one.

A map over Crouton tiles runs a loop over the tiles around a loop over each
tile's 16 row pairs. ``BroadcastFromRegisters`` loads the row pairs' scalars
into a register per tile, and the row loop broadcasts its lane from it. The
column tiles of one row of tiles broadcast the same scalars, so with K of them
the register is loaded K times and the row loop, which LLVM software-pipelines,
runs K times as often as it needs to, each time with its prologue and
epilogue: exp2(s - m[i]) over a 128 x 128 fp16 Crouton matrix took 23 cycles a
register on the v79 simulator, and 21 as one loop per row of tiles.

When the loaded addresses of K consecutive iterations of the tile loop are
equal, and the tile's registers follow the previous tile's in memory, this
pass loads the register once for the K tiles and runs one row loop over their
K x J registers: tile K q + v // J, row pair v % J. The row pair's scalars
come from a register that repeats its J row pairs, broadcast from lane group v
(see _broadcast_periodically). The same registers compute the same values in
the same order.
"""

from tvm import arith, tirx
from tvm.ir import Range
from tvm.tirx.stmt_functor import post_order_visit, substitute


def _strip(loop):
    """(binds, row loop) of a tile loop's body: a loop of one strip that
    loads registers and runs one row loop; or None."""
    body = loop.body
    if not isinstance(body, tirx.For) or not isinstance(body.extent, tirx.IntImm) or body.extent.value != 1:
        return None
    inner = body.body
    stmts = list(inner.seq) if isinstance(inner, tirx.SeqStmt) else [inner]
    binds = stmts[:-1]
    rows = stmts[-1]
    if not binds or not isinstance(rows, tirx.For) or not isinstance(rows.extent, tirx.IntImm):
        return None
    if not isinstance(rows.min, tirx.IntImm) or rows.min.value != 0 or rows.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED):
        return None
    for b in binds:
        if not isinstance(b, tirx.Bind) or not isinstance(b.value, tirx.Call) or getattr(b.value.op, "name", "") != "tl.hexagon_load_lanes":
            return None
    return body, binds, rows


def _uses(expr, var):
    found = []
    post_order_visit(expr, lambda n: found.append(n) if isinstance(n, tirx.Var) and n.same_as(var) else None)
    return bool(found)


def _contiguous(rows, var, tiles, analyzer):
    """Whether every buffer index of the row loop, at tile i + 1 and row 0, is
    its index at tile i and row J: the K tiles' registers form one run."""
    J = rows.extent.value
    ok = [True]

    def visit(n):
        if isinstance(n, (tirx.BufferLoad, tirx.BufferStore)):
            for index in n.indices:
                base = index.base if isinstance(index, tirx.Ramp) else index
                nxt = substitute(base, {var: var + 1, rows.loop_var: tirx.const(0, rows.loop_var.dtype)})
                end = substitute(base, {rows.loop_var: tirx.const(J, rows.loop_var.dtype)})
                if not analyzer.can_prove_equal(nxt, end):
                    ok[0] = False

    post_order_visit(rows.body, visit)
    return ok[0]


@tirx.functor.mutator
class _Merger(tirx.PyStmtExprMutator):
    def __init__(self):
        super().__init__()

    def visit_for_(self, op):
        body = self.visit_stmt(op.body)
        loop = (
            op
            if body.same_as(op.body)
            else tirx.For(op.loop_var, op.min, op.extent, op.kind, body, op.thread_binding, op.annotations, op.step)
        )
        if loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED):
            return loop
        if not isinstance(loop.extent, tirx.IntImm) or not isinstance(loop.min, tirx.IntImm) or loop.min.value != 0:
            return loop
        parts = _strip(loop)
        if parts is None:
            return loop
        strip, binds, rows = parts
        tiles, J = loop.extent.value, rows.extent.value
        var = loop.loop_var
        dtype = var.dtype
        q, r = tirx.Var(var.name + "_q", dtype), tirx.Var(var.name + "_r", dtype)
        for K in range(tiles, 1, -1):
            if tiles % K:
                continue
            analyzer = arith.Analyzer()
            analyzer.bind(q, Range(0, tiles // K))
            analyzer.bind(r, Range(0, K))
            same = all(not _uses(_simplify_expr(substitute(b.value, {var: q * K + r}), analyzer), r) for b in binds)
            if not same:
                continue
            check = arith.Analyzer()
            check.bind(var, Range(0, tiles - 1))
            if not _contiguous(rows, var, tiles, check):
                return loop
            break
        else:
            return loop
        v = tirx.Var(rows.loop_var.name + "_run", dtype)
        inner = arith.Analyzer()
        inner.bind(q, Range(0, tiles // K))
        inner.bind(v, Range(0, K * J))
        tile = q * K + tirx.floordiv(v, J)
        new_binds = [tirx.Bind(b.var, _simplify_expr(substitute(b.value, {var: q * K}), inner)) for b in binds]
        body = _broadcast_periodically(rows.body, binds, rows.loop_var, v, J)
        body = substitute(body, {var: tile, rows.loop_var: tirx.floormod(v, J)})
        body = tirx.stmt_functor.ir_transform(body, None, lambda n: _simplify_indices(n, inner), ["tirx.BufferStore", "tirx.BufferLoad"])
        new_rows = tirx.For(v, rows.min, tirx.const(K * J, dtype), rows.kind, body, rows.thread_binding, rows.annotations, rows.step)
        new_strip = tirx.For(
            strip.loop_var,
            strip.min,
            strip.extent,
            strip.kind,
            tirx.SeqStmt(new_binds + [new_rows]),
            strip.thread_binding,
            strip.annotations,
            strip.step,
        )
        return tirx.For(q, loop.min, tirx.const(tiles // K, dtype), loop.kind, new_strip, loop.thread_binding, loop.annotations, loop.step)


def _is_op(node, name):
    return isinstance(node, tirx.Call) and getattr(node.op, "name", "") == name


def _broadcast_periodically(body, binds, row, v, J):
    """body broadcasting row pair v of a register that repeats its J row
    pairs, instead of row pair v % J of the loaded one: a floormod by a power
    of two prints as a bitwise and, which the DMA load-only proof rejects.

    tl_hvx_broadcast_lane rotates the register by i * G elements, and HVX
    rotates modulo the register, so group i of a register whose groups repeat
    with period J is group i % J. A register of J * G elements whose bytes
    divide the register's repeats them (tl_hvx_broadcast_lane<M, J * G>(x, 0)
    copies the low J * G elements over it, invariant in the loop); one that
    fills it does already."""
    loaded = {b.var: b.value for b in binds}

    def visit(node):
        if not _is_op(node, "tl.hexagon_broadcast_lane") or not node.args[3].same_as(row):
            return None
        reg = node.args[2]
        group = node.args[1]
        group = int(group.value) if isinstance(group, (tirx.StringImm, tirx.IntImm)) else None
        if not isinstance(reg, tirx.Var) or reg not in loaded or group is None:
            return None
        count = loaded[reg].args[2]
        lanes, bits = reg.dtype.lanes, reg.dtype.bits
        size = J * group * bits // 8
        if not isinstance(count, tirx.IntImm) or count.value != J * group or 128 % size or lanes * bits // 8 > 128:
            return None
        if size < 128:
            reg = tirx.Call(reg.dtype, node.op, [tirx.StringImm(str(lanes)), tirx.StringImm(str(J * group)), reg, tirx.const(0, row.dtype)])
        return tirx.Call(node.dtype, node.op, [node.args[0], node.args[1], reg, v])

    return tirx.stmt_functor.ir_transform(body, None, visit, ["tirx.Call"])


def _simplify_expr(expr, analyzer):
    """expr with the indices of its loads simplified (address_of operands)."""
    return tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), None, lambda n: _simplify_indices(n, analyzer), ["tirx.BufferLoad"]).value


def _simplify_indices(node, analyzer):
    def simp(index):
        if isinstance(index, tirx.Ramp):
            return tirx.Ramp(analyzer.simplify(index.base), index.stride, index.lanes)
        return analyzer.simplify(index)

    if isinstance(node, tirx.BufferStore):
        return tirx.BufferStore(node.buffer, node.value, [simp(i) for i in node.indices], node.predicate)
    if isinstance(node, tirx.BufferLoad):
        return tirx.BufferLoad(node.buffer, [simp(i) for i in node.indices], node.predicate)
    return None


def MergeBroadcastStrips():
    """Merge the broadcast strips of consecutive tiles (see the module)."""

    def transform(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if target is None or target.kind.name != "hexagon":
            return func
        return func.with_body(_Merger().visit_stmt(func.body))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.MergeBroadcastStrips")
