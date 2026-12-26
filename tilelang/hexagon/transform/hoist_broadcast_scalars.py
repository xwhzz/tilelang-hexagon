"""Hoist invariant broadcast scalars and scalar trigonometry.

A map often broadcasts a scalar that its loop does not change: the row's scale
of a quantizer, ``(half)rec[i]`` in a loop over the vectors of row i. Printed
inside the loop, the scalar is reloaded from VTCM and recomputed for every
vector: LLVM cannot tell the scalar's buffer from the vectors the loop stores,
and a conversion to half is a library call, which also spills every live
vector register. Such a loop over 8 x 2048 fp16 values took 105 cycles a
vector on the v79 simulator, and 37 with the scalar bound before the loop.

The pass binds each broadcast scalar of a serial loop that does not depend on
the loop and reads only buffers that the loop provably does not write
(``BufferRegions``) to a variable before the loop. The scalar is evaluated
once, with the same operations, so the results do not change. The same
proof lets us move scalar sine and cosine calculations over invariant
loads out of a loop. They are pure calls in TIR, even though the C compiler
may assume they write errno.
"""

from tvm import tirx
from tvm.tirx.stmt_functor import post_order_visit, ir_transform
from tilelang.ir import get_stmt_span, stamp_stmt_spans

from .buffer_regions import BufferRegions

tvm_float = 2  # DLDataTypeCode kDLFloat


def call_effect(call):
    """The TIR call effect kind of a call: 1 pure, 2 reads state, more writes."""
    try:
        kind = call.op.get_attr("TCallEffectKind")
    except Exception:  # noqa: BLE001 - a GlobalVar or an op without the attribute
        return 4
    return 4 if kind is None else int(kind)


def accessed_buffers(node):
    """(stores, loads, calls): the buffers a statement or expression stores and
    loads, and its calls. A buffer whose address a call takes is both."""
    stores, loads, calls = [], [], []

    def visit(n):
        if isinstance(n, tirx.BufferStore):
            stores.append(n.buffer)
        elif isinstance(n, tirx.BufferLoad):
            loads.append(n.buffer)
        elif isinstance(n, tirx.Call):
            calls.append(n)
            if getattr(n.op, "name", "") == "tirx.address_of" and isinstance(n.args[0], tirx.BufferLoad):
                stores.append(n.args[0].buffer)

    post_order_visit(node, visit)
    return stores, loads, calls


def defined_vars(stmt):
    defined = set()

    def visit(n):
        if isinstance(n, tirx.For):
            defined.add(n.loop_var)
        elif isinstance(n, (tirx.Bind, tirx.Let)):
            defined.add(n.var)

    post_order_visit(stmt, visit)
    return defined


def uses_any(expr, variables):
    found = []
    post_order_visit(expr, lambda n: found.append(n) if isinstance(n, tirx.Var) and n in variables else None)
    return bool(found)


def _trig(op):
    return (
        isinstance(op, tirx.Call)
        and op.dtype == "float32"
        and getattr(op.op, "name", "") == "tirx.call_pure_extern"
        and len(op.args) == 2
        and getattr(op.args[0], "value", None) in ("sinf", "cosf")
    )


@tirx.functor.mutator
class _Hoister(tirx.PyStmtExprMutator):
    def __init__(self, regions):
        super().__init__()
        self.regions = regions
        self.volatile = 0

    def visit_bind_(self, op):
        self.regions.bind(op.var, op.value)
        return op

    def visit_attr_stmt_(self, op):
        volatile = op.attr_key in ("volatile_scope", "pragma_volatile")
        self.volatile += volatile
        try:
            body = self.visit_stmt(op.body)
        finally:
            self.volatile -= volatile
        if body.same_as(op.body):
            return op
        return tirx.AttrStmt(op.node, op.attr_key, op.value, body)

    def _candidates(self, loop):
        written, _, calls = accessed_buffers(loop.body)
        if any(call_effect(c) > 2 for c in calls):
            return []
        inner = defined_vars(loop.body) | {loop.loop_var}
        # Conditional code stays conditional: an unexecuted branch, or a
        # nested loop that may run no iteration, may index out of bounds.
        guarded = []

        def mark(n):
            conditional = isinstance(n, tirx.IfThenElse) or (isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.if_then_else")
            maybe_empty = isinstance(n, tirx.For) and not (isinstance(n.extent, tirx.IntImm) and n.extent.value > 0)
            if conditional or maybe_empty:
                post_order_visit(n, lambda m: guarded.append(m) if isinstance(m, tirx.Broadcast) or _trig(m) else None)
            elif isinstance(n, (tirx.While, tirx.And, tirx.Or, tirx.Select)) or (
                isinstance(n, tirx.AttrStmt) and n.attr_key in ("volatile_scope", "pragma_volatile")
            ):
                post_order_visit(n, lambda m: guarded.append(m) if _trig(m) else None)

        post_order_visit(loop.body, mark)
        found = []

        def visit(n):
            if isinstance(n, tirx.Broadcast) and n.value.dtype.lanes == 1:
                value = n.value
            elif _trig(n):
                value = n
            else:
                return
            if any(n.same_as(g) for g in guarded):
                return
            if isinstance(value, (tirx.Var, tirx.IntImm, tirx.FloatImm, tirx.StringImm)):
                return
            if uses_any(value, inner):
                return
            _, loads, value_calls = accessed_buffers(value)
            if not loads or any(call_effect(c) > 1 for c in value_calls):
                return
            if not all(self.regions.disjoint(r, w) for r in loads for w in written):
                return
            value = _hoisted_part(value)
            if not any(tirx.analysis.expr_deep_equal(value, v) for v in found):
                found.append(value)

        post_order_visit(loop.body, visit)
        return found

    def visit_for_(self, op):
        body = self.visit_stmt(op.body)
        loop = (
            op
            if body.same_as(op.body)
            else tirx.For(op.loop_var, op.min, op.extent, op.kind, body, op.thread_binding, op.annotations, op.step)
        )
        if self.volatile or loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED):
            return loop
        # The loop must run: its scalars are then evaluated at least once.
        if not isinstance(loop.extent, tirx.IntImm) or loop.extent.value < 2:
            return loop
        values = self._candidates(loop)
        if not values:
            return loop
        variables = [tirx.Var("scalar", v.dtype) for v in values]
        body = ir_transform(loop.body, _replace(values, variables), None, ["tirx.Call", "tirx.Broadcast"])
        result = tirx.For(loop.loop_var, loop.min, loop.extent, loop.kind, body, loop.thread_binding, loop.annotations, loop.step)
        stamp_stmt_spans(result, get_stmt_span(loop))
        binds = [tirx.Bind(var, value) for var, value in zip(variables, values)]
        return tirx.SeqStmt([*binds, result])


def _replace(values, variables):
    pairs = list(zip(values, variables))

    def replace(op):
        if _trig(op):
            for value, var in pairs:
                if tirx.analysis.expr_deep_equal(op, value):
                    return var
        if isinstance(op, tirx.Broadcast):
            scalar = op.value
            part = _hoisted_part(scalar)
            for value, var in pairs:
                if tirx.analysis.expr_deep_equal(scalar, value):
                    return tirx.Broadcast(var, op.lanes)
                if not part.same_as(scalar) and tirx.analysis.expr_deep_equal(part, value):
                    return tirx.Broadcast(tirx.Cast(scalar.dtype, var), op.lanes)
            return op
        return None

    return replace


def _hoisted_part(value):
    """The part of a broadcast scalar to bind before the loop. A widening
    float cast stays in the loop, next to its use: hexagon-clang 19's widening
    vector float pass crashes on a splat of an fpext from another block
    (a (float)half scalar times a half vector widened to float)."""
    if (
        isinstance(value, tirx.Cast)
        and value.dtype.type_code == tvm_float
        and value.value.dtype.type_code == tvm_float
        and value.dtype.bits > value.value.dtype.bits
    ):
        return value.value
    return value


def HoistBroadcastScalars():
    """Bind the loop-invariant broadcast scalars of serial loops before them.

    Runs after the VTCM arena is laid out, when ``BufferRegions`` can prove
    which buffers a loop does not write.
    """

    def transform(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if target is None or target.kind.name != "hexagon":
            return func
        regions = BufferRegions(func)
        return func.with_body(_Hoister(regions).visit_stmt(func.body))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.HoistBroadcastScalars")
