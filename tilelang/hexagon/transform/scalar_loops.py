"""Batch independent scalar activations and specialize invariant bounds checks."""

from tvm import IRModule, tirx
from tvm.tirx.stmt_functor import ir_transform, post_order_visit
from tilelang.ir import get_stmt_span, stamp_stmt_spans
from .hoist_broadcast_scalars import call_effect


def _private(body):
    # Vectors can replace scalar results only if the loop cannot
    # observe the intermediate array through another pointer.
    owned = set()
    escaped = set()

    def collect(n):
        if isinstance(n, tirx.AllocBuffer) and n.buffer.scope() == "local":
            owned.add(n.buffer.data)
        if isinstance(n, tirx.Var) and n.dtype == "handle":
            escaped.add(n)
        if isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.address_of" and isinstance(n.args[0], tirx.BufferLoad):
            escaped.add(n.args[0].buffer.data)

    post_order_visit(body, collect)
    return owned - escaped


def _activation(op):
    return (
        isinstance(op, tirx.Call)
        and getattr(op.op, "name", "") in ("tl.hexagon_sigmoid", "tl.hexagon_exp")
        and len(op.args) == 1
        and op.args[0].dtype == "float32"
    )


def _batch(loop, owned):
    v = loop.loop_var
    if loop.kind != tirx.ForKind.SERIAL or loop.annotations or v.dtype != "int32":
        return
    if not (isinstance(loop.min, tirx.IntImm) and loop.min.value == 0 and isinstance(loop.extent, tirx.IntImm) and loop.extent.value >= 32):
        return
    if loop.step is not None and not (isinstance(loop.step, tirx.IntImm) and loop.step.value == 1):
        return
    n = loop.extent.value
    items = list(loop.body.seq) if isinstance(loop.body, tirx.SeqStmt) else [loop.body]
    st = items[-1]
    if not (isinstance(st, tirx.BufferStore) and st.predicate is None and len(st.indices) == 1 and st.indices[0].same_as(v)):
        return
    buf = st.buffer
    op = st.value
    if (
        not isinstance(buf.elem_offset, tirx.IntImm)
        or buf.elem_offset.value != 0
        or buf.scope() != "local"
        or buf.dtype != "float32"
        or len(buf.shape) != 1
        or not isinstance(buf.shape[0], tirx.IntImm)
        or buf.shape[0].value < n
        or buf.strides
        or buf.data not in owned
    ):
        return
    if not _activation(op):
        return
    bad = False

    def inspect(node):
        nonlocal bad
        if (
            isinstance(node, (tirx.BufferStore, tirx.BufferLoad, tirx.AllocBuffer))
            and node.buffer.data.same_as(buf.data)
            and not node.same_as(st)
        ):
            bad = True
        if isinstance(node, (tirx.Evaluate, tirx.While)) or (isinstance(node, tirx.Call) and call_effect(node) > 1):
            bad = True
        if isinstance(node, tirx.Var) and node.same_as(buf.data):
            bad = True

    post_order_visit(loop.body, inspect)
    if bad:
        return
    save = tirx.BufferStore(buf, op.args[0], st.indices)
    body = tirx.SeqStmt([*items[:-1], save]) if len(items) > 1 else save
    result = [tirx.For(v, 0, n, tirx.ForKind.SERIAL, body)]

    def apply(idx, dtype):
        return tirx.BufferStore(buf, tirx.Call(dtype, op.op, [tirx.BufferLoad(buf, [idx])]), [idx])

    k = tirx.Var("chunk", "int32")
    result.append(tirx.For(k, 0, n // 32, tirx.ForKind.SERIAL, apply(tirx.Ramp(k * 32, 1, 32), "float32x32")))
    if n % 32:
        j = tirx.Var("tail", "int32")
        result.append(tirx.For(j, 0, n % 32, tirx.ForKind.SERIAL, apply(n - n % 32 + j, "float32")))
    output = tirx.SeqStmt(result)
    stamp_stmt_spans(output, get_stmt_span(loop))
    return output


def BatchScalarActivations():
    """Delay an independent activation until a full register is available.

    Scalar exp and sigmoid broadcast their argument to every HVX lane.
    Store the input in the private destination, then apply the same
    operation in place to whole vectors followed by a scalar tail.
    """

    def transform(func, _mod, ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if (
            ctx.config.get("tirx.disable_vectorize", False)
            or target is None
            or target.kind.name != "hexagon"
            or int(target.attrs.get("min_vector_bits", 0)) != 1024
            or int(target.attrs.get("max_vector_bits", 0)) != 1024
        ):
            return func
        owned = None

        def candidate(node):
            nonlocal owned
            if isinstance(node, tirx.AttrStmt):
                if node.attr_key in ("volatile_scope", "pragma_volatile"):
                    return node
                return None
            if owned is None:
                # Scan the function for aliases only when a local map
                # could match. Most vector kernels have no such loop.
                last = node.body.seq[-1] if isinstance(node.body, tirx.SeqStmt) else node.body
                if not (isinstance(last, tirx.BufferStore) and _activation(last.value) and last.buffer.scope() == "local"):
                    return None
                owned = _private(func.body)
            return _batch(node, owned)

        return func.with_body(ir_transform(func.body, candidate, None, ["tirx.AttrStmt", "tirx.For"]))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.BatchScalarActivations")


def _bounds(cond, local):
    if isinstance(cond, tirx.And):
        return _bounds(cond.a, local) and _bounds(cond.b, local)
    if not isinstance(cond, (tirx.LE, tirx.LT, tirx.GE, tirx.GT)):
        return False

    def safe(v):
        return isinstance(v, tirx.IntImm) or (isinstance(v, tirx.Var) and v.dtype in ("int32", "int64") and v not in local)

    return safe(cond.a) and safe(cond.b)


def _small(loop):
    return (
        loop.kind == tirx.ForKind.SERIAL
        and not loop.annotations
        and isinstance(loop.min, tirx.IntImm)
        and (loop.step is None or isinstance(loop.step, tirx.IntImm) and loop.step.value == 1)
        and isinstance(loop.extent, tirx.IntImm)
        and 2 <= loop.extent.value <= 64
    )


def _specialize(loop):
    if isinstance(loop, tirx.AttrStmt):
        return loop if loop.attr_key in ("volatile_scope", "pragma_volatile") else None
    if not (_small(loop) and isinstance(loop.body, tirx.SeqStmt) and any(isinstance(n, tirx.For) for n in loop.body.seq)):
        return
    local = {loop.loop_var}
    guards = []
    decls = []
    stores = 0
    inner = 0
    valid = True

    def collect(n):
        nonlocal stores, inner, valid
        if isinstance(n, tirx.For):
            local.add(n.loop_var)
            inner += 1
            if not _small(n):
                valid = False
        if isinstance(n, (tirx.Bind, tirx.Let)):
            local.add(n.var)
        if isinstance(n, (tirx.While, tirx.AttrStmt, tirx.AllocBuffer, tirx.Evaluate)):
            valid = False
        if isinstance(n, tirx.DeclBuffer):
            decls.append(n)
        if isinstance(n, tirx.BufferStore):
            stores += 1
            if n.value.dtype.lanes != 1:
                valid = False
        if isinstance(n, tirx.Call) and call_effect(n) > 1:
            valid = False
        if isinstance(n, (tirx.Select, tirx.IfThenElse)):
            guards.append(n)

    post_order_visit(loop.body, collect)
    # Only duplicate a small body with one inner loop. Bound the number
    # of tests in the fast path irrespective of how often they repeat.
    if not valid or inner != 1 or not 1 <= stores <= 12 or len(guards) < 4:
        return
    checks = []
    selects = 0
    branches = 0
    for n in guards:
        c = n.condition
        if not _bounds(c, local):
            return
        if isinstance(n, tirx.Select):
            selects += 1
        else:
            branches += 1
        if not any(tirx.analysis.expr_deep_equal(c, k) for k in checks):
            checks.append(c)
    if len(checks) > 2 or selects < 2 or branches < 2:
        return

    def simplify(n):
        return n.then_case if isinstance(n, tirx.IfThenElse) else n.true_value

    # Declare each static view once, before the two branches. ConvertSSA
    # renames the copied loop variables and lets, not buffer declarations.
    if decls:
        items = list(loop.body.seq)
        if not all(
            any(d.same_as(s) for s in items)
            and d.buffer.data not in local
            and all(isinstance(extent, tirx.IntImm) for extent in [d.buffer.elem_offset, *d.buffer.shape, *d.buffer.strides])
            for d in decls
        ):
            return
        body = tirx.SeqStmt([s for s in items if not isinstance(s, tirx.DeclBuffer)])
        loop = tirx.For(loop.loop_var, loop.min, loop.extent, loop.kind, body, loop.thread_binding, loop.annotations, loop.step)
    simple = ir_transform(loop, None, simplify, ["tirx.Select", "tirx.IfThenElse"])
    cond = checks[0] if len(checks) == 1 else tirx.And(checks[0], checks[1])
    output = tirx.IfThenElse(cond, simple, loop)
    if decls:
        output = tirx.SeqStmt([*decls, output])
    stamp_stmt_spans(output, get_stmt_span(loop))
    return output


def SpecializeScalarBounds():
    """Specialize a small loop nest when its invariant bounds all hold.

    Run after SelectGuardedLoads. A guarded load has a select on the
    index and on the value, and a guarded store is an if. Keep the
    original loop when any check fails.
    """

    def transform(func, _mod, ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if target is None or target.kind.name != "hexagon":
            return func
        body = ir_transform(func.body, _specialize, None, ["tirx.For", "tirx.AttrStmt"])
        if body.same_as(func.body):
            return func
        return tirx.transform.ConvertSSA()(IRModule({"main": func.with_body(body)}))["main"]

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.SpecializeScalarBounds")
