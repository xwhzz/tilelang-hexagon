"""Keep private widening accumulators in the lane order of the product."""

from tvm import arith, ir, tirx
from tvm.tirx.stmt_functor import ir_transform, post_order_visit, substitute

from .hoist_broadcast_scalars import call_effect


def _name(expr):
    if isinstance(expr, tirx.Call) and getattr(expr.op, "name", "") == "tirx.call_pure_extern" and isinstance(expr.args[0], tirx.StringImm):
        return expr.args[0].value
    return None


def _update(store):
    """Match a full vector update, including the separately rounded product."""
    value = store.value
    if _name(value) == "tl_hvx_half_madd":
        acc = value.args[1]
    elif isinstance(value, tirx.Add) and _name(value.b) == "tl_hvx_half_product":
        acc = value.a
    else:
        return False
    return (
        isinstance(acc, tirx.BufferLoad)
        and store.buffer.same_as(acc.buffer)
        and acc.predicate is None
        and ir.structural_equal(store.indices, acc.indices)
    )


def _base(node):
    """Return lane zero of a contiguous, unmasked vector access."""
    buf = node.buffer
    if (
        node.predicate is not None
        or buf.dtype != "float32"
        or buf.strides
        or len(node.indices) != 1
        or not isinstance(buf.elem_offset, tirx.IntImm)
        or buf.elem_offset.value != 0
    ):
        return None
    idx = node.indices[0]
    if str(idx.dtype).split("x")[0] not in ("int32", "int64"):
        return None
    if isinstance(idx, tirx.Ramp) and isinstance(idx.stride, tirx.IntImm) and idx.stride.value == 1:
        return idx.base
    # ConfigIndexBitwidth widens a 32-bit lane ramp separately from
    # a dynamic base address, e.g. after a runtime row lookup.
    if (
        isinstance(idx, tirx.Add)
        and isinstance(idx.a, tirx.Broadcast)
        and isinstance(idx.b, tirx.Cast)
        and str(idx.b.dtype).startswith("int64x")
    ):
        ramp = idx.b.value
        if (
            isinstance(ramp, tirx.Ramp)
            and str(ramp.dtype).startswith("int32x")
            and isinstance(ramp.base, tirx.IntImm)
            and ramp.base.value == 0
            and isinstance(ramp.stride, tirx.IntImm)
            and ramp.stride.value == 1
        ):
            return idx.a.value
    return None


def _paired(body):
    """Find unaliased scratch buffers and propagate the order over plain copies."""
    owned = set()
    escaped = set()
    changed = set()
    volatile = False
    copies = []

    def collect(n):
        nonlocal volatile
        if (
            isinstance(n, tirx.AllocBuffer)
            and n.buffer.dtype == "float32"
            and not n.buffer.strides
            and len(n.buffer.shape) == 1
            and isinstance(n.buffer.shape[0], tirx.IntImm)
            and n.buffer.shape[0].value % 64 == 0
            and n.buffer.scope() in ("local", "shared.dyn", "global.vtcm")
        ):
            owned.add(n.buffer.data)
        if isinstance(n, tirx.Var) and n.dtype == "handle":
            escaped.add(n)
        if isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.address_of" and isinstance(n.args[0], tirx.BufferLoad):
            escaped.add(n.args[0].buffer.data)
        if isinstance(n, tirx.AttrStmt) and n.attr_key in ("volatile_scope", "pragma_volatile"):
            volatile = True
        if isinstance(n, tirx.BufferStore) and n.buffer.dtype == "float32":
            if _update(n):
                changed.add(n.buffer.data)
            if isinstance(n.value, tirx.BufferLoad):
                copies.append((n.buffer.data, n.value.buffer.data))

    post_order_visit(body, collect)
    changed &= owned
    if volatile or not changed:
        return set()
    while True:
        before = len(changed)
        for a, b in copies:
            if a in changed and b in owned:
                changed.add(b)
            if b in changed and a in owned:
                changed.add(a)
        if before == len(changed):
            break
    return set() if escaped & changed else changed


class _Unsupported(Exception):
    pass


def _require(value):
    if not value:
        raise _Unsupported


def keep_accumulator_pairs(body):
    """Change layout only for closed groups of complete 64-lane updates."""
    buffers = _paired(body)
    if not buffers:
        return body
    analyzer = arith.Analyzer()

    def independent(value):
        # Skip layout changes if an address, scale or multiplicand
        # itself reads the candidate storage, including via a view.
        reads = set()
        post_order_visit(value, lambda n: reads.add(n.buffer.data) if isinstance(n, tirx.BufferLoad) else None)
        _require(not reads & buffers)

    def aligned(n, width):
        base = _base(n)
        _require(base is not None and analyzer.can_prove(base % width == 0))
        independent(base)
        # A half-pair reader needs both register addresses and the
        # selected side. Never reevaluate a stateful index for them.
        effects = []
        post_order_visit(base, lambda node: effects.append(node) if isinstance(node, tirx.Call) and call_effect(node) > 1 else None)
        _require(not effects)
        return base

    def whole(loop, access):
        # Adjacent pairs of ordinary register copies move unchanged.
        # Both addresses must start at a pair and advance in lockstep.
        at = _base(access)
        _require(at is not None)
        v = loop.loop_var
        start = substitute(at, {v: loop.min})
        _require(analyzer.can_prove(start % 64 == 0))
        _require(analyzer.can_prove_equal(at, start + tirx.Cast(at.dtype, v - loop.min) * 32))
        forbidden = []
        post_order_visit(
            at,
            lambda n: (
                forbidden.append(n) if isinstance(n, tirx.Call) or isinstance(n, tirx.BufferLoad) and n.buffer.data in buffers else None
            ),
        )
        _require(not forbidden)
        return substitute(at, {v: loop.min + (v - loop.min) * 2})

    def pre(n):
        if isinstance(n, tirx.For) and isinstance(n.body, tirx.BufferStore):
            st = n.body
            if st.buffer.data in buffers and st.value.dtype == "float32x32":
                _require(n.kind in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED) and (n.step is None or analyzer.can_prove(n.step == 1)))
                _require(isinstance(n.min, tirx.IntImm) and isinstance(n.extent, tirx.IntImm) and n.extent.value % 2 == 0)
                dst = whole(n, st)
                v = st.value
                if isinstance(v, tirx.BufferLoad):
                    _require(not v.buffer.data.same_as(st.buffer.data))
                    src = whole(n, v)
                    if v.buffer.data not in buffers:
                        # Load a complete nonuniform seed before splitting it.
                        _require(not n.annotations and n.thread_binding is None)
                        seed = tirx.BufferLoad(v.buffer, [tirx.Ramp(src, 1, 64)])
                        value = tirx.call_pure_extern("float32x64", "tl_hvx_pair_order<true>", seed)
                        store = tirx.BufferStore(st.buffer, value, [tirx.Ramp(dst, 1, 64)])
                        return tirx.For(n.loop_var, n.min, n.extent // 2, n.kind, store)
                else:
                    _require(isinstance(v, tirx.Broadcast) and isinstance(v.value, tirx.FloatImm))
                return n
        if not isinstance(n, (tirx.BufferLoad, tirx.BufferStore)) or n.buffer.data not in buffers:
            return None
        if isinstance(n, tirx.BufferLoad):
            if n.dtype == "float32x32":
                # Every write above covers complete pairs, even when
                # the consumer reads only one register at a time.
                base = aligned(n, 32)
                first = base // 64 * 64
                lanes = [tirx.BufferLoad(n.buffer, [tirx.Ramp(first + i, 1, 32)]) for i in (0, 32)]
                return tirx.call_pure_extern(n.dtype, "tl_hvx_unpair", *lanes, base // 32 % 2)
            _require(n.dtype in ("float32x64", "float32x128"))
            aligned(n, 64)
            return tirx.call_pure_extern(n.dtype, "tl_hvx_pair_order<false>", n)
        v = n.value
        _require(v.dtype in ("float32x64", "float32x128"))
        aligned(n, 64)
        if _update(n):
            term = v if isinstance(v, tirx.Call) else v.b
            for factor in term.args[-2:]:
                independent(factor)
            result = tirx.call_pure_extern(term.dtype, _name(term) + "<true>", *term.args[1:])
            if isinstance(v, tirx.Add):
                result = v.a + result
            return tirx.BufferStore(n.buffer, result, n.indices)
        if isinstance(v, tirx.BufferLoad) and v.buffer.data in buffers:
            aligned(v, 64)
            return n
        if isinstance(v, tirx.Broadcast) and isinstance(v.value, tirx.FloatImm):
            return n
        if isinstance(v, tirx.BufferLoad):
            independent(v)
            _require(v.predicate is None)
            return tirx.BufferStore(n.buffer, tirx.call_pure_extern(v.dtype, "tl_hvx_pair_order<true>", v), n.indices)
        raise _Unsupported

    # Keep exceptions on this side of the FFI boundary. One failed
    # layout proof cancels all rewrites, including earlier stores.
    valid = True

    def rewrite(n):
        nonlocal valid
        if valid:
            try:
                return pre(n)
            except _Unsupported:
                valid = False
        return n

    result = ir_transform(body, rewrite, None, ["tirx.For", "tirx.BufferLoad", "tirx.BufferStore"])
    return result if valid else body
