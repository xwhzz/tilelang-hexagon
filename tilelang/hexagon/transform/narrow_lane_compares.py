"""Compare a lane index against a scalar bound in 16-bit lanes.

A vector map often compares its lanes' indices with a scalar: a causal mask
keeps ``s[i, j]`` where ``kb * 128 + j <= base + i``. Vectorized, each side is
a broadcast scalar plus a function of the lane (``ramp // 2`` and ``ramp % 2``
in a Crouton tile, whose register holds a row pair). In int32 lanes a
comparison of 64 lanes takes two register pairs, and its predicate must be
narrowed to the 64 halfword lanes it selects: on the v79 simulator the mask of
a 128 x 128 fp16 tile took 12 cycles a register.

Both sides' lane parts are constants, so the comparison is the same as
``lanes(a) - lanes(b) OP scalar(b) - scalar(a)``, whose left side is a
constant vector of small values. The scalar right side is computed in int64
and clamped to one past the left side's range, where it matches no lane, so
both sides fit int16 and the comparison takes one register. The predicate is
the same in every lane, whatever the scalars.

Runs after ``VectorizeLoop``, on comparisons of at least 64 int32 or int64
lanes whose two sides are such sums.
"""

from tvm import tirx

_COMPARES = (tirx.LT, tirx.LE, tirx.GT, tirx.GE, tirx.EQ, tirx.NE)
_NARROW = "int16"
_MIN_LANES = 64  # one register of int16 lanes


def _int_const(expr):
    if isinstance(expr, tirx.IntImm):
        return expr.value
    if isinstance(expr, tirx.Broadcast) and isinstance(expr.value, tirx.IntImm):
        return expr.value.value
    return None


def _lane_values(expr, lanes):
    """The lanes of a vector expression of constants and ramps, or None."""
    if isinstance(expr, tirx.Ramp):
        base, stride = _int_const(expr.base), _int_const(expr.stride)
        if base is None or stride is None:
            return None
        return [base + stride * i for i in range(lanes)]
    c = _int_const(expr)
    if c is not None:
        return [c] * lanes
    binary = {
        tirx.Add: lambda x, y: x + y,
        tirx.Sub: lambda x, y: x - y,
        tirx.Mul: lambda x, y: x * y,
        tirx.FloorDiv: lambda x, y: x // y,
        tirx.FloorMod: lambda x, y: x % y,
        tirx.Div: lambda x, y: abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1),
        tirx.Mod: lambda x, y: x - abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1) * y,
        tirx.Min: min,
        tirx.Max: max,
    }
    for kind, f in binary.items():
        if isinstance(expr, kind):
            a, b = _lane_values(expr.a, lanes), _lane_values(expr.b, lanes)
            if a is None or b is None:
                return None
            if kind in (tirx.FloorDiv, tirx.FloorMod, tirx.Div, tirx.Mod) and 0 in b:
                return None
            return [f(x, y) for x, y in zip(a, b)]
    return None


def _split(expr, lanes):
    """(scalar, lane part) with expr == broadcast(scalar) + lane part, where
    the lane part is a vector expression of constants and ramps; either may
    be None (zero). None if expr is not such a sum."""
    if isinstance(expr, tirx.Broadcast):
        return (expr.value, None) if expr.value.dtype.lanes == 1 else None
    if isinstance(expr, tirx.Ramp):
        stride = _int_const(expr.stride)
        if stride is None or expr.base.dtype.lanes != 1:
            return None
        return expr.base, tirx.Ramp(tirx.const(0, expr.base.dtype), expr.stride, expr.lanes)
    if isinstance(expr, (tirx.Add, tirx.Sub)):
        a, b = _split(expr.a, lanes), _split(expr.b, lanes)
        if a is None or b is None:
            return None
        op = tirx.Add if isinstance(expr, tirx.Add) else tirx.Sub
        scalar = _combine(op, a[0], b[0], negate=isinstance(expr, tirx.Sub))
        lane = _combine(op, a[1], b[1], negate=isinstance(expr, tirx.Sub))
        return scalar, lane
    if isinstance(expr, tirx.Mul):
        for x, y in ((expr.a, expr.b), (expr.b, expr.a)):
            c = _int_const(y)
            if c is not None:
                part = _split(x, lanes)
                if part is None:
                    return None
                scalar = None if part[0] is None else part[0] * tirx.const(c, part[0].dtype)
                lane = None if part[1] is None else tirx.Mul(part[1], y)
                return scalar, lane
        return None
    # Any other node: the lane part alone, if it is constant per lane.
    if _lane_values(expr, lanes) is not None:
        return None, expr
    return None


def _element(dtype):
    return f"int{dtype.bits}"


def _combine(op, a, b, negate):
    if b is None:
        return a
    if a is None:
        if not negate:
            return b
        zero = tirx.const(0, _element(b.dtype))
        return tirx.Sub(zero if b.dtype.lanes == 1 else tirx.Broadcast(zero, b.dtype.lanes), b)
    return op(a, b)


def _narrow(cmp):
    dtype = cmp.a.dtype
    lanes = dtype.lanes
    if lanes < _MIN_LANES or dtype.type_code != 0 or dtype.bits not in (32, 64):  # 0: kDLInt
        return None
    a, b = _split(cmp.a, lanes), _split(cmp.b, lanes)
    if a is None or b is None or (a[1] is None and b[1] is None):
        return None
    zero = tirx.Broadcast(tirx.const(0, _element(dtype)), lanes)
    lane = tirx.Sub(a[1] if a[1] is not None else zero, b[1] if b[1] is not None else zero)
    values = _lane_values(lane, lanes)
    if values is None:
        return None
    lo, hi = min(values) - 1, max(values) + 1
    if lo < -(2**15) or hi > 2**15 - 1:
        return None
    # scalar(b) - scalar(a), in int64, clamped to [lo, hi]: outside the lane
    # values it matches none of them, as the unclamped value does.
    wide = "int64"
    scalar_a = tirx.Cast(wide, a[0]) if a[0] is not None else tirx.const(0, wide)
    scalar_b = tirx.Cast(wide, b[0]) if b[0] is not None else tirx.const(0, wide)
    bound = tirx.Max(tirx.Min(scalar_b - scalar_a, tirx.const(hi, wide)), tirx.const(lo, wide))
    left = tirx.Cast(f"{_NARROW}x{lanes}", lane)
    right = tirx.Broadcast(tirx.Cast(_NARROW, bound), lanes)
    return type(cmp)(left, right)


@tirx.functor.mutator
class _Narrower(tirx.PyStmtExprMutator):
    def _visit_compare(self, op):
        # The sides of a lane comparison hold no comparison themselves.
        narrowed = _narrow(op)
        return narrowed if narrowed is not None else op

    visit_lt_ = _visit_compare
    visit_le_ = _visit_compare
    visit_gt_ = _visit_compare
    visit_ge_ = _visit_compare
    visit_eq_ = _visit_compare
    visit_ne_ = _visit_compare


def NarrowLaneCompares():
    """Compare lane indices with a scalar in int16 lanes (see the module)."""

    def transform(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if target is None or target.kind.name != "hexagon":
            return func
        return func.with_body(_Narrower().visit_stmt(func.body))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.NarrowLaneCompares")
