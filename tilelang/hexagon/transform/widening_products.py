"""Select HVX widening products after contiguous loop vectorization."""

from tvm import arith, ir, tirx
from tvm.tirx.stmt_functor import ir_transform, post_order_visit

from .hoist_broadcast_scalars import call_effect

_BYTE = ("uint8x128", "int8x128")
_SUM = ("uint16x128", "int16x128", "int32x128", "uint32x128")


def _coefficient(scalar, analyzer):
    # The scalar may have been promoted before it was broadcast. A
    # halfword or word factor outside the byte range cannot use vmpyub.
    # Recover the original sign, including a signed byte promoted to
    # unsigned arithmetic. Arithmetic here is modulo the result width.
    if isinstance(scalar, tirx.Cast) and scalar.value.dtype in ("uint8", "int8") and isinstance(scalar.value, (tirx.Var, tirx.BufferLoad)):
        return scalar.value
    bounds = analyzer.const_int_bound(scalar)
    if bounds.min_value >= 0 and bounds.max_value <= 255:
        return tirx.Cast("uint8", scalar)
    if bounds.min_value >= -128 and bounds.max_value <= 127:
        return tirx.Cast("int8", scalar)
    return None


def _byte_sum(expr, analyzer):
    # At most one existing accumulator plus a bounded number of products.
    # A long tree can still use a short sum in a child.
    products = []
    seed = None

    def collect(term, depth):
        nonlocal seed
        if depth > 8:
            return False
        if isinstance(term, tirx.Add):
            return collect(term.a, depth + 1) and collect(term.b, depth + 1)
        if isinstance(term, tirx.Mul):
            for x, k in ((term.a, term.b), (term.b, term.a)):
                if isinstance(x, tirx.Cast) and x.value.dtype in _BYTE and isinstance(k, tirx.Broadcast):
                    if not isinstance(x.value, (tirx.BufferLoad, tirx.Var)) or (
                        isinstance(x.value, tirx.BufferLoad) and x.value.predicate is not None
                    ):
                        return False
                    factor = _coefficient(k.value, analyzer)
                    if factor is None:
                        return False
                    products.extend((x.value, factor))
                    return len(products) <= 16
        if seed is None and isinstance(term, (tirx.BufferLoad, tirx.Var, tirx.Broadcast)):
            seed = term
            return True
        return False

    if not collect(expr, 0) or not products:
        return None
    if seed is None and expr.dtype == "uint16x128" and products[0].dtype == "uint8x128" and products[1].dtype == "uint8":
        return tirx.call_pure_extern(expr.dtype, "tl_hvx_byte_sum", *products)
    if seed is None:
        seed = tirx.Broadcast(tirx.IntImm(str(expr.dtype).split("x")[0], 0), 128)
    return tirx.call_pure_extern(expr.dtype, "tl_hvx_byte_sum", seed, *products)


def _ceil_half(expr):
    """Select unsigned rounded average with zero, without an overflowing add."""

    def by_one(term, op):
        if not isinstance(term, tirx.Call) or getattr(term.op, "name", "") != op:
            return False
        one = term.args[1]
        return isinstance(one, tirx.Broadcast) and isinstance(one.value, tirx.IntImm) and one.value.value == 1

    for shift, bit in ((expr.a, expr.b), (expr.b, expr.a)):
        if by_one(shift, "tirx.shift_right") and by_one(bit, "tirx.bitwise_and") and ir.structural_equal(shift.args[0], bit.args[0]):
            # Evaluating an opaque call only once could drop a side effect.
            effects = []
            post_order_visit(
                shift.args[0], lambda n, effects=effects: effects.append(n) if isinstance(n, tirx.Call) and call_effect(n) > 1 else None
            )
            if not effects:
                return tirx.call_pure_extern(expr.dtype, "tl_hvx_ceil_half", shift.args[0])
    return None


def _repeat_product(expr):
    """Compute a product once per distinct lane, then repeat the result."""
    if not isinstance(expr, tirx.Mul) or expr.dtype not in ("float16x64", "float16x128"):
        return None
    a, b = expr.a, expr.b
    if not all(isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tl.hexagon_load_repeat" for n in (a, b)):
        return None
    if a.args[0].value != b.args[0].value:
        return None
    repeat = int(a.args[0].value)
    lanes = expr.dtype.lanes
    if repeat not in (8, 16, 32, 64) or repeat >= lanes:
        return None

    # Each register holds at most sixteen distinct halfwords. Read
    # exactly those windows, including a window straddling a boundary.
    def load(node):
        # LowerWindowLoads proves alignment for each operand independently.
        if node.args[2].value == "true":
            return tirx.call_pure_extern("float16x64", "tl_hvx_aligned_half_window", node.args[3])
        args = [tirx.StringImm("64"), node.args[3], tirx.IntImm("int32", lanes // repeat)]
        return tirx.Call("float16x64", ir.Op.get("tl.hexagon_load_lanes"), args)

    return tirx.call_pure_extern(expr.dtype, f"tl_hvx_repeat_product<{repeat}, {lanes}>", load(a) * load(b))


def _wide_pair(term):
    return isinstance(term, tirx.Mul) and all(
        isinstance(x, tirx.Cast) and x.value.dtype in ("float16x64", "float16x128") for x in (term.a, term.b)
    )


def WideningProducts():
    """Keep byte or half products in native register pairs until the sum is ready."""

    def transform(func, _mod, ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if (
            ctx.config.get("tirx.disable_vectorize", False)
            or target is None
            or target.kind.name != "hexagon"
            or int(target.attrs.get("max_vector_bits", 0)) != 1024
            or int(target.attrs.get("min_vector_bits", 0)) != 1024
        ):
            return func

        analyzer = arith.Analyzer()
        cpu = target.attrs.get("mcpu")
        ieee = cpu in ("hexagonv73", "hexagonv75")

        def visit(expr):
            if isinstance(expr, tirx.AttrStmt):
                # A matching expression may move the accumulator before the
                # products. Preserve all access order under volatile scopes.
                if expr.attr_key in ("volatile_scope", "pragma_volatile"):
                    return expr
                return None
            if isinstance(expr, tirx.Cast):
                # A product that is narrowed again at once is a plain half
                # multiply, which has its own loop schedule.
                return expr if expr.dtype in ("float16x64", "float16x128") and _wide_pair(expr.value) else None
            if isinstance(expr, tirx.Add) and expr.dtype in _SUM:
                return _byte_sum(expr, analyzer)
            return None

        def post(expr):
            if isinstance(expr, tirx.Add) and expr.dtype in ("uint16x64", "uint16x128"):
                return _ceil_half(expr)
            if isinstance(expr, tirx.Mul) and expr.dtype in ("float16x64", "float16x128"):
                return _repeat_product(expr)
            if isinstance(expr, tirx.AttrStmt) or expr.dtype not in ("float32x64", "float32x128"):
                return None
            if ieee and isinstance(expr, tirx.Add):
                for acc, term in ((expr.a, expr.b), (expr.b, expr.a)):
                    if _wide_pair(term):
                        return tirx.call_pure_extern(expr.dtype, "tl_hvx_half_madd", acc, term.a.value, term.b.value)
            if cpu == "hexagonv79" and _wide_pair(expr):
                return tirx.call_pure_extern(expr.dtype, "tl_hvx_half_product", expr.a.value, expr.b.value)
            return None

        kinds = ["tirx.Add", "tirx.Mul", "tirx.Cast", "tirx.AttrStmt"]
        return func.with_body(ir_transform(func.body, visit, post, kinds))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.WideningProducts")
