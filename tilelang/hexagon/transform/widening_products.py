"""Select HVX widening products after contiguous loop vectorization."""

from tvm import arith, ir, tirx
from tvm.tirx.stmt_functor import ir_transform, post_order_visit

from .hoist_broadcast_scalars import call_effect
from .paired_accumulators import keep_accumulator_pairs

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
        # Pack two unsigned byte broadcasts per scalar operand. One vmpa
        # and one vmpaacc sum four products with the same 16-bit wrap.
        if len(products) == 8 and all(x.dtype == "uint8x128" and k.dtype == "uint8" for x, k in zip(products[::2], products[1::2])):
            return tirx.call_pure_extern(expr.dtype, "tl_hvx_four_byte_sum", *products)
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


def _scaled_repeat(expr, analyzer):
    """Apply a uniform scale to the short FP16 product before its lookup."""
    product, scale = expr.a, expr.b
    if not isinstance(scale, tirx.Broadcast) or not isinstance(product, tirx.Call):
        return None
    if getattr(product.op, "name", "") != "tirx.call_pure_extern" or not product.args[0].value.startswith("tl_hvx_repeat_product<"):
        return None
    term = product.args[1]
    if not isinstance(term, tirx.Mul):
        return None
    # With the same starting lane, multiply aligned registers directly.
    # Neighbouring windows can then reuse the product and rotate it once
    # per lookup. Each full register must lie inside its own allocation.
    loads = []
    for window in (term.a, term.b):
        if (
            not isinstance(window, tirx.Call)
            or getattr(window.op, "name", "") != "tirx.call_pure_extern"
            or window.args[0].value != "tl_hvx_aligned_half_window"
        ):
            return None
        ptr = window.args[1]
        if (
            not isinstance(ptr, tirx.Call)
            or getattr(ptr.op, "name", "") != "tirx.address_of"
            or not isinstance(ptr.args[0], tirx.BufferLoad)
        ):
            return None
        load = ptr.args[0]
        buf = load.buffer
        if (
            buf.dtype != "float16"
            or len(buf.shape) != 1
            or buf.strides
            or not analyzer.can_prove(buf.shape[0] % 64 == 0)
            or not analyzer.can_prove(buf.elem_offset == 0)
        ):
            return None
        loads.append(load)
    # The aligned address and the rotation both use the starting
    # offset. A stateful index must be evaluated only once.
    effects = []

    def check(node):
        if isinstance(node, tirx.Call) and call_effect(node) > 1:
            effects.append(node)

    for load in loads:
        post_order_visit(load.indices[0], check)
    if effects:
        return None
    offsets = [analyzer.simplify(load.indices[0] % 64) for load in loads]
    if not analyzer.can_prove_equal(*offsets):
        return None

    def block(load):
        return tirx.BufferLoad(load.buffer, [tirx.Ramp(analyzer.simplify(load.indices[0] // 64 * 64), 1, 64)])

    value = (block(loads[0]) * block(loads[1])) * tirx.Broadcast(scale.value, 64)
    return tirx.call_pure_extern(expr.dtype, product.args[0].value, value, offsets[0])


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

        widens = False

        def post(expr):
            nonlocal widens
            if isinstance(expr, tirx.Add) and expr.dtype in ("uint16x64", "uint16x128"):
                return _ceil_half(expr)
            if isinstance(expr, tirx.Mul) and expr.dtype in ("float16x64", "float16x128"):
                scaled = _scaled_repeat(expr, analyzer)
                return scaled if scaled is not None else _repeat_product(expr)
            if isinstance(expr, tirx.AttrStmt) or expr.dtype not in ("float32x64", "float32x128"):
                return None
            if ieee and isinstance(expr, tirx.Add):
                for acc, term in ((expr.a, expr.b), (expr.b, expr.a)):
                    if _wide_pair(term):
                        widens = True
                        return tirx.call_pure_extern(expr.dtype, "tl_hvx_half_madd", acc, term.a.value, term.b.value)
            if cpu == "hexagonv79" and _wide_pair(expr):
                widens = True
                return tirx.call_pure_extern(expr.dtype, "tl_hvx_half_product", expr.a.value, expr.b.value)
            return None

        kinds = ["tirx.Add", "tirx.Mul", "tirx.Cast", "tirx.AttrStmt"]
        body = ir_transform(func.body, visit, post, kinds)
        return func.with_body(keep_accumulator_pairs(body) if widens else body)

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.WideningProducts")
