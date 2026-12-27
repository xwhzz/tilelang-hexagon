"""Preserve both halves of a widening native HVX product."""

from tvm import tirx
from tvm.tirx.stmt_functor import ir_transform


def _wide_pair(term):
    return isinstance(term, tirx.Mul) and all(
        isinstance(x, tirx.Cast) and x.value.dtype in ("float16x64", "float16x128") for x in (term.a, term.b)
    )


def WideningProducts():
    """Convert v79 half products to IEEE before the lane permutation."""

    def transform(func, _mod, ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if (
            ctx.config.get("tirx.disable_vectorize", False)
            or target is None
            or target.kind.name != "hexagon"
            or target.attrs.get("mcpu") != "hexagonv79"
            or int(target.attrs.get("max_vector_bits", 0)) != 1024
            or int(target.attrs.get("min_vector_bits", 0)) != 1024
        ):
            return func

        def visit(node):
            if isinstance(node, tirx.AttrStmt) and node.attr_key in ("volatile_scope", "pragma_volatile"):
                return node
            # A product that is narrowed again at once is a plain half
            # multiply, which has its own loop schedule.
            if isinstance(node, tirx.Cast) and node.dtype in ("float16x64", "float16x128") and _wide_pair(node.value):
                return node
            return None

        def post(expr):
            if isinstance(expr, tirx.Mul) and expr.dtype in ("float32x64", "float32x128") and _wide_pair(expr):
                return tirx.call_pure_extern(expr.dtype, "tl_hvx_half_product", expr.a.value, expr.b.value)
            return None

        return func.with_body(ir_transform(func.body, visit, post, ["tirx.Mul", "tirx.Cast", "tirx.AttrStmt"]))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.WideningProducts")
