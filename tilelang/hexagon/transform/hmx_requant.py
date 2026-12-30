"""Fold a private integer GEMM followed by a column-wise narrowing map."""

from collections import Counter

import tvm_ffi
from tvm import arith, ir, tirx, transform

from tilelang.hexagon.intrinsics.crouton import CroutonLayout
from tilelang.hexagon.intrinsics.panel import PanelLayout
from tilelang.hexagon.op.gemm.gemm_hvx import _strides
from tilelang.hexagon.target import hexagon_arch


def _call(stmt, name):
    return isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call) and getattr(stmt.value.op, "name", None) == name


@tirx.functor.visitor
class _Uses(tirx.PyStmtExprVisitor):
    """Count each logical use, including opaque pointer escapes and buffer aliases."""

    def __init__(self, analyzer):
        super().__init__()
        self.analyzer = analyzer
        self.count = Counter()
        self.private = set()
        self.views = set()
        self.layouts = {}
        self.origins = {}
        self.tile_views = {}
        self.unaligned = set()

    def visit_bind_(self, bind):
        value = bind.value
        if _op(value, "tirx.address_of") and isinstance(value.args[0], tirx.BufferLoad):
            addr = value.args[0]
            data = addr.buffer.data
            offset = addr.buffer.offset_of(addr.indices)
            size = addr.dtype.bits // 8
            if data in self.unaligned or len(offset) != 1 or not self.analyzer.can_prove_equal(offset[0] * size % 128, 0):
                self.unaligned.add(bind.var)
            # Grid allocations start on whole HMX tiles. Keep the extent
            # of a raw byte allocation for proving both ends of a slice.
            buf = addr.buffer
            if (
                data not in self.origins
                and buf.scope() == "global.vtcm"
                and buf.dtype == "uint8"
                and len(buf.shape) == 1
                and not buf.strides
            ):
                self.tile_views[bind.var] = (offset[0], buf.shape[0])
            self.origins[bind.var] = self.origins.get(data, data)
        super().visit_bind_(bind)

    def visit_sblock_(self, block):
        self.private.update(b.data for b in block.alloc_buffers)
        # An opaque block may advertise access through a region.
        self.views.update(r.buffer.data for r in [*block.reads, *block.writes])
        for key, layout in block.annotations.get("layout_map", {}).items():
            self.layouts[key.data if isinstance(key, tirx.Buffer) else key] = layout
        for view in block.match_buffers:
            self.views.update((view.buffer.data, view.source.buffer.data))
        super().visit_sblock_(block)

    def visit_for_(self, loop):
        if loop.step is None or self.analyzer.can_prove_equal(loop.step, 1):
            self.analyzer.bind(loop.loop_var, ir.Range.from_min_extent(loop.min, loop.extent))
        super().visit_for_(loop)

    def visit_decl_buffer_(self, decl):
        self.views.add(decl.buffer.data)
        super().visit_decl_buffer_(decl)

    def visit_buffer_load_(self, load):
        self.count[load.buffer.data] += 1
        super().visit_buffer_load_(load)
        if load.predicate is not None:
            self.visit_expr(load.predicate)

    def visit_buffer_store_(self, store):
        self.count[store.buffer.data] += 1
        for index in store.indices:
            self.visit_expr(index)
        self.visit_expr(store.value)
        if store.predicate is not None:
            self.visit_expr(store.predicate)

    def visit_var_(self, var):
        self.count[var] += 1  # Includes escaped pointers.


def _op(expr, name):
    return isinstance(expr, tirx.Call) and getattr(expr.op, "name", None) == name


def _rectangle(call, loop, analyzer, *, operand=False):
    """Recover the two logical axes even after LayoutInference has merged them."""
    m, n = call.args[5], call.args[7 if operand else 6]

    def parallel(loop, extent):
        return (
            isinstance(loop, tirx.For)
            and loop.kind == tirx.ForKind.PARALLEL
            and (loop.step is None or analyzer.can_prove_equal(loop.step, 1))
            and all(key in ("parallel_loop_layout", "parallel_loop_requires_padding_guard") for key in loop.annotations)
            and analyzer.can_prove_equal(loop.min, 0)
            and analyzer.can_prove_equal(loop.extent, extent)
        )

    if parallel(loop, m) and parallel(loop.body, n):
        i, j = loop.loop_var, loop.body.loop_var
        loop = loop.body.body
    elif parallel(loop, m * n):
        # LayoutInference may have linearized a map of shared buffers.
        i, j = tirx.Var("row", "int32"), tirx.Var("col", "int32")
        analyzer.bind(i, ir.Range(0, m))
        analyzer.bind(j, ir.Range(0, n))
        loop = tirx.stmt_functor.substitute(loop.body, {loop.loop_var: i * n + j})
    else:
        return None
    return i, j, loop


def _match(call, loop, analyzer):
    """Return the first output, bias and shift elements of an exact rectangular map."""
    ci = call.args[2].args[0]
    m, n = call.args[5:7]
    rect = _rectangle(call, loop, analyzer)
    if rect is None:
        return None
    i, j, loop = rect
    if not isinstance(loop, tirx.BufferStore) or loop.predicate is not None:
        return None
    cast = loop.value
    if not (isinstance(cast, tirx.Cast) and cast.dtype == "int16" and loop.buffer.dtype == "int16"):
        return None
    shr = cast.value
    if not (isinstance(shr, tirx.Call) and getattr(shr.op, "name", None) == "tirx.shift_right" and shr.dtype == "int32"):
        return None
    add, shift = shr.args
    if not isinstance(add, tirx.Add) or not all(isinstance(x, tirx.BufferLoad) and x.predicate is None for x in (add.a, add.b, shift)):
        return None
    acc, bias = (add.a, add.b) if add.a.buffer.same_as(ci.buffer) else (add.b, add.a)
    if not acc.buffer.same_as(ci.buffer) or len(acc.indices) < 2:
        return None
    expected = [*ci.indices[:-2], ci.indices[-2] + i, ci.indices[-1] + j]
    if not all(analyzer.can_prove_equal(x, y) for x, y in zip(acc.indices, expected, strict=True)):
        return None

    def first(buf, indices, offsets, extents):
        if len(indices) < len(offsets):
            return None
        offsets = [0] * (len(indices) - len(offsets)) + offsets
        extents = [1] * (len(indices) - len(extents)) + extents
        origin = [analyzer.simplify(tirx.stmt_functor.substitute(x, {i: 0, j: 0})) for x in indices]
        # Only hoist affine, loop-invariant addresses. An indirect index can
        # depend on a buffer written by the map.
        for x, base, step, size, bound in zip(indices, origin, offsets, extents, buf.shape, strict=True):
            if not (analyzer.can_prove(base >= 0) and analyzer.can_prove(base + size <= bound)):
                return None
            if not analyzer.can_prove_equal(x, base + step):
                return None
            if not isinstance(base, (tirx.IntImm, tirx.Var)):
                nodes = []
                tirx.stmt_functor.post_order_visit(base, nodes.append)
                if any(isinstance(node, (tirx.BufferLoad, tirx.Call)) for node in nodes):
                    return None
        return tirx.BufferLoad(buf, origin)

    if any(x.dtype != "int32" or len(x.indices) != 1 for x in (bias, shift)):
        return None
    firsts = (
        first(loop.buffer, loop.indices, [i, j], [m, n]),
        first(bias.buffer, bias.indices, [j], [n]),
        first(shift.buffer, shift.indices, [j], [n]),
    )
    return firsts if all(x is not None for x in firsts) else None


def _limit(expr, op, limit):
    if isinstance(expr, op):
        for const, x in ((expr.a, expr.b), (expr.b, expr.a)):
            if isinstance(const, tirx.IntImm) and const.value == limit:
                return x
    return None


def _byte_terms(expr, analyzer):
    """Return the biased sum, shift and multiplier for an exact byte conversion."""
    if not isinstance(expr, tirx.Cast) or expr.dtype != "uint8" or expr.value.dtype != "int32":
        return None
    product = _limit(expr.value, tirx.Min, 255)
    if not _op(product, "tirx.shift_right") or not analyzer.can_prove_equal(product.args[1], 14):
        return None
    mul = product.args[0]
    if not isinstance(mul, tirx.Mul):
        return None
    for x, gain in ((mul.a, mul.b), (mul.b, mul.a)):
        scaled = _limit(x, tirx.Min, 4096)
        if not _op(scaled, "tirx.shift_right"):
            continue
        fixed, shift = scaled.args
        if not _op(fixed, "tirx.shift_left") or not analyzer.can_prove_equal(fixed.args[1], 4):
            continue
        biased = _limit(_limit(fixed.args[0], tirx.Min, 1 << 26), tirx.Max, 0)
        if not isinstance(biased, tirx.Add) or any(v.dtype != "int32" for v in (biased, shift, gain)):
            continue
        # For 0 <= s <= 18 and 1024 <= g <= 2047 the converter truncates
        # (acc + bias) * 16 / 2**s before multiplying by g / 2**14.
        # Negatives clamp to zero. At 2**26 even the least scale saturates,
        # and at 4096 even the least gain saturates. Both products fit int32.
        sb, gb = analyzer.const_int_bound(shift), analyzer.const_int_bound(gain)
        if sb.min_value >= 0 and sb.max_value <= 18 and gb.min_value >= 1024 and gb.max_value <= 2047:
            return biased, shift, gain
    return None


def _shifted(expr, count):
    if _op(expr, "tirx.shift_right") and isinstance(expr.args[1], tirx.IntImm) and expr.args[1].value == count:
        return expr.args[0]
    return None


def _saturated(expr):
    return _limit(_limit(expr, tirx.Min, 255), tirx.Max, 0)


def _sum_terms(expr, analyzer):
    """Match the two rounded products and the final saturated byte."""
    if not isinstance(expr, tirx.Cast) or expr.dtype != "uint8" or expr.value.dtype != "int32":
        return None
    terms = _limit(_shifted(_saturated(expr.value), 5), tirx.Add, 16)
    if not isinstance(terms, tirx.Add):
        return None
    for a, b in ((terms.a, terms.b), (terms.b, terms.a)):
        mul = _limit(_shifted(a, 15), tirx.Add, 16384)
        other = _limit(_shifted(b, 8), tirx.Add, 128)
        if not isinstance(mul, tirx.Mul) or not isinstance(other, tirx.Mul):
            continue
        for cast, factor in ((other.a, other.b), (other.b, other.a)):
            if not (
                isinstance(cast, tirx.Cast)
                and cast.dtype == "int32"
                and isinstance(cast.value, tirx.BufferLoad)
                and cast.value.dtype == "uint8"
                and cast.value.predicate is None
            ):
                continue
            for value, gain in ((mul.a, mul.b), (mul.b, mul.a)):
                if not isinstance(value, tirx.Sub) or not analyzer.can_prove_equal(value.b, 32768) or not isinstance(value.a, tirx.Add):
                    continue
                lo, hi = value.a.a, value.a.b
                if not _op(lo, "tirx.bitwise_and"):
                    lo, hi = hi, lo
                if not _op(lo, "tirx.bitwise_and") or not analyzer.can_prove_equal(lo.args[1], 255):
                    continue
                if not _op(hi, "tirx.shift_left") or not analyzer.can_prove_equal(hi.args[1], 8):
                    continue
                shifted = lo.args[0]
                if not _op(shifted, "tirx.shift_right") or not ir.structural_equal(_shifted(_saturated(hi.args[0]), 8), shifted):
                    continue
                add, shift = shifted.args
                if not isinstance(add, tirx.Add) or any(x.dtype != "int32" for x in (add, shift, gain, factor)):
                    continue
                # The low byte wraps, the high byte saturates. The offset
                # maps their concatenation to int16. Both Q15 products round
                # independently and cannot overflow with nonnegative gains.
                for x, limit in ((shift, 12), (gain, 32767), (factor, 32767)):
                    bound = analyzer.const_int_bound(x)
                    if bound.min_value < 0 or bound.max_value > limit:
                        break
                else:
                    return (add, shift, gain), factor, cast.value
    return None


def _nodes(expr):
    nodes = []
    tirx.stmt_functor.post_order_visit(expr, nodes.append)
    return nodes


def _column_inputs(expr, i, j, analyzer, uses, layouts, vtcm, row_major, *, broadcast=False):
    """The conversion prepares a full register of 32 columns at a time."""
    inputs = []
    for node in _nodes(expr):
        if isinstance(node, tirx.Var) and node.same_as(i):
            return None
        if isinstance(node, tirx.BufferLoad):
            buf = node.buffer
            if node.predicate is not None or buf.dtype != "int32" or not vtcm(buf) or not row_major(buf, layouts):
                return None
            if buf.data in uses.unaligned or buf.data in uses.views or buf.strides:
                return None
            if any(
                not (analyzer.can_prove(idx >= 0) and analyzer.can_prove(idx < bound))
                for idx, bound in zip(node.indices, buf.shape, strict=True)
            ):
                return None
            offset = buf.offset_of(node.indices)
            if len(offset) != 1:
                return None
            first = tirx.stmt_functor.substitute(offset[0], {j: j // 32 * 32})
            scalar = broadcast and analyzer.can_prove_equal(offset[0], 0)
            if not scalar and (not analyzer.can_prove_equal(first % 32, 0) or not analyzer.can_prove_equal(offset[0], first + j % 32)):
                return None
            inputs.append(buf)
    return inputs


def _tile_copy(following, q, roots, analyzer, uses, layouts, vtcm, *, unpack=False):
    if uses.count[q.data] != 2 or not _call(following, "tl.tileop.copy") or following.value.annotations:
        return None
    src, target = following.value.args[:2]
    if unpack:
        src, target = target, src
    start = target.args[0]
    y = start.buffer
    layout = layouts.get(y)
    root = uses.origins.get(y.data, y.data)
    if not (isinstance(layout, CroutonLayout) and layout.bits == 8 and not layout.column_tiles and not layout.transposed):
        return None
    if not src.args[0].buffer.same_as(q) or len(y.shape) != 2 or y.dtype != "uint8" or not vtcm(y):
        return None
    if root not in uses.private or root in roots or root in uses.views or y.data in uses.views:
        return None
    if not all(analyzer.can_prove_equal(x, 0) for x in [*src.args[0].indices, *start.indices]):
        return None
    for shape in (src.args[2:], target.args[2:], y.shape):
        if len(shape) != 2 or not all(analyzer.can_prove_equal(x, y) for x, y in zip(shape, q.shape, strict=True)):
            return None
    return start


def _match_byte(call, stmt, preceding, following, analyzer, uses, layouts, vtcm, row_major):
    ci = call.args[2].args[0]
    m, n = call.args[5:7]
    rect = _rectangle(call, stmt, analyzer)
    if rect is None:
        return None
    i, j, body = rect
    bindings = {}
    if isinstance(body, tirx.SeqStmt):
        for bind in body.seq[:-1]:
            if not isinstance(bind, tirx.Bind) or bind.value.dtype != "int32":
                return None
            bindings[bind.var] = tirx.stmt_functor.substitute(bind.value, bindings)
        body = body.seq[-1]
    if not isinstance(body, tirx.BufferStore) or body.predicate is not None or body.buffer.dtype != "uint8":
        return None
    q = body.buffer
    if q.data not in uses.private or q.data in uses.views or not vtcm(q) or not row_major(q, layouts):
        return None
    if len(q.shape) != 2 or not all(analyzer.can_prove_equal(x, y) for x, y in zip([*q.shape, *body.indices], [m, n, i, j], strict=True)):
        return None
    if q.strides:
        return None
    value = tirx.stmt_functor.substitute(body.value, bindings)
    terms = _byte_terms(value, analyzer)
    addend = factor = None
    if terms is None:
        summed = _sum_terms(value, analyzer)
        if summed is None:
            return None
        terms, factor, addend = summed
    add, shift, gain = terms
    if not all(isinstance(x, tirx.BufferLoad) and x.predicate is None for x in (add.a, add.b)):
        return None
    acc, bias = (add.a, add.b) if add.a.buffer.same_as(ci.buffer) else (add.b, add.a)
    if not acc.buffer.same_as(ci.buffer) or len(acc.indices) < 2:
        return None
    expected = [*ci.indices[:-2], ci.indices[-2] + i, ci.indices[-1] + j]
    if not all(analyzer.can_prove_equal(x, y) for x, y in zip(acc.indices, expected, strict=True)):
        return None

    # Only hoist pure column expressions with in-bounds, row-independent reads.
    inputs = [call.args[k].args[0].buffer for k in (0, 1)]
    bias, shift, gain = (analyzer.simplify(x) for x in (bias, shift, gain))
    for expr in (body.value, *bindings.values()):
        for node in _nodes(expr):
            if isinstance(node, tirx.Call) and getattr(node.op, "name", None) not in (
                "tirx.shift_left",
                "tirx.shift_right",
                "tirx.bitwise_and",
            ):
                return None
    columns = [bias, shift, gain]
    if factor is not None:
        factor = analyzer.simplify(factor)
        columns.append(factor)
    for expr in columns:
        reads = _column_inputs(expr, i, j, analyzer, uses, layouts, vtcm, row_major, broadcast=expr is factor)
        if reads is None:
            return None
        inputs.extend(reads)
    roots = {uses.origins.get(buf.data, buf.data) for buf in inputs}
    if not roots.issubset(uses.private) or roots.intersection((ci.buffer.data, q.data)) or uses.views.intersection(roots):
        return None
    dst = _tile_copy(following, q, roots, analyzer, uses, layouts, vtcm)
    if addend is not None:
        other = addend.buffer
        if (
            dst is None
            or other.data not in uses.private
            or other.data in uses.views
            or other.strides
            or not row_major(other, layouts)
            or not vtcm(other)
            or len(other.shape) != 2
            or not all(analyzer.can_prove_equal(x, y) for x, y in zip([*other.shape, *addend.indices], [m, n, i, j], strict=True))
        ):
            return None
        tile = _tile_copy(preceding, other, roots, analyzer, uses, layouts, vtcm, unpack=True)
        if tile is None:
            return None
        dest = uses.origins.get(dst.buffer.data, dst.buffer.data)
        source = uses.origins.get(tile.buffer.data, tile.buffer.data)
        if dest.same_as(source) and not tile.buffer.same_as(dst.buffer):
            return None
        return "hexagon.requant_sum", (dst, j, bias, shift, gain, factor, tile), True
    packed = dst is not None
    return "hexagon.requant_byte", (dst if packed else q[0, 0], j, bias, shift, gain, int(packed)), packed


def _match_window(call, loop, dst, analyzer, uses, layouts):
    """Match A[i,j] = tiled[i + constant(j // 64), j % 64] for one output row tile."""
    if not isinstance(loop, tirx.For):
        return None
    m, n, k = call.args[5:8]
    if not all(isinstance(x, tirx.IntImm) for x in (m, n, k)):
        return None
    if int(m) != 64 or int(n) % 64 or int(k) % 64 or not 64 <= int(k) <= 1024:
        return None
    panel = layouts.get(call.args[1].args[0].buffer)
    if not isinstance(panel, PanelLayout) or not panel.paired:
        return None
    first = call.args[0].args[0]
    g = first.buffer
    if g.scope() not in ("shared", "shared.dyn") or g.data not in uses.private or g.data in uses.views or uses.count[g.data] != 2:
        return None
    if g.strides or len(g.shape) != 2 or not all(analyzer.can_prove_equal(x, 0) for x in first.indices):
        return None
    rect = _rectangle(call, loop, analyzer, operand=True)
    if rect is None:
        return None
    i, j, store = rect
    if not isinstance(store, tirx.BufferStore) or not store.buffer.same_as(g) or store.predicate is not None:
        return None
    if not all(analyzer.can_prove_equal(a, b) for a, b in zip([*g.shape, *store.indices], [m, k, i, j], strict=True)):
        return None
    load = store.value
    if not isinstance(load, tirx.BufferLoad) or load.predicate is not None:
        return None
    x = load.buffer
    layout = layouts.get(x)
    if not (isinstance(layout, CroutonLayout) and layout.bits == 8 and not layout.column_tiles and not layout.transposed):
        return None
    if x.dtype != "uint8" or x.strides or len(x.shape) != 2 or not all(isinstance(z, tirx.IntImm) for z in x.shape):
        return None
    rows, channels = map(int, x.shape)
    if channels != 64 or rows % 64 or x.data in uses.views or not analyzer.can_prove_equal(x.elem_offset, 0):
        return None
    if x.data in uses.tile_views:
        start, capacity = uses.tile_views[x.data]
        if not analyzer.can_prove_equal(start % 2048, 0) or not analyzer.can_prove(start >= 0):
            return None
        if not analyzer.can_prove(start + rows * channels <= capacity):
            return None
    elif x.scope() != "global.vtcm" or x.data not in uses.private:
        return None
    root = uses.origins.get(x.data, x.data)
    if root not in uses.private or root in uses.views or root.same_as(uses.origins.get(dst.buffer.data, dst.buffer.data)):
        return None
    row, col = load.indices
    # A complete aligned panel must select a single row offset. Prove
    # this for every lane rather than sampling the first element.
    for coord in (row, col):
        if any(isinstance(node, (tirx.Call, tirx.BufferLoad)) for node in _nodes(coord)):
            return None
    lane = tirx.Var("channel", "int32")
    analyzer.bind(lane, ir.Range(0, channels))
    starts = []
    for panel in range(int(k) // channels):
        select = {j: panel * channels + lane}
        r, c = (analyzer.simplify(tirx.stmt_functor.substitute(z, select)) for z in (row, col))
        bounds = analyzer.const_int_bound(analyzer.simplify(r - i))
        if bounds.min_value != bounds.max_value or not 0 <= bounds.min_value <= rows - 64 or not analyzer.can_prove_equal(c, lane):
            return None
        starts.append(tirx.IntImm("int32", bounds.min_value))
    return x[0, 0], starts


def fuse_hmx_requant(mod, *, prepare_local=False):
    """Fuse a contiguous map after layout inference, or normalize its private local before validation."""
    build_gemm = ir.Op.get("tl.tileop.gemm").get_attr("TLOpBuilder")
    rejection = tvm_ffi.get_global_func("tl.hexagon.GemmHMXIntRejection")
    vtcm = tvm_ffi.get_global_func("tl.hexagon.IsVTCMBuffer")
    row_major = tvm_ffi.get_global_func("tl.hexagon.RowMajor")

    def rewrite_func(func, _mod, _ctx):
        if not isinstance(func.body, tirx.SBlockRealize):
            return func
        layouts = func.body.block.annotations.get("layout_map", {})
        analyzer = arith.Analyzer()
        uses = None
        promoted = {}

        def match_pair(call, stmt, preceding, following):
            nonlocal uses
            c = call.args[2].args[0].buffer
            scopes = ("local",) if prepare_local else ("local.fragment", "shared", "shared.dyn")
            if c.scope() not in scopes or c.dtype != "int32" or not analyzer.can_prove_equal(call.args[9], 1):
                return None
            if uses is None:
                uses = _Uses(analyzer)
                uses.visit_stmt(func.body)
                uses.private.difference_update(b.data for b in func.buffer_map.values())
            if c.data not in uses.private or uses.count[c.data] != 2:
                return None
            if not prepare_local:
                byte = _match_byte(call, stmt, preceding, following, analyzer, uses, layouts, vtcm, row_major)
                if byte is not None and not rejection(build_gemm(call.args, call.annotations)):
                    key, args, skip = byte
                    annotations = dict(call.annotations)
                    annotations[key] = args
                    return tirx.Evaluate(tirx.Call(call.dtype, call.op, call.args, annotations, call.span)), skip
            firsts = _match(call, stmt, analyzer)
            if firsts is None:
                return None
            dst, bias, shift = (x.buffer for x in firsts)
            a, b = (call.args[i].args[0].buffer for i in (0, 1))
            inputs = (a, b, bias, shift)
            if not vtcm(bias) or not vtcm(shift) or uses.views.intersection(buf.data for buf in (c, dst, *inputs)):
                return None
            if any(dst.data.same_as(buf.data) for buf in (c, *inputs)):
                return None
            if (
                dst.data not in uses.private
                and not all(buf.data in uses.private for buf in inputs)
                and not func.attrs.get("tirx.noalias", False)
            ):
                return None

            # Before inference explicit layouts are indexed by data Var. After
            # inference use the actual physical layouts chosen for this function.
            buffers = (dst, bias, shift)
            physical = {buf: uses.layouts[buf.data] for buf in buffers if buf.data in uses.layouts} if prepare_local else layouts
            for buf in buffers:
                strides = _strides(buf, compact=buf in physical)
                if not row_major(buf, physical) or not analyzer.can_prove_equal(strides[-1], 1):
                    return None
                if (
                    buf.scope() == "global"
                    and buf in physical
                    and not all(analyzer.can_prove_equal(x, y) for x, y in zip(strides, _strides(buf), strict=True))
                ):
                    return None
            if not analyzer.can_prove(_strides(dst, compact=dst in physical)[-2] >= call.args[6]):
                return None

            if prepare_local:
                # Parallel-indexed thread locals have no distributed ownership.
                # Only the private accumulator of this pair qualifies as a fragment.
                al, bl = uses.layouts.get(a.data), uses.layouts.get(b.data)
                if al is not None and not (isinstance(al, CroutonLayout) and al.bits == 8 and not al.column_tiles and not al.transposed):
                    return None
                if (bl is not None and not (isinstance(bl, PanelLayout) and bl.lane == 4)) or c.data in uses.layouts:
                    return None
                frag = tirx.decl_buffer(c.shape, c.dtype, name=c.name, scope="local.fragment")
                region = call.args[2]
                args = list(call.args)
                args[2] = tirx.Call(region.dtype, region.op, [frag[tuple(region.args[0].indices)], *region.args[1:]])
                if not rejection(build_gemm(args, call.annotations)):
                    promoted[c.data] = frag.data
                return None

            if rejection(build_gemm(call.args, call.annotations)):
                return None
            annotations = dict(call.annotations)
            annotations["hexagon.requant_output"] = firsts
            return tirx.Evaluate(tirx.Call(call.dtype, call.op, call.args, annotations, call.span)), False

        use_windows = not prepare_local and hexagon_arch(func.attrs.get("target") if func.attrs else None) == "v73"

        def rewrite(seq):
            out = []
            skip = False
            for idx, stmt in enumerate(seq.seq):
                if skip:
                    skip = False
                    continue
                if out and isinstance(stmt, tirx.For) and _call(out[-1], "tl.tileop.gemm"):
                    following = seq.seq[idx + 1] if idx + 1 < len(seq.seq) else None
                    fused = match_pair(out[-1].value, stmt, out[-2] if len(out) > 1 else None, following)
                    if fused is not None:
                        out[-1], skip = fused
                        gemm = out[-1].value
                        if "hexagon.requant_sum" in gemm.annotations:
                            del out[-2]
                        elif use_windows and len(out) > 1 and "hexagon.requant_byte" in gemm.annotations:
                            dst = gemm.annotations["hexagon.requant_byte"][0]
                            window = _match_window(gemm, out[-2], dst, analyzer, uses, layouts)
                            if window is not None:
                                annotations = dict(gemm.annotations)
                                annotations["hexagon.hmx_window"] = window
                                out[-2:] = [tirx.Evaluate(tirx.Call(gemm.dtype, gemm.op, gemm.args, annotations, gemm.span))]
                        continue
                out.append(stmt)
            if len(out) == len(seq.seq):
                return seq
            return out[0] if len(out) == 1 else tirx.SeqStmt(out)

        body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.SeqStmt"])
        if promoted:
            body = tirx.stmt_functor.substitute(body, promoted)
        return func.with_body(body)

    name = "PrepareLocalHMXRequant" if prepare_local else "FuseHMXRequant"
    return transform.Sequential([tirx.transform.prim_func_pass(rewrite_func, opt_level=0, name="tl.hexagon." + name)])(mod)


def normalize_local_hmx_requant(mod):
    return fuse_hmx_requant(mod, prepare_local=True)
