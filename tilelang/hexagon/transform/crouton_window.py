"""Keep maxima of neighboring byte rows in Crouton layout."""

from collections import Counter

from tvm import arith, ir, tirx

from .buffer_regions import BufferRegions


@tirx.functor.visitor
class _Uses(tirx.PyStmtExprVisitor):
    """Count each access, including escapes of a temporary's pointer."""

    def __init__(self):
        super().__init__()
        self.count = Counter()

    def visit_buffer_load_(self, load):
        self.count[load.buffer.data] += 1
        for index in load.indices:
            self.visit_expr(index)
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
        self.count[var] += 1


def _copy(stmt, pack):
    if not isinstance(stmt, tirx.Evaluate) or not isinstance(stmt.value, tirx.Call):
        return None
    call = stmt.value
    if getattr(call.op, "name", None) != "tl.hexagon_crouton_copy" or len(call.args) != 12:
        return None
    args = call.args
    if not all(isinstance(x, tirx.StringImm) for x in args[:2]):
        return None
    if args[0].value != ("true" if pack else "false") or args[1].value != "false":
        return None
    return args


def _base(ptr):
    if not isinstance(ptr, tirx.Call) or getattr(ptr.op, "name", None) != "tirx.tvm_access_ptr" or len(ptr.args) != 5:
        return None
    dtype, data, offset, extent, _ = ptr.args
    if dtype.dtype != "uint8" or not isinstance(data, tirx.Var) or not isinstance(offset, tirx.IntImm) or offset.value != 0:
        return None
    return tirx.decl_buffer((extent,), "uint8", data=data)


def _max_inputs(expr):
    if isinstance(expr, tirx.Max):
        return _max_inputs(expr.a) + _max_inputs(expr.b)
    return [expr]


def _flat(buffer, data):
    return (
        buffer.data.same_as(data)
        and buffer.dtype == "uint8"
        and not buffer.strides
        and isinstance(buffer.elem_offset, tirx.IntImm)
        and buffer.elem_offset.value == 0
    )


def _window(terms, i, j, m, n, height, analyzer):
    """Recover a consecutive window regardless of operand order or grouping."""
    for stride in (1, 2):
        if height < m * stride:
            continue
        for left in (0, 1):
            right = len(terms) - left - 1
            expected = []
            for delta in range(-left, right + 1):
                row = i * stride + delta
                if delta < 0:
                    row = tirx.Max(row, 0)
                if (m - 1) * stride + delta >= height:
                    row = tirx.Min(row, height - 1)
                expected.append(row * n + j)
            for term in terms:
                for k, index in enumerate(expected):
                    if analyzer.can_prove_equal(term.indices[0], index):
                        expected.pop(k)
                        break
                else:
                    break
            if not expected:
                return stride, left, right, height - m * stride
    return None


def _match(src, rows, dst, uses, regions, analyzer):
    if not isinstance(rows, tirx.For) or not isinstance(rows.body, tirx.For):
        return None
    cols = rows.body
    y = cols.body
    if not isinstance(y, tirx.BufferStore) or y.predicate is not None or len(y.indices) != 1:
        return None
    if not all(isinstance(v, tirx.IntImm) and v.value > 0 for v in (rows.extent, cols.extent)):
        return None
    m, n = rows.extent.value, cols.extent.value
    if m % 4 or n % 32:
        return None
    if any(
        (loop.step is not None and not analyzer.can_prove_equal(loop.step, 1)) or not analyzer.can_prove_equal(loop.min, 0)
        for loop in (rows, cols)
    ):
        return None
    # Contiguous temporary matrices and complete groups of four output rows.
    if not isinstance(src[7], tirx.IntImm) or not analyzer.can_prove_equal(dst[7], m):
        return None
    for args in (src, dst):
        if not all(analyzer.can_prove_equal(args[idx], expected) for idx, expected in ((4, n // 32), (6, 0), (8, n), (10, n), (11, 1))):
            return None
    if not analyzer.can_prove_equal(src[5], 0) or not analyzer.can_prove_equal(dst[5] % 4, 0):
        return None
    start, end, x, tmp = (_base(ptr) for ptr in (src[2], dst[2], src[9], dst[9]))
    if any(buf is None for buf in (start, end, x, tmp)) or not regions.disjoint(start, end):
        return None
    if x.data not in regions.allocations or tmp.data not in regions.allocations or not _flat(y.buffer, tmp.data):
        return None
    terms = _max_inputs(y.value)
    if len(terms) not in (2, 3):
        return None
    # One unpack, a read per tap, one result store and one pack.
    if uses[x.data] != 1 + len(terms) or uses[tmp.data] != 2 or x.data.same_as(tmp.data):
        return None
    for term in terms:
        if not isinstance(term, tirx.BufferLoad) or term.predicate is not None or not _flat(term.buffer, x.data) or len(term.indices) != 1:
            return None
    i, j = rows.loop_var, cols.loop_var
    if not analyzer.can_prove_equal(y.indices[0], i * n + j):
        return None
    window = _window(terms, i, j, m, n, src[7].value, analyzer)
    if window is None:
        return None
    return tirx.Evaluate(tirx.call_intrin("void", ir.Op.get("tl.hexagon_crouton_window_max"), dst[2], src[2], dst[5], m, n // 32, *window))


def fuse_crouton_window(mod):
    """Recognize a byte window maximum after flattening the layout copies."""

    @tirx.transform.prim_func_pass(opt_level=0)
    def lower(func, _mod, _ctx):
        regions = None
        uses = _Uses()
        analyzer = arith.Analyzer()

        def rewrite(seq):
            nonlocal regions
            result = []
            for stmt in seq.seq:
                dst = _copy(stmt, True)
                src = _copy(result[-2], False) if len(result) >= 2 and dst is not None else None
                if src is not None:
                    if regions is None:
                        regions = BufferRegions(func)
                        uses.visit_stmt(func.body)
                    fused = _match(src, result[-1], dst, uses.count, regions, analyzer)
                    if fused is not None:
                        del result[-2:]
                        stmt = fused
                result.append(stmt)
            if len(result) == len(seq.seq):
                return seq
            return result[0] if len(result) == 1 else tirx.SeqStmt(result)

        body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.SeqStmt"])
        return func.with_body(body)

    return lower(mod)
