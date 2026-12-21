"""Load the vectors of several map iterations before storing any.

LLVM software-pipelines a loop only when it can tell the loop's stores from
the next iterations' loads. The buffers of a tile program are offsets into one
VTCM arena or views into one workspace, so it usually cannot: a map then runs
one iteration at a time, its dependent chain of HVX operations end to end.
Unrolling alone does not help, as each copy still stores before the next
loads.

This pass unrolls the innermost loop of a vectorized map by a small factor and
orders the copies so that every copy loads and computes into registers
(locals and bound values) before the first copy stores. LLVM then interleaves
the independent chains of the copies. Moving copy u + 1's loads above copy u's
stores is legal when no store of the loop can reach a load of the loop, which
the pass proves from the buffers' byte ranges (``BufferRegions``), or, for an
in-place map, from the store and the load using the same index of a vector
that advances by at least its length each iteration. The stores keep their
order, and each value is computed by the same operations, so results do not
change.
"""

from tvm import arith, ir, tirx
from tvm.tirx.stmt_functor import post_order_visit, substitute
from tilelang.ir import get_stmt_span, stamp_stmt_spans

from .buffer_regions import BufferRegions
from .hoist_broadcast_scalars import call_effect
from .loop_markers import constraints

LEXICAL_SCOPE = "lexical_alloc_scope"
# Copies per iteration by the vector registers one copy keeps live: its loads
# and its stored vectors. HVX has 32 registers; a map's constants take some.
REGISTER_BUDGET = 16
MAX_COPIES = 4
# LLVM may still software-pipeline the batched loop: keep enough iterations
# that its prologue and epilogue stay small.
MIN_TRIPS = 4


def _flatten(stmt, out):
    if isinstance(stmt, tirx.SeqStmt):
        for s in stmt.seq:
            _flatten(s, out)
    else:
        out.append(stmt)
    return out


def _is_local(buffer):
    return buffer.scope() == "local"


class _Body:
    """A loop body split into the statements that write registers and the
    stores to memory."""

    def __init__(self, loop):
        self.ok = False
        body = loop.body
        self.scope = None
        if isinstance(body, tirx.AttrStmt) and body.attr_key == LEXICAL_SCOPE:
            self.scope = body
            body = body.body
        self.allocs, self.compute, self.stores = [], [], []
        self.locals = set()
        read_by_stores = set()
        stored = set()
        for stmt in _flatten(body, []):
            if isinstance(stmt, tirx.AllocBuffer):
                if not _is_local(stmt.buffer) or stmt.annotations:
                    return
                self.allocs.append(stmt)
                self.locals.add(stmt.buffer.data)
                continue
            # Every load moves above every store: none may read memory that an
            # earlier statement of the iteration stores.
            if any(data in stored for data in _memory_reads([stmt], set(), data_only=True)):
                return
            written = self._written(stmt)
            if written is None:
                return
            if all(b.data in self.locals for b in written):
                # A register statement may not overwrite what an earlier store
                # still reads.
                if any(b.data in read_by_stores for b in written):
                    return
                self.compute.append(stmt)
                continue
            if not isinstance(stmt, tirx.BufferStore) or stmt.predicate is not None or _is_local(stmt.buffer):
                # A local of an enclosing scope is a register of the outer loop.
                return
            if any(_has_load_or_call(i) for i in stmt.indices):
                return
            loads = []
            post_order_visit(stmt.value, lambda n, loads=loads: loads.append(n.buffer.data) if isinstance(n, tirx.BufferLoad) else None)
            read_by_stores.update(d for d in loads if d in self.locals)
            self.stores.append(stmt)
            stored.add(stmt.buffer.data)
        self.ok = bool(self.stores)

    def _written(self, stmt):
        """The buffers a register statement or store writes, or None when the
        statement does anything else."""
        if isinstance(stmt, tirx.BufferStore):
            return [stmt.buffer] if self._pure(stmt.value) else None
        if isinstance(stmt, tirx.Bind):
            return [] if self._pure(stmt.value) else None
        if isinstance(stmt, tirx.For):
            if stmt.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED) or stmt.thread_binding is not None:
                return None
            inner = _flatten(stmt.body, [])
            if not all(isinstance(s, tirx.BufferStore) and s.buffer.data in self.locals and self._pure(s.value) for s in inner):
                return None
            return [s.buffer for s in inner]
        return None

    @staticmethod
    def _pure(expr):
        calls = []
        post_order_visit(expr, lambda n: calls.append(n) if isinstance(n, tirx.Call) else None)
        return all(call_effect(c) <= 2 for c in calls)


def _has_load_or_call(expr):
    found = []
    post_order_visit(expr, lambda n: found.append(n) if isinstance(n, (tirx.BufferLoad, tirx.Call)) else None)
    return bool(found)


def _memory_reads(stmts, locals_, data_only=False):
    """(buffer, indices or None) of every memory read of the statements; None
    for a buffer whose address a call takes. With data_only, the buffers'
    data variables."""
    reads = []

    def visit(n):
        if isinstance(n, tirx.BufferLoad) and n.buffer.data not in locals_:
            reads.append((n.buffer, n.indices))
        elif isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.address_of":
            arg = n.args[0]
            if isinstance(arg, tirx.BufferLoad) and arg.buffer.data not in locals_:
                reads.append((arg.buffer, None))

    for stmt in stmts:
        post_order_visit(stmt, visit)
    if data_only:
        return [buffer.data for buffer, _ in reads]
    return reads


def _vector_registers(stmts, locals_):
    count = 0

    def visit(n):
        nonlocal count
        if isinstance(n, tirx.BufferLoad) and n.buffer.data not in locals_ and n.dtype.lanes > 1:
            count += max(1, n.dtype.bits * n.dtype.lanes // 1024)

    for stmt in stmts:
        post_order_visit(stmt, visit)
    for stmt in stmts:
        if isinstance(stmt, tirx.BufferStore) and stmt.buffer.data not in locals_ and stmt.value.dtype.lanes > 1:
            count += max(1, stmt.value.dtype.bits * stmt.value.dtype.lanes // 1024)
    return count


@tirx.functor.mutator
class _Batcher(tirx.PyStmtExprMutator):
    def __init__(self, regions, batch_panels):
        super().__init__()
        self.regions = regions
        self.analyzer = arith.Analyzer()
        self.volatile = 0
        self.batch_panels = batch_panels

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

    def _independent(self, loop, body):
        """Whether no store of the loop reaches a load of a later iteration."""
        stores = body.stores
        reads = _memory_reads(body.compute + [s.value for s in stores], body.locals)
        for store in stores:
            for buffer, indices in reads:
                if not buffer.data.same_as(store.buffer.data):
                    if not self.regions.disjoint(buffer, store.buffer):
                        return False
                    continue
                # In place: the same element of the same iteration only.
                if indices is None or len(indices) != 1 or len(store.indices) != 1:
                    return False
                if not tirx.analysis.expr_deep_equal(indices[0], store.indices[0]):
                    return False
                index = store.indices[0]
                base, lanes = (index.base, index.lanes) if isinstance(index, tirx.Ramp) else (index, 1)
                if isinstance(index, tirx.Ramp) and not self.analyzer.can_prove(index.stride == 1):
                    return False
                step = self.analyzer.simplify(substitute(base, {loop.loop_var: loop.loop_var + 1}) - base)
                if not (self.analyzer.can_prove(step >= lanes) or self.analyzer.can_prove(step <= -lanes)):
                    return False
        return True

    def _shared_object(self, body):
        """Whether LLVM sees some store of the loop and one of its loads as
        offsets into one object, and so cannot pipeline the loop itself. A
        loop over distinct objects (exclusive arena buffers, parameters) keeps
        its schedule."""
        reads = _memory_reads(body.compute + [s.value for s in body.stores], body.locals)
        for store in body.stores:
            w = self.regions.llvm_object(store.buffer)
            for buffer, _ in reads:
                r = self.regions.llvm_object(buffer)
                if w is None and r is None:
                    return True
                if w is not None and r is not None and w.same_as(r) and not buffer.data.same_as(store.buffer.data):
                    return True
        return False

    def _copies(self, loop, body):
        live = _vector_registers(body.compute + body.stores, body.locals)
        copies = min(MAX_COPIES, max(1, REGISTER_BUDGET // max(1, live)))
        extent = loop.extent.value
        while copies > 1 and (extent % copies or extent < MIN_TRIPS * copies):
            copies -= 1
        return copies

    def _rename(self, stmts, allocs, mapping):
        """Copies of the statements with fresh locals, bound values and loops."""
        buffers = {}
        for alloc in allocs:
            old = alloc.buffer
            data = tirx.Var(old.data.name, old.data.type_annotation)
            buffers[old.data] = tirx.decl_buffer(old.shape, old.dtype, old.name, data=data, scope=old.scope())
        variables = dict(mapping)

        def bound(node):
            if isinstance(node, tirx.For):
                variables[node.loop_var] = tirx.Var(node.loop_var.name, node.loop_var.dtype)
            elif isinstance(node, (tirx.Bind, tirx.Let)):
                variables[node.var] = tirx.Var(node.var.name, node.var.dtype)

        for stmt in stmts:
            post_order_visit(stmt, bound)
        renamer = _Renamer(buffers, variables)
        new_allocs = [tirx.AllocBuffer(buffers[a.buffer.data]) for a in allocs]
        return new_allocs, [renamer.visit_stmt(s) for s in stmts]

    def _panel(self, loop):
        """Stage the eight vector results of a packed Q4 map before writing
        the first byte. Keep the store loop intact for panel sum fusion."""
        store = loop.body
        if (
            loop.extent.value != 8
            or not self.analyzer.can_prove(loop.min == 0)
            or not isinstance(store, tirx.BufferStore)
            or store.value.dtype != "int8x128"
            or not isinstance(store.value, tirx.Call)
            or getattr(store.value.op, "name", "") != "tl.hexagon_mul_round_high_bytes"
            or not _Body(loop).ok
        ):
            return loop
        _, raw, factors = store.value.args

        def operand(call, name, arg):
            if not isinstance(call, tirx.Call) or getattr(call.op, "name", "") != name:
                return None
            address = call.args[arg]
            if isinstance(address, tirx.Call) and getattr(address.op, "name", "") == "tirx.address_of":
                load = address.args[0]
                if isinstance(load, tirx.BufferLoad):
                    return load.buffer
            return None

        packed = operand(raw, "tl.hexagon_load_widened_nibbles", 0)
        scale = operand(factors, "tl.hexagon_load_repeat", 3)
        if packed is None or packed.dtype != "int4" or scale is None or scale.dtype != "int16":
            return loop
        # Widened loads read a packed array. BufferRegions conservatively
        # charges a full byte per int4 for arbitrary opaque operands.
        if not self.analyzer.can_prove(packed.elem_offset == 0):
            return loop
        for source, _ in _memory_reads([store.value], set()):
            if self.regions.disjoint(source, store.buffer):
                continue
            a, b = self.regions.region(source), self.regions.region(store.buffer)
            if (
                not source.same_as(packed)
                or a is None
                or b is None
                or not a[0].same_as(b[0])
                or not self.analyzer.can_prove(a[1] + tirx.ceildiv(a[2], 2) <= b[1])
            ):
                return loop
        tmp = tirx.decl_buffer((8 * 128,), "int8", name="panel_group", scope="local")
        i = tirx.Var("load", loop.loop_var.dtype)
        value = substitute(store.value, {loop.loop_var: i})
        load = tirx.BufferStore(tmp, value, [tirx.Ramp(i * 128, 1, 128)])
        write = tirx.BufferStore(store.buffer, tirx.BufferLoad(tmp, [tirx.Ramp(loop.loop_var * 128, 1, 128)]), store.indices)
        read_loop = tirx.For(i, loop.min, loop.extent, loop.kind, load, None, loop.annotations)
        write_loop = tirx.For(loop.loop_var, loop.min, loop.extent, loop.kind, write, None, loop.annotations)
        result = tirx.SeqStmt([tirx.AllocBuffer(tmp), read_loop, write_loop])
        stamp_stmt_spans(result, get_stmt_span(loop))
        return result

    def visit_for_(self, op):
        body = self.visit_stmt(op.body)
        loop = (
            op
            if body.same_as(op.body)
            else tirx.For(op.loop_var, op.min, op.extent, op.kind, body, op.thread_binding, op.annotations, op.step)
        )
        if (
            self.volatile
            or loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED)
            or loop.thread_binding is not None
            or not isinstance(loop.extent, tirx.IntImm)
            or (loop.step is not None and not self.analyzer.can_prove(loop.step == 1))
        ):
            return loop
        if constraints(loop):
            if (
                self.batch_panels
                and list(loop.annotations) == ["hexagon.unroll_count"]
                and int(loop.annotations["hexagon.unroll_count"]) == 8
            ):
                return self._panel(loop)
            return loop
        parts = _Body(loop)
        if not parts.ok or not any(s.value.dtype.lanes > 1 for s in parts.stores):
            return loop
        copies = self._copies(loop, parts)
        if copies < 2:
            return loop
        self.analyzer.bind(loop.loop_var, ir.Range.from_min_extent(loop.min, loop.extent))
        if not self._shared_object(parts) or not self._independent(loop, parts):
            return loop
        outer = tirx.Var(loop.loop_var.name, loop.loop_var.dtype)
        allocs, compute, stores = [], [], []
        for u in range(copies):
            index = loop.min + outer * copies + u
            # Each store's value is bound to a register in the compute part.
            values, kept = [], []
            for store in parts.stores:
                if any(isinstance(n, tirx.BufferLoad) and n.buffer.data not in parts.locals for n in _nodes(store.value)):
                    var = tirx.Var("value", store.value.dtype)
                    values.append(tirx.Bind(var, store.value))
                    kept.append(tirx.BufferStore(store.buffer, var, store.indices))
                else:
                    kept.append(store)
            new_allocs, renamed = self._rename(parts.compute + values + kept, parts.allocs, {loop.loop_var: index})
            allocs += new_allocs
            n = len(parts.compute) + len(values)
            compute += renamed[:n]
            stores += renamed[n:]
        new_body = tirx.SeqStmt(allocs + compute + stores)
        if parts.scope is not None:
            new_body = tirx.AttrStmt(parts.scope.node, LEXICAL_SCOPE, parts.scope.value, new_body)
        trips = tirx.const(loop.extent.value // copies, loop.loop_var.dtype)
        result = tirx.For(outer, tirx.const(0, loop.loop_var.dtype), trips, loop.kind, new_body)
        stamp_stmt_spans(result, get_stmt_span(loop))
        return result


def _nodes(expr):
    found = []
    post_order_visit(expr, found.append)
    return found


@tirx.functor.mutator
class _Renamer(tirx.PyStmtExprMutator):
    def __init__(self, buffers, variables):
        super().__init__()
        self.buffers = buffers
        self.variables = variables

    def visit_var_(self, op):
        return self.variables.get(op, op)

    def _buffer(self, buffer):
        return self.buffers.get(buffer.data, buffer)

    def visit_buffer_load_(self, op):
        indices = [self.visit_expr(i) for i in op.indices]
        return tirx.BufferLoad(self._buffer(op.buffer), indices, op.predicate)

    def visit_buffer_store_(self, op):
        value = self.visit_expr(op.value)
        indices = [self.visit_expr(i) for i in op.indices]
        return tirx.BufferStore(self._buffer(op.buffer), value, indices, op.predicate)

    def visit_bind_(self, op):
        return tirx.Bind(self.variables.get(op.var, op.var), self.visit_expr(op.value))

    def visit_let_(self, op):
        return tirx.Let(self.variables.get(op.var, op.var), self.visit_expr(op.value), self.visit_expr(op.body))

    def visit_for_(self, op):
        return tirx.For(
            self.variables.get(op.loop_var, op.loop_var),
            self.visit_expr(op.min),
            self.visit_expr(op.extent),
            op.kind,
            self.visit_stmt(op.body),
            op.thread_binding,
            op.annotations,
            op.step,
        )


def BatchMapLoads(*, batch_panels=False):
    """Interleave independent iterations of the innermost loops of vector maps.

    Runs after the VTCM arena is laid out, when ``BufferRegions`` can prove
    that a loop's stores do not reach its loads. With batch_panels, also
    stage eight Q4 conversion vectors in registers before the panel stores.
    """

    def transform(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if target is None or target.kind.name != "hexagon":
            return func
        return func.with_body(_Batcher(BufferRegions(func), batch_panels).visit_stmt(func.body))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.BatchMapLoads")
