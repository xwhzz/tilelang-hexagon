"""Vectorize small interleaved groups that survive contiguous loop vectorization."""

from tvm import arith, ir, tirx
from tilelang.ir import get_stmt_span, stamp_stmt_spans
from tvm.tirx.stmt_functor import ir_transform, post_order_visit


def _select(vectors, indices):
    """Select one register of lanes using at most two sources per shuffle."""
    width = len(indices)
    used = sorted({i // width for i in indices if i is not None})
    # Keep unused lanes a permutation too. Repeating the first index
    # as filler can corrupt lane zero in the SDK shuffle lowering.
    if None in indices:
        free = iter(i for slot in used for i in range(width * slot, width * (slot + 1)) if i not in indices)
        indices = [next(free) if i is None else i for i in indices]
    if len(used) == 1 and indices == list(range(used[0] * width, (used[0] + 1) * width)):
        return vectors[used[0]]
    if len(used) <= 2:
        order = [used.index(i // width) * width + i % width for i in indices]
        return tirx.Shuffle([vectors[i] for i in used], order)
    # Each source contributes to only one half of the final shuffle.
    left = [i if i // width in used[:2] else None for i in indices]
    right = [i if i // width in used[2:] else None for i in indices]
    order = [j if i // width in used[:2] else j + width for j, i in enumerate(indices)]
    return tirx.Shuffle([_select(vectors, left), _select(vectors, right)], order)


class _Unsupported(Exception):
    pass


def _check(condition):
    if not condition:
        raise _Unsupported


class _Group:
    def __init__(self, loop, stores, owned):
        self.loop = loop
        self.stores = stores
        self.owned = owned
        self.analyzer = arith.Analyzer()
        self.dtype = stores[0].buffer.dtype
        self.width = 64 if self.dtype == "float16" else 32
        self.outputs = {store.buffer.data for store in stores}
        self.interleaved = False
        self.loads = []
        self.sources = []
        for store in self.stores:
            first = len(self.loads)
            post_order_visit(store.value, lambda node: self.loads.append(node) if isinstance(node, tirx.BufferLoad) else None)
            self.sources.append([load.buffer.data for load in self.loads[first:]])

    def _linear(self, access):
        """Return the address at iteration zero and a small forward stride."""
        _check(access.buffer.data in self.owned and access.buffer.dtype == self.dtype)
        _check(self.analyzer.can_prove(access.buffer.elem_offset == 0))
        _check(len(access.indices) == 1 and access.predicate is None)
        _check(not access.buffer.strides or len(access.buffer.strides) == 1 and self.analyzer.can_prove(access.buffer.strides[0] == 1))
        index = access.indices[0]
        _check(index.dtype in ("int32", "int64"))
        # No data-dependent indexing, opaque operations or side effects.
        forbidden = []
        post_order_visit(index, lambda n: forbidden.append(n) if isinstance(n, (tirx.BufferLoad, tirx.Call)) else None)
        _check(not forbidden)
        coeff = arith.detect_linear_equation(index, [self.loop.loop_var])
        if not len(coeff) and index.dtype == "int64" and self.dtype in ("int32", "uint32"):
            # Flat buffer addresses can widen a 32-bit induction variable
            # before the stride multiplication. Treat only this exact cast
            # as a 64-bit variable and reject any surviving narrow uses.
            wide = tirx.Var("wide", "int64")

            def widen(node):
                if node.dtype == "int64" and node.value.same_as(self.loop.loop_var):
                    return wide
                return None

            address = ir_transform(tirx.Evaluate(index), widen, None, ["tirx.Cast"]).value
            narrow = []
            post_order_visit(address, lambda n: narrow.append(n) if n.same_as(self.loop.loop_var) else None)
            _check(not narrow)
            coeff = arith.detect_linear_equation(address, [wide])
        _check(len(coeff) == 2)
        stride, base = coeff
        _check(isinstance(stride, tirx.IntImm) and 0 <= stride.value <= 4)
        return base, stride.value

    def _bind(self, value):
        v = tirx.Var("lanes", value.dtype)
        self.body.append(tirx.Bind(v, value))
        return v

    def _load(self, load):
        _check(load.buffer.data not in self.outputs and len(load.indices) == 1)
        repeat = 1
        expr = load.indices[0]
        if isinstance(expr, tirx.FloorDiv) and expr.a.same_as(self.loop.loop_var) and isinstance(expr.b, tirx.IntImm):
            repeat = expr.b.value
            _check(load.predicate is None and 2 <= repeat <= 4 and isinstance(self.offset, int))
            base, step = self._linear(tirx.BufferLoad(load.buffer, [expr.a]))
        else:
            base, step = self._linear(load)
        if step == 0:
            return tirx.Broadcast(load, self.width)
        self.interleaved |= step > 1
        # Adjacent fields of a record reuse the same register loads. Bound
        # the combined interval by the first and last lanes actually read.
        first = last = 0
        if step > 1:
            for node in self.loads:
                if not node.buffer.same_as(load.buffer):
                    continue
                other, stride = self._linear(node)
                if step == stride:
                    diff = self.analyzer.simplify(other - base)
                    if isinstance(diff, tirx.IntImm) and abs(diff.value) < step:
                        first = min(first, diff.value)
                        last = max(last, diff.value)

        begin = self.offset if repeat == 1 else self.offset // repeat
        start = self.analyzer.simplify(base + begin * step + first)
        extent = (self.count - 1) * step + 1 + last - first
        if repeat != 1:
            extent = (self.offset + self.count - 1) // repeat - begin + 1
        _check(extent <= 4 * self.width)
        vectors = []
        for j in range(0, extent, self.width):
            count = min(extent - j, self.width)
            at = self.analyzer.simplify(start + j)
            for data, index, n, var in self.cache:
                if n == count and data.same_as(load.buffer) and self.analyzer.can_prove_equal(at, index):
                    vectors.append(var)
                    break
            else:
                ptr = tirx.address_of(tirx.BufferLoad(load.buffer, [at]))
                args = [tirx.StringImm(str(self.width)), ptr, tirx.IntImm("int32", count)]
                source = tirx.Call(f"{self.dtype}x{self.width}", ir.Op.get("tl.hexagon_load_lanes"), args)
                result = self._bind(source)
                self.cache.append((load.buffer, at, count, result))
                vectors.append(result)
        if repeat == 1:
            lanes = [i * step - first for i in range(self.count)]
        else:
            # An SDK shuffle with duplicate indices can lose live lanes.
            # Duplicate with a native two-way interleave. Three copies
            # select three distinct lanes out of each group of four.
            copies = 4 if repeat == 3 else repeat
            _check(len(vectors) == 1 and extent * copies <= self.width)
            value = vectors[0]
            vectors = [self._bind(tirx.call_pure_extern(value.dtype, "tl_hvx_duplicate_lanes", value, copies))]
            lanes = [i // repeat * copies + i % repeat for i in range(self.count)]
        return _select(vectors, lanes + [None] * (self.width - self.count))

    def _map(self, value):
        if isinstance(value, tirx.BufferLoad):
            return self._load(value)
        if isinstance(value, (tirx.FloatImm, tirx.Var)) and value.dtype == self.dtype:
            return tirx.Broadcast(value, self.width)
        if isinstance(value, (tirx.Add, tirx.Sub, tirx.Mul, tirx.Min, tirx.Max)):
            return type(value)(self._map(value.a), self._map(value.b))
        raise _Unsupported

    def _emit(self, dst, base, value, count):
        if count == self.width:
            return tirx.BufferStore(dst, value, [tirx.Ramp(base, 1, self.width)])
        ptr = tirx.address_of(tirx.BufferLoad(dst, [base]))
        return tirx.Evaluate(tirx.call_extern("void", "tl_hvx_store_lanes", ptr, value, count))

    def rewrite(self):
        destinations = [self._linear(s) for s in self.stores]
        group = len(self.stores)
        extent = self.loop.extent.value
        together = len(self.outputs) == 1 and destinations[0][1] == group
        words = self.dtype in ("int32", "uint32")
        if words:
            _check(together and group >= 2)
            _check(all(self._linear(s.value)[1] == 1 for s in self.stores))
        if together:
            # LLVM can compose adjacent shuffles, lose a duplicated lane
            # zero in the final permutation, and silently emit a zero.
            # Keep duplicate fields in their original loop.
            seen = []
            for store, sources in zip(self.stores, self.sources, strict=True):
                for data, value in seen:
                    same_sources = len(sources) == len(data) and all(a.same_as(b) for a, b in zip(sources, data, strict=True))
                    _check(not same_sources or not ir.structural_equal(store.value, value))
                seen.append((sources, store.value))
            _check(all(s.buffer.same_as(self.stores[0].buffer) for s in self.stores))
            base = destinations[0][0]
            for i, (start, step) in enumerate(destinations):
                _check(step == group and self.analyzer.can_prove(start == base + i))
            self.interleaved = group > 1
        else:
            # Splitting to planes of one buffer is legal only when all
            # intervals are disjoint over the original iteration space.
            for i, (start, step) in enumerate(destinations):
                _check(step == 1)
                for j, (previous, _) in enumerate(destinations[:i]):
                    a = self.stores[i].buffer
                    b = self.stores[j].buffer
                    if a.data.same_as(b.data):
                        _check(a.same_as(b))
                        _check(self.analyzer.can_prove(start >= previous + extent) or self.analyzer.can_prove(previous >= start + extent))
        tile = tirx.Var("tile", "int32")
        full, tail = divmod(extent, self.width)

        def block(offset, count):
            self.offset = offset
            self.count = count
            self.body = []
            self.cache = []
            values = []
            for store in self.stores:
                value = self._map(store.value)
                if together and isinstance(value, tirx.Shuffle):
                    # A compiler can compose a field extraction with the
                    # following pack and lose a live lane of a short group.
                    value = tirx.call_pure_extern(value.dtype, "tl_hvx_keep_lanes", value)
                values.append(self._bind(value))
            _check(self.interleaved and self.cache)
            if together:
                if words:
                    # The native shuffle printer accepts FP32 registers.
                    # Only reinterpret bits across the permutation.
                    values = [self._bind(tirx.reinterpret("float32x32", v)) for v in values]
                for j in range(0, count * group, self.width):
                    valid = min(count * group - j, self.width)
                    lanes = [i % group * self.width + i // group for i in range(j, j + valid)]
                    packed = _select(values, lanes + [None] * (self.width - valid))
                    if words:
                        packed = tirx.reinterpret(f"{self.dtype}x32", self._bind(packed))
                    self.body.append(self._emit(self.stores[0].buffer, base + offset * group + j, packed, valid))
            else:
                for i, store in enumerate(self.stores):
                    self.body.append(self._emit(store.buffer, destinations[i][0] + offset, values[i], count))
            return tirx.SeqStmt(self.body)

        parts = []
        if full:
            parts.append(tirx.For(tile, 0, full, tirx.ForKind.SERIAL, block(tile * self.width, self.width)))
        if tail:
            parts.append(block(full * self.width, tail))
        return tirx.SeqStmt(parts) if len(parts) == 2 else parts[0]


def InterleavedGroups():
    """Pack 32-bit words, or pack and split FP16 or FP32 fields in 128-byte vectors.

    Run after vectorization and before storage reuse. The loop body must
    contain only direct, independent stores. A destination is either a
    complete group of consecutive fields or a separate contiguous array.
    """

    def transform(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if (
            _ctx.config.get("tirx.disable_vectorize", False)
            or target is None
            or target.kind.name != "hexagon"
            or int(target.attrs.get("min_vector_bits", 0)) != 1024
            or int(target.attrs.get("max_vector_bits", 0)) != 1024
            or not target.attrs.get("supports_unaligned_vector_access", False)
        ):
            return func
        # The Hexagon printer treats buffer parameters as restricted
        # unless the function explicitly exempts them.
        if func.attrs.get("tl.non_restrict_params") or not func.attrs.get("tirx.noalias", True):
            return func
        owned = {b.data for b in func.buffer_map.values()}

        volatile = False

        def collect(node):
            nonlocal volatile
            if isinstance(node, tirx.AttrStmt) and node.attr_key in ("volatile_scope", "pragma_volatile"):
                volatile = True
            if isinstance(node, tirx.AllocBuffer):
                owned.add(node.buffer.data)

        def visit(loop):
            if loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED) or loop.annotations:
                return None
            if (
                loop.loop_var.dtype != "int32"
                or loop.step is not None
                and not (isinstance(loop.step, tirx.IntImm) and loop.step.value == 1)
            ):
                return None
            if not isinstance(loop.min, tirx.IntImm) or loop.min.value or not isinstance(loop.extent, tirx.IntImm) or loop.extent.value < 8:
                return None
            stores = list(loop.body.seq) if isinstance(loop.body, tirx.SeqStmt) else [loop.body]
            if not 1 <= len(stores) <= 4 or not all(isinstance(s, tirx.BufferStore) for s in stores):
                return None
            if stores[0].buffer.dtype in ("int32", "uint32"):
                if not all(isinstance(s.value, tirx.BufferLoad) for s in stores):
                    return None
            elif stores[0].buffer.dtype not in ("float16", "float32"):
                return None
            if any(s.value.dtype != stores[0].buffer.dtype for s in stores):
                return None
            try:
                result = _Group(loop, stores, owned).rewrite()
                stamp_stmt_spans(result, get_stmt_span(loop))
                return result
            except _Unsupported:
                return None

        ir_transform(func.body, collect, None, ["tirx.AttrStmt", "tirx.AllocBuffer"])
        if volatile:
            return func
        return func.with_body(ir_transform(func.body, None, visit, ["tirx.For"]))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.InterleavedGroups")
