"""Panel reductions: forward a panel through the common DSL's fragment staging,
join two sums of one panel, and fuse sums into the map that stores the panel."""

from collections import Counter

from tvm import arith, ir, tirx

from tilelang.hexagon.intrinsics.panel import PanelLayout


def forward_panel_reductions(mod):
    """Remove a private copy immediately consumed by a reduction in the same sequence."""

    def transform(func, _mod, _ctx):
        root = func.body
        if not isinstance(root, tirx.SBlockRealize):
            return func
        layouts = root.block.annotations.get("layout_map", {})
        panels = {buf.data for buf, layout in layouts.items() if isinstance(layout, PanelLayout) and buf.dtype in ("int8", "uint8")}
        if not panels or not any(buf.scope() == "local.fragment" and buf.dtype in ("int8", "uint8") for buf in layouts):
            return func

        @tirx.functor.visitor
        class Uses(tirx.PyStmtExprVisitor):
            def __init__(self):
                super().__init__()
                self.count = Counter()
                self.private = set()

            def visit_sblock_(self, block):
                self.private.update(b.data for b in block.alloc_buffers if b.scope() == "local.fragment")
                for view in block.match_buffers:
                    self.count[view.source.buffer.data] += 1
                super().visit_sblock_(block)

            def visit_buffer_load_(self, load):
                self.count[load.buffer.data] += 1
                super().visit_buffer_load_(load)

            def visit_buffer_store_(self, store):
                self.count[store.buffer.data] += 1
                super().visit_buffer_store_(store)

            def visit_var_(self, var):
                # A pointer use can observe the staging copy independently.
                self.count[var] += 1

        uses = Uses()
        uses.visit_stmt(func.body)

        def call(stmt, name):
            if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call) and getattr(stmt.value.op, "name", "") == name:
                return stmt.value
            return None

        def rewrite(seq):
            result = []
            for stmt in seq.seq:
                reduce = call(stmt, "tl.tileop.reduce")
                copy = call(result[-1], "tl.tileop.copy") if result and reduce is not None else None
                if copy is not None:
                    src, tmp = copy.args[:2]
                    read = reduce.args[0]
                    buf = tmp.args[0].buffer
                    if (
                        src.args[0].buffer.data in panels
                        and buf.data in uses.private
                        and uses.count[buf.data] == 2
                        and not src.args[0].buffer.data.same_as(reduce.args[1].args[0].buffer.data)
                        and ir.structural_equal(src.args[2:], tmp.args[2:])
                        and ir.structural_equal(tmp.args[0], read.args[0])
                        and ir.structural_equal(tmp.args[2:], read.args[2:])
                        and src.args[0].buffer.dtype == buf.dtype
                        and not copy.annotations
                    ):
                        result.pop()
                        stmt = tirx.Evaluate(tirx.Call(reduce.dtype, reduce.op, [src, *reduce.args[1:]], reduce.annotations, reduce.span))
                result.append(stmt)
            return tirx.SeqStmt(result) if len(result) != len(seq.seq) else seq

        body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.SeqStmt"])
        return func.with_body(body)

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.ForwardPanelReductions")(mod)


def fuse_panel_sums(mod):
    """Merge two panel sums of one matrix in a sequence into a single pass over it.

    ``T.reduce_sum`` and ``T.reduce_abssum`` of the same 8-bit panel each lower
    to a ``tl_panel_sum`` call that loads every register of the matrix. A
    later call joins an earlier one when both read the same matrix, they write
    two different allocated int32 buffers (so neither write can reach the
    matrix or the other result), and no statement between them mentions the
    matrix or the later call's result: the later call then commutes with them.
    The joined call takes the four-argument tail ``dst2, clear2, absolute2``.
    """

    def transform(func, _mod, _ctx):
        allocated = set()

        def collect(node):
            if isinstance(node, tirx.SBlock):
                allocated.update(b.data for b in node.alloc_buffers)
            elif isinstance(node, tirx.AllocBuffer):
                allocated.add(node.buffer.data)

        tirx.stmt_functor.post_order_visit(func.body, collect)

        def panel_sum(stmt):
            if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
                call = stmt.value
                if getattr(call.op, "name", "") == "tl.hexagon_panel_sum" and len(call.args) == 7:
                    return call
            return None

        def target(address):
            if isinstance(address, tirx.Call) and getattr(address.op, "name", "") == "tirx.address_of":
                load = address.args[0]
                if isinstance(load, tirx.BufferLoad):
                    return load.buffer.data
            return None

        def mentions(stmt, variables):
            found = []

            def visit(node):
                if (
                    isinstance(node, tirx.Var)
                    and any(node.same_as(v) for v in variables)
                    or isinstance(node, (tirx.BufferLoad, tirx.BufferStore))
                    and any(node.buffer.data.same_as(v) for v in variables)
                ):
                    found.append(node)

            tirx.stmt_functor.post_order_visit(stmt, visit)
            return bool(found)

        def rewrite(seq):
            result = list(seq.seq)
            changed = False
            i = 0
            while i < len(result):
                second = panel_sum(result[i])
                src, dst2 = (target(second.args[2]), target(second.args[1])) if second is not None else (None, None)
                if src is not None and dst2 is not None and dst2 in allocated:
                    for j in range(i - 1, -1, -1):
                        first = panel_sum(result[j])
                        if first is not None and target(first.args[2]) is not None and target(first.args[2]).same_as(src):
                            dst1 = target(first.args[1])
                            if (
                                dst1 is not None
                                and dst1 in allocated
                                and len({src, dst1, dst2}) == 3
                                and all(ir.structural_equal(first.args[k], second.args[k]) for k in (0, 2, 3, 4))
                            ):
                                args = [*first.args, second.args[1], second.args[5], second.args[6]]
                                result[j] = tirx.Evaluate(tirx.Call(first.dtype, first.op, args, span=first.span))
                                del result[i]
                                changed = True
                                i -= 1
                            break
                        if mentions(result[j], [src, dst2]):
                            break
                i += 1
            return tirx.SeqStmt(result) if changed else seq

        body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.SeqStmt"])
        return func.with_body(body)

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.FusePanelSums")(mod)


# Accumulators a fused panel sum may keep in registers, and copies of the loop
# body it may unroll to select them.
MAX_ACCUMULATORS = 8
MAX_UNROLL = 8
UNROLL_COUNT = "hexagon.unroll_count"


def fuse_panel_sums_into_maps(mod):
    """Accumulate a panel sum in the loop nest that stores its matrix.

    A vectorized map that stores an 8-bit panel register by register, followed
    by a ``tl_panel_sum`` of that panel, reads every register back from memory
    once more. When the nest stores each register of the summed region exactly
    once, and nothing between the nest and the sum can write the panel, the
    sum is the sum of the stored registers. The nest then adds each register
    to the row sums of its panel as it stores it (``tl_panel_sum_accumulate``,
    the same ``vrmpy`` the separate pass uses), into accumulators in a local
    buffer, and the sum's call becomes the final stores of the accumulators.

    The register's panel follows from its index in the panel layout. The loops
    it depends on are unrolled (``hexagon.unroll_count``) so that LLVM keeps
    every accumulator in a register. Integer sums are exact in any order, so
    the results do not change.
    """
    from .buffer_regions import BufferRegions
    from .hoist_broadcast_scalars import call_effect

    accumulate = ir.Op.get("tl.hexagon_panel_sum_accumulate")

    def transform(func, _mod, _ctx):
        regions = BufferRegions(func)

        def int_value(expr):
            return int(expr.value) if isinstance(expr, tirx.IntImm) else None

        def element(address):
            # address_of(buf[offset]) with a constant offset: (buffer, offset).
            if isinstance(address, tirx.Call) and getattr(address.op, "name", "") == "tirx.address_of":
                load = address.args[0]
                if isinstance(load, tirx.BufferLoad) and len(load.indices) == 1 and int_value(load.indices[0]) is not None:
                    return load.buffer, int_value(load.indices[0])
            return None

        def panel_sum(stmt):
            if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
                return None
            call = stmt.value
            if getattr(call.op, "name", "") != "tl.hexagon_panel_sum" or len(call.args) not in (7, 10):
                return None
            args = call.args
            paired, rows, cols = int_value(args[0]), int_value(args[3]), int_value(args[4])
            src = element(args[2])
            sums = []
            for d, c, a in [args[1:2] + args[5:7]] + ([args[7:10]] if len(args) == 10 else []):
                dst = element(d)
                if dst is None or dst[0].dtype != "int32" or int_value(c) is None or int_value(a) is None:
                    return None
                sums.append((dst, bool(int_value(c)), bool(int_value(a))))
            if None in (paired, rows, cols, src) or src[0].dtype not in ("int8", "uint8"):
                return None
            if paired and (rows % 64 or cols % 32) or rows % 32 or cols % 4:
                return None
            return bool(paired), rows, cols, src, sums

        def may_write(stmt, matrix, exclude=None):
            """Whether a statement may write the matrix's bytes, other than by
            the store `exclude`."""
            found = []

            def visit(node):
                if isinstance(node, tirx.BufferStore) and not node.same_as(exclude):
                    buffer = node.buffer
                    if buffer.data.same_as(matrix.data) or buffer.scope() != "local" and not regions.disjoint(buffer, matrix):
                        found.append(node)
                elif isinstance(node, tirx.Call) and call_effect(node) > 2:
                    found.append(node)

            tirx.stmt_functor.post_order_visit(stmt, visit)
            return bool(found)

        def matrix_store(nest, matrix):
            """(store, loops on its path) of the only store to the matrix in a
            loop nest it reaches through serial loops and sequences, or None."""
            stores = []

            def find(stmt, loops):
                if isinstance(stmt, tirx.For):
                    if stmt.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED) or stmt.thread_binding is not None:
                        return
                    find(stmt.body, loops + [stmt])
                elif isinstance(stmt, tirx.SeqStmt):
                    for s in stmt.seq:
                        find(s, loops)
                elif isinstance(stmt, tirx.AttrStmt) and stmt.attr_key == "lexical_alloc_scope":
                    find(stmt.body, loops)
                elif isinstance(stmt, tirx.BufferStore) and stmt.buffer.data.same_as(matrix.data):
                    stores.append((stmt, loops))

            find(nest, [])
            if len(stores) != 1:
                return None
            store, loops = stores[0]
            # No store elsewhere in the nest, e.g. under a condition.
            all_stores = []
            tirx.stmt_functor.post_order_visit(
                nest, lambda n: all_stores.append(n) if isinstance(n, tirx.BufferStore) and n.buffer.data.same_as(matrix.data) else None
            )
            if len(all_stores) != 1 or may_write(nest, matrix, exclude=store):
                return None
            return store, loops

        def fuse(nest, info):
            paired, rows, cols, (matrix, offset), sums = info
            found = matrix_store(nest, matrix)
            if found is None:
                return None
            store, loops = found
            if (
                not isinstance(nest, tirx.For)
                or store.predicate is not None
                or len(store.indices) != 1
                or store.value.dtype != f"{matrix.dtype}x128"
                or store.buffer.dtype != matrix.dtype
                or not ir.structural_equal(store.buffer.elem_offset, matrix.elem_offset)
            ):
                return None
            index = store.indices[0]
            if not (isinstance(index, tirx.Ramp) and int_value(index.stride) == 1):
                return None
            if any(int_value(loop.min) != 0 or int_value(loop.extent) is None for loop in loops):
                return None
            # Each register of the summed bytes exactly once: the loops index
            # them in mixed radix, 128 bytes apart.
            variables = [loop.loop_var for loop in loops]
            coefficients = arith.detect_linear_equation(index.base - offset, variables)
            if len(coefficients) != len(loops) + 1 or int_value(arith.Analyzer().simplify(coefficients[-1])) != 0:
                return None
            radix = []
            for loop, c in zip(loops, coefficients):
                if int_value(loop.extent) > 1:
                    if int_value(c) is None or int_value(c) <= 0:
                        return None
                    radix.append((int_value(c), int_value(loop.extent)))
            step = 128
            for c, extent in sorted(radix):
                if c != step:
                    return None
                step *= extent
            if step != rows * cols:
                return None
            # The panel of a register, as tl_panel_sums walks the layout.
            analyzer = arith.Analyzer()
            for loop in loops:
                analyzer.bind(loop.loop_var, ir.Range.from_min_extent(loop.min, loop.extent))
            register = tirx.floordiv(index.base - offset, 128)
            per_panel = cols // 4
            if paired:
                panel = tirx.floordiv(register, 2 * per_panel) * 2 + tirx.floormod(tirx.floordiv(register, 8), 2)
            else:
                panel = tirx.floordiv(register, per_panel)
            panel = analyzer.simplify(panel)
            used = []
            tirx.stmt_functor.post_order_visit(panel, lambda n: used.append(n) if isinstance(n, tirx.Var) else None)
            unrolled = [loop for loop in loops if any(loop.loop_var.same_as(v) for v in used)]
            copies = 1
            for loop in unrolled:
                copies *= int_value(loop.extent)
                existing = loop.annotations.get(UNROLL_COUNT)
                if existing is not None and int(existing) != int_value(loop.extent):
                    return None
            panels, count = rows // 32, len(sums)
            if copies > MAX_UNROLL or panels * count > MAX_ACCUMULATORS:
                return None

            acc = tirx.decl_buffer((panels * count * 32,), "int32", name="panel_acc", scope="local")

            def slot(p, s):
                return [tirx.Ramp((p * count + s) * 32, 1, 32)]

            value = tirx.Var("panel_bytes", store.value.dtype)
            body = [tirx.Bind(value, store.value), tirx.BufferStore(store.buffer, value, store.indices)]
            for s, (_, _, absolute) in enumerate(sums):
                current = tirx.BufferLoad(acc, slot(panel, s))
                body.append(
                    tirx.BufferStore(acc, tirx.Call("int32x32", accumulate, [current, value, tirx.const(absolute, "bool")]), slot(panel, s))
                )
            replaced = tirx.SeqStmt(body)

            def mutate(stmt):
                if stmt.same_as(store):
                    return replaced
                return None

            def annotate(stmt):
                if isinstance(stmt, tirx.For) and any(stmt.loop_var.same_as(loop.loop_var) for loop in unrolled):
                    annotations = dict(stmt.annotations)
                    annotations[UNROLL_COUNT] = stmt.extent
                    return tirx.For(stmt.loop_var, stmt.min, stmt.extent, stmt.kind, stmt.body, stmt.thread_binding, annotations, stmt.step)
                return None

            new_nest = tirx.stmt_functor.ir_transform(nest, mutate, None, ["tirx.BufferStore"])
            new_nest = tirx.stmt_functor.ir_transform(new_nest, None, annotate, ["tirx.For"])
            init = [tirx.AllocBuffer(acc)]
            init += [
                tirx.BufferStore(acc, tirx.Broadcast(tirx.const(0, "int32"), 32), slot(p, s)) for p in range(panels) for s in range(count)
            ]
            final = []
            signed = matrix.dtype == "int8"
            for s, ((dst, start), clear, absolute) in enumerate(sums):
                for p in range(panels):
                    where = [tirx.Ramp(start + p * 32, 1, 32)]
                    total = tirx.BufferLoad(acc, slot(p, s))
                    if not clear:
                        total = tirx.BufferLoad(dst, where) + total
                    if signed and not absolute:
                        total = total - tirx.Broadcast(tirx.const(128 * cols, "int32"), 32)
                    final.append(tirx.BufferStore(dst, total, where))
            return init, new_nest, final

        def rewrite(seq):
            # Each statement of the sequence, as a list of statements.
            items = [[stmt] for stmt in seq.seq]
            changed = False
            for i, (stmt,) in enumerate(items):
                info = panel_sum(stmt)
                if info is None:
                    continue
                matrix = info[3][0]
                for j in range(i - 1, -1, -1):
                    if len(items[j]) != 1:
                        break
                    fused = fuse(items[j][0], info) if isinstance(items[j][0], tirx.For) else None
                    if fused is not None:
                        init, nest, final = fused
                        items[i], items[j] = final, [*init, nest]
                        changed = True
                        break
                    if may_write(items[j][0], matrix):
                        break
            return tirx.SeqStmt([s for group in items for s in group]) if changed else seq

        body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.SeqStmt"])
        return func.with_body(body)

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.FusePanelSumsIntoMaps")(mod)
