"""Forward a panel to a reduction through the common DSL's fragment staging."""

from collections import Counter

from tvm import ir, tirx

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
