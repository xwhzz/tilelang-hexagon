"""Keep the small shared buffers that a tile program reads as scalars on the stack.

Every ``T.alloc_shared`` buffer of a tile program lives in its VTCM arena.
VTCM is not cached for the scalar core: on v79 each scalar load of VTCM stalls
the core for about 57 cycles (``DU_UNCACHED`` in the simulator's packet
analysis), and independent loads do not overlap, whether or not vectors just
wrote the buffer. A scalar load of the stack hits L1 in a few cycles; only the
first one after vectors wrote the line misses (HVX stores go to L2). The
quantizers' per-row multipliers and peaks, flags, guards and reduction results
are small buffers that the scalar core reads once a row, so in VTCM they cost
a stall each time.

Before the arena is laid out, this pass gives such a buffer the ``local`` scope,
which the codegen prints as an aligned stack array. A buffer moves only when
the whole program provably keeps to plain element accesses:

- it is a ``shared`` allocation of one tile program, so no other program sees it
  (``global.vtcm`` buffers are not ``shared``);
- it is small: a constant size of at most ``max_bytes`` of whole bytes
  elements, and the buffers moved
  out of one program total at most ``budget_bytes``, smallest first, so the
  worker stacks stay small;
- some scalar load reads it, so the stack helps;
- every use is a ``BufferLoad`` or ``BufferStore`` of it, or the address of an
  element passed straight to an HVX helper that works on any memory
  (``MEMORY_AGNOSTIC_HELPERS``). Its data pointer and addresses reach nothing
  else: no DMA, HMX or other ``tl_`` helper call, no view, no DMA wait that
  lists it, no view at an offset or of another element type. Every VTCM
  requirement starts from a pointer, so a buffer without one has none;
- it carries no allocation annotation, and no access is in a volatile scope.

The buffer's values and accesses are unchanged, only their memory, so results
are bit-identical. Vector accesses of the stack array stay aligned: the codegen
aligns it to a whole HVX register, as the arena does. Runs after the program's
allocations are final (``MaterializeGrid``, ``PlanDMAQueue``) and before
``MergeSharedMemoryAllocations``.
"""

from tvm import tirx
from tvm.ir import PointerType, PrimType
from tvm.tirx.stmt_functor import post_order_visit

TILE_PROGRAM_SCOPE = "tl.tile_program_scope"
VOLATILE_SCOPES = ("volatile_scope", "pragma_volatile")

# HVX helpers that may take the address of a stack array: they access their
# pointers only with HVX and scalar loads and stores (tl_hvx_load_bytes,
# tl_hvx_store_bytes, aligned blocks), which work on any memory, and they run
# on DDR tensors too. Not DMA, HMX, vgather/vscatter or cooperative copies,
# which need VTCM. An aligned access needs 128-byte alignment, which the stack
# arrays have.
MEMORY_AGNOSTIC_HELPERS = frozenset(
    (
        "tl.hexagon_reduce_rows",
        "tl.hexagon_load_lanes",
        "tl.hexagon_load_replicate",
    )
)


def _constant_bytes(buffer):
    elements = 1
    for extent in buffer.shape:
        if not isinstance(extent, tirx.IntImm):
            return None
        elements *= extent.value
    return elements * buffer.dtype.bits * buffer.dtype.lanes // 8


class _Uses:
    """How a tile program uses each of its shared allocations."""

    def __init__(self, program):
        self.allocs = []  # AllocBuffer nodes of shared buffers, in program order
        self.dtypes = {}  # their element types, by data var
        self.scalar_loads = set()
        # Data vars used other than by element accesses, with what used them.
        self.escaped = {}
        self._walk(program)

    def _escape(self, data, why):
        self.escaped.setdefault(data, set()).add(why)

    def _walk(self, program):
        volatile = [0]
        calls = []  # names of the calls around the expression being visited

        def where():
            return calls[-1] if calls else "a direct use"

        def visit_expr(node):
            if isinstance(node, tirx.BufferLoad):
                if volatile[0]:
                    self._escape(node.buffer.data, "a volatile scope")
                if all(index.dtype.lanes == 1 for index in node.indices):
                    self.scalar_loads.add(node.buffer.data)
                for index in node.indices:
                    visit_expr(index)
                if node.predicate is not None:
                    visit_expr(node.predicate)
                return
            if isinstance(node, tirx.Call) and getattr(node.op, "name", "") == "tirx.address_of":
                # An address escapes: what it points to may be read or written
                # by anything, in any way.
                target = node.args[0]
                if where() in MEMORY_AGNOSTIC_HELPERS and isinstance(target, tirx.BufferLoad):
                    # The element's address, an argument of a helper that
                    # works on any memory.
                    for index in target.indices:
                        visit_expr(index)
                    return

                def take(n):
                    if isinstance(n, tirx.BufferLoad):
                        self._escape(n.buffer.data, where())
                    elif isinstance(n, tirx.Var):
                        self._escape(n, where())

                post_order_visit(node, take)
                return
            if isinstance(node, tirx.Var):
                self._escape(node, where())
                return
            if isinstance(node, tirx.Call):
                calls.append(str(getattr(node.op, "name", node.op)))
                try:
                    for arg in node.args:
                        visit_expr(arg)
                finally:
                    calls.pop()
                return
            for child in _expr_children(node):
                visit_expr(child)

        def visit_stmt(node):
            if isinstance(node, tirx.AllocBuffer):
                if self._is_shared(node.buffer):
                    self.allocs.append(node)
                    self.dtypes[node.buffer.data] = node.buffer.dtype
                for extent in node.buffer.shape:
                    visit_expr(extent)
                return
            if isinstance(node, tirx.DeclBuffer):
                # FlattenBuffer declares each allocation again, flat. Any other
                # view of its memory (an offset, strides or another element
                # type, which C++ would access through a punned pointer) is a
                # use other than an element access.
                buffer = node.buffer
                if not _plain_alias(buffer) or self.dtypes.get(buffer.data, buffer.dtype) != buffer.dtype:
                    self._escape(buffer.data, "a view")
                for extent in node.buffer.shape:
                    visit_expr(extent)
                return
            if isinstance(node, tirx.BufferStore):
                if volatile[0]:
                    self._escape(node.buffer.data, "a volatile scope")
                visit_expr(node.value)
                for index in node.indices:
                    visit_expr(index)
                if node.predicate is not None:
                    visit_expr(node.predicate)
                return
            if isinstance(node, tirx.AttrStmt):
                key = f"attribute {node.attr_key}"
                if isinstance(node.node, tirx.Var):
                    self._escape(node.node, key)
                elif isinstance(node.node, tirx.Buffer):
                    self._escape(node.node.data, key)
                elif node.node is not None:
                    post_order_visit(node.node, lambda n: self._escape(n, key) if isinstance(n, tirx.Var) else None)
                visit_expr(node.value)
                is_volatile = node.attr_key in VOLATILE_SCOPES
                volatile[0] += is_volatile
                try:
                    visit_stmt(node.body)
                finally:
                    volatile[0] -= is_volatile
                return
            for child in _stmt_children(node):
                if isinstance(child, tirx.Stmt):
                    visit_stmt(child)
                else:
                    visit_expr(child)

        visit_stmt(program)

    @staticmethod
    def _is_shared(buffer):
        return buffer.scope() in ("shared", "shared.dyn")


def _plain_alias(buffer):
    """A contiguous declaration of a whole allocation's memory, from its start."""
    offset = buffer.elem_offset
    return (not buffer.strides) and isinstance(offset, tirx.IntImm) and offset.value == 0


def _expr_children(node):
    """The direct subexpressions of an expression (conservatively all fields)."""
    if isinstance(node, (tirx.IntImm, tirx.FloatImm, tirx.StringImm)):
        return []
    if isinstance(node, tirx.Call):
        return list(node.args)
    if isinstance(node, tirx.Cast):
        return [node.value]
    if isinstance(node, tirx.Not):
        return [node.a]
    if isinstance(node, tirx.Select):
        return [node.condition, node.true_value, node.false_value]
    if isinstance(node, tirx.Ramp):
        return [node.base, node.stride, node.lanes]
    if isinstance(node, tirx.Broadcast):
        return [node.value, node.lanes]
    if isinstance(node, tirx.Shuffle):
        return list(node.vectors) + list(node.indices)
    if isinstance(node, tirx.Let):
        return [node.var, node.value, node.body]
    if isinstance(node, tirx.Reduce):
        raise ValueError("Reduce nodes do not survive to the Hexagon arena layout")
    if hasattr(node, "a") and hasattr(node, "b"):
        return [node.a, node.b]
    raise TypeError(f"KeepScalarBuffersOnStack: unexpected expression {type(node).__name__}")


def _stmt_children(node):
    """The direct statements and expressions of a statement."""
    if isinstance(node, tirx.SeqStmt):
        return list(node.seq)
    if isinstance(node, tirx.For):
        return [node.loop_var, node.min, node.extent, *([node.step] if node.step is not None else []), node.body]
    if isinstance(node, tirx.While):
        return [node.condition, node.body]
    if isinstance(node, tirx.IfThenElse):
        return [node.condition, node.then_case, *([node.else_case] if node.else_case is not None else [])]
    if isinstance(node, tirx.Bind):
        return [node.var, node.value]
    if isinstance(node, tirx.Evaluate):
        return [node.value]
    if isinstance(node, tirx.AssertStmt):
        return [node.condition, node.message, *([node.body] if getattr(node, "body", None) is not None else [])]
    raise TypeError(f"KeepScalarBuffersOnStack: unexpected statement {type(node).__name__}")


def _choose(uses, max_bytes, budget_bytes):
    """The allocations of one program to move, smallest first within the budget."""
    candidates = []
    for order, alloc in enumerate(uses.allocs):
        data = alloc.buffer.data
        size = _constant_bytes(alloc.buffer)
        if size is None or size == 0 or size > max_bytes or alloc.buffer.dtype.bits < 8:
            continue
        if alloc.annotations is not None and len(alloc.annotations) > 0:
            continue
        if data not in uses.scalar_loads or data in uses.escaped:
            continue
        candidates.append((size, order, alloc))
    chosen, total = [], 0
    for size, _, alloc in sorted(candidates, key=lambda c: (c[0], c[1])):
        # Each stack array starts on a whole HVX register.
        padded = -(-size // 128) * 128
        if total + padded > budget_bytes:
            break
        total += padded
        chosen.append(alloc)
    return chosen


@tirx.functor.mutator
class _Relocate(tirx.PyStmtExprMutator):
    """Give the chosen allocations, and every declaration of them, a local data var."""

    def __init__(self, buffers):
        super().__init__()
        self.data = {b.data: tirx.Var(b.data.name, PointerType(PrimType(b.dtype), "local")) for b in buffers}
        self.buffers = {}

    def _buffer(self, buffer):
        if buffer.data not in self.data:
            return buffer
        for old, new in self.buffers.get(buffer.data, []):
            if old.same_as(buffer):
                return new
        new = tirx.decl_buffer(
            buffer.shape,
            buffer.dtype,
            buffer.name,
            data=self.data[buffer.data],
            strides=buffer.strides,
            elem_offset=buffer.elem_offset,
            scope="local",
            data_alignment=buffer.data_alignment,
            offset_factor=buffer.offset_factor,
            axis_separators=buffer.axis_separators,
        )
        self.buffers.setdefault(buffer.data, []).append((buffer, new))
        return new

    def visit_alloc_buffer_(self, op):
        buffer = self._buffer(op.buffer)
        return op if buffer.same_as(op.buffer) else tirx.AllocBuffer(buffer, op.annotations)

    def visit_decl_buffer_(self, op):
        buffer = self._buffer(op.buffer)
        return op if buffer.same_as(op.buffer) else tirx.DeclBuffer(buffer)

    def visit_buffer_store_(self, op):
        value = self.visit_expr(op.value)
        indices = [self.visit_expr(i) for i in op.indices]
        return tirx.BufferStore(self._buffer(op.buffer), value, indices, op.predicate)

    def visit_buffer_load_(self, op):
        indices = [self.visit_expr(i) for i in op.indices]
        return tirx.BufferLoad(self._buffer(op.buffer), indices, op.predicate)


def _programs(body):
    """The outermost tile program bodies: a nested program's buffers count
    toward the program that contains it."""
    found = []

    def visit(node):
        if isinstance(node, tirx.AttrStmt) and node.attr_key == TILE_PROGRAM_SCOPE:
            found.append(node.body)
            return False
        return True

    tirx.stmt_functor.pre_order_visit(body, visit)
    return found


def stack_scalar_buffers(func, max_bytes=1024, budget_bytes=4096):
    """The buffers of `func` that would move, and the transformed function."""
    chosen = []
    for program in _programs(func.body):
        chosen += [alloc.buffer for alloc in _choose(_Uses(program), max_bytes, budget_bytes)]
    if not chosen:
        return chosen, func
    return chosen, func.with_body(_Relocate(chosen).visit_stmt(func.body))


def KeepScalarBuffersOnStack(max_bytes=1024, budget_bytes=4096):
    """Move the small shared buffers a tile program reads as scalars to its stack.

    A scalar load of VTCM stalls for tens of cycles; one of the stack hits L1.
    Only buffers that every use reads or writes element by element move (see
    the module docstring for the proof), at most ``max_bytes`` each and
    ``budget_bytes`` per tile program. Runs before
    ``MergeSharedMemoryAllocations``.
    """

    def transform(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs is not None else None
        if target is None or target.kind.name != "hexagon":
            return func
        return stack_scalar_buffers(func, max_bytes, budget_bytes)[1]

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.hexagon.KeepScalarBuffersOnStack")
