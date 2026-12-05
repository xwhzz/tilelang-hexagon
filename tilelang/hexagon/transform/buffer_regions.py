"""Where a buffer's bytes live, to prove two buffers disjoint.

After MergeSharedMemoryAllocations every VTCM buffer of a tile program is a
byte offset into one arena, and views (``T.make_tensor_from_addr``) are byte
offsets into other buffers. Distinct buffer variables alone prove nothing:
storage reuse and views give them overlapping bytes. This module follows a
buffer's data pointer through its bindings to an allocation or a kernel
parameter, accumulating the byte offset, and compares the byte ranges of two
buffers that share a root. Different allocations never overlap, nor does an
allocation overlap memory a parameter points to.
"""

from tvm import arith, tirx
from tvm.tirx.stmt_functor import post_order_visit


class BufferRegions:
    """Byte ranges of the buffers of one PrimFunc."""

    def __init__(self, func):
        self.allocations = set()
        self.params = set()
        self.binds = {}
        self.unknown = set()
        for param in func.params:
            self.params.add(param)
            if param in func.buffer_map:
                self.params.add(func.buffer_map[param].data)

        def visit(node):
            if isinstance(node, tirx.AllocBuffer):
                self.allocations.add(node.buffer.data)
            elif isinstance(node, tirx.SBlock):
                self.allocations.update(buffer.data for buffer in node.alloc_buffers)
            elif isinstance(node, tirx.Bind):
                if node.var in self.binds and not tirx.analysis.expr_deep_equal(self.binds[node.var], node.value):
                    self.unknown.add(node.var)
                self.binds[node.var] = node.value
            elif isinstance(node, tirx.Let):
                self.unknown.add(node.var)

        post_order_visit(func.body, visit)
        self.analyzer = arith.Analyzer()
        # The bindings in scope, for a pass that walks the body in order: a
        # macro instantiated several times binds the same variables again.
        self.current = {}

    def bind(self, var, value):
        """Record that `var` is bound to `value` from here on (in walk order)."""
        self.current[var] = value

    def _pointer(self, expr, depth=0):
        """(root, byte offset) of a handle expression, or None."""
        if depth > 16:
            return None
        if isinstance(expr, tirx.Var):
            if expr in self.current:
                return self._pointer(self.current[expr], depth + 1)
            if expr in self.unknown:
                return None
            if expr in self.allocations or expr in self.params:
                return expr, tirx.const(0, "int64")
            if expr in self.binds:
                return self._pointer(self.binds[expr], depth + 1)
            return None
        if isinstance(expr, tirx.Call):
            name = getattr(expr.op, "name", "")
            if name == "tl.hexagon_exclusive_pointer" and len(expr.args) == 1:
                return self._pointer(expr.args[0], depth + 1)
            if name == "tirx.handle_add_byte_offset" and len(expr.args) == 2:
                base = self._pointer(expr.args[0], depth + 1)
                if base is None:
                    return None
                return base[0], base[1] + tirx.Cast("int64", expr.args[1])
            if name == "tirx.address_of" and len(expr.args) == 1 and isinstance(expr.args[0], tirx.BufferLoad):
                load = expr.args[0]
                start = self.start(load.buffer)
                if start is None or len(load.indices) != 1 or isinstance(load.indices[0], tirx.Ramp):
                    return None
                return start[0], start[1] + tirx.Cast("int64", load.indices[0]) * load.buffer.dtype.bytes
        return None

    def llvm_object(self, buffer):
        """The object LLVM sees a buffer's pointer derive from: an exclusive
        pointer (tl_exclusive, a fresh allocation to LLVM), a kernel parameter
        (restrict), or None for an offset into a shared allocation, which LLVM
        cannot tell from the other offsets into it."""
        expr, depth = buffer.data, 0
        while depth < 16:
            depth += 1
            if isinstance(expr, tirx.Var):
                if expr in self.params:
                    return expr
                value = self.current.get(expr, self.binds.get(expr))
                if value is None or (expr in self.unknown and expr not in self.current):
                    return None
                if isinstance(value, tirx.Call) and getattr(value.op, "name", "") == "tl.hexagon_exclusive_pointer":
                    return expr
                expr = value
            elif isinstance(expr, tirx.Call) and getattr(expr.op, "name", "") in (
                "tirx.handle_add_byte_offset",
                "tl.hexagon_exclusive_pointer",
            ):
                expr = expr.args[0]
            elif (
                isinstance(expr, tirx.Call)
                and getattr(expr.op, "name", "") == "tirx.address_of"
                and isinstance(expr.args[0], tirx.BufferLoad)
            ):
                expr = expr.args[0].buffer.data
            else:
                return None
        return None

    def start(self, buffer):
        """(root, byte offset of element 0) of a flat buffer, or None."""
        if len(buffer.shape) != 1 or buffer.strides:
            return None
        base = self._pointer(buffer.data)
        if base is None:
            return None
        return base[0], base[1] + tirx.Cast("int64", buffer.elem_offset) * buffer.dtype.bytes

    def region(self, buffer):
        """(root, first byte, byte count) of a flat buffer, or None."""
        start = self.start(buffer)
        if start is None:
            return None
        return start[0], start[1], tirx.Cast("int64", buffer.shape[0]) * buffer.dtype.bytes

    def disjoint(self, a, b):
        """Whether buffers a and b provably share no byte."""
        ra, rb = self.region(a), self.region(b)
        if ra is None or rb is None:
            return False
        if not ra[0].same_as(rb[0]):
            # Two allocations, or an allocation and a parameter's memory.
            return ra[0] in self.allocations or rb[0] in self.allocations
        prove = self.analyzer.can_prove
        return prove(ra[1] + ra[2] <= rb[1]) or prove(rb[1] + rb[2] <= ra[1])
