"""Fuse a broadcast column bias between two fp16 Crouton layout copies."""

from tvm import arith, ir, tirx
from tvm.tirx.stmt_functor import ir_transform, post_order_visit, substitute

from .buffer_regions import BufferRegions
from .crouton_pack import _copy, _direct_ptr, _flat, _int, _pure_index, _unobserved


def _tile(args, access, prove):
    rt, ct = map(_int, args[3:5])
    if not rt or rt < 0 or not ct or ct < 0:
        return None
    if not all(_pure_index(x) and prove(x % 32, 0) for x in args[5:7]):
        return None
    n = rt * ct * 1024
    data = _direct_ptr(args[2], "float16", access, n)
    if data is None:
        return None
    return tirx.decl_buffer((n,), "float16", data=data)


def _match(src, loop, dst, owners, regions):
    if len(src) != 12 or len(dst) != 12 or not isinstance(loop, tirx.For) or not isinstance(loop.body, tirx.For):
        return None
    analyzer = arith.Analyzer()
    equal = analyzer.can_prove_equal
    inner = loop.body
    m, n = map(_int, src[7:9])
    if not m or not n or min(m, n) < 1 or m % 32 or n % 32:
        return None
    # The vectorizer strip-mines the row-major loop into full registers.
    # A transposed store below processes two 32-row tiles at a time.
    if loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED) or inner.kind != tirx.ForKind.VECTORIZED:
        return None
    if _int(loop.extent) != m * n // 32 or _int(inner.extent) != 32:
        return None
    for step in (loop, inner):
        if step.thread_binding is not None or step.annotations or _int(step.min) != 0 or (step.step is not None and _int(step.step) != 1):
            return None
    if not all(isinstance(x, tirx.StringImm) and x.value in ("true", "false") for x in (*src[:2], *dst[:2])):
        return None
    if src[0].value != "false" or dst[0].value != "true":
        return None
    if _int(src[10]) != n or _int(src[11]) != 1:
        return None
    layout = list(map(_int, (*dst[7:9], *dst[10:12])))
    transpose = layout == [n, m, 1, n]
    if (transpose and m % 64) or (not transpose and layout != [m, n, n, 1]):
        return None
    source, dest = _tile(src, 1, equal), _tile(dst, 2, equal)
    if source is None or dest is None:
        return None
    inplace = (
        source.data.same_as(dest.data)
        and not transpose
        and src[1].value == dst[1].value
        and all(equal(a, b) for a, b in zip(src[3:7], dst[3:7]))
    )
    if not inplace and not regions.disjoint(source, dest):
        return None
    tmp = _direct_ptr(src[9], "float32", 2, m * n)
    other = _direct_ptr(dst[9], "float32", 1, m * n)
    if tmp not in owners or other is None or not tmp.same_as(other):
        return None
    buf = owners[tmp]
    if not regions.disjoint(buf, source) or not regions.disjoint(buf, dest):
        return None
    if not _flat(buf, "float32", "shared.dyn") or _int(buf.shape[0]) != m * n:
        return None
    st = inner.body
    if (
        not isinstance(st, tirx.BufferStore)
        or not isinstance(st.value, tirx.Add)
        or st.predicate is not None
        or len(st.indices) != 1
        or not st.buffer.data.same_as(tmp)
        or not _flat(st.buffer, "float32", "shared.dyn")
    ):
        return None
    x, bias = st.value.a, st.value.b
    for load in (x, bias):
        if not isinstance(load, tirx.BufferLoad) or len(load.indices) != 1 or load.predicate is not None:
            return None
    if not x.buffer.data.same_as(tmp) or not _flat(x.buffer, "float32", "shared.dyn"):
        return None
    if bias.buffer.data not in regions.params or not _flat(bias.buffer, "float32", "global"):
        return None
    if not regions.disjoint(bias.buffer, dest):
        return None
    i, j = loop.loop_var, inner.loop_var
    if not all(equal(idx, i * 32 + j) for idx in (x.indices[0], st.indices[0])) or not _pure_index(bias.indices[0]):
        return None
    start = analyzer.simplify(substitute(bias.indices[0], {i: tirx.const(0, "int32"), j: tirx.const(0, "int32")}))
    if not equal(bias.indices[0], start + tirx.floormod(i, n // 32) * 32 + j):
        return None
    bp = bias.buffer.access_ptr("r", offset=start, extent=n)
    args = [src[1], dst[1], tirx.StringImm("true" if transpose else "false"), *dst[2:7], *src[2:9], bp]
    return tmp, args


def fuse_crouton_bias(mod):
    """Keep full tiles in registers through unpack, column addition and pack."""

    @tirx.transform.prim_func_pass(opt_level=0)
    def lower(func, _mod, _ctx):
        target = func.attrs.get("target") if func.attrs else None
        # On v79 folding the pack can change the sign of a zero result.
        if target is None or target.attrs.get("mcpu") != "hexagonv73":
            return func
        matches = {}
        owners = {}
        volatile = []
        regions = BufferRegions(func)

        def collect(node):
            if isinstance(node, tirx.AttrStmt) and node.attr_key == "volatile_scope":
                volatile.append(node)
            if isinstance(node, tirx.AllocBuffer):
                owners[node.buffer.data] = node.buffer
            if isinstance(node, tirx.SeqStmt):
                for unpack, loop, pack in zip(node.seq, node.seq[1:], node.seq[2:]):
                    a, b = _copy(unpack), _copy(pack)
                    if a is not None and b is not None:
                        info = _match(a.args, loop, b.args, owners, regions)
                        if info is not None:
                            matches.setdefault(info[0], {})[pack] = info[1]

        post_order_visit(func.body, collect)
        if volatile or not matches:
            return func
        valid = {}
        # The temporary may have other uses outside the matched sequence.
        # Reuse the packer's backwards walk, including loop-carried reads.
        for var, items in matches.items():
            if _unobserved(func.body, var, _int(owners[var].shape[0]), items):
                valid.update(items)
        if not valid:
            return func

        def rewrite(seq):
            result = []
            for stmt in seq.seq:
                if stmt in valid:
                    del result[-2:]
                    stmt = tirx.Evaluate(tirx.call_intrin("void", ir.Op.get("tl.hexagon_crouton_bias_tiles"), *valid[stmt]))
                result.append(stmt)
            if len(result) != len(seq.seq):
                return result[0] if len(result) == 1 else tirx.SeqStmt(result)
            return None

        return func.with_body(ir_transform(func.body, None, rewrite, ["tirx.SeqStmt"]))

    return lower(mod)
