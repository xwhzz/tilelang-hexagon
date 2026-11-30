"""Loop-invariant broadcast scalars of vector maps.

The maps here read and write views of one workspace, at a runtime ring slot,
as the LFM quantizers do: LLVM cannot tell their stores from their loads.
"""

import re

import pytest

from tilelang import tvm
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import lower_kernels

ROWS, K = 4, 1024


def view(storage, shape, dtype, offset):
    addr = T.handle_add_byte_offset(T.address_of(storage[0]), offset)
    return T.make_tensor_from_addr(addr, shape, dtype, storage_scope="shared.dyn")


def _kernel(mode):
    """mode: 'codes' (per-row fp16 scale, the hidden quantizer), 'scale'
    (int16 row scale into another view), 'inplace', or 'overlap' (the output
    view overlaps the input ring)."""

    @T.prim_func
    def kernel(
        X: T.Tensor((2, ROWS, K), "int16"),
        S: T.Tensor((ROWS,), "float32"),
        Q: T.Tensor((ROWS, K), "int16"),
        slot: T.int32,
    ):
        with T.Kernel(1):
            # A worker's workspace in a grid-wide VTCM buffer, as the LFM
            # prefill lays it out: LLVM sees all views as one object.
            grid = T.alloc_global((3 * 65536,), "uint8", scope="global.vtcm")
            work = T.make_tensor_from_addr(
                T.handle_add_byte_offset(T.address_of(grid[0]), slot * 65536), (65536,), "uint8", storage_scope="shared.dyn"
            )
            ring = view(work, (2, ROWS, K), "int16", 0)
            out_offset = 8192 if mode == "overlap" else 2 * 2 * ROWS * K
            out = view(work, (ROWS, K), "int16", out_offset)
            rec = T.alloc_shared((ROWS,), "float32")
            T.copy(X, ring)
            T.copy(S, rec)
            if mode == "codes":
                for i in T.serial(ROWS):
                    for k in T.Parallel(K):
                        v = T.Cast("float16", ring[slot, i, k]) * T.Cast("float16", rec[i])
                        out[i, k] = T.Cast("int16", T.min(T.max(v, T.float16(-127)), T.float16(127)))
            elif mode == "inplace":
                for i, k in T.Parallel(ROWS, K):
                    ring[slot, i, k] = ring[slot, i, k] * T.int16(3) + T.int16(1)
                for i, k in T.Parallel(ROWS, K):
                    out[i, k] = ring[slot, i, k]
            else:
                for i in T.serial(ROWS):
                    for k in T.Parallel(K):
                        out[i, k] = ring[slot, i, k] * T.Cast("int16", rec[i]) + T.int16(1)
            T.copy(out, Q)

    return kernel


def _source(mode, arch="v79"):
    ((_, source, _, _),) = lower_kernels([(_kernel(mode), [])], target={"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    return str(source)


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_row_scale_is_converted_once_per_row(arch):
    source = _source("codes", arch)
    # The half scale is bound before the loop over the row's vectors.
    match = re.search(r"half (scalar\w*) = \(\(half\)(?:\(\(float\*\)rec\)|rec)\[\w+\]\);\n\s*for \(", source)
    assert match, source
    assert f"((half64)({match.group(1)}))" in source


def test_buffer_regions_follow_views():
    from tvm import tirx

    from tilelang.hexagon.transform.buffer_regions import BufferRegions

    storage = tirx.decl_buffer((4096,), "uint8", "storage")
    other = tirx.decl_buffer((256,), "uint8", "other")
    slot = tirx.Var("slot", "int32")

    def at(name, offset, n, dtype="float32"):
        data = tirx.Var(name, tvm.ir.PointerType(tvm.ir.PrimType(dtype), "shared.dyn"))
        buffer = tirx.decl_buffer((n,), dtype, name, data=data, scope="shared.dyn")
        bind = tirx.Bind(data, tirx.call_intrin("handle", "tirx.handle_add_byte_offset", tirx.address_of(storage[0]), offset))
        return buffer, bind

    a, bind_a = at("a", 0, 256)  # bytes [0, 1024)
    b, bind_b = at("b", 1024, 256)  # [1024, 2048)
    c, bind_c = at("c", 960, 16)  # [960, 1024): inside a
    d, bind_d = at("d", slot * 2048, 128)  # [2048 slot, + 512): unknown slot
    body = tirx.SeqStmt([tirx.AllocBuffer(storage), tirx.AllocBuffer(other), bind_a, bind_b, bind_c, bind_d, tirx.Evaluate(0)])
    regions = BufferRegions(tirx.PrimFunc([slot], body))
    assert regions.disjoint(a, b) and regions.disjoint(b, a)
    assert not regions.disjoint(a, c) and regions.disjoint(b, c)
    assert regions.disjoint(other, a)
    assert not regions.disjoint(d, a)


@pytest.mark.parametrize("dynamic", [False, True])
def test_scalar_in_a_maybe_empty_loop_stays_there(dynamic):
    from tvm import tirx

    from tilelang.hexagon.transform import HoistBroadcastScalars

    n = tirx.Var("n", "int32")
    rec = tirx.decl_buffer((4,), "float32", "rec", scope="shared.dyn")
    out = tirx.decl_buffer((4096,), "float32", "out", scope="shared.dyn")
    i, k = tirx.Var("i", "int32"), tirx.Var("k", "int32")
    value = tirx.Broadcast(rec[0] * tirx.const(2, "float32"), 32)
    store = tirx.BufferStore(out, value, [tirx.Ramp(i * 1024 + k * 32, 1, 32)])
    inner = tirx.For(k, 0, n if dynamic else 8, tirx.ForKind.SERIAL, store)
    outer = tirx.For(i, 0, 4, tirx.ForKind.SERIAL, inner)
    body = tirx.SeqStmt([tirx.AllocBuffer(rec), tirx.AllocBuffer(out), outer])
    func = tirx.PrimFunc([n], body).with_attr("target", tvm.target.Target({"kind": "hexagon", "mcpu": "hexagonv79"}))
    result = HoistBroadcastScalars()(tvm.IRModule({"main": func}))["main"]
    binds = []
    tirx.stmt_functor.post_order_visit(result.body, lambda x: binds.append(x) if isinstance(x, tirx.Bind) else None)
    # A loop of n iterations may run none: rec[0] is not read before it.
    assert len(binds) == (0 if dynamic else 1), result


def test_each_broadcast_scalar_gets_its_own_variable():
    from tvm import tirx

    from tilelang.hexagon.transform import HoistBroadcastScalars

    rec = tirx.decl_buffer((4,), "float32", "rec", scope="shared.dyn")
    out = tirx.decl_buffer((4096,), "float32", "out", scope="shared.dyn")
    k = tirx.Var("k", "int32")
    # Neither scalar is a widening cast; the second does not match the first.
    scaled = tirx.Broadcast(rec[0] * tirx.const(2, "float32"), 32) * tirx.Broadcast(rec[1], 32)
    store = tirx.BufferStore(out, scaled, [tirx.Ramp(k * 32, 1, 32)])
    body = tirx.SeqStmt([tirx.AllocBuffer(rec), tirx.AllocBuffer(out), tirx.For(k, 0, 8, tirx.ForKind.SERIAL, store)])
    func = tirx.PrimFunc([], body).with_attr("target", tvm.target.Target({"kind": "hexagon", "mcpu": "hexagonv79"}))
    result = HoistBroadcastScalars()(tvm.IRModule({"main": func}))["main"]
    binds = []
    tirx.stmt_functor.post_order_visit(result.body, lambda x: binds.append(x) if isinstance(x, tirx.Bind) else None)
    assert len(binds) == 2, result
