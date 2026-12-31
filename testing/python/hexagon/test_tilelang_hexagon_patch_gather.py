"""Complete CHW patch gathers and near misses before buffer flattening."""

import numpy as np
import pytest

import tilelang
from tilelang import tvm
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import lower_kernels
from tvm import tirx


@pytest.mark.parametrize("arch", [73, 75, 79])
@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
@pytest.mark.parametrize(
    "p,dtype,height,width,shuffle",
    [
        (8, "float32", 16, 32, True),
        (8, "float32", 16, 40, True),
        (8, "float16", 8, 72, True),
        (8, "uint8", 16, 128, False),  # A patch is smaller than a register.
        (16, "float32", 32, 224, True),
        (16, "float16", 32, 224, True),
        (16, "uint8", 16, 224, True),
        (16, "uint8", 32, 112, False),
        (16, "float16", 32, 65, False),
        (16, "float32", 33, 64, False),
        (32, "int8", 64, 160, True),
        (32, "float16", 64, 96, True),
        (32, "float32", 64, 96, False),  # Already contiguous.
    ],
)
def test_patch_gather_source(arch, nested, p, dtype, height, width, shuffle):
    rows, cols, area = height // p, width // p, p * p
    shape = (rows * cols, 3 * area)

    @T.prim_func
    def pack(a: T.Tensor((3, height, width), dtype), b: T.Tensor(shape, dtype)):
        with T.Kernel(1):
            image = T.alloc_shared((3, height, width), dtype)
            patches = T.alloc_shared(shape, dtype)
            T.copy(a, image)
            if nested:
                for gy, gx, c, y, x in T.Parallel(rows, cols, 3, p, p):
                    patches[gy * cols + gx, c * p * p + y * p + x] = image[c, gy * p + y, gx * p + x]
            else:
                for i, j in T.Parallel(shape[0], shape[1]):
                    patches[i, j] = image[j // area, i // cols * p + j // p % p, i % cols * p + j % p]
            T.copy(patches, b)

    [(_, source, _, _)] = lower_kernels([(pack, [1])], {"kind": "hexagon", "mcpu": f"hexagonv{arch}"})
    assert ("__builtin_shufflevector" in source) == shuffle
    if shuffle and width * np.dtype(dtype).itemsize % 128:
        assert "tl_hvx_vec_loadu" in source
        assert "tl_hvx_vec_storeu" not in source


def _case(mode, p=16, dtype="float16", width=80):
    i = tirx.Var("i", "int32")
    area, cols = p * p, width // p
    stride, band = 3 * area, 3 * area * cols
    src = tirx.decl_buffer((3, 2 * p, width), dtype, scope="shared.dyn", elem_offset=int(mode == "offset"))
    dst = tirx.decl_buffer((2 * cols, stride), dtype, scope="shared.dyn", data=src.data if mode == "alias" else None)
    row = i // band * p + i % area // p
    col = i % band // stride * p + i % p
    if mode == "shift":
        col = (col + 1) % width
    elif mode == "call":
        col = tirx.call_extern("int32", "column", col)
    elif mode == "transpose":
        row, col = i // band * p + i % p, i % band // stride * p + i % area // p
    indices = [i % stride // area, row, col]
    value = tirx.BufferLoad(src, indices, predicate=i > 0 if mode == "load_pred" else None)
    store = tirx.BufferStore(dst, value, [i // stride, i % stride], predicate=i > 0 if mode == "store_pred" else None)
    body = tirx.IfThenElse(i > 0, store, None) if mode == "guard" else store
    if mode == "second":
        body = tirx.SeqStmt([store, tirx.BufferStore(src, dst[0, 0], indices)])
    loop = tirx.For(i, int(mode == "start"), 2 * band - (mode == "tail"), tirx.ForKind.SERIAL, body, step=2 if mode == "step" else None)
    if mode == "volatile":
        loop = tirx.AttrStmt(src.data, "volatile_scope", 1, loop)
    allocations = [src] if mode in ("alias", "external") else [src, dst]
    body = tirx.SeqStmt([*(tirx.AllocBuffer(b) for b in allocations), loop])
    target = tvm.target.Target({"kind": "hexagon", "mcpu": "hexagonv81" if mode == "other_arch" else "hexagonv73"})
    return tirx.PrimFunc([dst.data] if mode == "external" else [], body).with_attr("target", target)


def _apply(func):
    return tilelang.hexagon.transform.PatchGather()(tvm.IRModule({"main": func}))["main"]


@pytest.mark.parametrize(
    "mode",
    [
        "alias",
        "external",
        "volatile",
        "start",
        "tail",
        "step",
        "guard",
        "shift",
        "call",
        "offset",
        "transpose",
        "second",
        "load_pred",
        "store_pred",
        "disabled",
        "other_arch",
    ],
)
def test_keep_original(mode):
    f = _case(mode)
    with tvm.transform.PassContext(config={"tirx.disable_vectorize": mode == "disabled"}):
        tvm.ir.assert_structural_equal(f, _apply(f))


@pytest.mark.parametrize("p,dtype,width", [(16, "float32", 48), (8, "float32", 96), (16, "float16", 80), (16, "uint8", 144)])
def test_all_patch_positions(p, dtype, width):
    # Interpret each register as 32 words of unique element IDs, including
    # the sub-word lanes. Check every store, even one overwritten at the edge.
    loop = _apply(_case("full", p, dtype, width)).body.seq[-1]
    image = np.arange(6 * p * width).reshape(3, 2 * p, width)
    expected = image.reshape(3, 2, p, width // p, p).transpose(1, 3, 0, 2, 4).reshape(-1, 3 * p * p)
    output = np.full_like(expected, -1)
    analyzer = tvm.arith.Analyzer()
    lanes = 128 // np.dtype(dtype).itemsize

    def address(access, group):
        *prefix, ramp = access.indices
        assert isinstance(ramp, tirx.Ramp) and int(ramp.stride) == 1 and int(ramp.lanes) == lanes
        indices = [analyzer.simplify(tirx.stmt_functor.substitute(x, {loop.loop_var: group})).value for x in [*prefix, ramp.base]]
        return (*indices[:-1], slice(indices[-1], indices[-1] + lanes))

    def unpack(value):
        if isinstance(value, tirx.Call):
            assert value.op.name == "tirx.reinterpret"
            return value.args[0]
        return value

    def permute(value):
        if isinstance(value, tirx.Var):
            return registers[value]
        assert isinstance(value, tirx.Shuffle)
        return np.concatenate([permute(v) for v in value.vectors])[[int(i) for i in value.indices]]

    for g in range(int(loop.extent)):
        registers = {}
        for stmt in loop.body.seq:
            if isinstance(stmt, tirx.Bind):
                registers[stmt.var] = image[address(unpack(stmt.value), g)].reshape(32, -1)
            else:
                at = address(stmt, g)
                output[at] = permute(unpack(stmt.value)).ravel()
                np.testing.assert_array_equal(output[at], expected[at])
    np.testing.assert_array_equal(output, expected)
