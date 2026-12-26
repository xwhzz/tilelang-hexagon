"""Crouton layouts and T.copy between Crouton and row-major buffers on Hexagon."""

import os
import re

import pytest

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import (
    CroutonLayout,
    make_hmx_activation_layout,
    make_hmx_output_layout,
    make_hmx_weight_layout,
)

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")

KINDS = {
    "activation": lambda b: make_hmx_activation_layout(b),
    "weight": lambda b: make_hmx_weight_layout(b),
    "activation_t": lambda b: make_hmx_activation_layout(b, transposed=True),
    "weight_t": lambda b: make_hmx_weight_layout(b, transposed=True),
}
R, C = 64, 96
REGIONS = {"full": (0, R, 0, C), "partial": (3, 61, 5, 91)}


def _source(func):
    target = determine_target("hexagon", return_object=True)
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
        return str(tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


@pytest.mark.parametrize("kind", ["activation", "weight_t"])
@pytest.mark.parametrize("clear", [False, True])
def test_full_vtcm_fill_uses_physical_order(kind, clear):
    @T.prim_func
    def kernel(S: T.Tensor((1,), "float16"), O: T.Tensor((2, R, C), "float16")):
        with T.Kernel(1):
            X = T.alloc_shared((2, R, C), "float16")
            T.annotate_layout({X: KINDS[kind](X), O: KINDS[kind](O)})
            if clear:
                T.clear(X)
            else:
                T.fill(X, S[0])
            T.copy(X, O)

    assert "*(half64*)(X + " in _source(kernel)


@pytest.mark.parametrize("case", ["partial", "direct", "alias"])
def test_vtcm_fill_preserves_logical_regions_and_dependent_reads(case):
    from tilelang.language import make_tensor

    @T.prim_func
    def kernel(O: T.Tensor((R, C), "float16")):
        with T.Kernel(1):
            X = T.alloc_shared((R, C), "float16")
            T.annotate_layout({X: KINDS["activation"](X), O: KINDS["activation"](O)})
            T.copy(O, X)
            if case == "partial":
                T.fill(X[1:R, 1:C], T.float16(1))
            elif case == "alias":
                Y = make_tensor(T.address_of(X[1, 0]), (1,), "float16")
                T.fill(X, Y[0] + T.float16(1))
            else:
                T.fill(X, X[1, 0] + T.float16(1))
            T.copy(X, O)

    assert "*(half64*)(X + " not in _source(kernel)


def _round_trip(kind, dtype, endpoint, region):
    """X[region] -> zeroed Crouton tiles -> Y, the whole tile matrix."""
    r0, r1, c0, c1 = REGIONS[region]

    @T.prim_func
    def kernel(X: T.Tensor((R, C), dtype), Y: T.Tensor((R, C), dtype)):
        with T.Kernel(1):
            tiles = T.alloc_shared((R, C), "float16")
            T.annotate_layout({tiles: KINDS[kind](tiles)})
            T.fill(tiles, 0)
            if endpoint == "vtcm":
                x = T.alloc_shared((R, C), dtype)
                y = T.alloc_shared((R, C), dtype)
                T.copy(X, x)
                T.copy(x[r0:r1, c0:c1], tiles[r0:r1, c0:c1])
                T.copy(tiles, y)
                T.copy(y, Y)
            else:
                T.copy(X[r0:r1, c0:c1], tiles[r0:r1, c0:c1])
                T.copy(tiles, Y)

    return kernel


def test_hmx_layouts_are_crouton_layout_objects():
    activation = make_hmx_activation_layout((64, 128))
    weight = make_hmx_weight_layout((128, 96), transposed=True)
    assert isinstance(activation, CroutonLayout)
    assert (bool(activation.column_tiles), bool(activation.transposed)) == (False, False)
    assert (bool(weight.column_tiles), bool(weight.transposed)) == (True, True)
    assert isinstance(make_hmx_output_layout((2, 32, 64)), CroutonLayout)


def test_a_region_copy_passes_its_origin_and_strides():
    source = _source(_round_trip("activation", "float16", "ddr", "partial"))
    # Rows [3, 61) and columns [5, 91) of a 2 x 3 tile matrix, from X[3, 5].
    assert "tl_crouton_copy<true, false>((&(tiles[0])), 2, 3, 3, 5, 58, 86, (&(X[293])), 96, 1);" in source
    assert "tl_crouton_copy<false, false>((&(tiles[0])), 2, 3, 0, 0, 64, 96, (&(Y[0])), 96, 1);" in source


def test_a_transposed_layout_swaps_the_matrix_axes():
    source = _source(_round_trip("weight_t", "float32", "ddr", "partial"))
    # Storage [64, 96] holds the matrix [96, 64]: its rows run down the
    # storage columns.
    assert "tl_crouton_copy<true, true>((&(tiles[0])), 3, 2, 5, 3, 86, 58, (&(X[293])), 1, 96);" in source


def test_batched_crouton_buffers_copy_one_matrix():
    @T.prim_func
    def kernel(X: T.Tensor((64, 64), "float32"), Y: T.Tensor((64, 64), "float32")):
        with T.Kernel(1):
            tiles = T.alloc_shared((2, 64, 64), "float16")
            T.annotate_layout({tiles: make_hmx_activation_layout(tiles)})
            T.copy(X, tiles[1, :, :])
            T.copy(tiles[1, :, :], Y)

    source = _source(kernel)
    assert "tl_crouton_copy<true, false>((&(tiles[4096])), 2, 2, 0, 0, 64, 64, (&(X[0])), 64, 1);" in source
    assert "tl_crouton_copy<false, false>((&(tiles[4096])), 2, 2, 0, 0, 64, 64, (&(Y[0])), 64, 1);" in source


def _stack_round_trip(kind, dtype):
    """X[1:3, 3:61, 5:91] -> a stack of three zeroed Crouton matrices -> Y."""

    @T.prim_func
    def kernel(X: T.Tensor((4, R, C), dtype), Y: T.Tensor((3, R, C), dtype)):
        with T.Kernel(1):
            tiles = T.alloc_shared((3, R, C), "float16")
            T.annotate_layout({tiles: KINDS[kind](tiles)})
            T.fill(tiles, 0)
            T.copy(X[1:3, 3:61, 5:91], tiles[0:2, 3:61, 5:91])
            T.copy(tiles, Y)

    return kernel


def test_stacked_crouton_copies_take_one_call_per_matrix():
    source = _source(_stack_round_trip("activation", "float16"))
    lines = [line.strip() for line in source.splitlines()]
    # Each matrix of the region packs with one call, its stack index a loop:
    # tile matrices are R x C = 6144 elements apart, X's too, and X[1, 3, 5]
    # is 6437 elements in.
    (pack,) = [i for i, line in enumerate(lines) if "tl_crouton_copy<true, false>(" in line]
    assert lines[pack - 1] == "for (int32_t m0 = 0; m0 < 2; ++m0) {"
    assert lines[pack] == "tl_crouton_copy<true, false>((&(tiles[(m0 * 6144)])), 2, 3, 3, 5, 58, 86, (&(X[((m0 * 6144) + 6437)])), 96, 1);"
    (unpack,) = [i for i, line in enumerate(lines) if "tl_crouton_copy<false, false>(" in line]
    assert lines[unpack - 1] == "for (int32_t m0_1 = 0; m0_1 < 3; ++m0_1) {"
    assert "for (int32_t i" not in "\n".join(lines[pack:])


def test_crouton_to_crouton_copies_go_element_by_element():
    @T.prim_func
    def kernel(X: T.Tensor((64, 64), "float16"), Y: T.Tensor((64, 64), "float16")):
        with T.Kernel(1):
            a = T.alloc_shared((64, 64), "float16")
            w = T.alloc_shared((64, 64), "float16")
            T.annotate_layout({a: make_hmx_activation_layout(a), w: make_hmx_weight_layout(w)})
            T.copy(X, a)
            T.copy(a, w)
            T.copy(w, Y)

    source = _source(kernel)
    assert source.count("tl_crouton_copy<") == 2


# The same region copy in a loop over the stack: the region round trips
# cover every kind and dtype, and a codegen test the loop. Two cases: a plain
# row-tile kind in fp16 and a transposed column-tile kind in fp32.
@DEVICE
@pytest.mark.parametrize("kind,dtype", [("activation", "float16"), ("weight_t", "float32")])
def test_stacked_round_trips_match_torch(kind, dtype):
    import torch

    kernel = tilelang.compile(_stack_round_trip(kind, dtype), out_idx=[1], target="hexagon")
    try:
        x = torch.randn(4, R, C, generator=torch.Generator().manual_seed(23)).to(getattr(torch, dtype))
        expected = torch.zeros(3, R, C, dtype=x.dtype)
        expected[0:2, 3:61, 5:91] = x[1:3, 3:61, 5:91].half().to(x.dtype)
        torch.testing.assert_close(kernel(x), expected, rtol=0, atol=0)
    finally:
        kernel.adapter.close()


@DEVICE
@pytest.mark.parametrize("region", sorted(REGIONS))
@pytest.mark.parametrize("endpoint", ["ddr", "vtcm"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_region_round_trips_match_torch(kind, dtype, endpoint, region):
    import torch

    kernel = tilelang.compile(_round_trip(kind, dtype, endpoint, region), out_idx=[1], target="hexagon")
    try:
        x = torch.randn(R, C, generator=torch.Generator().manual_seed(17)).to(getattr(torch, dtype))
        y = kernel(x)
        r0, r1, c0, c1 = REGIONS[region]
        expected = torch.zeros(R, C, dtype=x.dtype)
        expected[r0:r1, c0:c1] = x[r0:r1, c0:c1].half().to(x.dtype)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    finally:
        kernel.adapter.close()


def _column_pack(dtype, column_tiles):
    copy = f"tl_crouton_copy<true, {str(column_tiles).lower()}>"

    @T.prim_func
    def pack(
        x: T.Tensor((128 * 160,), dtype),
        y: T.Tensor((160 * 128,), "float16"),
        r: T.int32,
        c: T.int32,
        rows: T.int32,
        cols: T.int32,
        offset: T.int32,
        stride: T.int32,
    ):
        with T.Kernel(1, num_workers=1):
            T.import_source("#include <tl_templates/hexagon/crouton.h>\n")
            tiles = T.alloc_shared((160 * 128,), "float16")
            T.fill(tiles, -1)
            T.evaluate(T.call_extern("void", copy, tiles.access_ptr("w"), 5, 4, r, c, rows, cols, T.address_of(x[offset]), 1, stride))
            T.copy(tiles, y)

    return pack


def test_transposed_single_tile_row_uses_column_pack():
    @T.prim_func
    def kernel(x: T.Tensor((128, 32), "float16"), y: T.Tensor((128, 32), "float16")):
        with T.Kernel(1):
            tiles = T.alloc_shared((128, 32), "float16")
            T.annotate_layout({tiles: make_hmx_weight_layout(tiles, transposed=True)})
            T.copy(x, tiles)
            T.copy(tiles, y)

    source = _source(kernel)
    assert "tl_crouton_copy<true, true>((&(tiles[0])), 1, 4, 0, 0, 32, 128, (&(x[0])), 1, 32);" in source


@DEVICE
def test_column_pack_bits_and_boundaries():
    import numpy as np

    from tilelang.hexagon.runtime.session import Session

    cases = [(0, 0, 32, 128, 0, 32), (32, 32, 96, 96, 0, 96), (0, 0, 128, 128, 0, 128)]
    for n in range(129):
        cases.append((0, 0, n, 65, 3, 131))
        cases.append((n % 32, (7 * n) % 32, n, n % 97, n % 8, 137))
    kinds = [(dtype, column) for dtype in ("float16", "float32") for column in (False, True)]
    rng = np.random.default_rng(23)
    with Session([(_column_pack(*k), [1]) for k in kinds]) as session:
        for fn, (dtype, column) in zip(session.kernels, kinds, strict=True):
            if dtype == "float16":
                x = rng.integers(0, 65536, 160 * 128, dtype=np.uint16).view(np.float16)
            else:
                x = rng.standard_normal(160 * 128, dtype=np.float32)
            source, result = session.buffer(x.nbytes), session.buffer(160 * 128 * 2)
            source.write(x)
            # Cover every residue of both destination offsets, including
            # odd starts, and compare the entire allocation for stray writes.
            for r, c, rows, cols, offset, stride in cases:
                fn(source, result, r, c, rows, cols, offset, stride)
                shape = (4, 5) if column else (5, 4)
                got = np.frombuffer(result.read(), np.uint16).reshape(*shape, 16, 32, 2)
                if column:
                    got = got.swapaxes(0, 1)
                got = got.transpose(0, 2, 4, 1, 3).reshape(160, 128)
                expected = np.full((160, 128), -1, np.float16)
                expected[r : r + rows, c : c + cols] = x[offset + np.arange(rows)[:, None] + stride * np.arange(cols)]
                np.testing.assert_array_equal(got, expected.view(np.uint16), err_msg=str((dtype, column, r, c, rows, cols, offset, stride)))
            if dtype == "float32":
                # The single tile used to narrow with scalar casts, which
                # preserve signed zeros and quiet NaNs with their payloads.
                x.view(np.uint32)[:5] = [0x80000000, 0x7F800000, 0xFF800000, 0x7FC12000, 0xFF802000]
                source.write(x)
                fn(source, result, 0, 0, 32, 32, 0, 32)
                packed = np.frombuffer(result.read(), np.uint16)
                np.testing.assert_array_equal(packed[[0, 1, 64, 65, 128]], [0x8000, 0x7C00, 0xFC00, 0x7E09, 0xFE01])
            source.free()
            result.free()


def _gemm(transpose_a, transpose_b, a_dtype):
    """C = A @ B through Crouton copies and HMX, A from fp16 or fp32."""
    a_shape = (128, 64) if transpose_a else (64, 128)
    b_shape = (96, 128) if transpose_b else (128, 96)

    @T.prim_func
    def kernel(A: T.Tensor(a_shape, a_dtype), B: T.Tensor(b_shape, "float16"), C: T.Tensor((64, 96), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared(a_shape, "float16")
            b = T.alloc_shared(b_shape, "float16")
            c = T.alloc_shared((64, 96), "float16")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=True)
            T.copy(c, C)

    return kernel


# An fp32 A takes the converting Crouton copy; the fp16 operands in every
# transpose are covered by test_tilelang_hexagon_gemm.py.
@DEVICE
@pytest.mark.parametrize("a_dtype", ["float32"])
@pytest.mark.parametrize("transpose_b", [False, True])
@pytest.mark.parametrize("transpose_a", [False, True])
def test_hmx_gemm_operands_match_torch(transpose_a, transpose_b, a_dtype):
    import torch

    kernel = tilelang.compile(_gemm(transpose_a, transpose_b, a_dtype), out_idx=[2], target="hexagon")
    try:
        gen = torch.Generator().manual_seed(23)
        a = (torch.randn(64, 128, generator=gen) * 0.5).half()
        b = (torch.randn(128, 96, generator=gen) * 0.5).half()
        a_in = (a.T.contiguous() if transpose_a else a).to(getattr(torch, a_dtype))
        b_in = b.T.contiguous() if transpose_b else b
        c = kernel(a_in, b_in)
        torch.testing.assert_close(c, (a.float() @ b.float()).half().float(), rtol=2e-3, atol=2e-3)
    finally:
        kernel.adapter.close()


# Maps over Crouton buffers run in the tiles' physical order, a register (a
# row pair of a tile) at a time. Row operands then read [r0, r1, r0, r1, ...]
# and column operands [c0, c0, c1, c1, ...].


def _map(kind, dtype):
    """Y = X * u[i] + v[j] on Crouton tiles of layout `kind`, computed in `dtype`."""

    @T.prim_func
    def kernel(
        X: T.Tensor((R, C), "float16"),
        U: T.Tensor((R,), dtype),
        V: T.Tensor((C,), dtype),
        Y: T.Tensor((R, C), "float16"),
    ):
        with T.Kernel(1):
            tiles = T.alloc_shared((R, C), "float16")
            u = T.alloc_shared((R,), dtype)
            v = T.alloc_shared((C,), dtype)
            T.annotate_layout({tiles: KINDS[kind](tiles)})
            T.copy(X, tiles)
            T.copy(U, u)
            T.copy(V, v)
            for i, j in T.Parallel(R, C):
                tiles[i, j] = T.cast(T.cast(tiles[i, j], dtype) * u[i] + v[j], "float16")
            T.copy(tiles, Y)

    return kernel


# A scalar store to the tiles, which a vectorized map has none of.
SCALAR_TILE_STORE = re.compile(r"\(\(half\*\)tiles\)\[[^\]]*\] =")


def test_maps_over_crouton_tiles_use_whole_registers():
    source = _source(_map("activation", "float16"))
    # One register per row pair, in loops over tiles and their row pairs.
    row = re.search(r"half\* (\w+) = \(\(half\*\)tiles\) \+ \((\w+) \* 1024\);", source)
    assert row, source
    pointer, tile = row.groups()
    row_loop = source.index("for (int32_t j_lane = 0; j_lane < 16;", row.end())
    assert source.index(f"for (int32_t {tile} = 0;") < row.start() < row_loop
    assert f"*(half64*)({pointer} + (j_lane * 64)) = " in source[row_loop:]
    # The rows' values: a tile's 32 rows in one register, two of them per row
    # pair. The columns' values: 32 elements, each repeated twice.
    assert "half64 u_lanes = tl_hvx_load_lanes<64>((&(((half*)u)[" in source
    assert "tl_hvx_broadcast_lane<64, 2>(u_lanes, j_lane)" in source
    assert "tl_hvx_load_repeat<2, 64, true>((&(((half*)v)[" in source
    assert not SCALAR_TILE_STORE.search(source)


def test_fp32_maps_over_crouton_tiles_widen_the_windows():
    source = _source(_map("weight", "float32"))
    assert "float32 u_lanes = tl_hvx_load_lanes<32>((&(((float*)u)[" in source
    assert "tl_hvx_broadcast_lane<32, 2>(u_lanes, j_lane)" in source
    assert "tl_hvx_load_repeat<2, 32, true>((&(((float*)v)[" in source
    assert not SCALAR_TILE_STORE.search(source)


@DEVICE
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_maps_over_crouton_tiles_match_torch(kind, dtype):
    import torch

    kernel = tilelang.compile(_map(kind, dtype), out_idx=[3], target="hexagon")
    try:
        gen = torch.Generator().manual_seed(29)
        x = torch.randn(R, C, generator=gen).half()
        u = torch.randn(R, generator=gen).to(getattr(torch, dtype))
        v = torch.randn(C, generator=gen).to(getattr(torch, dtype))
        y = kernel(x, u, v)
        expected = (x.to(u.dtype) * u[:, None] + v[None, :]).half()
        torch.testing.assert_close(y, expected, rtol=1e-2, atol=1e-2)
    finally:
        kernel.adapter.close()


MOVES = {"tiles": ((0, 64, 32, 96), (0, 64, 64, 128)), "elements": ((3, 61, 5, 91), (3, 61, 7, 93))}


def _move(kind, move):
    """Y = zeros, then X's region moved into it through two Crouton buffers of
    layout `kind`: X[sr0:sr1, sc0:sc1] lands at Y[dr0:dr1, dc0:dc1]."""
    (sr0, sr1, sc0, sc1), (dr0, dr1, dc0, dc1) = MOVES[move]

    @T.prim_func
    def kernel(X: T.Tensor((R, C), "float16"), Y: T.Tensor((R, 128), "float16")):
        with T.Kernel(1):
            a = T.alloc_shared((R, C), "float16")
            b = T.alloc_shared((R, 128), "float16")
            T.annotate_layout({a: KINDS[kind](a), b: KINDS[kind](b)})
            T.copy(X, a)
            T.fill(b, 0)
            T.copy(a[sr0:sr1, sc0:sc1], b[dr0:dr1, dc0:dc1])
            T.copy(b, Y)

    return kernel


def test_copies_of_whole_tiles_between_crouton_buffers_move_registers():
    source = _source(_move("activation", "tiles"))
    assert "tl_crouton_move_tiles<false>(" in source
    assert "tl_crouton_move_tiles" not in _source(_move("activation", "elements"))


@DEVICE
@pytest.mark.parametrize("move", sorted(MOVES))
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_copies_between_crouton_buffers_match_torch(kind, move):
    import torch

    (sr0, sr1, sc0, sc1), (dr0, dr1, dc0, dc1) = MOVES[move]
    kernel = tilelang.compile(_move(kind, move), out_idx=[1], target="hexagon")
    try:
        x = torch.randn(R, C, generator=torch.Generator().manual_seed(43)).half()
        expected = torch.zeros(R, 128, dtype=torch.float16)
        expected[dr0:dr1, dc0:dc1] = x[sr0:sr1, sc0:sc1]
        torch.testing.assert_close(kernel(x), expected, rtol=0, atol=0)
    finally:
        kernel.adapter.close()


def _cross_map(kind, dtype):
    """Crouton tiles of layout `kind` = X[i, j] * u[i] + v[j], X row-major in
    VTCM: a map whose registers read row pairs of a buffer of another layout."""

    @T.prim_func
    def kernel(
        X: T.Tensor((R, C), dtype),
        U: T.Tensor((R,), "float32"),
        V: T.Tensor((C,), "float32"),
        Y: T.Tensor((R, C), "float16"),
    ):
        with T.Kernel(1):
            x = T.alloc_shared((R, C), dtype)
            u = T.alloc_shared((R,), "float32")
            v = T.alloc_shared((C,), "float32")
            tiles = T.alloc_shared((R, C), "float16")
            T.annotate_layout({tiles: KINDS[kind](tiles)})
            T.copy(X, x)
            T.copy(U, u)
            T.copy(V, v)
            for i, j in T.Parallel(R, C):
                tiles[i, j] = T.cast(T.cast(x[i, j], "float32") * u[i] + v[j], "float16")
            T.copy(tiles, Y)

    return kernel


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_maps_over_crouton_tiles_read_row_major_buffers_in_registers(dtype):
    source = _source(_cross_map("activation", dtype))
    # A register's row pair: one load of each row's run, and a shuffle.
    ctype = "half" if dtype == "float16" else "float"
    assert re.search(rf"tl_hvx_load_interleave<2, (32|64), true>\(\(&\(\(\({ctype}\*\)x\)\[", source), source
    assert not SCALAR_TILE_STORE.search(source)


@DEVICE
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_maps_over_crouton_tiles_read_row_major_buffers(kind, dtype):
    import torch

    kernel = tilelang.compile(_cross_map(kind, dtype), out_idx=[3], target="hexagon")
    try:
        gen = torch.Generator().manual_seed(41)
        x = torch.randn(R, C, generator=gen).to(getattr(torch, dtype))
        u = torch.randn(R, generator=gen)
        v = torch.randn(C, generator=gen)
        expected = (x.float() * u[:, None] + v[None, :]).half()
        torch.testing.assert_close(kernel(x, u, v), expected, rtol=1e-2, atol=1e-2)
    finally:
        kernel.adapter.close()


def _masked(kind):
    """Y = X where j <= i + d, else 0, through Crouton tiles of layout `kind`:
    a map that computes with its indices, which a register's lanes take from
    their position in it (a row pair's lanes alternate between its rows)."""

    @T.prim_func
    def kernel(X: T.Tensor((R, C), "float16"), Y: T.Tensor((R, C), "float16"), d: T.int32):
        with T.Kernel(1):
            tiles = T.alloc_shared((R, C), "float16")
            T.annotate_layout({tiles: KINDS[kind](tiles)})
            T.copy(X, tiles)
            for i, j in T.Parallel(R, C):
                tiles[i, j] = T.if_then_else(j <= i + d, tiles[i, j], T.float16(0))
            T.copy(tiles, Y)

    return kernel


def test_maps_over_crouton_tiles_compute_with_their_indices_in_registers():
    source = _source(_masked("activation"))
    # A lane's row and column: its index's parity and half.
    assert "tl_vec_ramp<int32_t, 64>(0, 1) % " in source
    assert not SCALAR_TILE_STORE.search(source)


@DEVICE
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_maps_over_crouton_tiles_compute_with_their_indices(kind):
    import torch

    kernel = tilelang.compile(_masked(kind), out_idx=[1], target="hexagon")
    try:
        x = torch.randn(R, C, generator=torch.Generator().manual_seed(37)).half()
        i, j = torch.meshgrid(torch.arange(R), torch.arange(C), indexing="ij")
        for d in (0, 5, -7):
            torch.testing.assert_close(kernel(x, d), torch.where(j <= i + d, x, torch.zeros_like(x)), rtol=0, atol=0)
    finally:
        kernel.adapter.close()


def _reduce(kind, op, dim, dtype, shape=(R, C)):
    """Y = op of X along `dim`, from Crouton tiles of layout `kind`."""
    rows, cols = shape
    n = rows if dim == 1 else cols

    @T.prim_func
    def kernel(X: T.Tensor((rows, cols), "float16"), Y: T.Tensor((n,), dtype)):
        with T.Kernel(1):
            tiles = T.alloc_shared((rows, cols), "float16")
            out = T.alloc_shared((n,), dtype)
            T.annotate_layout({tiles: KINDS[kind](tiles)})
            T.copy(X, tiles)
            getattr(T, "reduce_" + op)(tiles, out, dim=dim)
            T.copy(out, Y)

    return kernel


def test_reductions_of_crouton_tiles_are_one_call():
    source = _source(_reduce("activation", "max", 1, "float16"))
    assert "tl_crouton_reduce<TL_REDUCE_MAX, half, true, false>((&(((half*)out)[0])), (&(((half*)tiles)[0])), 2, 3, 1, (bool)1);" in source
    # Columns of a weight layout, in fp32.
    source = _source(_reduce("weight", "sum", 0, "float32"))
    assert "tl_crouton_reduce<TL_REDUCE_SUM, float, false, true>(" in source
    # The rows of a transposed layout's buffer are the matrix's columns.
    source = _source(_reduce("activation_t", "max", 1, "float16"))
    assert "tl_crouton_reduce<TL_REDUCE_MAX, half, false, false>(" in source


@DEVICE
@pytest.mark.parametrize("dim", [0, 1])
def test_crouton_sum_preserves_zero_and_v79_exact_sums(dim):
    import numpy as np
    import torch
    from tilelang.hexagon.target import hexagon_arch

    target = determine_target("hexagon", return_object=True)
    kernel = tilelang.compile(_reduce("activation", "sum", dim, "float32", (64, 128)), out_idx=[1], target=target)
    try:
        zero = np.zeros((64, 128), dtype=np.float16)
        actual = kernel(torch.from_numpy(zero)).cpu().numpy()
        np.testing.assert_array_equal(actual.view(np.uint32), np.zeros(zero.shape[1 - dim], dtype=np.uint32))
        # Legacy v73/v75 Qfloat uses Von Neumann rounding, not IEEE nearest-even.
        # The nonzero exact-rounding cases below are tested only on v79.
        if hexagon_arch(target) != "v79":
            return
        rng = np.random.default_rng(220)
        scores = rng.uniform(-8, 0, size=(64, 128))
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        counts = np.stack([rng.multinomial(8192, row) for row in p])
        assert counts.max() <= 2048
        # All values and all positive partial sums are exactly representable.
        probabilities = (counts / 8192).astype(np.float16)
        masked = probabilities.copy()
        for row in range(64):
            masked[row, (row * 3) % 129 :] = 0
            if row % 7 == 0:
                masked[row] = 0
        tie = zero.copy()
        tie[:, 0] = 1
        tie[:, 64] = np.array([1], dtype=np.uint16).view(np.float16)[0]
        for values in (probabilities, masked, tie):
            reference = values.astype(np.float64).sum(axis=dim).astype(np.float32)
            actual = kernel(torch.from_numpy(values)).cpu().numpy()
            np.testing.assert_array_equal(actual.view(np.uint32), reference.view(np.uint32))
    finally:
        kernel.adapter.close()


REDUCE_OPS = [("max", "float16"), ("sum", "float32"), ("absmax", "float16"), ("min", "float32")]


# tl_crouton_reduce<K, A, Rows, ColumnTiles> has four (Rows, ColumnTiles)
# paths: activation and weight along both dims reach all four with every op
# (K, A). A transposed kind only flips Rows (checked by
# test_reductions_of_crouton_tiles_are_one_call). 64x64 has an even number of
# column tiles where 64x96 has an odd one; its tile counts are run-time
# arguments, so one kind covers it.
@DEVICE
@pytest.mark.parametrize(
    "kind,op,dtype,dim,shape",
    [(kind, op, dtype, dim, (R, C)) for kind in ("activation", "weight") for op, dtype in REDUCE_OPS for dim in (0, 1)]
    + [("activation", op, dtype, dim, (64, 64)) for op, dtype in REDUCE_OPS for dim in (0, 1)],
)
def test_reductions_of_crouton_tiles_match_torch(kind, op, dtype, dim, shape):
    import torch

    kernel = tilelang.compile(_reduce(kind, op, dim, dtype, shape), out_idx=[1], target="hexagon")
    try:
        x = torch.randn(*shape, generator=torch.Generator().manual_seed(31)).half()
        y = kernel(x)
        xf = x.float()
        expected = {
            "max": lambda: xf.amax(dim),
            "min": lambda: xf.amin(dim),
            "sum": lambda: xf.sum(dim),
            "absmax": lambda: xf.abs().amax(dim),
        }[op]().to(getattr(torch, dtype))
        torch.testing.assert_close(y, expected, rtol=1e-3, atol=1e-2)
    finally:
        kernel.adapter.close()


def _stacked_move(kind, split):
    src_shape, dst_shape = (2, 1, 4, 64, 96), (2, 4, 1, 64, 96)

    @T.prim_func
    def move(X: T.Tensor(src_shape, "float16"), Y: T.Tensor(dst_shape, "float16")):
        with T.Kernel(1):
            src = T.alloc_shared(src_shape, "float16")
            dst = T.alloc_shared(dst_shape, "float16")
            T.annotate_layout({src: KINDS[kind](src), dst: KINDS[kind](dst)})
            T.copy(X, src)
            T.fill(dst, -1)
            if split:
                for b, h in T.grid(2, 3):
                    T.copy(src[b, 0, h, 0:32, 32:96], dst[b, h + 1, 0, 32:64, 0:64])
            else:
                T.copy(src[:, 0, 0:3, 0:32, 32:96], dst[:, 1:4, 0, 32:64, 0:64])
            T.copy(dst, Y)

    return move


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_crouton_stack_moves_match_explicit_slice_per_matrix(kind):
    for arch in ("v73", "v79"):
        target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
        with target, tvm.transform.PassContext(opt_level=3):
            actual = tilelang.lower(_stacked_move(kind, False), target=target)
            reference = tilelang.lower(_stacked_move(kind, True), target=target)
        assert "tl_crouton_move_tiles" in actual.kernel_source
        tvm.ir.assert_structural_equal(actual.device_mod, reference.device_mod)


@pytest.mark.parametrize("case", ["alias", "tile_order", "partial_tile", "bounds"])
def test_crouton_stack_keeps_the_element_copy_when_tiles_cannot_move(case):
    @T.prim_func
    def copy(A: T.Tensor((4, 64, 64), "float16"), O: T.Tensor((4, 64, 64), "float16")):
        with T.Kernel(1):
            if case == "tile_order":
                T.annotate_layout({A: KINDS["activation"](A), O: KINDS["weight"](O)})
            else:
                T.annotate_layout({A: KINDS["activation"](A), O: KINDS["activation"](O)})
            if case == "alias":
                T.copy(A[:3, :, :], A[1:, :, :])
            elif case == "partial_tile":
                T.copy(A[:, :, 1:33], O[:, :, :32])
            elif case == "bounds":
                T.copy(A[2:5, :, :], O[:3, :, :])
            else:
                T.copy(A, O)

    assert "tl_crouton_move_tiles" not in _source(copy)


@DEVICE
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_crouton_stack_moves_write_only_selected_matrices_and_tiles(kind):
    import torch

    kernel = tilelang.compile(_stacked_move(kind, False), target="hexagon", out_idx=1)
    try:
        x = (torch.arange(2 * 4 * 64 * 96) % 1921).reshape(2, 1, 4, 64, 96).half()
        expected = torch.full((2, 4, 1, 64, 96), -1, dtype=torch.float16)
        expected[:, 1:4, 0, 32:64, :64] = x[:, 0, :3, :32, 32:96]
        assert torch.equal(kernel(x), expected)
    finally:
        kernel.adapter.close()
