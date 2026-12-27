"""T.gemm on HMX: K loops, C dtypes, scopes and layouts, sub-regions, transposes."""

import logging
import os

import pytest

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")


def _source(func):
    target = determine_target("hexagon", return_object=True)
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
        return str(tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


def _k_loop(M, N, K, BK, c_dtype="float32", scope="fragment", clear="fill", trans_a=False, trans_b=False):
    """C = A @ B over K in blocks of BK: T.clear and accumulating calls
    ("fill"), clear_accum on the first block ("first"), or one call ("one")."""

    @T.prim_func
    def kernel(
        A: T.Tensor((K, M) if trans_a else (M, K), "float16"),
        B: T.Tensor((N, K) if trans_b else (K, N), "float16"),
        C: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((BK, M) if trans_a else (M, BK), "float16")
            b = T.alloc_shared((N, BK) if trans_b else (BK, N), "float16")
            if scope == "fragment":
                c = T.alloc_fragment((M, N), c_dtype)
            else:
                c = T.alloc_shared((M, N), c_dtype)
            if clear == "fill":
                T.clear(c)
            for k in T.serial(K // BK):
                if trans_a:
                    T.copy(A[k * BK, 0], a)
                else:
                    T.copy(A[0, k * BK], a)
                if trans_b:
                    T.copy(B[0, k * BK], b)
                else:
                    T.copy(B[k * BK, 0], b)
                if clear == "fill":
                    T.gemm(a, b, c, transpose_A=trans_a, transpose_B=trans_b)
                else:
                    T.gemm(a, b, c, transpose_A=trans_a, transpose_B=trans_b, clear_accum=(k == 0))
            T.copy(c, C)

    return kernel


def _sub_matrices(c_dtype):
    """C[64:128, 96:160] += A[1, 32:96, 64:128] @ B[64:128, 32:96], the rest of
    C as given: the operands are corners of larger buffers, A one of two
    matrices."""

    @T.prim_func
    def kernel(
        A: T.Tensor((2, 96, 128), "float16"),
        B: T.Tensor((128, 160), "float16"),
        C0: T.Tensor((128, 192), c_dtype),
        C: T.Tensor((128, 192), c_dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((2, 96, 128), "float16")
            b = T.alloc_shared((128, 160), "float16")
            c = T.alloc_shared((128, 192), c_dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(C0, c)
            T.gemm(a[1, 32:96, 64:128], b[64:128, 32:96], c[64:128, 96:160])
            T.copy(c, C)

    return kernel


def _c_layout(kind):
    """C = A @ B accumulated twice into a C of another layout: fp16 row-major
    ("rows16"), an fp32 C whose rows do not start on registers ("rows32_odd"),
    fp16 Crouton tiles ordered by columns ("columns16") and a transposed fp32
    C ("transposed32")."""

    dtype = "float16" if kind in ("rows16", "columns16") else "float32"
    cols = 48 if kind == "rows32_odd" else 64

    @T.prim_func
    def kernel(A: T.Tensor((64, 64), "float16"), B: T.Tensor((64, 32), "float16"), C: T.Tensor((64, 32), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64, 64), "float16")
            b = T.alloc_shared((64, 32), "float16")
            c = T.alloc_shared((64, cols), dtype)
            if kind == "rows16":
                T.annotate_layout({c: T.Layout((64, cols), lambda i, j: [i, j])})
            elif kind == "columns16":
                T.annotate_layout({c: make_hmx_weight_layout(c)})
            elif kind == "transposed32":
                T.annotate_layout({c: T.Layout((64, cols), lambda i, j: [j, i])})
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c[:, 0:32], clear_accum=True)
            T.gemm(a, b, c[:, 0:32])
            T.copy(c[:, 0:32], C)

    return kernel


def test_k_loops_accumulate_hmx_tiles_into_an_fp32_fragment():
    source = _source(_k_loop(64, 64, 128, 64))
    # Each block is one call, which adds its tiles into the row-major fp32 C:
    # A's row tiles and B's column tiles are their 2 K tiles apart.
    assert (
        "tl_hexagon_hmx_gemm<true, true, false, false>(64, 64, 64, (&(((float*)c)[0])), 64, "
        "(&(((half*)a)[0])), 2048, (&(((half*)b)[0])), 2048, (bool)0, "
    ) in source


def test_fp16_c_accumulates_in_its_crouton_tiles():
    source = _source(_k_loop(64, 64, 128, 64, "float16"))
    # C's tiles, two a row.
    assert "tl_hexagon_hmx_gemm<false, true, false, false>(64, 64, 64, (&(((half*)c)[0])), 2, " in source


def test_a_dynamic_clear_writes_the_first_block_and_adds_the_others():
    for dtype, rows in (("float32", "true"), ("float16", "false")):
        source = _source(_k_loop(64, 64, 128, 64, dtype, "shared", "first"))
        (call,) = [line for line in source.splitlines() if f"tl_hexagon_hmx_gemm<{rows}," in line]
        assert ", (k == 0), " in call


def test_an_overwritten_crouton_c_takes_hmxs_tiles_directly():
    @T.prim_func
    def kernel(A: T.Tensor((64, 64), "float16"), B: T.Tensor((64, 64), "float16"), C: T.Tensor((64, 64), "float16")):
        with T.Kernel(1):
            a = T.alloc_shared((64, 64), "float16")
            b = T.alloc_shared((64, 64), "float16")
            c = T.alloc_shared((64, 64), "float16")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, clear_accum=True)
            T.copy(c, C)

    assert "tl_hexagon_hmx_gemm<false, true, false, true>(64, 64, 64, (&(((half*)c)[0])), 2, " in _source(kernel)


def test_sub_matrices_start_at_their_tiles():
    source = _source(_sub_matrices("float32"))
    # C's sub-matrix starts at row 64, column 96 of its 192 columns. A's starts
    # at tile 18: matrix 1 of 3 x 4 tiles, row tile 1, column tile 2, its row
    # tiles 4 K tiles apart. B's starts at tile 6: column tile 1 of 4 K tiles,
    # K tile 2.
    assert (
        "tl_hexagon_hmx_gemm<true, true, false, false>(64, 64, 64, (&(((float*)c)[12384])), 192, "
        "(&(((half*)a)[18432])), 4096, (&(((half*)b)[6144])), 4096, "
    ) in source


def _run_time_rows(c_dtype="float32"):
    """C = A @ B over the first `rows` rows only, a run-time count; C's other
    rows keep C0's."""

    @T.prim_func
    def kernel(
        A: T.Tensor((128, 64), "float16"),
        B: T.Tensor((64, 32), "float16"),
        C0: T.Tensor((128, 32), c_dtype),
        rows: T.int32,
        C: T.Tensor((128, 32), c_dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((128, 64), "float16")
            b = T.alloc_shared((64, 32), "float16")
            c = T.alloc_shared((128, 32), c_dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(C0, c)
            T.gemm(a, b, c, clear_accum=True, annotations={"hexagon.rows": rows})
            T.copy(c, C)

    return kernel


def test_run_time_rows_are_the_calls_m():
    (call,) = [line for line in _source(_run_time_rows()).splitlines() if "tl_hexagon_hmx_gemm<" in line]
    assert "(rows, 32, 64, " in call


def test_c_of_another_layout_takes_a_row_major_product_element_by_element():
    source = _source(_c_layout("columns16"))
    assert "tl_hexagon_hmx_gemm<true, true, false, false>(64, 32, 64, (&(((half*)product)[0])), 32, " in source
    assert "product)[" in source.split("tl_hexagon_hmx_gemm<", 2)[1]


def test_rows_off_register_boundaries_are_unaligned_stores():
    assert "tl_hexagon_hmx_gemm<true, false, false, false>(" in _source(_c_layout("rows32_odd"))
    assert "tl_hexagon_hmx_gemm<true, true, false, false>(" in _source(_c_layout("rows16"))


def test_gemms_hmx_cannot_run_go_to_hvx_saying_why(caplog):
    @T.prim_func
    def off_tiles(A: T.Tensor((96, 64), "float16"), B: T.Tensor((64, 64), "float16"), C: T.Tensor((64, 64), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((96, 64), "float16")
            b = T.alloc_shared((64, 64), "float16")
            c = T.alloc_fragment((64, 64), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a[16:80, :], b, c, clear_accum=True)
            T.copy(c, C)

    @T.prim_func
    def fp32_operands(A: T.Tensor((64, 64), "float32"), B: T.Tensor((64, 64), "float32"), C: T.Tensor((64, 64), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64, 64), "float32")
            b = T.alloc_shared((64, 64), "float32")
            c = T.alloc_fragment((64, 64), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, clear_accum=True)
            T.copy(c, C)

    for func, reason in (
        (off_tiles, "A (a)'s region does not start on a 32 x 32 tile"),
        (fp32_operands, "HMX multiplies fp16 operands, not float32 x float32"),
    ):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="tilelang.hexagon.op.gemm"):
            source = _source(func)
        assert "tl_hexagon_hmx_" not in source
        assert "tl_hvx_gemm<" in source
        assert f"runs on HVX, not on HMX: {reason}" in caplog.text


def test_gemms_off_tiles_multiply_padded_tiles_on_hmx():
    # A, B and C are padded to whole tiles, so HMX stores whole tiles of C;
    # K stays 200, and the call zeroes A's and B's padding along it.
    source = _source(_k_loop(16, 48, 200, 200, clear="first"))
    assert "tl_crouton_copy<true, false>((&(((half*)a)[0])), 1, 7, 0, 0, 16, 200," in source
    assert "tl_crouton_copy<true, true>((&(((half*)b)[0])), 7, 2, 0, 0, 200, 48," in source
    assert "tl_hexagon_hmx_gemm<true, true, false, false>(32, 64, 200, (&(((float*)c)[0])), 64," in source
    # An fp16 C padded to whole tiles takes the Crouton layout, whose padding
    # its copy out leaves.
    source = _source(_k_loop(17, 40, 64, 64, "float16", "shared", clear="first"))
    assert "tl_hexagon_hmx_gemm<false, true, false, true>(32, 64, 64, (&(((half*)c)[0])), 2," in source
    assert "tl_crouton_copy<false, false>((&(((half*)c)[0])), 1, 2, 0, 0, 17, 40," in source


def _c_part(c_dtype):
    """C[32:49, 0:40] = A @ B, the rest of C as given: a GEMM off tiles into
    part of a C of whole tiles, whose other rows and columns it keeps."""

    @T.prim_func
    def kernel(
        A: T.Tensor((17, 64), "float16"), B: T.Tensor((64, 40), "float16"), C0: T.Tensor((64, 64), c_dtype), C: T.Tensor((64, 64), c_dtype)
    ):
        with T.Kernel(1):
            a = T.alloc_shared((17, 64), "float16")
            b = T.alloc_shared((64, 40), "float16")
            c = T.alloc_shared((64, 64), c_dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(C0, c)
            T.gemm(a, b, c[32:49, 0:40], clear_accum=True)
            T.copy(c, C)

    return kernel


@pytest.mark.parametrize("c_dtype", ["float32", "float16"])
def test_a_gemm_into_part_of_c_stores_only_its_rows_and_columns(c_dtype):
    # C is not padded: the last tiles store 17 rows and 40 columns.
    source = _source(_c_part(c_dtype))
    assert "tl_hexagon_hmx_gemm<" in source and "(17, 40, 64, " in source


def test_gemms_of_one_row_stay_on_hvx(caplog):
    with caplog.at_level(logging.DEBUG, logger="tilelang.hexagon.op.gemm"):
        source = _source(_k_loop(1, 64, 64, 64, clear="first"))
    assert "tl_hexagon_hmx_" not in source and "tl_hvx_gemm<" in source
    assert "runs on HVX, not on HMX: HMX multiplies padded tiles from M = 2 rows, not 1" in caplog.text


def test_operands_in_other_layouts_are_rejected():
    @T.prim_func
    def kernel(A: T.Tensor((64, 64), "float16"), B: T.Tensor((64, 64), "float16"), C: T.Tensor((64, 64), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64, 64), "float16")
            b = T.alloc_shared((64, 64), "float16")
            c = T.alloc_fragment((64, 64), "float32")
            T.annotate_layout({a: make_hmx_weight_layout(a)})
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, clear_accum=True)
            T.copy(c, C)

    with pytest.raises(Exception, match=r"reads A \(a\) in the HMX activation layout"):
        _source(kernel)


def _tolerance(ref, calls):
    # Each call rounds its product to fp16 (half an ulp), and an fp16 C each
    # running sum.
    return (calls + 1) * 2.0**-10 * float(ref.abs().max())


def _run(func, *inputs):
    kernel = tilelang.compile(func, out_idx=[len(inputs)], target="hexagon")
    try:
        return kernel(*inputs)
    finally:
        kernel.adapter.close()


# A pairwise covering array of c_dtype x scope x clear x transposes: every
# transpose takes both values of each other factor, and every pair of
# c_dtype, scope and clear occurs. Transposes also run in
# test_off_tile_shapes_match_torch and test_partial_k_*.
@DEVICE
@pytest.mark.parametrize(
    "c_dtype, scope, clear, trans_a, trans_b",
    [
        ("float32", "fragment", "fill", False, False),
        ("float16", "shared", "first", False, False),
        ("float32", "shared", "first", True, False),
        ("float16", "fragment", "fill", True, False),
        ("float16", "fragment", "first", False, True),
        ("float32", "shared", "fill", False, True),
        ("float16", "shared", "fill", True, True),
        ("float32", "fragment", "first", True, True),
    ],
)
def test_k_loops_match_torch(c_dtype, scope, clear, trans_a, trans_b):
    import torch

    M, N, K, BK = 64, 96, 128, 64
    a = (torch.randn(M, K) * 0.25).half()
    b = (torch.randn(K, N) * 0.25).half()
    out = _run(
        _k_loop(M, N, K, BK, c_dtype, scope, clear, trans_a, trans_b),
        a.t().contiguous() if trans_a else a,
        b.t().contiguous() if trans_b else b,
    )
    ref = a.float() @ b.float()
    torch.testing.assert_close(out, ref, atol=_tolerance(ref, K // BK), rtol=0)


@DEVICE
@pytest.mark.parametrize(
    "M, N, K, BK",
    [
        (32, 32, 32, 32),  # one tile
        (128, 64, 256, 128),
        (32, 64, 1088, 1088),  # one call of 34 K tiles: two deep packets
        (64, 32, 2048, 1024),  # 32 K tiles per call: one full packet
    ],
)
def test_shapes_match_torch(M, N, K, BK):
    import torch

    a = (torch.randn(M, K) * 0.1).half()
    b = (torch.randn(K, N) * 0.1).half()
    out = _run(_k_loop(M, N, K, BK, clear="first"), a, b)
    ref = a.float() @ b.float()
    torch.testing.assert_close(out, ref, atol=_tolerance(ref, K // BK), rtol=0)


@DEVICE
@pytest.mark.parametrize("c_dtype", ["float32", "float16"])
def test_run_time_rows_match_torch(c_dtype):
    import torch

    a = (torch.randn(128, 64) * 0.25).half()
    b = (torch.randn(64, 32) * 0.25).half()
    c0 = torch.randn(128, 32).to(getattr(torch, c_dtype))
    kernel = tilelang.compile(_run_time_rows(c_dtype), out_idx=[4], target="hexagon")
    try:
        for rows in (32, 96, 128):
            out = kernel(a, b, c0, rows).float()
            ref = c0.float().clone()
            ref[:rows] = a[:rows].float() @ b.float()
            torch.testing.assert_close(out, ref, atol=_tolerance(ref, 1), rtol=0)
    finally:
        kernel.adapter.close()


@DEVICE
@pytest.mark.parametrize("c_dtype", ["float32", "float16"])
def test_sub_matrices_match_torch(c_dtype):
    import torch

    a = (torch.randn(2, 96, 128) * 0.25).half()
    b = (torch.randn(128, 160) * 0.25).half()
    c0 = torch.randn(128, 192).to(getattr(torch, c_dtype))
    out = _run(_sub_matrices(c_dtype), a, b, c0).float()
    ref = c0.float().clone()
    ref[64:128, 96:160] += a[1, 32:96, 64:128].float() @ b[64:128, 32:96].float()
    torch.testing.assert_close(out, ref, atol=_tolerance(ref, 1), rtol=0)


@DEVICE
@pytest.mark.parametrize("trans_a, trans_b", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("c_dtype, prefix", [("float32", 33), ("float16", 18), ("float32", 40)])
def test_partial_k_keeps_both_operands_for_the_next_gemm(trans_a, trans_b, c_dtype, prefix):
    import torch

    @T.prim_func
    def reuse(A: T.Tensor((2, 64, 64), "float16"), B: T.Tensor((2, 64, 64), "float16"), O: T.Tensor((2, 64, 64), c_dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((2, 64, 64), "float16")
            b = T.alloc_shared((2, 64, 64), "float16")
            c = T.alloc_shared((2, 64, 64), c_dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(
                a[1, :prefix, :] if trans_a else a[1, :, :prefix],
                b[1, :, :prefix] if trans_b else b[1, :prefix, :],
                c[0, :, :],
                transpose_A=trans_a,
                transpose_B=trans_b,
                clear_accum=True,
            )
            T.gemm(a[1, :, :], b[1, :, :], c[1, :, :], transpose_A=trans_a, transpose_B=trans_b, clear_accum=True)
            T.copy(c, O)

    # Small integral values keep both reference products exactly representable.
    gen = torch.Generator().manual_seed(326)
    a = torch.randint(-2, 3, (2, 64, 64), generator=gen).half()
    b = torch.randint(-2, 3, (2, 64, 64), generator=gen).half()
    out = _run(reuse, a.mT.contiguous() if trans_a else a, b.mT.contiguous() if trans_b else b)
    reference = torch.stack((a[1, :, :prefix].float() @ b[1, :prefix].float(), a[1].float() @ b[1].float()))
    torch.testing.assert_close(out.float(), reference, rtol=0, atol=0)


@DEVICE
@pytest.mark.parametrize("prefix,m,n", [(1025, 32, 32), (1032, 32, 32), (33, 32, 32), (33, 64, 32), (33, 64, 64)])
def test_partial_k_last_deep_packet(prefix, m, n):
    import torch

    k = (prefix + 31) // 32 * 32

    @T.prim_func
    def gemm(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((m, k), "float16")
            b = T.alloc_shared((k, n), "float16")
            c = T.alloc_shared((m, n), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a[:, :prefix], b[:prefix, :], c, clear_accum=True)
            T.copy(c, C)

    rows = (torch.arange(m) // 32 + 1).float()[:, None]
    cols = (torch.arange(n) // 32 + 1).float()[None, :]
    a = rows.expand(m, k).half()
    b = cols.expand(k, n).half()
    a[:, prefix:] = float("nan")
    b[prefix:, :] = float("inf")
    torch.testing.assert_close(_run(gemm, a, b), rows * cols * prefix, rtol=0, atol=0)


@DEVICE
@pytest.mark.parametrize("kind", ["rows16", "rows32_odd", "columns16", "transposed32"])
def test_c_layouts_match_torch(kind):
    import torch

    a = (torch.randn(64, 64) * 0.25).half()
    b = (torch.randn(64, 32) * 0.25).half()
    out = _run(_c_layout(kind), a, b)
    ref = 2 * (a.float() @ b.float())
    torch.testing.assert_close(out, ref, atol=_tolerance(ref, 2), rtol=0)


@DEVICE
@pytest.mark.parametrize(
    "M, N, K, BK, c_dtype, scope, trans_a, trans_b",
    [
        (16, 512, 512, 512, "float32", "fragment", False, False),  # #84's case
        (16, 48, 200, 200, "float32", "fragment", False, False),  # K off tiles
        (17, 32, 64, 64, "float32", "fragment", False, False),  # a prefill's tail
        (33, 47, 100, 50, "float32", "shared", False, False),  # K tails in a loop
        (40, 40, 72, 72, "float16", "shared", False, False),
        (9, 64, 96, 96, "float16", "fragment", False, True),
        (16, 48, 200, 200, "float32", "fragment", True, True),
        (2, 40, 70, 70, "float16", "shared", True, False),
    ],
)
def test_off_tile_shapes_match_torch(M, N, K, BK, c_dtype, scope, trans_a, trans_b):
    import torch

    a = (torch.randn(M, K) * 0.25).half()
    b = (torch.randn(K, N) * 0.25).half()
    out = _run(
        _k_loop(M, N, K, BK, c_dtype, scope, "first", trans_a, trans_b),
        a.t().contiguous() if trans_a else a,
        b.t().contiguous() if trans_b else b,
    )
    ref = a.float() @ b.float()
    torch.testing.assert_close(out.float(), ref, atol=_tolerance(ref, K // BK), rtol=0)


@DEVICE
@pytest.mark.parametrize("c_dtype", ["float32", "float16"])
def test_a_gemm_into_part_of_c_matches_torch(c_dtype):
    import torch

    a = (torch.randn(17, 64) * 0.25).half()
    b = (torch.randn(64, 40) * 0.25).half()
    c0 = torch.randn(64, 64).to(getattr(torch, c_dtype))
    out = _run(_c_part(c_dtype), a, b, c0)
    ref = c0.clone().float()
    ref[32:49, 0:40] = a.float() @ b.float()
    torch.testing.assert_close(out.float(), ref, atol=_tolerance(ref, 1), rtol=0)


def _worker_k_loops(NB, M, N, K, BK, num_workers):
    """NB independent K loops of accumulating calls into fp32 C, one per tile
    program, spread over a worker pool."""

    @T.prim_func
    def kernel(A: T.Tensor((NB, M, K), "float16"), B: T.Tensor((NB, K, N), "float16"), C: T.Tensor((NB, M, N), "float32")):
        with T.Kernel(NB, num_workers=num_workers) as bx:
            a = T.alloc_shared((M, K), "float16")
            b = T.alloc_shared((K, N), "float16")
            c = T.alloc_fragment((M, N), "float32")
            T.copy(A[bx, :, :], a)
            T.copy(B[bx, :, :], b)
            for k in T.serial(K // BK):
                T.gemm(a[:, k * BK : (k + 1) * BK], b[k * BK : (k + 1) * BK, :], c, clear_accum=(k == 0))
            T.copy(c, C[bx, :, :])

    return kernel


def test_workers_take_hmx_one_output_tile_at_a_time():
    # One tile program holds HMX for its whole call; a pool's workers share
    # it, a tile at a time (Shared).
    assert "tl_hexagon_hmx_gemm<true, true, false, false>(" in _source(_worker_k_loops(6, 64, 64, 128, 64, 1))
    assert "tl_hexagon_hmx_gemm<true, true, true, false>(" in _source(_worker_k_loops(6, 64, 64, 128, 64, 6))


@DEVICE
@pytest.mark.parametrize("num_workers, M, N", [(2, 64, 96), (6, 64, 96), (6, 17, 40)])
def test_worker_k_loops_match_torch(num_workers, M, N):
    import torch

    NB, K, BK = 6, 256, 64
    a = (torch.randn(NB, M, K) * 0.1).half()
    b = (torch.randn(NB, K, N) * 0.1).half()
    kernel = tilelang.compile(_worker_k_loops(NB, M, N, K, BK, num_workers), out_idx=[2], target="hexagon")
    try:
        out = kernel(a, b)
    finally:
        kernel.adapter.close()
    ref = torch.bmm(a.float(), b.float())
    torch.testing.assert_close(out, ref, atol=_tolerance(ref, K // BK), rtol=0)


def _worker_product(m, n, k, workers, dtype="float16", add=False, rows=False):
    @T.prim_func
    def kernel(
        A: T.Tensor((workers, m, k), "float16"),
        B: T.Tensor((n, k), "float16"),
        C: T.Tensor((workers, m, n), dtype),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            a = T.alloc_shared((m, k), "float16")
            b = T.alloc_shared((n, k), "float16")
            c = T.alloc_shared((m, n), dtype)
            T.copy(A[worker, :, :], a)
            T.copy(B, b)
            if add:
                T.clear(c)
            if rows:
                T.gemm(a, b, c, transpose_B=True, clear_accum=True, annotations={"hexagon.rows": (worker % 2 + 1) * 32})
            else:
                T.gemm(a, b, c, transpose_B=True, clear_accum=not add)
            T.copy(c, C[worker, :, :])

    return kernel


@pytest.mark.parametrize(
    "m, n, k, whole",
    [
        (64, 256, 64, False),
        (64, 960, 64, True),
        (64, 512, 512, True),
        (64, 1024, 256, True),
        (32, 512, 64, False),
        (256, 128, 64, False),
        (64, 1056, 64, False),
        (64, 512, 544, False),
        (64, 512, 63, False),
    ],
)
def test_worker_product_lock_scope(m, n, k, whole):
    source = _source(_worker_product(m, n, k, 4))
    assert "tl_hmx_worker_scope" in source
    shared = "false" if whole else "true"
    assert f"tl_hexagon_hmx_gemm<false, true, {shared}, true>(" in source


def test_worker_product_keeps_tile_lock_for_epilogues_and_variable_rows():
    assert "tl_hexagon_hmx_gemm<true, true, true, false>(" in _source(_worker_product(64, 512, 64, 4, "float32"))
    assert "tl_hexagon_hmx_gemm<false, true, true, false>(" in _source(_worker_product(64, 512, 64, 4, add=True))
    assert "tl_hexagon_hmx_gemm<false, true, true, true>(" in _source(_worker_product(64, 512, 64, 4, rows=True))


@DEVICE
def test_worker_product_outputs_are_independent():
    import torch

    from tilelang.hexagon.runtime.session import Session

    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = torch.Generator().manual_seed(1729)
    a = torch.randint(-1, 2, (workers, 64, 64), generator=rng).half()
    b = torch.randint(-1, 2, (512, 64), generator=rng).half()
    with Session([(_worker_product(64, 512, 64, workers), [2])]) as session:
        for i in range(4):
            x = a.roll(i, 0)
            got = session.kernels[0](x, b)
            torch.testing.assert_close(got, (x.float() @ b.float().T).half(), atol=0, rtol=0)
