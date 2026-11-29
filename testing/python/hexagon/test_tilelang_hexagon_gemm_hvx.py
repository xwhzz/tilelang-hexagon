"""T.gemm on HVX: the GEMMs HMX does not run, one tl_hvx_gemm call (hvx_gemm.h)."""

import logging
import os

import pytest

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")


def _source(func):
    target = determine_target("hexagon", return_object=True)
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
        return str(tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


def _row_major(*buffers):
    """Row-major layouts of their own for 2D buffers: a gemm of such operands
    keeps the unit they chose (HVX), where HMX would otherwise multiply fp16
    operands off whole tiles in padded tiles (PadHMXOperands)."""
    T.annotate_layout({b: T.Layout(tuple(b.shape), lambda i, j: [i, j]) for b in buffers})


def _gemm(M, N, K, BK=None, ab="float16", c_dtype="float32", trans_a=False, trans_b=False, clear="fill"):
    """C = A @ B over K in blocks of BK (all of K by default): T.clear and
    accumulating calls ("fill"), or clear_accum on the first block ("first").
    A and B are row-major, on HVX (_row_major)."""

    BK = BK or K

    @T.prim_func
    def kernel(
        A: T.Tensor((K, M) if trans_a else (M, K), ab),
        B: T.Tensor((N, K) if trans_b else (K, N), ab),
        C: T.Tensor((M, N), c_dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((BK, M) if trans_a else (M, BK), ab)
            b = T.alloc_shared((N, BK) if trans_b else (BK, N), ab)
            c = T.alloc_fragment((M, N), c_dtype)
            _row_major(a, b)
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


def _tile_aligned(layouts, extra=0, pitch=64, runtime_rows=False):
    @T.prim_func
    def kernel(A: T.Tensor((32, 64), "float16"), B: T.Tensor((64, 64), "float16"), C: T.Tensor((32, 64), "float32")):
        with T.Kernel(1):
            a = T.sblock_alloc_buffer((32 + extra, 64), "float16", strides=(pitch, 1), scope="shared.dyn")
            b = T.alloc_shared((64, 64), "float16")
            c = T.alloc_fragment((32, 64), "float32")
            if layouts in ("a", "both", "weight"):
                _row_major(a)
            if layouts in ("b", "both"):
                _row_major(b)
            if layouts in ("weight", "hmx"):
                T.annotate_layout({b: make_hmx_weight_layout(b)})
            if pitch == 64:
                T.copy(A, a[:32, :])
            else:
                for i, j in T.grid(32, 64):
                    a[i, j] = A[i, j]
            T.copy(B, b)
            T.gemm(a[:32, :], b, c, clear_accum=True, annotations={"hexagon.rows": 32} if runtime_rows else {})
            T.copy(c, C)

    return kernel


@pytest.mark.parametrize("layouts", ["a", "b", "both", "weight", "hmx", "none"])
def test_explicit_layout_selects_the_unit_before_inference(layouts):
    source = _source(_tile_aligned(layouts))
    if layouts in ("hmx", "none"):
        assert "tl_hexagon_hmx_gemm<" in source
    else:
        helper = "tl_hvx_gemm_weight<" if layouts == "weight" else "tl_hvx_gemm<"
        call = next(line.strip() for line in source.splitlines() if helper in line)
        control = _source(_tile_aligned(layouts, extra=1))
        assert call in control


def test_shared_weight_keeps_the_layout_inferred_by_another_gemm():
    @T.prim_func
    def kernel(A: T.Tensor((32, 64), "float16"), B: T.Tensor((64, 64), "float16"), C: T.Tensor((32, 64), "float32")):
        with T.Kernel(1):
            row = T.alloc_shared((32, 64), "float16")
            act = T.alloc_shared((32, 64), "float16")
            weight = T.alloc_shared((64, 64), "float16")
            c = T.alloc_fragment((32, 64), "float32")
            _row_major(row)
            T.copy(A, row)
            T.copy(A, act)
            T.copy(B, weight)
            T.gemm(row, weight, c, clear_accum=True)
            T.gemm(act, weight, c)
            T.copy(c, C)

    source = _source(kernel)
    assert "tl_hvx_gemm_weight<" in source and "tl_hexagon_hmx_gemm<" in source


def test_explicit_row_major_keeps_remapped_pitch_and_hmx_row_contract():
    assert "tl_hvx_gemm<32, 64, 64, false, false, 64, 64, 64," in _source(_tile_aligned("both", pitch=80))
    with pytest.raises(Exception, match="reads A .* in the HMX activation layout"):
        _source(_tile_aligned("both", runtime_rows=True))


@DEVICE
@pytest.mark.parametrize("layouts", ["both", "weight"])
def test_tile_aligned_explicit_row_major_matches_torch(layouts):
    _check(_tile_aligned(layouts, pitch=80), 32, 64, 64)


def _sub_matrices():
    """C[2:5, 1:66] = A[1:4, 3:40] @ B[3:40, 5:70]: regions off register
    boundaries, in larger buffers."""

    @T.prim_func
    def kernel(A: T.Tensor((8, 64), "float16"), B: T.Tensor((64, 80), "float16"), C: T.Tensor((8, 80), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((8, 64), "float16")
            b = T.alloc_shared((64, 80), "float16")
            c = T.alloc_fragment((8, 80), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.clear(c)
            T.gemm(a[1:4, 3:40], b[3:40, 5:70], c[2:5, 1:66])
            T.copy(c, C)

    return kernel


def _weight_gemm(M, N, K, BN, BK, c_dtype="float32", trans_b=False):
    """C = A @ B for B the HMX weight operand in DDR ([K, N], or [N, K] with
    trans_b, in Crouton tiles): blocks [BK, BN] of it into VTCM by DMA, each
    multiplied on HVX into its columns of C, the first block of K clearing
    them."""

    @T.prim_func
    def kernel(A: T.Tensor((M, K), "float16"), B: T.Tensor((N, K) if trans_b else (K, N), "float16"), C: T.Tensor((M, N), c_dtype)):
        with T.Kernel(1):
            a = T.alloc_fragment((M, K), "float16")
            b = T.alloc_shared((BN, BK) if trans_b else (BK, BN), "float16")
            c = T.alloc_fragment((M, N), c_dtype)
            T.annotate_layout({B: make_hmx_weight_layout(B, transposed=trans_b), b: make_hmx_weight_layout(b, transposed=trans_b)})
            T.copy(A, a)
            for n in T.serial(N // BN):
                for k in T.serial(K // BK):
                    if trans_b:
                        T.dma_copy(B[n * BN : (n + 1) * BN, k * BK : (k + 1) * BK], b)
                    else:
                        T.dma_copy(B[k * BK : (k + 1) * BK, n * BN : (n + 1) * BN], b)
                    T.dma_wait()
                    T.gemm(a[:, k * BK : (k + 1) * BK], b, c[:, n * BN : (n + 1) * BN], transpose_B=trans_b, clear_accum=(k == 0))
            T.copy(c, C)

    return kernel


def _weight_tiles(b):
    """The bytes of b [K, N] as the HMX weight operand: Crouton tiles by
    columns ([nt, kt]), element (k, n) of a tile at (k % 32 // 2) * 64 +
    n % 32 * 2 + k % 2."""
    K, N = b.shape
    return b.reshape(K // 32, 16, 2, N // 32, 32).permute(3, 0, 1, 4, 2).reshape(K, N).contiguous()


def _calls(source, name="tl_hvx_gemm"):
    return [line.strip() for line in source.splitlines() if f"{name}<" in line]


def test_gemvs_run_on_hvx():
    source = _source(_gemm(1, 1024, 4096, 256))
    assert "tl_hexagon_hmx_" not in source
    (call,) = _calls(source)
    # M, N, K, trans_A, trans_B, the row strides, then whether A, B and C start
    # on register boundaries.
    assert call.startswith("tl_hvx_gemm<1, 1024, 256, false, false, 256, 1024, 1024, true, true, true>(")
    assert call.endswith("(bool)0);")


def test_transposed_operands_pick_the_schedule_in_the_call():
    (call,) = _calls(_source(_gemm(3, 100, 96, trans_b=True)))
    assert call.startswith("tl_hvx_gemm<3, 100, 96, false, true, 96, 96, 100, true, true, true>(")
    (call,) = _calls(_source(_gemm(16, 64, 64, trans_a=True)))
    assert call.startswith("tl_hvx_gemm<16, 64, 64, true, false, 16, 64, 64, true, true, true>(")


def test_fp32_operands_run_on_hvx():
    (call,) = _calls(_source(_gemm(64, 64, 64, ab="float32")))
    assert call.startswith("tl_hvx_gemm<64, 64, 64, false, false, 64, 64, 64,")
    assert "(float*)a" in call


def test_a_dynamic_clear_is_the_last_argument():
    (call,) = _calls(_source(_gemm(1, 256, 512, 128, clear="first")))
    assert call.endswith("(k == 0));")


def test_sub_matrices_start_at_their_first_elements():
    (call,) = _calls(_source(_sub_matrices()))
    # a[1, 3] is 67 fp16 from a's start, b[3, 5] 245 and c[2, 1] 161 fp32:
    # none on a register boundary.
    assert call.startswith("tl_hvx_gemm<3, 65, 37, false, false, 64, 80, 80, false, false, false>(")
    assert "((float*)c)[161]" in call and "((half*)a)[67]" in call and "((half*)b)[245]" in call


def test_gemms_neither_unit_runs_say_why(caplog):
    with caplog.at_level(logging.WARNING, logger="tilelang.hexagon.op.gemm"):
        source = _source(_gemm(16, 64, 64, trans_a=True, trans_b=True))
    assert "tl_hvx_gemm" not in source
    assert (
        "runs as a scalar loop, not on HMX: A (a) is not whole 32 x 32 tiles; not on HVX: HVX reads A or B along K, so not both transposed"
    ) in caplog.text


def _laid_out_b(layout):
    @T.prim_func
    def kernel(A: T.Tensor((16, 64), "float16"), B: T.Tensor((64, 64), "float16"), C: T.Tensor((16, 64), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((16, 64), "float16")
            b = T.alloc_shared((64, 64), "float16")
            c = T.alloc_fragment((16, 64), "float32")
            T.annotate_layout({b: layout(b)})
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, clear_accum=True)
            T.copy(c, C)

    return kernel


def test_a_weight_layout_b_runs_on_hvx():
    (call,) = _calls(_source(_laid_out_b(make_hmx_weight_layout)), "tl_hvx_gemm_weight")
    # M, N, K, A's and C's row strides, whether A starts on a register
    # boundary, and the elements between B's panels (its matrix's K tiles).
    assert call.startswith("tl_hvx_gemm_weight<16, 64, 64, 64, 64, true, 2048>(")


@pytest.mark.parametrize("arch, uses_pairs", [("v73", True), ("v75", False), ("v79", True)])
@pytest.mark.parametrize("n,k", [(256, 128), (128, 256)])
def test_four_row_weight_schedule_requires_vtcm(monkeypatch, arch, uses_pairs, n, k):
    monkeypatch.setenv("HEXAGON_DSP_ARCH", arch)

    @T.prim_func
    def kernel(A: T.Tensor((4, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((4, n), "float32")):
        with T.Kernel(1):
            b = T.alloc_shared((k, n), "float16")
            T.annotate_layout({B: make_hmx_weight_layout(B), b: make_hmx_weight_layout(b)})
            T.dma_copy(B, b)
            T.dma_wait()
            T.gemm(A, B, C, clear_accum=True)
            T.gemm(A, b, C)

    source = _source(kernel)
    generic = _calls(source, "tl_hvx_gemm_weight")
    paired = _calls(source, "tl_hvx_gemm_weight_row_pairs")
    assert len(generic) == (1 if uses_pairs else 2)
    assert len(paired) == int(uses_pairs)
    assert "(&(B[0]))" in generic[0]


def test_operands_in_other_layouts_run_as_scalar_loops(caplog):
    with caplog.at_level(logging.WARNING, logger="tilelang.hexagon.op.gemm"):
        source = _source(_laid_out_b(make_hmx_activation_layout))
    assert "tl_hvx_gemm" not in source
    assert "T.gemm(a, b, c) runs as a scalar loop, not on HVX: b is in a Crouton layout, not the HMX weight operand's" in caplog.text


def test_weight_layout_gemvs_take_regions_of_whole_tiles():
    source = _source(_weight_gemm(1, 256, 7680, 64, 1920))
    (call,) = _calls(source, "tl_hvx_gemm_weight")
    # A block of 60 K tiles, panels of the block 60 tiles apart; A's blocks of
    # 1920 fp16 start on register boundaries.
    assert call.startswith("tl_hvx_gemm_weight<1, 64, 1920, 7680, 256, true, 61440>(")
    assert "(&(((float*)c)[(n * 64)]))" in call and "(&(((half*)a)[(k * 1920)]))" in call
    assert call.endswith("(k == 0));")
    (call,) = _calls(_source(_weight_gemm(2, 64, 128, 64, 64, trans_b=True)), "tl_hvx_gemm_weight")
    assert call.startswith("tl_hvx_gemm_weight<2, 64, 64, 128, 64, true, 2048>(")


def _run(func, *inputs):
    kernel = tilelang.compile(func, out_idx=[len(inputs)], target="hexagon")
    try:
        return kernel(*inputs)
    finally:
        kernel.adapter.close()


def _check(func, M, N, K, ab="float16", c_dtype="float32", trans_a=False, trans_b=False, calls=1):
    import torch

    dtype = getattr(torch, ab)
    a = torch.randn(M, K).to(dtype)
    b = (torch.randn(K, N) * 0.1).to(dtype)
    ref = a.float() @ b.float()
    out = _run(func, a.t().contiguous() if trans_a else a, b.t().contiguous() if trans_b else b).float()
    # qf32 sums; an fp16 C rounds once per call.
    rounding = calls * 2.0**-10 if c_dtype == "float16" else 1e-5
    torch.testing.assert_close(out, ref, atol=rounding * float(ref.abs().max()) + 1e-5, rtol=0)


# Every shape (each has its own static tails) in both C dtypes, and every
# (c_dtype, transpose) pair in at least two shapes.
@DEVICE
@pytest.mark.parametrize(
    "M, N, K, c_dtype, trans_a, trans_b",
    [
        # a GEMV
        (1, 1024, 256, "float32", False, False),
        (1, 1024, 256, "float16", True, False),
        (1, 1024, 256, "float32", False, True),
        # tails everywhere
        (3, 100, 33, "float16", False, False),
        (3, 100, 33, "float32", True, False),
        (3, 100, 33, "float16", False, True),
        (17, 48, 200, "float32", False, False),
        (17, 48, 200, "float16", True, False),
        (17, 48, 200, "float16", False, True),
        (2, 300, 7, "float16", False, False),
        (2, 300, 7, "float32", False, True),
        (5, 1, 64, "float32", True, False),
        (5, 1, 64, "float16", False, True),
        (40, 72, 96, "float16", False, False),
        (40, 72, 96, "float32", True, False),
    ],
)
def test_gemms_match_torch(M, N, K, c_dtype, trans_a, trans_b):
    func = _gemm(M, N, K, c_dtype=c_dtype, trans_a=trans_a, trans_b=trans_b, clear="first")
    _check(func, M, N, K, c_dtype=c_dtype, trans_a=trans_a, trans_b=trans_b)


@DEVICE
@pytest.mark.parametrize("trans_a, trans_b", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("M, N, K", [(1, 256, 96), (7, 70, 45), (32, 96, 64)])
def test_fp32_gemms_match_torch(M, N, K, trans_a, trans_b):
    _check(
        _gemm(M, N, K, ab="float32", trans_a=trans_a, trans_b=trans_b, clear="first"),
        M,
        N,
        K,
        ab="float32",
        trans_a=trans_a,
        trans_b=trans_b,
    )


@DEVICE
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("ab, c_dtype, block_k", [("float16", "float32", 128), ("float16", "float16", 128), ("float32", "float32", 64)])
def test_k_loops_accumulate_across_calls(ab, c_dtype, block_k, trans_b):
    _check(
        _gemm(2, 160, 512, block_k, ab=ab, c_dtype=c_dtype, trans_b=trans_b),
        2,
        160,
        512,
        ab=ab,
        c_dtype=c_dtype,
        trans_b=trans_b,
        calls=512 // block_k,
    )


def _long_dot_region(M, N, ldb, offset, c_dtype, clear, lda=1024, a_offset=0):
    @T.prim_func
    def kernel(
        A: T.Tensor((M, lda), "float16"),
        B: T.Tensor((N, ldb), "float16"),
        Init: T.Tensor((M, N), c_dtype),
        C: T.Tensor((M, N), c_dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((M, lda), "float16")
            b = T.alloc_shared((N, ldb), "float16")
            c = T.alloc_fragment((M, N), c_dtype)
            _row_major(a, b)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Init, c)
            T.gemm(a[:, a_offset : a_offset + 1024], b[:, offset : offset + 1024], c, transpose_B=True, clear_accum=clear)
            T.copy(c, C)

    return kernel


@DEVICE
@pytest.mark.parametrize("clear", [True, False])
@pytest.mark.parametrize(
    "M, N, ldb, offset, c_dtype",
    [
        (2, 64, 1024, 0, "float32"),
        (3, 33, 1024, 0, "float32"),  # two-row tile followed by one row and one column
        (4, 65, 1088, 0, "float32"),  # two row tiles, padded B rows and a column tail
        (3, 33, 1025, 1, "float32"),  # unaligned B region keeps the general path
        (2, 64, 1024, 0, "float16"),
        (1, 64, 1024, 0, "float32"),
        (1, 65, 1088, 0, "float16"),  # single row, padded B, column tail and half output
        (2, 31, 1024, 0, "float32"),  # partial-output schedule control
    ],
)
def test_long_dot_regions_match_torch(M, N, ldb, offset, c_dtype, clear):
    _check_long_dot_region(M, N, ldb, offset, c_dtype, clear)


@DEVICE
@pytest.mark.parametrize("clear", [True, False])
def test_long_dot_unaligned_a_matches_torch(clear):
    _check_long_dot_region(1, 33, 1024, 0, "float32", clear, lda=1025, a_offset=1)


def _check_long_dot_region(M, N, ldb, offset, c_dtype, clear, lda=1024, a_offset=0):
    import torch

    generator = torch.Generator().manual_seed(83)
    a = torch.full((M, lda), float("nan"), dtype=torch.float16)
    a[:, a_offset : a_offset + 1024] = torch.randn(M, 1024, generator=generator).half()
    b = torch.full((N, ldb), float("nan"), dtype=torch.float16)
    b[:, offset : offset + 1024] = (torch.randn(N, 1024, generator=generator) * 0.1).half()
    b[5, offset : offset + 1024] = 0
    init = torch.randn(M, N, generator=generator).to(getattr(torch, c_dtype))
    ref = a[:, a_offset : a_offset + 1024].float() @ b[:, offset : offset + 1024].float().t()
    if not clear:
        ref += init.float()
    out = _run(_long_dot_region(M, N, ldb, offset, c_dtype, clear, lda, a_offset), a, b, init).float()
    if clear:
        assert torch.equal(out[:, 5], torch.zeros(M))
    # On older HVX, adding zero to a nonzero fp32 accumulator can round in
    # qf32. Accumulation uses the same full-matrix tolerance as other columns.
    # The existing GEMM contract: qf32 sums, then one rounding for an fp16 C.
    rounding = 2.0**-10 if c_dtype == "float16" else 1e-5
    torch.testing.assert_close(out, ref, atol=rounding * float(ref.abs().max()) + 1e-5, rtol=0)


@DEVICE
def test_sub_matrices_match_torch():
    import torch

    a = torch.randn(8, 64).half()
    b = (torch.randn(64, 80) * 0.1).half()
    ref = torch.zeros(8, 80)
    ref[2:5, 1:66] = a[1:4, 3:40].float() @ b[3:40, 5:70].float()
    torch.testing.assert_close(_run(_sub_matrices(), a, b), ref, atol=1e-4, rtol=0)


# The zero encodings come from qf32 accumulation, which clear and c_dtype
# select; a transpose changes only the operand loads, so each transpose runs
# once.
@DEVICE
@pytest.mark.parametrize(
    "clear, c_dtype, trans_a, trans_b",
    [
        ("fill", "float32", False, False),
        ("fill", "float16", False, False),
        ("first", "float32", False, False),
        ("first", "float16", False, False),
        ("first", "float16", True, False),
        ("fill", "float32", False, True),
    ],
)
def test_exact_zeros_stay_zero(clear, c_dtype, trans_a, trans_b):
    # qf32 holds zero in many encodings, and adds of two zeros step their
    # exponent up (hvx_gemm.h): rows and columns of zeros, and a block of K
    # whose products are all zero, must still give exact zeros.
    import torch

    M, N, K, BK = 6, 96, 256, 128
    a = torch.randn(M, K).half()
    a[1] = 0
    a[3, :BK] = 0
    b = (torch.randn(K, N) * 0.1).half()
    b[:, 5] = 0
    b[BK:, 40:72] = 0
    a[4, :BK] = 0
    ref = a.float() @ b.float()
    out = _run(
        _gemm(M, N, K, BK, c_dtype=c_dtype, trans_a=trans_a, trans_b=trans_b, clear=clear),
        a.t().contiguous() if trans_a else a,
        b.t().contiguous() if trans_b else b,
    ).float()
    assert torch.all(out[1] == 0) and torch.all(out[:, 5] == 0)
    assert torch.all(out[4, 40:72] == 0)
    rounding = 3 * 2.0**-10 if c_dtype == "float16" else 1e-5
    torch.testing.assert_close(out, ref, atol=rounding * float(ref.abs().max()), rtol=0)


@DEVICE
@pytest.mark.parametrize(
    "M, N, K, BN, BK, c_dtype, trans_b",
    [
        (1, 128, 2048, 32, 2048, "float32", False),  # a decode's GEMV, a panel a block
        (1, 256, 2048, 128, 1024, "float32", False),  # four panels, K in two blocks
        (2, 160, 96, 160, 96, "float32", False),  # five panels; an odd number of K tiles
        (1, 64, 7680, 64, 1920, "float32", False),  # an FFN's w2: K in slices
        (1, 128, 1024, 64, 512, "float16", False),
        (2, 96, 256, 96, 128, "float32", True),
    ],
)
def test_weight_layout_gemms_match_torch(M, N, K, BN, BK, c_dtype, trans_b):
    import torch

    a = torch.randn(M, K).half()
    b = (torch.randn(K, N) * 0.1).half()
    # Columns of zeros, as in LFM3's panels of head gates, come out exact.
    b[:, 3:32] = 0
    ref = a.float() @ b.float()
    tiles = _weight_tiles(b)
    out = _run(_weight_gemm(M, N, K, BN, BK, c_dtype, trans_b), a, tiles.view(N, K) if trans_b else tiles).float()
    assert torch.all(out[:, 3:32] == 0)
    rounding = (K // BK) * 2.0**-10 if c_dtype == "float16" else 1e-5
    torch.testing.assert_close(out, ref, atol=rounding * float(ref.abs().max()) + 1e-5, rtol=0)


@DEVICE
@pytest.mark.parametrize("N, K", [(256, 128), (128, 256)])
def test_four_row_weight_gemm_preserves_reduction_order(N, K):
    import torch

    @T.prim_func
    def kernel(A: T.Tensor((4, K), "float16"), B: T.Tensor((K, N), "float16"), Out: T.Tensor((2, 2, 4, N), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((4, K), "float16")
            b = T.alloc_shared((K, N), "float16")
            c = T.alloc_fragment((4, N), "float32")
            padded = T.alloc_fragment((4, N + 32), "float32")
            T.annotate_layout({B: make_hmx_weight_layout(B), b: make_hmx_weight_layout(b)})
            T.copy(A, a)
            T.dma_copy(B, b)
            T.dma_wait()
            T.fill(c, 3.0)
            T.fill(padded, 3.0)
            for i in T.serial(2):
                T.gemm(a, b, c, clear_accum=(i == 0))
                T.gemm(a, b, padded[:, :N], clear_accum=(i == 0))
                T.copy(c, Out[i, 0, :, :])
                T.copy(padded[:, :N], Out[i, 1, :, :])

    rng = torch.Generator().manual_seed(42)
    a = torch.randn((4, K), generator=rng).half()
    b = torch.randn((K, N), generator=rng).half()
    ref = a.float() @ b.float()
    # The padded output uses the original one-row schedule for both clear modes.
    result = _run(kernel, a, _weight_tiles(b))
    assert torch.equal(result[:, 0].view(torch.int32), result[:, 1].view(torch.int32))
    for i in range(2):
        torch.testing.assert_close(result[i, 0], (i + 1) * ref, atol=1e-4, rtol=1e-5)
