"""Hexagon async submission, completion, and VTCM allocation contracts."""

import os
import re

import pytest
import tilelang
from tilelang.hexagon import language as T
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
@pytest.mark.parametrize("size", [32736, 32768, 32769, 524288])
def test_dma_publishes_dirty_ddr_and_preserves_boundary_lines(size):
    """Exercise both sides of the 128 KiB clean threshold on real hardware.

    The DSP dirties the source and destination before DMA. The destination
    begins inside a cache line, so its guards must survive clean/invalidate.
    A DSP readback also checks that stale destination cache lines are removed.
    """
    import torch

    @T.prim_func
    def probe(
        A: T.Tensor((size + 64,), "int32"),
        Scratch: T.Tensor((size + 64,), "int32"),
        Dst: T.Tensor((size + 64,), "int32"),
        Readback: T.Tensor((size + 64,), "int32"),
        Copied: T.Tensor((size,), "int32"),
    ):
        with T.Kernel(1):
            staged = T.alloc_shared((size,), "int32", align=128)
            for j in T.Parallel(size + 64):
                Scratch[j] = A[j] ^ T.int32(0x5A5A5A5A)
                Dst[j] = T.int32(-321)
            T.dma_copy(Scratch[1 : size + 1], staged)
            T.dma_wait()
            T.dma_copy(staged, Dst[1 : size + 1])
            T.dma_wait()
            T.copy(staged, Copied)
            T.copy(Dst, Readback)

    kernel = tilelang.compile(probe, out_idx=[1, 2, 3, 4], target="hexagon")
    try:
        for seed in [1, 2, 3]:
            torch.manual_seed(seed)
            # Keep the dirty payload bit-exact across DSP and host arithmetic;
            # this test checks cache/DMA visibility, not qfloat rounding.
            src = torch.randint(-(2**31), 2**31, (size + 64,), dtype=torch.int32)
            scratch, dst, readback, copied = kernel(src)
            expected = src ^ 0x5A5A5A5A
            guarded = torch.full_like(src, -321)
            guarded[1 : size + 1] = expected[1 : size + 1]
            torch.testing.assert_close(scratch, expected, rtol=0, atol=0)
            torch.testing.assert_close(copied, expected[1 : size + 1], rtol=0, atol=0)
            torch.testing.assert_close(dst, guarded, rtol=0, atol=0)
            torch.testing.assert_close(readback, guarded, rtol=0, atol=0)
    finally:
        kernel.adapter.close()


def make_cached_load_probe():
    @T.prim_func
    def probe(A: T.Tensor((320,), "int32"), Dirty: T.Tensor((320,), "int32"), Out: T.Tensor((320,), "int32")):
        with T.Kernel(1):
            staged = T.alloc_shared((256,), "int32", align=128)
            for i in T.Parallel(256):
                Dirty[i + 32] = A[i + 32] + T.int32(17)
            T.dma_copy(Dirty[32:288], staged)
            T.dma_wait()
            T.copy(staged, Out[32:288])

    return probe


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_load_only_dma_reads_dirty_source_and_preserves_guards():
    """A D1/G1 load must publish preceding DSP writes even without DMA stores."""
    import torch
    from tilelang.hexagon.runtime.session import Session

    probe = make_cached_load_probe()
    target = determine_target("hexagon", return_object=True)
    source = lower(probe, target)
    assert "tl_hexagon_dma_compact_load_context<1, 1> tl_dma_async;" in source
    assert submit_directions(source) == [0]
    assert source.count("tl_hexagon_dma_compact_commit(tl_dma_async)") == 1
    assert source.count("tl_hexagon_dma_compact_wait(tl_dma_async, 0)") == 1
    assert "tl_parallel_for" not in source

    size = 320 * 4
    guard = bytes([0xA5]) * 128
    with Session([(probe, [])], target=target) as sess:
        allocations = [sess.buffer(size + len(guard)) for _ in range(3)]
        args = [buf.at(0, size) for buf in allocations]
        # Aligned ordinary HVX stores keep this queue eligible for load-only.
        # The cache lines before and after the payload must stay unchanged.
        for seed in (1, 2):
            src = torch.arange(320, dtype=torch.int32) * 7919 + seed
            untouched = torch.full((320,), -9876543, dtype=torch.int32)
            allocations[0].write(src.numpy().tobytes() + guard)
            for buf in allocations[1:]:
                buf.write(untouched.numpy().tobytes() + guard)
            sess.kernels[0](*args)
            returned = [buf.read() for buf in allocations]
            assert returned[0] == src.numpy().tobytes() + guard
            expected = untouched.clone()
            expected[32:288] = src[32:288] + 17
            for raw in returned[1:]:
                assert raw[size:] == guard
                actual = torch.frombuffer(bytearray(raw[:size]), dtype=torch.int32)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def lower(func, target="hexagon"):
    target = determine_target(target, return_object=True)
    with tvm.target.Target(target):
        return str(tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


def make_dma_hmx_matmul(M=256, N=512, K=2048, BM=128, BN=128):
    """An HMX matmul over output blocks of BM x BN, whose A and B rows of the
    next blocks stream in by DMA, two blocks ahead, while HMX multiplies one."""
    assert M % BM == N % BN == K % 32 == BM % 32 == BN % 32 == 0
    count = (M // BM) * (N // BN)

    @T.macro
    def submit(A, B, ar, br, tile):
        mi = tile // (N // BN)
        ni = tile % (N // BN)
        T.dma_copy(A[mi * BM : (mi + 1) * BM, 0:K], ar[tile % 2, 0:BM, 0:K])
        T.dma_copy(B[0:K, ni * BN : (ni + 1) * BN], br[tile % 2, 0:K, 0:BN])

    @T.prim_func
    def dma_hmx_matmul(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16"), C: T.Tensor((M, N), "float16")):
        with T.Kernel(1):
            ar = T.alloc_shared((2, BM, K), "float16", align=2048)
            br = T.alloc_shared((2, K, BN), "float16", align=2048)
            an = T.alloc_shared((BM, K), "float16", align=2048)
            bn = T.alloc_shared((K, BN), "float16", align=2048)
            cn = T.alloc_shared((BM, BN), "float16", align=2048)
            # Each output block contributes two queue entries: A and B.
            for tile in T.serial(min(2, count)):
                submit(A, B, ar, br, tile)
            for tile in T.serial(count):
                if tile < count - 1:
                    T.dma_wait(2)
                else:
                    T.dma_wait()
                T.copy(ar[tile % 2, 0, 0], an)
                T.copy(br[tile % 2, 0, 0], bn)
                # Packing has finished reading this slot. Refill it while HMX
                # computes from the separate native Crouton buffers.
                if tile + 2 < count:
                    submit(A, B, ar, br, tile + 2)
                T.gemm(an, bn, cn, clear_accum=True)
                T.copy(
                    cn,
                    C[(tile // (N // BN)) * BM : ((tile // (N // BN)) + 1) * BM, (tile % (N // BN)) * BN : ((tile % (N // BN)) + 1) * BN],
                )

    return dma_hmx_matmul


@pytest.mark.parametrize("arch", ["v73", "v75", "v79"])
def test_async_manual_ping_pong(arch):
    @T.prim_func
    def probe(A: T.Tensor((768,), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((2, 256), "float16")
            T.dma_copy(A[0:256], s[0, 0:256])
            T.dma_copy(A[256:512], s[1, 0:256])
            T.dma_wait(1)
            T.dma_copy(A[512:768], s[0, 0:256])
            T.dma_wait()

    source = lower(probe, {"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    # At most two copies are in flight; each is one descriptor and one group.
    assert "tl_hexagon_dma_compact_load_context<2, 2> tl_dma_async;" in source
    assert source.count("tl_hexagon_dma_compact_submit(tl_dma_async, ") == 3
    assert source.count("tl_hexagon_dma_compact_commit(tl_dma_async)") == 3
    assert "tl_hexagon_dma_compact_wait(tl_dma_async, 1)" in source
    # The program already drains the queue, so no second drain follows.
    assert source.count("tl_hexagon_dma_compact_wait(tl_dma_async, 0)") == 1
    assert source.rindex("tl_hexagon_dma_compact_wait(tl_dma_async, 0)") > source.rindex("tl_hexagon_dma_compact_submit(")
    assert "ptx_" not in source


@pytest.mark.parametrize("arch", ["v73", "v75", "v79"])
def test_async_strided_load_store(arch):
    @T.prim_func
    def probe(A: T.Tensor((32, 128), "float16"), B: T.Tensor((32, 128), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((32, 64), "float16")
            T.dma_copy(A[0:32, 32:96], s)
            T.dma_wait()
            T.dma_copy(s, B[0:32, 32:96])

    source = lower(probe, {"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    calls = [line for line in source.splitlines() if "tl_hexagon_dma_async_submit(" in line]
    assert len(calls) == 2
    # dst stride, src stride, row bytes, rows, direction: 3 loads from an
    # argument the kernel does not write, with no cache writeback first.
    assert "(uint32_t)128, (uint32_t)256, (uint32_t)128, (uint32_t)32, 3)" in calls[0]
    assert "(uint32_t)256, (uint32_t)128, (uint32_t)128, (uint32_t)32, 1)" in calls[1]
    assert "A[32]" in calls[0] and "B[32]" in calls[1]
    # The store is still in flight at the end, so the program drains it.
    assert source.count("tl_hexagon_dma_async_wait(tl_dma_async, 0)") == 2


def submit_directions(source):
    """The direction argument of each DMA submit, in order."""
    return [
        int(re.search(r", (\d)\)\) return tl_status;", line).group(1))
        for line in source.splitlines()
        if re.search(r"tl_hexagon_dma_(?:async|compact)_submit\(", line)
    ]


@pytest.mark.parametrize("arch", ["v73", "v75", "v79"])
@pytest.mark.parametrize("disabled", [False, True])
def test_submit_direction_parser_covers_both_generated_queue_policies(arch, disabled):
    probe = make_cached_load_probe()
    with tvm.transform.PassContext(config={"tl.hexagon_disable_dma_load_only": disabled}):
        source = lower(probe, {"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    helper = "async" if disabled else "compact"
    assert f"tl_hexagon_dma_{helper}_submit(" in source
    # DSP writes precede the load: both policies must retain direction 0.
    assert submit_directions(source) == [0]


def test_dma_only_buffers_skip_cache_maintenance():
    @T.prim_func
    def probe(A: T.Tensor((32, 128), "float16"), X: T.Tensor((32, 128), "float16"), B: T.Tensor((32, 128), "float16")):
        with T.Kernel(1):
            T.annotate_dma_only(X)
            s = T.alloc_shared((32, 128), "float16")
            T.dma_copy(A, s)
            T.dma_wait()
            T.dma_copy(s, X)
            T.dma_wait()
            T.dma_copy(X, s)
            T.dma_wait()
            T.dma_copy(s, B)

    # A read-only argument's load skips the writeback (3); X's load does too,
    # and its store skips both the writeback and the invalidate (4); B's store
    # keeps them (1).
    assert submit_directions(lower(probe)) == [3, 4, 3, 1]


@pytest.mark.parametrize("use", ["load", "copy"])
def test_dma_only_buffer_rejects_other_uses(use):
    @T.prim_func
    def probe(X: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            T.annotate_dma_only(X)
            s = T.alloc_shared((256,), "float16")
            T.dma_copy(X, s)
            T.dma_wait()
            if use == "load":
                for i in T.Parallel(256):
                    B[i] = X[i] + s[i]
            else:
                T.copy(s, X)

    with pytest.raises(Exception, match="`X` is read or written other than by T.dma_copy, in "):
        lower(probe)


def test_dma_only_takes_ddr_parameters():
    @T.prim_func
    def probe(A: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            T.annotate_dma_only(s)
            T.dma_copy(A, s)
            T.dma_wait()

    with pytest.raises(Exception, match="takes the kernel's DDR buffer parameters; `s` is not one"):
        lower(probe)


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_dma_only_scratch_round_trip():
    """Rows go out to a DMA-only scratch in DDR and come back, a block at a
    time with no cache maintenance either way, as a residual stream does."""
    import torch

    @T.prim_func
    def probe(A: T.Tensor((64, 256), "int32"), X: T.Tensor((64, 256), "int32"), B: T.Tensor((64, 256), "int32")):
        with T.Kernel(1):
            T.annotate_dma_only(X)
            s = T.alloc_shared((2, 8, 256), "int32")
            for r in T.serial(8):
                T.dma_copy(A[r * 8 : (r + 1) * 8, :], s[0, :, :])
                T.dma_wait()
                for i, j in T.Parallel(8, 256):
                    s[1, i, j] = s[0, i, j] * 2 + 1
                T.dma_copy(s[1, :, :], X[r * 8 : (r + 1) * 8, :])
                T.dma_wait()
            for r in T.serial(8):
                T.dma_copy(X[(7 - r) * 8 : (8 - r) * 8, :], s[0, :, :])
                T.dma_wait()
                for i, j in T.Parallel(8, 256):
                    s[1, i, j] = s[0, i, j] + 3
                T.dma_copy(s[1, :, :], B[(7 - r) * 8 : (8 - r) * 8, :])
                T.dma_wait()

    kernel = tilelang.compile(probe, out_idx=[1, 2], target="hexagon")
    try:
        for seed in [1, 2]:
            torch.manual_seed(seed)
            a = torch.randint(-(2**20), 2**20, (64, 256), dtype=torch.int32)
            x, b = kernel(a)
            torch.testing.assert_close(x, a * 2 + 1, rtol=0, atol=0)
            torch.testing.assert_close(b, a * 2 + 4, rtol=0, atol=0)
    finally:
        kernel.adapter.close()


def writebacks(source):
    """The arguments after the pointer of each cache writeback, in order."""
    return [line.split("tl_hexagon_cache_writeback(", 1)[1] for line in source.splitlines() if "tl_hexagon_cache_writeback(" in line]


def test_write_through_buffer_is_written_back_and_loaded_without_writeback():
    @T.prim_func
    def probe(A: T.Tensor((32, 128), "float16"), X: T.Tensor((32, 128), "float16"), B: T.Tensor((32, 128), "float16")):
        with T.Kernel(1):
            T.annotate_write_through(X)
            s = T.alloc_shared((32, 128), "float16")
            t = T.alloc_shared((32, 128), "float16")
            T.dma_copy(A, s)
            T.dma_wait()
            T.copy(s, X)
            T.dma_copy(X, t)
            T.dma_wait()
            T.dma_copy(t, B)

    source = lower(probe)
    # The copy's 32 rows of 256 bytes are written back, before X's load,
    # which then skips its writeback (3); B's store keeps its maintenance (1).
    (call,) = writebacks(source)
    assert "(uint32_t)256, (uint32_t)32, (uint32_t)256)" in call
    assert source.index("tl_hexagon_cache_writeback(") < source.index("X[0])), (uint32_t)8192")
    assert submit_directions(source) == [3, 3, 1]


def test_write_through_parallel_stores_are_written_back():
    @T.prim_func
    def probe(X: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            T.annotate_write_through(X)
            s = T.alloc_shared((256,), "float16")
            for i in T.Parallel(256):
                X[i] = T.float16(1)
            T.dma_copy(X, s)
            T.dma_wait()
            T.dma_copy(s, B)

    (call,) = writebacks(lower(probe))
    assert "(uint32_t)512, (uint32_t)1, (uint32_t)512)" in call


def test_write_through_crouton_writes_back_whole_tiles():
    @T.prim_func
    def probe(X: T.Tensor((128, 64), "float16"), r: T.int32):
        with T.Kernel(1):
            T.annotate_layout({X: make_hmx_weight_layout(X)})
            T.annotate_write_through(X)
            for j in T.Parallel(64):
                X[r, j] = T.float16(1)

    # One row of K = 128 by N = 64 in weight tiles: its tile along K in each of
    # the 2 tiles of N, 2 KB runs 4 tiles (8 KB) apart.
    (call,) = writebacks(lower(probe))
    assert "(uint32_t)2048, (uint32_t)2, (uint32_t)8192)" in call


def test_dma_only_and_write_through_conflict():
    @T.prim_func
    def probe(X: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            T.annotate_dma_only(X)
            T.annotate_write_through(X)
            s = T.alloc_shared((256,), "float16")
            T.dma_copy(X, s)
            T.dma_wait()

    with pytest.raises(Exception, match="declared both DMA-only and write-through"):
        lower(probe)


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_write_through_round_trip():
    """HVX stores rows into a write-through buffer in DDR, and DMA reads them
    straight back, with no writeback before the load."""
    import torch

    @T.prim_func
    def probe(A: T.Tensor((64, 256), "int32"), X: T.Tensor((64, 256), "int32"), B: T.Tensor((64, 256), "int32")):
        with T.Kernel(1):
            T.annotate_write_through(X)
            s = T.alloc_shared((8, 256), "int32")
            t = T.alloc_shared((8, 256), "int32")
            for r in T.serial(8):
                T.dma_copy(A[r * 8 : (r + 1) * 8, :], s)
                T.dma_wait()
                for i, j in T.Parallel(8, 256):
                    s[i, j] = s[i, j] * 2 + 1
                T.copy(s, X[r * 8 : (r + 1) * 8, :])
                T.dma_copy(X[r * 8 : (r + 1) * 8, :], t)
                T.dma_wait()
                for i, j in T.Parallel(8, 256):
                    t[i, j] = t[i, j] + 3
                T.dma_copy(t, B[r * 8 : (r + 1) * 8, :])
                T.dma_wait()

    kernel = tilelang.compile(probe, out_idx=[1, 2], target="hexagon")
    try:
        for seed in [1, 2, 3]:
            torch.manual_seed(seed)
            a = torch.randint(-(2**20), 2**20, (64, 256), dtype=torch.int32)
            x, b = kernel(a)
            torch.testing.assert_close(x, a * 2 + 1, rtol=0, atol=0)
            torch.testing.assert_close(b, a * 2 + 4, rtol=0, atol=0)
    finally:
        kernel.adapter.close()


@pytest.mark.parametrize("arch", ["v75", "v79"])
def test_async_hmx_dsl_schedule(arch):
    source = lower(make_dma_hmx_matmul(), {"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    # Double buffering: two output blocks of two copies each are in flight.
    assert "tl_hexagon_dma_compact_load_context<4, 4> tl_dma_async;" in source
    assert "tl_hexagon_dma_compact_wait(tl_dma_async, 2)" in source
    assert "tl_crouton_copy<true," in source
    # The block multiplies in one call, which stores HMX's tiles into cn.
    assert "tl_hexagon_hmx_gemm<false, true, false, true>(128, 128, 2048, " in source


def make_queue_probe(workers=None):
    grid = workers or 1

    @T.prim_func
    def probe(A: T.Tensor((grid * 256,), "float16"), B: T.Tensor((grid * 256,), "float16")):
        with T.Kernel(grid, num_workers=workers) as bx:
            s = T.alloc_shared((256,), "float16")
            T.dma_copy(A[bx * 256 : (bx + 1) * 256], s)
            T.dma_wait()
            T.copy(s, B[bx * 256 : (bx + 1) * 256])

    return probe


@pytest.mark.parametrize("pending", [-1, True, 1.5])
def test_reject_invalid_wait_argument(pending):
    with pytest.raises(ValueError, match="nonnegative integer"):
        T.dma_wait(pending)


def test_managed_worker_queue_is_local_and_drained():
    target = determine_target("hexagon", return_object=True)
    source = lower(make_queue_probe(workers=2), target)
    entry, program = source.split(" -> int32_t {", 1)
    assert "tl_parallel_for(2, 2, tl_vtcm_worker_arenas(512u), " in entry
    assert "tl_hexagon_dma_async_context" not in entry
    assert "tl_hexagon_dma_compact_load_context" not in entry
    # Each tile program owns its queue and its buffers in the worker's arena.
    assert "tl_hexagon_dma_compact_load_context<1, 1> tl_dma_async;" in program
    assert "half* s = (half*)tl_arena;" in program
    assert program.rindex("tl_hexagon_dma_compact_wait(tl_dma_async, 0)") > program.rindex("tl_hexagon_dma_compact_submit(")


def test_reject_crouton_from_row_major():
    @T.prim_func
    def probe(A: T.Tensor((32, 32), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((32, 32), "float16")
            T.annotate_layout({s: make_hmx_activation_layout(s)})
            T.dma_copy(A, s)
            T.dma_wait()

    with pytest.raises(Exception, match="both sides need the same Crouton layout"):
        lower(probe)


@pytest.mark.parametrize("arch", ["v73", "v75", "v79"])
def test_crouton_tiles_move_as_runs(arch):
    @T.prim_func
    def probe(W: T.Tensor((2, 256, 128), "float16"), X: T.Tensor((64, 96), "float16")):
        with T.Kernel(1):
            w = T.alloc_shared((2, 128, 64), "float16")
            x = T.alloc_shared((64, 96), "float16")
            T.annotate_layout(
                {
                    W: make_hmx_weight_layout(W),
                    w: make_hmx_weight_layout(w),
                    X: make_hmx_activation_layout(X),
                    x: make_hmx_activation_layout(x),
                }
            )
            # Weights: tiles run along K. Two panels of four K tiles each, 8 KB
            # runs, 16 KB apart in W and 8 KB in w.
            T.dma_copy(W[1, 64:192, 32:96], w[1, :, :])
            # A whole panel's tiles follow each other on both sides: one run.
            T.dma_copy(W[0, 0:128, 64:96], w[0, :, 0:32])
            # Activations: tiles run along the rows' K, two rows of three tiles.
            T.dma_copy(X, x)
            T.dma_wait()

    source = lower(probe, {"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    calls = [line for line in source.splitlines() if re.search(r"tl_hexagon_dma_(?:async|compact)_submit\(", line)]
    assert len(calls) == 3
    # dst stride, src stride, run bytes, runs, direction. W[1, 64, 32] is
    # tile (1, 2) of layer 1: 32768 + 10 * 1024 elements in.
    assert "(&(W[43008]))" in calls[0] and "((half*)w)[8192]" in calls[0]
    assert "(uint32_t)8192, (uint32_t)16384, (uint32_t)8192, (uint32_t)2, 3)" in calls[0]
    assert re.search(r"tl_hexagon_dma_(?:async|compact_load)_context<3, 3>", source)
    assert "(uint32_t)8192, (uint32_t)8192, (uint32_t)8192, (uint32_t)1, 3)" in calls[-2]
    assert "W[16384]" in calls[-2]
    assert "(uint32_t)12288, (uint32_t)12288, (uint32_t)12288, (uint32_t)1, 3)" in calls[-1]


# An HMX weight of this many rows has its panels 8193 tiles, more than the
# 24-bit descriptor stride (16 MiB), apart.
FAR_ROWS = 262176


def _far_block(cols: int, r0: int):
    @T.prim_func
    def probe(W: T.Tensor((FAR_ROWS, cols), "float16"), O: T.Tensor((128, cols), "float16")):
        with T.Kernel(1):
            w = T.alloc_shared((128, cols), "float16")
            T.annotate_layout({W: make_hmx_weight_layout(W), w: make_hmx_weight_layout(w), O: make_hmx_weight_layout(O)})
            T.dma_copy(W[r0 : r0 + 128, :], w)
            T.dma_wait()
            T.dma_copy(w, O)
            T.dma_wait()

    return probe


def test_crouton_runs_far_apart_go_a_descriptor_each():
    calls = [line for line in lower(_far_block(128, 0)).splitlines() if "tl_hexagon_dma_async_submit(" in line]
    # The load: a 4-tile run of each of the 4 panels, a descriptor each; the
    # store: VTCM's panels follow each other, one run.
    assert len(calls) == 5
    for p in range(4):
        assert f"(&(W[{p * 8193 * 1024}]))" in calls[p]
        assert "(uint32_t)8192, (uint32_t)8192, (uint32_t)8192, (uint32_t)1, 3)" in calls[p]


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_crouton_runs_far_apart_move_on_the_device():
    import torch

    r0 = 128000  # tile 4000 of each panel
    kernel = tilelang.compile(_far_block(64, r0), out_idx=[1], target="hexagon")
    try:
        torch.manual_seed(0)
        w = torch.randn(FAR_ROWS, 64).half()
        o = kernel(w).flatten()
        # The block's tiles, panel by panel: 4 of the 8193 in each of W's, all
        # 4 of O's.
        w = w.flatten()
        for p in range(2):
            for i in range(4):
                got = o[(p * 4 + i) * 1024 : (p * 4 + i + 1) * 1024]
                at = (p * 8193 + r0 // 32 + i) * 1024
                torch.testing.assert_close(got, w[at : at + 1024], rtol=0, atol=0)
    finally:
        kernel.adapter.close()


def test_reject_out_of_bounds():
    @T.prim_func
    def probe(A: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            T.dma_copy(A[128:384], s)
            T.dma_wait()

    with pytest.raises(Exception, match="in-bounds"):
        lower(probe)


@pytest.mark.parametrize("clamped", [True, False])
def test_rows_read_from_a_table_are_in_bounds_once_clamped(clamped):
    # A row the kernel reads from memory has no known value, but clamped to
    # the tensor's rows, it is provably in them.
    @T.prim_func
    def probe(A: T.Tensor((4, 256), "float16"), rows: T.Tensor((2,), "int32"), B: T.Tensor((2, 256), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            for j in T.serial(2):
                r = T.max(T.min(rows[j], 3), 0) if clamped else rows[j]
                T.dma_copy(A[r, 0:256], s)
                T.dma_wait()
                T.copy(s, B[j, 0:256])

    if clamped:
        assert "tl_hexagon_dma_compact_submit" in lower(probe)
    else:
        with pytest.raises(Exception, match="in-bounds"):
            lower(probe)


def test_reject_software_pipeline():
    @T.prim_func
    def probe(A: T.Tensor((4, 256), "float16"), B: T.Tensor((4, 256), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            for i in T.Pipelined(4, num_stages=2):
                T.dma_copy(A[i, 0:256], s)
                T.dma_wait()
                T.copy(s, B[i, 0:256])

    with pytest.raises(Exception, match="manual schedule"):
        lower(probe)


def test_async_store_source_is_not_recycled_before_wait():
    @T.prim_func
    def probe(A: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16"), C: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            t = T.alloc_shared((256,), "float16")
            T.copy(A, s)
            T.dma_copy(s, B)
            T.fill(t, 2)
            T.copy(t, C)
            T.dma_wait()

    source = lower(probe)
    offsets = re.findall(r"void\* [st] = .*buf_dyn_shmem \+ (\d+)", source)
    assert len(offsets) == 2, source
    assert offsets[0] != offsets[1], source


def test_normal_copy_does_not_create_dma_queue():
    @T.prim_func
    def probe(A: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            T.copy(A, s)
            T.copy(s, B)

    assert "tl_dma_async" not in lower(probe)


def test_dsp_build_avoids_exception_runtime():
    from tilelang.hexagon.runtime import fastrpc

    # Scope-based cleanup (DMA queues, worker HMX scopes) must not import the
    # C++ unwinder, which the DSP does not have.
    assert "-fno-exceptions" in fastrpc.gen_cmake("test", "/templates", agent=True)
    # The SDK's -Werror sits in the per-config flags, after CMAKE_CXX_FLAGS;
    # only a target option overrides it for generated code.
    assert "target_compile_options(test_skel PRIVATE -Wno-error)" in fastrpc.gen_cmake("test", "/templates", agent=True)


def make_hmx_probe():
    @T.prim_func
    def dma_hmx_workers(
        A: T.Tensor((13 * 32, 64), "float16"),
        B: T.Tensor((64, 32), "float16"),
        Fail: T.Tensor((1,), "int32"),
        C: T.Tensor((13 * 32, 32), "float16"),
    ):
        with T.Kernel(13, num_workers=6) as group:
            ar = T.alloc_shared((32, 64), "float16")
            br = T.alloc_shared((64, 32), "float16")
            an = T.alloc_shared((32, 64), "float16")
            bn = T.alloc_shared((64, 32), "float16")
            cn = T.alloc_shared((32, 32), "float16")
            T.dma_copy(A[group * 32 : (group + 1) * 32, :], ar)
            T.dma_copy(B, br)
            T.dma_wait()
            T.copy(ar, an)
            T.copy(br, bn)
            if Fail[0] != 0:
                # Deliberate FIFO overflow in an HMX program. The two accepted
                # transfers must finish, and the thread's HMX enable must be
                # dropped.
                T.dma_copy(A[group * 32 : (group + 1) * 32, :], ar)
                T.dma_copy(B, br)
                T.dma_copy(B, br)
            T.gemm(an, bn, cn, clear_accum=True)
            T.copy(cn, C[group * 32 : (group + 1) * 32, :])

    return dma_hmx_workers


def test_worker_hmx_programs_use_the_hmx_worker_scope():
    source = lower(make_hmx_probe())
    # The worker scope holds the thread's HMX enable for all of its programs
    # and drops it on any return, including a DMA error's.
    assert "tl_parallel_for<tl_hmx_worker_scope>(13, 6, " in source


def test_async_scalar_access_is_not_silently_synchronous():
    @T.prim_func
    def probe(A: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            T.dma_copy(A[0], s[0])
            T.dma_wait()
            T.copy(s[0], B[0])

    source = lower(probe)
    (call,) = [line for line in source.splitlines() if "tl_hexagon_dma_compact_submit(" in line]
    assert "(uint32_t)2, (uint32_t)2, (uint32_t)2, (uint32_t)1, 3)" in call


@pytest.mark.parametrize("arch", ["v73", "v75", "v79"])
def test_dense_multiplane_dma_offsets(arch):
    @T.prim_func
    def probe(A: T.StridedTensor((2, 4, 8, 128), (5000, 1024, 128, 1), "float16"), B: T.Tensor((4, 8, 128), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((4, 8, 128), "float16")
            T.dma_copy(A[1, 1:3, :, :], s[2:4, :, :])
            T.dma_wait()
            T.dma_copy(s[2:4, :, :], B[1:3, :, :])
            T.dma_wait()

    source = lower(probe, {"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    calls = [line for line in source.splitlines() if "_submit(tl_dma_async," in line]
    assert len(calls) == 2
    assert "A[6024]" in calls[0] and "s[2048]" in calls[0]
    assert "B[1024]" in calls[1] and "s[2048]" in calls[1]
    assert all("(uint32_t)4096, (uint32_t)4096, (uint32_t)4096, (uint32_t)1," in call for call in calls)


@pytest.mark.parametrize("arch", ["v73", "v75", "v79"])
@pytest.mark.parametrize("rows,cols,uses_dma", [(8, 128, True), (8, 64, True), (8, 32, False), (9, 128, False)])
def test_multiplane_pipeline_selection(arch, rows, cols, uses_dma):
    @T.prim_func
    def probe(A: T.Tensor((8, 2, rows, cols), "float16"), B: T.Tensor((8, 2, 8, cols), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((2, 8, cols), "float16")
            for k in T.Pipelined(8, num_stages=2):
                T.copy(A[k, :, 0:8, :], s)
                T.copy(s, B[k, :, :, :])

    source = lower(probe, {"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    calls = [line for line in source.splitlines() if "_submit(tl_dma_async," in line]
    if uses_dma:
        size = 2 * 8 * cols * 2
        assert len(calls) == 2
        assert all(f"(uint32_t){size}, (uint32_t){size}, (uint32_t){size}, (uint32_t)1," in call for call in calls)
    else:
        assert not calls


def test_explicit_multiplane_dma_accepts_small_dense_region():
    @T.prim_func
    def probe(A: T.Tensor((2, 2, 2), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((2, 2, 2), "float16")
            T.dma_copy(A, s)
            T.dma_wait()

    (call,) = [line for line in lower(probe).splitlines() if "_submit(tl_dma_async," in line]
    assert "(uint32_t)16, (uint32_t)16, (uint32_t)16, (uint32_t)1," in call


@pytest.mark.parametrize("gap", ["src", "dst"])
def test_multiplane_dma_rejects_explicit_plane_stride(gap):
    src_strides = (1152, 128, 1) if gap == "src" else (1024, 128, 1)
    dst_strides = (1152, 128, 1) if gap == "dst" else (1024, 128, 1)

    @T.prim_func
    def probe(A: T.StridedTensor((2, 8, 128), src_strides, "float16")):
        with T.Kernel(1):
            s = T.sblock_alloc_buffer((2, 8, 128), "float16", strides=dst_strides, scope="shared.dyn")
            T.dma_copy(A, s)
            T.dma_wait()

    with pytest.raises(Exception, match="contiguous multi-plane regions"):
        lower(probe)


def test_multiplane_dma_rejects_different_shapes_with_equal_element_counts():
    @T.prim_func
    def probe(A: T.Tensor((2, 8, 128), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((4, 4, 128), "float16")
            T.dma_copy(A[:, :, :], s[:, :, :])
            T.dma_wait()

    with pytest.raises(Exception, match="matching region shapes"):
        lower(probe)


def test_reject_unsupported_dtype():
    @T.prim_func
    def probe(A: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            T.dma_copy(A, s)
            T.dma_wait()

    with pytest.raises(Exception, match="Hexagon T.dma_copy"):
        lower(probe)


def test_async_copy_is_separate_from_dma_copy():
    @T.prim_func
    def probe(A: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            s = T.alloc_shared((256,), "float16")
            T.async_copy(A, s)

    assert "T.async_copy(" in probe.script()
    with pytest.raises(Exception, match="requires T.dma_copy instead of T.async_copy"):
        lower(probe)


def test_dma_copy_rejects_cpu_target():
    target = determine_target("llvm", return_object=True)
    with tvm.target.Target(target), pytest.raises(Exception, match="T.dma_copy is supported only on Hexagon"):
        tilelang.lower(make_queue_probe(), target=target, enable_host_codegen=False, enable_device_compile=False)
