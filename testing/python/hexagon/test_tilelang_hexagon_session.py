"""Device sessions: several kernels sharing resident buffers in one FastRPC session."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from threading import Barrier
import time
from types import SimpleNamespace

import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import fastrpc, session
from tilelang.hexagon.runtime.config import domain_id, hlos
from session_test_utils import HEAVY, N, build_offline, dma_step, stamp

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
MULTI_PROCESS = pytest.mark.skipif(
    hlos() == "android" and domain_id() != 3,
    reason="multiple DSP processes on Android require the default cDSP domain",
)


@T.prim_func
def fill(value: T.Tensor((1,), "float32"), out: T.Tensor((N,), "float32")):
    with T.Kernel(1):
        for i in T.Parallel(N):
            out[i] = value[0]


@T.prim_func
def add(a: T.Tensor((N,), "float32"), b: T.Tensor((N,), "float32"), out: T.Tensor((N,), "float32")):
    with T.Kernel(1):
        for i in T.Parallel(N):
            out[i] = a[i] + b[i]


@T.prim_func
def deep(a: T.Tensor((N,), "float32"), out: T.Tensor((N,), "float32")):
    """out = 2 a[i] + 2 a[i], through 32 KB of stack: more than the FastRPC
    thread, which runs the kernel, had by default."""
    with T.Kernel(1):
        local = T.alloc_local((2 * N,), "float32")
        for i in T.serial(2 * N):
            local[i] = a[i % N] * T.float32(2)
        for i in T.serial(N):
            out[i] = local[i] + local[i + N]


@T.prim_func
def hmx_gemm(A: T.Tensor((64, 64), "float16"), B: T.Tensor((64, 32), "float16"), C: T.Tensor((64, 32), "float32")):
    with T.Kernel(1):
        a = T.alloc_shared((64, 64), "float16")
        b = T.alloc_shared((64, 32), "float16")
        c = T.alloc_shared((64, 32), "float32")
        T.copy(A, a)
        T.copy(B, b)
        T.gemm(a, b, c, clear_accum=True)
        T.copy(c, C)


def _exp(fast: bool):
    @T.prim_func
    def kernel(a: T.Tensor((N,), "float32"), out: T.Tensor((N,), "float32")):
        if fast:
            T.annotate_pass_configs({"tl.enable_fast_math": True})
        with T.Kernel(1):
            for i in T.Parallel(N):
                out[i] = T.exp(a[i])

    return kernel


def _strided_copy(src_strides, dst_strides):
    @T.prim_func
    def copy(x: T.StridedTensor((3, 2), src_strides, "float32"), y: T.StridedTensor((3, 2), dst_strides, "float32")):
        with T.Kernel(1):
            for i, j in T.grid(3, 2):
                y[i, j] = x[i, j]

    return copy


def test_dense_transfer_layout_after_parameter_serialization():
    from tilelang.engine.param import KernelParam, dump_kernel_params, load_kernel_params
    from tilelang.hexagon.runtime.tensor import pack_buffer, unpack_buffer

    ((_, _, params, _),) = session.lower_kernels([(_strided_copy((1, 3), (2, 1)), [1])])
    transposed, contiguous, legacy = load_kernel_params(dump_kernel_params([*params, KernelParam("float32", [3, 2])]))
    plans = fastrpc._plan([transposed, contiguous, legacy], [])
    backing = torch.arange(12, dtype=torch.float32).reshape(2, 6)[:, 1::2]
    logical = backing.T
    for data in (logical, logical.contiguous(), logical.numpy()):
        raw = pack_buffer(data, transposed, plans[0], "copy")
        assert raw == backing.contiguous().numpy().tobytes()
        restored = unpack_buffer(raw, transposed)
        assert restored.stride() == (1, 3)
        torch.testing.assert_close(restored, logical)
    assert plans[1].storage_axes == plans[2].storage_axes == ()
    for strides, elements in [([1, 1], 4), ([4, 1], 10)]:
        param = KernelParam("float32", [3, 2], strides)
        (plan,) = fastrpc._plan([param], [])
        assert plan.nbytes == elements * 4  # resident buffer bounds include any holes
        assert pack_buffer(bytes(plan.nbytes), param, plan, "copy") == bytes(plan.nbytes)
        with pytest.raises(ValueError, match=f"kernel takes {plan.nbytes}"):
            pack_buffer(bytes(plan.nbytes - 1), param, plan, "copy")
        with pytest.raises(NotImplementedError, match="non-dense"):
            pack_buffer(logical, param, plan, "copy")

    empty = KernelParam("float32", [2, 0, 3], [3, 3, 1])
    assert fastrpc._plan([empty], [0])[0].nbytes == 0
    assert unpack_buffer(b"", empty).shape == (2, 0, 3)


@T.prim_func
def rank_zero(x: T.Tensor((6,), "float32"), bias: T.Tensor((), "float32"), scale: T.float32, out: T.Tensor((), "float32")):
    with T.Kernel(1):
        out[()] = (x[0] + x[5]) * scale + bias[()]


def test_rank_zero_buffer_abi_survives_parameter_serialization(monkeypatch):
    from tilelang import tvm
    from tilelang.autotuner.tuner import _can_reuse_inputs
    from tilelang.engine.param import dump_kernel_params, load_kernel_params
    from tilelang.profiler import Profiler, TensorSupplyType

    ((_, _, params, _),) = session.lower_kernels([(rank_zero, [3])])
    old_records = [{"dtype": str(p.dtype), "shape": p.shape} for p in params]
    old_text = tvm.ir.save_json(tvm.runtime.convert(old_records))
    assert load_kernel_params(old_text)[1].is_scalar()  # Historical shape-only convention.
    cached = dump_kernel_params(params, func=rank_zero)
    assert [i for i, record in enumerate(tvm.ir.load_json(cached)) if "is_buffer" in record] == [1, 3]
    for restored in (
        params,
        load_kernel_params(dump_kernel_params(params)),
        load_kernel_params(cached),
        load_kernel_params(cached, func=rank_zero),
        load_kernel_params(old_text, func=rank_zero),
    ):
        plans = fastrpc._plan(restored, [3])
        assert [(p.is_scalar, p.nbytes, p.is_output) for p in plans] == [
            (False, 24, False),
            (False, 4, False),
            (True, 0, False),
            (False, 4, True),
        ]
        idl = fastrpc.gen_idl("rank_zero", plans)
        assert "in sequence<uint8> p1" in idl and "in int32 s2" in idl and "rout sequence<uint8> p3" in idl

    _, bias, scalar, out = restored
    assert not _can_reuse_inputs([bias], [scalar], [0.5])
    assert not _can_reuse_inputs([scalar], [bias], [torch.tensor(0.5)])
    monkeypatch.setattr("tilelang.utils.device.get_current_device", lambda: torch.device("cpu"))
    for supply in TensorSupplyType:
        profiler = Profiler([bias, out], [1], supply)
        inputs = profiler._get_inputs(with_output=True, dynamic_symbolic_constraints={"n": 6})
        assert all(x.shape == () and x.dtype == torch.float32 for x in inputs)
    with pytest.raises(ValueError, match="by-value scalar"):
        profiler.supply(scalar)


@DEVICE
def test_rank_zero_buffers_reach_jit_and_resident_calls():
    import tilelang

    x = torch.arange(6, dtype=torch.float32)
    bias = torch.tensor(0.375)
    scale = -2.5
    expected = (x[0] + x[5]) * scale + bias
    kernel = tilelang.compile(rank_zero, target="hexagon", out_idx=3)
    try:
        torch.testing.assert_close(kernel(x, bias, scale), expected)
        supplied = torch.zeros(())
        assert kernel(x, bias, scale, supplied) is None
        torch.testing.assert_close(supplied, expected)
    finally:
        kernel.adapter.close()

    with session.Session([(rank_zero, [3])]) as s:
        (kernel,) = s.kernels
        src, offset, dst = s.buffer(24), s.buffer(4), s.buffer(4)
        src.write(x)
        offset.write(bias)
        kernel(src, offset, scale, dst)
        assert dst.read() == expected.numpy().tobytes()


@DEVICE
@pytest.mark.parametrize(("src_strides", "dst_strides"), [((1, 3), (2, 1)), ((2, 1), (1, 3))])
def test_jit_copies_dense_strided_tensors(src_strides, dst_strides):
    import tilelang
    from tilelang.hexagon.runtime.adapter import HexagonKernelAdapter

    x = torch.arange(6, dtype=torch.float32).reshape(2, 3).T
    try:
        kernel = tilelang.compile(_strided_copy(src_strides, dst_strides), target="hexagon", out_idx=1)
        y = kernel(x)
        assert y.stride() == dst_strides
        torch.testing.assert_close(y, x)
    finally:
        HexagonKernelAdapter.close_all()


def test_inline_inputs_check_dtype_before_packing():
    import numpy as np
    from tilelang.engine.param import KernelParam
    from tilelang.hexagon.runtime.tensor import pack_buffer

    param = KernelParam("float16", [4])
    (plan,) = fastrpc._plan([param], [])
    x = torch.arange(4, dtype=torch.float16)
    raw = x.numpy().tobytes()
    for value in (x, x.numpy(), raw, bytearray(raw), memoryview(raw)):
        assert pack_buffer(value, param, plan, "add_one") == raw
    for value in (x.bfloat16(), x.short(), x.numpy().astype("int16"), x.numpy().astype(">f2")):
        with pytest.raises(ValueError, match=f"argument 0 of add_one expects dtype .*float16, got {value.dtype}"):
            pack_buffer(value, param, plan, "add_one")

    for dtype in ("int4", "uint4"):
        packed = KernelParam(dtype, [8])
        (plan,) = fastrpc._plan([packed], [])
        data = np.array([0x01, 0x23, 0x45, 0x67], dtype=np.uint8)
        assert pack_buffer(torch.from_numpy(data), packed, plan, "gemm") == data.tobytes()


@DEVICE
def test_jit_rejects_mismatched_input_dtypes():
    import tilelang

    @T.prim_func
    def add_one(x: T.Tensor((64,), "float16"), y: T.Tensor((64,), "float16")):
        with T.Kernel(1):
            for i in T.Parallel(64):
                y[i] = x[i] + T.float16(1)

    kernel = tilelang.compile(add_one, target="hexagon", out_idx=1)
    try:
        x = torch.arange(64, dtype=torch.float16)
        for value in (x.bfloat16(), x.short().numpy()):
            with pytest.raises(ValueError, match=f"expects dtype .*float16, got {value.dtype}"):
                kernel(value)
        torch.testing.assert_close(kernel(x), x + 1, rtol=0, atol=0)
    finally:
        kernel.adapter.close()


def test_writable_arguments_reject_overlap_and_invalid_destinations_before_dispatch():
    from tilelang.engine.param import KernelParam

    kernel = session.SessionKernel(session.Session.__new__(session.Session), 0, "update", [KernelParam("float32", [4])] * 2, [])
    kernel.session.processes, kernel._writable = 1, (1,)
    x = torch.arange(8, dtype=torch.float32)
    for a, dest, message in [
        (x[:4], x[2:6], "overlap"),
        (x[2:6].numpy(), x[:4], "overlap"),
        (x[:4], x[4:5].expand(4), "non-overlapping"),
        (x[:4], torch.zeros(4, dtype=torch.int32), "expects dtype torch.float32, got torch.int32"),
        (x[:4], torch.zeros((2, 2)), "incompatible shape"),
        (x[:4], bytearray(16), "PyTorch tensor"),
    ]:
        with pytest.raises((ValueError, TypeError), match=message):
            kernel(a, dest)


@DEVICE
def test_jit_writes_state_and_keeps_allocated_output_order():
    import tilelang

    @T.prim_func
    def update(x: T.Tensor((4, 3), "float32"), state: T.StridedTensor((4, 3), (1, 4), "float32"), out: T.Tensor((4, 3), "float32")):
        with T.Kernel(1):
            for i, j in T.grid(4, 3):
                state[i, j] = state[i, j] + x[i, j]
                out[i, j] = 2 * state[i, j]

    kernel = tilelang.compile(update, out_idx=[2, 1], target="hexagon")
    try:
        x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        backing = torch.full((4, 6), 3.0)
        state = backing[:, ::2]
        x_version = x._version
        out = kernel(x, state, None)
        torch.testing.assert_close(state, x + 3)
        torch.testing.assert_close(out, 2 * state)
        out.fill_(-1)
        assert kernel(x, state, out) is None
        torch.testing.assert_close(state, 2 * x + 3)
        torch.testing.assert_close(out, 2 * state)
        assert (backing[:, 1::2] == 3).all() and x._version == x_version
    finally:
        kernel.adapter.close()


@DEVICE
def test_jit_and_source_only_calls_preserve_output_and_resource_contracts():
    import tilelang
    from tilelang.hexagon.runtime.adapter import HexagonKernelAdapter

    x = torch.arange(N, dtype=torch.float32)
    y, supplied = torch.ones_like(x), torch.zeros_like(x)
    versions = x._version, y._version
    kernel = tilelang.compile(add.with_attr("global_symbol", "add_into_supplied"), target="hexagon", out_idx=2)
    adapter = kernel.adapter
    params, name, source = adapter.params, adapter.kernel_name, adapter.kernel_source
    plans = fastrpc._plan(params, [])
    free_dispatch = "return tl_hexagon_run_kernel<false, false>"
    try:
        assert free_dispatch in session.gen_dsp("jit", [(name, source, plans)])
        assert kernel(x, y, supplied) is None
        torch.testing.assert_close(supplied, x + y)
        assert (x._version, y._version) == versions
    finally:
        adapter.close()

    raw = HexagonKernelAdapter(params, [2], adapter.target, str(source))
    try:
        assert free_dispatch not in session.gen_dsp("raw", [(name, raw.kernel_source, plans)])
        torch.testing.assert_close(raw(x, y), x + y)
    finally:
        raw.close()


@DEVICE
def test_eager_and_lazy_jit_write_supplied_state():
    import tilelang
    from tilelang.hexagon.runtime.adapter import HexagonKernelAdapter

    @tilelang.jit(target="hexagon")
    def eager(x, state):
        x: T.Tensor[[32], T.float32]
        state: T.Tensor[[32], T.float32]
        with T.Kernel(1):
            for i in T.Parallel(32):
                state[i] = x[i] + state[i]

    @T.prim_func
    def lazy(x: T.Tensor((32,), "float32"), state: T.Tensor((32,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(32):
                state[i] = x[i] + state[i]

    x, state = torch.arange(32, dtype=torch.float32), torch.full((32,), 3.0)
    try:
        assert eager(x, state) is None
        torch.testing.assert_close(state, x + 3)
        HexagonKernelAdapter.close_all()
        kernel = tilelang.compile(lazy, target="hexagon")
        assert kernel(x, state) is None
        torch.testing.assert_close(state, 2 * x + 3)
    finally:
        HexagonKernelAdapter.close_all()


@DEVICE
def test_session_passes_boolean_mask_between_kernels():
    @T.prim_func
    def positive(x: T.Tensor((17,), "int32"), mask: T.Tensor((17,), "bool")):
        with T.Kernel(1):
            for i in T.serial(17):
                mask[i] = x[i] > 0

    @T.prim_func
    def select_sign(mask: T.Tensor((17,), "bool"), sign: T.Tensor((17,), "int32")):
        with T.Kernel(1):
            for i in T.serial(17):
                sign[i] = T.if_then_else(mask[i], 1, -1)

    x = torch.arange(-8, 9, dtype=torch.int32)
    with session.Session([(positive, [1]), (select_sign, [1])]) as s:
        mask = s.kernels[0](x)
        torch.testing.assert_close(mask, x > 0)
        torch.testing.assert_close(s.kernels[1](mask), torch.where(x > 0, 1, -1).to(torch.int32))


@DEVICE
def test_jit_writes_dma_only_destination():
    import tilelang

    kernel = tilelang.compile(dma_step, target="hexagon")
    try:
        x, out = torch.arange(N, dtype=torch.float32), torch.full((N,), -1.0)
        assert kernel(x, out) is None
        torch.testing.assert_close(out, x + 1)
    finally:
        kernel.adapter.close()


@DEVICE
def test_jit_writes_through_derived_external_pointer():
    import tilelang

    @T.prim_func
    def store(x: T.Tensor((8,), "int32"), y: T.Tensor((8,), "int32"), choose: T.int32, index: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            T.import_source("static inline void store_i32(void *p) { *(int32_t*)p = 31; }")
            address = T.handle_add_byte_offset(T.if_then_else(choose > 0, x.data, y.data), index[0] * 4)
            T.evaluate(T.call_extern("void", "store_i32", address))

    kernel = tilelang.compile(store, target="hexagon")
    try:
        x, y = torch.zeros(8, dtype=torch.int32), torch.zeros(8, dtype=torch.int32)
        index = torch.tensor([2], dtype=torch.int32)
        version = index._version
        kernel(x, y, 1, index)
        index[0] = 5
        kernel(x, y, 0, index)
        assert x.tolist() == [0, 0, 31, 0, 0, 0, 0, 0]
        assert y.tolist() == [0, 0, 0, 0, 0, 31, 0, 0]
        assert index._version == version + 1
    finally:
        kernel.adapter.close()


@DEVICE
def test_by_value_float32_reaches_jit_and_resident_calls():
    import tilelang

    @T.prim_func
    def scale(x: T.Tensor((32,), "float32"), y: T.Tensor((32,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            for i in T.Parallel(32):
                y[i] = x[i] * alpha

    x = torch.arange(1, 33, dtype=torch.float32)
    coefficients = (0.375, -0.5, 0.0, -0.0)
    jit = tilelang.compile(scale, target="hexagon", out_idx=1)
    try:
        for alpha in coefficients:
            assert torch.equal(jit(x, alpha).view(torch.int32), (x * alpha).view(torch.int32))
    finally:
        jit.adapter.close()

    with session.Session([(scale, [1])]) as s:
        (kernel,) = s.kernels
        src, dst = s.buffer(128), s.buffer(128)
        src.write(x)
        for alpha in coefficients:
            expected = (x * alpha).numpy().tobytes()
            args = (src, dst, alpha)
            poison = bytes([0xA5]) * 128
            dst.write(poison)
            kernel(*args)
            assert dst.read() == expected
            dst.write(poison)
            s.pipeline([(kernel, 0, args)], 2)
            assert dst.read() == expected
            dst.write(poison)
            s.run_sequence([session.Run(kernel, args)])
            assert dst.read() == expected
        with pytest.raises(ValueError, match="integer scalar"):
            s.pipeline([(kernel, 0, (src, dst, s.STEP))], 1)


@DEVICE
def test_uint32_tensor_and_scalar_arguments_keep_all_bits():
    import tilelang

    @T.prim_func
    def add_word(x: T.Tensor((4,), "uint32"), y: T.Tensor((4,), "uint32"), seed: T.uint32):
        with T.Kernel(1):
            for i in T.serial(4):
                y[i] = x[i] + seed

    words = [0, 1, 0x80000000, 0xFFFFFFFF]
    x = torch.tensor(words, dtype=torch.uint32)
    jit = tilelang.compile(add_word, target="hexagon", out_idx=1)
    try:
        for value in (7, 0x80000000, 0xFFFFFFFF):
            actual = jit(x, value)
            assert actual.dtype == torch.uint32
            assert actual.tolist() == [(word + value) & 0xFFFFFFFF for word in words]
    finally:
        jit.adapter.close()

    with session.Session([(add_word, [1])]) as s:
        (kernel,) = s.kernels
        src, dst = s.buffer(16), s.buffer(16)
        src.write(x)
        s.pipeline([(kernel, 0, (src, dst, 0xFFFFFFFF))], 1)
        assert struct.unpack("<4I", dst.read()) == (0xFFFFFFFF, 0, 0x7FFFFFFF, 0xFFFFFFFE)
        s.run_sequence([session.Run(kernel, (src, dst, 0x80000000))])
        assert struct.unpack("<4I", dst.read()) == (0x80000000, 0x80000001, 0, 0x7FFFFFFF)
        for first in (0x7FFFFFFF, 0x80000000):
            s.pipeline([(kernel, 0, (src, dst, s.STEP + first))], 2)
            assert struct.unpack("<4I", dst.read()) == tuple((word + first + 1) & 0xFFFFFFFF for word in words)


@pytest.fixture
def offline_jit(monkeypatch):
    """Capture the adapter's Session inputs without SDK setup or device discovery."""
    from tilelang.hexagon.runtime.env import HexagonSDK

    seen = []
    fake = SimpleNamespace(kernels=[lambda *args: None], close=lambda: None)
    # The JIT cache resolves its deployment identity before opening a Session.
    monkeypatch.setenv("TILELANG_HEXAGON_DEVICE", "offline-jit")
    monkeypatch.setattr(HexagonSDK, "validate", lambda self: self)
    monkeypatch.setattr(session.Session, "of_lowered", classmethod(lambda cls, lowered, **kw: seen.extend(lowered) or fake))
    return seen


def test_imported_helper_preceding_the_kernel_entry(offline_jit):
    import tilelang
    from tilelang import tvm
    from tilelang.hexagon.runtime.adapter import HexagonKernelAdapter

    @T.prim_func
    def add_one(x: T.Tensor((1,), "int32"), y: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            T.import_source("int increment(int x) { return x + 1; }\n")
            y[0] = T.call_extern("int32", "increment", x[0])

    (lowered,) = session.lower_kernels([(add_one, [1])])
    name, source, _, _ = lowered
    assert name == "add_one_kernel"
    assert source.index("int increment(") < source.index(f"int32_t {name}(")

    tilelang.compile(add_one, target="hexagon", out_idx=[1])
    assert offline_jit[0][:2] == lowered[:2]
    assert "tl_hexagon_run_kernel<false, false>" not in session.gen_dsp("jit", [(offline_jit[0][0], offline_jit[0][1], [])])
    # The exported C symbol and the IRModule's lookup key can differ.
    func = add_one.with_attr("global_symbol", name).with_attr("tl.readonly_param_indices", [0])
    mod = tvm.IRModule({"internal": func})
    adapter = HexagonKernelAdapter(lowered[2], [1], None, source, device_mod=mod)
    assert adapter.kernel_name == name and adapter._run._writable == (1,)


def test_session_kernels_lower_under_their_own_pass_configs():
    (_, fast, _, _), (_, accurate, _, _) = session.lower_kernels([(_exp(True), [1]), (_exp(False), [1])])
    assert "tl_hvx_exp_fast(" in fast
    assert "tl_hvx_exp(" in accurate and "tl_hvx_exp_fast(" not in accurate


def test_session_kernels_lower_once(tmp_path, monkeypatch):
    import tilelang
    from tilelang.env import env

    monkeypatch.setenv("TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TILELANG_DISABLE_CACHE", raising=False)
    calls = []
    lower = tilelang.lower
    monkeypatch.setattr(tilelang, "lower", lambda *a, **k: calls.append(1) or lower(*a, **k))
    enabled = env.is_cache_enabled()
    env.enable_cache()
    try:
        (first,) = session.lower_kernels([(_exp(False), [1])])
        (again,) = session.lower_kernels([(_exp(False), [1])])
        assert len(calls) == 1 and again[:2] == first[:2] and [p.dtype for p in again[2]] == [p.dtype for p in first[2]]
        # Other pass configs make another kernel.
        session.lower_kernels([(_exp(True), [1])])
        assert len(calls) == 2
    finally:
        if not enabled:
            env.disable_cache()


def test_concurrent_lowering_publishes_one_cache_entry(tmp_path, monkeypatch):
    import tilelang
    from tilelang.env import env

    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(env, "is_cache_enabled", lambda: True)
    kernel = [(_exp(False), [1])]
    publish = Barrier(2, timeout=30)
    replace = os.replace

    def publish_together(src, dst):
        publish.wait()
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", publish_together)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(session.lower_kernels, kernel) for _ in range(2)]
        first, second = (job.result() for job in jobs)
    assert first[0][:2] == second[0][:2]
    assert len(list((tmp_path / "hexagon_lowered").iterdir())) == 1
    monkeypatch.setattr(tilelang, "lower", lambda *a, **kw: pytest.fail("expected a warm cache hit"))
    assert session.lower_kernels(kernel)[0][:2] == first[0][:2]


def test_session_skel_dispatches_by_kernel():
    plans = fastrpc._plan([], [])
    fill_source = "int32_t fill_kernel(float* a) { return 0; }"
    source = session.gen_dsp(
        "tl_session_x",
        [
            ("fill_kernel", fill_source, plans),
            ("add_kernel", "int32_t add_kernel(float* a) { return 0; }", plans),
        ],
    )
    # Each kernel's entry takes its index, so equal names cannot collide.
    assert f"// ---- kernel 0: fill_kernel ----\n#define fill_kernel tl_session_kernel_0\n{fill_source}\n#undef fill_kernel\n" in source
    assert "#define add_kernel tl_session_kernel_1" in source
    assert "case 1: return tl_session_call_1(a, list);" in source
    # Resident buffers resolve by fd, once.
    assert "HAP_mmap_get(fd, &vaddr, &paddr)" in source


def _outlined_scale(factor):
    @T.prim_func
    def scale(x: T.Tensor((256,), "float32"), y: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            for group in T.serial(8, annotations={"hexagon.outline": 1}):
                for j in T.Parallel(32):
                    y[group * 32 + j] = x[group * 32 + j] * T.float32(factor)

    return scale


def test_session_builds_outlined_variants(tmp_path):
    lowered = session.lower_kernels([(_outlined_scale(k), [1]) for k in (2, 3)])
    assert all("void scale_kernel_group(" in src for _, src, _, _ in lowered)
    build_offline(tmp_path, lowered)


@DEVICE
def test_session_runs_outlined_variants():
    x = torch.arange(256, dtype=torch.float32)
    with session.Session([(_outlined_scale(k), [1]) for k in (2, 3)]) as active:
        for i in (1, 0, 1):
            torch.testing.assert_close(active.kernels[i](x), x * (i + 2), rtol=0, atol=0)


def _imported_bias(factor, offset):
    # Even a shared helper's body may depend on its kernel's own macros.
    source = (
        "#ifdef TILE_BIAS\n#error unexpected macro from another kernel\n#endif\n"
        f"#define TILE_BIAS {offset}\n"
        "static inline float tile_bias(float x) { return x + TILE_BIAS; }"
    )

    @T.prim_func
    def apply(a: T.Tensor((2, 32), "float32"), y: T.Tensor((2, 32), "float32")):
        with T.Kernel(2, num_workers=2) as bx:
            T.import_source(source)
            tile = T.alloc_shared((32,), "float32")
            T.dma_copy(a[bx, :], tile)
            T.dma_wait()
            for i in T.serial(32):
                y[bx, i] = T.call_extern("float32", "tile_bias", tile[i]) * T.float32(factor)

    return apply


def test_session_project_keeps_private_imports_and_shares_vtcm(tmp_path):
    lowered = session.lower_kernels([(_imported_bias(factor, offset), [1]) for factor, offset in ((1, 2), (2, 2), (3, 5))])
    kernels = [(name, source, fastrpc._plan(params, [])) for name, source, params, _ in lowered]
    default_project = tmp_path / "default"
    _, unity_iface = session.write_project(str(default_project), kernels)
    assert (default_project / f"{unity_iface}_dsp.cc").read_text().count("static inline float tile_bias") == 3
    assert not list(default_project.glob("*_kernel_*.cc"))
    _, iface = session.write_project(str(tmp_path), kernels, isolate_imports=True)
    assert iface != unity_iface
    dispatcher = (tmp_path / f"{iface}_dsp.cc").read_text()
    assert "static inline float tile_bias" not in dispatcher
    assert "#define TL_HEXAGON_USES_VTCM 1" in dispatcher
    for i, offset in enumerate((2, 2, 5)):
        module = (tmp_path / f"{iface}_kernel_{i}.cc").read_text()
        assert f"#define TILE_BIAS {offset}" in module
        assert "static inline float tile_bias" in module


@DEVICE
def test_session_runs_kernels_with_private_imports():
    cases = ((1, 2), (2, 2), (3, 5))
    x = torch.arange(64, dtype=torch.float32).reshape(2, 32)
    with session.Session([(_imported_bias(factor, offset), [1]) for factor, offset in cases], isolate_imports=True) as active:
        for kernel, (factor, offset) in zip(active.kernels, cases):
            torch.testing.assert_close(kernel(x), (x + offset) * factor, rtol=0, atol=0)


@DEVICE
@pytest.mark.parametrize("isolated,expected", [(False, [1, 2, 3, 4]), (True, [1, 1, 2, 2])])
def test_session_imported_static_state_scope(isolated, expected):
    @T.prim_func
    def count(step: T.float32, out: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            T.import_source(
                "#ifndef COUNTER_H\n#define COUNTER_H\nstatic int count_calls;\nstatic inline int next_call(float step) { return count_calls += (int)(2 * step); }\n#endif"
            )
            out[0] = T.call_extern("int32", "next_call", step)

    options = {"isolate_imports": True} if isolated else {}
    with session.Session([(count, [1]), (count, [1])], **options) as active:
        assert [active.kernels[i](0.5).item() for i in (0, 1, 0, 1)] == expected


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_raw_session_skel_compiles_without_kernel_template_includes(tmp_path, arch, separate):
    from tilelang.hexagon.runtime.env import HexagonSDK, HexagonEnvError

    sdk = HexagonSDK()
    try:
        compiler = Path(sdk.tools_root) / "bin" / "hexagon-clang++"
    except HexagonEnvError:
        pytest.skip("a Hexagon SDK is required for the offline skel compile")
    qurt = Path(sdk.sdk_root) / "rtos" / "qurt" / f"compute{arch}" / "include"
    if not compiler.is_file() or not qurt.is_dir():
        pytest.skip(f"the Hexagon SDK must include the {arch} toolchain and QuRT headers")
    # of_lowered also accepts raw kernels with no codegen headers or USES markers.
    # The wrapper itself owns the common.h status ABI dependency.
    source = session.gen_dsp("tl_raw", [("raw", "int32_t raw() { return 0; }", [])], {0: "\n"} if separate else None)
    (tmp_path / "raw.cc").write_text(source)
    (tmp_path / "tl_raw.h").write_text("#include <remote.h>\n")
    includes = [
        Path(__file__).resolve().parents[3] / "src",
        tmp_path,
        Path(sdk.sdk_root) / "incs",
        Path(sdk.sdk_root) / "incs" / "stddef",
        qurt,
        qurt / "qurt",
    ]
    result = subprocess.run(
        [
            str(compiler),
            f"-m{arch}",
            "-mhvx",
            "-mhvx-length=128b",
            "-O2",
            "-fPIC",
            "-std=c++17",
            *[flag for path in includes for flag in ("-I", str(path))],
            "-c",
            str(tmp_path / "raw.cc"),
            "-o",
            str(tmp_path / "raw.o"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # The DSP has no C++ runtime to guard a dynamic initializer: importing these
    # symbols makes the library fail to load.
    assert b"__cxa_guard" not in (tmp_path / "raw.o").read_bytes()


def test_ordinary_run_uses_default_resource_policy():
    plans = fastrpc._plan([], [])
    source = session.gen_dsp("tl_session_x", [("fill_kernel", "int32_t fill_kernel(float* a) { return 0; }", plans)])
    assert "return tl_hexagon_run_kernel([&]() { return tl_session_kernel_0(" in source


def test_mixed_session_selects_resource_policy_per_kernel():
    kernels = [
        ("ordinary", "int ordinary() { return 0; }", []),
        ("cooperative", "#define TL_HEXAGON_USES_COOPERATIVE 1\nint cooperative() { return 0; }", []),
        ("ordinary_again", "int ordinary_again() { return 0; }", []),
    ]
    source = session.gen_dsp("mixed", kernels)
    for i in (0, 2):
        assert f"return tl_hexagon_run_kernel([&]() {{ return tl_session_kernel_{i}(); }}, list);" in source
    assert "return tl_hexagon_run_kernel<true>([&]() { return tl_session_kernel_1(); }, list);" in source
    assert fastrpc.run_kernel_entry("// #define TL_HEXAGON_USES_COOPERATIVE 1") == "tl_hexagon_run_kernel"
    oneshot = fastrpc.gen_dsp("single", "cooperative", kernels[1][1], [])
    assert "return tl_hexagon_run_kernel<true>([&]() { return cooperative(); });" in oneshot


def test_session_skips_take_and_give_only_for_proven_resource_free_kernels(tmp_path, monkeypatch, offline_jit):
    import json
    import tilelang
    from tilelang.env import env

    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path))

    @T.prim_func
    def imported(a: T.Tensor((1,), "float32")):
        with T.Kernel(1):
            T.import_source("#define PRIVATE_MACRO 3")
            a[0] = 1

    @T.prim_func
    def external(a: T.Tensor((1,), "float32")):
        with T.Kernel(1):
            a[0] = T.call_extern("float32", "external", a[0])

    def sources(functions):
        return [(name, source, []) for name, source, _, _ in session.lower_kernels([(f, []) for f in functions])]

    kernels = sources([add, dma_step, hmx_gemm])
    wrappers = session.gen_dsp("mixed", kernels)
    assert "tl_hexagon_run_kernel<false, false>([&]() { return tl_session_kernel_0(" in wrappers
    for i in (1, 2):
        assert f"tl_hexagon_run_kernel([&]() {{ return tl_session_kernel_{i}(" in wrappers
    name, source, plans = kernels[0]
    for opaque in [
        *sources([imported, external]),
        ("raw", "int raw() { return 0; }", []),
        (name, source + "\n// edited after lowering", plans),
        (name, json.loads(json.dumps(source)), plans),
    ]:
        # Source is combined into one TU. An import can affect the other kernels.
        assert "tl_hexagon_run_kernel<false, false>" not in session.gen_dsp("mixed", [*kernels, opaque])

    from tilelang.hexagon.runtime.adapter import HexagonKernelAdapter

    tilelang.compile(add, target="hexagon", out_idx=2)
    HexagonKernelAdapter(kernels[0][2], [], None, str(source)).close()
    generated, supplied = [(n, src, []) for n, src, _, _ in offline_jit]
    assert "tl_hexagon_run_kernel<false, false>" in session.gen_dsp("jit", [generated])
    assert "tl_hexagon_run_kernel<false, false>" not in session.gen_dsp("raw", [supplied])

    # Only a cache entry written for these exact source bytes restores the proof.
    monkeypatch.setattr(tilelang, "lower", lambda *args, **kwargs: pytest.fail("expected a lowering cache hit"))
    assert session.gen_dsp("mixed", sources([add, dma_step, hmx_gemm])) == wrappers
    for path in (tmp_path / "hexagon_lowered").glob("*.json"):
        record = json.loads(path.read_text())
        if record["source"] == source:
            del record["source_digest"]  # Historical shape, prior to the proof.
            path.write_text(json.dumps(record))
            break
    else:
        pytest.fail("missing cached source")
    assert "tl_hexagon_run_kernel<false, false>" not in session.gen_dsp("mixed", sources([add, dma_step, hmx_gemm]))


def test_normal_close_cannot_hide_unsent_shutdown():
    def fail_send(data):
        raise OSError("connection lost")

    closed = []
    instance = session.Session.__new__(session.Session)
    instance._closed, instance._holds_device = False, False
    instance._sock = SimpleNamespace(sendall=fail_send, close=lambda: closed.append("socket"))
    instance._conn = SimpleNamespace(cleanup=lambda: closed.append("remote"))
    with pytest.raises(RuntimeError, match="shutdown request failed: connection lost"):
        instance.close()
    assert closed == ["socket", "remote"]
    assert instance._closed


def test_context_manager_keeps_body_error_if_close_also_fails():
    instance = session.Session.__new__(session.Session)

    def fail_close():
        raise RuntimeError("close failure")

    instance.close = fail_close
    with (
        pytest.warns(RuntimeWarning, match="close failed after an earlier error"),
        pytest.raises(ValueError, match="body failure"),
        instance,
    ):
        raise ValueError("body failure")


def test_the_skel_and_agent_report_the_dsp_worker_capacity():
    assert "AEEResult worker_capacity(rout int32 workers);" in session.gen_idl("tl_session_x")
    plans = fastrpc._plan([], [])
    dsp = session.gen_dsp("tl_session_x", [("fill_kernel", "int32_t fill_kernel(float* a) { return 0; }", plans)])
    # The dispatcher includes the capacity header itself, before any kernel.
    assert dsp.index("#include <tl_templates/hexagon/worker_capacity.h>") < dsp.index("fill_kernel")
    body = dsp[dsp.index("AEEResult tl_session_x_worker_capacity(") :]
    assert "*workers = tl_num_workers();" in body[: body.index("}")]
    agent = session.gen_agent("tl_session_x")
    handler = agent[agent.index(f"if (op == {session._OP_WORKER_CAPACITY} || op == {session._OP_PROCESS_CAPACITY})") :]
    assert "tl_session_x_worker_capacity(g_handles[p], &workers)" in handler[: handler.index("write_full")]
    assert session._OP_WORKER_CAPACITY not in {session._OP_PIPELINE, session.sequence.OP_SEQUENCE}


@pytest.mark.parametrize("reported", [6, 4, 0])
def test_a_session_asks_its_worker_capacity_once(reported):
    sent = []
    instance = session.Session.__new__(session.Session)
    instance._closed, instance._holds_device = False, False
    instance.processes, instance._capacities = 1, {}
    instance._sock = SimpleNamespace(sendall=sent.append, recv=lambda n: struct.pack("<i", reported)[:n])
    if reported < 1:
        instance.close = lambda: None
        with pytest.raises(RuntimeError, match="did not report its worker capacity"):
            _ = instance.worker_capacity
        return
    assert instance.worker_capacity == reported
    assert instance.worker_capacity == reported
    assert sent == [bytes([session._OP_WORKER_CAPACITY])]
    instance._closed = True  # No agent behind the fake socket to shut down.


def test_device_worker_capacity_opens_one_empty_session_per_dsp(monkeypatch):
    import tilelang.hexagon.runtime.config as config

    opened = []

    class Probe:
        def __init__(self, kernels, *, target, serial, domain):
            assert kernels == []
            opened.append(domain)
            self.worker_capacity = 4 if domain == 4 else 6

        def __enter__(self):
            return self

        def __exit__(self, *args):
            opened.append("closed")

    monkeypatch.setattr(session, "Session", Probe)
    monkeypatch.setattr(session, "_WORKER_CAPACITIES", {})
    monkeypatch.setattr(config, "device_serial", lambda: "phone")
    monkeypatch.setattr(config, "domain_id", lambda: 3)
    assert session.device_worker_capacity("hexagon") == 6
    assert session.device_worker_capacity("hexagon", domain=3) == 6
    assert session.device_worker_capacity("hexagon", domain=4) == 4
    assert opened == [None, "closed", 4, "closed"]


@DEVICE
def test_a_session_reports_its_dsp_worker_capacity(sess):
    from tilelang.engine.param import KernelParam

    from tilelang.hexagon.target import hexagon_arch
    from tilelang.backend.target import determine_target

    # The limit worker.h computes, asked independently of it.
    source = """#include <stdint.h>
#include <qurt.h>
int32_t worker_limits(int32_t* out) {
  qurt_sysenv_max_hthreads_t h = {};
  out[0] = qurt_sysenv_get_max_hw_threads(&h);
  out[1] = h.max_hthreads;
  out[2] = qurt_hvx_get_units();
  out[3] = QURT_MAX_HTHREAD_LIMIT;
  return 0;
}
"""
    with session.Session.of_lowered([("worker_limits", source, [KernelParam("int32", [4])], [0])]) as probe:
        status, hardware, units, limit = probe.kernels[0]().tolist()
        assert probe.worker_capacity == sess.worker_capacity
    contexts = (units >> 8) & 255 if units > 0 else 0
    expected = min(limit, hardware, contexts) if status == 0 and hardware > 0 and contexts > 0 else 1
    assert sess.worker_capacity == expected
    assert session.device_worker_capacity() == expected
    # Measured: the v79 phone's cDSP runs 6 workers, the v73 board's 4.
    known = {"v79": 6, "v73": 4}.get(hexagon_arch(determine_target("hexagon", return_object=True)))
    if known is not None:
        assert expected == known


def test_a_pipeline_stage_runs_its_steps_in_turns():
    plans = fastrpc._plan([], [])
    source = session.gen_dsp("tl_session_x", [("fill_kernel", "int32_t fill_kernel(float* a) { return 0; }", plans)])
    stage = source[source.index("AEEResult tl_session_x_pipeline(") :]
    assert (
        stage.index("tl_turn_wait(word, mine, word + 32)")
        < stage.index("tl_session_dispatch_run(kernel, a)")
        < stage.index("tl_turn_write(word, mine + 1)")
    )
    # The processes' caches are their own: the turn word's line is dropped
    # before a read and cleaned after a write.
    assert 'asm volatile("dcinva(%0)"' in source and 'asm volatile("dccleaninva(%0)"' in source


def test_pipeline_stages_take_resident_buffers_and_scalars_on_their_processes():
    s = session.Session.__new__(session.Session)
    s.processes = 2
    s._closed, s._holds_device = False, False
    s._conn = SimpleNamespace(cleanup=lambda: None)
    s._allocations, s._buffer_generations = {}, {}
    ((name, _, params, out_idx),) = session.lower_kernels([(dma_step, [1])])
    k = session.SessionKernel(s, 0, name, params, out_idx)
    a0 = session._BufferAllocation(0, N * 4, 1, processes=(0,))
    a1 = session._BufferAllocation(1, N * 4, 1, processes=(1,))
    s._allocations = {0: a0, 1: a1}
    on0 = session.DeviceBuffer(s, 0, N * 4, processes=(0,), _allocation=a0)
    on1 = session.DeviceBuffer(s, 1, N * 4, processes=(1,), _allocation=a1)
    with pytest.raises(ValueError, match="at least one stage"):
        s.pipeline([], 1)
    with pytest.raises(ValueError, match=r"runs on process 1, its buffer is mapped into \[0\]"):
        s.pipeline([(k, 1, [on0, on1])], 1)
    with pytest.raises(ValueError, match="Session.STEP stands for a scalar"):
        s.pipeline([(k, 0, [session.Session.STEP, on0])], 1)
    with pytest.raises(TypeError, match="device buffers and scalars"):
        s.pipeline([(k, 0, [torch.zeros(N), on0])], 1)


def test_session_agent_maps_a_buffer_into_the_processes_it_names():
    agent = session.gen_agent("tl_session_x")
    assert "rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED" in agent
    # Processes past the first are further sessions of the cDSP: reserved on
    # Android, opened by URI on Linux, whose BSP has no reservation request,
    # with PD controls on the domain and mappings on the session's extended
    # domain.
    assert "remote_session_control(FASTRPC_RESERVE_NEW_SESSION" in agent
    linux = agent[agent.index("#ifndef __ANDROID__") : agent.index("#else", agent.index("#ifndef __ANDROID__"))]
    assert '"%s%s&_session=%d", tl_session_x_URI, d->uri, session' in linux
    assert "mapped = domain_id | session << 16;" in linux
    assert "g_domains[p] = mapped;" in agent
    assert "fastrpc_mmap(g_domains[q], fd, p, 0, size," in agent
    assert "streamed ? FASTRPC_MAP_FD_DELAYED : FASTRPC_MAP_FD" in agent
    # A host access syncs the lines every process caches.
    assert "if (ok) ok = sync_buffer(id, offset, size, 1) == AEE_SUCCESS;" in agent


def test_a_session_runs_on_one_to_four_processes():
    for processes in (0, 5):
        with pytest.raises(ValueError, match="1 to 4 DSP processes"):
            session.Session.of_lowered([], processes=processes)


def test_buffers_and_runs_name_processes_of_their_session():
    s = session.Session.__new__(session.Session)
    s.processes = 2
    s._closed, s._holds_device = False, False
    s._conn = SimpleNamespace(cleanup=lambda: None)
    s._allocations, s._buffer_generations = {}, {}
    with pytest.raises(ValueError, match="processes 0 to 1"):
        s.buffer(64, processes=[2])
    with pytest.raises(ValueError, match="processes 0 to 1"):
        s.buffer(64, processes=[])
    kernel = session.SessionKernel(s, 0, "fill", [], [])
    with pytest.raises(ValueError, match="fill runs on one of processes 0 to 1, not 2"):
        kernel(process=2)


def test_session_dispatch_lifecycle_on_host(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a host C++ compiler is required for the dispatch lifecycle test")
    # Exercise the generated implementation with real host synchronization.
    # This checks resource ownership/error cleanup, not DSP stack capacity.
    dispatch = fastrpc.RUN_KERNEL + session._dispatch_source("  case 0: return tl_hexagon_run_kernel([&]() { return test_kernel(a); });\n")
    harness = Path(__file__).with_name("session_dispatch_host.cc").read_text()
    source, executable = tmp_path / "dispatch.cc", tmp_path / "dispatch"
    source.write_text(harness.replace("// GENERATED_DISPATCH", dispatch))
    subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", str(source), "-o", str(executable)], check=True, timeout=30)
    for mode, failures in [
        ("direct", ["none", "query", "resources", "take"]),
        ("worker", ["none", "query", "allocate", "create", "resources", "take", "join", "exited"]),
    ]:
        for failure in failures:
            subprocess.run([str(executable), mode, failure], check=True, timeout=10)


@pytest.fixture(scope="module")
def pipeline_agent(tmp_path_factory):
    from tilelang.engine.param import KernelParam

    tmp_path = tmp_path_factory.mktemp("pipeline-agent")
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a host C compiler is required for the pipeline error test")
    # Compile the actual generated handler and launch function. Only the
    # FastRPC/I/O boundary is replaced; pthread synchronization remains real.
    agent = session.gen_agent(
        "tl_session_x",
        [
            ("work", "", fastrpc._plan([KernelParam("int32", [32])], [])),
            ("integer", "", fastrpc._plan([KernelParam("int32", [])], [])),
            ("floating", "", fastrpc._plan([KernelParam("float32", [])], [])),
        ],
    )
    launch = agent[agent.index("struct launch_gate {") : agent.index("static int sync_buffer(")]
    # The caller and deadline checks use the sequence clock, defined later in the agent.
    start = agent.index("static int64_t tl_seq_now(void) {")
    launch += agent[start : agent.index("static int tl_seq_u32(", start)]
    metadata = agent[agent.index("#define TL_SEQ_KERNELS") : agent.index("struct tl_seq_op {")]
    groups = agent[agent.index("struct stage_reader {") : agent.index("struct batch_item {")]
    start = agent.index(f"  if (op == {session._OP_PIPELINE}) {{")
    handler = agent[start : agent.index(f"  if (op == {session._OP_ALLOC} ||", start)]
    harness = Path(__file__).with_name("session_pipeline_host.c").read_text()
    source, executable = tmp_path / "pipeline.c", tmp_path / "pipeline"
    source.write_text(
        harness.replace("// GENERATED_PIPELINE_LAUNCH", launch + metadata + groups).replace("// GENERATED_PIPELINE_HANDLER", handler)
    )
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-DTEST_PIPELINE_OP={session._OP_PIPELINE}",
            f"-DTEST_RESIDENT={session._RESIDENT}",
            f"-DTEST_STEP={session._STEP}",
            f"-DTEST_DYNAMIC={session._DYNAMIC}",
            f"-DTEST_DEBUG_WORDS={session._DEBUG_WORDS}",
            f"-DTEST_STREAM_ERROR={session._STREAM_ERROR}",
            f"-DTEST_TURN_GAVE_UP={session._TURN_GAVE_UP}",
            f"-DTEST_KERNEL_STATUS_BASE={fastrpc.KERNEL_STATUS_BASE}",
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        timeout=30,
    )
    return executable


def test_session_pipeline_error_propagation_on_host(pipeline_agent):
    subprocess.run([pipeline_agent], check=True, timeout=10)


@pytest.mark.parametrize("mode", ["default", "sleep", "unpinned"])
def test_dynamic_poll_mode(pipeline_agent, monkeypatch, mode):
    if mode == "default":
        monkeypatch.delenv("TL_HEXAGON_SERVICE_POLL", raising=False)
    else:
        monkeypatch.setenv("TL_HEXAGON_SERVICE_POLL", mode)
    subprocess.run([pipeline_agent, "poll", mode], check=True, timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux CPU affinity")
def test_dynamic_service_cpu(pipeline_agent, tmp_path):
    def selected():
        return int(subprocess.check_output([pipeline_agent, "cpu", tmp_path], timeout=5))

    # Only CPUs 1 and 3 are allowed. CPU 0 is smaller than both.
    for cpu, freq in enumerate([100, 400, 200, 800]):
        path = tmp_path / f"cpu{cpu}" / "cpufreq"
        path.mkdir(parents=True)
        (path / "cpuinfo_max_freq").write_text(str(freq))
    assert selected() == 1
    for cpu, capacity in enumerate([10, 100, 20, 50]):
        (tmp_path / f"cpu{cpu}" / "cpu_capacity").write_text(str(capacity))
    assert selected() == 3
    capacity = tmp_path / "cpu3/cpu_capacity"
    capacity.write_text("100")
    assert selected() == -1
    capacity.write_text("invalid")
    assert selected() == 1  # Retry the full set using frequency.
    frequency = tmp_path / "cpu1/cpufreq/cpuinfo_max_freq"
    frequency.unlink()
    frequency.mkdir()  # Read fails even under a privileged test runner.
    assert selected() == -1


class _LocalAgent:
    """A session transport whose agent is a local shell command."""

    def __init__(self, agent):
        self.agent = agent

    def push(self, local):
        return local

    def start_host_binary(self, exe, args):
        self.args = args
        return subprocess.Popen(["sh", "-c", self.agent], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def forward_port(self, port):
        return 1234

    def remove_forward(self, port):
        pass

    def cleanup(self):
        pass


def _start(monkeypatch, agent, domain=3, *, rpc_pm_qos=False):
    sock = SimpleNamespace(setsockopt=lambda *args: None, settimeout=lambda timeout: None)
    monkeypatch.setattr(session, "socket", SimpleNamespace(create_connection=lambda *args, **kwargs: sock, IPPROTO_TCP=0, TCP_NODELAY=0))
    s = session.Session.__new__(session.Session)
    s._conn, s._closed, s._holds_device = _LocalAgent(agent), False, False
    s._device_dir = "/tmp/session"
    s._rpc_pm_qos = rpc_pm_qos
    s._domains = (domain,) if isinstance(domain, int) else domain
    s.processes = len(s.domains)
    s._multiple_domains = len(set(s.domains)) > 1
    s._artifacts = SimpleNamespace(dsp_skel="skel.so", agent_exe="agent")
    try:
        s._start(5.0)
    except BaseException:
        s.close()
        raise
    return s


def test_session_pm_qos_is_opt_in(monkeypatch):
    with pytest.raises(ValueError, match="rpc_pm_qos must be a bool"):
        session.Session.of_lowered([], rpc_pm_qos=1)
    s = _start(monkeypatch, "echo 'AGENT_READY port=1'; exec sleep 30", (3, 4), rpc_pm_qos=True)
    try:
        assert s._conn.args == ["0", "2", "3,4", "5000", "pm"]
    finally:
        s._proc.kill()
        s._broken = True
        s.close()


def test_session_agent_pm_qos_lifetime(tmp_path):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a host C compiler is required")
    agent = session.gen_agent("tl_session_x")
    # Exercise the generated startup and teardown with two mock handles.
    helper = agent[agent.index("#pragma weak remote_handle64_control") : agent.index("// Serve one client")]
    helper += agent[agent.index("static int open_session(") : agent.index("// Release everything, also after")]
    start = agent[agent.index("  int opened, voted, result = 1;") : agent.index("  return close_session(opened, voted, result);")]
    stop = agent[agent.index("  int close_status = 0;") : agent.index("  for (int p = 0; p < opened;")]
    source = tmp_path / "votes.c"
    source.write_text(
        """
#include <assert.h>
#include <stdio.h>
#include <string.h>
enum { RPC_DISABLE_QOS, RPC_PM_QOS, DSPRPC_CONTROL_LATENCY };
struct remote_rpc_control_latency { unsigned enable, latency; };
static int g_handles[] = { 31, 47 }, g_processes = 2, g_multiple_domains = 1, fail;
static int open_process(int p) { return 0; }
static int open_turn(void) { return 0; }
static int serve_session(int port, int timeout) { puts("serve"); return 0; }
int remote_handle64_control(int h, int what, struct remote_rpc_control_latency *r, unsigned size) {
  assert(what == DSPRPC_CONTROL_LATENCY && size == sizeof(*r));
  assert(r->enable == RPC_PM_QOS || r->enable == RPC_DISABLE_QOS);
  assert(r->latency == (r->enable ? 100 : 0));
  printf("%d %u\\n", h, r->enable);
  return fail && h == 47 && r->enable;
}
"""
        + helper
        + """
int main(int argc, char **argv) {
  int port = 0, connect_timeout_ms = 1;
  fail = argc > 6;
"""
        + start
        + stop
        + "return result; }"
    )
    exe = tmp_path / "votes"
    subprocess.run([compiler, "-std=c11", str(source), "-o", str(exe)], check=True)
    args = [str(exe), "0", "2", "3,4", "5000"]
    assert subprocess.check_output(args).splitlines() == [b"serve"]
    assert subprocess.check_output([*args, "pm"]).splitlines() == [b"31 1", b"47 1", b"serve", b"31 0", b"47 0"]
    failed = subprocess.run([*args, "pm", "reject"], capture_output=True)
    assert failed.returncode == 1 and b"process 1 PM QoS enable failed" in failed.stderr
    assert failed.stdout.splitlines() == [b"31 1", b"47 1", b"31 0"]


@DEVICE
@pytest.mark.skipif(os.environ.get("TL_HEXAGON_PM_QOS_TEST") != "1", reason="requires FastRPC PM QoS support")
def test_device_pm_qos():
    with session.Session([(dma_step, [1])], rpc_pm_qos=True) as s:
        a, b = s.buffer(N * 4), s.buffer(N * 4)
        data = torch.arange(N, dtype=torch.float32)
        a.write(data)
        s.kernels[0](a, b)
        torch.testing.assert_close(_f32(b), data + 1, rtol=0, atol=0)


def test_a_session_reports_what_its_agent_printed_when_it_exits(monkeypatch):
    with pytest.raises(RuntimeError, match=r"exited \(3\) before ready:\ncannot load the skel"):
        _start(monkeypatch, "echo 'cannot load the skel'; exit 3")


@pytest.mark.parametrize(("placement", "argument"), [((3,), "3"), ((4,), "4"), ((4, 4), "4"), ((4, 3, 4), "4,3,4")])
def test_a_session_starts_its_agent_on_its_domain(monkeypatch, placement, argument):
    s = _start(monkeypatch, "echo 'AGENT_READY port=1'; exec sleep 30", placement)
    assert s.domain == placement[0]
    assert s._conn.args == ["0", str(len(placement)), argument, "5000"]
    s._proc.kill()
    s._broken = True
    s.close()


@pytest.mark.parametrize("newline", ["\\n", "\\r\\n"])
def test_a_session_sees_its_agent_ready_after_other_output(monkeypatch, newline):
    # Both lines reach the pipe at once.
    s = _start(monkeypatch, f"printf 'loading{newline}AGENT_READY port=1{newline}'; sleep 30")
    s._proc.kill()
    s._broken = True  # This test deliberately kills its local fake agent.
    s.close()


@pytest.fixture(scope="module")
def sess():
    s = session.Session([(fill, [1]), (add, [2])])
    yield s
    s.close()


@DEVICE
def test_kernels_share_a_resident_buffer(sess):
    k_fill, k_add = sess.kernels
    buf = sess.buffer(N * 4)
    # fill writes into the resident buffer; add reads it in another call.
    assert k_fill(torch.tensor([2.5]), buf) is None
    x = torch.randn(N)
    torch.testing.assert_close(k_add(x, buf), x + 2.5)
    # The host sees what the kernel wrote.
    torch.testing.assert_close(torch.frombuffer(bytearray(buf.read()), dtype=torch.float32), torch.full((N,), 2.5))
    buf.free()


@DEVICE
def test_host_writes_and_device_files_reach_kernels(sess):
    _, k_add = sess.kernels
    a, b = sess.buffer(N * 4), sess.buffer(2 * N * 4)
    x, y = torch.randn(N), torch.randn(N)
    a.write(x)
    b.write(y, offset=N * 4)
    torch.testing.assert_close(k_add(a, b.at(N * 4)), x + y)
    # Rewriting a buffer the DSP has read invalidates its cached lines.
    a.write(2 * x)
    torch.testing.assert_close(k_add(a, b.at(N * 4)), 2 * x + y)
    a.free()
    b.free()


@DEVICE
def test_a_buffer_loads_a_range_of_a_device_file(sess, tmp_path):
    _, k_add = sess.kernels
    data = torch.randn(4 * N)
    (tmp_path / "data.bin").write_bytes(data.numpy().tobytes())
    path = f"{sess._device_dir}/data.bin"
    sess._conn.push(str(tmp_path / "data.bin"), "data.bin")
    buf = sess.buffer(3 * N * 4)
    buf.write(torch.full((3 * N,), 7.0))
    x = torch.randn(N)
    # The DSP caches the lines it reads; a load drops them.
    torch.testing.assert_close(k_add(x, buf), x + 7)
    # The file's second N floats into the buffer's: those bytes alone.
    assert buf.at(N * 4, N * 4).load(path, N * 4) == N * 4
    # Past the file's end, a load reads what is left.
    assert buf.load(path, 3 * N * 4) == N * 4
    sevens = torch.full((N,), 7.0)
    got = torch.frombuffer(bytearray(buf.read()), dtype=torch.float32)
    torch.testing.assert_close(got, torch.cat([data[3 * N :], data[N : 2 * N], sevens]))
    torch.testing.assert_close(k_add(x, buf), x + data[3 * N :])
    with pytest.raises(RuntimeError, match="could not read"):
        buf.load(f"{sess._device_dir}/missing.bin")
    buf.free()


def test_a_buffer_is_under_2_gib():
    s = session.Session.__new__(session.Session)
    for nbytes in (0, 1 << 31):
        with pytest.raises(ValueError, match="1 byte to 2 GiB - 1"):
            s.buffer(nbytes)


@DEVICE
def test_a_host_write_replaces_what_a_kernel_wrote(sess):
    k_fill, k_add = sess.kernels
    buf = sess.buffer(N * 4)
    # fill leaves the DSP's lines of buf dirty; the host's zeros must win.
    k_fill(torch.tensor([3.0]), buf)
    buf.write(torch.zeros(N))
    torch.testing.assert_close(torch.frombuffer(bytearray(buf.read()), dtype=torch.float32), torch.zeros(N))
    x = torch.randn(N)
    torch.testing.assert_close(k_add(x, buf), x)
    buf.free()


@DEVICE
def test_a_kernel_has_a_deep_stack():
    with session.Session([(deep, [1])]) as s:
        (k_deep,) = s.kernels
        x = torch.randn(N)
        torch.testing.assert_close(k_deep(x), 4 * x)


@DEVICE
def test_a_kernel_has_the_requested_execution_stack():
    from tilelang.engine.param import KernelParam

    source = """#include <stdint.h>
#include <qurt.h>
int32_t stack_info(int32_t* out) {
  qurt_thread_attr_t attr;
  if (qurt_thread_attr_get(qurt_thread_get_id(), &attr) != QURT_EOK) return 1;
  out[0] = attr.stack_size;
  out[1] = (intptr_t)attr.stack_addr;
  out[2] = (intptr_t)&attr;
  return 0;
}
"""
    with session.Session.of_lowered([("stack_info", source, [KernelParam("int32", [3])], [0])]) as s:
        size, base, local = s.kernels[0]().tolist()
        # Check the execution thread, not the host's accepted stack request.
        assert size >= fastrpc.PD_THREAD_STACK
        assert base & 0xFFFFFFFF <= local & 0xFFFFFFFF < (base & 0xFFFFFFFF) + size


@DEVICE
@HEAVY
def test_a_large_resident_argument_adds_no_cost(sess):
    _, k_add = sess.kernels
    x = torch.randn(N)
    small = sess.buffer(N * 4)
    big = sess.buffer(512 << 20)

    def per_call(buf):
        k_add(x, buf)
        start = time.perf_counter()
        for _ in range(20):
            k_add(x, buf)
        return (time.perf_counter() - start) / 20

    # The kernel reads the first N floats of either buffer; 512 MB more
    # resident bytes add no per-call maintenance.
    assert per_call(big) < 1.5 * per_call(small) + 0.002
    big.free()
    small.free()


def _f32(buf):
    return torch.frombuffer(bytearray(buf.read()), dtype=torch.float32)


@DEVICE
@MULTI_PROCESS
@pytest.mark.parametrize("size", [pytest.param(N * 4, id="small"), pytest.param(512 << 20, id="5GiB-mapped", marks=HEAVY)])
def test_processes_have_their_own_addresses(size):
    # Keep the same five mappings on both processes in the small case.
    # The stress case exceeds a single process's 4 GB address space.
    with session.Session([(fill, [1])], processes=2) as s:
        bufs = [s.buffer(size) for _ in range(5)]
        for i, buf in enumerate(bufs):
            s.kernels[0](torch.tensor([float(i + 1)]), buf.at(0, N * 4), process=i % 2)
        for i, buf in enumerate(bufs):
            torch.testing.assert_close(_f32(buf.at(0, N * 4)), torch.full((N,), float(i + 1)))
            buf.free()


@DEVICE
@MULTI_PROCESS
def test_the_host_sees_what_another_process_wrote():
    with session.Session([(fill, [1]), (add, [2])], processes=2) as s:
        k_fill, k_add = s.kernels
        buf = s.buffer(N * 4)
        # Process 1's kernel leaves its lines dirty; the read syncs process 1 too.
        k_fill(torch.tensor([2.5]), buf, process=1)
        torch.testing.assert_close(_f32(buf), torch.full((N,), 2.5))
        # The host's write reaches process 1's kernel, not lines it cached.
        buf.write(torch.ones(N))
        x = torch.randn(N)
        torch.testing.assert_close(k_add(x, buf, process=1), x + 1)
        buf.free()


@DEVICE
@MULTI_PROCESS
def test_processes_take_turns_at_vtcm_and_pass_data_by_dma():
    with session.Session([(dma_step, [1])], processes=2) as s:
        (k,) = s.kernels
        a, b = s.buffer(N * 4), s.buffer(N * 4)
        x = torch.randn(N)
        a.write(x)
        for _ in range(5):
            k(a, b, process=0)
            k(b, a, process=1)
        torch.testing.assert_close(_f32(a), x + 10)
        a.free()
        b.free()


@DEVICE
@MULTI_PROCESS
def test_processes_take_turns_at_hmx():
    with session.Session([(hmx_gemm, [2])], processes=2) as s:
        (k,) = s.kernels
        for i in range(6):
            a = (torch.randn(64, 64) * 0.25).half()
            b = (torch.randn(64, 32) * 0.25).half()
            torch.testing.assert_close(k(a, b, process=i % 2), a.float() @ b.float(), atol=2e-2, rtol=2e-2)


@DEVICE
@pytest.mark.parametrize("processes", [1, pytest.param(2, marks=MULTI_PROCESS), pytest.param(4, marks=MULTI_PROCESS)])
def test_a_pipeline_hands_data_on_by_dma(processes):
    with session.Session([(dma_step, [1])], processes=processes) as s:
        (k,) = s.kernels
        bufs = [s.buffer(N * 4) for _ in range(processes)]
        x = torch.randn(N)
        bufs[0].write(x)
        # Stage p adds 1 to what stage p - 1 left, and the last hands on to the first.
        stages = [(k, p, [bufs[p], bufs[(p + 1) % processes]]) for p in range(processes)]
        s.pipeline(stages, 100 // processes)
        torch.testing.assert_close(_f32(bufs[0]), x + 100)
        for buf in bufs:
            buf.free()


@DEVICE
@MULTI_PROCESS
def test_steps_reach_the_stages():
    with session.Session([(stamp, [])], processes=2) as s:
        (k,) = s.kernels
        out = [s.buffer(128 * 4, processes=[p]) for p in (0, 1)]
        # Steps 0-63, then 64-127 in a second call.
        for first in (0, 64):
            step = session.Session.STEP + first
            s.pipeline([(k, 0, [step, out[0]]), (k, 1, [step, out[1]])], 64)
        for buf in out:
            torch.testing.assert_close(torch.frombuffer(bytearray(buf.read()), dtype=torch.int32), torch.arange(1, 129, dtype=torch.int32))
            buf.free()


@DEVICE
@MULTI_PROCESS
def test_a_failing_stage_ends_the_pipeline():
    with session.Session([(dma_step, [1])], processes=2) as s:
        (k,) = s.kernels
        a, b = s.buffer(N * 4), s.buffer(N * 4)
        # The skel has no kernel 9: stage 0 fails at its first step, and stage 1
        # gives up waiting for its turn.
        missing = session.SessionKernel(s, 9, "missing", [], [])
        with pytest.raises(RuntimeError, match="a pipeline failed"):
            s.pipeline([(missing, 0, []), (k, 1, [a, b])], 4)
        # The session carries on.
        x = torch.randn(N)
        a.write(x)
        s.pipeline([(k, 0, [a, b]), (k, 1, [b, a])], 2)
        torch.testing.assert_close(_f32(a), x + 4)
        a.free()
        b.free()


@pytest.mark.parametrize("domain", ["0", "4"])
@pytest.mark.parametrize("processes", [2, 3, 4])
def test_unsupported_multi_process_platforms_fail_before_build(monkeypatch, domain, processes):
    monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "android")
    monkeypatch.setenv("TILELANG_HEXAGON_DOMAIN", domain)
    monkeypatch.setattr(session, "write_project", lambda *a: pytest.fail("must reject before building"))
    with pytest.raises(NotImplementedError, match="multiple DSP processes on Android require the default cDSP"):
        session.Session.of_lowered([], processes=processes)


class _Built(Exception):
    pass


def _stop_at_build(*args, **kwargs):
    raise _Built


@pytest.mark.parametrize(("environment", "domain", "rejected"), [("3", 4, True), ("4", 3, False), ("4", None, True)])
def test_a_session_domain_overrides_the_environment(monkeypatch, environment, domain, rejected):
    # Android's multi-process guard sees the session's domain, not the variable.
    monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "android")
    monkeypatch.setenv("TILELANG_HEXAGON_DOMAIN", environment)
    monkeypatch.setattr(session, "write_project", _stop_at_build)
    with pytest.raises(NotImplementedError if rejected else _Built):
        session.Session.of_lowered([], processes=2, domain=domain)


@pytest.mark.parametrize("domain", [-1, 1 << 31, True, "4", 4.0])
def test_an_invalid_session_domain_fails_before_build(monkeypatch, domain):
    monkeypatch.setattr(session, "write_project", lambda *a: pytest.fail("must reject before building"))
    with pytest.raises(ValueError, match="domain must be a nonnegative int32"):
        session.Session.of_lowered([], domain=domain)


@pytest.mark.parametrize("constructor", [session.Session, session.Session.of_lowered])
def test_domain_placement_before_build(monkeypatch, constructor):
    monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "linux")
    monkeypatch.setenv("TILELANG_HEXAGON_DOMAIN", "4")
    monkeypatch.setattr(session.Session, "_open", lambda self, *args: setattr(self, "_domains", args[6]))
    assert constructor([], processes=2).domains == (4, 4)
    assert constructor([], processes=2, domain=3).domains == (3, 3)
    domains = [3, 4] * 4
    s = constructor([], processes=8, domains=domains)
    domains[0] = 4
    assert s.domain == 3 and s.domains == (3, 4) * 4
    with pytest.raises(ValueError, match="either domain or domains"):
        constructor([], processes=2, domain=3, domains=[3, 4])
    with pytest.raises(ValueError, match="per domain"):
        constructor([], processes=6, domains=[3] * 5 + [4])
    for bad in ([], [3], [3, 4, 4], "34", [3, False], [3, -1], [4, 1 << 31], [0, 4]):
        with pytest.raises(ValueError):
            constructor([], processes=2, domains=bad)
    monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "android")
    with pytest.raises(NotImplementedError, match="default cDSP"):
        constructor([], processes=2, domains=[3, 4])


# The FastRPC domains of the device's cDSPs, "3,4" on an SA8650.
DOMAINS = [int(d) for d in os.environ.get("TL_HEXAGON_DOMAINS", str(domain_id())).split(",")]


@DEVICE
def test_sessions_on_each_cdsp_run_at_the_same_time():
    # A session on each cDSP (two on the one cDSP of a device that has one),
    # called from two threads; then a kernel on the first adds what both made.
    domains = (DOMAINS * 2)[:2]
    sessions = [session.Session([(fill, [1]), (add, [2])], domain=d) for d in domains]
    try:
        assert [s.domain for s in sessions] == domains
        values = [torch.tensor([1.5]), torch.tensor([-4.0])]
        with ThreadPoolExecutor(2) as pool:
            made = list(pool.map(lambda i: [sessions[i].kernels[0](values[i]) for _ in range(20)][-1], range(2)))
        for value, out in zip(values, made):
            torch.testing.assert_close(out, value.expand(N))
        torch.testing.assert_close(sessions[0].kernels[1](*made), torch.full((N,), -2.5))
    finally:
        for s in sessions:
            s.close()


def test_vtcm_cached_context_releases_partial_grants_on_host(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a host C++ compiler is required")
    # The harness tracks actual cached-context grants and failure cleanup.
    (tmp_path / "HAP_compute_res.h").write_text("")
    source = Path(__file__).with_name("vtcm_lifetime_host.cc")
    root = Path(__file__).resolve().parents[3]
    binary = tmp_path / "vtcm"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I",
            str(tmp_path),
            "-I",
            str(root / "src"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=30,
    )
    subprocess.run([str(binary)], check=True, timeout=10)


class _WireSocket:
    def __init__(self, reply=b"", failure=None, fail_send=False):
        self.reply, self.failure, self.fail_send = reply, failure, fail_send
        self.sent, self.timeouts = [], []
        self.timeout, self.closed = session.CALL_TIMEOUT, False

    def sendall(self, data):
        self.sent.append(data)
        if self.fail_send:
            raise self.failure

    def recv(self, count):
        if self.reply:
            data, self.reply = self.reply[:count], self.reply[count:]
            return data
        if self.failure is not None:
            raise self.failure
        return b""

    def close(self):
        self.closed = True

    def gettimeout(self):
        return self.timeout

    def settimeout(self, timeout):
        self.timeout = timeout
        self.timeouts.append(timeout)


def _wire_session(sock):
    instance = session.Session.__new__(session.Session)
    instance._closed, instance._holds_device, instance.processes = False, False, 1
    instance._conn = SimpleNamespace(cleanup=lambda: None)
    instance._sock = sock
    allocation = session._BufferAllocation(0, 128, 1)
    instance._allocations = {0: allocation}
    instance._buffer_generations = {0: 1}
    instance.kernels = [session.SessionKernel(instance, 0, "empty", [], [])]
    return instance, session.DeviceBuffer(instance, 0, 128, _allocation=allocation)


def test_mixed_domain_requests_use_logical_process_ids():
    sock = _WireSocket(reply=struct.pack("<4i", 6, 0, 4, 1) + bytes(1))
    s, _ = _wire_session(sock)
    s._domains, s._multiple_domains, s.processes = (4, 3), True, 2
    s._capacities = {}
    for invalid in (-1, 2, True, 1.0):
        with pytest.raises(ValueError):
            s.worker_capacity_for(invalid)
    assert s.worker_capacity == 6
    with pytest.raises(RuntimeError, match="process 1"):
        s.worker_capacity_for(1)
    assert s.worker_capacities == (6, 4)
    assert s.worker_capacity_for(1) == 4
    s.buffer(128, processes=[1])
    k = s.kernels[0]
    s.pipeline([(k, 1, []), (k, 0, [])], 3)
    assert sock.sent == [
        bytes([11]),
        struct.pack("<Bi", 14, 1),
        struct.pack("<Bi", 14, 1),
        struct.pack("<BQI", 3, 128, 2),
        struct.pack("<BiiiIi10i", 13, 2, 3, 2, s.streamed_budget, 1, 1, 3, 0, 0, 0, 0, 3, 1, 0, 0),
    ]
    s.close()


def test_resident_allocation_run_and_pipeline_keep_original_frames():
    from tilelang.engine.param import KernelParam

    sock = _WireSocket(reply=struct.pack("<i", 1) + bytes(2))
    instance, _ = _wire_session(sock)
    instance.processes = 2
    kernel = session.SessionKernel(instance, 0, "read", [KernelParam("int32", [32]), KernelParam("int32", [])], [])
    buffer = instance.buffer(256).at(128)
    kernel(buffer, 7, process=1)
    assert instance.pipeline([(kernel, 1, [buffer, 7]), (kernel, 0, [buffer, instance.STEP])], 3) == session.PipelineResult(3, False)
    assert sock.sent == [
        struct.pack("<BQI", 3, 256, 3),
        struct.pack("<B11i", 1, 0, 2, 0, 1, 0, 1, 128, 3, 7, 0, 0),
        struct.pack("<B20i", 9, 2, 3, 0, 1, 2, 0, 1, 128, 3, 7, 0, 0, 0, 2, 0, 1, 128, 4, 0, 0),
    ]
    instance.close()


def test_pipeline_word_frames_and_guard_debug_events():
    from tilelang.engine.param import KernelParam

    final = struct.pack("<BBIB", 0, 0, 1, 0)
    events = struct.pack("<BBHIIiiIIii", 1, 0, 2, 0, 0, session.Session.GUARD_TAG, -1, 0, 0, session.Session.WORD_TAG, -7)
    sock = _WireSocket(struct.pack("<ii", 1, 2) + final * 2 + events + final + bytes(1))
    s, _ = _wire_session(sock)
    state = s.buffer(256).at(128, 12)
    k = session.SessionKernel(s, 0, "position", [KernelParam("int32", [])], [])
    call = (k, 0, [s.Word(state, 8)])
    flag = s.Word(state, 0)
    assert s.pipeline([call], 1) == (1, False, False)
    assert sock.sent[-1] == struct.pack("<BiiiIi9i", 13, 1, 1, 1, s.streamed_budget, 33, 2, 0, 6, 0, 0, 1, 7, 1, 136)
    assert s.pipeline([s.Stage((k, 0, [3]), when=flag)], 1) == (1, False, False)
    assert sock.sent[-1] == struct.pack("<BiiiIi12i", 13, 1, 1, 1, s.streamed_budget, 33, 2, 0, 9, 0, 0, 2, 3, 3, 0, 8, 1, 128)
    seen = []
    s.pipeline([s.Stage(call, unless=flag)], 1, debug_words=True, on_event=seen.append)
    assert sock.sent[-1] == struct.pack("<BiiiIi12i", 13, 1, 1, 1, s.streamed_budget, 97, 2, 0, 9, 0, 0, 2, 7, 1, 136, 9, 1, 128)
    assert seen == [(0, 0, 0, s.GUARD_TAG, -1), (0, 0, 0, s.WORD_TAG, -7)]
    s.pipeline([s.Stage((k, 0, [4]), ring_depth=0)], 1)
    assert sock.sent[-1] == struct.pack("<B8i", 9, 1, 1, 0, 0, 1, 3, 4, 0)
    s.close()


def test_pipeline_word_validation_before_submission():
    from tilelang.engine.param import KernelParam

    sock = _WireSocket()
    s, buf = _wire_session(sock)
    other, foreign = _wire_session(_WireSocket())
    s._domains, s._multiple_domains, s.processes = (3, 4), True, 2
    a, b = ((s.kernels[0], p, []) for p in (0, 1))
    word = s.Word(buf, 0)
    for offset in (-4, 1, 128, 1 << 32, True):
        with pytest.raises(ValueError, match="offset"):
            s.pipeline([s.Stage(a, when=s.Word(buf, offset))], 1)
    with pytest.raises(ValueError, match="offset"):
        s.pipeline([s.Stage(a, when=s.Word(buf.at(0, 7), 4))], 1)
    with pytest.raises(TypeError, match="Session.Word"):
        s.pipeline([s.Stage(a, unless=buf)], 1)
    with pytest.raises(ValueError, match="both"):
        s.pipeline([s.Stage(a, when=word, unless=word)], 1)
    with pytest.raises(ValueError, match="another session"):
        s.pipeline([s.Stage(a, when=s.Word(foreign, 0))], 1)
    with pytest.raises(ValueError, match="process 1"):
        s.pipeline([s.Stage([a, b], unless=word)], 1)
    with pytest.raises(ValueError, match="debug_words"):
        s.pipeline([a], 1, debug_words=1)
    for param in (KernelParam("int32", [1]), KernelParam("float32", [])):
        k = session.SessionKernel(s, 0, "k", [param], [])
        with pytest.raises(ValueError, match="integer scalar"):
            s.pipeline([(k, 0, [word])], 1)
    k = session.SessionKernel(s, 0, "k", [KernelParam("uint32", [])], [])
    assert s._pipeline_member(0, k, 0, [word]).words == [7, 0, 0]
    with pytest.raises(ValueError, match="process 1"):
        s.pipeline([(k, 1, [word])], 1)
    buf._allocation.streamed = True
    with pytest.raises(ValueError, match="resident"):
        s.pipeline([(k, 0, [word])], 1)
    buf._allocation.streamed = False
    buf._allocation.alive = False
    with pytest.raises(ValueError, match="no longer live"):
        s.pipeline([s.Stage(a, unless=word)], 1)
    assert not sock.sent
    s.close()
    other.close()


def test_dynamic_pipeline_frames_reuse_one_page_and_consume_complete_errors():
    cases = [(3, 2, 1), (3, 3, 1), (3, 3, 0), (0, 0, 0)]
    replies = b"".join(struct.pack("<BBIB", 0, 0, done, flags) for _, done, flags in cases)
    sock = _WireSocket(struct.pack("<iBBIB", 1, 0, 7, 1, 1) + replies + b"\0")
    s, _ = _wire_session(sock)
    s.processes = 2
    plan = [(s.kernels[0], 1, [])]
    with pytest.raises(session._KernelError):
        s.pipeline(plan, 3, dynamic=True)
    assert sock.sent[0] == struct.pack("<BQI", 3, 65536, 3)
    page = s._allocations[1]
    assert not page.streamed and page.processes == (0, 1)
    for steps, done, flags in cases:
        result = s.pipeline(plan, steps, dynamic=True)
        assert isinstance(result, session.PipelineResult)
        assert result.steps == done and result.stopped is bool(flags)
        assert sock.sent[-1] == struct.pack("<BiiiIi6i", 13, 1, steps, 1, s.streamed_budget, 33, 1, 1, 3, 0, 0, 0)
    assert s.pipeline(plan, 3) == session.PipelineResult(3, False)
    assert len(sock.sent) == 7 and sock.sent[-1] == struct.pack("<B5i", 9, 1, 3, 0, 1, 0)
    assert not sock.reply
    s.close()
    assert not page.alive


def test_dynamic_ring_with_recycling_keeps_prefix_order():
    from tilelang.engine.param import KernelParam

    sock = _WireSocket(struct.pack("<iiiBBIB", 1, 2, 3, 0, 0, 1, 1))
    s, _ = _wire_session(sock)
    s._domains, s.processes, s._multiple_domains, s._recycle_iova = (3, 4), 2, True, True
    k = session.SessionKernel(s, 0, "read", [KernelParam("int32", [32])], [])
    buf = s.buffer(4096, streamed=True)
    plan = [s.Stage((k, 0, [buf]), ring_depth=2), (k, 1, [buf])]
    assert s.pipeline(plan, 4, dynamic=True, prefetch=False) == session.PipelineResult(1, True)
    header = struct.pack("<BiiiIiiI4i", 15, 2, 4, 2, s.streamed_budget, 48, 600000, s.iova_budget, 2, 3, 2, 0)
    groups = b"".join(struct.pack("<8i", p, 6, p, 0, 1, 6, 1, 0) for p in range(2))
    assert sock.sent[-2:] == [header + groups, struct.pack("<Bi", 4, 3)]
    sock.reply = b"\0"
    s.close()


def test_dynamic_pipeline_validation_precedes_allocation():
    sock = _WireSocket(struct.pack("<i", -1))
    s, buf = _wire_session(sock)
    plan = [(s.kernels[0], 0, [])]
    with pytest.raises(ValueError, match="dynamic must be a bool"):
        s.pipeline(plan, 1, dynamic=1)
    with pytest.raises(TypeError, match="on_event"):
        s.pipeline(plan, 1, on_event=True)
    with pytest.raises(ValueError, match="control requires"):
        s.pipeline(plan, 1, dynamic=True, control=buf)
    with pytest.raises(ValueError, match="overflow"):
        s.pipeline(plan, 1 << 31, dynamic=True)
    with pytest.raises(ValueError, match="at least one stage"):
        s.pipeline([], 0, dynamic=True)
    assert not sock.sent
    with pytest.raises(RuntimeError, match="could not allocate"):
        s.pipeline(plan, 1, dynamic=True)
    assert s._schedule_id is None and not s._closed
    s.close()


@pytest.mark.parametrize(
    "frame",
    [
        b"\x00\x00",
        struct.pack("<BBIB", 1, 0, 2, 0),
        struct.pack("<BBIB", 0, 0, 3, 1),
        struct.pack("<BBIB", 0, 0, 1, 0),
        struct.pack("<BBIB", 0, 0, 2, 4),
        struct.pack("<BBIB", 0, 0, 0, 1),
        struct.pack("<BBIB", 0, session._STREAM_ERROR, 1, 1),
        struct.pack("<BBIB", 0, session._TURN_TIMEOUT, 2, 0),
        struct.pack("<BBIB", 0, 0, 1, 2),
        b"\x02",
        struct.pack("<BBH", 1, 0, 0),
        struct.pack("<BBH", 1, 0, 257),
        struct.pack("<BBHIIii", 1, 1, 1, 0, 0, 0, 0),
        struct.pack("<BBHIIii", 1, 0, 1, 2, 0, 0, 0),
        struct.pack("<BBHIIii", 1, 0, 1, 0, 1, 0, 0),
    ],
)
def test_invalid_or_unsafe_dynamic_reply_retires_session(frame):
    sock = _WireSocket(struct.pack("<i", 1) + frame)
    s, buf = _wire_session(sock)
    with pytest.raises(RuntimeError, match="DSP state unknown"):
        s.pipeline([(s.kernels[0], 0, [])], 2, dynamic=True)
    assert sock.closed and not buf._allocation.alive


def test_dynamic_callback_sends_one_cancel_and_accepts_late_flag():
    records = struct.pack("<BBHIIiiIIii", 1, 0, 2, 0, 0, -1, 2, 0, 0, 3, -4)
    sock = _WireSocket(struct.pack("<i", 1) + records * 2 + struct.pack("<BBIB", 0, 0, 1, 2))
    s, _ = _wire_session(sock)
    seen = []

    def cancel(event):
        seen.append(event)
        return "stop"

    assert s.pipeline([(s.kernels[0], 0, [])], 1, on_event=cancel) == (1, False, True)
    assert seen == [(0, 0, 0, -1, 2), (0, 0, 0, 3, -4)] * 2
    assert len(sock.sent) == 3 and sock.sent[-1] == bytes([session._OP_CANCEL])
    s.close()


@pytest.mark.parametrize("reply_kind", ["success", "kernel error", "truncated"])
def test_inline_writeback_waits_for_the_complete_success_reply(reply_kind):
    from tilelang.engine.param import KernelParam

    src, dest = torch.arange(4, dtype=torch.float32), torch.full((4,), 3.0)
    block = struct.pack("<4f", 3, 4, 5, 6).ljust(128, b"\0")
    reply = {"success": b"\0" + block * 2, "kernel error": b"\1", "truncated": b"\0" + block}[reply_kind]
    sock = _WireSocket(reply)
    instance, _ = _wire_session(sock)
    kernel = session.SessionKernel(instance, 0, "update", [KernelParam("float32", [4])] * 3, [2])
    kernel._writable = (1, 2)
    if reply_kind == "success":
        returned = kernel(src, dest)
        torch.testing.assert_close(returned, src + 3)
        torch.testing.assert_close(dest, src + 3)
        (wire,) = sock.sent
        assert struct.unpack_from("<B4i9iI", wire) == (
            session._OP_RUN,
            0,
            3,
            256,
            0,
            session._INPUT,
            128,
            0,
            session._INOUT,
            0,
            16,
            session._OUTPUT,
            128,
            0,
            256,
        )
        assert wire[-256:-240] == struct.pack("<4f", 3, 3, 3, 3)
    else:
        with pytest.raises(RuntimeError):
            kernel(src, dest)
        assert (dest == 3).all()
        assert instance._closed == (reply_kind == "truncated")
    instance.close()


def test_resident_writes_keep_large_contiguous_storage_and_preserve_byte_order():
    import numpy as np

    sock = _WireSocket(reply=b"\0" * 8)
    instance, buffer = _wire_session(sock)
    data = torch.arange(32769, dtype=torch.int32)
    size = data.numel() * data.element_size()
    buffer.nbytes = buffer._allocation.nbytes = size + 128
    buffer.write(data, 128)
    head, payload = sock.sent
    assert struct.unpack("<BiQQ", head) == (session._OP_WRITE, 0, 128, size)
    assert np.shares_memory(np.frombuffer(payload, dtype=np.int32), data.numpy())
    assert bytes(payload) == data.numpy().tobytes()

    array = np.arange(12, dtype=np.uint16).reshape(3, 4)
    for value, expected in [
        (memoryview(array[:, ::2]), array[:, ::2].tobytes()),
        (torch.from_numpy(array.T), array.T.tobytes()),
        (memoryview(array), array.tobytes()),
        (torch.ones(4, dtype=torch.bfloat16), torch.ones(4, dtype=torch.bfloat16).view(torch.int16).numpy().tobytes()),
        (b"", b""),
    ]:
        sock.sent.clear()
        buffer.write(value)
        assert sock.sent == [struct.pack("<BiQQ", session._OP_WRITE, 0, 0, len(expected)) + expected]
    with pytest.raises(ValueError, match="overrun"):
        buffer.write(data, 129)
    instance._closed = True


@pytest.mark.parametrize("failure", [TimeoutError, KeyboardInterrupt])
@pytest.mark.parametrize(
    "operation,phase",
    [
        (op, phase)
        for op in ("run", "pipeline", "write", "read", "load", "timing", "allocate", "free", "stream_free", "sequence")
        for phase in ("send", "reply")
        if (op, phase) != ("free", "reply")
    ],
)
def test_interrupted_wire_operation_invalidates_session_and_buffers(operation, phase, failure):
    # For multibyte replies, consume a prefix before failing. No future
    # allocation may mistake the missing reply's tail for a buffer ID.
    prefix = b"\0" if phase == "reply" and operation in ("read", "load", "timing", "allocate", "sequence") else b""
    sock = _WireSocket(prefix, failure("interrupted exchange"), phase == "send")
    instance, buffer = _wire_session(sock)
    kernel = instance.kernels[0]
    buffer._allocation.streamed = operation == "stream_free"
    invoke = {
        "run": lambda: kernel(),
        "pipeline": lambda: instance.pipeline([(kernel, 0, [])], 1),
        "write": lambda: buffer.write(b"test"),
        "read": lambda: buffer.read(4),
        "load": lambda: buffer.load("/model"),
        "timing": instance.last_run_seconds,
        "allocate": lambda: instance.buffer(128),
        "free": buffer.free,
        "stream_free": buffer.free,
        "sequence": lambda: instance.run_sequence([session.Run(kernel, ())]),
    }[operation]
    unknown = operation == "pipeline" and failure is TimeoutError
    with pytest.raises(failure, match="DSP state unknown.*interrupted exchange" if unknown else "interrupted exchange"):
        invoke()
    assert instance._closed and sock.closed
    assert len(sock.sent) == 1  # Do not append SHUTDOWN to an incomplete frame.
    with pytest.raises(ValueError, match="no longer live"):
        buffer.read(4)
    with pytest.raises(ValueError, match="closed"):
        instance.buffer(128)
    assert len(sock.sent) == 1


@pytest.mark.parametrize("failed", [False, True])
def test_sequence_timeout_is_scoped_and_complete_errors_keep_session(failed):
    # A complete failure has the failed Run's timing too; it leaves framing
    # intact and permits a subsequent request on the same Session.
    reply = struct.pack("<IIIIIq", 0 if failed else 1, 0 if failed else 0xFFFFFFFF, 2 if failed else 0, 0x1001 if failed else 0, 1, 7)
    reply += struct.pack("<IIq", 0, 0, 5)
    sock = _WireSocket(reply)
    instance, _ = _wire_session(sock)
    try:
        if failed:
            with pytest.raises(session.SequenceError):
                instance.run_sequence([session.Run(instance.kernels[0], ())], timeout=1800)
        else:
            assert instance.run_sequence([session.Run(instance.kernels[0], ())], timeout=1800).completed_operations == 1
        assert not instance._closed
        assert sock.timeouts == [1800, session.CALL_TIMEOUT]
        sock.reply = struct.pack("<q", 250000000)
        assert instance.last_run_seconds() == 0.25
    finally:
        instance.close()


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), None, "invalid"])
def test_invalid_sequence_timeout_sends_nothing(timeout):
    sock = _WireSocket()
    instance, _ = _wire_session(sock)
    try:
        with pytest.raises(ValueError, match="finite and positive"):
            instance.run_sequence([session.Run(instance.kernels[0], ())], timeout=timeout)
        assert not sock.sent and not instance._closed
    finally:
        instance.close()


def test_sequence_timeout_cleanup_does_not_mask_original_exception(monkeypatch):
    sock = _WireSocket(failure=KeyboardInterrupt("original interruption"))
    instance, _ = _wire_session(sock)
    calls = []

    def timeout(value):
        calls.append(value)
        if len(calls) > 1:
            raise RuntimeError("must not restore a closed socket")

    monkeypatch.setattr(sock, "settimeout", timeout)
    with pytest.raises(KeyboardInterrupt, match="original interruption"):
        instance.run_sequence([session.Run(instance.kernels[0], ())], timeout=1800)
    assert instance._closed and calls == [1800]


def test_sequence_timeout_restore_failure_preserves_complete_error(monkeypatch):
    reply = struct.pack("<IIIIIq", 0, 0, 2, 0x1001, 1, 7) + struct.pack("<IIq", 0, 0, 5)
    sock = _WireSocket(reply)
    instance, _ = _wire_session(sock)

    def timeout(value):
        if value == session.CALL_TIMEOUT:
            raise RuntimeError("timeout restore failed")

    monkeypatch.setattr(sock, "settimeout", timeout)
    with pytest.raises(session.SequenceError) as error:
        instance.run_sequence([session.Run(instance.kernels[0], ())], timeout=1800)
    assert error.value.raw_status == 0x1001
    assert instance._closed and sock.closed


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), 1e308])
def test_invalid_startup_timeout_fails_before_build(monkeypatch, timeout):
    monkeypatch.setattr(session, "write_project", lambda *a: pytest.fail("must reject before build"))
    with pytest.raises(ValueError, match="ready_timeout"):
        session.Session.of_lowered([], ready_timeout=timeout)
