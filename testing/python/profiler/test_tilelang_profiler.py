import tilelang
import tilelang.language as T
import pytest
import torch

from tilelang.engine.param import KernelParam
from tilelang.profiler import Profiler, TensorSupplyType


@pytest.mark.parametrize("supply_type", list(TensorSupplyType))
def test_int32_scalar_uses_host_supply(supply_type, monkeypatch):
    scalar = KernelParam.from_var(T.Var("bias", "int32"))
    buffer = KernelParam("int32", [], is_buffer=True)
    monkeypatch.setattr("tilelang.utils.device.get_current_device", lambda: "cpu")
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        value = Profiler([scalar], [], supply_type).run_once(lambda x: x)
        torch.set_rng_state(state)
        tensor = Profiler([buffer], [], supply_type).run_once(lambda x: x)
    assert type(value) is int
    assert tensor.shape == () and tensor.dtype == torch.int32
    assert value == tensor.item()


@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return gemm


@pytest.mark.perf
def test_profiler():
    kernel = matmul(1024, 1024, 1024, 128, 128, 32)

    a = torch.randn(1024, 1024).cuda().half()
    b = torch.randn(1024, 1024).cuda().half()

    c = kernel(a, b)
    ref_c = a @ b
    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)

    # benchmark
    profiler = kernel.get_profiler()

    # use cupti backend
    cupti_latency = profiler.do_bench(backend="cupti")

    # use event backend
    event_latency = profiler.do_bench(backend="event")
    print(f"cupti Latency: {cupti_latency}ms")
    print(f"event Latency: {event_latency}ms")


if __name__ == "__main__":
    tilelang.testing.main()
