import torch
import tilelang
from tilelang.hexagon import language as T
from pathlib import Path
import tvm


@T.prim_func
def row_min(A: T.Tensor((4, 127), "int16"), B: T.Tensor((4,), "int8")):
    with T.Kernel(1):
        s = T.alloc_shared((4, 127), "int16")
        d = T.alloc_shared((4,), "int8")
        T.copy(A, s)
        T.reduce_min(s, d, dim=1)
        T.copy(d, B)


@T.prim_func
def row_max(A: T.Tensor((4, 129), "int16"), B: T.Tensor((4,), "int8")):
    with T.Kernel(1):
        s = T.alloc_shared((4, 129), "int16")
        d = T.alloc_shared((4,), "int8")
        T.copy(A, s)
        T.reduce_max(s, d, dim=1)
        T.copy(d, B)


def test_row_min():
    a = (7 + torch.arange(4)[:, None] + torch.arange(127)[None, :] % 19).short()
    kernel = tilelang.compile(row_min, target="hexagon", out_idx=[1])
    result = kernel(a)
    print(result)
    torch.testing.assert_close(result, a.amin(dim=1).to(torch.int8))


def test_row_max():
    a = -(7 + torch.arange(4)[:, None] + torch.arange(129)[None, :] % 19).short()
    kernel = tilelang.compile(row_max, target="hexagon", out_idx=[1])
    result = kernel(a)
    print(result)
    torch.testing.assert_close(result, a.amax(dim=1).to(torch.int8))


"""
def print_kernel_c_code():
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.runtime.session import lower_kernels
    target = determine_target("hexagon", return_object=True)
    ((name, source, params, _),) = lower_kernels([(row_min, [])], target=target)
    output_path = Path("/home/zzr/tilelang-hexagon/testing/python/hexagon/reduce_min_kernel.c")
    output_path.write_text(source, encoding="utf-8")
"""


def print_kernel_c_code():
    with tvm.target.Target("hexagon"):
        artifact = tilelang.lower(
            row_min,
            target="hexagon",
            enable_host_codegen=False,
            enable_device_compile=False,
        )
    output_path = Path("/home/zzr/tilelang-hexagon/testing/python/hexagon/reduce_min_kernel.c")
    output_path.write_text(artifact.kernel_source, encoding="utf-8")


# print_kernel_c_code()
# test_row_min()
test_row_max()
