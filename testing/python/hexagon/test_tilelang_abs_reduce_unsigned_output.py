import torch
import tilelang
from tilelang.hexagon import language as T


@T.prim_func
def row_amax(x: T.Tensor((4, 128), "int8"), out: T.Tensor((4,), "uint8")):
    with T.Kernel(1):
        a = T.alloc_shared((4, 128), "int8")
        b = T.alloc_shared((4,), "uint8")
        T.copy(x, a)
        T.reduce_absmax(a, b, dim=1)
        T.copy(b, out)


x = torch.zeros((4, 128), dtype=torch.int8)
x[:, :4] = torch.tensor([-4, 1, -2, 3], dtype=torch.int8)
k = tilelang.compile(row_amax, target="hexagon", out_idx=1)
print(k(x))
torch.testing.assert_close(k(x), x.int().abs().amax(dim=1).to(torch.uint8))
