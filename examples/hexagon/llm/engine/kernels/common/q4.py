"""Q4 projection blocks shared by the decode kernels."""

from tilelang.hexagon import language as T

from .stream import gemv_block

NW = 4  # workers
DEPTH = 3  # blocks in flight per worker
BLOCK = 128  # rows per block of a 4-bit projection
HEAD_BLOCK = 64  # rows per block of the 8-bit head


@T.macro
def residual_block(b, rw, rs, k, xq, sa, acc, cols: int, slices: int, x, row0, clock=None):
    """Block b: rows row0 + (b // slices) * BLOCK, slice b % slices of the input;
    after the last slice, the rows' sums are added to the residual x."""
    gemv_block(xq, sa, rw, rs, k, acc, (b % slices) * cols, cols, 64, b % slices == 0, clock)
    if b % slices == slices - 1:
        r0 = row0 + b // slices * BLOCK
        for j in T.Parallel(BLOCK):
            x[0, r0 + j] = x[0, r0 + j] + acc[0, j]
