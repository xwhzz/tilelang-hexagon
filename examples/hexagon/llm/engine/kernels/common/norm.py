"""Shared RMS normalization for Q4 decode."""

from tilelang.hexagon import language as T


@T.macro
def rms_norm(src, weight, dst, sq, s, K: int, eps: float):
    """dst = src * rsqrt(mean(src^2) + eps) * weight(k), rows [1, K]."""
    for i, k in T.Parallel(1, K):
        sq[i, k] = src[i, k] * src[i, k]
    T.reduce_sum(sq, s, dim=1)
    for i, k in T.Parallel(1, K):
        dst[i, k] = src[i, k] * T.rsqrt(s[0] / T.float32(K) + T.float32(eps)) * weight(k)
