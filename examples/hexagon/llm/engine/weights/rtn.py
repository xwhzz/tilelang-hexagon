"""Symmetric round-to-nearest quantization."""

from __future__ import annotations

import torch


def rtn(w: torch.Tensor, bits: int, group: int | None) -> tuple:
    """Symmetric round to nearest of w [N, K]: (codes u = q + 2^(bits-1),
    scales per group, bits, group)."""
    N, K = w.shape
    g = K if group is None else group
    maxq = 2**bits - 1
    v = w.view(N, K // g, g)
    scale = (2 * v.abs().amax(-1) / maxq).clamp_min(1e-8)
    u = (v / scale[..., None]).round().add(2 ** (bits - 1)).clamp(0, maxq)
    return u.view(N, K).to(torch.uint8), scale, bits, g
