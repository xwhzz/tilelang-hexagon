"""Crouton tiles and projection panels shared by the FP16 writer and the kernels."""

from typing import NamedTuple

import torch

from ..model.config import Config

TILE = 32  # a Crouton tile is TILE x TILE; a panel, TILE output channels


def crouton_weight(w: torch.Tensor) -> torch.Tensor:
    """Projections w [..., N, K] as HMX weight operands: the math [..., K, N]
    in Crouton tiles [..., N / 32, K / 32, 1024], element (k, n) of tile
    (n // 32, k // 32) at (k % 32 // 2) * 64 + n % 32 * 2 + k % 2."""
    *lead, N, K = w.shape
    d = len(lead)
    t = w.reshape(*lead, N // TILE, TILE, K // TILE, TILE // 2, 2)
    return t.permute(*range(d), d, d + 2, d + 3, d + 1, d + 4).reshape(*lead, N // TILE, K // TILE, TILE * TILE)


def from_crouton_weight(t: torch.Tensor, shape) -> torch.Tensor:
    """The projections [..., N, K] whose operands, of shape [..., K, N], are
    the Crouton tiles t (``crouton_weight``), in any shape."""
    *lead, K, N = shape
    d = len(lead)
    t = t.reshape(*lead, N // TILE, K // TILE, TILE // 2, TILE, 2)
    return t.permute(*range(d), d, d + 3, d + 1, d + 2, d + 4).reshape(*lead, N, K)


def panels(*parts: torch.Tensor) -> torch.Tensor:
    """The rows of `parts`, each [N, K], interleaved by panel: panel p of
    each part in turn."""
    N, K = parts[0].shape
    return torch.stack([p.reshape(N // TILE, TILE, K) for p in parts], 1).reshape(len(parts) * N, K)


def from_panels(t: torch.Tensor, parts: int) -> list:
    """The parts that ``panels`` interleaved into t."""
    N, K = t.shape[0] // parts, t.shape[1]
    return list(t.reshape(N // TILE, parts, TILE, K).transpose(0, 1).reshape(parts, N, K))


class QKVGroup(NamedTuple):
    """Where a KV head's parts start among its columns of attn.qkv, and how
    many it has: its query heads, its key, its value, its query heads' gates."""

    q: int
    k: int
    v: int
    gate: int
    width: int


def qkv_group(c: Config) -> QKVGroup:
    group = c.heads // c.kv_heads
    gate = (group + 2) * c.head_dim
    return QKVGroup(0, group * c.head_dim, (group + 1) * c.head_dim, gate, gate + (TILE if c.head_gate else 0))


def embedding(head: torch.Tensor, token: int, D: int) -> torch.Tensor:
    """The token's embedding [D] (fp16) from the head's Crouton tiles (any
    shape): D / 2 words, pairs of it, 128 bytes apart from word
    (token // 32) * 16 * D + token % 32 of the head."""
    words = head.reshape(-1).view(torch.int32)
    first = token // TILE * (TILE * D // 2) + token % TILE
    return words[first : first + TILE * D // 2 : TILE].contiguous().view(torch.float16)
