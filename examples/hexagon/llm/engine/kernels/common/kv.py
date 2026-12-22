"""Storage and addressing of full and sliding FP16 KV caches."""

import torch
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout

from ...model.config import SLIDING, Config
from ...weights.panels import from_crouton_weight

POS_BLOCK = 256  # KV positions per attention step
# A sliding-window layer's cache is a ring of positions: position p in row
# RING_PAD + p % ring(c) of the layer's rows. The pad, a chunk of prefill
# rows either side, takes the rows a chunk's write runs past either end of
# the ring (prefill_fp16.store_kv), which no read sees.
RING_PAD = 512
# The rows of a stage's KV cache and RoPE tables when none of its layers
# attends (make_decode): placeholders, never read.
EMPTY_ROWS = 128


def ring(c: Config) -> int:
    """The positions of a sliding-window layer's ring: a power of two at least
    its window, a prefill chunk (RING_PAD) and a block of the prefill's keys
    (prefill_fp16.KEYS, 128) apart, so that no chunk overwrites a key a row
    of it still sees."""
    need = c.window + RING_PAD + 128
    return 1 << (need - 1).bit_length()


def kv_plan(c: Config, max_pos: int, layers: range | None = None) -> tuple:
    """The KV cache's rows, [kv heads, rows, head dim] for keys and values each,
    of the attention layers among `layers` (all by default): every attention
    layer a run of them, a full-attention layer's max_pos positions or a
    sliding-window layer's ring with its pads. Returns each attention layer's
    first row and whether it is a ring, and the rows."""
    first, rings, rows = [], [], 0
    for layer in c.attention_layers:
        if layers is not None and layer not in layers:
            continue
        sliding = c.layer_types[layer] == SLIDING
        first.append(rows)
        rings.append(sliding)
        rows += ring(c) + 2 * RING_PAD if sliding else max_pos
    return first, rings, rows


def kv_block(c: Config, first: int, sliding: bool, b):
    """The cache block, POS_BLOCK rows, of the positions [b * POS_BLOCK,
    (b + 1) * POS_BLOCK) in an attention layer whose first row is `first`, a
    ring's if `sliding` (kv_row): a ring's blocks do not wrap."""
    return first // POS_BLOCK + (RING_PAD // POS_BLOCK + b % (ring(c) // POS_BLOCK) if sliding else b)


def kv_row(c: Config, first: int, sliding: bool, pos):
    """The cache row of position pos in an attention layer whose first row is
    `first`, a ring's if `sliding`."""
    return first + (RING_PAD + pos % ring(c) if sliding else pos)


def kv_positions(c: Config, max_pos: int, k_raw: bytes, v_raw: bytes, n: int, layers: range | None = None) -> list:
    """For tests: each attention layer's (among `layers`) keys and values, [kv
    heads, positions, head dim] in fp32, of the positions of [0, n) its cache
    still holds, with those positions. A ring holds the last ring(c) -
    RING_PAD of them at least: a prefill's last chunk writes its padding rows
    too, over older positions, which the window no longer sees."""
    first, rings, rows = kv_plan(c, max_pos, layers)
    KVH, HD = c.kv_heads, c.head_dim
    # The tiles of kv_layouts: keys as the weight operand [head dim, rows] of
    # q K^T, values as that of P V.
    k = from_crouton_weight(torch.frombuffer(bytearray(k_raw), dtype=torch.float16), (KVH, HD, rows))
    v = from_crouton_weight(torch.frombuffer(bytearray(v_raw), dtype=torch.float16), (KVH, rows, HD)).transpose(-1, -2)
    out = []
    for f, r in zip(first, rings):
        positions = torch.arange(max(0, n - (ring(c) - RING_PAD)) if r else 0, n)
        idx = torch.tensor([kv_row(c, f, r, int(p)) for p in positions])
        out.append((k[:, idx].float(), v[:, idx].float(), positions))
    return out


def kv_layouts(kv_k, kv_v) -> dict:
    """The KV cache's layouts, [..., positions, head_dim] each: keys as the
    weight operand of q K^T (transposed: a block of positions is its tiles of
    every head dimension, contiguous), values as that of P V (a block of
    positions is a run of tiles for each 32 head dimensions)."""
    return {kv_k: make_hmx_weight_layout(kv_k, transposed=True), kv_v: make_hmx_weight_layout(kv_v)}
