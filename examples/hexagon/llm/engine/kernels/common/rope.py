"""Compact RoPE tables and rotation for FP16 KV attention."""

import torch
from tilelang.hexagon import language as T

from ...model.config import Config
from ...model.reference import rope_angles, rotary_pairs


class RopeLayout:
    """A row of FP32 frequencies, the active half-head pairs for each kind."""

    def __init__(self, c: Config):
        self.spans = {}
        self.width = 0
        for kind, (_, fraction) in c.rope.items():
            pairs = rotary_pairs(c.head_dim, fraction)
            if not 0 <= pairs <= c.head_dim // 2:
                raise ValueError(f"rotary fraction {fraction} exceeds the head")
            self.spans[kind] = range(self.width, self.width + pairs)
            self.width += pairs

    def shape(self, rows: int) -> tuple:
        # FastRPC buffers require storage even if every pair passes through.
        return (rows, self.width) if self.width else (1, 1)

    def nbytes(self, rows: int) -> int:
        height, width = self.shape(rows)
        return height * width * 4


def rope_tables(c: Config, max_pos: int) -> tuple:
    """Contiguous cosine and sine tables, one compact row per position."""
    layout = RopeLayout(c)
    cos = torch.empty(layout.shape(max_pos), dtype=torch.float32)
    sin = torch.empty_like(cos)
    if not layout.width:
        return cos.fill_(1), sin.zero_()
    chunk_rows = 2048
    for kind, span in layout.spans.items():
        for start in range(0, max_pos, chunk_rows):
            stop = min(start + chunk_rows, max_pos)
            angles = rope_angles(torch.arange(start, stop), c.head_dim, *c.rope[kind], active_only=True)
            cos[start:stop, span.start : span.stop] = angles.cos()
            sin[start:stop, span.start : span.stop] = angles.sin()
    return cos, sin


def rope_coefficient(table, row, lane, half: int, span: range, width: int, identity: float):
    """Load a full head-half vector from the compact row, filling inactive lanes."""
    if not len(span):
        return T.float32(identity)
    col = span.start + lane
    # Keep unused vector lanes within this row when the last kind is partial.
    if span.start + half > width:
        col = col % width
    value = table[row, col]
    return T.Select(lane < len(span), value, T.float32(identity)) if len(span) < half else value


@T.macro
def norm_rope(v, o, weight, cos, sin, span, width: int, pos, t, sq, s, HD: int, eps: float):
    """The head at v[0, o : o + HD]: RMS norm by weight(d), then RoPE at pos,
    rotating its halves."""
    for i, d in T.Parallel(1, HD):
        sq[i, d] = v[0, o + d] * v[0, o + d]
    T.reduce_sum(sq, s, dim=1)
    for i, d in T.Parallel(1, HD):
        t[i, d] = v[0, o + d] * T.rsqrt(s[0] / T.float32(HD) + T.float32(eps)) * weight(d)
    half = HD // 2
    for i, d in T.Parallel(1, HD):
        sign = T.if_then_else(d < half, T.float32(-1), T.float32(1))
        cv = rope_coefficient(cos, pos, d % half, half, span, width, 1.0)
        sv = rope_coefficient(sin, pos, d % half, half, span, width, 0.0)
        v[0, o + d] = t[i, d] * cv + sign * t[i, (d + half) % HD] * sv
