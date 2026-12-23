"""The panel bundle's Q4 projections and row-scaled head.

Codes are [layer, slice, row, column]. Within each slice a block of rows
and its fp16 scales are each contiguous, so the decoder needs two DMAs.
The last two scale axes are the K group and the row within its block.
``Q4Layout`` describes one such tensor for the packer and the host readers.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from tilelang.hexagon.intrinsics.panel import ROWS, pack_panel

# Order in the decode and prefill signatures. Codes precede their scales.
PROJECTIONS = ("attn.qkv", "out_proj", "ffn.w13", "ffn.w2")
LFM_PROJECTIONS = ("conv.in_proj", *PROJECTIONS)

SLICE = 2048  # maximum projection slice width
GROUP = 64  # input columns per scale
BLOCK = 128  # output rows per projection block
HEAD_BLOCK = 64  # output rows per head block
HEAD_ALIGNMENT = 512  # vocabulary padding for the untied head
SPAN = 1024  # rows that the host packs or expands at a time


def projection_args(names):
    return tuple(key for name in names for key in (name, name + ".scale"))


def projection_shape(layers, rows, cols, max_width=SLICE):
    width = min(cols, max_width)
    if cols % width:  # Host reference only, e.g. Qwen3-0.6B's 3072 columns.
        width = math.gcd(cols, width)
    return layers, cols // width, rows, width


def head_shape(c):
    """One scale over all D columns, even for D > SLICE. Only the untied
    head is padded. Embedding lookups always use the real vocabulary."""
    padded = c.vocab if c.tied else -(-c.vocab // HEAD_ALIGNMENT) * HEAD_ALIGNMENT
    return 1, 1, padded, c.dim


def scale_block(cols, block=BLOCK, group=GROUP):
    return cols // group, block


def scale_shape(shape, block=BLOCK, group=GROUP):
    layers, slices, rows, cols = shape
    return layers, slices, rows // block, *scale_block(cols, block, group)


def row_scales(scales):
    """Read the trailing [blocks, groups, block] axes as [rows, groups]."""
    return scales.transpose(-2, -1).flatten(-3, -2)


def unpack_levels(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """The signed levels [..., n, cols] (int8) of whole panels, n a multiple
    of 32 rows, from their bytes [..., n, cols * bits / 8]. Unlike
    ``unpack_panel``, no step widens every weight to int64."""
    *lead, n, nbytes = packed.shape
    lane, cols = 32 // bits, nbytes * 8 // bits
    p = packed.view(torch.int8)
    if bits == 4:
        # Sign-extend each nibble, low first.
        p = torch.stack(((p << 4) >> 4, p >> 4), dim=-1)
    # A panel is 32 rows with one 32-bit lane of each row at each column block.
    p = p.reshape(*lead, n // ROWS, cols // lane, ROWS, lane).transpose(-3, -2)
    return p.reshape(*lead, n, cols)


def dequantize(levels: torch.Tensor, scales: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Levels [..., n, cols] times their scales [..., n, cols / group] in
    fp32, as [..., n, cols / group, group]. `out` is any view of that shape."""
    groups = levels.reshape(*scales.shape, -1)
    return torch.mul(groups, scales[..., None].float(), out=None if out is None else out.view_as(groups))


class Q4Layout(NamedTuple):
    """A stacked panel tensor of the bundle and its scales, as the packer
    writes them and the host readers expand them.

    Codes [layers, slices, rows, width] hold each layer's [rows, slices *
    width] signed `bits`-bit levels, a panel matrix per column slice
    (``tilelang.hexagon.intrinsics.panel``), so whole panels of a slice's
    rows are contiguous. Scales [layers, slices, rows / block, width /
    group, block] weigh `group` columns of a row, `block` rows at a time
    with the groups outermost, as ``T.gemm_blockscaled`` reads them.
    """

    layers: int
    slices: int
    rows: int
    width: int
    bits: int = 4
    group: int = GROUP
    block: int = BLOCK

    @classmethod
    def projection(cls, layers, rows, cols, max_width=SLICE, bits=4, group=GROUP) -> Q4Layout:
        """A [rows, cols] projection of each layer (``projection_shape``)."""
        return cls(*projection_shape(layers, rows, cols, max_width), bits, group)

    @classmethod
    def head(cls, c, bits: int) -> Q4Layout:
        """One scale per row of the head (``head_shape``)."""
        return cls(*head_shape(c), bits, c.dim, HEAD_BLOCK)

    @classmethod
    def of(cls, header: dict, name: str) -> Q4Layout:
        """The layout that a bundle header records for tensor `name`."""
        quant = header["quant"][name]
        return cls(*header["tensors"][name]["shape"], quant["bits"], quant["group"], quant["block"])

    @property
    def shape(self) -> tuple:
        return tuple(self[:4])

    @property
    def scale_shape(self) -> tuple:
        return scale_shape(self.shape, self.block, self.group)

    @property
    def quant(self) -> dict:
        """Bits, group and block, as the header's quantization entry starts."""
        return {"bits": self.bits, "group": self.group, "block": self.block}

    def pack(self, levels: torch.Tensor) -> torch.Tensor:
        """The bytes of signed levels [n, slices * width]: a whole layer or,
        with a single slice, any whole panels, which are contiguous."""
        return pack_panel(levels.view(len(levels), self.slices, self.width).transpose(0, 1), self.bits)

    def pack_scales(self, scales: torch.Tensor) -> torch.Tensor:
        """One layer's scales [rows, slices * width / group] in their blocked order, fp16."""
        _, slices, blocks, groups, block = self.scale_shape
        return scales.view(blocks, block, slices, groups).permute(2, 0, 3, 1).contiguous().half()

    def row_bytes(self, raw: torch.Tensor) -> torch.Tensor:
        """The codes' bytes [layers, slices, rows, width * bits / 8] (int8)."""
        return raw.view(torch.int8).view(self.layers, self.slices, self.rows, -1)

    def spans(self, start: int = 0, stop: int | None = None) -> list:
        """Rows [start, stop) in consecutive spans of at most SPAN rows."""
        stop = self.rows if stop is None else stop
        return [slice(first, min(first + SPAN, stop)) for first in range(start, stop, SPAN)]

    def expand(self, raw: torch.Tensor, start: int = 0, stop: int | None = None):
        """Yield each span of rows [start, stop) of one layer, raw [slices,
        rows, bytes] (``row_bytes``), with its levels [slices, span, width]
        (int8). start is a multiple of 32. Whole panels are unpacked."""
        for span in self.spans(start, stop):
            end = -(-span.stop // ROWS) * ROWS
            yield span, unpack_levels(raw[:, span.start : end], self.bits)[:, : span.stop - span.start]
