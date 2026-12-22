"""The panel bundle's Q4 projections and row-scaled head.

Codes are [layer, slice, row, column]. Within each slice a block of rows
and its fp16 scales are each contiguous, so the decoder needs two DMAs.
The last two scale axes are the K group and the row within its block.
"""

import math

# Order in the decode and prefill signatures. Codes precede their scales.
PROJECTIONS = ("attn.qkv", "out_proj", "ffn.w13", "ffn.w2")
LFM_PROJECTIONS = ("conv.in_proj", *PROJECTIONS)

SLICE = 2048  # maximum projection slice width
GROUP = 64  # input columns per scale
BLOCK = 128  # output rows per projection block
HEAD_BLOCK = 64  # output rows per head block
HEAD_ALIGNMENT = 512  # vocabulary padding for the untied head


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


def pack_scales(scales, shape):
    """One layer from [rows, groups] to its blocked bundle shape."""
    _, slices, blocks, groups, block = shape
    return scales.view(blocks, block, slices, groups).permute(2, 0, 3, 1).contiguous().half()


def row_scales(scales):
    """Read the trailing [blocks, groups, block] axes as [rows, groups]."""
    return scales.transpose(-2, -1).flatten(-3, -2)
