"""Bundle packing for RTN and GPTQ checkpoints."""

from __future__ import annotations

import math

import torch
from tilelang.hexagon.intrinsics.panel import pack_panel

from ..model.config import Config
from ..model.reference import LazyWeights
from . import bundle
from .gptq import _Q4Store
from .q4_layout import BLOCK, GROUP, HEAD_ALIGNMENT, HEAD_BLOCK, SLICE, head_shape, pack_scales, projection_shape, scale_shape
from .rtn import rtn


def build_tensors(c: Config, weights, q: dict | _Q4Store | None = None):
    """Pack GPTQ results `q`, or round the checkpoint to nearest as it is read.
    Only the current projection's fp16 scales wait for the codes to be written."""
    D, F, V = c.dim, c.ff, c.vocab
    conv = [i for i in range(c.layers) if not c.is_attention(i)]
    attn = list(c.attention_layers)
    tensors, quant = {}, {}
    # The disk-backed Qwen3 projections use the same format as RTN. Their
    # scales are classified during packing and both vocabulary matrices use RTN.
    eager = q is not None and not isinstance(q, _Q4Store)

    def projection(name, layers, parts, rows, cols):
        """One layer at a time, with the rows of its parts concatenated."""
        keys = [[f"model.layers.{i}.{part}.weight" for part in parts(i)] for i in layers]
        bits, group = q[keys[0][0]][2:] if eager else (4, GROUP)
        shape = projection_shape(len(layers), rows, cols, SLICE)
        _, slices, _, width = shape
        scale_dims = scale_shape(shape, group=group)
        normal = eager and all(bundle.scales_are_normal(q[k][1].half()) for layer in keys for k in layer)
        quant[name] = {"bits": bits, "group": group, "block": BLOCK, "normal_scales": normal}
        scales = []

        def pack(layer):
            parts = [rtn(weights[k].float(), bits, group) if q is None else q[k] for k in layer]
            codes = torch.cat([part[0] for part in parts])
            sc = torch.cat([part[1] for part in parts])
            if name == "attn.gate":
                codes = torch.nn.functional.pad(codes, (0, 0, 0, rows - c.heads), value=2 ** (bits - 1))
                sc = torch.nn.functional.pad(sc, (0, 0, 0, rows - c.heads))
            if codes.shape != (rows, cols):
                raise ValueError(f"{name} has shape {tuple(codes.shape)}, expected {(rows, cols)}")
            # Signed levels, column slices outermost. The scales in each
            # block are group-major, as T.gemm_blockscaled reads them.
            levels = codes.sub_(2 ** (bits - 1)).view(rows, slices, width).transpose(0, 1)
            scales.append(pack_scales(sc, scale_dims))
            return pack_panel(levels, bits)

        def chunks():
            scales.clear()
            for layer in keys:
                yield pack(layer)
            quant[name]["normal_scales"] = all(bundle.scales_are_normal(sc) for sc in scales)

        def scale_chunks():
            yield from scales
            scales.clear()

        tensors[name] = (chunks, f"int{bits}", shape, "panel")
        tensors[name + ".scale"] = (scale_chunks, "float16", scale_dims, "row_major")

    every = range(c.layers)
    Q, KV = c.heads * c.head_dim, c.kv_heads * c.head_dim
    if conv:
        projection("conv.in_proj", conv, lambda i: ["conv.in_proj"], 3 * D, D)
    if attn:
        projection("attn.qkv", attn, lambda i: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], Q + 2 * KV, D)
        if c.head_gate:
            projection("attn.gate", attn, lambda i: ["self_attn.gate_proj"], math.ceil(c.heads / BLOCK) * BLOCK, D)
    projection("out_proj", every, lambda i: ["self_attn.out_proj" if c.is_attention(i) else "conv.out_proj"], D, Q if attn else D)
    projection("ffn.w13", every, lambda i: ["feed_forward.w1", "feed_forward.w3"], 2 * F, D)
    projection("ffn.w2", every, lambda i: ["feed_forward.w2"], D, F)

    head_dims = head_shape(c)
    padded = head_dims[2]
    hb = q["lm_head.weight"][2] if eager else 8
    head_scale = torch.zeros(padded, dtype=torch.float16)
    embed_scale = torch.empty(V, dtype=torch.float32)

    def rows(key, bits, scale):
        if not eager:
            w = weights.stored(key) if isinstance(weights, LazyWeights) else weights[key]
        for first in range(0, V, 1024):
            span = slice(first, min(first + 1024, V))
            if not eager:
                codes, sc, _, _ = rtn(w[span].float(), bits, None)
            else:
                codes, sc = q[key][0][span], q[key][1][span]
            scale[span] = sc[:, 0]
            yield (codes - 2 ** (bits - 1)).view(torch.int8)

    def head():
        for levels in rows("lm_head.weight", hb, head_scale):
            if not c.tied and len(levels) % HEAD_ALIGNMENT:
                levels = torch.nn.functional.pad(levels, (0, 0, 0, padded - V))
            yield pack_panel(levels, hb)
        quant["head"]["normal_scales"] = bundle.scales_are_normal(head_scale)

    normal = eager and padded == V and bundle.scales_are_normal(q["lm_head.weight"][1].half())
    tensors["head"] = (head, f"int{hb}", head_dims, "panel")
    tensors["head.scale"] = (head_scale, "float16", scale_shape(head_dims, HEAD_BLOCK, D), "row_major")
    quant["head"] = {"bits": hb, "group": D, "block": HEAD_BLOCK, "normal_scales": normal}
    if not c.tied:
        quant["head"]["padded_rows"] = padded
    key = "lm_head.weight" if c.tied else "model.embed_tokens.weight"
    tensors["embed"] = (lambda: rows(key, hb if c.tied else 8, embed_scale), "int8", (V, D), "row_major")
    tensors["embed.scale"] = (embed_scale, "float32", (V,), "row_major")

    def stack(name, key, layers):
        t = torch.stack([weights[key.format(i)] for i in layers]).float().contiguous()
        tensors[name] = (t, "float32", tuple(t.shape), "row_major")

    stack("op_norm", "model.layers.{}.operator_norm.weight", every)
    stack("ffn_norm", "model.layers.{}.ffn_norm.weight", every)
    if c.sandwich_norm:
        stack("post_op_norm", "model.layers.{}.post_operator_norm.weight", every)
        stack("post_ffn_norm", "model.layers.{}.post_ffn_norm.weight", every)
    if attn:
        stack("q_norm", "model.layers.{}.self_attn.q_layernorm.weight", attn)
        stack("k_norm", "model.layers.{}.self_attn.k_layernorm.weight", attn)
    if conv:
        conv_w = torch.stack([weights[f"model.layers.{i}.conv.conv.weight"][:, 0, :].t() for i in conv]).float().contiguous()
        tensors["conv"] = (conv_w, "float32", tuple(conv_w.shape), "row_major")
    fn = weights["model.embedding_norm.weight"].float().contiguous()
    tensors["final_norm"] = (fn, "float32", tuple(fn.shape), "row_major")
    return tensors, quant
