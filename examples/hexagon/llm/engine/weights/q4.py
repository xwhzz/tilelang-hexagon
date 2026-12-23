"""Bundle packing for RTN and GPTQ checkpoints."""

from __future__ import annotations

import math

import torch

from ..model.config import Config
from ..model.reference import LazyWeights
from . import bundle
from .gptq import _Q4Store
from .q4_layout import BLOCK, GROUP, HEAD_ALIGNMENT, SLICE, Q4Layout
from .rtn import rtn

ZERO_GROUP_SCALE = 2.0**-14  # the smallest normal fp16


def build_tensors(c: Config, weights, q: dict | _Q4Store | None = None):
    """Pack GPTQ results `q`, or round the checkpoint to nearest as it is read.
    Only the current projection's fp16 scales wait for the codes to be written.

    LFM2-MoE adds its experts, stacked on a flattened (MoE layer, expert)
    axis: entry l * experts + e. Each expert's w2, and the dense layers'
    ffn.w2, have K-slices half an expert wide, so that the two share a
    stream block shape and a tensor-parallel rank's half is one slice."""
    if c.is_moe:
        _check_moe_layout(c, q)
    D, F, V = c.dim, c.ff, c.vocab
    conv = [i for i in range(c.layers) if not c.is_attention(i)]
    attn = list(c.attention_layers)
    tensors, quant = {}, {}
    # The disk-backed Qwen3 projections use the same format as RTN. Their
    # scales are classified during packing and both vocabulary matrices use RTN.
    eager = q is not None and not isinstance(q, _Q4Store)

    def projection(name, keys, rows, cols, width=SLICE):
        """One entry at a time (a layer, or an expert), with the rows of its parts concatenated."""
        bits, group = q[keys[0][0]][2:] if eager else (4, GROUP)
        layout = Q4Layout.projection(len(keys), rows, cols, width, bits, group)
        normal = eager and all(bundle.scales_are_normal(q[k][1].half()) for layer in keys for k in layer)
        quant[name] = {**layout.quant, "normal_scales": normal}
        scales = []

        def pack(entry):
            parts = [rtn(weights[k].float(), bits, group) if q is None else q[k] for k in entry]
            codes = torch.cat([part[0] for part in parts])
            sc = torch.cat([part[1] for part in parts])
            if name == "attn.gate":
                codes = torch.nn.functional.pad(codes, (0, 0, 0, rows - c.heads), value=2 ** (bits - 1))
                sc = torch.nn.functional.pad(sc, (0, 0, 0, rows - c.heads))
            if codes.shape != (rows, cols):
                raise ValueError(f"{name} has shape {tuple(codes.shape)}, expected {(rows, cols)}")
            levels = codes.sub_(2 ** (bits - 1))
            # An all-zero group's scale is arbitrary: the smallest normal fp16 keeps normal_scales for the prefill paths.
            zero = (levels.view(*sc.shape, group) == 0).all(-1)
            scales.append(layout.pack_scales(torch.where(zero, ZERO_GROUP_SCALE, sc)))
            return layout.pack(levels)

        def chunks():
            scales.clear()
            for entry in keys:
                yield pack(entry)
            quant[name]["normal_scales"] = all(bundle.scales_are_normal(sc) for sc in scales)

        def scale_chunks():
            yield from scales
            scales.clear()

        tensors[name] = (chunks, f"int{bits}", layout.shape, "panel")
        tensors[name + ".scale"] = (scale_chunks, "float16", layout.scale_shape, "row_major")

    def layer_keys(layers, parts):
        return [[f"model.layers.{i}.{part}.weight" for part in parts(i)] for i in layers]

    every = range(c.layers)
    dense = [i for i in every if not c.is_moe_layer(i)]
    Q, KV = c.heads * c.head_dim, c.kv_heads * c.head_dim
    if conv:
        projection("conv.in_proj", layer_keys(conv, lambda i: ["conv.in_proj"]), 3 * D, D)
    if attn:
        projection("attn.qkv", layer_keys(attn, lambda i: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]), Q + 2 * KV, D)
        if c.head_gate:
            projection("attn.gate", layer_keys(attn, lambda i: ["self_attn.gate_proj"]), math.ceil(c.heads / BLOCK) * BLOCK, D)
    projection(
        "out_proj", layer_keys(every, lambda i: ["self_attn.out_proj" if c.is_attention(i) else "conv.out_proj"]), D, Q if attn else D
    )
    if dense:
        projection("ffn.w13", layer_keys(dense, lambda i: ["feed_forward.w1", "feed_forward.w3"]), 2 * F, D)
        projection("ffn.w2", layer_keys(dense, lambda i: ["feed_forward.w2"]), D, F, c.moe.ff // 2 if c.is_moe else SLICE)
    if c.is_moe:
        experts = [f"model.layers.{i}.feed_forward.experts.{e}." for i in c.moe_layers for e in range(c.moe.experts)]
        projection("moe.w13", [[p + "w1.weight", p + "w3.weight"] for p in experts], 2 * c.moe.ff, D)
        projection("moe.w2", [[p + "w2.weight"] for p in experts], D, c.moe.ff, c.moe.ff // 2)

    head_layout = Q4Layout.head(c, q["lm_head.weight"][2] if eager else 8)
    hb, padded = head_layout.bits, head_layout.rows
    head_scale = torch.zeros(padded, dtype=torch.float16)
    embed_scale = torch.empty(V, dtype=torch.float32)

    def rows(key, bits, scale):
        if not eager:
            w = weights.stored(key) if isinstance(weights, LazyWeights) else weights[key]
        for span in head_layout.spans(0, V):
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
            yield head_layout.pack(levels)
        quant["head"]["normal_scales"] = bundle.scales_are_normal(head_scale)

    normal = eager and padded == V and bundle.scales_are_normal(q["lm_head.weight"][1].half())
    tensors["head"] = (head, f"int{hb}", head_layout.shape, "panel")
    tensors["head.scale"] = (head_scale, "float16", head_layout.scale_shape, "row_major")
    quant["head"] = {**head_layout.quant, "normal_scales": normal}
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
    if c.is_moe:
        # The router as an exact fp32 copy of its bf16 weights, and the bias as stored.
        stack("moe.router", "model.layers.{}.feed_forward.gate.weight", c.moe_layers)
        if c.moe.expert_bias:
            stack("moe.bias", "model.layers.{}.feed_forward.expert_bias", c.moe_layers)
        else:
            bias = torch.zeros(len(c.moe_layers), c.moe.experts)
            tensors["moe.bias"] = (bias, "float32", tuple(bias.shape), "row_major")
    fn = weights["model.embedding_norm.weight"].float().contiguous()
    tensors["final_norm"] = (fn, "float32", tuple(fn.shape), "row_major")
    return tensors, quant


def _check_moe_layout(c: Config, q):
    """Each expert's w2 is two K-slices of whole scale groups, and both
    expert matrices have whole row blocks."""
    m = c.moe
    if q is not None:
        raise ValueError("LFM2-MoE bundles use round to nearest (quantize.py --rtn)")
    if m.ff % (2 * GROUP) or (2 * m.ff) % BLOCK or c.dim % BLOCK:
        raise ValueError(f"LFM2-MoE Q4 needs an expert width divisible by {2 * GROUP} and a dimension divisible by {BLOCK}")
