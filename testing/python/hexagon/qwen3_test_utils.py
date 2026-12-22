"""Model fixtures shared by the Qwen3 decode and prefill tests."""

import math
from dataclasses import replace

import torch

from engine.weights import bundle
from engine.model.config import FULL, Config
from engine.weights.q4 import build_tensors
from engine.model.tiny import random_weights
from engine.weights.tiny_q4 import tiny_qwen3


def _header(c):
    # build_tensors reads the norms eagerly. Leave the lazy 8B panels unmaterialized.
    norms = {"model.embedding_norm.weight": torch.ones(c.dim)}
    for i in range(c.layers):
        for name in ("operator_norm", "ffn_norm", "self_attn.q_layernorm", "self_attn.k_layernorm"):
            norms[f"model.layers.{i}.{name}.weight"] = torch.ones(c.head_dim if name.startswith("self_attn") else c.dim)
    tensors, quant = build_tensors(c, norms)
    header = {}
    for name, (_, dtype, shape, layout) in tensors.items():
        header[name] = dict(dtype=dtype, shape=shape, layout=layout, nbytes=math.prod(shape) * bundle._BITS[dtype] // 8)
    return {"tensors": header, "quant": quant}


def _shapes(c):
    return {k: t["shape"] for k, t in _header(c)["tensors"].items()}


def _wide(layers):
    return Config(
        dim=4096, ff=12288, heads=32, kv_heads=8, head_dim=128, layer_types=(FULL,) * layers, vocab=151936, eps=1e-6, bos=None, tied=False
    )


def _write_model(path, wide):
    if wide:
        # Exercise the two- and six-slice reductions and the unsliced wide
        # head with one exact-width layer and a short, padded vocabulary.
        c = replace(_wide(1), vocab=1409)
        tensors, quant = build_tensors(c, random_weights(c))
    else:
        c, w, q = tiny_qwen3(vocab=3971)
        tensors, quant = build_tensors(c, w, q)
    return c, bundle.write(path, c.to_dict(), tensors, quant)
