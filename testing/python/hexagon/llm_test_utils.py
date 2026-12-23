"""Shared model fixtures, LFM parameter sets and Qwen3 header helpers."""

import math
import os
from dataclasses import replace

import pytest
import torch

from tilelang.hexagon.runtime.config import domain_id, hlos

from engine.model.config import FULL, Config
from engine.model.tiny import random_weights, tiny_lfm3
from engine.weights import bundle, fp16 as convert
from engine.weights.q4 import build_tensors
from engine.weights.tiny_q4 import tiny, tiny_qwen3

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
FP16_SOURCE_TARGET = {"kind": "hexagon", "mcpu": "hexagonv79"}
MULTI_PROCESS = pytest.mark.skipif(
    hlos() == "android" and domain_id() != 3,
    reason="multiple DSP processes on Android require the default cDSP domain",
)

# The whole-model lowering tests pair each architecture with one of the
# cooperative settings rather than taking the full cross: their assertions
# depend on `cooperative` only, and the arch-specific lowering is checked by
# the tests of each pass (and test_fp16_kernels_lower_v73_dma_descriptors).
# The fp16 tests use the other pairing for the other model, so every (arch,
# cooperative) pair is still lowered for the fp16 kernels.
ARCH_COOPERATIVE = [("v73", False), ("v75", True), ("v79", True)]
FP16_ARCH_COOPERATIVE = [("lfm2", arch, cooperative) for arch, cooperative in ARCH_COOPERATIVE] + [
    ("lfm3", arch, not cooperative) for arch, cooperative in ARCH_COOPERATIVE
]

# Runs over DSP processes: the tiny LFM3's layers two a stage, and the tiny
# LFM2's one a stage, of which the first and the last have no attention and
# the middle one neither the embedding nor the head.
STAGES = [
    ("lfm2", 1),
    ("lfm3", 1),
    pytest.param("lfm3", 2, marks=MULTI_PROCESS),
    pytest.param("lfm2", 3, marks=MULTI_PROCESS),
]


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    c, w, q = tiny()
    tensors, quant = build_tensors(c, w, q)
    path = str(tmp_path_factory.mktemp("lfm2") / "tiny.bundle")
    config = c.to_dict()
    bundle.write(path, config, tensors, quant)
    return c, w, q, path


def word_tokenizer(directory, words: int) -> None:
    """tokenizer.json in `directory` for the words w0, w1, ... with ids 0, 1,
    .... Its special BOS <s> comes only with the special tokens."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {f"w{i}": i for i in range(words)}
    tokenizer = Tokenizer(models.WordLevel({**vocab, "<s>": words}, unk_token="w0"))
    tokenizer.add_special_tokens(["<s>"])
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", words)])
    tokenizer.save(str(directory / "tokenizer.json"))


@pytest.fixture(scope="module")
def fp16_bundle(tmp_path_factory):
    """The fp16 bundle of the tiny LFM2 or LFM3 (`fp16_bundle(model)`), written
    once for the module: each is a few hundred MB."""
    paths = {}

    def path(model: str) -> str:
        if model not in paths:
            c, w = tiny_lfm3() if model == "lfm3" else tiny()[:2]
            paths[model] = str(tmp_path_factory.mktemp(f"fp16_{model}") / f"{model}.bundle")
            bundle.write(paths[model], c.to_dict(), convert.build_tensors(c, w), {})
        return paths[model]

    return path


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
