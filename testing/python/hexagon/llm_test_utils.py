"""Shared model fixtures, LFM parameter sets and Qwen3 header helpers."""

import math
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from tilelang.hexagon.runtime.config import domain_id, hlos

from engine.model.config import FULL, Config
from engine.model.tiny import random_weights, tiny_lfm3
from engine.weights import bundle, fp16 as convert
from engine.weights.evaluate import quantize_int16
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


@pytest.fixture
def gptq_bundle(tmp_path, monkeypatch):
    """Calibrate the tiny LFM2 on one window and check the signs after packing."""
    from safetensors.torch import save_file

    from engine.weights import gptq

    c, w, _ = tiny()
    del w["lm_head.weight"]  # tied to the embedding
    save_file(w, tmp_path / "model.safetensors")
    ids = torch.randint(c.vocab, (1024,))
    with monkeypatch.context() as patch:
        patch.setattr(Config, "from_hf", lambda _: c)
        patch.setattr(gptq, "_tokenize", lambda *_: ids)
        q = gptq.calibrate(tmp_path, "train", 1, 4, 64, 8, "cpu")
    path = str(tmp_path / "gptq.bundle")
    header = bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
    for name, info in header["quant"].items():
        if info["bits"] == 4:
            scales = bundle.read_tensor(path, header, name + ".scale")
            assert scales.min() < 0 < scales.max()
    return c, path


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


# The decode kernels route with the accurate HVX sigmoid. In hexagon-sim it is
# within 8.4e-7 (v79) and 8.9e-7 (v73) of the NumPy model's
# (engine/weights/moe.py), fp64 rounded to fp32: every fp32 in [-20, 20] at
# steps of 2^-12, to +-100 at 2^-6, and random logits.
SIGMOID_ERROR = 1e-6
# From the same logits, two experts' scores (sigmoid plus bias) can then move
# by up to twice that against each other, so experts whose scores lie closer
# than this may trade places. Logits from another arithmetic, such as a whole
# model's hidden state on the host, need a tie of their own.
ROUTE_TIE = 4e-6


# The decode's and the prefill's router logits (kernels.common.moe's HVX dot
# products, whose qf32 lanes round once) against weights.moe.router_logits,
# which rounds every step, over a logit's sum of absolute products
# sum_c |x_c r_c| (logit_error): in hexagon-sim 0 on v79 and up to 5.0e-8 on
# v73. That moves a score by far less than ROUTE_TIE.
LOGIT_ERROR = 2e-7


def logit_error(logits, want, x, router) -> float:
    """The largest difference of the device's router logits [..., E] from the
    model's `want`, each over its sum of absolute products of x [..., D] and
    router [E, D]."""
    scale = np.abs(np.asarray(x, np.float64)) @ np.abs(np.asarray(router, np.float64)).T
    return float((np.abs(np.asarray(logits, np.float64) - want) / scale).max())


def near_tie_routes(sel, ref_sel, ref_score, tie=ROUTE_TIE) -> int:
    """The number of routes sel [..., k] that differ from the model's
    ref_sel, all at near ties: each expert the device took scores, by the
    model's ref_score [..., E], within `tie` of the best expert not yet
    taken. Usually the model's 4th and 5th experts are that close. Any other
    difference fails."""
    k = np.shape(sel)[-1]
    sel, ref_sel = np.reshape(sel, (-1, k)), np.reshape(ref_sel, (-1, k))
    score = np.reshape(ref_score, (len(sel), -1)).astype(np.float64)
    differ = np.flatnonzero((sel != ref_sel).any(-1))
    for r in differ:
        free = np.ones(score.shape[1], bool)
        for e in sel[r]:
            assert free[e] and score[r, e] >= score[r, free].max() - tie, f"route {r}: {sel[r].tolist()}, the model's {ref_sel[r].tolist()}"
            free[e] = False
    return len(differ)


def rounding_rows(cols: int = 1024) -> torch.Tensor:
    """Rows of decode projection inputs [7, cols] for the int16 rounding.

    With amax 32767 of either sign the multiplier is exactly 1, so each
    product is its input: k + 0.5 and both neighbors for both signs, in
    every lane. With amax 2.896484375, fp32 rounds the product of
    0.873046875 up to 9876.5, of either sign. Then random rows at four scales.
    """
    ties = []
    for k in (0, 1, 2, 3, 7, 9876, 16383, 32765, 32766):
        tie = torch.tensor(k + 0.5)
        ties += [tie, tie.nextafter(torch.tensor(0.0)), tie.nextafter(torch.tensor(math.inf))]
    ties = torch.stack(ties)
    pattern = torch.cat([ties, -ties, torch.tensor([0.25, -0.25, -0.0])])
    exact = torch.cat([torch.tensor([32767.0]), pattern.repeat(-(-cols // len(pattern)))])[:cols]
    computed = torch.full((cols,), -0.873046875)
    computed[::2] *= -1
    computed[0] = 2.896484375
    random = torch.randn(4, cols, generator=torch.Generator().manual_seed(607)) * torch.tensor([[1e-3], [1.0], [50.0], [3e4]])
    return torch.cat([exact[None], -exact[None], computed[None], random])


def check_rounding(rows, codes, scales, *, copied_products=False):
    """Check a decode quantizer's int16 codes and scales against the host's
    (``quantize_int16``). With copied_products (v79 qfloat), a product that
    fp32 rounds up to k + 0.5 may instead round toward zero. Nothing else
    may differ."""
    want, want_scales = quantize_int16(rows)
    assert torch.equal(scales, want_scales[:, 0])
    differ = codes != want
    if copied_products:
        inv = torch.div(32767, rows.abs().amax(-1, keepdim=True).clamp_min(1e-30))
        product = rows * inv
        rounded_up = (product.abs() % 1 == 0.5) & ((rows.double() * inv.double()).abs() < product.abs())
        assert not (differ & ~rounded_up).any()
        assert torch.equal(codes[differ], want[differ] - want[differ].sign())
    else:
        assert not differ.any()
