"""Quantize a checkpoint with round to nearest (RTN) or GPTQ.

    python quantize.py --model Qwen3-8B-dir --rtn --out qwen3.bundle
    python quantize.py --model Qwen3-8B-dir --calib train.txt --samples 32 --out qwen3-gptq.bundle
    python quantize.py --model LiquidAI-LFM2-1.2B-dir --out lfm2.bundle
    python quantize.py --model ... --eval lfm2.bundle --text wikitext2_test.txt

RTN reads one layer at a time, with symmetric 4-bit codes and one fp16
scale per 64 columns. Qwen3's embedding and head each have 8-bit rows.
For an untied head the panel has zero rows up to the next multiple of 512.
The reference scores just the vocabulary in the config.

Qwen3 GPTQ calibrates the projections layer by layer, keeping the same
8-bit RTN embedding and head. Use a disk-backed TMPDIR for the packed
projection codes (about 3.7 GB of scratch space for Qwen3-8B).

LFM2 also supports GPTQ, layer by layer. Its tied embedding / LM head is 8-bit, one
scale per row: 4 bits there cost about 1.4 % perplexity, 8 bits 69 MB per
token more. WikiText-2 perplexity (40 windows of 1024 tokens; bf16 16.29):

| projections | head | ppl |
|---|---|---:|
| 4-bit, groups of 64, GPTQ | 8-bit | 16.68 |
| 4-bit, groups of 128, GPTQ | 8-bit | 16.82 |
| 4-bit, groups of 64, round to nearest | 8-bit | 17.14 |

`--eval` runs the bundle through the reference model with the device's
arithmetic: its dequantized weights, and each projection's input rounded to
int16 with one scale per row, as the decode kernels do. Use --prefill for
the FP16 prefill reference or --w8a8 for token-batch integer prefill.
"""

from __future__ import annotations

import argparse
from copy import copy
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bundle  # noqa: E402
from w8a8 import SIGMOID_MIN_INPUT, backend_half_tables, projection_kinds, quantize_rows, requantize_block, validate_q4  # noqa: E402
from model import FULL, Config, LazyWeights, Model, rms_norm, rope  # noqa: E402
from tiny import rtn  # noqa: E402

from tilelang.hexagon.intrinsics.panel import pack_panel, unpack_panel  # noqa: E402

# Columns of a streamed block: a projection wider than this is stored in
# slices of SLICE columns, each block `block` rows of one slice.
SLICE = 2048
# Rows per block: 128 KB of 4-bit codes, or of the 8-bit LM head's.
BLOCK = 128
HEAD_BLOCK = 64


# ---------------------------------------------------------------------------
# GPTQ
# ---------------------------------------------------------------------------


def _scale_zero(w: torch.Tensor, bits: int):
    """Symmetric: scale per row of w [N, g], zero 2^(bits-1)."""
    maxq = 2**bits - 1
    m = torch.maximum(-w.amin(1, keepdim=True).clamp(max=0), w.amax(1, keepdim=True).clamp(min=0))
    return (2 * m / maxq).clamp_min(1e-12), float(2 ** (bits - 1))


@torch.no_grad()
def gptq(W: torch.Tensor, H: torch.Tensor, bits: int, group: int | None, blocksize: int = 128, percdamp: float = 0.01):
    """Codes [N, K] (uint8, u = q + zero) and scales [N, K / group] of W [N, K]
    for the input Hessian H [K, K]."""
    return _gptq_codes(W.clone(), _gptq_factor(H.clone(), percdamp), bits, group, blocksize)


def _gptq_factor(H, percdamp=0.01):
    """Consume one input Hessian. Share the inverse factor across its projections."""
    dead = H.diagonal() == 0
    H[dead, dead] = 1
    # Reduce a contiguous diagonal as in LFM2, without allocating a K x K identity.
    H.diagonal().add_(percdamp * torch.diag(H).mean())
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    return torch.linalg.cholesky(H, upper=True), dead


def _gptq_codes(W, factor, bits, group, blocksize=128):
    """Use W as the workspace for the block updates."""
    Hinv, dead = factor
    N, K = W.shape
    W[:, dead] = 0
    g = K if group is None else group
    maxq = 2**bits - 1
    codes = torch.zeros(N, K, dtype=torch.uint8)
    scales = torch.zeros(N, K // g)
    scale = zero = None
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % g == 0:
                # The group's weights as GPTQ has updated them so far.
                span = W1[:, i : i + g] if g <= blocksize else torch.cat([W1[:, i:], W[:, i2 : col + g]], 1)
                scale, zero = _scale_zero(span, bits)
                scales[:, col // g] = scale[:, 0]
            w = W1[:, i : i + 1]
            q = (w / scale).round().add(zero).clamp(0, maxq)
            codes[:, col] = q[:, 0].to(torch.uint8)
            err = (w - (q - zero) * scale) / Hinv1[i, i]
            W1[:, i:] -= err @ Hinv1[i : i + 1, i:]
            Err1[:, i : i + 1] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return codes, scales


def _tokenize(model_dir, text):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    return torch.tensor(tok.encode(Path(text).read_text(), add_special_tokens=False).ids)


class _Q4Store:
    """Calibration produces layers, the bundle consumes projections. Spool
    two codes per byte and the fp16 scales. Keep only the index resident."""

    def __init__(self):
        self.file = tempfile.TemporaryFile()
        self.index = {}

    def close(self):
        self.file.close()

    def put(self, name, codes, scales):
        packed = codes[:, ::2] | (codes[:, 1::2] << 4)
        self.index[name] = self.file.tell(), codes.shape
        self.file.write(memoryview(packed.numpy()))
        self.file.write(memoryview(scales.view(torch.uint8).numpy()))

    def __getitem__(self, name):
        offset, (rows, cols) = self.index[name]
        self.file.seek(offset)
        packed = torch.empty(rows, cols // 2, dtype=torch.uint8)
        scales = torch.empty(rows, cols // 64, dtype=torch.float16)
        for tensor in (packed, scales):
            if self.file.readinto(memoryview(tensor.view(torch.uint8).numpy())) != tensor.nbytes:
                raise EOFError(f"incomplete GPTQ data for {name}")
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
        return codes, scales, 4, 64


class _CalibrationLayer(Model):
    """Collect input Hessians on the first pass. Keep calibration's conv1d,
    fp32 angles and causal SDPA rounding."""

    hessians = None

    def linear(self, name, x):
        if self.hessians is not None and name in self.hessians:
            if self.c.model_type == "qwen3":
                a = x.float().cpu()
                self.hessians[name].addmm_(a.t(), a)
            else:
                self.hessians[name].add_((x.t() @ x).cpu())
        return super().linear(name, x)

    def _conv(self, layer, x, state):
        p = f"model.layers.{layer}.conv."
        b, gate, v = self.linear(p + "in_proj.weight", x).t().chunk(3)
        y = torch.nn.functional.conv1d((b * v)[None], self.w[p + "conv.weight"], padding=self.c.conv_taps - 1, groups=self.c.dim)
        return self.linear(p + "out_proj.weight", (gate * y[0, :, : len(x)]).t().contiguous()), state

    def _attention(self, layer, x, k_cache, v_cache, pos):
        p = f"model.layers.{layer}.self_attn."
        d = self.c.head_dim
        inv = 1.0 / (self.c.rope[FULL][0] ** (torch.arange(0, d, 2).float() / d))
        angles = torch.arange(len(x), device=x.device).float()[:, None] * inv.to(x.device)

        def project(name):
            y = self.linear(p + name + "_proj.weight", x).view(len(x), -1, d).transpose(0, 1)
            if name != "v":
                y = rope(self.normalize(y, self.w[p + name + "_layernorm.weight"], self.c.eps), angles)
            return y[None]

        y = torch.nn.functional.scaled_dot_product_attention(project("q"), project("k"), project("v"), is_causal=True, enable_gqa=True)
        return self.linear(p + "out_proj.weight", y[0].transpose(0, 1).reshape(len(x), -1)), k_cache, v_cache


def _projection_groups(c, i):
    """Weights with identical input activations, in execution order."""
    if c.is_attention(i):
        groups = (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("self_attn.out_proj",))
    else:
        groups = (("conv.in_proj",), ("conv.out_proj",))
    groups += (("feed_forward.w1", "feed_forward.w3"), ("feed_forward.w2",))
    return [[f"model.layers.{i}.{part}.weight" for part in parts] for parts in groups]


def _quantize_layer(layer, groups, count, bits, group, out, device):
    for names in groups:
        # Pop each Hessian before factorizing it. The 8B down projection's
        # 12288 x 12288 fp32 matrix alone takes 576 MiB.
        factor = _gptq_factor(layer.hessians.pop(names[0]).mul_(2).div_(count))
        for name in names:
            codes, scales = _gptq_codes(layer.w.pop(name).cpu(), factor, bits, group)
            if isinstance(out, _Q4Store):
                scales = scales.half()  # propagate the bundle's scales
                out.put(name, codes, scales)
            else:
                out[name] = (codes, scales, bits, group)
            levels = codes.float().sub_(2 ** (bits - 1))
            levels.view(*scales.shape, group).mul_(scales.unsqueeze(-1))
            layer.w[name] = levels.to(device)
        del factor


def _calibration_inputs(c, weights, model_dir, text, nsamples, device):
    ids = _tokenize(model_dir, text)
    step = 1024 if c.bos is None else 1023
    samples = min(nsamples, len(ids) // step)
    if samples <= 0:
        raise ValueError(f"calibration needs at least one window of {step} text tokens")
    model = Model(c, weights)
    hs = []
    qwen = c.model_type == "qwen3"
    for x in ids[: samples * step].view(samples, step):
        if c.bos is not None:
            x = torch.cat([torch.tensor([c.bos]), x])
        h = model.embed(x)
        if qwen:
            # Look up only the sampled rows, with the same RTN as the bundle.
            codes, scale, _, _ = rtn(h, 8, None)
            h = (codes.float() - 128) * scale
        hs.append(h.bfloat16() if qwen else h.to(device))
    return hs


@torch.no_grad()
def calibrate(model_dir: str, text: str, nsamples: int, bits: int, group: int, head_bits: int, device: str):
    """GPTQ each layer against the outputs of the quantized layers before it.
    Close the disk-backed Qwen3 result after bundle.write consumes it.
    """
    c = Config.from_hf(model_dir)
    qwen = c.model_type == "qwen3"
    if qwen and (bits, group, head_bits) != (4, 64, 8):
        raise ValueError("Qwen3 GPTQ uses --bits 4 --group 64 --head-bits 8")
    weights = LazyWeights(model_dir)
    hs = _calibration_inputs(c, weights, model_dir, text, nsamples, device)
    count = sum(len(h) for h in hs)
    print(f"calibrating {c.layers} layers with {len(hs)} windows ({count} tokens)", flush=True)
    out = _Q4Store() if qwen else {}
    t0 = time.time()
    for i in range(c.layers):
        prefix = f"model.layers.{i}."
        layer = _CalibrationLayer(c, {name: weights[name].to(device) for name in weights if name.startswith(prefix)})
        groups = _projection_groups(c, i)
        layer.hessians = {}
        for name, *_ in groups:
            width = layer.w[name].shape[1]
            layer.hessians[name] = torch.zeros(width, width, dtype=torch.float32)
        for h in hs:
            layer._layer(i, h.to(device, torch.float32), layer.new_state(i), 0)
        _quantize_layer(layer, groups, count, bits, group, out, device)
        layer.hessians = None
        # Replace each window in place, returning it to its storage dtype
        # (CPU bf16 for Qwen3). The RTN head needs no calibration inputs.
        if not qwen or i + 1 < c.layers:
            for j, h in enumerate(hs):
                hs[j] = layer._layer(i, h.to(device, torch.float32), layer.new_state(i), 0).to(h)
        del layer
        print(f"layer {i} quantized ({time.time() - t0:.0f} s)", flush=True)

    if qwen:
        return out

    norm = weights["model.embedding_norm.weight"].to(device)
    H = 0
    for h in hs:
        x = rms_norm(h, norm, c.eps)
        H = H + (x.t() @ x).cpu()
    codes, scales = gptq(weights["lm_head.weight"], 2 * H / count, head_bits, None)
    out["lm_head.weight"] = (codes, scales, head_bits, None)
    return out


# ---------------------------------------------------------------------------
# The bundle
# ---------------------------------------------------------------------------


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
        bits, group = q[keys[0][0]][2:] if eager else (4, 64)
        width = min(cols, SLICE)
        if cols % width:  # Host reference only, e.g. Qwen3-0.6B's 3072 columns.
            width = math.gcd(cols, width)
        slices = cols // width
        shape = (len(layers), slices, rows, width)
        scale_shape = (len(layers), slices, rows // BLOCK, width // group, BLOCK)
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
            sc = sc.view(rows // BLOCK, BLOCK, slices, width // group).permute(2, 0, 3, 1).contiguous().half()
            scales.append(sc)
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
        tensors[name + ".scale"] = (scale_chunks, "float16", scale_shape, "row_major")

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

    # A head row has one scale over all D columns, including when D > SLICE.
    # Only the panel head is padded. Lookups address the original V rows.
    padded = V if c.tied else math.ceil(V / 512) * 512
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
            if not c.tied and len(levels) % 512:
                levels = torch.nn.functional.pad(levels, (0, 0, 0, padded - V))
            yield pack_panel(levels, hb)
        quant["head"]["normal_scales"] = bundle.scales_are_normal(head_scale)

    normal = eager and padded == V and bundle.scales_are_normal(q["lm_head.weight"][1].half())
    tensors["head"] = (head, f"int{hb}", (1, 1, padded, D), "panel")
    tensors["head.scale"] = (head_scale, "float16", (1, 1, padded // HEAD_BLOCK, 1, HEAD_BLOCK), "row_major")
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


class PrefillProjection:
    """One layer, in K slices as streamed on the DSP. Dequantize only the active slice."""

    def __init__(self, codes, scales, kind, packed_q4=None, shifts=None):
        self.codes, self.scales = codes, scales  # [S, N, C], [S, N, groups] or [S, N]
        self.kind, self.packed_q4, self.shifts = kind, packed_q4, shifts

    def __getitem__(self, rows):
        packed = tuple(t[:, rows] for t in self.packed_q4) if self.packed_q4 else None
        return PrefillProjection(
            self.codes[:, rows], self.scales[:, rows], self.kind, packed, self.shifts[:, rows] if self.shifts is not None else None
        )

    def linear(self, x, *, decode=False, residual=None, half_panels=None):
        width = self.codes.shape[-1]
        sum_parts = self.shifts is not None and self.kind == "ffn.w2" and residual is not None and not decode
        y = None if sum_parts else residual
        for i, a in enumerate(x.split(width, dim=-1)):
            w, scales = self.codes[i], self.scales[i]
            if self.packed_q4 and not decode:
                hidden = self.kind in ("out_proj", "ffn.w2")
                if hidden:
                    a = a.half().float()  # shared hid is fp16
                q, sa = quantize_rows(a.numpy(), token_batch=self.shifts is not None, hidden=hidden)
                # 1024 * 127**2 < 2**24: every FP32 partial dot is integral
                # and exact. Combine the panels in int32 before rescaling.
                signed = torch.from_numpy(q).float() - 128
                dots = (a0 @ w0.float().t() for a0, w0 in zip(signed.split(1024, -1), w.split(1024, -1)))
                acc = sum(dot.to(torch.int32) for dot in dots)
                if self.shifts is not None:
                    p = self.shifts[i]
                    step = 1 << p
                    acc = ((acc + (step >> 1)) >> p).to(torch.int16)
                    scales = scales * step
                row_scale = torch.from_numpy(sa)
                part = acc.float() * row_scale * scales
                if half_panels is not None:
                    full = len(sa) // 64 * 64
                    rows = (row_scale[:full].view(-1, 64) >= 2**-14) & (row_scale[:full].view(-1, 64) <= 1)
                    rows = rows.all(1).repeat_interleave(64)
                    cols = half_panels.repeat_interleave(64)
                    if rows.any() and cols.any():
                        active = acc[:full][rows][:, cols].half() * row_scale[:full][rows].half() * scales[cols].half()
                        part[torch.where(rows)[0][:, None], torch.where(cols)[0]] = active.float()
            else:
                if self.packed_q4:
                    raw, groups = self.packed_q4
                    w = unpack_panel(raw[i], w.shape, 4, True)
                    scales = groups[i]
                weight = (w.reshape(*scales.shape, -1).float() * scales.float().unsqueeze(-1)).reshape_as(w)
                # FP16 HMX stores a binary16 output tile before the FP32 epilogue.
                part = a @ weight.t() if decode else (a.half().float() @ weight.half().float().t()).half().float()
            y = part if y is None else y + part
        return residual + y if sum_parts else y


def _prefill_weights(path, header, name, integer, narrow=False, layer=None):
    """Unpack a bounded number of rows at a time, including the large tied head."""
    info = header["quant"][name]
    layers, slices, rows, width = header["tensors"][name]["shape"]
    bits, group = info["bits"], info["group"]
    # Select a layer before transposing group scales or expanding any codes.
    raw = bundle.map_tensor(path, header, name).reshape(layers, slices, rows, -1)
    scales = bundle.map_tensor(path, header, name + ".scale")
    if layer is not None:
        raw, scales = raw[layer : layer + 1], scales[layer : layer + 1]
        layers = 1
    scales = scales.transpose(3, 4).reshape(layers, slices, rows, width // group)
    result = []
    for l in range(layers):
        codes = torch.empty((slices, rows, width), dtype=torch.int8)
        sw = torch.empty((slices, rows)) if integer else scales[l]
        shifts = torch.empty((slices, rows), dtype=torch.int32) if integer and narrow else None
        for i in range(slices):
            for j in range(0, rows, 1024):
                span = slice(j, min(j + 1024, rows))
                q = unpack_panel(raw[l, i, span], (span.stop - j, width), bits, True).to(torch.int8)
                if integer:
                    qw, scale = requantize_block(q.numpy(), scales[l, i, span].numpy(), token_batch=narrow)
                    q = torch.from_numpy(qw)
                    sw[i, span] = torch.from_numpy(scale)
                    if shifts is not None:
                        bound = q.int().abs().sum(-1) * 128
                        shifts[i, span] = (torch.frexp(bound.double()).exponent - 15).clamp_min(0)
                codes[i, span] = q
        if name == "head":
            result.append(codes[0].float() * sw[0].float())
        else:
            result.append(PrefillProjection(codes, sw, name, (raw[l], scales[l]) if integer else None, shifts))
    return result


class _DecodeModel(Model):
    @staticmethod
    def _round_input(x):
        s = x.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 32767
        return (x / s).round() * s

    def linear(self, name, x):
        a = self._round_input(x)
        w = self.w[name]
        return w.linear(a, decode=True) if isinstance(w, PrefillProjection) else a @ w.t()


def _layer_weights(c, i, projection, tensor):
    """Unstack layer i. Attention and conv tensors each count their own layers."""
    p = f"model.layers.{i}."
    w = {}
    ai = sum(c.is_attention(j) for j in range(i))
    if c.is_attention(i):
        q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
        qkv = projection("attn.qkv", ai)
        a = p + "self_attn."
        w[a + "q_proj.weight"], w[a + "k_proj.weight"], w[a + "v_proj.weight"] = qkv[:q], qkv[q : q + k], qkv[q + k :]
        w[a + "q_layernorm.weight"] = tensor("q_norm")[ai]
        w[a + "k_layernorm.weight"] = tensor("k_norm")[ai]
        if c.head_gate:
            w[a + "gate_proj.weight"] = projection("attn.gate", ai)[: c.heads]
    else:
        w[p + "conv.in_proj.weight"] = projection("conv.in_proj", i - ai)
        w[p + "conv.conv.weight"] = tensor("conv")[i - ai].t()[:, None, :]
    w[p + ("self_attn" if c.is_attention(i) else "conv") + ".out_proj.weight"] = projection("out_proj", i)
    w13 = projection("ffn.w13", i)
    w[p + "feed_forward.w1.weight"], w[p + "feed_forward.w3.weight"] = w13[: c.ff], w13[c.ff :]
    w[p + "feed_forward.w2.weight"] = projection("ffn.w2", i)
    w[p + "operator_norm.weight"] = tensor("op_norm")[i]
    w[p + "ffn_norm.weight"] = tensor("ffn_norm")[i]
    if c.sandwich_norm:
        w[p + "post_operator_norm.weight"] = tensor("post_op_norm")[i]
        w[p + "post_ffn_norm.weight"] = tensor("post_ffn_norm")[i]
    return w


class StreamedBundleModel(_DecodeModel):
    """Bundle decode arithmetic with just the current layer in fp32."""

    def __init__(self, path: str):
        self.path = path
        self.header = bundle.read_header(path)
        super().__init__(Config.from_dict(self.header["config"]), {"model.embedding_norm.weight": self._tensor("final_norm")})

    def _tensor(self, name):
        return bundle.map_tensor(self.path, self.header, name)

    def embed(self, tokens):
        return self._tensor("embed")[tokens].float() * self._tensor("embed.scale")[tokens, None]

    def _projection(self, name, layer, rows=None):
        """Expand panels a row block at a time. Keeping levels in int8 here
        avoids an int64 temporary for every weight at every decode step."""
        info = self.header["quant"][name]
        bits, group = info["bits"], info["group"]
        layers, slices, n, width = self.header["tensors"][name]["shape"]
        raw = self._tensor(name).view(torch.int8).view(layers, slices, n, -1)[layer]
        scales = self._tensor(name + ".scale")[layer].transpose(2, 3).reshape(slices, n, width // group)
        start, end = (0, n) if rows is None else (rows.start, rows.stop)
        weight = torch.empty(end - start, slices, width)
        lane = 32 // bits
        for first in range(start, end, 1024):
            stop = min(first + 1024, n)
            count = min(stop, end) - first
            p = raw[:, first:stop]
            if bits == 4:
                # Sign-extend each nibble, low first. A panel is 32 rows
                # with one 32-bit lane of each row at each column block.
                p = torch.stack(((p << 4) >> 4, p >> 4), dim=-1)
            panels = p.reshape(slices, -1, width // lane, 32, lane).transpose(2, 3)
            codes = panels.reshape(slices, stop - first, width)[:, :count]
            groups = codes.reshape(slices, count, width // group, group)
            out = weight[first - start : first - start + count].transpose(0, 1)
            torch.mul(groups, scales[:, first : first + count, :, None].float(), out=out.view_as(groups))
        return weight.flatten(1)

    def _for_layer(self, layer):
        return _DecodeModel(self.c, _layer_weights(self.c, layer, self._projection, self._tensor))

    def logits(self, x):
        h = rms_norm(x, self.w["model.embedding_norm.weight"], self.c.eps)
        return self._head(self._round_input(h), lambda rows: self._projection("head", 0, rows))


class BundleModel(_DecodeModel):
    """The reference model on a bundle, with the device's arithmetic."""

    def __init__(self, path: str, *, prefill_int8=None, token_batch=False, arch="v79"):
        header = bundle.read_header(path)
        c = Config.from_dict(header["config"])
        self.header = header
        self.half_math = backend_half_tables(arch) if token_batch else None
        if token_batch:
            prefill_int8 = "all"
        self.prefill_int8 = None if prefill_int8 is None else projection_kinds(prefill_int8)
        if self.prefill_int8 is not None:
            validate_q4(header, c)
        w = {}

        def dequant(name):
            if self.prefill_int8 is not None:
                return _prefill_weights(path, header, name, name in self.prefill_int8, narrow=token_batch)
            t = header["tensors"][name]
            qinfo = header["quant"][name]
            L, S, N, C = t["shape"]
            codes = unpack_panel(bundle.read_tensor(path, header, name), t["shape"], qinfo["bits"], True).float()
            s = bundle.read_tensor(path, header, name + ".scale").float()  # [L, S, nb, C / group, block]
            s = s.transpose(3, 4).reshape(L, S, N, C // qinfo["group"]).repeat_interleave(qinfo["group"], -1)
            return (codes * s).transpose(1, 2).reshape(L, N, S * C)

        matrices = {name: dequant(name) for name in header["quant"]}

        def projection(name, layer):
            return matrices[name][layer]

        def tensor(name):
            return bundle.read_tensor(path, header, name)

        for i in range(c.layers):
            w.update(_layer_weights(c, i, projection, tensor))
        w["lm_head.weight"] = projection("head", 0)[: c.vocab]
        embed = bundle.read_tensor(path, header, "embed").float()
        w["model.embed_tokens.weight"] = embed * bundle.read_tensor(path, header, "embed.scale")[:, None]
        w["model.embedding_norm.weight"] = bundle.read_tensor(path, header, "final_norm")
        super().__init__(c, w)
        self.decode_model = _DecodeModel(c, w)

    def normalize(self, x, weight, eps):
        if self.half_math is None:
            return super().normalize(x, weight, eps)
        # The fast FP32 rsqrt seed and its two Newton refinements.
        var = x.square().mean(-1, keepdim=True) + eps
        inv = (0x5F3759DF - (var.view(torch.int32) >> 1)).view(torch.float32)
        for _ in range(2):
            inv = inv * (1.5 - (0.5 * var) * inv.square())
        return x * inv * weight

    def decode(self, token, state):
        return self.decode_model.decode(token, state)

    def generate(self, tokens, n):
        if self.prefill_int8 is None:
            return super().generate(tokens, n)
        # Decoder.stream leaves the last prompt token for the unmodified decode.
        state = self.new_state()
        if len(tokens) > 1:
            self.run(tokens[:-1], state)
        token, out = int(tokens[-1]), []
        for _ in range(n):
            token = int(self.decode(token, state).argmax())
            out.append(token)
            if token == self.c.eos:
                break
        return out

    def _attention_values(self, q, k, v, mask):
        if self.prefill_int8 is None:
            return super()._attention_values(q, k, v, mask)
        # Match the prefill's binary16 HMX stores, including one P @ V
        # result per key block. Online rescaling and the row sums stay FP32.
        q = (q * (math.log2(math.e) / math.sqrt(self.c.head_dim))).half().float()
        if self.half_math is not None:
            # Each 128-query job fetches only its visible prefix of 128-key blocks.
            pos = k.shape[1] - q.shape[1]
            rows = []
            for first in range(0, q.shape[1], 128):
                stop = min(first + 128, q.shape[1])
                end = min(k.shape[1], (pos + stop + 127) // 128 * 128)
                rows.append(self._flash(q[:, first:stop], k[:, :end], v[:, :end], mask[first:stop, :end]))
            return torch.cat(rows, dim=1)
        return self._flash(q, k, v, mask)

    def _flash(self, q, k, v, mask):
        maximum = q.new_full((*q.shape[:-1], 1), -3e38)
        denom = torch.zeros_like(maximum)
        out = torch.zeros_like(q)
        for first in range(0, k.shape[1], 128):
            cols = slice(first, first + 128)
            scores = (q @ k[:, cols].half().float().transpose(1, 2)).half()
            scores.masked_fill_(mask[:, cols], -65504.0)
            next_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            delta_max = maximum - next_max
            if self.half_math is None:
                alpha = torch.exp2(delta_max)
            else:
                x = delta_max.clamp(-126.0, 126.0)
                exponent = (x + 128.5).int() - 128
                f = x - exponent
                poly = ((0.0551716045 * f + 0.2426111173) * f + 0.6932609974) * f + 0.9999280741
                alpha = torch.ldexp(poly, exponent)
            delta = scores - next_max.half()
            prob = (torch.exp2(delta) if self.half_math is None else self._half_lookup(1, delta)).float()
            denom = denom * alpha + prob.sum(-1, keepdim=True)
            out = out * alpha + (prob @ v[:, cols].half().float()).half().float()
            maximum = next_max
        if self.half_math is None:
            return out / denom
        # The final row scaling uses the backend's two-step fast reciprocal.
        inv = (0x7EF127EA - denom.view(torch.int32)).view(torch.float32)
        for _ in range(2):
            inv = inv * (2 - denom * inv)
        return out * inv

    def _half_lookup(self, op, x):
        return self.half_math[op][x.contiguous().view(torch.int16).int() & 65535]

    def _layer(self, layer, x, state, slot):
        if self.c.model_type != "qwen3" or self.half_math is None:
            return super()._layer(layer, x, state, slot)
        p = f"model.layers.{layer}."
        h = self.normalize(x, self.w[p + "operator_norm.weight"], self.c.eps)
        out, k, v = self._attention_inputs(layer, h, state.k[slot], state.v[slot], state.pos)
        state.k[slot], state.v[slot] = k.half().float(), v.half().float()
        # The O epilogue starts with the residual, before either K slice.
        x = self.w[p + "self_attn.out_proj.weight"].linear(out, residual=x)
        return self._add_ffn(layer, self.normalize(x, self.w[p + "ffn_norm.weight"], self.c.eps), x)

    def _add_ffn(self, layer, x, residual):
        if self.prefill_int8 is None:
            return super()._add_ffn(layer, x, residual)
        p = f"model.layers.{layer}.feed_forward."
        w1, w3 = self.w[p + "w1.weight"], self.w[p + "w3.weight"]
        panels = None
        if self.half_math is not None and self.c.model_type == "lfm2" and len(w1.scales) == 1:

            def safe_weights(w):
                scale = (w.scales[0] * (1 << w.shifts[0])).view(-1, 64)
                return ((scale >= 2**-14) & (scale <= 1)).all(1)

            panels = safe_weights(w1) & safe_weights(w3)
        gate = w1.linear(x, half_panels=panels).half()
        up = w3.linear(x, half_panels=panels).half()
        # Token-batch down sums the FP32 slices before adding the residual.
        sigmoid = gate.sigmoid() if self.half_math is None else self._half_lookup(0, gate)
        if self.c.model_type == "qwen3" and self.half_math is not None:
            sigmoid = sigmoid.masked_fill(gate < SIGMOID_MIN_INPUT, 0)
        return self.w[p + "w2.weight"].linear((gate * sigmoid * up).float(), residual=residual)

    def linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.w[name], PrefillProjection):
            return self.w[name].linear(x)
        return super().linear(name, x)


class StreamedW8A8Model(BundleModel):
    """Qwen3 token-batch arithmetic, holding one layer of converted int8 panels.

    The head and single-token continuation use the streamed decode reference.
    """

    def __init__(self, path, *, arch="v79"):
        self.decode_model = StreamedBundleModel(path)
        self.header = self.decode_model.header
        validate_q4(self.header, self.decode_model.c)
        if self.decode_model.c.model_type != "qwen3":
            raise ValueError("use BundleModel for tied LFM2 bundles")
        self.prefill_int8 = projection_kinds("all")
        self.half_math = backend_half_tables(arch)
        Model.__init__(self, self.decode_model.c, {})

    def embed(self, tokens):
        return self.decode_model.embed(tokens)

    def logits(self, x):
        return self.decode_model.logits(x)

    def _for_layer(self, layer):
        def projection(name, i):
            return _prefill_weights(self.decode_model.path, self.header, name, True, narrow=True, layer=i)[0]

        block = copy(self)
        block.w = _layer_weights(self.c, layer, projection, self.decode_model._tensor)
        return block


def perplexity(model: Model, ids: torch.Tensor, bos: int | None, nwin: int) -> float:
    """Score positions 1..1023 of each window. Position zero is BOS when
    the tokenizer adds one, otherwise the first token of the text."""
    step = 1024 if bos is None else 1023
    windows = list(ids[: max(0, min(nwin, len(ids) // step)) * step].view(-1, step))
    if not windows:
        raise ValueError(f"perplexity needs at least one window of {step} text tokens")
    if bos is not None:
        windows = [torch.cat([torch.tensor([bos]), x]) for x in windows]
    nll, count = 0.0, 0
    hidden = model.layer_major(windows)
    for x, h in zip(windows, hidden):
        logits = model.logits(h[:-1])
        nll += torch.nn.functional.cross_entropy(logits, x[1:], reduction="sum").item()
        count += len(x) - 1
        del logits
    return math.exp(nll / count)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="the checkpoint directory (safetensors + config.json)")
    p.add_argument("--out", help="write the bundle here")
    p.add_argument("--rtn", action="store_true", help="round to nearest, 4-bit groups of 64 and 8-bit embedding and head")
    p.add_argument("--calib", help="calibration text (default: WikiText-2 train)")
    p.add_argument("--samples", type=int, default=64, help="calibration windows of 1024 tokens")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group", type=int, default=64)
    p.add_argument("--head-bits", type=int, default=8)
    p.add_argument("--eval", help="measure the perplexity of this bundle")
    p.add_argument("--text", help="evaluation text (default: WikiText-2 test)")
    p.add_argument("--windows", type=int, default=40)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--prefill", action="store_true", help="evaluate fp16 prefill projection arithmetic")
    p.add_argument("--w8a8", action="store_true", help="evaluate the token-batch int16-output prefill")
    p.add_argument("--arch", choices=("v73", "v75", "v79"), default="v79", help="backend half math for --w8a8")
    args = p.parse_args()
    if (args.prefill or args.w8a8) and not args.eval:
        p.error("--prefill and --w8a8 require --eval")

    if args.rtn and (args.bits, args.group, args.head_bits) != (4, 64, 8):
        p.error("--rtn uses --bits 4 --group 64 --head-bits 8")
    if args.out:
        c = Config.from_hf(args.model)
        q = None
        if not args.rtn:
            if c.model_type not in ("lfm2", "qwen3"):
                p.error("GPTQ is for LFM2 and Qwen3. Use --rtn for this checkpoint.")
            q = calibrate(args.model, args.calib or _wikitext("train"), args.samples, args.bits, args.group, args.head_bits, args.device)
        try:
            tensors, quant = build_tensors(c, LazyWeights(args.model), q)
            bundle.write(args.out, c.to_dict(), tensors, quant)
        finally:
            if isinstance(q, _Q4Store):
                q.close()
        print(f"wrote {args.out}: {os.path.getsize(args.out) / 1e6:.0f} MB")
    if args.eval:
        ids = _tokenize(args.model, args.text or _wikitext("test"))
        if args.prefill or args.w8a8:
            if Config.from_dict(bundle.read_header(args.eval)["config"]).model_type == "qwen3":
                if args.prefill:
                    p.error("Qwen3 supports --w8a8 or streamed decode evaluation")
                model = StreamedW8A8Model(args.eval, arch=args.arch)
            else:
                model = BundleModel(args.eval, prefill_int8=frozenset(), token_batch=args.w8a8, arch=args.arch)
        else:
            model = StreamedBundleModel(args.eval)
        print(f"{args.eval}: WikiText-2 ppl {perplexity(model, ids, model.c.bos, args.windows):.4f}")


def _wikitext(split: str) -> str:
    from datasets import load_dataset

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"wikitext2_{split}.txt")
    if not os.path.exists(path):
        rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
        open(path, "w").write("\n\n".join(rows if split == "test" else rows[:20000]))
    return path


if __name__ == "__main__":
    main()
