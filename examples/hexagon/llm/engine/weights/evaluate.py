"""Bundle arithmetic and perplexity on the host."""

from __future__ import annotations

from copy import copy
import math

import numpy as np
import torch

from ..model.config import Config
from ..model.reference import Model, rms_norm
from . import bundle, moe
from .q4_layout import Q4Layout, dequantize, row_scales, unpack_levels
from .w8a8 import backend_half_tables, projection_kinds, quantize_rows, requantize_block, validate_q4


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

    def linear(self, x, *, decode=False, residual=None, half_panels=None, row_weights=None):
        """x @ W.T in the device's arithmetic. In the token-batch prefill,
        row_weights [N] multiply each row's activation scale, as a MoE
        expert's routing weights do."""
        width = self.codes.shape[-1]
        sum_parts = self.shifts is not None and self.kind == "ffn.w2" and residual is not None and not decode
        y = None if sum_parts else residual
        for i, a in enumerate(x.split(width, dim=-1)):
            w, scales = self.codes[i], self.scales[i]
            if self.packed_q4 and not decode:
                hidden = self.kind in ("out_proj", "ffn.w2", "moe.w2")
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
                if row_weights is not None:
                    row_scale = row_scale * row_weights[:, None]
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
                    w, scales = unpack_levels(raw[i], 4), groups[i]
                weight = dequantize(w, scales).reshape_as(w)
                # FP16 HMX stores a binary16 output tile before the FP32 epilogue.
                part = a @ weight.t() if decode else (a.half().float() @ weight.half().float().t()).half().float()
            y = part if y is None else y + part
        return residual + y if sum_parts else y


def _prefill_weights(path, header, name, integer, narrow=False, layer=None):
    """Unpack a bounded number of rows at a time, including the large tied head."""
    layout = Q4Layout.of(header, name)
    _, slices, rows, width = layout.shape
    # Select a layer before transposing group scales or expanding any codes.
    raw = layout.row_bytes(bundle.map_tensor(path, header, name))
    scales = bundle.map_tensor(path, header, name + ".scale")
    if layer is not None:
        raw, scales = raw[layer : layer + 1], scales[layer : layer + 1]
    scales = row_scales(scales)
    result = []
    for l in range(len(raw)):
        codes = torch.empty((slices, rows, width), dtype=torch.int8)
        sw = torch.empty((slices, rows)) if integer else scales[l]
        shifts = torch.empty((slices, rows), dtype=torch.int32) if integer and narrow else None
        for span, block in layout.expand(raw[l]):
            for i, q in enumerate(block):
                if integer:
                    qw, scale = requantize_block(q.numpy(), scales[l, i, span].numpy(), token_batch=narrow)
                    q = torch.from_numpy(qw)
                    sw[i, span] = torch.from_numpy(scale)
                    if shifts is not None:
                        bound = q.int().abs().sum(-1) * 128
                        shifts[i, span] = (torch.frexp(bound.double()).exponent - 15).clamp_min(0)
                codes[i, span] = q
        if name == "head":
            result.append(dequantize(codes[0], sw[0]).flatten(-2))
        else:
            result.append(PrefillProjection(codes, sw, name, (raw[l], scales[l]) if integer else None, shifts))
    return result


def quantize_int16(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row of fp32 x as the decode kernels quantize a projection's input
    (``kernels.common.stream.quantize``): int16 codes and one fp32 scale.

    Every step is one fp32 operation rounded to nearest even: the multiplier
    32767 / max(amax, 1e-30), its product with x, and the sum of the product
    and 0.5 of its sign, which the int16 cast truncates. A product at k + 0.5
    therefore rounds away from zero, and so does the largest float below 0.5,
    whose sum rounds up to 1. The scale is max(amax, 1e-30) / 32767.

    v73 kernels compute exactly this, in IEEE HVX arithmetic. On v79 the
    product and the sum are qfloat. They give these codes while the product
    stays in the register that computed it, and at exact ties in any case.
    Where the compiler copies the product to another register before the
    sum, a product that fp32 rounds up to k + 0.5 rounds toward zero instead.
    """
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    # `32767 / amax` would multiply by a rounded reciprocal instead.
    v = x * torch.div(32767, amax)
    codes = (v + torch.where(v >= 0, 0.5, -0.5)).trunc().to(torch.int16)
    return codes, amax / 32767


class _DecodeModel(Model):
    w2_slices = 1  # K-slices of an expert's w2, which the decode kernel multiplies in turn

    @staticmethod
    def _round_input(x):
        codes, scale = quantize_int16(x)
        return codes * scale

    def linear(self, name, x):
        a = self._round_input(x)
        w = self.w[name]
        return w.linear(a, decode=True) if isinstance(w, PrefillProjection) else a @ w.t()

    def _route(self, layer, x):
        """The experts and weights [T, top_k] of the normed rows x [T, dim], as
        the decode kernels route (weights.moe): the router's fp32 sums in
        their order, the sigmoid, the fp32 bias for the choice, the lower
        expert on ties, and the top-k-order sum. The sigmoid is fp64 rounded
        to fp32; the kernels' HVX one is within about 1e-6 of it, so their
        routes can differ where two scores lie that close."""
        m, p = self.c.moe, f"model.layers.{layer}.feed_forward."
        logits = moe.router_logits(x.numpy(), self.w[p + "gate.weight"].numpy())
        experts, weights, _ = moe.route(moe.sigmoid(logits), self.w[p + "expert_bias"].numpy(), m.top_k, m.norm_topk, m.scaling)
        return torch.from_numpy(experts), torch.from_numpy(weights)

    def _moe_parts(self, layer, x):
        """The decode kernel's MoE layer: the weighted output of each selected
        expert [top_k, T, dim], best first. An expert rounds its input and its
        hidden vector to int16 and multiplies w2 one K-slice at a time."""
        experts, weights = self._route(layer, x)
        parts = x.new_empty(experts.shape[1], *x.shape)
        for e in experts.unique().tolist():
            rows, slot = (experts == e).nonzero(as_tuple=True)
            p = f"model.layers.{layer}.feed_forward.experts.{e}."
            h = torch.nn.functional.silu(self.linear(p + "w1.weight", x[rows])) * self.linear(p + "w3.weight", x[rows])
            w2 = self.w[p + "w2.weight"]
            if isinstance(w2, PrefillProjection):  # a token-batch model's: it multiplies by K-slice too
                y = w2.linear(self._round_input(h), decode=True)
            else:
                y = sum(a @ w.t() for a, w in zip(self._round_input(h).chunk(self.w2_slices, -1), w2.chunk(self.w2_slices, -1)))
            parts[slot, rows] = y * weights[rows, slot, None]
        return parts

    def _moe(self, layer, x):
        # The kernel sums the expert outputs in top-k order, then adds them to the residual once.
        parts = self._moe_parts(layer, x)
        out = parts[0]
        for part in parts[1:]:
            out = out + part
        return out


class _Experts(dict):
    """A layer's weights. Its experts are expanded from the stacked moe.w13
    and moe.w2 when read, one at a time: w1 and w3 share an entry of
    moe.w13, kept until another expert is read."""

    def __init__(self, weights, prefix, first, projection, ff):
        super().__init__(weights)
        self.prefix, self.first, self.projection, self.ff = prefix, first, projection, ff
        self.w13 = None  # (entry, its expanded rows)

    def __missing__(self, name):
        expert, _, part = name.removeprefix(self.prefix).partition(".")
        if not name.startswith(self.prefix) or not expert.isdigit() or part not in ("w1.weight", "w3.weight", "w2.weight"):
            raise KeyError(name)
        entry = self.first + int(expert)
        if part == "w2.weight":
            return self.projection("moe.w2", entry)
        if self.w13 is None or self.w13[0] != entry:
            self.w13 = (entry, self.projection("moe.w13", entry))
        return self.w13[1][: self.ff] if part == "w1.weight" else self.w13[1][self.ff :]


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
    if c.is_moe_layer(i):
        # MoE layers follow the dense ones. Expert e of MoE layer m is entry m * experts + e.
        m, f = i - c.moe.dense_layers, p + "feed_forward."
        w[f + "gate.weight"] = tensor("moe.router")[m]
        w[f + "expert_bias"] = tensor("moe.bias")[m]
        w = _Experts(w, f + "experts.", m * c.moe.experts, projection, c.moe.ff)
    else:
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
        if self.c.is_moe:
            self.w2_slices = self.header["tensors"]["moe.w2"]["shape"][1]

    def _tensor(self, name):
        return bundle.map_tensor(self.path, self.header, name)

    def embed(self, tokens):
        return self._tensor("embed")[tokens].float() * self._tensor("embed.scale")[tokens, None]

    def _projection(self, name, layer, rows=None):
        """Expand panels a span of rows at a time. Keeping levels in int8
        here avoids an int64 temporary for every weight at every decode step."""
        layout = Q4Layout.of(self.header, name)
        raw = layout.row_bytes(self._tensor(name))[layer]
        scales = row_scales(self._tensor(name + ".scale")[layer])
        start, end = (0, layout.rows) if rows is None else (rows.start, rows.stop)
        weight = torch.empty(end - start, layout.slices, layout.width)
        for span, codes in layout.expand(raw, start, end):
            out = weight[span.start - start : span.stop - start].transpose(0, 1)
            dequantize(codes, scales[:, span], out)
        return weight.flatten(1)

    def _for_layer(self, layer):
        block = _DecodeModel(self.c, _layer_weights(self.c, layer, self._projection, self._tensor))
        block.w2_slices = self.w2_slices
        return block

    def logits(self, x):
        h = rms_norm(x, self.w["model.embedding_norm.weight"], self.c.eps)
        return self._head(self._round_input(h), lambda rows: self._projection("head", 0, rows))


# The experts' projections, which LFM2-MoE's token-batch prefill converts too.
MOE_KINDS = frozenset(("moe.w13", "moe.w2"))


class BundleModel(_DecodeModel):
    """The reference model on a bundle, with the device's arithmetic.

    With token_batch, the projections take the W8A8 prefill's integer
    arithmetic (prefill_w8a8.py). An LFM2-MoE bundle's then runs prompts in
    batches of `rows` (prefill_moe_w8a8.py; None: 512 rows below 1024
    tokens, else 1024, as the adaptive kernel runs them), its experts on the
    rows routed to them (``_moe_prefill``)."""

    rows = None
    _batched = False

    def __init__(self, path: str, *, prefill_int8=None, token_batch=False, arch="v79", rows=None):
        header = bundle.read_header(path)
        c = Config.from_dict(header["config"])
        if c.is_moe and prefill_int8 is not None and not token_batch:
            raise ValueError("LFM2-MoE bundles have the decode arithmetic and the W8A8 prefill's (token_batch), no fp16 prefill")
        self.header = header
        self.half_math = backend_half_tables(arch) if token_batch else None
        if token_batch:
            prefill_int8 = "all"
        self.prefill_int8 = None if prefill_int8 is None else projection_kinds(prefill_int8)
        if self.prefill_int8 is not None:
            validate_q4(header, c)
            if c.is_moe:
                self.prefill_int8 |= MOE_KINDS
                self._batched, self.rows = True, rows
        w = {}

        def dequant(name):
            if self.prefill_int8 is not None:
                return _prefill_weights(path, header, name, name in self.prefill_int8, narrow=token_batch)
            layout = Q4Layout.of(header, name)
            L, S, N, C = layout.shape
            codes = unpack_levels(layout.row_bytes(bundle.read_tensor(path, header, name)), layout.bits)
            scales = row_scales(bundle.read_tensor(path, header, name + ".scale"))  # [L, S, N, C / group]
            return dequantize(codes, scales).reshape(L, S, N, C).transpose(1, 2).reshape(L, N, S * C)

        matrices = {name: dequant(name) for name in header["quant"]}

        def projection(name, layer):
            return matrices[name][layer]

        def tensor(name):
            return bundle.read_tensor(path, header, name)

        for i in range(c.layers):
            layer = _layer_weights(c, i, projection, tensor)
            w.update(layer)
            if c.is_moe_layer(i):  # Expand every expert, as befits a small bundle.
                for e in range(c.moe.experts):
                    for part in ("w1", "w3", "w2"):
                        name = f"model.layers.{i}.feed_forward.experts.{e}.{part}.weight"
                        w[name] = layer[name]
        w["lm_head.weight"] = projection("head", 0)[: c.vocab]
        embed = bundle.read_tensor(path, header, "embed").float()
        w["model.embed_tokens.weight"] = embed * bundle.read_tensor(path, header, "embed.scale")[:, None]
        w["model.embedding_norm.weight"] = bundle.read_tensor(path, header, "final_norm")
        super().__init__(c, w)
        self.decode_model = _DecodeModel(c, w)
        if c.is_moe:
            self.w2_slices = self.decode_model.w2_slices = header["tensors"]["moe.w2"]["shape"][1]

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

    def batches(self, n: int) -> list:
        """The (first, stop) rows of each prefill batch of n prompt rows."""
        rows = self.rows or (512 if n < 1024 else 1024)
        return [(a, min(a + rows, n)) for a in range(0, n, rows)]

    def run(self, tokens, state):
        if not self._batched:
            return super().run(tokens, state)
        # A batch runs every layer before the next starts, as the stages of
        # a pipeline step do.
        return torch.cat([super(BundleModel, self).run(tokens[a:b], state) for a, b in self.batches(len(tokens))])

    def layer_major(self, windows) -> list:
        if not self._batched:
            return super().layer_major(windows)
        hidden = [self.embed(ids) for ids in windows]
        for layer in range(self.c.layers):
            block = self._for_layer(layer)
            for j, x in enumerate(hidden):
                state, parts = self.new_state(layer), []
                for a, b in self.batches(len(x)):
                    parts.append(block._layer(layer, x[a:b], state, 0))
                    state.pos = b
                hidden[j] = torch.cat(parts)
            del block
        return hidden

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
        if self.c.is_moe_layer(layer):
            return self._moe_prefill(layer, x, residual)
        p = f"model.layers.{layer}.feed_forward."
        # Token-batch down sums the FP32 slices before adding the residual.
        return self.w[p + "w2.weight"].linear(self._swiglu_rows(p, x), residual=residual)

    def _swiglu_rows(self, p, x):
        """The token-batch prefill's SwiGLU hidden rows of the FFN `p` (its
        w1 and w3) for the rows x: fp16, as the kernel stores them."""
        w1, w3 = self.w[p + "w1.weight"], self.w[p + "w3.weight"]
        panels = None
        if self.half_math is not None and self.c.model_type in ("lfm2", "lfm2_moe") and len(w1.scales) == 1:

            def safe_weights(w):
                scale = (w.scales[0] * (1 << w.shifts[0])).view(-1, 64)
                return ((scale >= 2**-14) & (scale <= 1)).all(1)

            panels = safe_weights(w1) & safe_weights(w3)
        gate = w1.linear(x, half_panels=panels).half()
        up = w3.linear(x, half_panels=panels).half()
        sigmoid = gate.sigmoid() if self.half_math is None else self._half_lookup(0, gate)
        return (gate * sigmoid * up).float()

    def _moe_prefill(self, layer, x, residual):
        """The MoE FFN of the W8A8 prefill for a batch's FFN-normed rows x:
        the decode's routes (``_route``); each expert, in order, on its rows
        in token order, its w2 rows' scales times their routing weights; and
        each row's experts added to the residual in top-k order."""
        experts, weights = self._route(layer, x)
        sel, top_k = experts.numpy(), experts.shape[1]
        out = x.new_empty(sel.size, x.shape[1])
        pos = np.empty(sel.shape, np.int64)
        first = 0
        for e in range(self.c.moe.experts):
            rows, slot = np.nonzero(sel == e)
            if not len(rows):
                continue
            p = f"model.layers.{layer}.feed_forward.experts.{e}."
            h = self._swiglu_rows(p, x[rows])
            out[first : first + len(rows)] = self.w[p + "w2.weight"].linear(h, row_weights=weights[rows, slot])
            pos[rows, slot] = np.arange(first, first + len(rows))
            first += len(rows)
        total = out[pos[:, 0]]
        for k in range(1, top_k):
            total = total + out[pos[:, k]]
        return residual + total

    def linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.w[name], PrefillProjection):
            return self.w[name].linear(x)
        return super().linear(name, x)


class StreamedW8A8Model(BundleModel):
    """Qwen3 or LFM2-MoE token-batch arithmetic, holding one layer of
    converted int8 panels (an LFM2-MoE layer's 32 experts are 0.35 GB of
    them), in batches of `rows` as BundleModel's.

    The head and single-token continuation use the streamed decode reference.
    """

    def __init__(self, path, *, arch="v79", rows=None):
        self.decode_model = StreamedBundleModel(path)
        self.header = self.decode_model.header
        c = self.decode_model.c
        validate_q4(self.header, c)
        if c.model_type not in ("qwen3", "lfm2_moe"):
            raise ValueError("use BundleModel for tied LFM2 bundles")
        self.prefill_int8 = projection_kinds("all")
        if c.is_moe:
            self.prefill_int8 |= MOE_KINDS
            self._batched, self.rows, self.w2_slices = True, rows, self.decode_model.w2_slices
        self.half_math = backend_half_tables(arch)
        Model.__init__(self, c, {})

    def embed(self, tokens):
        return self.decode_model.embed(tokens)

    def logits(self, x):
        return self.decode_model.logits(x)

    def _for_layer(self, layer):
        converted = {}

        def projection(name, i):
            # Each expert of a layer converts once, whatever the rows.
            if (name, i) not in converted:
                converted[name, i] = _prefill_weights(self.decode_model.path, self.header, name, True, narrow=True, layer=i)[0]
            return converted[name, i]

        block = copy(self)
        block.w = _layer_weights(self.c, layer, projection, self.decode_model._tensor)
        return block


def perplexity(model: Model, windows: list) -> float:
    """Score positions 1..1023 of each window (``text_windows``). Position
    zero is BOS when the bundle has one, otherwise the first token of the text."""
    nll, count = 0.0, 0
    hidden = model.layer_major(windows)
    for x, h in zip(windows, hidden):
        logits = model.logits(h[:-1])
        nll += torch.nn.functional.cross_entropy(logits, x[1:], reduction="sum").item()
        count += len(x) - 1
        del logits
    return math.exp(nll / count)
