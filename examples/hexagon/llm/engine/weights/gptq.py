"""GPTQ quantization and layer-by-layer calibration for LFM2 and Qwen3."""

from __future__ import annotations

import tempfile
import time

import torch

from ..model.config import FULL, Config
from ..model.reference import LazyWeights, Model, rms_norm, rope
from ..model.windows import token_windows, tokenize as _tokenize
from .q4_layout import GROUP
from .rtn import rtn


def q4_scale(w: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
    """Fit one signed step per row of a group, weighting columns by the Hessian diagonal."""
    lo, hi = w.amin(1, keepdim=True), w.amax(1, keepdim=True)
    peak = torch.maximum(-lo, hi)
    # Map the larger extreme to -8, the extra level of a signed nibble.
    step = peak.clamp_min(1e-10) / 8
    base = torch.where(-lo >= hi, step, -step)
    # Include the original symmetric step to bound the weighted rounding error.
    symmetric = (2 * peak / 15).clamp_min_(1e-12)

    def cost(step):
        error = (w / step).round_().clamp_(-8, 7).mul_(step).sub_(w).square_()
        return error.mul_(energy).sum(1, keepdim=True)

    scale, best = base, cost(base)
    for ratio in (0.96, 0.92, 0.88, 0.84, 0.80, 1.04, 1.08, None):
        step = symmetric if ratio is None else base * ratio
        loss = cost(step)
        scale = torch.where(loss < best, step, scale)
        best = torch.minimum(best, loss)
    return scale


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
    energy = H.diagonal().clone()
    dead = energy == 0
    H[dead, dead] = 1
    # Reduce a contiguous diagonal as in LFM2, without allocating a K x K identity.
    H.diagonal().add_(percdamp * torch.diag(H).mean())
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    return torch.linalg.cholesky(H, upper=True), dead, energy


def _gptq_codes(W, factor, bits, group, blocksize=128):
    """Use W as the workspace for the block updates."""
    Hinv, dead, energy = factor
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
                if bits == 4:
                    scale, zero = q4_scale(span, energy[col : col + span.shape[1]]), 8.0
                else:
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
        scales = torch.empty(rows, cols // GROUP, dtype=torch.float16)
        for tensor in (packed, scales):
            if self.file.readinto(memoryview(tensor.view(torch.uint8).numpy())) != tensor.nbytes:
                raise EOFError(f"incomplete GPTQ data for {name}")
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
        return codes, scales, 4, GROUP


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
    model = Model(c, weights)
    hs = []
    qwen = c.model_type == "qwen3"
    for x in token_windows(ids, c.bos, nsamples, purpose="calibration"):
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
    if qwen and (bits, group, head_bits) != (4, GROUP, 8):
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
