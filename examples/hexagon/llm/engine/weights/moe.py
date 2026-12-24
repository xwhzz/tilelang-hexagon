"""The decode's MoE FFN in NumPy, in the device's arithmetic.

This models ``kernels/common/moe.py`` for its simulator tests, and the host
decode reference (``evaluate``) routes with it. It follows the device
wherever a rounding decides a discrete outcome, and in the order of its sums:

- the router's fp32 logits, summed in the device's order (``router_logits``);
- the routes: fp32 sigmoid scores plus the fp32 bias, the top k with ties to
  the lower expert, and the weights s / (sum + 1e-6), summed in top-k order
  and divided exactly (``route``);
- the int16 inputs of the expert projections, as the decode kernels round
  them (``evaluate.quantize_int16``), the hidden vector with each expert's
  own scale;
- the residual plus the weighted expert outputs summed in top-k order
  (``experts_ffn``).

A projection is the exact sum of its products, rounded once to fp32. The
device's fp32 accumulation differs from it by a few ulps. The sigmoid is
fp64 rounded to fp32, the closest to the exact one. The device's, the
accurate HVX sigmoid, is within about 1e-6 of it, so from the same logits
the routes are the device's except where two scores lie that close.
``route`` reproduces the device exactly from the device's own scores.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

LANES = 32  # fp32 lanes of an HVX register
EPS = np.float32(1e-6)  # in the weights' denominator, as Lfm2MoeTopKRouter adds it


def _pairwise(v: np.ndarray) -> np.ndarray:
    """The fp32 sums over the last axis, 2^n lanes, adjacent pairs first: the
    order in which an HVX row reduction combines a register's lanes."""
    while v.shape[-1] > 1:
        v = v[..., 0::2] + v[..., 1::2]
    return v[..., 0]


def router_logits(hf: np.ndarray, router: np.ndarray) -> np.ndarray:
    """The fp32 logits [..., E] of hf [..., D] by router [E, D], both fp32,
    summed in the order of ``kernels.common.moe.router_logits``: from zero,
    lane j of an expert adds the products of columns j, j + 32, ... in turn,
    and then the lanes combine pairwise. Each row is independent.

    Every step rounds to fp32 here. The kernels' HVX dot products
    (kernels.common.moe.router_logits) keep each lane's sum in qf32 and
    round it once: in hexagon-sim the same bits on v79, within 5e-8 of the
    sum of absolute products on v73, so routes may part at near ties.
    """
    hf, router = np.asarray(hf, np.float32), np.asarray(router, np.float32)
    E, D = router.shape
    if D % LANES:
        raise ValueError(f"the decode router sums {LANES} columns a step, not a part of {D}")
    lanes = np.zeros((*hf.shape[:-1], E, LANES), np.float32)
    for c in range(0, D, LANES):
        lanes = lanes + router[:, c : c + LANES] * hf[..., None, c : c + LANES]
    return _pairwise(lanes)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """fp32 sigmoid, rounded once from fp64."""
    with np.errstate(over="ignore"):
        return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def route(s: np.ndarray, bias: np.ndarray, top_k: int, norm_topk: bool = True, scaling: float = 1.0) -> tuple:
    """The experts [..., top_k], best first, their weights, and the scores, from
    sigmoid scores s [..., E] and the bias [E], both fp32.

    The top k of the score s + bias, the lower expert first among equal
    scores, weighted by s, with norm_topk over (sum of the selected s +
    1e-6), then times scaling. Each step is one fp32 operation: the sum adds
    in top-k order and the division is exact. The decode kernels route with
    norm_topk and a scaling of 1.
    """
    s = np.asarray(s, np.float32)
    score = s + np.asarray(bias, np.float32)
    sel = np.argsort(-score, axis=-1, kind="stable")[..., :top_k]
    return sel, weights(s, sel, norm_topk, scaling), score


def weights(s: np.ndarray, sel: np.ndarray, norm_topk: bool = True, scaling: float = 1.0) -> np.ndarray:
    """The weights of the experts sel [..., k] by their sigmoid scores s
    [..., E], fp32, as ``route`` weighs its selection: for the routes of
    another arithmetic, such as the device's at a near tie."""
    wts = np.take_along_axis(np.asarray(s, np.float32), sel, -1)
    if norm_topk:
        total = wts[..., 0]
        for k in range(1, np.shape(sel)[-1]):
            total = total + wts[..., k]
        wts = wts / (total + EPS)[..., None]
    return wts * np.float32(scaling)


def quantize(v: np.ndarray) -> tuple:
    """The int16 codes and fp32 scale of an fp32 row, as the decode kernels
    quantize a projection's input."""
    from .evaluate import quantize_int16  # evaluate imports this module

    codes, scale = quantize_int16(torch.from_numpy(np.asarray(v, np.float32))[None])
    return codes[0].numpy(), np.float32(scale.item())


def linear(w: np.ndarray, codes: np.ndarray, scale: np.float32) -> np.ndarray:
    """fp32 of the exact product of weights w [N, K] and int16 codes [K] times
    their scale."""
    return (w.astype(np.float64) @ (codes.astype(np.float64) * np.float64(scale))).astype(np.float32)


def hidden(w13: np.ndarray, xq: np.ndarray, sa: np.float32) -> tuple:
    """An expert's hidden vector for the int16 input (xq, sa), as int16 codes
    and their own scale: w1 and w3 (the rows of w13 [2F, D]), then SwiGLU."""
    a, b = np.split(linear(w13, xq, sa), 2)
    return quantize(a * sigmoid(a) * b)


def experts_ffn(x, hf, experts: Callable, sel, wts, hiddens=None) -> np.ndarray:
    """The residual after the experts sel [k] with weights wts [k]:
    x + (((p0 + p1) + p2) + ...) in fp32, each p an expert's w2 output times
    its weight, in top-k order. x [D] is the residual, hf [D] the fp32
    FFN-normed vector, and experts(e) gives expert e's dequantized weights
    (w13 [2F, D], w2 [D, F]). `hiddens`, the (codes, scale) of each selected
    expert's hidden vector, replaces ``hidden``'s."""
    xq, sa = quantize(hf)
    total = None
    for k, e in enumerate(sel):
        w13, w2 = experts(int(e))
        p = np.float32(wts[k]) * linear(w2, *(hidden(w13, xq, sa) if hiddens is None else hiddens[k]))
        total = p if total is None else total + p
    return np.asarray(x, np.float32) + total


def moe_ffn(x, hf, router, bias, experts: Callable, top_k: int) -> tuple:
    """The residual after a MoE FFN (``experts_ffn``) with the routes of hf by
    the layer's fp32 router [E, D] and bias [E]. Returns the residual, the
    experts [top_k] and weights, and the routing scores [E] (sigmoid plus
    bias)."""
    sel, wts, score = route(sigmoid(router_logits(hf, router)), bias, top_k)
    return experts_ffn(x, hf, experts, sel, wts), sel, wts, score
