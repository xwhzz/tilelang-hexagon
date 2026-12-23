"""Dispatch Q4 decode and W8A8 prefill by model family."""

from ..model.config import Config
from .lfm import decode_moe_q4 as lfm_moe_decode, decode_q4 as lfm_decode, prefill_moe_w8a8 as lfm_moe_prefill, prefill_w8a8 as lfm_prefill
from .qwen3 import decode_q4 as qwen3_decode, prefill_w8a8 as qwen3_prefill


def make_decode(c: Config, shapes: dict, max_pos: int, max_tokens: int, layers: range | None = None, *, cooperative: bool = True):
    """The Q4 decode kernel for config c and the bundle's tensor shapes.

    Untied Qwen3 and LFM2-MoE run one token per stage call
    (qwen3/decode_q4.py, lfm/decode_moe_q4.py). LFM2 runs its whole
    generation in one kernel.
    """
    c.require_device_model(fp16=False)
    family = qwen3_decode if c.model_type == "qwen3" else lfm_moe_decode if c.is_moe else lfm_decode
    return family.make_decode(c, shapes, max_pos, max_tokens, layers, cooperative=cooperative)


def make_prefill(c, shapes, tb, max_pos, max_tokens, layers=None, *, workers, profile=False, adaptive=False, target=None):
    """The prefill of `tb`-row token batches on a cooperative grid of
    `workers` programs. LFM2 accepts any worker count from 1 up to the
    DSP capacity. Qwen3 runs a layer range with four or six workers, and
    LFM2-MoE with any count (lfm/prefill_moe_w8a8.py)."""
    c.require_device_model(fp16=False)
    if c.is_moe:
        if profile:
            raise ValueError("LFM2-MoE's prefill has no phase profile yet")
        return lfm_moe_prefill.make_prefill(c, shapes, tb, max_pos, max_tokens, layers, workers=workers, adaptive=adaptive)
    if c.model_type == "qwen3":
        if adaptive:
            raise ValueError("Qwen3 uses a fixed batch size per pipeline step")
        return qwen3_prefill.make_prefill(c, shapes, tb, max_pos, max_tokens, layers, workers=workers, profile=profile, target=target)
    return lfm_prefill.make_prefill(
        c, shapes, tb, max_pos, max_tokens, layers, workers=workers, profile=profile, adaptive=adaptive, target=target
    )
