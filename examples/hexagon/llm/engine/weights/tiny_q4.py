"""Small Q4 models with round-to-nearest weights for tests.

``tiny()`` returns an LFM2's config, fp32 weights under the checkpoint's names
and their round-to-nearest quantization in ``weights.gptq.calibrate``'s format:
the same 4-bit bundle, decode kernel and reference as LFM2-1.2B, at a size
that builds in seconds. Its layers are conv, attention, conv; 16 query heads
share 8 KV heads, so each of 4 workers owns two whole KV heads.
"""

from ..model.config import CONV, FULL, Config
from ..model.tiny import random_weights
from .q4_layout import GROUP
from .rtn import rtn


def tiny(seed: int = 0) -> tuple:
    """(config, weights, quantized projections) of a small random LFM2."""
    c = Config(vocab=4096, dim=1024, ff=2048, heads=16, kv_heads=8, head_dim=64, layer_types=(CONV, FULL, CONV))
    return _quantized(c, seed)


def tiny_qwen3(seed: int = 0, vocab: int = 4096, layers: int = 2) -> tuple:
    """An untied Qwen3. Use vocab=3971 for padding, layers=3 for a middle stage."""
    c = Config(
        vocab=vocab,
        dim=1024,
        ff=2048,
        heads=8,
        kv_heads=4,
        head_dim=128,
        layer_types=(FULL,) * layers,
        eps=1e-6,
        bos=None,
        tied=False,
    )
    return _quantized(c, seed)


def _quantized(c, seed):
    w = random_weights(c, seed)
    q = {name: rtn(t, 4, GROUP) for name, t in w.items() if name.endswith("_proj.weight") or ".feed_forward." in name}
    q["lm_head.weight"] = rtn(w["lm_head.weight"], 8, None)
    if not c.tied:
        q["model.embed_tokens.weight"] = rtn(w["model.embed_tokens.weight"], 8, None)
    return c, w, q
