"""Model family, layer types and checkpoint configuration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

CONV, FULL, SLIDING = "conv", "full_attention", "sliding_attention"


@dataclass
class Config:
    vocab: int = 65536
    dim: int = 2048
    ff: int = 8192
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 64
    layer_types: tuple = tuple(FULL if i in (2, 5, 8, 10, 12, 14) else CONV for i in range(16))
    conv_taps: int = 3
    # Per attention kind: (RoPE base, the fraction of the head's dimensions rotated).
    rope: dict = field(default_factory=lambda: {FULL: (1e6, 1.0)})
    window: int = 0  # sliding attention's positions, the current one included
    sandwich_norm: bool = False
    head_gate: bool = False
    eps: float = 1e-5
    bos: int | None = 1
    eos: int = 7
    tied: bool = True
    model_type: str | None = None

    def __post_init__(self):
        # Older bundles and programmatically built configs lack a family.
        # Old Qwen3 writers used all FULL layers with no BOS, even when tied.
        if self.model_type is None:
            if self.head_gate or SLIDING in self.layer_types:
                self.model_type = "lfm3"
            elif not self.tied or (self.bos is None and set(self.layer_types) == {FULL}):
                self.model_type = "qwen3"
            else:
                self.model_type = "lfm2"
        if self.model_type not in ("lfm2", "lfm3", "qwen3"):
            raise ValueError(f"unsupported model_type={self.model_type!r}, expected lfm2, lfm3 or qwen3")

    def require_device_model(self, *, fp16: bool):
        if self.model_type == "qwen3":
            if self.tied:
                raise ValueError("tied Qwen3 is host-only. Device kernels require an untied Qwen3 Q4 bundle")
            if fp16:
                raise ValueError("Qwen3 device kernels require Q4. Use quantize.py --rtn instead of fp16 conversion")
        elif not self.tied:
            raise ValueError("LFM device kernels require tied embedding and head weights")
        elif self.model_type == "lfm3" and not fp16:
            raise ValueError("LFM3 device kernels require an fp16 bundle from convert.py")

    @property
    def layers(self) -> int:
        return len(self.layer_types)

    @property
    def attention_layers(self) -> tuple:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind != CONV)

    def is_attention(self, layer: int) -> bool:
        return self.layer_types[layer] != CONV

    def layer_indices(self, layers: range) -> list[tuple[int, int]]:
        """Per layer, its attention flag and index within that stage's attention or conv stack."""
        counts = [0, 0]
        indices = []
        for layer in layers:
            attn = int(self.is_attention(layer))
            indices.append((attn, counts[attn]))
            counts[attn] += 1
        return indices

    def to_dict(self) -> dict:
        """The config as JSON values, for a bundle's header."""
        d = dict(vars(self))
        if self.model_type == "lfm2":  # Preserve the original LFM2 header byte for byte.
            del d["model_type"]
        if self.tied:
            del d["tied"]
        d["layer_types"] = list(self.layer_types)
        d["rope"] = {k: list(v) for k, v in self.rope.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        d = dict(d)
        d["layer_types"] = tuple(d["layer_types"])
        d["rope"] = {k: tuple(v) for k, v in d["rope"].items()}
        return cls(**d)

    @classmethod
    def from_hf(cls, path: str) -> Config:
        c = json.loads((Path(path) / "config.json").read_text())
        if c["model_type"] == "lfm2":
            ff = c["block_ff_dim"]
            if c.get("block_auto_adjust_ff_dim"):
                ff = int(2 * ff / 3)
                ff = int(c.get("block_ffn_dim_multiplier") or 1.0) * ff
                m = c["block_multiple_of"]
                ff = m * ((ff + m - 1) // m)
            attn = set(c["full_attn_idxs"])
            return cls(
                model_type="lfm2",
                vocab=c["vocab_size"],
                dim=c["hidden_size"],
                ff=ff,
                heads=c["num_attention_heads"],
                kv_heads=c["num_key_value_heads"],
                head_dim=c["hidden_size"] // c["num_attention_heads"],
                layer_types=tuple(FULL if i in attn else CONV for i in range(c["num_hidden_layers"])),
                conv_taps=c["conv_L_cache"],
                rope={FULL: (c["rope_theta"], 1.0)},
                eps=c["norm_eps"],
                bos=c["bos_token_id"],
                eos=c["eos_token_id"],
            )
        if c["model_type"] == "lfm3":
            rope = {k: (v["rope_theta"], v.get("partial_rotary_factor", 1.0)) for k, v in c["rope_parameters"].items()}
            return cls(
                model_type="lfm3",
                vocab=c["vocab_size"],
                dim=c["hidden_size"],
                ff=c["intermediate_size"],
                heads=c["num_attention_heads"],
                kv_heads=c["num_key_value_heads"],
                head_dim=c["head_dim"],
                layer_types=tuple(c["layer_types"]),
                conv_taps=c["conv_L_cache"],
                rope=rope,
                window=c["sliding_window"],
                sandwich_norm=c["use_sandwich_norm"],
                head_gate=True,
                eps=c["norm_eps"],
                bos=c["bos_token_id"],
                eos=c["eos_token_id"],
            )
        if c["model_type"] == "qwen3":
            if c.get("use_sliding_window", c.get("sliding_window") is not None) or any(kind != FULL for kind in c.get("layer_types") or ()):
                raise ValueError("Qwen3 supports only full attention. Sliding-window layers are unsupported")
            params = c.get("rope_parameters") or {}
            if (
                c.get("rope_scaling") is not None
                or c.get("rope_type", "default") != "default"
                or c.get("partial_rotary_factor", 1.0) != 1.0
                or not isinstance(params, dict)
                or params.get("partial_rotary_factor", 1.0) != 1.0
                or params.get("rope_type", "default") != "default"
                or params.keys() - {"rope_type", "rope_theta", "partial_rotary_factor"}
            ):
                raise ValueError("Qwen3 requires default whole-head RoPE without rope_scaling or partial rotation")
            theta = params.get("rope_theta", c.get("rope_theta"))
            if type(theta) not in (int, float) or not math.isfinite(theta) or theta <= 0:
                raise ValueError("Qwen3 RoPE requires a positive finite rope_theta")
            return cls(
                model_type="qwen3",
                vocab=c["vocab_size"],
                dim=c["hidden_size"],
                ff=c["intermediate_size"],
                heads=c["num_attention_heads"],
                kv_heads=c["num_key_value_heads"],
                head_dim=c["head_dim"],
                layer_types=(FULL,) * c["num_hidden_layers"],
                rope={FULL: (theta, 1.0)},
                eps=c["rms_norm_eps"],
                bos=None,  # Qwen3's tokenizer adds no BOS, even when the config names one.
                eos=c["eos_token_id"],
                tied=c["tie_word_embeddings"],
            )
        raise ValueError(f"unsupported checkpoint: {c['model_type']}")


def is_lfm2(c: Config) -> bool:
    """Whether c has LFM2's structure: 3-tap convs and full attention with
    whole-head RoPE, no sandwich norm and no head gate."""
    return (
        c.model_type == "lfm2"
        and c.conv_taps == 3
        and set(c.layer_types) <= {CONV, FULL}
        and c.rope[FULL][1] == 1.0
        and not (c.sandwich_norm or c.head_gate)
    )
