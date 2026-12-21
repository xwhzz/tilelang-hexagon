"""LFM2, LFM3 and Qwen3 in plain PyTorch, with the state a device decode keeps: the reference.

LFM2 and LFM3 stack gated short-conv blocks and GQA attention blocks, each followed by a
SwiGLU FFN, with pre-norm residuals; LFM3 also norms each branch's output
(sandwich norm):

    x = x + PostNorm(Op(Norm(x))),   x = x + PostNorm(FFN(Norm(x)))

- A short-conv block projects to B, C and x (in_proj), convolves B * x with a
  causal depthwise kernel over time (3 taps in LFM2, 7 in LFM3), gates the
  result with C and projects it back (out_proj). Its state is the last
  taps - 1 values of B * x.
- An attention block has per-head RMSNorm on q and k, RoPE, and a KV cache.
  LFM3 has two kinds: full attention, whose RoPE rotates the first half of
  each head's frequencies (the rest stay unrotated), and sliding attention
  over the last 256 positions, with its own RoPE base. An LFM3 head's output
  is gated by sigmoid(gate_proj(x)), one gate per head.

Qwen3 uses only full attention, with whole-head RoPE and a head that can
have its own weights.

``Model`` runs a prompt (``prefill``) and then one token at a time
(``decode``) over explicit state, so that the device kernels can be checked
step by step. A quantized model supplies the device arithmetic for the
layer projections in ``linear`` and for the head in ``logits``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch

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


def _weight_name(name: str) -> str:
    """LFM3 and Qwen3 checkpoint names in the reference's LFM2 spelling."""
    for src, dst in (
        (".self_attn.q_norm.", ".self_attn.q_layernorm."),
        (".self_attn.k_norm.", ".self_attn.k_layernorm."),
        (".self_attn.o_proj.", ".self_attn.out_proj."),
        (".mlp.gate_proj.", ".feed_forward.w1."),
        (".mlp.up_proj.", ".feed_forward.w3."),
        (".mlp.down_proj.", ".feed_forward.w2."),
        (".input_layernorm.", ".operator_norm."),
        (".post_attention_layernorm.", ".ffn_norm."),
        ("model.norm.", "model.embedding_norm."),
    ):
        name = name.replace(src, dst)
    return name


class LazyWeights(Mapping):
    """Index safetensors by name. Only the caller holds on to a loaded tensor."""

    def __init__(self, path: str, dtype: torch.dtype | None = torch.float32):
        from safetensors import safe_open

        self.dtype = dtype
        self.files = {}
        for file in sorted(Path(path).glob("*.safetensors")):
            with safe_open(file, "pt") as f:
                for key in f.keys():
                    self.files[_weight_name(key)] = (file, key)
        if "lm_head.weight" not in self.files:
            config = Path(path) / "config.json"
            if config.exists() and not json.loads(config.read_text()).get("tie_word_embeddings", True):
                raise ValueError("untied checkpoint is missing lm_head.weight")
            self.files["lm_head.weight"] = self.files["model.embed_tokens.weight"]

    def __contains__(self, name):
        return name in self.files

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def stored(self, name):
        """The memory-mapped tensor, for reading just some rows."""
        from safetensors import safe_open

        file, key = self.files[name]
        with safe_open(file, "pt") as f:
            return f.get_tensor(key)

    def __getitem__(self, name):
        v = self.stored(name)
        return v if self.dtype is None else v.to(self.dtype)


def load_hf_weights(path: str, dtype: torch.dtype | None = torch.float32) -> dict:
    """Load the whole checkpoint in `dtype` (None keeps the stored dtype)."""
    lazy = LazyWeights(path, dtype)
    weights = {name: lazy[name] for name in lazy if name != "lm_head.weight"}
    tied = lazy.files["lm_head.weight"] == lazy.files["model.embed_tokens.weight"]
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"] if tied else lazy["lm_head.weight"]
    return weights


@dataclass
class State:
    """What decode carries from token to token."""

    pos: int
    # [attention layer] -> [kv_heads, positions, head_dim]
    k: list = field(default_factory=list)
    v: list = field(default_factory=list)
    # [conv layer] -> [taps - 1, dim]: the last B * x, oldest first
    conv: list = field(default_factory=list)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def rotary_pairs(head_dim: int, fraction: float) -> int:
    return int(fraction * head_dim) // 2


def rope_angles(positions: torch.Tensor, head_dim: int, theta: float, fraction: float, *, active_only: bool = False) -> torch.Tensor:
    """Angles of the active head-half pairs, optionally padded to half a head."""
    n = rotary_pairs(head_dim, fraction)
    inv = 1.0 / (theta ** (torch.arange(0, 2 * n, 2, dtype=torch.float64) / head_dim))
    if not active_only:
        inv = torch.cat([inv, torch.zeros(head_dim // 2 - n, dtype=torch.float64)])
    return positions.to(torch.float64)[:, None] * inv[None, :]


def rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """x [..., positions, head_dim], rotating its two halves."""
    d = x.shape[-1]
    cos = torch.cat([angles.cos(), angles.cos()], -1).to(x.dtype)
    sin = torch.cat([angles.sin(), angles.sin()], -1).to(x.dtype)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class Model:
    """The reference on explicit state; ``linear(name, x)`` computes ``x @ W[name].T``."""

    def __init__(self, config: Config, weights: Mapping):
        self.c = config
        self.w = weights

    def linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w[name].t()

    normalize = staticmethod(rms_norm)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        h = rms_norm(x, self.w["model.embedding_norm.weight"], self.c.eps)
        if isinstance(self.w, LazyWeights):
            return self._head(h, lambda rows: self.w.stored("lm_head.weight")[rows].to(h.dtype))
        return self.linear("lm_head.weight", h)

    def _head(self, h, read_rows):
        """Project in vocabulary blocks. The 8B head alone is 2.5 GB in fp32."""
        logits = h.new_empty((*h.shape[:-1], self.c.vocab))
        for first in range(0, self.c.vocab, 4096):
            rows = slice(first, min(first + 4096, self.c.vocab))
            logits[..., rows] = h @ read_rows(rows).t()
        return logits

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        if isinstance(self.w, LazyWeights):
            rows = self.w.stored("model.embed_tokens.weight")[tokens]
            return rows.to(self.w.dtype)
        return self.w["model.embed_tokens.weight"][tokens]

    def new_state(self, layer: int | None = None) -> State:
        c = self.c
        s = State(pos=0)
        layers = range(c.layers) if layer is None else [layer]
        for i in layers:
            if c.is_attention(i):
                s.k.append(torch.zeros(c.kv_heads, 0, c.head_dim))
                s.v.append(torch.zeros(c.kv_heads, 0, c.head_dim))
            else:
                s.conv.append(torch.zeros(c.conv_taps - 1, c.dim))
        return s

    def _conv(self, layer: int, x: torch.Tensor, state: torch.Tensor) -> tuple:
        """x [T, dim] -> ([T, dim], new state)."""
        p = f"model.layers.{layer}.conv."
        b, cgate, xin = self.linear(p + "in_proj.weight", x).chunk(3, dim=-1)
        bx = b * xin
        seq = torch.cat([state, bx], 0)  # [taps - 1 + T, dim]
        w = self.w[p + "conv.weight"][:, 0, :]  # [dim, taps]
        taps = self.c.conv_taps
        T = x.shape[0]
        y = sum(seq[j : j + T] * w[:, j] for j in range(taps))
        return self.linear(p + "out_proj.weight", cgate * y), seq[-(taps - 1) :]

    def _attention(self, layer: int, x: torch.Tensor, k_cache, v_cache, pos: int) -> tuple:
        out, k, v = self._attention_inputs(layer, x, k_cache, v_cache, pos)
        return self.linear(f"model.layers.{layer}.self_attn.out_proj.weight", out), k, v

    def _attention_inputs(self, layer: int, x: torch.Tensor, k_cache, v_cache, pos: int) -> tuple:
        """The unprojected heads and updated KV, before out_proj's residual."""
        c = self.c
        kind = c.layer_types[layer]
        p = f"model.layers.{layer}.self_attn."
        T = x.shape[0]
        q = self.linear(p + "q_proj.weight", x).view(T, c.heads, c.head_dim).transpose(0, 1)
        k = self.linear(p + "k_proj.weight", x).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        v = self.linear(p + "v_proj.weight", x).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        q = self.normalize(q, self.w[p + "q_layernorm.weight"], c.eps)
        k = self.normalize(k, self.w[p + "k_layernorm.weight"], c.eps)
        angles = rope_angles(torch.arange(pos, pos + T), c.head_dim, *c.rope[kind])
        q, k = rope(q, angles), rope(k, angles)
        k_cache, v_cache = torch.cat([k_cache, k], 1), torch.cat([v_cache, v], 1)
        group = c.heads // c.kv_heads
        kk = k_cache.repeat_interleave(group, 0)
        vv = v_cache.repeat_interleave(group, 0)
        L = k_cache.shape[1]
        key, query = torch.arange(L)[None, :], torch.arange(T)[:, None] + pos
        mask = key > query
        if kind == SLIDING:
            mask |= key <= query - c.window
        out = self._attention_values(q, kk, vv, mask).transpose(0, 1)  # [T, heads, head_dim]
        if c.head_gate:
            out = out * torch.sigmoid(self.linear(p + "gate_proj.weight", x))[:, :, None]
        return out.reshape(T, c.heads * c.head_dim), k_cache, v_cache

    def _attention_values(self, q, k, v, mask):
        scores = (q @ k.transpose(1, 2)) / math.sqrt(self.c.head_dim)
        return scores.masked_fill(mask, float("-inf")).softmax(-1) @ v

    def _ffn(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        p = f"model.layers.{layer}.feed_forward."
        return self.linear(p + "w2.weight", torch.nn.functional.silu(self.linear(p + "w1.weight", x)) * self.linear(p + "w3.weight", x))

    def _add_ffn(self, layer, h, residual):
        f = self._ffn(layer, h)
        if self.c.sandwich_norm:
            f = self.normalize(f, self.w[f"model.layers.{layer}.post_ffn_norm.weight"], self.c.eps)
        return residual + f

    def _for_layer(self, layer: int) -> Model:
        """Keep just this layer resident while all its windows run."""
        if isinstance(self.w, LazyWeights):
            prefix = f"model.layers.{layer}."
            return Model(self.c, {name: self.w[name] for name in self.w if name.startswith(prefix)})
        return self

    def _layer(self, layer: int, x: torch.Tensor, state: State, slot: int) -> torch.Tensor:
        c = self.c
        p = f"model.layers.{layer}."
        h = self.normalize(x, self.w[p + "operator_norm.weight"], c.eps)
        if c.is_attention(layer):
            out, state.k[slot], state.v[slot] = self._attention(layer, h, state.k[slot], state.v[slot], state.pos)
        else:
            out, state.conv[slot] = self._conv(layer, h, state.conv[slot])
        if c.sandwich_norm:
            out = self.normalize(out, self.w[p + "post_operator_norm.weight"], c.eps)
        x = x + out
        return self._add_ffn(layer, self.normalize(x, self.w[p + "ffn_norm.weight"], c.eps), x)

    def run(self, tokens: torch.Tensor, state: State) -> torch.Tensor:
        """Run `tokens` [T] from `state`; returns the hidden states [T, dim]."""
        x = self.embed(tokens)
        ai = ci = 0
        for layer in range(self.c.layers):
            if self.c.is_attention(layer):
                slot = ai
                ai += 1
            else:
                slot = ci
                ci += 1
            x = self._for_layer(layer)._layer(layer, x, state, slot)
        state.pos += tokens.shape[0]
        return x

    def layer_major(self, windows) -> list:
        """The hidden states of independent windows, one layer at a time.
        Discard each window's KV or conv state as soon as the layer ends."""
        hidden = [self.embed(ids) for ids in windows]
        for layer in range(self.c.layers):
            block = self._for_layer(layer)
            for j, x in enumerate(hidden):
                hidden[j] = block._layer(layer, x, self.new_state(layer), 0)
            del block
        return hidden

    def prefill(self, tokens: torch.Tensor) -> tuple:
        """The logits after `tokens`, and the state they leave."""
        state = self.new_state()
        return self.logits(self.run(tokens, state)[-1]), state

    def decode(self, token: int, state: State) -> torch.Tensor:
        return self.logits(self.run(torch.tensor([token]), state)[-1])

    def generate(self, tokens: torch.Tensor, n: int) -> list:
        """Greedy: the next `n` tokens after `tokens`."""
        logits, state = self.prefill(tokens)
        out = []
        for _ in range(n):
            token = int(logits.argmax())
            out.append(token)
            if token == self.c.eos:
                break
            logits = self.decode(token, state)
        return out
