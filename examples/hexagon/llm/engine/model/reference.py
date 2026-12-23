"""LFM2, LFM3, Qwen3 and LFM2-MoE in plain PyTorch, with the state a device decode keeps: the reference.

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

LFM2-MoE is LFM2 with sparse FFNs after its first dense layers. A router
picks each token's top-k experts by sigmoid score plus a per-expert bias,
and adds their SwiGLU outputs, weighted by the unbiased scores normalized
to sum to one. The experts run on the tokens that selected them, one expert
at a time, so that a prefill runs each expert once.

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

from .config import SLIDING, Config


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


class _LayerWeights(dict):
    """One layer of LazyWeights. Experts are read when used and not kept:
    an LFM2-MoE layer's 32 take 1.4 GB in fp32, and a decode step uses 4."""

    def __init__(self, weights: LazyWeights, layer: int):
        prefix = f"model.layers.{layer}."
        self.lazy, self.experts = weights, prefix + "feed_forward.experts."
        super().__init__((name, weights[name]) for name in weights if name.startswith(prefix) and not name.startswith(self.experts))

    def __missing__(self, name):
        if name.startswith(self.experts) and name in self.lazy:
            return self.lazy[name]
        raise KeyError(name)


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
        if self.c.is_moe_layer(layer):
            return self._moe(layer, x)
        return self._swiglu(f"model.layers.{layer}.feed_forward.", x)

    def _swiglu(self, p: str, x: torch.Tensor) -> torch.Tensor:
        return self.linear(p + "w2.weight", torch.nn.functional.silu(self.linear(p + "w1.weight", x)) * self.linear(p + "w3.weight", x))

    def _route(self, layer: int, x: torch.Tensor) -> tuple:
        """Each row's experts [T, top_k], best first, and their weights."""
        m = self.c.moe
        p = f"model.layers.{layer}.feed_forward."
        scores = torch.sigmoid(x @ self.w[p + "gate.weight"].t())
        choice = scores + self.w[p + "expert_bias"] if m.expert_bias else scores
        # Ties go to the lower expert, as in the device's top-k. torch.topk,
        # which transformers uses, leaves the order of ties unspecified.
        experts = choice.sort(dim=-1, descending=True, stable=True).indices[:, : m.top_k]
        weights = scores.gather(-1, experts)
        if m.norm_topk:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-6)
        return experts, weights * m.scaling

    def _moe(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """The sparse FFN of x [T, dim]. Each selected expert runs once, on
        its rows, and adds their weighted outputs in expert order."""
        experts, weights = self._route(layer, x)
        selected = experts.flatten()
        # (row, choice) pairs grouped by expert, rows ascending within each
        slots = selected.argsort(stable=True).split(selected.bincount(minlength=self.c.moe.experts).tolist())
        out = torch.zeros_like(x)
        for e, slot in enumerate(slots):
            if len(slot):
                rows = slot // self.c.moe.top_k
                y = self._swiglu(f"model.layers.{layer}.feed_forward.experts.{e}.", x[rows])
                out.index_add_(0, rows, y * weights.flatten()[slot, None])
        return out

    def _add_ffn(self, layer, h, residual):
        f = self._ffn(layer, h)
        if self.c.sandwich_norm:
            f = self.normalize(f, self.w[f"model.layers.{layer}.post_ffn_norm.weight"], self.c.eps)
        return residual + f

    def _for_layer(self, layer: int) -> Model:
        """Keep just this layer resident while all its windows run."""
        if isinstance(self.w, LazyWeights):
            return Model(self.c, _LayerWeights(self.w, layer))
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
