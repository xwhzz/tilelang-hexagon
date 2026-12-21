"""Single-token, stage-local Qwen3 Q4 decode. Device tests bind one stage directly."""

import os
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tilelang.hexagon.runtime.session import Session, lower_kernels

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
import bundle  # noqa: E402
import decode_fp16  # noqa: E402
import decode_qwen3 as qwen  # noqa: E402
from decode import make_decode  # noqa: E402
from model import FULL, Config  # noqa: E402
from quantize import StreamedBundleModel, build_tensors  # noqa: E402
from tiny import random_weights, tiny_qwen3  # noqa: E402


def _shapes(c):
    # build_tensors reads the norms eagerly. Leave the lazy 8B panels unmaterialized.
    norms = {"model.embedding_norm.weight": torch.ones(c.dim)}
    for i in range(c.layers):
        for name in ("operator_norm", "ffn_norm", "self_attn.q_layernorm", "self_attn.k_layernorm"):
            norms[f"model.layers.{i}.{name}.weight"] = torch.ones(c.head_dim if name.startswith("self_attn") else c.dim)
    tensors, _ = build_tensors(c, norms)
    return {k: t[2] for k, t in tensors.items()}


def _wide(layers):
    return Config(
        dim=4096, ff=12288, heads=32, kv_heads=8, head_dim=128, layer_types=(FULL,) * layers, vocab=151936, eps=1e-6, bos=None, tied=False
    )


def test_qwen3_decode_weight_slices_and_endpoints():
    c = _wide(36)
    shapes = _shapes(c)
    first, mid, last = [qwen.stage_shapes(c, shapes, r) for r in (range(11), range(11, 25), range(25, 36))]
    assert first["embed"] == (151936, 4096) and mid["embed"] == last["embed"] == (1, 128)
    assert last["head"] == (1, 1, 152064, 4096) and first["head"] == mid["head"] == (1, 1, 1, 128)
    assert mid["ffn.w2"] == (14, 6, 4096, 2048)
    assert mid["ffn.w2.scale"] == (14, 6, 32, 32, 128)
    for name, bad in (
        ("head", (1, 2, 152064, 2048)),
        ("head.scale", (1, 1, 2374, 1, 64)),
        ("out_proj.scale", ()),
        ("attn.qkv", (36, 1, 6144, 4096)),
    ):
        with pytest.raises(ValueError, match=name):
            make_decode(c, {**shapes, name: bad}, 512, 64)
    with pytest.raises(ValueError, match="invalid Qwen3 stage"):
        make_decode(c, shapes, 512, 64, range(1, 4, 2))
    with pytest.raises(ValueError, match="256-aligned"):
        make_decode(c, shapes, 128, 64)


@pytest.mark.parametrize(("arch", "stage"), [("v79", "single"), ("v73", "first"), ("v79", "middle"), ("v73", "last")])
def test_qwen3_decode_stage_lowers(arch, stage):
    c = _wide(1 if stage == "single" else 3)
    layers = {"single": range(1), "first": range(1), "middle": range(1, 2), "last": range(2, 3)}[stage]
    has_head = layers.stop == c.layers
    cooperative = stage != "middle"
    func = make_decode(c, _shapes(c), 32768, 64, layers, cooperative=cooperative)
    ((_, src, _, _),) = lower_kernels([(func, [])], target={"kind": "hexagon", "mcpu": "hexagon" + arch})
    assert ("TL_HEXAGON_USES_COOPERATIVE" in src) == cooperative
    assert "tl_hvx_gemm_weight_row_pairs<256, 128>" in src
    assert "tl_hvx_gemm_weight_row_pairs<128, 256>" in src
    assert "tl_hvx_gemm_int_scaled<" in src
    assert ("tl_hvx_gemm_int_scaled<1, 64, 4096, 8" in src) == has_head
    # Only the endpoints read the embedding or publish the feedback token.
    # The DMA-only residual uses directions 3 (unwritten) and 4 (uncached).
    copies = [line for line in src.splitlines() if "_submit(" in line]
    assert any("embed_w[" in line for line in copies) == (layers.start == 0)
    assert ("tl_hexagon_cache_writeback((&(tokens_w[" in src) == has_head
    handoff = [line for line in copies if "xs_w[" in line]
    assert any(", 3))" in line for line in handoff) == (layers.start != 0)
    assert any(", 4))" in line for line in handoff) == (not has_head)
    assert int(re.search(r"tl_vtcm_worker_arenas\((\d+)u\)", src)[1]) * qwen.NW <= 8 << 20
    if not cooperative:
        assert src.count("tl_grid_sync(") == 4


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


def _reference(path, prompt, n):
    model = StreamedBundleModel(path)
    state = model.new_state()
    tokens, scores = list(prompt), []
    for i in range(n):
        logits = model.decode(tokens[i], state)
        if i + 1 < len(prompt):
            scores.append(logits.double().log_softmax(-1)[tokens[i + 1]].item())
        else:
            tokens.append(int(logits.argmax()))
    return tokens, logits, torch.tensor(scores)


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
@pytest.mark.parametrize("wide", [False, True], ids=["tiny", "exact-width"])
def test_qwen3_decode_one_process(tmp_path, wide):
    path = str(tmp_path / "qwen3.bundle")
    c, header = _write_model(path, wide)
    prompt = [7, c.vocab - 1, 11, 1053]
    n = len(prompt) + (1 if wide else 7)
    tokens, logits, scores = _reference(path, prompt, n)
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}
    capacity, slots = 256, 32
    func = make_decode(c, shapes, capacity, slots)
    with Session([(func, [])]) as session:
        weights = bundle.load(session, path)
        tables = decode_fp16.rope_tables(c, capacity)
        rope = [session.buffer(t.nbytes) for t in tables]
        for buf, table in zip(rope, tables, strict=True):
            buf.write(table)
        kv = [session.buffer(c.kv_heads * c.layers * capacity * c.head_dim * 2) for _ in range(2)]
        # Start with NaNs in every unused KV row. Later repeats also reuse
        # valid rows without clearing the cache.
        for buf in kv:
            buf.write(bytes.fromhex("007e") * (buf.nbytes // 2))
        x, mix, ff, cand, ids, out, logp, sampling, xs = [
            session.buffer(4 * count) for count in (c.dim, c.dim, c.ff, 4 * qwen.NW, slots, c.vocab, slots, 2, c.dim)
        ]
        args = [*(weights[k] for k in qwen.BUNDLE_ARGS), *rope, *kv, x, mix, ff, cand, ids, out, logp, sampling, xs]

        def run(scale=0.0, seed=0, split=False):
            ids.write(torch.tensor(prompt, dtype=torch.int32))
            sampling.write(torch.tensor([scale, seed], dtype=torch.float32))
            for start, count in [(0, 3), (3, n - 3)] if split else [(0, n)]:
                session.pipeline([(session.kernels[0], 0, [*args, 0, len(prompt), Session.STEP + start])], count)
            generated = torch.frombuffer(bytearray(ids.read((n + 1) * 4)), dtype=torch.int32).tolist()
            assert all(0 <= t < c.vocab for t in generated)
            observed = torch.frombuffer(bytearray(logp.read((len(prompt) - 1) * 4)), dtype=torch.float32)
            torch.testing.assert_close(observed, scores, rtol=1e-3, atol=1e-3)
            return generated

        assert run() == tokens
        actual = torch.frombuffer(bytearray(out.read()), dtype=torch.float32)
        torch.testing.assert_close(actual, logits, rtol=1e-3, atol=1e-3 * logits.abs().max().item())
        assert run(split=True) == tokens
        sampled = run(1.0, 37)
        assert run(1.0, 37, split=True) == sampled
        assert run(1.0, 37 + (1 << 16)) != sampled
