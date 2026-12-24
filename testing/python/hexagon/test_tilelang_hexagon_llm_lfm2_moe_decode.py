"""The staged LFM2-MoE Q4 decode (engine/kernels/lfm/decode_moe_q4.py): its
stages' slices and arguments, its lowering, and runs on the device against
the host decode reference. The simulator tests (..._decode_sim.py) share the
helpers here.

A run feeds the prompt and then the kernels' own tokens, and checks each
step against BundleModel's decode arithmetic, teacher-forced with those
tokens: the logits, the residual each stage hands on, the routes of each
stage's last MoE layer, and finally the KV cache and conv state.
"""

import re
import sys
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
import pytest
import torch

from tilelang.hexagon.runtime.session import lower_kernels

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/hexagon/llm"))
from engine.kernels.common.q4 import NW  # noqa: E402
from engine.kernels.lfm import decode_moe_q4 as stage_kernel  # noqa: E402
from engine.kernels.lfm.decode_q4 import rope_tables  # noqa: E402
from engine.model.config import CONV, FULL, Config, MoE  # noqa: E402
from engine.model.tiny import tiny_lfm2_moe_decode  # noqa: E402
from engine.weights import bundle, moe  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from llm_test_utils import DEVICE, MULTI_PROCESS, ROUTE_TIE, near_tie_routes  # noqa: E402

MAX_POS, MAX_TOKENS = 64, 16
PROMPT = [1, 523, 77, 3001]
STEPS = 7  # four forced steps, then three greedy ones
# Stage 0: conv and attention (dense), conv (MoE); stage 1: attention and conv (MoE).
CUT = 3
# Placements of the tiny model's layers: one stage; the two of CUT; and three,
# whose first ends with a dense layer and whose middle one has one conv layer.
SPLITS = [(), (CUT,), (2, CUT)]
SPLIT_IDS = ["one_stage", "two_stages", "three_stages"]
BITS = {"int4": 4, "int8": 8, "int32": 32, "float16": 16, "float32": 32}
# The largest differences from the reference, relative to the largest value:
# of the logits, and of the residual, routing weights, expert outputs and
# state. The SwiGLU's HVX sigmoid, within about 1e-6 of the reference's, and
# fp32 sums in another order move some values across an int16 rounding
# boundary, and a flipped code moves every row of the next projection; each
# layer's quantized inputs then differ from the reference's in more codes. So
# perturbing the reference's own sigmoid by 1e-7 to 1e-6 moves its logits by
# 1.6e-4 to 1.9e-4 over these steps. The kernels, in hexagon-sim, are within
# 2.1e-4 of the logits and 2.6e-4 of the state on v79 and v73.
LOGITS_TOL = 1e-3
STATE_TOL = 1e-3
# The kernels route from their own residual, the reference from its own, and
# the two differ as above: in hexagon-sim, the scores (sigmoid plus bias) of
# a stage's last MoE layer from the kernels' residual differ from the
# reference's by up to 9.3e-5 on v79 and 1.1e-4 on v73 (check_run's
# "scores"). Experts whose scores lie closer than this may trade places.
MODEL_ROUTE_TIE = 5e-4


def stages(c, cuts=()) -> list:
    bounds = (0, *cuts, c.layers)
    return [range(a, b) for a, b in zip(bounds, bounds[1:])]


@pytest.fixture(scope="module")
def moe_bundle(tmp_path_factory):
    """The tiny LFM2-MoE (tiny_lfm2_moe_decode), rounded to nearest into a Q4 bundle."""
    c, w = tiny_lfm2_moe_decode()
    path = str(tmp_path_factory.mktemp("lfm2_moe_decode") / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w))
    return c, path


def nbytes(arg) -> int:
    shape, dtype = arg
    return prod(shape) * BITS[dtype] // 8


def _raw(path, header, name) -> np.ndarray:
    return bundle.read_tensor(path, header, name).contiguous().view(torch.uint8).reshape(-1).numpy()


def stage_inputs(c, header, path, layers, args) -> dict:
    """The initial bytes of each buffer argument of the kernel of stage
    `layers`: its slices of the bundle, the RoPE tables, zero KV and conv
    state, the prompt and greedy sampling. Scratch and outputs start as NaN,
    and so do the placeholders, which no step reads."""
    ranges = stage_kernel.stage_ranges(c, layers)
    tables = dict(zip(("cos", "sin"), rope_tables(c, MAX_POS)))
    out = {}
    for name, arg in args.items():
        shape, n = arg[0], nbytes(arg)
        t = header["tensors"].get(name)
        if name in ranges and ranges[name][1]:
            start, count = ranges[name]
            entry = t["nbytes"] // t["shape"][0]
            data = _raw(path, header, name)[start * entry : (start + count) * entry]
        elif name not in ranges and t is not None and tuple(shape) == tuple(t["shape"]):
            data = _raw(path, header, name)
        elif name in tables and shape[0] == MAX_POS:
            data = tables[name].numpy()
        elif name == "tokens":
            data = np.full(shape, -1, np.int32)
            data[: len(PROMPT)] = PROMPT
        elif name in ("kv_k", "kv_v", "conv_state", "sampling"):
            data = np.zeros(n, np.uint8)
        else:
            data = np.full(n // 4, np.nan, np.float32) if n % 4 == 0 else np.zeros(n, np.uint8)
        data = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        assert data.nbytes == n, (name, data.nbytes, n)
        out[name] = data
    return out


def reference(model, tokens, steps, overrides=None) -> tuple:
    """BundleModel's decode arithmetic (`model`, its decode_model) on
    tokens[:steps], step by step: each step's logits, each layer's output
    residual and each MoE layer's routes (experts, weights and scores), and
    the state after the last step. `overrides` {(step, layer): experts}
    teacher-forces the routes there, weighted as the model weighs them."""
    overrides = overrides or {}
    hidden, routes, step = {}, {}, [0]
    m = model.c.moe

    def record_layer(i, x, state, slot):
        out = type(model)._layer(model, i, x, state, slot)
        hidden[i] = out[-1].clone()
        return out

    def record_route(i, x):
        p = f"model.layers.{i}.feed_forward."
        s = moe.sigmoid(moe.router_logits(x.numpy(), model.w[p + "gate.weight"].numpy()))
        sel, wts, score = moe.route(s, model.w[p + "expert_bias"].numpy(), m.top_k)
        if (step[0], i) in overrides:
            sel = np.asarray(overrides[step[0], i])[None]
            wts = moe.weights(s, sel)
        routes[i] = sel[-1], wts[-1], score[-1]
        return torch.from_numpy(sel), torch.from_numpy(wts)

    model._layer, model._route = record_layer, record_route
    state, out = model.new_state(), []
    with torch.no_grad():
        for t in range(steps):
            step[0] = t
            logits = model.decode(int(tokens[t]), state)
            out.append({"logits": logits.numpy(), "hidden": dict(hidden), "routes": dict(routes)})
    return out, state


def _rel(got, want) -> float:
    return float(np.abs(np.asarray(got, np.float64) - want).max() / np.abs(want).max())


def _margin(score, sel) -> float:
    """How close a choice of experts sel is to another: its weakest score
    over the best of the others."""
    free = np.ones(len(score), bool)
    free[sel] = False
    return float(np.float64(score[sel]).min() - np.float64(score[free]).max())


def _swaps(score, sel, tie) -> list:
    """The choices a kernel may make instead of sel at a near tie: one of its
    experts for another whose score lies within `tie`, in score order."""
    out = []
    for a in sel:
        for b in set(range(len(score))) - set(sel):
            if abs(np.float64(score[a]) - score[b]) < tie:
                out.append([int(e) for e in sorted((b if e == a else e for e in sel), key=lambda e: (-score[e], e))])
    return out


def _identify(part, outputs) -> tuple:
    """The expert of a weighted output `part`: the one of `outputs` (each
    expert's output, unweighted) that it is a multiple of. Returns the
    expert, how far part is from that multiple, and from the next best."""
    fits = sorted((_rel(part, float(np.dot(part, y) / np.dot(y, y)) * y), e) for e, y in enumerate(outputs))
    return fits[0][1], fits[0][0], fits[1][0]


def _compare(c, model, parts, run, overrides, logits_tol, label):
    """One pass of check_run with the reference teacher-forced at
    `overrides`: the statistics, or the first (step, layer), experts and
    kind of a near-tie route that the reference must take instead."""
    steps, K, E = len(run["steps"]), c.moe.top_k, c.moe.experts
    tokens = run["steps"][-1]["tokens"]
    ref, state = reference(model, tokens, steps, overrides)
    w = model.w
    stats = {"logits": 0.0, "xs": 0.0, "weights": 0.0, "parts": 0.0, "scores": 0.0, "routes": 0, "sigmoid ties": 0, "reordered": 0}
    observed = {(t, layers.stop - 1) for t in range(steps) for layers in parts if c.is_moe_layer(layers.stop - 1)}
    for t, (dev, want) in enumerate(zip(run["steps"], ref)):
        for i, layers in enumerate(parts):
            last = layers.stop - 1
            if not c.is_moe_layer(last):
                continue
            # The stage's last MoE layer from the kernel's own residual after
            # its out_proj (x): the routes of its normed vector, and the
            # expert of each slot's weighted output (part).
            p = f"model.layers.{last}.feed_forward."
            x = torch.from_numpy(dev["x"][i].reshape(-1).copy())
            hf = model.normalize(x, w[f"model.layers.{last}.ffn_norm.weight"], c.eps).numpy()
            s = moe.sigmoid(moe.router_logits(hf, w[p + "gate.weight"].numpy()))
            own_sel, _, own_score = moe.route(s, w[p + "expert_bias"].numpy(), K)
            xq, sa = moe.quantize(hf)
            outputs = []
            for e in range(E):
                q = f"{p}experts.{e}."
                w13 = torch.cat([w[q + "w1.weight"], w[q + "w3.weight"]]).double().numpy()
                outputs.append(moe.linear(w[q + "w2.weight"].double().numpy(), *moe.hidden(w13, xq, sa)))
            part = dev["part"][i].reshape(K, -1)
            sel = []
            for k in range(K):
                e, error, other = _identify(part[k], outputs)
                # Another expert's output differs entirely.
                assert other > 0.1, f"{label} step {t} slot {k}: no expert's output fits"
                sel.append(e)
            sel = np.array(sel)
            # From the same residual the kernel's routes are the model's but
            # at the HVX sigmoid's near ties.
            stats["sigmoid ties"] += near_tie_routes(sel, own_sel, own_score, ROUTE_TIE)
            wts = moe.weights(s, sel)
            stats["parts"] = max(stats["parts"], *(_rel(part[k], wts[k] * outputs[sel[k]]) for k in range(K)))
            ref_sel, ref_wts, ref_score = want["routes"][last]
            stats["scores"] = max(stats["scores"], float(np.abs(np.float64(own_score) - ref_score).max()))
            stats["routes"] += 1
            if set(sel) != set(ref_sel):
                # From its own residual the kernel may take other experts only
                # at a near tie. The reference takes them too from here on.
                near_tie_routes(sel, ref_sel, ref_score, MODEL_ROUTE_TIE)
                assert (t, last) not in overrides, f"{label} step {t} layer {last}: {sel.tolist()} after teacher-forcing"
                return (t, last), sel.tolist(), "observed"
            stats["reordered"] += int(not np.array_equal(sel, ref_sel))
            stats["weights"] = max(stats["weights"], _rel(moe.weights(s, ref_sel), ref_wts))
        rel = _rel(dev["logits"].reshape(-1), want["logits"])
        if rel > logits_tol:
            # Only a near tie the test cannot observe may explain it: a route
            # of a MoE layer that is not a stage's last, which the kernel
            # broke the other way, if teacher-forcing the reference to that
            # route brings the logits back.
            for u in range(t + 1):
                for layer in c.moe_layers:
                    if (u, layer) in observed or (u, layer) in overrides:
                        continue
                    sel_u, _, score_u = ref[u]["routes"][layer]
                    for alt in _swaps(score_u, sel_u, MODEL_ROUTE_TIE):
                        trial, _ = reference(model, tokens, t + 1, {**overrides, (u, layer): alt})
                        if all(_rel(run["steps"][v]["logits"].reshape(-1), trial[v]["logits"]) <= logits_tol for v in range(t + 1)):
                            return (u, layer), alt, "inferred"
            pytest.fail(f"{label} step {t}: logits {rel:.2e} from the reference, and no near-tie route explains it")
        stats["logits"] = max(stats["logits"], rel)
        if t + 1 >= len(PROMPT):
            # Greedy from the last forced step on: the reference's argmax,
            # unless a near-tie route came before.
            token, argmax = int(dev["tokens"][t + 1]), int(np.argmax(want["logits"]))
            if token != argmax:
                assert any(u <= t for u, _ in overrides), f"{label} step {t}: token {token}, the reference's {argmax}"
                print(f"{label} step {t}: token {token}, the reference's {argmax}, after a near-tie route")
        else:
            logp = torch.log_softmax(torch.from_numpy(want["logits"]).double(), -1)[PROMPT[t + 1]].item()
            assert abs(dev["scores"][t] - logp) <= 1e-3 * max(1.0, abs(logp)), f"{label} step {t}"
        if len(parts) > 1:
            # Each stage overwrites xs: the last cut's residual remains.
            stats["xs"] = max(stats["xs"], _rel(dev["xs"].reshape(-1), want["hidden"][parts[-2].stop - 1].numpy()))
    stats["kv"] = stats["conv"] = 0.0
    ai = ci = 0
    for i, layers in enumerate(parts):
        kv_k, kv_v, conv = (run["state"][i][k] for k in ("kv_k", "kv_v", "conv_state"))
        a = c_ = 0
        for layer in layers:
            if c.is_attention(layer):
                for got, want in ((kv_k, state.k[ai]), (kv_v, state.v[ai])):
                    got = got.reshape(-1, c.kv_heads, MAX_POS, c.head_dim)[a, :, :steps]
                    stats["kv"] = max(stats["kv"], _rel(got, want.numpy()))
                a, ai = a + 1, ai + 1
            else:
                got = conv.reshape(-1, 2, c.dim)[c_]
                stats["conv"] = max(stats["conv"], _rel(got, state.conv[ci].numpy()))
                c_, ci = c_ + 1, ci + 1
    return stats


def check_run(c, path, parts, run, *, logits_tol, state_tol, label=""):
    """Check a run of the stage kernels `parts` against the reference.

    run["steps"][t] holds, after step t, the tokens, the last stage's logits
    and scores, the residual the last cut handed on (xs), and each stage's x
    and part scratch; run["state"] holds each stage's kv_k, kv_v and
    conv_state after the last step.

    The kernels route with the HVX sigmoid, the reference with an fp64 one,
    each from its own residual, so near ties may break apart. Where the
    kernel took other experts, the reference is teacher-forced to them: at a
    stage's last MoE layer, whose experts the test reads, or at another
    whose alternative explains the logits. Returns the largest differences
    and the counts of such routes."""
    assert run["steps"][-1]["tokens"][: len(PROMPT)].tolist() == PROMPT
    model = BundleModel(path).decode_model
    overrides, kinds = {}, {"observed": 0, "inferred": 0}
    while True:
        result = _compare(c, model, parts, run, overrides, logits_tol, label)
        if isinstance(result, dict):
            break
        key, sel, kind = result
        print(f"{label}: step {key[0]} layer {key[1]} took experts {sel}, a near tie ({kind}); teacher-forcing the reference")
        overrides[key], kinds[kind] = sel, kinds[kind] + 1
    stats = {**result, "near ties": kinds["observed"], "inferred": kinds["inferred"]}
    print(f"\n{label}: " + ", ".join(f"{k} {v:.2e}" if isinstance(v, float) else f"{k} {v}" for k, v in stats.items()))
    assert stats["xs"] <= state_tol and stats["weights"] <= state_tol and stats["parts"] <= state_tol, stats
    assert stats["kv"] <= state_tol and stats["conv"] <= state_tol and stats["scores"] < MODEL_ROUTE_TIE, stats
    return stats


# ---------------------------------------------------------------- host


def _as_kernels(c, path, parts, overrides) -> dict:
    """The run that stage kernels taking the routes `overrides` would leave:
    the reference's own, teacher-forced there, in check_run's format."""
    model = BundleModel(path).decode_model
    tokens = np.full(MAX_TOKENS, -1, np.int32)
    tokens[: len(PROMPT)] = PROMPT
    residuals, outputs = {}, {}
    add_ffn, moe_parts = type(model)._add_ffn, type(model)._moe_parts

    def record_add_ffn(layer, h, residual):
        residuals[layer] = residual[-1].numpy().copy()
        return add_ffn(model, layer, h, residual)

    def record_moe_parts(layer, x):
        out = moe_parts(model, layer, x)
        outputs[layer] = out[:, -1].numpy().copy()
        return out

    model._add_ffn, model._moe_parts = record_add_ffn, record_moe_parts
    lasts = [layers.stop - 1 for layers in parts]
    run = {"steps": []}
    for t in range(STEPS):
        ref, state = reference(model, tokens, t + 1, overrides)
        if t + 1 >= len(PROMPT):
            tokens[t + 1] = int(np.argmax(ref[t]["logits"]))
        scores = np.full(MAX_TOKENS, np.nan, np.float32)
        for u in range(min(t + 1, len(PROMPT) - 1)):
            scores[u] = torch.log_softmax(torch.from_numpy(ref[u]["logits"]).double(), -1)[PROMPT[u + 1]].item()
        xs = ref[t]["hidden"][parts[-2].stop - 1].numpy() if len(parts) > 1 else None
        x = [residuals.get(layer, np.zeros(c.dim, np.float32)) for layer in lasts]
        part = [outputs.get(layer, np.zeros((c.moe.top_k, c.dim), np.float32)) for layer in lasts]
        run["steps"].append({"tokens": tokens.copy(), "logits": ref[t]["logits"], "scores": scores, "xs": xs, "x": x, "part": part})
    run["state"], ai, ci = [], 0, 0
    for layers in parts:
        La = sum(map(c.is_attention, layers))
        kv = np.zeros((2, max(La, 1), c.kv_heads, MAX_POS, c.head_dim), np.float32)
        conv = np.zeros((max(len(layers) - La, 1), 2, c.dim), np.float32)
        for layer in layers:
            if c.is_attention(layer):
                a = sum(map(c.is_attention, range(layers.start, layer)))
                kv[0, a, :, :STEPS], kv[1, a, :, :STEPS] = state.k[ai].numpy(), state.v[ai].numpy()
                ai += 1
            else:
                conv[layer - layers.start - sum(map(c.is_attention, range(layers.start, layer)))] = state.conv[ci].numpy()
                ci += 1
        run["state"].append({"kv_k": kv[0], "kv_v": kv[1], "conv_state": conv})
    return run


@pytest.mark.parametrize("observed", [True, False], ids=["stage_last_layer", "other_layer"])
def test_check_run_teacher_forces_near_ties(moe_bundle, monkeypatch, observed):
    """A run that took the other expert at the reference's closest call to
    route, at a layer the test observes or at another: check_run counts it
    and teacher-forces the reference where the tie covers that call, and
    fails where it does not."""
    c, path = moe_bundle
    parts = stages(c, (CUT,))
    model = BundleModel(path).decode_model
    own = _as_kernels(c, path, parts, {})
    ref, _ = reference(model, own["steps"][-1]["tokens"], STEPS)
    lasts = {layers.stop - 1 for layers in parts}
    calls = sorted(
        (_margin(score, sel), t, layer)
        for t in range(STEPS)
        for layer in c.moe_layers
        if (layer in lasts) == observed
        for sel, _, score in [ref[t]["routes"][layer]]
    )
    for margin, t, layer in calls:
        sel, _, score = ref[t]["routes"][layer]
        (alt,) = _swaps(score, sel, margin * 1.01)
        run = _as_kernels(c, path, parts, {(t, layer): alt})
        # The other expert must change the logits for the test to see it.
        if _rel(run["steps"][t]["logits"], own["steps"][t]["logits"]) > 10 * LOGITS_TOL:
            break
    # This run takes the other expert from the reference's own residual, not
    # from one that favors it, as a kernel would: both ties must cover it.
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "ROUTE_TIE", 2 * margin)
    monkeypatch.setattr(module, "MODEL_ROUTE_TIE", 2 * margin)
    stats = check_run(c, path, parts, run, logits_tol=LOGITS_TOL, state_tol=STATE_TOL, label=f"took {alt} at step {t} layer {layer}")
    assert (stats["near ties"], stats["inferred"]) == ((1, 0) if observed else (0, 1))
    monkeypatch.setattr(module, "MODEL_ROUTE_TIE", margin / 2)
    with pytest.raises((AssertionError, pytest.fail.Exception), match="route 0|no near-tie route"):
        check_run(c, path, parts, run, logits_tol=LOGITS_TOL, state_tol=STATE_TOL)


def _real_config():
    attention = (2, 6, 10, 14, 18, 21)
    return Config(
        vocab=65536,
        dim=2048,
        ff=7168,
        heads=32,
        kv_heads=8,
        head_dim=64,
        layer_types=tuple(FULL if i in attention else CONV for i in range(24)),
        model_type="lfm2_moe",
        moe=MoE(experts=32, top_k=4, ff=1792, dense_layers=2),
    )


def real_shapes(c) -> dict:
    """The tensor shapes of an LFM2-8B-A1B bundle, without its weights."""
    D, HD, E = c.dim, c.head_dim, c.moe.experts
    weights = {"model.embedding_norm.weight": torch.ones(D)}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        weights[p + "operator_norm.weight"] = weights[p + "ffn_norm.weight"] = torch.ones(D)
        if c.is_attention(i):
            weights[p + "self_attn.q_layernorm.weight"] = weights[p + "self_attn.k_layernorm.weight"] = torch.ones(HD)
        else:
            weights[p + "conv.conv.weight"] = torch.ones(D, 1, 3)
        if c.is_moe_layer(i):
            weights[p + "feed_forward.gate.weight"] = torch.zeros(E, D)
            weights[p + "feed_forward.expert_bias"] = torch.zeros(E)
    tensors, _ = build_tensors(c, weights)
    return {name: tuple(t[2]) for name, t in tensors.items()}


def test_stage_slices_of_the_phone_placement():
    c = _real_config()
    first, second = stage_kernel.stage_ranges(c, range(13)), stage_kernel.stage_ranges(c, range(13, 24))
    # Layers 0-12 hold 3 attention and 10 conv layers, 2 dense and 11 MoE.
    assert first["attn.qkv"] == first["q_norm"] == (0, 3) and first["conv.in_proj.scale"] == first["conv"] == (0, 10)
    assert first["ffn.w13"] == (0, 2) and first["moe.router"] == (0, 11) and first["moe.w13"] == first["moe.w2.scale"] == (0, 352)
    assert first["out_proj"] == first["op_norm"] == (0, 13)
    assert second["attn.qkv"] == (3, 3) and second["conv"] == (10, 8) and second["ffn.w2"] == (2, 0)
    assert second["moe.bias"] == (11, 11) and second["moe.w13"] == (352, 352) and second["ffn_norm"] == (13, 11)
    shapes = real_shapes(c)
    a = stage_kernel.stage_shapes(c, shapes, range(13), 4096, 4096)
    b = stage_kernel.stage_shapes(c, shapes, range(13, 24), 4096, 4096)
    assert list(a) == list(stage_kernel.BUFFER_ARGS)
    assert a["moe.w13"] == ((352, 1, 3584, 2048), "int4") and a["moe.w2"] == ((352, 2, 2048, 896), "int4")
    assert a["ffn.w2"] == ((2, 8, 2048, 896), "int4") and a["kv_k"] == ((3, 8, 4096, 64), "float32")
    assert a["embed"] == ((65536, 2048), "int8") and nbytes(a["head"]) == nbytes(a["final_norm"]) == 128
    assert nbytes(b["embed"]) == nbytes(b["ffn.w13"]) == nbytes(b["ffn.w2.scale"]) == nbytes(b["ff"]) == 128
    assert b["head"] == ((1, 1, 65536, 2048), "int8") and b["logits"] == ((1, 65536), "float32")
    assert b["part"] == ((4, 2048), "float32") and b["conv_state"] == ((8, 2, 2048), "float32")
    # The largest buffer, a stage's w13 experts, is 1.29 GB.
    assert max(nbytes(arg) for arg in (*a.values(), *b.values())) == 2583691264 // 2


def test_stage_shapes_reject_what_the_kernel_cannot_run(moe_bundle):
    c, path = moe_bundle
    shapes = {k: tuple(t["shape"]) for k, t in bundle.read_header(path)["tensors"].items()}
    args = stage_kernel.stage_shapes(c, shapes, range(3, 5), MAX_POS, MAX_TOKENS)
    # No dense layer in the second stage: its dense FFN is placeholders.
    assert nbytes(args["ffn.w13"]) == nbytes(args["ff"]) == nbytes(args["embed.scale"]) == 128
    for layers in (range(0), range(2, 6), range(0, 5, 2)):
        with pytest.raises(ValueError, match="invalid LFM2-MoE stage"):
            stage_kernel.stage_shapes(c, shapes, layers, MAX_POS, MAX_TOKENS)
    with pytest.raises(ValueError, match="whole 64-position blocks"):
        stage_kernel.stage_shapes(c, shapes, range(5), 100, MAX_TOKENS)
    with pytest.raises(ValueError, match="one selected expert each"):
        stage_kernel.stage_shapes(replace(c, moe=MoE(experts=8, top_k=2, ff=256, dense_layers=2)), shapes, range(5), MAX_POS, MAX_TOKENS)
    with pytest.raises(ValueError, match="moe.w2 shape"):
        stage_kernel.stage_shapes(c, {**shapes, "moe.w2": (24, 2, 512, 128)}, range(5), MAX_POS, MAX_TOKENS)
    with pytest.raises(ValueError, match="kv_k takes .* more than a buffer's 2 GiB"):
        stage_kernel.stage_shapes(c, shapes, range(5), 1 << 20, MAX_TOKENS)


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_tiny_stages_lower(moe_bundle, arch):
    """Three meetings a MoE layer and four a dense one, attention's one a key
    block and the head's every 16 blocks; no libm call; and the VTCM
    budget."""
    c, path = moe_bundle
    shapes = {k: tuple(t["shape"]) for k, t in bundle.read_header(path)["tensors"].items()}
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    for layers, meetings in ((range(5), 4 + 6 + 3 + 5 + 3 + 2), (range(3), 4 + 6 + 3), (range(3, 5), 5 + 3 + 2)):
        ((_, src, _, _),) = lower_kernels([(stage_kernel.make_decode(c, shapes, MAX_POS, MAX_TOKENS, layers), [])], target=target)
        assert src.count("tl_cooperative_checkpoint(") == meetings, layers
        assert not re.search(r"[^_a-z]exp\(", src)
        arena, shared = map(int, re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src).groups())
        assert shared == c.moe.experts * c.dim * 4 and NW * arena + shared <= 8 << 20
    ((_, src, _, _),) = lower_kernels(
        [(stage_kernel.make_decode(c, shapes, MAX_POS, MAX_TOKENS, range(3), cooperative=False), [])], target=target
    )
    assert "TL_HEXAGON_USES_COOPERATIVE" not in src and src.count("tl_grid_sync(") == 4 + 4 + 3


def test_gang_shapes(moe_bundle):
    """A gang member's half of what the workers own, and all of the rest."""
    c = _real_config()
    shapes = real_shapes(c)
    halved = set()
    for layers in (range(12), range(12, 24)):
        whole = stage_kernel.stage_shapes(c, shapes, layers, 4096, 4096)
        half = stage_kernel.stage_shapes(c, shapes, layers, 4096, 4096, tensor_parallel=True)
        halved |= {k for k in whole if k in half and nbytes(half[k]) * 2 == nbytes(whole[k])}
    projections = stage_kernel.projection_args((*stage_kernel.PROJECTIONS, "head"))
    assert halved == {*projections, "embed", "embed.scale", "kv_k", "kv_v", "conv_state", "part"}
    # One gang holds all layers, which are over a buffer's 2 GiB unhalved.
    a = stage_kernel.stage_shapes(c, shapes, range(24), 4096, 4096, tensor_parallel=True)
    assert list(a) == list(stage_kernel.GANG_ARGS)
    assert a["moe.w13"] == ((704, 1, 1792, 2048), "int4") and a["attn.qkv"] == ((6, 1, 1536, 2048), "int4")
    assert a["kv_k"] == ((6, 4, 4096, 64), "float32") and a["conv_state"] == ((18, 2, 1024), "float32")
    assert a["cand"] == ((8, 4), "float32") and a["ff"] == ((1, 7168), "float32") and a["control"] == ((1024,), "int32")
    # LFM2-24B-A2B's dense FFN has 92 blocks: 46 a member, 12 a worker.
    c24 = replace(c, ff=11776, moe=replace(c.moe, experts=64, ff=1536))
    b = stage_kernel.stage_shapes(c24, real_shapes(c24), range(12), 4096, 4096, tensor_parallel=True)
    assert b["ffn.w13"][0][2] == 11776 and stage_kernel.dense_blocks(c24) == 12 and stage_kernel.dense_blocks(c) == 7
    c, path = moe_bundle
    shapes = {k: tuple(t["shape"]) for k, t in bundle.read_header(path)["tensors"].items()}
    # The second stage has no dense layer, but its experts share the buffer.
    b = stage_kernel.stage_shapes(c, shapes, range(3, 5), MAX_POS, MAX_TOKENS, tensor_parallel=True)
    assert nbytes(b["ffn.w13"]) == nbytes(b["embed"]) == 128 and b["ff"] == ((1, 1024), "float32")
    odd = replace(c, moe=replace(c.moe, ff=384))
    with pytest.raises(ValueError, match="whole blocks of each half FFN"):
        stage_kernel.stage_shapes(odd, shapes, range(5), MAX_POS, MAX_TOKENS, tensor_parallel=True)


@pytest.mark.parametrize("ff", [1024, 1536], ids=["even", "uneven_dense_shares"])
def test_gang_stages_lower(ff):
    """Four gang barriers a layer, one more to embed and one for the head,
    each between two local meetings."""
    c = replace(tiny_lfm2_moe_decode()[0], ff=ff)
    shapes = real_shapes(c)
    for layers, ends in ((range(5), 2), (range(3), 1), (range(3, 5), 1)):
        func = stage_kernel.make_decode(c, shapes, MAX_POS, MAX_TOKENS, layers, tensor_parallel=True)
        ((_, src, params, _),) = lower_kernels([(func, [])], target={"kind": "hexagon", "mcpu": "hexagonv73"})
        assert len(params) == len(stage_kernel.GANG_ARGS) + 4
        assert src.count("tl_gang_barrier(") == 4 * len(layers) + ends
        for before, after in zip(src.split("tl_gang_barrier("), src.split("tl_gang_barrier(")[1:]):
            assert before.rindex("tl_cooperative_checkpoint(") > before.rindex("_wait(")
            assert after.index("tl_cooperative_checkpoint(") < after.index("tl_gang_ok()")
        arena, shared = map(int, re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src).groups())
        assert NW * arena + shared <= 8 << 20


# ---------------------------------------------------------------- device


class DeviceRun:
    """The stage kernels of `parts` in a Session on `processes` DSP
    processes, stage i on process i % processes, with their arguments."""

    def __init__(self, c, path, parts, processes):
        from tilelang.backend.target import determine_target
        from tilelang.hexagon.runtime.session import Session

        self.parts, self.step = parts, Session.STEP
        self.header = bundle.read_header(path)
        shapes = {k: tuple(t["shape"]) for k, t in self.header["tensors"].items()}
        self.args = [stage_kernel.stage_shapes(c, shapes, layers, MAX_POS, MAX_TOKENS) for layers in parts]
        self.inputs = [stage_inputs(c, self.header, path, layers, a) for layers, a in zip(parts, self.args)]
        kernels = [(stage_kernel.make_decode(c, shapes, MAX_POS, MAX_TOKENS, layers), []) for layers in parts]
        self.session = Session(kernels, target=determine_target("hexagon", return_object=True), processes=processes)
        try:
            # Both ends read and write the token, and xs crosses each cut.
            shared = {name: self.session.buffer(nbytes(self.args[0][name]), list(range(processes))) for name in ("tokens", "xs")}
            self.views = []
            for i, args in enumerate(self.args):
                # One allocation a stage, each argument at a whole HVX register.
                offsets, end = {}, 0
                for name in args:
                    if name not in shared:
                        offsets[name] = end
                        end += -(-nbytes(args[name]) // 128) * 128
                buf = self.session.buffer(end, [i % processes])
                self.views.append({name: shared[name] if name in shared else buf.at(offsets[name], nbytes(args[name])) for name in args})
            self.calls = [
                (self.session.kernels[i], i % processes, [view[k] for k in stage_kernel.BUFFER_ARGS] + [0, len(PROMPT)])
                for i, view in enumerate(self.views)
            ]
        except BaseException:
            self.session.close()
            raise

    def close(self):
        self.session.close()

    def _read(self, i, name, dtype=np.float32):
        return np.frombuffer(self.views[i][name].read(), dtype).copy()

    def _snapshot(self):
        step = {"tokens": self._read(-1, "tokens", np.int32), "logits": self._read(-1, "logits"), "scores": self._read(-1, "scores")}
        step["xs"] = self._read(0, "xs")
        step["x"] = [self._read(i, "x") for i in range(len(self.parts))]
        step["part"] = [self._read(i, "part") for i in range(len(self.parts))]
        return step

    def run(self, step_by_step=True) -> dict:
        """STEPS steps from the initial arguments: the run for check_run. A
        pipeline call a step, or all of them in one call, after which the
        run holds the last step's outputs only."""
        for view, inputs in zip(self.views, self.inputs):
            for name, data in inputs.items():
                view[name].write(data.tobytes())
        run = {"steps": []}
        for s0, count in [(s, 1) for s in range(STEPS)] if step_by_step else [(0, STEPS)]:
            self.session.pipeline([(k, p, [*a, self.step + s0]) for k, p, a in self.calls], count)
            run["steps"].append(self._snapshot())
        run["state"] = [{k: self._read(i, k) for k in ("kv_k", "kv_v", "conv_state")} for i in range(len(self.parts))]
        return run


def same_bytes(a: dict, b: dict) -> bool:
    """Whether two runs ended with the same tokens, logits and state, bit for bit."""
    x, y = a["steps"][-1], b["steps"][-1]
    pairs = [(x[k], y[k]) for k in ("tokens", "logits")]
    pairs += [(p[k], q[k]) for p, q in zip(a["state"], b["state"]) for k in p]
    return all(np.array_equal(u.view(np.int32), v.view(np.int32)) for u, v in pairs)


@DEVICE
@pytest.mark.parametrize("cuts", SPLITS, ids=SPLIT_IDS)
def test_stages_match_the_reference_device(moe_bundle, cuts):
    """Step by step against the reference; then all steps in one pipeline
    call, which must end with the same bytes."""
    c, path = moe_bundle
    parts = stages(c, cuts)
    device = DeviceRun(c, path, parts, 1)
    try:
        run = device.run()
        check_run(c, path, parts, run, logits_tol=LOGITS_TOL, state_tol=STATE_TOL, label=f"{len(parts)} stage(s), one process")
        assert same_bytes(run, device.run(step_by_step=False))
    finally:
        device.close()


@DEVICE
@MULTI_PROCESS
def test_two_processes_match_one_device(moe_bundle):
    """The two stages on two DSP processes: the reference, and the bytes of
    the same kernels on one process."""
    c, path = moe_bundle
    parts = stages(c, (CUT,))
    runs = []
    for processes in (2, 1):
        device = DeviceRun(c, path, parts, processes)
        try:
            runs.append(device.run())
        finally:
            device.close()
    check_run(c, path, parts, runs[0], logits_tol=LOGITS_TOL, state_tol=STATE_TOL, label="2 stages, two processes")
    assert same_bytes(*runs)
