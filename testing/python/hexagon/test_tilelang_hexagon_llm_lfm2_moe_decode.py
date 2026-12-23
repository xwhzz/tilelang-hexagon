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
from llm_test_utils import DEVICE, MULTI_PROCESS  # noqa: E402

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


def reference(path, tokens, steps) -> tuple:
    """BundleModel's decode of tokens[:steps], step by step: each step's
    logits, each layer's output residual and each MoE layer's routes, and
    the state after the last step."""
    model = BundleModel(path).decode_model
    layer, route = model._layer, model._route
    hidden, routes = {}, {}

    def record_layer(i, x, state, slot):
        out = layer(i, x, state, slot)
        hidden[i] = out[-1].clone()
        return out

    def record_route(i, x):
        sel, wts = route(i, x)
        routes[i] = sel[-1].numpy(), wts[-1].numpy()
        return sel, wts

    model._layer, model._route = record_layer, record_route
    state, out = model.new_state(), []
    with torch.no_grad():
        for t in range(steps):
            logits = model.decode(int(tokens[t]), state)
            out.append({"logits": logits.numpy(), "hidden": dict(hidden), "routes": dict(routes)})
    return model, out, state


def _rel(got, want) -> float:
    return float(np.abs(np.asarray(got, np.float64) - want).max() / np.abs(want).max())


def check_run(c, path, parts, run, *, logits_tol, state_tol, label=""):
    """Check a run of the stage kernels `parts` against the reference.

    run["steps"][t] holds, after step t, the tokens, the last stage's logits
    and scores, the residual the last cut handed on (xs), and each stage's x
    and part scratch; run["state"] holds each stage's kv_k, kv_v and
    conv_state after the last step. Returns the largest differences."""
    steps = len(run["steps"])
    tokens = run["steps"][-1]["tokens"]
    assert tokens[: len(PROMPT)].tolist() == PROMPT
    model, ref, state = reference(path, tokens, steps)
    w, eps, E, K = model.w, c.eps, c.moe.experts, c.moe.top_k
    stats = {"logits": 0.0, "xs": 0.0, "weights": 0.0, "parts": 0.0, "routes": 0, "kv": 0.0, "conv": 0.0}
    for t, (dev, want) in enumerate(zip(run["steps"], ref)):
        logits = dev["logits"].reshape(-1)
        stats["logits"] = max(stats["logits"], _rel(logits, want["logits"]))
        if t + 1 >= len(PROMPT):
            # Greedy from the last forced step on: the reference's argmax.
            assert dev["tokens"][t + 1] == int(np.argmax(want["logits"])), f"{label} step {t}"
        else:
            logp = torch.log_softmax(torch.from_numpy(want["logits"]).double(), -1)[PROMPT[t + 1]].item()
            assert abs(dev["scores"][t] - logp) <= 1e-3 * max(1.0, abs(logp)), f"{label} step {t}"
        if len(parts) > 1:
            # Each stage overwrites xs: the last cut's residual remains.
            stats["xs"] = max(stats["xs"], _rel(dev["xs"].reshape(-1), want["hidden"][parts[-2].stop - 1].numpy()))
        for i, layers in enumerate(parts):
            last = layers.stop - 1
            if not c.is_moe_layer(last):
                continue
            # The stage's last MoE layer from the kernel's own residual after
            # out_proj (x): the routes of its normed vector, and each slot's
            # weighted expert output (part) the reference's expert for it.
            p = f"model.layers.{last}.feed_forward."
            x = torch.from_numpy(dev["x"][i].reshape(-1).copy())
            hf = model.normalize(x, w[f"model.layers.{last}.ffn_norm.weight"], eps).numpy()
            sel, wts, _ = moe.route(moe.sigmoid(moe.router_logits(hf, w[p + "gate.weight"].numpy())), w[p + "expert_bias"].numpy(), K)
            ref_sel, ref_wts = want["routes"][last]
            assert sel.tolist() == ref_sel.tolist(), f"{label} step {t} layer {last}: routes {sel.tolist()}, reference {ref_sel.tolist()}"
            stats["weights"] = max(stats["weights"], _rel(wts, ref_wts))
            xq, sa = moe.quantize(hf)
            outputs = []
            for e in range(E):
                q = f"{p}experts.{e}."
                w13 = torch.cat([w[q + "w1.weight"], w[q + "w3.weight"]]).double().numpy()
                outputs.append(moe.linear(w[q + "w2.weight"].double().numpy(), *moe.hidden(w13, xq, sa)))
            part = dev["part"][i].reshape(K, -1)
            for k in range(K):
                error = [_rel(part[k], wts[k] * y) for y in outputs]
                # Another expert's output differs entirely, so the slot's
                # expert is the reference's.
                assert int(np.argmin(error)) == sel[k] and sorted(error)[1] > 0.1, f"{label} step {t} slot {k}: {error}"
                stats["parts"] = max(stats["parts"], error[sel[k]])
            stats["routes"] += 1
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
    print(f"\n{label}: " + ", ".join(f"{k} {v:.2e}" if isinstance(v, float) else f"{k} {v}" for k, v in stats.items()))
    assert stats["logits"] <= logits_tol and stats["xs"] <= state_tol and stats["weights"] <= state_tol, stats
    assert stats["kv"] <= state_tol and stats["conv"] <= state_tol and stats["parts"] <= state_tol, stats
    return stats


# ---------------------------------------------------------------- host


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
    block and the head's every 16 blocks; the libm exp of the routing; and
    the experts' w2 in the dense w2's ring."""
    c, path = moe_bundle
    shapes = {k: tuple(t["shape"]) for k, t in bundle.read_header(path)["tensors"].items()}
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    for layers, meetings in ((range(5), 4 + 6 + 3 + 5 + 3 + 2), (range(3), 4 + 6 + 3), (range(3, 5), 5 + 3 + 2)):
        ((_, src, _, _),) = lower_kernels([(stage_kernel.make_decode(c, shapes, MAX_POS, MAX_TOKENS, layers), [])], target=target)
        assert src.count("tl_cooperative_checkpoint(") == meetings, layers
        assert len(re.findall(r"[^_a-z]exp\(", src)) == sum(map(c.is_moe_layer, layers))
        arena, shared = map(int, re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src).groups())
        assert shared == c.moe.experts * c.dim * 4 and NW * arena + shared <= 8 << 20
    ((_, src, _, _),) = lower_kernels(
        [(stage_kernel.make_decode(c, shapes, MAX_POS, MAX_TOKENS, range(3), cooperative=False), [])], target=target
    )
    assert "TL_HEXAGON_USES_COOPERATIVE" not in src and src.count("tl_grid_sync(") == 4 + 4 + 3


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
