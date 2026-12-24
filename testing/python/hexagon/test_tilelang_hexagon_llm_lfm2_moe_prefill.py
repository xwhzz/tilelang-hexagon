"""The LFM2-MoE W8A8 prefill (engine/kernels/lfm/prefill_moe_w8a8.py): its
shapes and lowering, its host emulation (BundleModel and StreamedW8A8Model
with token_batch), and, on the device, the tiny model's prompt through the
prefill against the same prompt through forced decode and against the host.

The simulator tests (..._prefill_sim.py) check the HVX and DMA parts; the
simulator has no HMX, so the whole kernel runs only on the device.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tilelang.hexagon.runtime.session import lower_kernels

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.kernels.lfm import prefill_moe_w8a8 as pk  # noqa: E402
from engine.model.tiny import tiny_lfm2_moe_decode  # noqa: E402
from engine.weights import bundle, evaluate  # noqa: E402
from engine.weights.evaluate import BundleModel, StreamedW8A8Model  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from llm_test_utils import DEVICE, MULTI_PROCESS  # noqa: E402
from test_tilelang_hexagon_llm_lfm2_moe_decode import _real_config, real_shapes  # noqa: E402
from test_tilelang_hexagon_llm_lfm2_moe_stages import host_session as host_session  # noqa: E402

ROWS, MAX_POS = 128, 512
N = 300  # three batches of up to 128 rows, the last partial
CONTINUE = 8  # greedy tokens after the prompt
# The largest differences of the prefill's KV cache and conv state from
# forced decode's, relative to the largest value. The prefill's projections
# take int8 activations and weights, the decode's int16 activations, so a
# projection differs by about 1% (one dense w1 1.1%, a MoE FFN 2.3% on the
# host). Each layer's input moves by that, and moves some routes past their
# 4th-5th margins, which changes those rows' expert outputs entirely. On the
# host, this prompt's prefill arithmetic leaves a state within 0.153 (KV)
# and 0.012 (conv) of its decode arithmetic's, on v79 and v73 alike.
DECODE_TOL = 0.3
# The device's prefill against the host's emulation of it, per position:
# the largest difference over the KV heads, relative to the cache's largest
# value. The emulation sums in another order, so int8 codes and near-tie
# routes can flip. Its normalized rows perturbed by a relative 1e-6 move
# the positions by 1.4e-2 (median), up to 0.146, and the conv state by up
# to 4.9e-3, the continuation not at all. A wrong expert, row or wait moves
# most positions by O(1).
HOST_MEDIAN_TOL = 0.05
HOST_TOL = 0.3
# Layer by layer, each fed the device's own input, the noise does not add
# up: the host's perturbed rows move no row of a layer's output by more
# than 6.9e-3 of the output's largest value (1.8e-2 in the dense first
# layer), nor its state by more than 1.9e-3. A MoE bug moves some layer's
# rows by 0.09 to 0.16: the top two experts' weights swapped, an expert's
# w2 another's, or a row's last weight its first's.
LAYER_TOL = 0.04
LAYER_ROWS = 120  # one batch, its last 64-row chunk partial


@pytest.fixture(scope="module")
def moe_bundle(tmp_path_factory):
    """The tiny LFM2-MoE (tiny_lfm2_moe_decode), rounded to nearest into a Q4 bundle."""
    c, w = tiny_lfm2_moe_decode()
    path = str(tmp_path_factory.mktemp("lfm2_moe_prefill") / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w))
    return c, path


def _prompt(c, n=N) -> list:
    return torch.randint(0, c.vocab, (n,), generator=torch.Generator().manual_seed(17)).tolist()


def _half_tables(monkeypatch):
    """Exact fp16 sigmoid and exp2 in place of the simulator's tables."""
    values = torch.arange(65536).short().view(torch.float16)
    monkeypatch.setattr(evaluate, "backend_half_tables", lambda arch: (values.sigmoid(), values.exp2()))


# ---------------------------------------------------------------- shapes


@pytest.mark.parametrize("tb", [512, 1024])
def test_phone_stage_shapes(tb):
    """The phone's stages of LFM2-8B-A1B, cut at 13: the dense w2 in 128-row
    passes of its eight K-slices, the experts' in passes of up to 512 rows,
    both in 1024 packed rows; and the batch's scratch."""
    c = _real_config()
    shapes = real_shapes(c)
    first, second = range(13), range(13, 24)
    plan = pk.schedule(c, shapes, first, tb)
    assert (plan.parts, plan.fq, plan.parts_e, plan.fq_e) == (8, 896, 2, 896)
    assert (plan.slab, plan.slab_e, plan.aq_rows) == (128, 512, 1024)
    assert plan.slots == 4 * tb + 512
    a = pk.prefill_shapes(c, shapes, first, tb, 4096, 4096)
    b = pk.prefill_shapes(c, shapes, second, tb, 4096, 4096)
    assert list(a) == list(pk.BUFFER_ARGS)
    assert a["hid"] == ((tb, 7168), "float16") and b["hid"] == ((tb, 2048), "float16")
    assert a["queries"] == ((32, tb, 64), "float16") and a["codes"] == ((tb, 2048), "uint8")
    assert b["expert_out"] == ((4 * tb + 512, 2048), "float32") and b["batch_x"] == ((tb, 2048), "float32")
    assert a["moe.w13"] == ((352, 1, 3584, 2048), "int4") and b["kv_k"] == ((3, 8, 4096, 64), "float32")
    assert a["embed"] == ((65536, 2048), "int8") and b["embed"] == ((1, 128), "int8")
    # A stage of dense layers alone has no MoE scratch.
    dense = pk.prefill_shapes(c, shapes, range(2), tb, 4096, 4096)
    assert dense["codes"] == ((1, 128), "uint8") and dense["expert_out"] == ((1, 32), "float32")
    with pytest.raises(ValueError, match="whole 128-position blocks"):
        pk.prefill_shapes(c, shapes, first, tb, 4032, 4096)
    with pytest.raises(ValueError, match="multiple of 128 rows"):
        pk.schedule(c, shapes, first, 100)


@pytest.mark.parametrize(("arch", "workers"), [("v73", 4), ("v79", 6)])
def test_tiny_stages_lower(moe_bundle, arch, workers):
    """Every barrier unconditional: per layer five, a dense FFN's four and a
    MoE FFN's seven, and the first stage's embedding one; the router's
    accurate sigmoid beside SwiGLU's fast one; the VTCM budget."""
    c, path = moe_bundle
    shapes = {k: tuple(t["shape"]) for k, t in bundle.read_header(path)["tensors"].items()}
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    for layers, meetings in ((range(5), 1 + 5 + 4 + 7), (range(3, 5), 5 + 7), (range(1), 1 + 5 + 4)):
        func = pk.make_prefill(c, shapes, ROWS, MAX_POS, MAX_POS, layers, workers=workers)
        ((name, src, _, _),) = lower_kernels([(func, [])], target=target)
        assert name == f"prefill_lfm2_moe_{layers.start}_{layers.stop}_kernel"
        assert src.count("tl_cooperative_checkpoint(") == meetings, layers
        arena, shared = map(int, re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src).groups())
        assert workers * arena + shared <= 8 << 20
        assert not re.search(r"[^_a-z]exp\(", src)
        if c.is_moe_layer(layers.stop - 1):
            assert "tl_hvx_sigmoid(" in src and "tl_hvx_sigmoid_fast(" in src and "(double)" in src
        else:
            assert "tl_hvx_sigmoid(" not in src
        assert "HAP_perf_get_pcycles" not in src


def test_tensor_parallel_shapes():
    """A gang member's arguments for LFM2-8B-A1B: halves of the weights, the
    state, the queries' heads and the experts' output columns, and the
    exchanges of whole rows."""
    c = _real_config()
    shapes, tb = real_shapes(c), 1024
    a = pk.prefill_shapes(c, shapes, range(24), tb, 4096, 4096, tensor_parallel=True)
    assert tuple(a) == pk.GANG_ARGS
    half, whole = (pk.prefill_shapes(c, shapes, range(13), tb, 4096, 4096, tensor_parallel=tp) for tp in (True, False))
    for name in ("batch_x", "hid", "codes", "moe.router", "conv", "tokens"):
        assert half[name] == whole[name], name
    assert a["moe.w13"] == ((704, 1, 1792, 2048), "int4") and a["moe.w2"] == ((704, 2, 1024, 896), "int4")
    assert a["embed"] == ((32768, 2048), "int8") and a["kv_k"] == ((6, 4, 4096, 64), "float32")
    assert a["conv_state"] == ((18, 2, 1024), "float32") and a["queries"] == ((16, tb, 64), "float16")
    assert a["expert_out"] == ((4 * tb + 512, 1024), "float32")
    # 64 rows past the last: an expert's last store covers a whole block.
    assert a["hidden"] == ((4 * tb + 64, 1792), "float16")
    # Of 32 rows: scales, experts, weights and 4 groups' counts of 32 experts.
    assert a["routes"] == ((tb // 64, 2 * (32 * 9 + 4 * 32)), "int32")
    dense = pk.prefill_shapes(c, shapes, range(2), tb, 4096, 4096, tensor_parallel=True)
    assert dense["hidden"] == ((1, 64), "float16") and dense["routes"] == ((1, 32), "int32")
    with pytest.raises(ValueError, match="needs 4 workers per cDSP, got 6"):
        pk.make_prefill(c, shapes, tb, 4096, 4096, workers=6, tensor_parallel=True)


@pytest.mark.parametrize("profile", [False, True], ids=["plain", "profile"])
def test_tensor_parallel_stages_lower(moe_bundle, profile):
    """One kernel for both members, its barriers unconditional. Gang barriers:
    the embedding's, the operator's two, a dense FFN's two and a MoE FFN's
    three, each between two of the workers' own."""
    c, path = moe_bundle
    shapes = {k: tuple(t["shape"]) for k, t in bundle.read_header(path)["tensors"].items()}
    target = {"kind": "hexagon", "mcpu": "hexagonv73"}
    # The other barriers: three in the operator, three in a dense FFN and
    # seven in a MoE FFN.
    for layers, gang, local in ((range(5), 1 + 2 + 2 + 3, 3 + 3 + 7), (range(3, 5), 2 + 3, 3 + 7), (range(1), 1 + 2 + 2, 3 + 3)):
        func = pk.make_prefill(c, shapes, ROWS, MAX_POS, MAX_POS, layers, workers=4, tensor_parallel=True, profile=profile)
        assert len(func.params) == len(pk.GANG_ARGS) + 4 + profile
        ((name, src, _, _),) = lower_kernels([(func, [])], target=target)
        assert name == f"prefill_lfm2_moe_tp_{layers.start}_{layers.stop}_kernel"
        assert src.count("tl_gang_barrier(") == gang, layers
        assert src.count("tl_cooperative_checkpoint(") == 2 * gang + local, layers
        assert "tl_gang_ok(" in src


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_profiled_stage_lowers(moe_bundle, arch):
    """--profile-prefill: the profile follows the buffer arguments, and the
    kernel meets at the same barriers; without it, the kernel's arguments
    are the buffers and the three scalars alone."""
    c, path = moe_bundle
    shapes = {k: tuple(t["shape"]) for k, t in bundle.read_header(path)["tensors"].items()}
    plain = pk.make_prefill(c, shapes, ROWS, MAX_POS, MAX_POS, workers=4)
    func = pk.make_prefill(c, shapes, ROWS, MAX_POS, MAX_POS, workers=4, profile=True)
    assert len(plain.params) == len(pk.BUFFER_ARGS) + 3 and len(func.params) == len(plain.params) + 1
    times = func.buffer_map[func.params[len(pk.BUFFER_ARGS)]]
    assert tuple(times.shape) == pk.profile_shape(c, range(c.layers), ROWS, MAX_POS, 4, False) and times.dtype == "int64"
    ((name, src, _, _),) = lower_kernels([(func, [])], target={"kind": "hexagon", "mcpu": "hexagon" + arch})
    assert name == "prefill_lfm2_moe_0_5_kernel"
    assert src.count("tl_cooperative_checkpoint(") == 1 + 5 + 4 + 7 and "HAP_perf_get_pcycles" in src


# ---------------------------------------------------------------- host emulation


def test_streamed_emulation_matches_eager(moe_bundle, monkeypatch):
    """StreamedW8A8Model, a layer of converted panels at a time, gives
    BundleModel's prefill arithmetic bit for bit, in the same batches; the
    continuation is the decode's."""
    c, path = moe_bundle
    _half_tables(monkeypatch)
    eager = BundleModel(path, token_batch=True, rows=ROWS)
    streamed = StreamedW8A8Model(path, rows=ROWS)
    ids = torch.tensor(_prompt(c))
    with torch.no_grad():
        s1, s2 = eager.new_state(), streamed.new_state()
        h1, h2 = eager.run(ids, s1), streamed.run(ids, s2)
        assert torch.equal(h1, h2) and s1.pos == s2.pos == N
        for a, b in zip(s1.k + s1.v + s1.conv, s2.k + s2.v + s2.conv):
            assert torch.equal(a, b)
        # Layer-major windows take the same batches.
        assert torch.equal(streamed.layer_major([ids])[0], h1)
        assert streamed.generate(ids, 3) == eager.generate(ids, 3)
    assert eager.batches(300) == [(0, 128), (128, 256), (256, 300)]
    adaptive = BundleModel(path, token_batch=True)
    assert adaptive.batches(1000) == [(0, 512), (512, 1000)] and adaptive.batches(1500) == [(0, 1024), (1024, 1500)]


def test_emulated_moe_ffn_is_the_decodes_within_int8_rounding(moe_bundle, monkeypatch):
    """A MoE layer's prefill FFN on the decode's routes: within the W8A8
    rounding of the decode's, and its rows' experts summed in top-k order."""
    c, path = moe_bundle
    _half_tables(monkeypatch)
    prefill = BundleModel(path, token_batch=True, rows=ROWS)
    decode = BundleModel(path).decode_model
    layer = c.moe_layers[0]
    torch.manual_seed(1)
    x = torch.randn(200, c.dim)
    with torch.no_grad():
        h = prefill.normalize(x, prefill.w[f"model.layers.{layer}.ffn_norm.weight"], c.eps)
        got = prefill._moe_prefill(layer, h, x) - x
        want = decode._moe(layer, h)
    assert (got - want).abs().max() <= 0.04 * want.abs().max()
    # Zero routing weights leave the residual.
    monkeypatch.setattr(BundleModel, "_route", lambda self, layer, x: (decode._route(layer, x)[0], torch.zeros(len(x), c.moe.top_k)))
    assert torch.equal(prefill._moe_prefill(layer, h, x), x)


def test_moe_bundles_have_no_fp16_prefill(moe_bundle):
    with pytest.raises(ValueError, match="no fp16 prefill"):
        BundleModel(moe_bundle[1], prefill_int8="all")


def test_quantize_eval_w8a8(moe_bundle, monkeypatch, tmp_path, capsys):
    """quantize.py --eval --w8a8 scores LFM2-MoE with the streamed prefill
    emulation; --prefill has no LFM2-MoE arithmetic."""
    import quantize

    c, path = moe_bundle
    _half_tables(monkeypatch)
    windows = [torch.tensor(_prompt(c, 64))]
    monkeypatch.setattr(quantize, "text_windows", lambda *args: windows)
    monkeypatch.setattr(sys, "argv", ["quantize", "--model", "ckpt", "--eval", path, "--text", "text", "--windows", "1", "--w8a8"])
    quantize.main()
    ppl = float(capsys.readouterr().out.rsplit("ppl ", 1)[1])
    model = StreamedW8A8Model(path)
    assert np.isfinite(ppl) and ppl == round(evaluate.perplexity(model, windows), 4)
    monkeypatch.setattr(sys, "argv", ["quantize", "--model", "ckpt", "--eval", path, "--text", "text", "--prefill"])
    with pytest.raises(SystemExit):
        quantize.main()
    assert "LFM2-MoE support --w8a8 or streamed decode" in capsys.readouterr().err


# ---------------------------------------------------------------- device


def _rel(got, want) -> float:
    return float((got - want).abs().max() / want.abs().max())


def _run(c, path, prompt, **options) -> dict:
    """The tiny model on the device through the Decoder, as Decoder.stream
    runs a prompt: all but its last token through forced decode, then the
    continuation from the last; the state and the continuation. Then the
    same through the prefill, twice."""
    from engine.runtime.decoder import Decoder

    n, out = len(prompt) - 1, {}
    d = Decoder(path, max_pos=MAX_POS, max_tokens=MAX_POS, prefill_rows=options.pop("prefill_rows", ROWS), **options)
    try:
        out["stages"] = [st.layers for st in d.stages]
        assert d.w8a8 and d.prefill_rows
        caches = [buf for st in d.stages if any(map(c.is_attention, st.layers)) for buf in st.kv]

        def tails():
            # The cache past the prompt, [n, MAX_POS).
            return [np.frombuffer(buf.read(), np.float32).reshape(-1, c.kv_heads, MAX_POS, c.head_dim)[:, :, n:].copy() for buf in caches]

        d.reset()
        d.run(prompt[:-1], 0, n, n)
        out["decode"] = (d.kv_positions(n), d.conv_states())
        out["decode_ids"], _ = d.run(prompt[-1:], n, CONTINUE, 1)
        continued = tails()
        for repeat in range(2):
            d.reset()
            d.prefill(prompt[:-1], 0)
            state = (d.kv_positions(n), d.conv_states())
            # The prefill writes the prompt's positions alone.
            assert all(np.array_equal(a, b) for a, b in zip(continued, tails()))
            if repeat:
                # The same prefill again: the same bytes.
                for (k0, v0, _), (k1, v1, _) in zip(out["prefill"][0], state[0]):
                    assert torch.equal(k0, k1) and torch.equal(v0, v1)
                assert torch.equal(out["prefill"][1], state[1])
            out["prefill"] = state
        out["prefill_ids"], _ = d.run(prompt[-1:], n, CONTINUE, 1)
        return out
    finally:
        d.close()


def check_prefill(c, path, run, prompt, label):
    """The prefill's state against forced decode's (DECODE_TOL) and against
    the host's emulation of the prefill; the continuations alike."""
    (kv_p, conv_p), (kv_d, conv_d) = run["prefill"], run["decode"]
    kv = max(max(_rel(k, kd), _rel(v, vd)) for (k, v, _), (kd, vd, _) in zip(kv_p, kv_d))
    conv = _rel(conv_p, conv_d)
    host = BundleModel(path, token_batch=True, arch=_arch(), rows=ROWS)
    state = host.new_state()
    with torch.no_grad():
        host.run(torch.tensor(prompt[:-1]), state)
        want_kv, want_conv = list(zip(state.k, state.v)), torch.stack(state.conv)
        ids = [prompt[-1]]
        for _ in range(CONTINUE):
            ids.append(int(host.decode(ids[-1], state).argmax()))
    # Per position, the largest difference from the host relative to the
    # cache's largest value; its median in each cache. A gross bug moves
    # most positions of a cache past the noise.
    rows = [
        (got - want).abs().amax(dim=(0, 2)) / want.abs().max()
        for (k, v, _), (want_k, want_v) in zip(kv_p, want_kv, strict=True)
        for got, want in ((k, want_k), (v, want_v))
    ]
    stats = {
        "kv": kv,
        "conv": conv,
        "host kv median": max(float(e.median()) for e in rows),
        "host kv max": max(float(e.max()) for e in rows),
        "host conv": _rel(conv_p, want_conv),
    }
    print(
        f"\n{label}: stages {[(r.start, r.stop) for r in run['stages']]}, ids {run['prefill_ids'][1:]}, "
        + ", ".join(f"{k} {v:.2e}" for k, v in stats.items())
    )
    assert kv <= DECODE_TOL and conv <= DECODE_TOL, stats
    assert run["prefill_ids"] == run["decode_ids"] == ids, (run["prefill_ids"], run["decode_ids"], ids)
    assert stats["host kv median"] <= HOST_MEDIAN_TOL and stats["host kv max"] <= HOST_TOL and stats["host conv"] <= HOST_TOL, stats


def _emulated_run(c, path, prompt, model) -> dict:
    """What _run reports of kernels that compute as `model`, a token-batch
    BundleModel, prefills: its state and continuation, and the decode
    arithmetic's."""
    decode = BundleModel(path).decode_model
    out = {"stages": [range(c.layers)]}
    for key, m in (("prefill", model), ("decode", decode)):
        state = m.new_state()
        with torch.no_grad():
            if key == "prefill":
                m.run(torch.tensor(prompt[:-1]), state)
            else:
                for token in prompt[:-1]:
                    m.decode(token, state)
            n = len(prompt) - 1
            out[key] = ([(k.clone(), v.clone(), torch.arange(n)) for k, v in zip(state.k, state.v)], torch.stack(state.conv).clone())
            ids = [prompt[-1]]
            for _ in range(CONTINUE):
                ids.append(int(m.decode(ids[-1], state).argmax()))
        out[key + "_ids"] = ids
    return out


def test_device_check_accepts_the_emulation_only(moe_bundle, monkeypatch):
    """check_prefill passes a run that computes as the host's emulation, and
    fails one whose experts read the wrong rows."""
    c, path = moe_bundle
    _half_tables(monkeypatch)
    prompt = _prompt(c)
    check_prefill(c, path, _emulated_run(c, path, prompt, BundleModel(path, token_batch=True, rows=ROWS)), prompt, "the emulation")

    class Shifted(BundleModel):
        """Each expert's rows take the next row's codes: a gather off by one."""

        def _swiglu_rows(self, p, x):
            return super()._swiglu_rows(p, torch.cat([x[1:], x[:1]]) if ".experts." in p else x)

    with pytest.raises(AssertionError, match="host kv median"):
        check_prefill(c, path, _emulated_run(c, path, prompt, Shifted(path, token_batch=True, rows=ROWS)), prompt, "rows off by one")


def check_layers(c, path, prompt, outputs, kv, conv, label, model=None):
    """Each layer of the host's emulation (or `model`) fed the device's input
    to it, the embedding or the last layer's output: its output rows and its
    state against the device's (LAYER_TOL)."""
    host = model or BundleModel(path, token_batch=True, arch=_arch(), rows=ROWS)
    x, worst, ai, ci = host.embed(torch.tensor(prompt)), [], 0, 0
    with torch.no_grad():
        for layer in range(c.layers):
            state = host.new_state(layer)
            want = host._layer(layer, x, state, 0)
            rows = (outputs[layer] - want).abs().amax(-1) / want.abs().max()
            if c.is_attention(layer):
                got, ai = (kv[ai][0], kv[ai][1]), ai + 1
                own = max(_rel(got[0], state.k[0]), _rel(got[1], state.v[0]))
            else:
                own, ci = _rel(conv[ci], state.conv[0]), ci + 1
            worst.append((float(rows.max()), int((rows > 1e-2).sum()), own))
            x = outputs[layer]
    print(f"\n{label}: " + "; ".join(f"layer {i} rows {m:.1e} ({n} past 1e-2), state {s:.1e}" for i, (m, n, s) in enumerate(worst)))
    assert all(m <= LAYER_TOL and s <= LAYER_TOL for m, _, s in worst), worst


def _arch():
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.target import hexagon_arch

    return hexagon_arch(determine_target("hexagon", return_object=True))


def test_layer_check_accepts_the_emulation_only(moe_bundle, monkeypatch):
    """check_layers passes layers that compute as the host's emulation, and
    fails a MoE layer whose expert runs another's w2."""
    c, path = moe_bundle
    _half_tables(monkeypatch)
    prompt = _prompt(c, LAYER_ROWS)

    class WrongExpert(BundleModel):
        def _moe_prefill(self, layer, x, residual):
            name = f"model.layers.{layer}.feed_forward.experts.%d.w2.weight"
            saved, self.w[name % 3] = self.w[name % 3], self.w[name % 4]
            try:
                return super()._moe_prefill(layer, x, residual)
            finally:
                self.w[name % 3] = saved

    for cls, ok in ((BundleModel, True), (WrongExpert, False)):
        device = cls(path, token_batch=True, rows=ROWS)
        x, outputs, state = device.embed(torch.tensor(prompt)), [], device.new_state()
        with torch.no_grad():
            for layer in range(c.layers):
                x = device._layer(layer, x, state, state_slot(c, layer))
                outputs.append(x)
        kv = [(k, v, None) for k, v in zip(state.k, state.v)]
        host = BundleModel(path, token_batch=True, rows=ROWS)
        if ok:
            check_layers(c, path, prompt, outputs, kv, torch.stack(state.conv), "the emulation", host)
        else:
            with pytest.raises(AssertionError):
                check_layers(c, path, prompt, outputs, kv, torch.stack(state.conv), "a wrong expert", host)


def state_slot(c, layer):
    """The layer's index in the model's attention or conv state."""
    return sum(c.is_attention(i) == c.is_attention(layer) for i in range(layer))


DEVICE_PLACEMENTS = [
    pytest.param({"processes": 1}, id="one"),
    pytest.param({"processes": 2}, id="two", marks=MULTI_PROCESS),
    pytest.param({"streamed": True}, id="streamed"),
]


@DEVICE
@pytest.mark.parametrize("options", DEVICE_PLACEMENTS)
def test_prefill_matches_forced_decode_device(moe_bundle, options):
    c, path = moe_bundle
    prompt = _prompt(c)
    check_prefill(c, path, _run(c, path, prompt, **options), prompt, f"prefill {options}")


def _profile_run(c, path, prompt) -> list:
    """The prompt through the prefill, two stages on two processes, without
    and with --profile-prefill: the states, and the profile's phases, counters
    and experts."""
    from engine.runtime.decoder import Decoder

    out = []
    for profile in (False, True):
        d = Decoder(path, max_pos=MAX_POS, max_tokens=MAX_POS, prefill_rows=ROWS, processes=2, profile_prefill=profile)
        try:
            d.reset()
            d.prefill(prompt, 0)
            run = {"state": (d.kv_positions(len(prompt)), d.conv_states())}
            if profile:
                run["phases"], run["counters"] = d.prefill_profile(len(prompt), details=True)
                run["rows"], run["cycles"] = d.prefill_expert_profile(len(prompt))
            out.append(run)
        finally:
            d.close()
    return out


@DEVICE
def test_profiled_prefill_device(moe_bundle):
    """--profile-prefill leaves the state as it is without it, byte for byte;
    every layer's phases ran on every worker; a MoE layer's experts took each
    valid row top_k times, and their cycles are the sum of their phases."""
    from engine.kernels.common.profile_prefill import MOE_COUNTERS, MOE_PHASES

    c, path = moe_bundle
    prompt = _prompt(c)[:-1]
    plain, profiled = _profile_run(c, path, prompt)
    for (k1, v1, _), (k2, v2, _) in zip(plain["state"][0], profiled["state"][0]):
        assert torch.equal(k1, k2) and torch.equal(v1, v2)
    assert torch.equal(plain["state"][1], profiled["state"][1])
    phases, counters, rows, cycles = (profiled[k] for k in ("phases", "counters", "rows", "cycles"))
    experts = [MOE_PHASES.index(name) for name in ("gather", "gate/up", "hidden quantize", "down")]
    for b, valid in enumerate((ROWS, ROWS, len(prompt) - 2 * ROWS)):
        for layer in range(c.layers):
            moe = c.is_moe_layer(layer)
            ran = ["operator norm", "conv or QKV", "operator quant", "out + residual", "gate/up", "hidden quantize", "down"]
            ran += ["norm and route", "routing table", "gather", "combine"] if moe else ["FFN norm"]
            ran += ["attention"] if c.is_attention(layer) else []
            assert all((phases[b, layer, :, MOE_PHASES.index(name)] > 0).all() for name in ran), (b, layer)
            # A phase's wait at its barriers is part of it.
            assert (counters[b, layer, :, :, MOE_COUNTERS.index("barrier")] <= phases[b, layer]).all()
            if moe:
                assert (rows[b, layer] == rows[b, layer, 0]).all() and rows[b, layer, 0].sum() == valid * c.moe.top_k
                assert torch.equal(cycles[b, layer].sum(-1), phases[b, layer][:, experts].sum(-1))
    per_batch = phases.sum((1, 3)).float().mean(-1).tolist()
    print(f"\nprofiled prefill, {len(prompt)} rows: the same state; layer cycles a worker by batch {per_batch}")


def _one_process(monkeypatch, parts):
    """Plan the stages `parts` on one process, their weights streamed: the
    kernels of a layer split's stages, or of a stage a layer, on one process."""
    from engine.runtime import stages

    def plan(c, header, max_pos, max_tokens, placement):
        chosen = stages._stages(parts, streamed=True)
        buffers = stages._lfm2_moe_buffers(c, header, max_pos, max_tokens, chosen, True, arch=placement.arch, rows=placement.rows)
        buffers.check()
        return chosen, buffers

    monkeypatch.setattr(stages, "_plan_lfm2_moe", plan)


@DEVICE
@MULTI_PROCESS
def test_two_processes_match_one_device(moe_bundle, monkeypatch):
    """The layer split's stages on two processes, and the same stages, the
    same kernels, on one: the same bytes."""
    c, path = moe_bundle
    prompt = _prompt(c)
    two = _run(c, path, prompt, processes=2)
    _one_process(monkeypatch, two["stages"])
    one = _run(c, path, prompt, streamed=True)
    assert one["stages"] == two["stages"]
    for (k1, v1, _), (k2, v2, _) in zip(one["prefill"][0], two["prefill"][0]):
        assert torch.equal(k1, k2) and torch.equal(v1, v2)
    assert torch.equal(one["prefill"][1], two["prefill"][1]) and one["prefill_ids"] == two["prefill_ids"]


@pytest.mark.skipif(
    __import__("os").environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or __import__("os").environ.get("TL_HEXAGON_DOMAINS") != "3,4",
    reason="requires both SA8650 cDSPs",
)
def test_domains_match_the_reference_device(moe_bundle):
    """The layer split over both cDSPs against forced decode and the host,
    and the bytes of the same kernels on one cDSP."""
    c, path = moe_bundle
    prompt = _prompt(c)
    across = _run(c, path, prompt, domains=[3, 4])
    check_prefill(c, path, across, prompt, "prefill domains [3, 4]")
    local = _run(c, path, prompt, domains=[3, 3])
    for (k1, v1, _), (k2, v2, _) in zip(across["prefill"][0], local["prefill"][0]):
        assert torch.equal(k1, k2) and torch.equal(v1, v2)
    assert torch.equal(across["prefill"][1], local["prefill"][1]) and across["prefill_ids"] == local["prefill_ids"]


def _exact_run(path, rows, prompt, **options) -> tuple:
    """Prompts of several lengths and positions through the prefill, then
    greedy, streamed and chat tokens; and the state, residual and logits that
    each leaves."""
    from engine.runtime.decoder import Decoder

    max_pos = 2048 if rows == "auto" else MAX_POS
    d = Decoder(path, max_pos=max_pos, max_tokens=max_pos, prefill_rows=rows, **options)
    try:
        ids, tensors = [], []

        def prefill(tokens, pos0=0):
            d.prefill(tokens, pos0)
            n, R = len(tokens), d.prefill_rows
            if n > 2:
                R = 512 if d.adaptive_prefill and n < 1024 else R
                last = (n - 1) % R + 1
                tensors.append(torch.frombuffer(bytearray(d.batch_x.read(last * d.c.dim * 4)), dtype=torch.float32))
            tensors.extend([d.conv_states(), *(t for k, v, _ in d.kv_positions(pos0 + n) for t in (k, v))])

        def continue_from(token, pos0):
            out, logits = d.run([token], pos0, CONTINUE, 1)
            ids.append(out)
            tensors.append(logits)

        n = len(prompt) - 1
        # Whole and partial batches; three tokens, whose routes leave experts
        # without rows; and one and two tokens, through forced decode.
        for count in (n, 3, 2, 1):
            d.reset()
            prefill(prompt[:count])
            continue_from(prompt[count], count)
        # The prompt in parts: the later ones start within a batch and within
        # a block of rows, the last continues a decode.
        d.reset()
        prefill(prompt[:70])
        prefill(prompt[70:n], 70)
        continue_from(prompt[n], n)
        prefill(prompt[:37], n + CONTINUE)
        continue_from(prompt[37], n + CONTINUE + 37)
        # Streamed tokens, and a chat whose second turn continues the first
        # and whose third departs from the second's reply.
        streamed = [t for part in d.stream(prompt[:200], 6) for t in part]
        assert streamed == d.generate(prompt[:200], 6)
        chat, turns = prompt[:200], []
        for extra in (prompt[200:240], prompt[240:280], []):
            turns.append([t for part in d.stream(chat, 6, reuse=True) for t in part])
            tensors.extend([d.conv_states(), *(t for k, v, _ in d.kv_positions(len(chat) + 5) for t in (k, v))])
            chat = [*chat, *(turns[-1] if len(turns) == 1 else turns[-1][:1]), *extra]
        return (ids, streamed, turns), tensors
    finally:
        d.close()


@pytest.mark.skipif(
    __import__("os").environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or __import__("os").environ.get("TL_HEXAGON_DOMAINS") != "3,4",
    reason="requires both SA8650 cDSPs",
)
@pytest.mark.parametrize(("processes", "rows"), [(2, ROWS), (4, ROWS), (2, "auto")], ids=["one_pair", "two_pairs", "adaptive"])
def test_tensor_parallel_prefill_device(moe_bundle, processes, rows):
    """One and two process pairs against the layer split's W8A8 prefill, bit
    for bit; the adaptive kernel with a 1024-row batch and a partial one."""
    c, path = moe_bundle
    prompt = _prompt(c, 1100 if rows == "auto" else N)
    want, want_tensors = _exact_run(path, rows, prompt, domains=[3, 4])
    got, tensors = _exact_run(path, rows, prompt, tensor_parallel=True, processes=processes)
    assert got == want
    for i, (a, b) in enumerate(zip(tensors, want_tensors, strict=True)):
        assert torch.isfinite(a).all() and torch.equal(a, b), i


def _layers_run(c, path, prompt, monkeypatch) -> tuple:
    """A stage a layer on one process, each stage's kernel a pipeline call
    of one batch: each layer's output residual (batch_x), then the KV cache
    and the conv state."""
    from engine.runtime import stages
    from engine.runtime.decoder import Decoder

    _one_process(monkeypatch, [range(i, i + 1) for i in range(c.layers)])
    d = Decoder(path, max_pos=MAX_POS, max_tokens=MAX_POS, prefill_rows=ROWS, streamed=True)
    try:
        n, outputs = len(prompt), []
        d.reset()
        d._write_tokens(prompt, n)
        for st in d.stages:
            stages.run_pipeline(d.session, [st], d.prefill_first, [[*st.prefill, 0, n]], 1)
            outputs.append(torch.frombuffer(bytearray(d.batch_x.read(n * c.dim * 4)), dtype=torch.float32).view(n, c.dim))
        return outputs, d.kv_positions(n), d.conv_states()
    finally:
        d.close()


@DEVICE
def test_layers_match_the_emulation_device(moe_bundle, monkeypatch):
    """One batch, a stage a layer, so that each layer's output can be read:
    each layer against the host's emulation fed the device's own input
    (check_layers)."""
    c, path = moe_bundle
    prompt = _prompt(c, LAYER_ROWS)
    check_layers(c, path, prompt, *_layers_run(c, path, prompt, monkeypatch), f"a stage a layer, {LAYER_ROWS} rows")


def test_device_runs_on_a_host_session(moe_bundle, host_session, monkeypatch):
    """The device tests' runs through the Decoder, on the stage tests' host
    Session, whose kernels compute nothing: their calls, bindings and reads."""
    c, path = moe_bundle
    prompt = _prompt(c)
    for options in ({"processes": 1}, {"processes": 2}, {"streamed": True}, {"domains": [3, 4]}):
        run = _run(c, path, prompt, **options)
        assert len(run["prefill_ids"]) == len(run["decode_ids"]) == CONTINUE + 1
        assert len(run["prefill"][0]) == len(c.attention_layers) and run["prefill"][1].shape == (3, 2, c.dim)
    for rows, n in ((ROWS, N), ("auto", 1100)):
        (ids, streamed, turns), tensors = _exact_run(path, rows, _prompt(c, n), domains=[3, 4])
        assert len(ids) == 6 and len(streamed) == 6 and len(turns) == 3 and all(torch.is_tensor(t) for t in tensors)
    plain, profiled = _profile_run(c, path, prompt[:-1])
    assert "phases" not in plain and profiled["phases"].shape[:2] == profiled["rows"].shape[:2] == (3, c.layers)
    # Last: it plans a stage a layer for the rest of the test.
    outputs, kv, conv = _layers_run(c, path, prompt[:LAYER_ROWS], monkeypatch)
    assert len(outputs) == c.layers and outputs[0].shape == (LAYER_ROWS, c.dim) and len(kv) == 2 and conv.shape == (3, 2, c.dim)
