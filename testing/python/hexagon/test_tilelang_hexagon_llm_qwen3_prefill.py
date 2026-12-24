"""Sliced Qwen3 W8A8 projections and streamed arithmetic."""

import hashlib
import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tilelang.hexagon.runtime.session import lower_kernels

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.weights import bundle  # noqa: E402
from engine.kernels.qwen3 import prefill_w8a8 as pp  # noqa: E402
from engine.weights import evaluate as quantize  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from engine.weights.tiny_q4 import tiny_qwen3  # noqa: E402
from llm_test_utils import _header, _shapes, _wide, _write_model  # noqa: E402


def test_streamed_token_batch(tmp_path, monkeypatch):
    c, w, _ = tiny_qwen3(vocab=1409)
    path = tmp_path / "tiny.bundle"
    tensors, quant = build_tensors(c, w)
    bundle.write(path, c.to_dict(), tensors, quant)
    values = torch.arange(65536).short().view(torch.float16)
    monkeypatch.setattr(quantize, "backend_half_tables", lambda arch: (values.sigmoid(), values.exp2()))
    eager = quantize.BundleModel(path, token_batch=True)
    streamed = quantize.StreamedW8A8Model(path)
    ids = torch.tensor([0, 1408, 15, 783, 260])
    want = eager.layer_major([ids])[0]
    state = streamed.new_state()
    got = streamed.run(ids, state)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    for cache in state.k + state.v:
        assert torch.equal(cache, cache.half().float())
    torch.testing.assert_close(streamed.logits(got), eager.logits(want))
    assert streamed.generate(ids, 2) == eager.generate(ids, 2)


def test_sliced_preparations():
    c = _wide(36)
    sh = _shapes(c)
    for tb in (512, 1024):
        plan = pp.schedule(c, sh, tb, 4)
        assert plan.parts == plan.pair == 2 and plan.passes == 3
        counts = [
            (c.heads + 2 * c.kv_heads) * 2 * plan.parts,
            c.dim // pp.B * plan.parts,
            c.ff // pp.B * 2 * plan.parts,
            c.dim // pp.B * plan.pair * plan.passes,
        ]
        assert counts == [192, 128, 768, 384] and sum(counts) == 1472
    with pytest.raises(ValueError, match="at most 512"):
        pp.schedule(c, sh, 1024, 6)


@pytest.mark.parametrize("arch,bits", [(None, 16), ("v73", 16), ("v75", 24), ("v79", 24)])
def test_v_dma_stride_limit(arch, bits):
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch} if arch else None
    rows = (1 << bits) // 64
    assert not pp.split_v_dma(rows - 1, target)
    assert pp.split_v_dma(rows, target)


def _check_8b_maps(src):
    helpers = re.findall(r"^static [^\n]+\{.*?^}", src, re.MULTILINE | re.DOTALL)
    panels = [fn for fn in helpers if "tl_hvx_load_widened_nibbles(" in fn]
    assert len(panels) == 12
    for fn in panels:
        assert re.search(r"int8_t panel_group\w*\[1024\]", fn)
        assert fn.count("unroll_count(8)") == 2
    gates = [fn for fn in helpers if "tl_hvx_sigmoid_fast(" in fn]
    assert len(gates) == 1 and "unroll_count(2)" not in gates[0]


def test_panel_batching_preserves_worker():
    # Keep panel scheduling independent of the entire floating-point
    # path, including the outlined QKV and FFN input quantizers.
    def outside_panels(source):
        def strip(match):
            return match[1] if "tl_hvx_load_widened_nibbles(" in match[0] else match[0]

        return re.sub(r"^(static [^\n]+\{).*?^}", strip, source, flags=re.MULTILINE | re.DOTALL)

    c = _wide(36)
    target = {"kind": "hexagon", "mcpu": "hexagonv79", "vtcm-capacity": 8 << 20}
    fn = pp.make_prefill(c, _shapes(c), 512, 4096, 4096, range(18, 36), workers=6, target=target)
    baseline = fn.with_attr("hexagon.batch_panel_loads", 0)
    ((_, original, _, _), (_, source, _, _)) = lower_kernels([(baseline, []), (fn, [])], target=target)
    assert "panel_group" not in original
    _check_8b_maps(source)
    assert outside_panels(original) == outside_panels(source)


@pytest.mark.parametrize(
    ("arch", "workers", "tb", "start", "stop", "profile"),
    [
        ("v79", 6, 512, 0, 18, False),
        ("v73", 4, 512, 18, 36, True),
        ("v73", 4, 1024, 11, 25, True),
        ("v79", 4, 1024, 11, 25, True),
        ("v79", 4, 1024, 0, 1, False),
    ],
)
def test_sliced_arena(arch, workers, tb, start, stop, profile):
    from engine.kernels import make_prefill

    c = _wide(1 if stop == 1 else 36)
    capacity = 32768 if start == 11 else 4096
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch, "vtcm-capacity": 8 << 20}
    fn = make_prefill(c, _shapes(c), tb, capacity, 4096, range(start, stop), workers=workers, profile=profile, target=target)
    ((_, src, _, _),) = lower_kernels([(fn, [])], target=target)
    assert src.count("tl_hexagon_hmx_gemm_int_requant<true, true>(64, 64, 2048,") == 12
    _check_8b_maps(src)
    assert "tl_hexagon_hmx_gemm_int<" not in src
    assert src.count("tl_hexagon_hmx_gemm<") == 2
    assert ("HAP_perf_get_pcycles" in src) == profile
    assert "TL_HEXAGON_USES_COOPERATIVE" in src
    assert ("embed_s_w[" in src) == (start == 0)
    assert "tl_hexagon_cache_writeback((&(kv_k_w[" in src and "tl_hexagon_cache_writeback((&(kv_v_w[" in src
    # Initial V load and lookahead. A 2D stride beyond the descriptor
    # limit needs four contiguous 8 KiB destinations in each fp16 slot.
    loads = [line for line in src.splitlines() if "dma_async_submit(" in line and "kv_v_w[" in line]
    stride = 64 * capacity * (stop - start)
    if stride > (0xFFFF if arch == "v73" else 0xFFFFFF):
        assert len(loads) == 8
        assert all("(uint32_t)8192, (uint32_t)8192, (uint32_t)8192, (uint32_t)1," in line for line in loads)
        for i, line in enumerate(loads[:4]):
            assert f"[{i * 4096}]" in line.split("kv_v_w")[0]
    else:
        assert len(loads) == 2
        assert all(f"(uint32_t)8192, (uint32_t){stride}, (uint32_t)8192, (uint32_t)4," in line for line in loads)
    worker, grid = map(int, re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src).groups())
    assert grid == 2 * tb * (2048 + 4)
    assert -(-worker // 2048) * 2048 * workers + grid <= 8 << 20


device = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")


@pytest.mark.parametrize("dim", [1024, 2048])
def test_single_slice_tiny_lowers(dim):
    from engine.kernels import make_prefill

    c = replace(_wide(3), dim=dim, heads=dim // 128, kv_heads=4, ff=2048, vocab=1409)
    target = {"kind": "hexagon", "mcpu": "hexagonv79", "vtcm-capacity": 8 << 20}
    fn = make_prefill(c, _shapes(c), 512, 1536, 1536, workers=6, target=target)
    ((_, src, _, _),) = lower_kernels([(fn, [])], target=target)
    assert src.count("tl_hexagon_hmx_gemm_int_requant<true, true>(64, 64, 1024,") == (5 if dim == 1024 else 0)
    assert src.count("tl_hexagon_hmx_gemm_int_requant<true, true>(64, 64, 2048,") == (1 if dim == 1024 else 6)
    assert src.count("tl_hexagon_hmx_gemm<") == 2


def test_prefill_8b_placements():
    from engine.runtime import stages

    c = _wide(36)
    h = _header(c)
    for capacity, options, split in (
        (4096, {}, [18, 18]),
        (4096, {"domains": [3, 4]}, [18, 18]),
        (4096, {"streamed": True, "target": {"kind": "hexagon", "mcpu": "hexagonv79"}}, [9] * 4),
        (4096, {"streamed": True, "target": {"kind": "hexagon", "mcpu": "hexagonv73"}}, [7, 7, 7, 7, 8]),
        (32768, {}, [11, 14, 11]),
    ):
        parts, plan = stages.plan_qwen3(c, h, capacity, "auto", 4096, rows=1024, workers=4, profile=True, **options)
        assert [len(st.layers) for st in parts] == split
        assert plan.buffers["batch_x"].nbytes == 1024 * 4096 * 4
        for st in parts:
            assert plan.views[st.process, "hid"][2] == 1024 * 12288 * 2
            assert plan.views[st.process, "partial"][2] == 1024 * 4096 * 4
        assert max(plan.check()) <= plan.budget


@pytest.mark.parametrize("slots", [1, 2])
def test_staged_prefill_signature(slots):
    c = _wide(36)
    fn = pp.make_prefill(c, _shapes(c), 512, 4096, 4096, range(18), workers=4, slots=slots)
    # Strict and overlapped steps both pass 24 buffers followed by three
    # scalars. Only a TP gang inserts a control page and rank after tokens.
    assert len(fn.params) == 27 and len(fn.buffer_map) == 24
    assert fn.buffer_map[fn.params[-4]].name == "tokens"
    assert [p.name for p in fn.params[-3:]] == ["pos0", "n", "batch"]
    script = fn.script()
    assert "tl_gang_" not in script
    assert not re.search(r"T\.And\([^\n]+, T\.bool\(True\)\)", script)


@pytest.mark.parametrize("start", [0, 18])
def test_overlap_residual_dma(start):
    c = _wide(36)
    target = {"kind": "hexagon", "mcpu": "hexagonv73", "vtcm-capacity": 8 << 20}
    fn = pp.make_prefill(c, _shapes(c), 512, 4096, 4096, range(start, start + 18), workers=4, target=target, slots=2)
    ((_, src, _, _),) = lower_kernels([(fn, [])], target=target)
    # Both normalized packs (first and lookahead), O and down (read and
    # write), and the producer's embedding must all select the same slot.
    accesses = [line for line in src.splitlines() if "x_w[" in line]
    assert len(accesses) == (9 if start == 0 else 8)
    assert all("dma_async_submit(" in line and f"(batch_w & 1) * {512 * c.dim}" in line for line in accesses)


def test_overlap_8b_plan():
    from engine.runtime import stages

    c = _wide(36)
    args = c, _header(c), 4096, "auto", 4096
    _, strict = stages.plan_qwen3(*args, domains=[3, 4], rows=512)
    parts, plan = stages.plan_qwen3(*args, domains=[3, 4], rows=512, overlap=True)
    assert [len(st.layers) for st in parts] == [18, 18]
    assert plan.buffers["batch_x"].nbytes == 2 * 512 * c.dim * 4
    extra = 512 * c.dim * 4 + plan.buffers["prefill_control"].nbytes
    assert plan.check() == [n + extra for n in strict.check()]


def test_tensor_parallel_8b_plan():
    from engine.runtime import stages

    c = _wide(36)
    h = _header(c)
    args = c, h, 4096, "auto", 4096
    _, decode = stages.plan_qwen3(*args, tensor_parallel=True)
    for rows in (512, 1024):
        parts, plan = stages.plan_qwen3(*args, tensor_parallel=True, rows=rows)
        assert [st.layers for st in parts] == [range(36)] * 2
        assert all(plan.views[key] == view for key, view in decode.views.items())
        assert plan.buffers.keys() - decode.buffers.keys() == {"batch_x", "hid", (0, "prefill"), (1, "prefill")}
        extra = rows * (c.dim * 4 + c.ff * 2 + c.dim * 3) + 4096
        assert plan.check() == [n + extra for n in decode.check()]
        assert max(plan.check()) < plan.budget == 3584 << 20
    # Check a plan above the bank limit but below the default process limit.
    _, smaller = stages.plan_qwen3(c, h, 16384, "auto", 4096, tensor_parallel=True, rows=512)
    assert max(smaller.check()) < smaller.budget
    with pytest.raises(ValueError, match="budget"):
        stages.plan_qwen3(c, h, 17408, 2, 4096, tensor_parallel=True, rows=512)


@pytest.mark.parametrize("layers", [range(36), range(18), range(18, 36)], ids=["single", "first", "last"])
def test_tensor_parallel_8b_lowers(layers):
    c = _wide(36)
    target = {"kind": "hexagon", "mcpu": "hexagonv73", "vtcm-capacity": 8 << 20}
    fn = pp.make_prefill(c, _shapes(c), 512, 4096, 4096, layers, workers=4, target=target, tensor_parallel=True)
    # Session compiles the kernels of both pairs in one unit.
    role = "" if len(layers) == 36 else "_first_18" if layers.start == 0 else "_last_18"
    assert fn.attrs["global_symbol"] == "prefill_qwen3_tp" + role
    ((_, src, params, _),) = lower_kernels([(fn, [])], target=target)
    # Per rank, in 64-column panels per layer, with all input slices.
    panels = [int(params[i].shape[1] * params[i].shape[2]) // 64 for i in (0, 2, 4, 6)]
    assert panels == [96, 64, 384, 192]
    assert src.count("tl_hexagon_hmx_gemm_int_requant<true, true>(") == 12
    _check_8b_maps(src)
    # Drain each worker's DMA queue before worker zero publishes. Peers
    # must pass the next grid checkpoint before launching dependent DMAs.
    phases = src.split("tl_gang_barrier(")
    first = layers.start == 0
    assert len(phases) == 5 + first and "tl_gang_ok()" in src
    assert ("embed_s_w[" in src) == first
    for before, after in zip(phases[:-1], phases[1:], strict=True):
        drain = before.rindex("tl_hexagon_dma_async_wait(tl_dma_async, 0)")
        assert before.rindex("dma_async_submit(") < drain < before.rindex("tl_cooperative_checkpoint(")
        assert "dma_async_submit(" not in after[: after.index("tl_cooperative_checkpoint(")]
    for name in ("x_w[", "hid_w["):
        accesses = [line for line in src.splitlines() if name in line]
        # Directions 3 and 4 bypass the DDR endpoint's L2 for reads and writes.
        assert all("dma_async_submit(" in line and re.search(r", [34]\)\)", line) for line in accesses)
        for direction in (3, 4):
            assert any(f", {direction}))" in line for line in accesses), name


def _first(mask):
    return tuple(mask.nonzero()[0].tolist())


def _mismatch(got, expected, mask):
    i = _first(mask)
    error = (got.float() - expected.float()).abs()
    finite = error[torch.isfinite(error)]
    peak = finite.max().item() if finite.numel() else float("nan")
    return (
        f"first={i} got={got[i].item()} expected={expected[i].item()} max_abs_finite={peak} "
        f"finite got={torch.isfinite(got).sum().item()}/{got.numel()} expected={torch.isfinite(expected).sum().item()}/{expected.numel()}"
    )


def _same(got, expected, where):
    assert got.shape == expected.shape, (where, got.shape, expected.shape)
    assert torch.equal(got, expected), f"{where} {_mismatch(got, expected, got != expected)}"


def _peak(got, expected, tolerance):
    error = float((got - expected).abs().max() / expected.abs().max().clamp_min(1e-8))
    if not error <= tolerance:
        diff = (got - expected).abs()
        bad = ~torch.isfinite(diff) | (diff > tolerance * expected.abs().max().clamp_min(1e-8))
        raise AssertionError(f"relative peak={error} limit={tolerance} {_mismatch(got, expected, bad if bad.any() else diff != 0)}")


def _check_phases(phases, names):
    bad = ~(phases > 0)
    if bad.any():
        b, layer, worker, phase = _first(bad)
        raise AssertionError(
            f"batch={b} layer={layer} worker={worker} phase={names[phase]} cycles={phases[b, layer, worker, phase].item()}"
        )


def test_prefill_failure_details():
    actual = torch.tensor([[1.0, 2.0], [3.0, float("nan")]])
    expected = torch.tensor([[1.0, 5.0], [3.0, 4.0]])
    with pytest.raises(AssertionError, match=r"K0 first=\(0, 1\).*max_abs_finite=3.0.*got=3/4 expected=4/4"):
        _same(actual, expected, "K0")
    with pytest.raises(AssertionError, match=r"relative peak=nan.*first=\(0, 1\)"):
        _peak(actual, expected, 0.06)
    phases = torch.ones((2, 1, 4, 2), dtype=torch.int64)
    phases[1, 0, 2, 1] = 0
    with pytest.raises(AssertionError, match="batch=1 layer=0 worker=2 phase=gate/up cycles=0"):
        _check_phases(phases, ("norm", "gate/up"))


def _append(d, prefix, prompt, *, split=None):
    # Poison the physical tail and check every untouched key and value.
    d.reset()
    for st in d.stages:
        for buf in st.kv:
            buf.write(torch.full((buf.nbytes // 2,), float("nan"), dtype=torch.float16))
    d.run(prefix, 0, len(prefix), len(prefix))
    before = d.kv_positions(d.max_pos)
    if split is None:
        d.prefill(prompt, len(prefix))
    else:
        # Only vary prefill RPC boundaries, leaving the prefix and continuation alone.
        steps = -(-len(prompt) // d.prefill_rows)
        with (
            patch.object(d, "CALL_STEPS", 1 if split else d.CALL_STEPS),
            patch.object(d.session, "pipeline", wraps=d.session.pipeline) as calls,
        ):
            d.prefill(prompt, len(prefix))
        assert [call.args[1] for call in calls.call_args_list] == ([1] * steps if split else [steps])
    end = len(prefix) + len(prompt)
    after = d.kv_positions(d.max_pos)
    cache = []
    for layer, (old, new) in enumerate(zip(before, after, strict=True)):
        for kind, a, b in zip(("K", "V"), old[:2], new[:2], strict=True):
            where = f"{len(d.stages)} stage(s), layer {layer} {kind}, append [{len(prefix)}, {end})"
            _same(b[:, : len(prefix)], a[:, : len(prefix)], f"{where} prefix")
            tail = torch.isnan(b[:, end:])
            assert tail.all(), f"{where} first changed tail offset={_first(~tail)}"
            finite = torch.isfinite(b[:, :end])
            assert finite.all(), (
                f"{where} first nonfinite (head, position, channel)={_first(~finite)} finite={finite.sum().item()}/{finite.numel()}"
            )
            cache.append(b[:, :end])
    rows = (len(prompt) - 1) % d.prefill_rows + 1
    x = torch.frombuffer(bytearray(d.batch_x.read(rows * d.c.dim * 4)), dtype=torch.float32).reshape(rows, d.c.dim)
    return x, cache


@device
def test_three_process_prefill_device(tmp_path):
    """#561. Exercise several turns in one RPC on three PDs on the same cDSP."""
    from engine.runtime.decoder import Decoder

    c, w, q = tiny_qwen3(vocab=1409, layers=3)
    path = str(tmp_path / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
    d = Decoder(path, max_pos=1536, max_tokens=1536, prefill_rows=512, processes=3)
    try:
        assert d.w8a8 and len(d.session.domains) == 3 and len(set(d.session.domains)) == 1
        assert [st.process for st in d.stages] == [0, 1, 2]
        prefix = [11, 23, 19]

        def run(tokens, split):
            print(f"3 PDs workers={d.prefill_workers} append={len(tokens)} split={split}", flush=True)
            x, kv = _append(d, prefix, tokens, split=split)
            ids, logits = d.run([40], len(prefix) + len(tokens), 4, 1)
            return ids, [x, *kv, logits]

        for n in (513, 1025):
            tokens = [(i * 37) % c.vocab for i in range(n)]
            ids, tensors = run(tokens, split=False)
            expected, reference = run(tokens, split=True)
            _compare_prefill(n, c.layers, ids, expected, tensors, reference)
    finally:
        d.close()


def _compare_prefill(n, layers, ids, expected, tensors, reference):
    names = ["residual", *(f"{key}{i}" for i in range(layers) for key in ("K", "V")), "logits"]
    for name, a, b in zip(names, tensors, reference, strict=True):
        _same(a, b, f"append={n} {name}")
    _same(torch.tensor(ids), torch.tensor(expected), f"append={n} continuation")


@device
def test_staged_prefill_device(tmp_path):
    from engine.runtime.decoder import Decoder
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.target import hexagon_arch

    c, w, q = tiny_qwen3(vocab=1409, layers=3)
    path = str(tmp_path / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
    prefix = [11, 23, 19]
    prompt = [7, 1408, 11, 1053]
    arch = hexagon_arch(determine_target("hexagon", return_object=True))
    ref = quantize.StreamedW8A8Model(path, arch=arch)
    state = ref.new_state()
    for token in prefix:
        ref.decode(token, state)
    expected = ref.run(torch.tensor(prompt), state)
    # Four distinct greedy IDs with a clear top-two margin on both targets.
    last = 40
    reference = [last]
    for _ in range(4):
        reference.append(int(ref.decode(reference[-1], state).argmax()))
    options = [{"processes": 1}, {"processes": 2}, {"processes": 3}]
    if arch == "v79":
        options.append({"streamed": True})
    if os.environ.get("TL_HEXAGON_DOMAINS") == "3,4":
        options.append({"domains": [3, 4]})
    baseline = None
    for placement in options:
        d = Decoder(path, max_pos=1536, max_tokens=1536, prefill_rows=512, **placement)
        try:
            end = len(prefix + prompt)
            forced = prefix + prompt + [last]
            ids, _ = d.run(forced, 0, end + 4, len(forced))
            x, cache = _append(d, prefix, prompt)
            continuation, logits = d.run([last], end, 4, 1)
            assert continuation == ids[end:] == reference
            _peak(x, expected, 0.06)
            for got, want in zip(cache, [v for pair in zip(state.k, state.v) for v in pair], strict=True):
                _peak(got, want[:, :end], 0.035)
            tensors = [x, logits, *cache]
            if baseline is None:
                baseline = tensors
            else:
                for a, b in zip(tensors, baseline, strict=True):
                    assert torch.equal(a, b), placement
            if placement == options[0]:
                for n in (1, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 1533):
                    tokens = [i % c.vocab for i in range(n)]
                    tail, whole = _append(d, prefix, tokens)
                    if n == 513:
                        _append(d, prefix, tokens[:512])
                        d.prefill(tokens[512:], len(prefix) + 512)
                        split = [buf for k, v, _ in d.kv_positions(len(prefix) + n) for buf in (k, v)]
                        assert all(torch.equal(a, b) for a, b in zip(whole, split, strict=True))
                        assert d.batch_x.read(c.dim * 4) == tail.numpy().tobytes()
        finally:
            d.close()


@device
def test_streamed_kv_device(tmp_path):
    """Check remaps across batches, the prefill/decode switch and split calls."""
    from engine.runtime.decoder import Decoder

    c, w, q = tiny_qwen3(vocab=1409, layers=3)
    path = str(tmp_path / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
    prefix = [11, 23, 19]
    # The first three-step decode call at 542 crosses the tile edge at 544.
    prompt = [(i * 17) % c.vocab for i in range(539)]
    end = len(prefix) + len(prompt)

    def run(streamed_kv):
        d = Decoder(path, max_pos=1024, max_tokens=1024, prefill_rows=512, streamed=True, streamed_kv=streamed_kv)
        try:
            assert len(d.stages) == 3
            assert all(buf.streamed == streamed_kv for st in d.stages for buf in st.kv)
            d.CALL_STEPS = 3
            hidden, cache = _append(d, prefix, prompt)
            ids, logits = d.run([40], end, 8, 1)
            final = [buf for k, v, _ in d.kv_positions(end + 8) for buf in (k, v)]
            return ids, [hidden, logits, *cache, *final]
        finally:
            d.close()

    expected_ids, expected = run(False)
    ids, actual = run(True)
    assert ids == expected_ids
    for a, b in zip(actual, expected, strict=True):
        assert torch.isfinite(a).all() and torch.equal(a, b)


@device
@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DOMAINS") != "3,4", reason="requires both SA8650 cDSPs")
def test_overlap_prefill_device(tmp_path):
    """Compare every live KV row and the exact greedy continuation with strict turns."""
    from engine.runtime.decoder import Decoder

    c, w, q = tiny_qwen3(vocab=1409, layers=3)
    path = str(tmp_path / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
    prefix = [11, 23, 19]
    baseline = {}
    for overlap in (False, True):
        d = Decoder(path, max_pos=2560, max_tokens=2560, domains=[3, 4], overlap=overlap, prefill_rows=512, prefill_workers=4)
        try:
            # One batch, either final slot, reuse after two steps, and an
            # odd split between RPCs. The nonzero prefix crosses KV tiles.
            for n in (129, 513, 1024, 1025, 2049):
                print(f"overlap={overlap} append={n}", flush=True)
                d.CALL_STEPS = 3 if overlap and n == 2049 else Decoder.CALL_STEPS
                x, cache = _append(d, prefix, [i % c.vocab for i in range(n)])
                d.CALL_STEPS = Decoder.CALL_STEPS
                ids, logits = d.run([40], len(prefix) + n, 4, 1)
                if not overlap:
                    baseline[n] = ids, [x, logits, *cache]
                else:
                    want, tensors = baseline[n]
                    assert ids == want, n
                    for index, (a, b) in enumerate(zip([x, logits, *cache], tensors, strict=True)):
                        assert torch.equal(a, b), (n, index)
        finally:
            d.close()


def _wide_bundle(tmp_path):
    """Identify the actual input bytes, including for a reused decode fixture."""
    existing = os.environ.get("TL_HEXAGON_QWEN3_WIDE_BUNDLE")
    path = existing or str(tmp_path / "exact.bundle")
    print(f"exact-width fixture setup path={path} reused={bool(existing)}", flush=True)
    if not existing:
        _write_model(path, True)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    print(f"fixture sha256={digest.hexdigest()}", flush=True)
    config = bundle.read_header(path)["config"]
    shape = tuple(config[k] for k in ("dim", "ff", "heads", "kv_heads", "layer_types", "vocab"))
    assert shape == (4096, 12288, 32, 8, ["full_attention"], 1409), f"unexpected exact-width fixture {shape}"
    return path


def _open_prefill(path, **options):
    """Report a real FastRPC build or cache hit independently of numerical checks."""
    from engine.runtime.decoder import Decoder
    from tilelang.hexagon.runtime import build

    print(f"decoder setup arch={os.environ.get('HEXAGON_DSP_ARCH')} {options}", flush=True)
    with patch.object(build, "_build", wraps=build._build) as compile_project:
        try:
            d = Decoder(path, max_pos=1536, max_tokens=1536, **options)
        except Exception:
            print(f"decoder setup failed, FastRPC build attempted={compile_project.called}", flush=True)
            raise
    state = "cold (built)" if compile_project.called else "warm (cache hit)"
    print(f"decoder ready FastRPC={state} domains={d.session.domains} rows={d.prefill_rows} workers={d.prefill_workers}", flush=True)
    return d


@device
@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DOMAINS") != "3,4", reason="requires both SA8650 cDSPs")
@pytest.mark.parametrize("wide", [False, True], ids=["tiny", "exact-width"])
def test_tensor_parallel_prefill_device(tmp_path, wide):
    """One process and tensor parallel share the same model, prompt and greedy continuation."""
    if wide:
        path = _wide_bundle(tmp_path)
        lengths = (128, 513)
    else:
        path = str(tmp_path / "model.bundle")
        c, w, q = tiny_qwen3(vocab=1409, layers=3)
        bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
        lengths = (5, 129, 512, 513, 1025)
    prefix = [11, 1408, 19]
    baseline = {}
    for tp in (False, True):
        d = _open_prefill(path, processes=2 if tp else 1, tensor_parallel=tp)
        try:
            assert d.w8a8 and (d.prefill_rows, d.prefill_workers) == (512, 4)
            for n in lengths:
                print(f"tensor_parallel={tp} append={n}", flush=True)
                # Visit both embedding owners, including the last real row.
                prompt = [(7, 1408, 767, 768, 11)[i] if i < 5 else (i * 37) % d.c.vocab for i in range(n)]
                with patch.object(d, "CALL_STEPS", 2 if tp else d.CALL_STEPS):
                    x, kv = _append(d, prefix, prompt)
                ids, logits = d.run([40], len(prefix) + n, 4, 1)
                tensors = [x, *kv, logits]
                if not tp:
                    baseline[n] = ids, tensors
                else:
                    expected, ref = baseline[n]
                    _compare_prefill(n, d.c.layers, ids, expected, tensors, ref)
        finally:
            d.close()


@device
def test_exact_width_prefill_device(tmp_path):
    from engine.kernels.common.profile_prefill import PHASES, COUNTERS
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.target import hexagon_arch

    path = _wide_bundle(tmp_path)
    arch = hexagon_arch(determine_target("hexagon", return_object=True))
    ref = quantize.StreamedW8A8Model(path, arch=arch)
    for rows, workers in [(512, 4), (1024, 4)] + ([(512, 6)] if arch == "v79" else []):
        d = _open_prefill(path, prefill_rows=rows, prefill_workers=workers, profile_prefill=True)
        try:
            c = d.c
            prompt = torch.arange(rows + 1) % c.vocab
            print(f"profile append={len(prompt)}", flush=True)
            d.prefill(prompt.tolist())
            phases, counts = d.prefill_profile(len(prompt), details=True)
            _check_phases(phases, PHASES)
            for batch, valid in enumerate((rows, 1)):
                gate = counts[batch, 0, :, PHASES.index("gate/up")].sum(0)
                assert gate[COUNTERS.index("FP32 chunks")] == -(-valid // 128) * 2 * (c.ff // 64), (batch, valid, gate)
                assert gate[COUNTERS.index("FP16 chunks")] == 0, (batch, valid, gate)
                for i, name in enumerate(PHASES):
                    counters = {k: int(v) for k, v in zip(COUNTERS, counts[batch, 0, :, i].sum(0), strict=True) if v}
                    print(rows, workers, batch, name, int(phases[batch, 0, :, i].max()), counters)
            x = torch.frombuffer(bytearray(d.batch_x.read(c.dim * 4)), dtype=torch.float32)
            expected = ref.run(prompt, ref.new_state())
            _peak(x, expected[-1], 0.06)
        finally:
            d.close()
