"""Decoder state, placement, buffer plans and prefill selection."""

import re
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tilelang.backend.target import determine_target

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from engine.weights import bundle  # noqa: E402
from engine.kernels.common import kv  # noqa: E402
from engine.kernels.lfm import decode_fp16  # noqa: E402
from engine.kernels.lfm import prefill_fp16  # noqa: E402
from engine.runtime import lfm_q4, stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.model.config import Config  # noqa: E402
from llm_test_utils import fp16_bundle as fp16_bundle  # noqa: E402
from llm_test_utils import tiny_bundle as tiny_bundle  # noqa: E402


def test_lfm2_legacy_header_and_placement(tiny_bundle, monkeypatch):
    from tilelang.hexagon.runtime import session

    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)["config"]
    assert "model_type" not in header and "tied" not in header
    assert Config.from_dict(header) == c and c.model_type == "lfm2"

    def fail(*args, **kwargs):
        pytest.fail("invalid placement reached kernel construction or device access")

    monkeypatch.setattr(lfm_q4, "make_decode", fail)
    monkeypatch.setattr(session, "device_worker_capacity", fail)
    monkeypatch.setattr(session.Session, "_open", fail)
    for kwargs, message in [
        ({"processes": 2}, "--processes auto or 1"),
        ({"streamed_kv": True}, "--streamed-kv"),
        ({"domains": [3]}, "--domains"),
        ({"tensor_parallel": True}, "--tensor-parallel"),
        ({"prefill_rows": 0}, "--prefill-rows"),
        ({"prefill_rows": 63, "w8a8": False}, "--prefill-rows"),
        ({"max_pos": 64}, "--max-pos"),
    ]:
        with pytest.raises(ValueError, match=message):
            Decoder(path, **kwargs)


@pytest.mark.parametrize("fp16", [False, True])
def test_lfm_forced_token_validation_before_writes(fp16):
    d = Decoder.__new__(Decoder)
    d.c, d.fp16, d.max_tokens, d.max_pos = Config(vocab=32), fp16, 16, 256
    d.tokens, d.sampling = Mock(), Mock()
    for ids in ([1], [1, -1], [32, 1], [0, 32]):
        with pytest.raises(ValueError, match="forced token"):
            d.run(ids, 0, 1, 2)
    d.tokens.write.assert_not_called()
    d.sampling.write.assert_not_called()
    d._write_tokens([0, 31, 32], 2)
    assert d.tokens.write.call_args.args[0].tolist() == [0, 31]


@pytest.mark.parametrize(
    "rows,capacity,n_prompt,n_new,chunk,fp16",
    [
        (None, 32, 1, 32, 32, False),
        (None, 8, 23, 15, 12, True),
        (None, 2, 5, 3, 1, False),
        (8, 11, 29, 18, 16, True),
        (8, 3, 10, 4, 16, False),
        (8, 3, 10, 4, 16, True),
        (None, 16, 4, 6, 16, False),
    ],
)
def test_stream_bounds_token_storage_without_repeating_positions(rows, capacity, n_prompt, n_new, chunk, fp16):
    class Calls(Decoder):
        def reset(self):
            self.consumed = []
            self.calls = []

        def prefill(self, ids, pos0):
            assert pos0 == len(self.consumed)
            assert len(ids) <= capacity
            assert self.fp16 or pos0 + -(-len(ids) // rows) * rows <= self.max_pos
            self.consumed.extend(ids)
            self.calls.append("prefill")

        def _decode(self, ids, pos0, n, n_forced, temperature, seed):
            assert pos0 == len(self.consumed) and n + 1 <= capacity
            assert n_forced == len(ids) and (temperature, seed) == (0.7, 21)
            out = list(ids)
            for step in range(n):
                self.consumed.append(out[step])
                if step + 1 >= n_forced:
                    out.append((out[step] + pos0 + step + seed) % 101)
            self.calls.append("decode")
            self.output = out

        def _read_tokens(self, first, count):
            return self.output[first : first + count]

    decoder = Calls.__new__(Calls)
    decoder.prefill_rows, decoder.max_tokens, decoder.max_pos, decoder.fp16 = rows, capacity, n_prompt + n_new - 1, fp16
    prompt, expected = list(range(n_prompt)), []
    for pos in range(n_prompt - 1, n_prompt - 1 + n_new):
        expected.append(((expected[-1] if expected else prompt[-1]) + pos + 21) % 101)
    parts = list(decoder.stream(prompt, n_new, 0.7, 21, chunk))
    assert all(1 <= len(part) <= chunk for part in parts)
    assert [token for part in parts for token in part] == expected
    assert decoder.consumed == prompt + expected[:-1]
    if not rows and n_prompt + n_new <= capacity:
        assert decoder.calls == ["decode"]
    assert decoder.generate(prompt, n_new, 0.7, 21) == expected


def test_decode_reads_only_the_requested_outputs():
    from unittest.mock import Mock, call

    decoder = Decoder.__new__(Decoder)
    decoder.max_tokens, decoder.max_pos, decoder.prefill_rows = 4, 64, None
    decoder.reset, decoder._decode = Mock(), Mock()
    decoder.tokens, decoder.logits, decoder.scores = Mock(), Mock(), Mock()
    tokens = torch.tensor([5, 7, 11, 13], dtype=torch.int32).numpy().tobytes()
    decoder.tokens.read.side_effect = lambda size, offset: tokens[offset : offset + size]
    decoder.logits.read.return_value = torch.tensor([0.5]).numpy().tobytes()
    decoder.scores.read.return_value = torch.tensor([-0.25, -0.75]).numpy().tobytes()

    out, logits = decoder.run([5, 7], 0, 3, 2)
    assert out == [5, 7, 11, 13] and logits.tolist() == [0.5]
    decoder.logits.read.assert_called_once_with()
    decoder.tokens.read.assert_called_once_with(16, offset=0)
    decoder.tokens.read.reset_mock()
    decoder.logits.read.reset_mock()

    assert decoder.score([5, 7, 11]) == [-0.25, -0.75]
    decoder.scores.read.assert_called_once_with(8)
    decoder.tokens.read.assert_not_called()

    # The first call consumes a fully forced prompt window. The two calls
    # producing tokens need only their new suffixes, even across a yield.
    stream = decoder.stream([2, 3, 5, 7, 11], 3, chunk=2)
    part = next(stream)
    assert part == [11, 13]
    part.clear()
    assert next(stream) == [7]
    assert decoder.tokens.read.call_args_list == [call(8, offset=8), call(4, offset=4)]
    assert decoder._decode.call_args.args[0] == [13]
    decoder.logits.read.assert_not_called()
    decoder.scores.read.assert_called_once_with(8)


def test_generation_rejects_impossible_requests_before_mutating_state():
    decoder = Decoder.__new__(Decoder)
    decoder.max_pos, decoder.max_tokens = 4, 4
    assert decoder.generate([1], 0) == []
    for prompt, n, chunk in (([], 1, 1), ([1], -1, 1), ([1], 1, 0), ([1, 2], 4, 2)):
        with pytest.raises(ValueError):
            list(decoder.stream(prompt, n, chunk=chunk))
    decoder.max_tokens = 1
    with pytest.raises(ValueError, match="storage"):
        decoder.generate([1], 1)


def test_stage_buffers_check_the_complete_mapping_before_allocating():
    plan = stages.BufferPlan(2, budget=100)
    plan.add("shared", 40)
    plan.add("first", 40, [0])
    plan.add("last", 50, [1])
    plan.temporary[0] = 20
    assert plan.check() == [100, 90]
    session = Mock()
    plan.allocate(session, "unused", None)
    assert [call.args for call in session.buffer.call_args_list] == [(50, [1]), (40, None), (40, [0])]

    session.reset_mock()
    plan.add("scratch", 11, [1])
    with pytest.raises(ValueError, match="process 1 needs 101 bytes"):
        plan.allocate(session, "unused", None)
    session.buffer.assert_not_called()
    plan = stages.BufferPlan(1, budget=4 << 30)
    plan.add("too large", 1 << 31)
    with pytest.raises(ValueError, match="too large"):
        plan.allocate(session, "unused", None)
    session.buffer.assert_not_called()

    plan = stages.BufferPlan(2, budget=100)
    plan.add("shared", 90, [0, 0, 1])
    assert plan.check() == [90, 90]
    plan.add("invalid", 10, [-1])
    with pytest.raises(ValueError, match="invalid process mappings"):
        plan.allocate(session, "unused", None)
    session.buffer.assert_not_called()


def test_stage_pipeline_preserves_processes_steps_and_device_time():
    from tilelang.hexagon.runtime.session import Session

    session = Mock(kernels=["d0", "d1", "p0", "p1"], STEP=Session.STEP)
    session.last_run_seconds.side_effect = [0.25, 0.5, 1.0]
    parts = [stages.Stage(0, range(2), 1, True, False), stages.Stage(1, range(2, 3), 0, False, True)]
    args = [["x", 9], ["y", 9]]
    assert stages.run_pipeline(session, parts, 2, args, 257) == 1.75
    assert args == [["x", 9], ["y", 9]]
    calls = [call.args for call in session.pipeline.call_args_list]
    assert [n for _, n in calls] == [128, 128, 1]
    for (batch, _), start in zip(calls, (0, 128, 256), strict=True):
        assert [(k, p, a[:-1], a[-1].first) for k, p, a in batch] == [("p0", 1, args[0], start), ("p1", 0, args[1], start)]


@pytest.mark.parametrize("rows", [None, 128])
def test_chat_reuses_only_consumed_state(rows):
    class TrackingDecoder(Decoder):
        def __init__(self):
            self.prefill_rows, self.fp16, self.max_pos, self.max_tokens = rows, False, 4096, 5
            self.calls = []
            self.reset()

        def reset(self):
            self._chat_tokens = None
            self.state = []

        def _copy_chat_conv(self, *, restore):
            if restore:
                self.state = self.saved.copy()
            else:
                self.saved = self.state.copy()

        def prefill(self, tokens, pos0=0):
            assert pos0 == len(self.state) and len(tokens) <= self.max_tokens
            self._chat_tokens = None
            self.calls.append((pos0, len(tokens)))
            self.state.extend(tokens)

        def _decode(self, tokens, pos0, n, n_forced, temperature=0.0, seed=0):
            assert pos0 == len(self.state) and n + 1 <= self.max_tokens
            self._chat_tokens = None
            self.calls.append((pos0, n))
            result = list(tokens)
            for i in range(n):
                self.state.append(result[i])
                if i + 1 >= n_forced:
                    result.append((sum(self.state) + len(self.state)) % 101)
            self.output = result

        def _read_tokens(self, first, count):
            return self.output[first : first + count]

    d = TrackingDecoder()
    prompt = [2, 5, 7, 11]
    stream = d.stream(prompt, 16, chunk=4, reuse=True)
    predicted = next(stream)
    assert d.state == prompt + predicted[:-1]
    stream.close()  # The caller can stop in the middle of the first result.

    def turn(tokens, start):
        d.calls.clear()
        (actual,) = d.stream(tokens, 1, reuse=True)
        assert d.calls[0][0] == start
        assert d.state == tokens
        reference = TrackingDecoder()
        (expected,) = reference.stream(tokens, 1, reuse=True)
        assert actual == expected

    # A chunk's final prediction has not advanced KV or the convolution.
    more = prompt + predicted + [1, 3]
    turn(more, len(prompt) + 3)
    # The template changed the just-consumed final prompt token. The input
    # before it is exactly the previous prefill checkpoint.
    changed = more[:-1] + [6, 7]
    turn(changed, len(more) - 1)
    # Early EOS discards multiple predictions that the DSP already consumed.
    chunk = next(d.stream(changed + [9, 10], 16, chunk=4, reuse=True))
    trimmed = changed + [9, 10, chunk[0], (chunk[1] + 1) % 101, 23]
    turn(trimmed, len(changed) + 1)
    turn([99, 87, 33], 0)  # Re-rendering changed even the saved prefix.
    d.reset()
    turn([99, 87, 33, 19], 0)


def test_chat_checkpoint_cannot_restore_overwritten_sliding_keys():
    from types import SimpleNamespace

    d = Decoder.__new__(Decoder)
    d.fp16, d.c = True, SimpleNamespace(window=48)
    limit = kv.ring(d.c) - d.c.window
    saved = 2200
    called = []
    d._chat_saved_pos = saved
    d._copy_chat_conv = lambda *, restore: called.append("restore")
    d.reset = lambda: called.append("reset")
    prompt = [2] * saved + [8, 3]
    for length, result in ((limit, saved), (limit + 1, 0)):
        d._chat_tokens = [2] * saved + [5] * length
        assert d._chat_position(prompt) == result
    assert called == ["restore", "reset"]


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("arch", [73, 79])
def test_decoder_passes_one_resolved_target_to_factory_and_session(fp16, arch, monkeypatch, fp16_bundle, tiny_bundle):
    import tilelang.backend.target as target_module
    import tilelang.hexagon.runtime.session as session_module

    target = determine_target({"kind": "hexagon", "mcpu": f"hexagonv{arch}"}, return_object=True)
    observed = []

    def resolve(value, return_object):
        assert value == "hexagon" and return_object
        observed.append("resolve")
        return target

    def factory(*args, **kwargs):
        assert kwargs["target"] is target
        observed.append("factory")
        return "prefill"

    class StopBeforeTransport(Exception):
        pass

    def session(kernels, **kwargs):
        assert kwargs["target"] is target
        assert any(kernel == "prefill" for kernel, _ in kernels)
        observed.append("session")
        raise StopBeforeTransport

    monkeypatch.setattr(target_module, "determine_target", resolve)
    session.MAX_PROCESSES = session_module.Session.MAX_PROCESSES
    monkeypatch.setattr(session_module, "Session", session)
    if fp16:
        monkeypatch.setattr(decode_fp16, "make_decode", lambda *args, **kwargs: "decode")
        monkeypatch.setattr(prefill_fp16, "make_prefill", factory)
    else:
        monkeypatch.setattr(lfm_q4, "make_decode", lambda *args: "decode")
        monkeypatch.setattr(lfm_q4, "make_prefill", factory)
    path = fp16_bundle("lfm2") if fp16 else tiny_bundle[-1]
    with pytest.raises(StopBeforeTransport):
        Decoder(path, max_pos=256, max_tokens=64, prefill_rows=128, processes=1, w8a8=False)
    assert observed == ["resolve", "factory", "session"]


@pytest.mark.parametrize(
    "rows,capacity,max_tokens,error,attempts",
    [
        ("auto", 8 << 20, 1024, None, [1024]),
        ("auto", 6 << 20, 1024, "simultaneous VTCM arenas", [1024, 512]),
        ("auto", 0, 1024, None, [512]),
        ("auto", 8 << 20, 1023, None, [512]),
        ("auto", 8 << 20, 1024, "unrelated failure", [1024]),
        (1024, 6 << 20, 1024, "simultaneous VTCM arenas", [1024]),
    ],
)
def test_token_batch_schedule_selection(tiny_bundle, monkeypatch, rows, capacity, max_tokens, error, attempts):
    from types import SimpleNamespace

    from engine import kernels as prefill_int8
    import tilelang.backend.target as targets
    import tilelang.hexagon.runtime.session as sessions
    from tvm.error import InternalError

    target = SimpleNamespace(attrs={"vtcm-capacity": capacity})
    monkeypatch.setattr(targets, "determine_target", lambda *args, **kwargs: target)
    monkeypatch.setattr(lfm_q4, "make_decode", lambda *args: "decode")
    monkeypatch.setattr(prefill_int8, "make_prefill", lambda c, shapes, tb, *args, **kwargs: tb)
    observed = []

    class ReachedWeightLoad(Exception):
        pass

    opened = Mock()

    def session(kernels, **kwargs):
        tb = kernels[-1][0]
        observed.append(tb)
        if tb == 1024 and error:
            raise InternalError(error)
        return opened

    def load(*args):
        raise ReachedWeightLoad

    monkeypatch.setattr(sessions, "Session", session)
    monkeypatch.setattr(sessions, "device_worker_capacity", lambda target: 6)
    monkeypatch.setattr(bundle, "load", load)
    expected = InternalError if error and len(attempts) == 1 else ReachedWeightLoad
    with pytest.raises(expected):
        Decoder(tiny_bundle[-1], prefill_rows=rows, max_tokens=max_tokens, w8a8=True)
    assert observed == attempts
    if expected is ReachedWeightLoad:
        opened.close.assert_called_once_with()


@pytest.mark.parametrize("w8a8", [False, True])
def test_lfm_q4_argument_binding(tiny_bundle, monkeypatch, w8a8):
    """Prefill and decode must bind the same persistent state in ABI order."""
    import tilelang.hexagon.runtime.session as sessions

    c, _, _, path = tiny_bundle
    session = Mock(kernels=[Mock(), Mock()])
    session.buffer.side_effect = lambda n: Mock(nbytes=n)
    monkeypatch.setattr(sessions, "Session", lambda *a, **kw: session)
    monkeypatch.setattr(sessions, "device_worker_capacity", lambda target: 4)
    monkeypatch.setattr(lfm_q4, "make_decode", Mock())
    monkeypatch.setattr(lfm_q4, "make_prefill", Mock())
    monkeypatch.setattr(lfm_q4.kernels, "make_prefill", Mock())
    weights = {name: name for name in bundle.read_header(path)["tensors"]}
    monkeypatch.setattr(bundle, "load", lambda *args: weights)
    d = Decoder(path, max_pos=256, max_tokens=256, prefill_rows=128, w8a8=w8a8, profile_prefill=w8a8)
    d.prefill([1, 2])
    d._decode([3], 2, 1, 1)
    d.close()
    decode, prefill = [kernel.call_args.args for kernel in session.kernels]
    projections = ("conv.in_proj", "attn.qkv", "out_proj", "ffn.w13", "ffn.w2")
    assert prefill[:10] == decode[:10] == tuple(k for name in projections for k in (name, name + ".scale"))
    assert decode[10:12] == ("head", "head.scale")
    assert prefill[10:17] == decode[12:19] == ("embed", "embed.scale", "op_norm", "ffn_norm", "q_norm", "k_norm", "conv")
    assert decode[19] == "final_norm"
    assert prefill[17:22] == decode[20:25]
    assert decode[22:25] == (d.kv_k, d.kv_v, d.conv_state)
    assert prefill[22].write.call_args.args[0].tolist() == [[0, 0], [1, 0], [0, 1]]
    assert tuple(b.nbytes for b in decode[25:29]) == (4 * c.dim, 4 * c.dim, 4 * c.ff, 64)
    assert decode[29:] == (d.tokens, d.logits, d.scores, d.sampling, 2, 1, 1)
    if w8a8:
        assert prefill[23] is d.batch_x and prefill[26] is d.phase_times
        assert d.phase_times.nbytes == 8 * torch.Size(d.profile_shape).numel()
    assert prefill[27 if w8a8 else 23 :] == (d.tokens, 0, 2)


def _header_of(kind, tiny_bundle):
    header = bundle.read_header(tiny_bundle[-1])
    if kind == "fp16":
        return {**header, "quant": {}}
    if kind == "group-128":
        quant = {name: dict(q) for name, q in header["quant"].items()}
        quant["ffn.w2"]["group"] = 128
        return {**header, "quant": quant}
    return header


@pytest.mark.parametrize(
    "kind,rows,w8a8,expected",
    [
        # By default, W8A8 wherever the bundle and the prefill allow it.
        ("q4", "auto", None, True),
        ("q4", 128, None, True),
        ("q4", 1024, None, True),
        ("q4", None, None, False),
        ("fp16", "auto", None, False),
        ("group-128", "auto", None, False),
        ("q4", 64, None, "multiple of 128 rows, got 64"),
        # Opting out always runs the bundle's own prefill.
        ("q4", "auto", False, False),
        ("q4", 64, False, False),
        ("fp16", "auto", False, False),
        # Requiring W8A8 fails where the default would fall back.
        ("q4", "auto", True, True),
        ("q4", None, True, "unavailable: prefill_rows=None runs prompts through the decode"),
        ("fp16", 256, True, "unavailable: the fp16 bundle has no Q4 projections"),
        ("group-128", "auto", True, "unavailable: Q4 prefill requires signed int4 with 64-column groups for ffn.w2"),
    ],
)
def test_w8a8_prefill_is_the_default_where_the_bundle_supports_it(tiny_bundle, kind, rows, w8a8, expected):
    from engine.runtime.placement import select_w8a8

    header = _header_of(kind, tiny_bundle)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=re.escape(expected)):
            select_w8a8(header, rows, w8a8)
    else:
        assert select_w8a8(header, rows, w8a8) is expected


@pytest.mark.parametrize(
    "requested,capacity,expected",
    [(None, 6, 6), (None, 4, 4), (None, 1, 1), (4, 6, 4), (4, 4, 4), (1, 4, 1), (6, 4, "1 to 4 workers"), (0, 6, "1 to 6 workers")],
)
def test_w8a8_prefill_workers_default_to_the_dsp_capacity(requested, capacity, expected):
    from engine.runtime.placement import prefill_worker_count

    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            prefill_worker_count(requested, capacity)
    else:
        assert prefill_worker_count(requested, capacity) == expected


@pytest.mark.parametrize("requested,capacity", [(None, 6), (None, 4), (3, 4), (6, 4)])
def test_decoder_builds_the_w8a8_prefill_for_the_device_workers(tiny_bundle, monkeypatch, requested, capacity):
    from engine import kernels as prefill_int8
    import tilelang.hexagon.runtime.session as sessions

    built, asked = [], []

    class ReachedSession(Exception):
        pass

    def session(kernels, **kwargs):
        raise ReachedSession

    monkeypatch.setattr(lfm_q4, "make_decode", lambda *args: "decode")
    monkeypatch.setattr(prefill_int8, "make_prefill", lambda *args, workers, **kwargs: built.append(workers))
    monkeypatch.setattr(sessions, "device_worker_capacity", lambda target: asked.append(target) or capacity)
    monkeypatch.setattr(sessions, "Session", session)
    if requested is not None and requested > capacity:
        monkeypatch.setattr(lfm_q4, "make_decode", lambda *args: pytest.fail("built decode before checking capacity"))
        with pytest.raises(ValueError, match=f"1 to {capacity} workers"):
            Decoder(tiny_bundle[-1], max_pos=256, max_tokens=256, prefill_workers=requested)
        assert built == []
        return
    with pytest.raises(ReachedSession):
        Decoder(tiny_bundle[-1], max_pos=256, max_tokens=256, prefill_workers=requested)
    assert built == [capacity if requested is None else requested] and len(asked) == 1


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"w8a8": False, "prefill_workers": 4}, "--workers requires W8A8 prefill"),
        ({"prefill_rows": None, "prefill_workers": 4}, "--workers requires W8A8 prefill"),
        ({"w8a8": False, "profile_prefill": True}, "--profile-prefill requires W8A8 prefill"),
    ],
)
def test_decoder_rejects_w8a8_options_without_the_w8a8_prefill(tiny_bundle, monkeypatch, kwargs, message):
    import tilelang.hexagon.runtime.session as sessions

    def unreachable(*args, **kwargs):
        raise AssertionError("a rejected decoder must not reach the device")

    monkeypatch.setattr(sessions, "Session", unreachable)
    monkeypatch.setattr(sessions, "device_worker_capacity", unreachable)
    with pytest.raises(ValueError, match=message):
        Decoder(tiny_bundle[-1], **kwargs)
