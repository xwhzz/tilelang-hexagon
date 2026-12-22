"""LFM2 Q4 Decoder and CLI with real argument plans and tiny CPU model math."""

import copy
from pathlib import Path
import struct
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from tilelang.engine.lower import extrac_params
from tilelang.hexagon.runtime import session as runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.runtime import stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from llm_test_utils import tiny_bundle as tiny_bundle  # noqa: E402
from test_tilelang_hexagon_llm_qwen3_stages import HostSession  # noqa: E402
from test_tilelang_hexagon_llm_stream import _sample  # noqa: E402


class Q4Session(HostSession):
    """Simulate only transport and math. Both variants use the Decoder's buffers."""

    def __init__(self, kernels, *, target):
        funcs = [f for f, _ in kernels]
        assert 1 <= len(funcs) <= 2
        self.stream = funcs[0].buffer_map[funcs[0].params[-4]].name == "stops"
        if len(funcs) == 2:
            assert funcs[1].buffer_map[funcs[1].params[-3]].name == "tokens"
        super().__init__([("test", "", extrac_params(f), out) for f, out in kernels], processes=1, domains=None)

    def run_sequence(self, operations):
        # Store and restore the corresponding reference state at the same
        # boundaries as the Decoder's on-device convolution checkpoint.
        (op,) = operations
        if op.src is self.conv:
            self.backup, self.saved = op.dst, copy.deepcopy(self.state)
        else:
            assert op.src is self.backup and op.dst is self.conv
            self.state = self.saved

    def _run(self, kernel, given, process):
        if kernel.index == 1:
            tokens, pos, n = given[-3:]
            self._start(pos)
            for token in struct.unpack(f"{n}i", tokens.read(n * 4)):
                self.model.decode(token, self.state)
            return
        assert not self.stream
        self._decode(given)

    def pipeline(self, calls, steps, *, on_event):
        assert self.stream and steps == 1
        self._pipeline_plan(calls)
        ((kernel, process, args),) = calls
        assert kernel is self.kernels[0] and process == 0
        return self._decode(args, on_event)

    def _start(self, pos):
        if pos == 0:
            self.state = self.model.new_state()
        assert self.state.pos == pos

    def _decode(self, args, on_event=None):
        pos, n, forced = args[-3:]
        self._start(pos)
        buffers = args[:-3]
        stops = struct.unpack("8i", buffers.pop().read()) if self.stream else ()
        self.conv = buffers[-9]
        tokens, logits, scores, sampling = buffers[-4:]
        scale, seed = struct.unpack("ff", sampling.read())
        self.calls.append((pos, n, forced, stops))
        for t in range(n):
            token = struct.unpack("i", tokens.read(4, 4 * t))[0]
            values = self.model.decode(token, self.state)
            logits.write(values)
            if t + 1 < forced:
                label = struct.unpack("i", tokens.read(4, 4 * (t + 1)))[0]
                scores.write(struct.pack("f", values.log_softmax(0)[label]), 4 * t)
                continue
            token = _sample(values, scale, int(seed), pos + t)
            tokens.write(struct.pack("i", token), 4 * (t + 1))
            if self.stream:
                if on_event(runtime.PipelineEvent(0, 0, 0, 0, token)):
                    return runtime.PipelineResult(1, False, True)
                if token in stops:
                    break
        return runtime.PipelineResult(1, False)


@pytest.fixture(scope="module")
def model(tiny_bundle):
    return BundleModel(tiny_bundle[-1])


@pytest.fixture
def sessions(monkeypatch, model):
    opened = []
    monkeypatch.setattr(runtime, "device_worker_capacity", lambda target: 4)

    class Session(Q4Session):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model = model
            opened.append(self)

    monkeypatch.setattr(runtime, "Session", Session)
    yield opened
    for session in opened:
        session.close()


@pytest.fixture
def pair(tiny_bundle, sessions):
    path = tiny_bundle[-1]
    plain = Decoder(path, max_pos=64, max_tokens=24, prefill_rows=None)
    stream = Decoder(path, max_pos=64, max_tokens=8, prefill_rows=None, stream_q4=True)
    assert [s.stream for s in sessions] == [False, True]
    assert all(len(s.kernels) == 1 for s in sessions)
    return plain, stream


@pytest.mark.parametrize("temperature", [0, 0.8])
def test_q4_exact_windows(pair, temperature):
    plain, stream = pair
    prompt = [1, 523, 17]
    args = prompt, 18, temperature, 71357
    chunks = list(plain.stream(*args))
    assert list(map(len, chunks)) == [16, 2]
    expected = chunks[0] + chunks[1]
    timings = []
    assert list(stream.stream(*args, timings=timings)) == [[t] for t in expected]
    assert [c[:3] for c in stream.session.calls] == [(0, 7, 3), (7, 7, 1), (14, 6, 1)]
    assert [n for _, n, _ in timings] == [7, 7, 6]
    # Stop inside the first window, at its edge, and after resuming.
    for i in (1, 4, 6):
        assert expected[i] not in expected[:i]
        timings.clear()
        stops = [prompt[1]] * 7 + [expected[i]]
        assert list(stream.stream(*args, timings=timings, stop_tokens=stops, reuse=False)) == [[t] for t in expected[: i + 1]]
        assert sum(n for _, n, _ in timings) == stream.session.state.pos == len(prompt) + i
    # A prompt longer than the window also needs fully forced calls.
    long = list(range(1, 20))
    assert list(stream.stream(long, 4)) == [[t] for t in plain.generate(long, 4)]


def test_q4_fixed_length_calls_clear_stops(pair):
    plain, stream = pair
    prompt = [1, 523, 17]
    expected = plain.generate(prompt, 12, 0.8, 17)
    assert list(stream.stream(prompt, 5, 0.8, 17, stop_tokens=[expected[0]])) == [[expected[0]]]
    assert stream.generate(prompt, 12, 0.8, 17) == expected
    assert stream.score(prompt) == plain.score(prompt)
    assert stream.session.calls[-1] == (0, 2, 3, (-1,) * 8)
    for d in pair:
        d.reset()
    ids, logits = plain.run(prompt, 0, 6, 3, 0.8, 17)
    actual, actual_logits = stream.run(prompt, 0, 6, 3, 0.8, 17)
    assert actual == ids and torch.equal(actual_logits, logits)
    assert stream.session.calls[-1] == (0, 6, 3, (-1,) * 8)
    # An explicit chunk groups outputs without changing the open kernel.
    assert list(stream.stream(prompt, 5, 0.8, 17, chunk=3)) == [expected[:3], expected[3:5]]


def test_q4_rejects_incomplete_windows(pair, monkeypatch):
    plain, stream = pair

    def incomplete(calls, steps, *, on_event):
        on_event(runtime.PipelineEvent(0, 0, 0, 0, 17))
        return runtime.PipelineResult(1, False)

    with monkeypatch.context() as m:
        m.setattr(stream.session, "pipeline", incomplete)
        with pytest.raises(RuntimeError, match="inconsistent decode result"):
            stream.run([1], 0, 4, 1)
        it = stream.stream([1], 4, stop_tokens=[7], reuse=True)
        assert next(it) == [17]
        with pytest.raises(RuntimeError, match="inconsistent decode result"):
            next(it)
        assert stream._chat_tokens is None
    assert stream.generate([1], 2) == plain.generate([1], 2)


def test_q4_chat_keeps_consumed_prefix(pair):
    plain, stream = pair
    prompt, start = [1, 523], 0
    for _ in range(3):
        expected = plain.generate(prompt, 3, 0.8, 17)
        stream.session.calls.clear()
        actual = list(stream.stream(prompt, 6, 0.8, 17, stop_tokens=[expected[-1]], reuse=True))
        assert actual == [[t] for t in expected]
        assert stream.session.calls[0][0] == start
        assert stream._chat_tokens == prompt + expected[:-1]
        start = len(stream._chat_tokens)
        assert stream.session.state.pos == start
        prompt = prompt + expected + [8, 5]
    changed = stream._chat_tokens[: stream._chat_saved_pos] + [77, 83]
    stream.session.calls.clear()
    assert list(stream.stream(changed, 2, reuse=True)) == [[t] for t in plain.generate(changed, 2)]
    assert stream.session.calls[0][0] == len(changed) - 2


def test_q4_close_joins_and_releases_decoder(pair, monkeypatch):
    plain, stream = pair
    cancel, joined = threading.Event(), threading.Event()

    def wait_for_cancel(calls, steps, *, on_event):
        assert not on_event(runtime.PipelineEvent(0, 0, 0, 0, 17))
        assert cancel.wait(5)
        assert on_event(runtime.PipelineEvent(0, 0, 0, 0, 18))
        joined.set()
        return runtime.PipelineResult(1, False, True)

    with monkeypatch.context() as m:
        m.setattr(stages, "Event", lambda: cancel)
        m.setattr(stream.session, "pipeline", wait_for_cancel)
        it = stream.stream([1], 7, reuse=True)
        assert next(it) == [17]
        it.close()
        assert joined.is_set() and stream._chat_tokens is None
    assert list(stream.stream([1], 3, reuse=True)) == [[t] for t in plain.generate([1], 3)]


@pytest.mark.parametrize("option,streamed", [([], True), (["--chunk"], False), (["--chunk", "2"], False)])
def test_q4_generate_cli(tiny_bundle, sessions, monkeypatch, capsys, option, streamed):
    import generate

    path = tiny_bundle[-1]
    text = SimpleNamespace(chat=lambda messages: [1, 523], stop_tokens=(7,), decode=lambda ids: str(ids))
    monkeypatch.setattr(generate, "Text", lambda *_: text)
    args = ["generate", path, path, "ckpt", "--prompt", "hi", "--max-pos", "256", "--max-new", "3", "--show-ids"]
    monkeypatch.setattr(sys, "argv", args + option)
    generate.main()
    (session,) = sessions
    assert session.stream == streamed and len(session.kernels) == 2
    assert [c[1] for c in session.calls] == ([2, 1] if option[-1:] == ["2"] else [3])
    assert session.calls[0][3] == ((7,) + (-1,) * 7 if streamed else ())
    assert "decode 3 steps" in capsys.readouterr().out


@pytest.mark.parametrize("streamed", [False, True])
def test_q4_bench_cli(tiny_bundle, sessions, monkeypatch, capsys, streamed):
    import bench

    path = tiny_bundle[-1]
    args = ["bench", path, path, "--pp", "0", "--tg", "4", "--runs", "1", "--depth", "3", "--max-pos", "256"]
    monkeypatch.setattr(sys, "argv", args + (["--stream-decode"] if streamed else []))
    bench.main()
    (session,) = sessions
    assert session.stream == streamed and len(session.kernels) == 2
    assert session.calls == [(3, 4, 1, (-1,) * 8 if streamed else ())]
    output = capsys.readouterr().out
    assert "tg4 @ d3 | 250.0 | 16.0" in output
    assert ("tg uses dynamic decode" in output) == streamed
