"""Staged token generation with tiny reference models and the SDK simulator."""

import copy
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading

import pytest
import torch

from tilelang.engine.lower import extrac_params
from tilelang.hexagon.runtime import session as runtime

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/hexagon/llm"))
from engine.kernels.common.control import make_control  # noqa: E402
from engine.kernels.common.sampling import NOISE_KEYS  # noqa: E402
from engine.runtime import stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.weights import fp16  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from llm_test_utils import _write_model, fp16_bundle as fp16_bundle  # noqa: E402
from test_tilelang_hexagon_llm_qwen3_stages import HostSession  # noqa: E402


def _sample(logits, scale, seed, pos):
    """The same position and seed inputs as common.sampling.add_gumbel."""
    if scale:
        x = torch.arange(logits.numel())
        y = torch.full_like(x, pos ^ ((seed & 65535) << 16))
        for i, key in enumerate(NOISE_KEYS):
            x = ((((x >> 8) | (x << 24)) + y) ^ key ^ (0 if i else seed >> 16)) & 0xFFFFFFFF
            y = (((y << 3) | (y >> 29)) ^ x) & 0xFFFFFFFF
        u = ((y >> 8).float() + 0.5) / (1 << 24)
        logits = logits * scale - torch.log(-torch.log(u.clamp_max(1 - 2**-24)))
    return int(logits.argmax())


class ReferenceSession(HostSession):
    """Real argument plans and token buffers, with CPU model math at each step."""

    def __init__(self, kernels, *, processes, domains=None, target=None):
        if target is not None:  # LFM uses Session directly
            kernels = runtime.lower_kernels(kernels, target)
        super().__init__(kernels, processes=processes, domains=domains)
        self.windows = []

    def _run(self, kernel, given, process):
        # The reference has its own embedding. Check that control did not
        # displace the embedding converter during single-process LFM setup.
        assert kernel is self.kernels[-2] and len(given) == 3

    def checkpoint(self, *, restore):
        if restore:
            self.state = self.saved
        else:
            self.saved = copy.deepcopy(self.state)

    def pipeline(self, calls, steps, *, dynamic=False, on_event=None, control=None):
        self._pipeline_plan(calls)
        d = self.decoder
        assert control is None
        kernel, _, args = calls[0]
        pos, forced, offset = args[-3:]
        start = pos + offset.first
        self.calls.append((start, steps, dynamic))
        if not start:
            self.state = self.model.new_state()
        assert self.state.pos == start
        if kernel is self.kernels[1] and d.prefill_rows:
            assert not dynamic and steps == 1
            for token in d._read_tokens(0, forced):
                self.model.decode(token, self.state)
            return runtime.PipelineResult(1, False)
        scale, seed = struct.unpack("ff", d.sampling.read())
        if dynamic:
            assert len(calls) == 2 and calls[-1][:2] == (self.kernels[-1], 0)
            tokens, table, step, n_forced, count = calls[-1][2]
            assert tokens is d.tokens and table is d.stops and step.first == offset.first == 0
            assert forced == n_forced and steps == forced - 1 + count
            stops = struct.unpack("8i", table.read())
        for i in range(steps):
            t = offset.first + i
            logits = self.model.decode(d._read_tokens(t, 1)[0], self.state)
            if t + 1 < forced:
                continue
            token = _sample(logits, scale, int(seed), pos + t)
            d.tokens.write(struct.pack("i", token), (t + 1) * 4)
            if dynamic:
                cancelled = on_event(runtime.PipelineEvent(0, i, 1, 0, token))
                if cancelled or token in stops or i + 1 == steps:
                    self.windows.append((tokens.read(), table.read(), forced, count, i + 1))
                    return runtime.PipelineResult(i + 1, True, cancelled)
        return runtime.PipelineResult(steps, False)


@pytest.fixture(scope="module", params=["qwen3", "lfm3"])
def reference(request, tmp_path_factory, fp16_bundle):
    if request.param == "lfm3":
        path = fp16_bundle("lfm3")
        model = fp16.DeviceModel(*fp16.read_weights(path))
    else:
        path = str(tmp_path_factory.mktemp("qwen") / "tiny.bundle")
        _write_model(path, False)
        model = BundleModel(path)
    return path, model


def _decoder(monkeypatch, reference, rows=None):
    path, model = reference
    monkeypatch.setattr(runtime, "Session", ReferenceSession)
    monkeypatch.setattr(runtime, "lower_kernels", lambda kernels, target: [("test", "", extrac_params(f), out) for f, out in kernels])
    workers = 4 if rows and model.c.model_type == "qwen3" else None
    d = Decoder(path, max_pos=256, max_tokens=8, prefill_rows=rows, prefill_workers=workers, processes=1)
    d.session.model, d.session.decoder = model, d
    d._copy_chat_conv = d.session.checkpoint
    return d


def _tokens(parts):
    return [t for part in parts for t in part]


def _compare(d):
    for prompt, temperature in [([4], 0), ([1, 9, 2], 0.8), (list(range(1, 20)), 0.6)]:
        args = prompt, 10, temperature, 71357
        baseline = _tokens(d.stream(*args, chunk=3))
        timings = []
        assert list(d.stream(*args, timings=timings)) == [[token] for token in baseline]
        assert len(baseline) == 10 and sum(n for _, n, _ in timings) == len(prompt) + 9 == d.session.state.pos
        # Include a prompt token and place the first prediction in the final slot.
        stops = [prompt[-1]] * 7 + [baseline[0]]
        timings.clear()
        assert list(d.stream(*args, stop_tokens=stops, timings=timings)) == [[baseline[0]]]
        assert sum(n for _, n, _ in timings) == len(prompt) == d.session.state.pos
        assert _tokens(d.stream(*args, chunk=3, stop_tokens=stops)) == baseline[:1]


@pytest.mark.parametrize("rows", [None, 128])
def test_reference_stream(monkeypatch, reference, rows):
    d = _decoder(monkeypatch, reference, rows)
    _compare(d)
    d.close()


def test_three_turns_and_divergence(monkeypatch, reference):
    d = _decoder(monkeypatch, reference)
    prompt = [1, 2, 3]
    turns = []
    for _ in range(3):
        expected = _tokens(d.stream(prompt, 4, 0.7, 42, chunk=2))
        eos = expected[2]
        answer = expected[: expected.index(eos) + 1]
        turns.append((prompt, eos, answer))
        prompt = prompt + answer + [9, 5]

    start = 0
    for prompt, eos, answer in turns:
        d.session.calls.clear()
        assert _tokens(d.stream(prompt, 5, 0.7, 42, stop_tokens=[eos], reuse=True)) == answer
        assert d.session.calls[0][0] == start
        assert d._chat_tokens == prompt + answer[:-1]
        start = len(d._chat_tokens)
        assert d.session.state.pos == start

    changed = prompt[:-1] + [19, 30]
    d.session.calls.clear()
    actual = _tokens(d.stream(changed, 3, reuse=True))
    assert d.session.calls[0][0] == len(prompt) - 1
    assert actual == d.generate(changed, 3)
    d.close()


@pytest.mark.parametrize("throw", [False, True])
def test_close_cancels_and_joins(monkeypatch, reference, throw):
    d = _decoder(monkeypatch, reference)
    original = d.session.pipeline
    cancel, exited = threading.Event(), threading.Event()
    monkeypatch.setattr(stages, "Event", lambda: cancel)

    def run(calls, steps, *, on_event, **kwargs):
        assert not on_event(runtime.PipelineEvent(0, 0, 1, 0, 5))
        # The generator must yield before pipeline returns. Only the next
        # callback can ask the Session to cancel and drain the reply.
        assert cancel.wait(5)
        assert on_event(runtime.PipelineEvent(0, 1, 1, 0, 6))
        exited.set()
        return runtime.PipelineResult(2, True, True)

    d.session.pipeline = run
    stream = d.stream([3], 7, reuse=True)
    assert next(stream) == [5]
    with pytest.raises(RuntimeError, match="close"):
        d.reset()
    if throw:
        with pytest.raises(ValueError, match="consumer"):
            stream.throw(ValueError("consumer"))
    else:
        stream.close()
    assert exited.is_set() and d._chat_tokens is None
    d.session.pipeline = original
    monkeypatch.setattr(stages, "Event", threading.Event)
    assert _tokens(d.stream([3], 2, reuse=True)) == d.generate([3], 2)
    d.close()


def test_stream_error_and_validation(monkeypatch, reference):
    d = _decoder(monkeypatch, reference)
    for ids in ([-1], [d.c.vocab], [1.5], list(range(9))):
        with pytest.raises(ValueError, match="stop token"):
            list(d.stream([1], 1, stop_tokens=ids))
    assert not d.session.calls

    def fail(*args, on_event, **kwargs):
        on_event(runtime.PipelineEvent(0, 0, 1, 0, 6))
        raise RuntimeError("dispatch failed")

    original = d.session.pipeline
    d.session.pipeline = fail
    stream = d.stream([1], 7, reuse=True)
    assert next(stream) == [6]
    with pytest.raises(RuntimeError, match="dispatch failed"):
        next(stream)
    assert d._chat_tokens is None

    def incomplete(*args, on_event, **kwargs):
        on_event(runtime.PipelineEvent(0, 0, 1, 0, 6))
        return runtime.PipelineResult(2, True)

    d.session.pipeline = incomplete
    with pytest.raises(RuntimeError, match="inconsistent decode result"):
        list(d.stream([1], 7, stop_tokens=[6]))
    d.session.pipeline = original
    assert _tokens(d.stream([1], 2)) == d.generate([1], 2)
    d.close()


@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("cached", [False, True])
def test_control_arguments(arch, cached):
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    lowered = runtime.lower_kernels([(make_control(64, cached_tokens=cached), [])], target)
    ((_, source, _, _),) = lowered
    assert ("tl_hexagon_cache_writeback(" in source) == cached
    if cached:
        assert source.index("tl_hexagon_cache_writeback(") < source.index("dma_async_submit(")
    # The explicit writeback must not trigger another flush at DMA submit.
    loads = [line for line in source.splitlines() if "dma_async_submit(" in line]
    assert len(loads) == 2 and all(", 3))" in line for line in loads)
    assert source.index("dma_async_wait(") < source.index("tl_sched_emit(") < source.index("tl_sched_stop()")
    session = HostSession(lowered, processes=2, domains=[3, 3])
    tokens, stops = session.buffer(256), session.buffer(32, [1])
    kernel = session.kernels[0]
    args = [tokens, stops, session.STEP + 2, 3, 8]
    session._pipeline_plan([(kernel, 1, args)])
    with pytest.raises(ValueError, match="mapped"):
        session._pipeline_plan([(kernel, 0, args)])
    with pytest.raises(ValueError, match="32 bytes"):
        session._pipeline_plan([(kernel, 1, [tokens, session.buffer(28), *args[2:]])])
    with pytest.raises(ValueError, match="256 bytes"):
        session._pipeline_plan([(kernel, 1, [session.buffer(252), *args[1:]])])
    session.close()


@pytest.mark.skipif(os.getenv("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_stream_control_simulator(arch, tmp_path, monkeypatch, reference):
    """Replay the reference windows with real lowered control and schedule.h."""
    from test_tilelang_hexagon_dequant_sim import _tool
    from test_tilelang_hexagon_llm_qwen3_decode_sim import _sim_headers

    with monkeypatch.context() as host:
        d = _decoder(host, reference)
        _compare(d)
        inputs = tmp_path / "windows"
        with inputs.open("wb") as f:
            for tokens, stops, forced, count, done in d.session.windows:
                f.write(tokens + stops + struct.pack("3i", forced, count, done))
        d.close()
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    ((name, source, _, _),) = runtime.lower_kernels([(make_control(8, cached_tokens=d.fp16), [])], target)
    (tmp_path / "kernel.cc").write_text(source)
    headers = _sim_headers(tmp_path)
    # The simulator uses the delayed-copy DMA model and has no QuRT.
    with (headers / "dma.h").open("a") as f:
        f.write("inline int tl_hexagon_cache_writeback(const void*, unsigned, unsigned, unsigned) { return 0; }\n")
    (tmp_path / "qurt.h").write_text("#define QURT_TIMER_MIN_DURATION 1\nstatic void qurt_sleep(int) {}\n")
    (tmp_path / "HAP_perf.h").write_text("static uint64_t HAP_perf_get_qtimer_count() { return 0; }\n")
    driver = tmp_path / "driver.cc"
    driver.write_text(
        """
#include <hexagon_standalone.h>
#include <stdio.h>
#include <string.h>
#include <tl_templates/hexagon/schedule.h>
#include "kernel.cc"
alignas(128) static uint32_t page[tl_sched::bytes / 4];
alignas(128) static int32_t tokens[8], stops[8];
int main(int argc, char **argv) {
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  FILE *in = fopen(argv[1], "rb");
  if (!in) return 1;
  int n = 0, meta[3];
  while (fread(tokens, sizeof tokens, 1, in)) {
    if (!fread(stops, sizeof stops, 1, in) || !fread(meta, sizeof meta, 1, in)) return 2;
    memset(page, 0, sizeof page);
    int forced = meta[0], count = meta[1], done = meta[2];
    auto *stop = tl_gang::line(page, tl_sched::stops);
    auto *published = tl_gang::line(page, tl_sched::writes);
    for (int t = 0; t < forced - 1 + count; ++t) {
      tl_sched::active = {page, 0, (unsigned)t, 0, 1, nullptr, tl_gang::ok};
      if (KERNEL(tokens, stops, t, forced, count)) return 3;
      if (t + 1 < forced) {
        if (*published || *stop) return 4;
        continue;
      }
      unsigned emitted = t + 2 - forced;
      if (*published != emitted) return 5;
      auto *record = tl_gang::line(page, tl_sched::rings) + 4 * (emitted - 1);
      if (record[0] != t || record[1] != 1 || record[2] != 0 || record[3] != tokens[t+1]) return 6;
      if (*stop) {
        if (*stop != done || done != t + 1) return 7;
        break;
      }
    }
    if (!*stop) return 8;
    ++n;
  }
  return n == WINDOWS ? 0 : 9;
}
""".replace("KERNEL(", name + "(").replace("WINDOWS", str(len(d.session.windows)))
    )
    exe = tmp_path / "control"
    flags = [f"-m{arch}", "-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-I", tmp_path, "-I", ROOT / "src"]
    subprocess.run([_tool("hexagon-clang++"), *flags, driver, "-o", exe], cwd=tmp_path, check=True, timeout=120)
    subprocess.run([_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", inputs], cwd=tmp_path, check=True, timeout=120)
