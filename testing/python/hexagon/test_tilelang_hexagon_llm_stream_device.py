"""Offline SDK builds and opt-in streaming checks on full-sized bundles."""

import os
from pathlib import Path
import statistics
import sys

import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import session as runtime
from session_test_utils import build_offline

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.kernels.common.control import make_control  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402

CASE = os.getenv("TL_HEXAGON_LLM_STREAM_CASE")
LIVE = pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not CASE, reason="select a streaming device case explicitly")


@T.prim_func
def stamp(scratch: T.Tensor((1,), "int32"), step: T.int32):
    with T.Kernel(1):
        scratch[0] = step


@pytest.mark.parametrize("cached", [False, True])
def test_stream_offline(tmp_path, cached):
    build_offline(tmp_path, runtime.lower_kernels([(stamp, []), (make_control(129, cached_tokens=cached), [])]))


@LIVE
def test_stream_device():
    if CASE == "control":
        for cached in (False, True):
            _control_probe(cached)
        return

    options = {
        "p1": {"processes": 2},
        "p2": {"streamed": True},
        "p4": {"tensor_parallel": True},
        "pairs": {"tensor_parallel": True, "processes": 4},
        "lfm3": {},
    }
    checkpoint = os.getenv("TL_HEXAGON_LLM_TOKENIZER")
    if checkpoint:
        from engine.model.text import Text

        text = Text(checkpoint)
        messages = ["Reply only with OK.", "What is 17 times 23?", "Translate to French: It is sunny."]
        prompts = [text.chat([{"role": "user", "content": m}], enable_thinking=False) for m in messages]
        stops = text.stop_tokens
    else:
        assert CASE == "lfm3", "set TL_HEXAGON_LLM_TOKENIZER to the checkpoint directory"

    d = Decoder(os.environ["TL_HEXAGON_LLM_HEADER"], os.environ["TL_HEXAGON_LLM_BUNDLE"], **options[CASE])
    try:
        assert d.fp16 == (CASE == "lfm3") and d.qwen3 == (CASE != "lfm3")
        if not checkpoint:
            prompts = [[d.c.bos], [d.c.bos, 17, 23], [d.c.bos, 89, 5, 1214, 9]]
            stops = (d.c.eos,)
        stopped = 0
        for i, ids in enumerate(prompts):
            args = ids, 64, (0.7 if i == 2 else 0.0), 37
            baseline = [t for part in d.stream(*args, chunk=16, stop_tokens=stops) for t in part]
            timings = []
            assert list(d.stream(*args, stop_tokens=stops, timings=timings)) == [[t] for t in baseline]
            # The prefill consumed all but one prompt token. Decoder reports
            # the actual PipelineResult.steps, including the closing token.
            counts = [n for phase, n, _ in timings if phase == "decode"]
            assert counts == [len(baseline)]
            eos = baseline[-1] in stops
            assert eos or counts == [64]
            stopped += eos
            print(f"{CASE} prompt={i} equal steps={counts[0]} stop={eos} final_id={baseline[-1]}")
            timings.clear()
            assert list(d.stream(*args, stop_tokens=[baseline[0]], timings=timings)) == [baseline[:1]]
            assert [n for phase, n, _ in timings if phase == "decode"] == [1]
        if checkpoint:
            assert stopped, "none of the three replies reached a natural stop token"
    finally:
        d.close()


def _control_probe(cached):
    """Pair a dynamic caller alone with the same caller plus the final stage."""
    with runtime.Session([(stamp, []), (make_control(129, cached_tokens=cached), [])]) as s:
        scratch, tokens, stops = s.buffer(4), s.buffer(129 * 4), s.buffer(32)
        tokens.write(torch.arange(129, dtype=torch.int32))
        stops.write(torch.full((8,), -1, dtype=torch.int32))
        base = [(s.kernels[0], 0, [scratch, s.STEP])]
        full = base + [(s.kernels[1], 0, [tokens, stops, s.STEP, 1, 128])]

        def run(control):
            events = []
            result = s.pipeline(full if control else base, 128, dynamic=True, on_event=events.append)
            assert result == runtime.PipelineResult(128, control)
            assert [e.value for e in events] == (list(range(1, 129)) if control else [])
            return s.last_run_seconds() * 1e6 / 128

        run(False)
        run(True)
        samples = [run(control) for _ in range(3) for control in (False, True, True, False)]
        a, b = samples[0::4] + samples[3::4], samples[1::4] + samples[2::4]
        delta = statistics.median(y - x for x, y in zip(a, b, strict=True))
        print(f"cached={cached} agent us/step stamp={statistics.median(a):.3f} with_control={statistics.median(b):.3f} delta={delta:.3f}")
