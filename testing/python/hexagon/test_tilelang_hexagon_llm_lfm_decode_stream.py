"""LFM2 Q4 streamed decode ABI, event accounting and phone comparison."""

import os
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest
import torch

from tilelang.hexagon.runtime.session import PipelineEvent, PipelineResult, Session, lower_kernels

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.kernels.lfm import decode_q4  # noqa: E402
from engine.model.config import Config  # noqa: E402
from engine.runtime import lfm_q4  # noqa: E402
from engine.runtime.placement import normalize_placement  # noqa: E402
from engine.weights import bundle  # noqa: E402
from llm_test_utils import DEVICE  # noqa: E402
from llm_test_utils import tiny_bundle as tiny_bundle  # noqa: E402


@pytest.mark.parametrize(("arch", "cooperative"), [("v73", False), ("v79", True)])
def test_stream_exit(tiny_bundle, arch, cooperative):
    c, _, _, path = tiny_bundle
    shapes = {k: tuple(v["shape"]) for k, v in bundle.read_header(path)["tensors"].items()}
    plain, stream = [decode_q4.make_decode(c, shapes, 256, 64, cooperative=cooperative, stream=s) for s in (False, True)]

    def signature(fn):
        return [fn.buffer_map[p].name if p in fn.buffer_map else p.name for p in fn.params]

    assert signature(plain)[-4:] == ["sampling", "pos0", "n", "n_forced"]
    assert signature(stream) == signature(plain)[:-3] + ["stops", "pos0", "n", "n_forced"]
    ((_, source, _, _),) = lower_kernels([(stream, [])], target={"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    barrier = "tl_cooperative_checkpoint(" if cooperative else "tl_grid_sync("
    emit = source.index("tl_sched_emit(")
    poll = source.index("tl_sched_cancelled()")
    # No other loop can absorb this break. The normal DMA epilogue must
    # run before the worker releases its arena, including on a short run.
    assert emit < poll < source.rindex(barrier) < source.index("break;") < source.rindex("_wait(tl_dma_async, 0)")
    if cooperative:
        # Tiny model: two KV scans per worker, one head block checkpoint,
        # proposal exchange and the relocated sampling checkpoint.
        assert source.count(barrier) == 4 * c.layers + 2 + 1 + 2


def test_stream_counts_inputs_and_forwards_cancellation(tiny_bundle, monkeypatch):
    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)
    placement = normalize_placement(c, header, 256, 64, prefill_rows=None, offline=True)
    session = Mock(kernels=[object()])
    session.buffer.side_effect = lambda n: Mock(nbytes=n)
    factory = Mock(return_value=object())
    monkeypatch.setattr(decode_q4, "make_decode", factory)
    monkeypatch.setattr("tilelang.hexagon.runtime.session.Session", Mock(return_value=session))
    monkeypatch.setattr(bundle, "load", lambda *args: dict.fromkeys(lfm_q4.DECODE))
    _, _, bufs = lfm_q4.open_q4(c, header, path, None, 256, 64, placement, stream=True)
    assert factory.call_args.kwargs == {"stream": True}
    table = bufs["stops"]
    assert table.nbytes == 32 and bufs["decode"][-1] is table

    def pipeline(plan, steps, *, on_event):
        assert steps == 1 and plan == [(session.kernels[0], 0, [*bufs["decode"], 8, 12, 3])]
        assert table.write.call_args.args[0].tolist() == [7, 19] + [-1] * 6
        # One more event arrived while the cancellation was in flight.
        assert [on_event(PipelineEvent(0, 0, 0, 0, v)) for v in (51, 22, 70)] == [False, True, False]
        return PipelineResult(1, False, True)

    session.pipeline.side_effect = pipeline
    result = lfm_q4.run_stream(session, bufs, 8, 12, 3, stops=[7, 19], on_token=lambda token: token == 22)
    assert result == ([51, 22, 70], 5, PipelineResult(1, False, True))
    session.pipeline.side_effect = None
    session.pipeline.return_value = PipelineResult(1, False)
    assert lfm_q4.run_stream(session, bufs, 0, 2, 3) == ([], 2, PipelineResult(1, False))
    assert table.write.call_args.args[0].tolist() == [-1] * 8
    with pytest.raises(TypeError, match="on_token"):
        lfm_q4.run_stream(session, bufs, 0, 1, 1, on_token=42)
    for stops in ([-1], [c.vocab], range(9)):
        with pytest.raises(ValueError, match="stop token"):
            lfm_q4.run_stream(session, bufs, 0, 1, 1, stops=stops)
    for args in ((255, 2, 1), (0, 64, 1), (0, 1, 3)):
        with pytest.raises(ValueError, match="capacity"):
            lfm_q4.run_stream(session, bufs, *args)
    assert session.pipeline.call_count == 2


@DEVICE
@pytest.mark.skipif(os.environ.get("TL_LFM2_STREAM_TEST") != "1", reason="requires the LFM2 Q4 phone bundle")
def test_stream_phone():
    """Share weights, buffers and one session across both sides of each comparison."""
    path = os.environ["TL_LFM2_BUNDLE"]
    header = bundle.read_header(path)
    c = Config.from_dict(header["config"])
    placement = normalize_placement(c, header, 256, 256, prefill_rows=None)
    shapes = {k: tuple(v["shape"]) for k, v in header["tensors"].items()}
    stream = decode_q4.make_decode(c, shapes, 256, 256, stream=True)
    plain = decode_q4.make_decode(c, shapes, 256, 256).with_attr("global_symbol", "plain_decode")
    with Session([(stream, []), (plain, [])]) as session:
        weights = bundle.load(session, path, os.environ["TL_LFM2_DEVICE_BUNDLE"])
        bufs = lfm_q4._bind(session, weights, c, 256, 256, placement, stream=True)

        def run(mode, prompt, count, temperature=0, **options):
            forced = len(prompt)
            n = forced - 1 + count
            bufs["conv_state"].write(bytes(bufs["conv_state"].nbytes))
            tokens = torch.full((256,), -1, dtype=torch.int32)
            tokens[:forced] = torch.tensor(prompt)
            bufs["tokens"].write(tokens)
            bufs["sampling"].write(torch.tensor([1 / temperature if temperature else 0, 17], dtype=torch.float32))
            if mode == "stream":
                ids, consumed, result = lfm_q4.run_stream(session, bufs, 0, n, forced, **options)
                assert result.steps == 1 and consumed == forced - 1 + len(ids)
                assert result.cancelled == ("on_token" in options)
            else:
                args = [*bufs["decode"][:-1], 0, n, forced]
                if mode == "plain":
                    session.kernels[1](*args)
                else:
                    session.pipeline([(session.kernels[1], 0, args)], 1, dynamic=True)
            seconds = session.last_run_seconds()
            after = torch.frombuffer(bytearray(bufs["tokens"].read()), dtype=torch.int32).tolist()
            if mode != "stream":
                ids = after[forced : n + 1]
            assert after == prompt + ids + [-1] * (256 - forced - len(ids))
            assert all(0 <= token < c.vocab for token in ids)
            return ids, seconds

        # LFM2-1.2B chat template for "Reply only with OK.", "What is
        # 2 + 2?" and "Translate to French: The weather is nice today."
        questions = [
            [58423, 1550, 916, 24404, 523],
            [3493, 856, 730, 527, 2011, 730, 527, 540],
            [7478, 22658, 811, 5271, 535, 941, 7921, 856, 13915, 4008, 523],
        ]
        eos_case = None
        for question in questions:
            prompt = [1, 6, 6423, 708, *question, 7, 708, 6, 64015, 708]
            for temperature in (0, 0.8):
                expected, _ = run("plain", prompt, 32, temperature)
                assert run("stream", prompt, 32, temperature)[0] == expected
                if temperature == 0 and c.eos in expected[:-1]:
                    eos_case = prompt, expected[: expected.index(c.eos) + 1]
        print("matched 3 prompts, greedy and temperature=0.8 seed=17")
        assert eos_case is not None, "no early EOS in the three greedy replies"
        prompt, expected = eos_case
        assert run("stream", prompt, 32, stops=[c.eos])[0] == expected
        print(f"EOS id={c.eos} generated={len(expected)} extra_steps=0")

        seen = []

        def cancel(token):
            seen.append(token)
            return len(seen) == 5

        expected, _ = run("plain", [c.bos], 128)
        actual, _ = run("stream", [c.bos], 128, on_token=cancel)
        assert 5 <= len(actual) < 128 and seen == actual == expected[: len(actual)]
        print(f"cancel after=5 generated={len(actual)} extra_steps={len(actual) - 5}")

        # Agent timing excludes host setup and readback. A silent dynamic
        # control estimates the cost of the in-loop work at the same launch.
        for control in ("plain", "silent"):
            times = []
            for mode in (control, "stream", "stream", control):
                ids, seconds = run(mode, [c.bos], 128)
                assert ids == expected and seconds > 0
                times.append(seconds * 1e6 / 128)
            a, b = (times[0] + times[3]) / 2, (times[1] + times[2]) / 2
            print(f"tg128 {control}/stream ABBA us/token={times} delta={b - a:+.2f} us/token")
