"""Command-line defaults, validation and reporting for the LLM examples."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from llm_test_utils import tiny_bundle as tiny_bundle, word_tokenizer  # noqa: E402


@pytest.mark.parametrize("opt_in", [False, True])
def test_interactive_chat_prefix_reuse_is_opt_in(monkeypatch, opt_in):
    from io import StringIO
    from types import SimpleNamespace

    import generate

    calls = []
    monkeypatch.setattr(generate, "Decoder", lambda *_, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(generate, "Text", lambda *_: SimpleNamespace(chat=lambda messages: [1]))
    monkeypatch.setattr(generate, "reply", lambda *_, reuse=False: calls.append(reuse) or "answer")
    monkeypatch.setattr(sys, "stdin", StringIO("one\ntwo\n"))
    monkeypatch.setattr(sys, "argv", ["generate.py", "host", "device", "checkpoint", "--chat"] + (["--reuse-prefix"] if opt_in else []))
    generate.main()
    assert calls == [opt_in, opt_in]


def test_bench_lfm_forced_prompt_needs_output_slot(tiny_bundle, monkeypatch, capsys):
    import bench

    monkeypatch.setattr(bench, "Decoder", lambda *a, **kw: pytest.fail("opened decoder"))
    monkeypatch.setattr(sys, "argv", ["bench", tiny_bundle[-1], "device", "--pp", "4096", "--prefill-rows", "none"])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and "--pp with --prefill-rows none needs one extra token" in capsys.readouterr().err


class _StopAtDecoder(Exception):
    pass


def _decoder_kwargs(monkeypatch, module, argv):
    seen = {}

    def decoder(*args, **kwargs):
        seen.update(kwargs)
        raise _StopAtDecoder

    monkeypatch.setattr(module, "Decoder", decoder)
    if hasattr(module, "Text"):
        monkeypatch.setattr(
            module,
            "Text",
            lambda *_: SimpleNamespace(
                chat=lambda messages: [1],
                encode=lambda text: [1] * 1024,
                tokenizer=SimpleNamespace(token_to_id=lambda token: 1),
                bos_token="<s>",
            ),
        )
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(_StopAtDecoder):
        module.main()
    return seen


@pytest.mark.parametrize(
    "flags,w8a8,workers",
    [([], None, None), (["--no-w8a8"], False, None), (["--w8a8"], True, None), (["--workers", "4"], None, 4)],
)
@pytest.mark.parametrize("script", ["bench", "generate"])
def test_cli_prefills_w8a8_by_default_on_the_device_workers(monkeypatch, script, flags, w8a8, workers):
    import importlib

    module = importlib.import_module(script)
    argv = [f"{script}.py", "host", "device"] + (["checkpoint", "--prompt", "hi"] if script == "generate" else [])
    kwargs = _decoder_kwargs(monkeypatch, module, argv + flags)
    assert kwargs["w8a8"] is w8a8 and kwargs["prefill_workers"] == workers


@pytest.mark.parametrize("script", ["bench", "generate"])
def test_cli_w8a8_flags_exclude_each_other(monkeypatch, script, capsys):
    import importlib

    module = importlib.import_module(script)
    argv = [f"{script}.py", "host", "device"] + (["checkpoint", "--prompt", "hi"] if script == "generate" else [])
    monkeypatch.setattr(sys, "argv", argv + ["--w8a8", "--no-w8a8"])
    with pytest.raises(SystemExit):
        module.main()
    assert "not allowed with argument" in capsys.readouterr().err


def _ppl_argv(directory, bundle_path, words):
    """ppl.py's arguments for a text of `words` tokens."""
    word_tokenizer(directory, 8)
    corpus = directory / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 8}" for i in range(words)))
    return ["ppl.py", bundle_path, "device", str(directory), "--text", str(corpus)]


def test_ppl_still_scores_with_the_decode(monkeypatch, tmp_path, capsys, tiny_bundle):
    import ppl
    from engine.model.windows import text_windows

    # The tiny LFM2 has a BOS, so 2046 text tokens fill two windows.
    argv = _ppl_argv(tmp_path, tiny_bundle[-1], 2046)
    scored, options = [], {}

    def decoder(*args, **kwargs):
        options.update(kwargs)
        return SimpleNamespace(score=lambda tokens: scored.append(tokens) or [0.0] * (len(tokens) - 1), close=lambda: None)

    monkeypatch.setattr(ppl, "Decoder", decoder)
    monkeypatch.setattr(sys, "argv", argv)
    ppl.main()
    # Perplexity is the decode's, every token forced: no prefill, so no W8A8.
    assert options == {"prefill_rows": None}
    # The windows that quantize.py --eval scores on the host.
    assert scored == [x.tolist() for x in text_windows(tmp_path, argv[-1], 1, 40)] and len(scored) == 2
    assert "ppl on the device: 1.0000 over 2046 tokens" in capsys.readouterr().out


def test_ppl_checks_the_text_before_the_decoder(monkeypatch, tmp_path, capsys, tiny_bundle):
    import ppl

    monkeypatch.setattr(ppl, "Decoder", lambda *a, **kw: pytest.fail("opened decoder"))
    monkeypatch.setattr(sys, "argv", _ppl_argv(tmp_path, tiny_bundle[-1], 1022))
    with pytest.raises(SystemExit):
        ppl.main()
    assert "--text needs at least 1023 tokens for a perplexity window" in capsys.readouterr().err


@pytest.mark.parametrize(
    "w8a8,fp16,rows,workers,expected",
    [
        (True, False, 512, 6, "W8A8, 6 workers"),
        (False, False, 128, None, "4-bit"),
        (False, True, 256, None, "fp16"),
        (False, False, None, None, "none"),
    ],
)
def test_bench_reports_the_prefill_it_runs(w8a8, fp16, rows, workers, expected):
    import bench

    decoder = SimpleNamespace(w8a8=w8a8, fp16=fp16, moe=False, prefill_rows=rows, prefill_workers=workers)
    assert bench.prefill_name(decoder).startswith(expected)


@pytest.mark.parametrize("end,expected", [("<eos>", (0,)), ("<turn>", (0, 1))])
def test_template_stop_ids(tmp_path, end, expected):
    import json

    from tokenizers import Tokenizer, models
    from engine.model.text import Text

    tokenizer = Tokenizer(models.WordLevel({"<eos>": 0, "<turn>": 1}))
    tokenizer.add_special_tokens(["<eos>", "<turn>"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": {"content": "<eos>"}}))
    (tmp_path / "chat_template.jinja").write_text("{{ messages[-1].content }}" + end + "\n")
    assert Text(tmp_path).stop_tokens == expected


@pytest.mark.parametrize("chunk", [None, 16])
def test_reply_stops_and_drains(monkeypatch, capsys, chunk):
    import generate

    completed = []

    def stream(*args, stop_tokens, timings, **options):
        assert options["chunk"] == chunk and stop_tokens == (5, 8)
        if chunk:
            yield [1, 8]
        else:
            yield [1]
            assert capsys.readouterr().out.endswith("a")
            yield [8]
        completed.append(True)
        timings.append(("decode", chunk or 2, 0.25))

    text = SimpleNamespace(chat=lambda messages: [4], decode=lambda ids: "".join("a" if t == 1 else "!" for t in ids), stop_tokens=(5, 8))
    monkeypatch.setattr(generate, "Decoder", lambda *_, **kw: SimpleNamespace(stream=stream, close=lambda: None))
    monkeypatch.setattr(generate, "Text", lambda *_: text)
    args = ["generate", "host", "device", "ckpt", "--show-ids", "--prompt", "hi"]
    monkeypatch.setattr(sys, "argv", args + (["--chunk", str(chunk)] if chunk else []))
    generate.main()
    output = capsys.readouterr().out
    assert completed and "reply IDs [1]" in output and f"decode {chunk or 2} steps" in output and "!" not in output


def test_bench_stream_decode_preserves_untimed_depth(monkeypatch, capsys):
    from unittest.mock import Mock

    import bench

    decoder = Mock(qwen3=False, moe=False, fp16=True, prefill_rows=256, w8a8=False, stages=[], profile_decode=False)
    decoder.c.bos, decoder.c.vocab = 1, 2048
    decoder._stream_decode.return_value = iter([[3], [4]])
    decoder.last_run_seconds.return_value = 0.25
    monkeypatch.setattr(bench, "Decoder", lambda *_, **kw: decoder)
    args = ["bench", "host", "device", "--pp", "0", "--depth", "9", "--tg", "2", "--runs", "1", "--stream-decode"]
    monkeypatch.setattr(sys, "argv", args)
    bench.main()
    assert len(decoder.prefill.call_args.args[0]) == 9
    decoder._stream_decode.assert_called_once_with([1], 9, 2, 0.0, 0, ())
    decoder.run.assert_not_called()
    assert "tg2 @ d9 | 250.0 | 8.0" in capsys.readouterr().out


def test_bench_requires_tg_for_stream_decode(monkeypatch, capsys):
    import bench

    monkeypatch.setattr(bench, "Decoder", lambda *a, **kw: pytest.fail("opened decoder"))
    monkeypatch.setattr(sys, "argv", ["bench", "host", "device", "--stream-decode", "--tg", "0"])
    with pytest.raises(SystemExit):
        bench.main()
    assert "--stream-decode requires a nonzero --tg" in capsys.readouterr().err
