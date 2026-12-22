"""Command-line defaults, validation and reporting for the LLM examples."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from llm_test_utils import tiny_bundle as tiny_bundle  # noqa: E402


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


def test_ppl_still_scores_with_the_decode(monkeypatch, tmp_path):
    import ppl

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("text")
    kwargs = _decoder_kwargs(monkeypatch, ppl, ["ppl.py", "host", "device", "checkpoint", "--text", str(corpus)])
    # Perplexity is the decode's, every token forced: no prefill, so no W8A8.
    assert kwargs == {"prefill_rows": None}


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

    decoder = SimpleNamespace(w8a8=w8a8, fp16=fp16, prefill_rows=rows, prefill_workers=workers)
    assert bench.prefill_name(decoder).startswith(expected)
