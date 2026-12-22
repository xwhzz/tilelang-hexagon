"""The host's side of the text: the checkpoint's tokenizer and chat template.

It needs `tokenizers` and `jinja2`, not transformers: the template renders as
``apply_chat_template`` renders it, and the ids match transformers' tokenizer.
"""

import json
from functools import cached_property
from pathlib import Path

import jinja2
import jinja2.ext
from tokenizers import Tokenizer


class Generation(jinja2.ext.Extension):
    """transformers' ``{% generation %}`` block (LFM3's template has one): it
    marks the assistant's text for training masks and renders its body as is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


class Text:
    """The tokenizer and the chat template of a checkpoint directory
    (separate files or entries in tokenizer_config.json)."""

    def __init__(self, checkpoint: str):
        path = Path(checkpoint)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        template = path / "chat_template.jinja"
        special_map = path / "special_tokens_map.json"
        config = {}
        if not template.exists() or not special_map.exists():
            config = json.loads((path / "tokenizer_config.json").read_text())
        special = json.loads(special_map.read_text()) if special_map.exists() else config

        def token(name):  # LFM2 spells it {"content": ...}, LFM3 a string
            t = special.get(name)
            return t["content"] if isinstance(t, dict) else t

        self.bos_token = token("bos_token")
        eos_token = token("eos_token")
        self.eos = self.tokenizer.token_to_id(eos_token)

        def raise_exception(message):
            raise jinja2.TemplateError(message)

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation])
        env.globals["raise_exception"] = raise_exception
        env.globals["eos_token"] = eos_token
        env.filters["tojson"] = lambda value, **kw: json.dumps(value, ensure_ascii=False, **kw)
        self.template = env.from_string(template.read_text() if template.exists() else config["chat_template"])

    @cached_property
    def stop_tokens(self) -> tuple[int, ...]:
        """EOS and the single special token closing a completed assistant turn."""
        marker = "AssistantReply"
        messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": marker}]
        rendered = self.template.render(messages=messages, add_generation_prompt=False, bos_token=self.bos_token)
        _, found, suffix = rendered.rpartition(marker)
        # Only a special marker immediately after the assistant's text is
        # a stop ID. Never treat ordinary punctuation or a newline as EOS.
        if found:
            suffix = suffix.lstrip()
            for end, token in self.tokenizer.get_added_tokens_decoder().items():
                if token.special and suffix.startswith(token.content):
                    if end != self.eos:
                        return self.eos, end
                    break
        return (self.eos,)

    def encode(self, text: str) -> list:
        """The ids of `text`, no special tokens added (those it spells stay)."""
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def chat(self, messages: list, **options) -> list:
        """The ids of a conversation ({"role", "content"} messages) and the
        start of the assistant's turn; `options` are the template's own
        (LFM3's enable_thinking, say)."""
        return self.encode(self.template.render(messages=messages, add_generation_prompt=True, bos_token=self.bos_token, **options))

    def decode(self, ids: list) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)


class Detokenizer:
    """Text as its ids arrive: each call returns what the new ids add. A
    character whose bytes are split between ids waits for the rest."""

    def __init__(self, text: Text):
        self.text, self.ids, self.shown = text, [], 0

    def add(self, ids: list) -> str:
        self.ids += ids
        s = self.text.decode(self.ids)
        end = len(s) - 1 if s.endswith("�") else len(s)
        new, self.shown = s[self.shown : end], max(self.shown, end)
        return new
