"""Chat with LFM2, LFM3, Qwen3 or LFM2-MoE on the device. The tokenizer and the chat template
run on the host (``engine/model/text.py``); the prefill, the decode and the sampling run on
the device. Each token streams to the host as it is sampled. Use
`--chunk 16` for host chunks and the plain LFM2 Q4 decode kernel.

    python generate.py <bundle> <bundle on the device> <checkpoint dir> --prompt "What is the capital of France?"
    python generate.py <bundle> <bundle on the device> <checkpoint dir> --chat

Each `--prompt` (it repeats) is answered from a fresh conversation; `--chat`
holds one conversation from stdin, a turn a line. Add `--reuse-prefix` to
resume a compatible device context between turns. `--temperature` samples, with
`--seed` (greedy at 0, the default). A group-64 LFM2 Q4 bundle prefills with the
token-batch W8A8 kernel unless `--no-w8a8`. Qwen3 also defaults to W8A8 and
uses forced decode with ``--no-w8a8``. LFM2-MoE has no prefill kernel yet and
runs every prompt through forced decode.
LFM3's and Qwen3's chat templates have the reply think
first, in a <think> section; `--no-think` asks for the answer alone. The
checkpoint directory needs only the tokenizer's files.
"""

import argparse
import sys
import time
from contextlib import closing

from engine.runtime.decoder import Decoder
from engine.runtime.cli import add_placement_arguments, add_prefill_arguments, placement_options, prefill_options
from engine.model.text import Detokenizer, Text


def reply(decoder: Decoder, text: Text, prompt: list, args, *, reuse: bool = False) -> str:
    """The assistant's next message, printed as it comes, then the speeds."""
    shown, ids, timings = Detokenizer(text), [], []
    t0 = time.perf_counter()
    stream = decoder.stream(
        prompt, args.max_new, args.temperature, args.seed, chunk=args.chunk, timings=timings, reuse=reuse, stop_tokens=text.stop_tokens
    )
    with closing(stream):
        for part in stream:
            # Consume the final reply frame too, for exact timings and reuse.
            if part[-1] in text.stop_tokens:
                part = part[:-1]
            if part:
                ids += part
                print(shown.add(part), end="", flush=True)
    wall = time.perf_counter() - t0
    pre = sum(s for kernel, _, s in timings if kernel == "prefill")
    steps = sum(n for kernel, n, _ in timings if kernel == "decode")
    dec = sum(s for kernel, _, s in timings if kernel == "decode")
    print(
        f"\n[prompt {len(prompt)} tokens, prefill {pre * 1e3:.0f} ms; {len(ids)} tokens, "
        f"decode {steps} steps at {steps / dec:.1f} t/s; {wall:.2f} s in all]"
    )
    if args.show_ids:
        print("prompt IDs", prompt)
        print("reply IDs", ids)
    return text.decode(ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bundle")
    p.add_argument("device_bundle")
    p.add_argument("checkpoint", help="the directory of tokenizer.json and chat_template.jinja")
    p.add_argument("--prompt", action="append", help="a message to answer, from a fresh conversation (repeats)")
    p.add_argument("--chat", action="store_true", help="a conversation from stdin, a turn a line")
    p.add_argument("--reuse-prefix", action="store_true", help="reuse the device token prefix between interactive chat turns")
    p.add_argument("--system", help="a system message")
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--chunk", type=int, nargs="?", const=16, help="use host chunks of this size (16 if omitted)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-think", action="store_true", help="ask LFM3 or Qwen3 to omit thinking")
    p.add_argument("--show-ids", action="store_true", help="print the prompt and reply token IDs")
    add_placement_arguments(p)
    add_prefill_arguments(p)
    args = p.parse_args()
    if not args.prompt and not args.chat:
        p.error("provide --prompt or --chat")
    capacity = args.max_pos if args.max_pos is not None else 4096
    if args.max_new < 1 or args.max_new > capacity:
        p.error("--max-new must be positive and fit --max-pos")
    if args.chunk is not None and args.chunk < 1:
        p.error("--chunk must be positive")
    if not 0 <= args.seed < 1 << 24:
        p.error("--seed must be in [0, 16777216)")
    text = Text(args.checkpoint)
    messages = [{"role": "system", "content": args.system}] if args.system else []

    def prepare(turns):
        tokens = text.chat(turns, **({"enable_thinking": False} if args.no_think else {}))
        if not tokens or len(tokens) - 1 + args.max_new > capacity:
            p.error(
                f"--prompt needs at least one token and must fit --max-pos {capacity} with --max-new {args.max_new}, got {len(tokens)} tokens"
            )
        return tokens

    # Validate every fixed prompt before opening a session. Interactive turns
    # are only known after decoding their predecessors.
    prompts = [(prompt, prepare(messages + [{"role": "user", "content": prompt}])) for prompt in args.prompt or []]
    t0 = time.time()
    try:
        decoder = Decoder(args.bundle, args.device_bundle, stream_q4=args.chunk is None, **placement_options(args), **prefill_options(args))
    except ValueError as error:
        p.error(str(error))
    try:
        print(f"[session ready in {time.time() - t0:.0f} s]", file=sys.stderr)
        for prompt, tokens in prompts:
            print(f"> {prompt}")
            reply(decoder, text, tokens, args)
        if args.prompt:
            return
        for line in sys.stdin:
            if not line.strip():
                continue
            messages.append({"role": "user", "content": line.strip()})
            messages.append({"role": "assistant", "content": reply(decoder, text, prepare(messages), args, reuse=args.reuse_prefix)})
    finally:
        decoder.close()


if __name__ == "__main__":
    main()
