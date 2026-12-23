"""Perplexity of the bundle on the device: windows of WikiText-2 (1024 tokens
including BOS when present), each scored by the decode with every token forced
(``Decoder.score``), the windows that ``quantize.py --eval`` scores on the
host. Scoring builds no prefill kernel (`prefill_rows=None`), so neither
the W8A8 prefill nor its opt-out applies: the perplexity is the decode's. The
placement options apply as in generate.py, for Qwen3 and LFM2-MoE too.

    python ppl.py <bundle> <bundle on the device> <checkpoint dir> --text wikitext2_test.txt --windows 40

The checkpoint directory needs only the tokenizer's files.
"""

import argparse
import math
import time

from engine.weights import bundle
from engine.runtime.decoder import Decoder
from engine.runtime.cli import add_placement_arguments, placement_options
from engine.model.config import Config
from engine.model.windows import WINDOW, text_tokens, text_windows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bundle")
    p.add_argument("device_bundle")
    p.add_argument("checkpoint", help="the directory of tokenizer.json")
    p.add_argument("--text", required=True, help="the evaluation text, e.g. WikiText-2's test split")
    p.add_argument("--windows", type=int, default=40)
    add_placement_arguments(p, scoring=True)
    args = p.parse_args()
    if args.overlap:
        p.error("--overlap requires W8A8 prefill. Perplexity always uses forced decode")
    if args.windows < 1:
        p.error("--windows must be positive")
    if args.max_pos is not None and args.max_pos < WINDOW:
        p.error("--max-pos must be at least 1024 for a perplexity window")
    # The windows quantize.py --eval scores on the host. Check them before
    # constructing a Decoder: a BOS takes one position of each window.
    bos = Config.from_dict(bundle.read_header(args.bundle)["config"]).bos
    try:
        windows = text_windows(args.checkpoint, args.text, bos, args.windows)
    except ValueError:
        p.error(f"--text needs at least {text_tokens(bos)} tokens for a perplexity window")
    try:
        decoder = Decoder(args.bundle, args.device_bundle, prefill_rows=None, **placement_options(args))
    except ValueError as error:
        p.error(str(error))
    nll, count = 0.0, 0
    t0 = time.time()
    try:
        for i, tokens in enumerate(windows):
            scores = decoder.score(tokens.tolist())
            nll -= sum(scores)
            count += len(scores)
            print(f"window {i + 1}: ppl {math.exp(nll / count):.4f} ({time.time() - t0:.0f} s)", flush=True)
    finally:
        decoder.close()
    print(f"WikiText-2 ppl on the device: {math.exp(nll / count):.4f} over {count} tokens")


if __name__ == "__main__":
    main()
