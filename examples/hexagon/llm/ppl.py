"""Perplexity of the bundle on the device: windows of WikiText-2 (1024 tokens
including BOS when present), each scored by the decode with every token forced
(``Decoder.score``), the windows that ``quantize.py --eval`` scores on the
host. Scoring builds no prefill kernel (`prefill_rows=None`), so neither
the W8A8 prefill nor its opt-out applies: the perplexity is the decode's.

    python ppl.py <bundle> <bundle on the device> <checkpoint dir> --text wikitext2_test.txt --windows 40

The checkpoint directory needs only the tokenizer's files.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode import Decoder, add_placement_arguments, placement_options  # noqa: E402
from text import Text  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bundle")
    p.add_argument("device_bundle")
    p.add_argument("checkpoint", help="the directory of tokenizer.json")
    p.add_argument("--text", required=True, help="the evaluation text, e.g. WikiText-2's test split")
    p.add_argument("--windows", type=int, default=40)
    add_placement_arguments(p)
    args = p.parse_args()
    text = Text(args.checkpoint)
    ids = text.encode(Path(args.text).read_text())
    decoder = Decoder(args.bundle, args.device_bundle, prefill_rows=None, **placement_options(args))
    prefix = [] if decoder.c.bos is None else [decoder.c.bos]
    step, nll, count = 1024 - len(prefix), 0.0, 0
    t0 = time.time()
    try:
        windows = min(args.windows, len(ids) // step)
        if windows < 1:
            raise ValueError(f"perplexity needs at least one window of {step} text tokens")
        for i in range(windows):
            scores = decoder.score(prefix + ids[i * step : (i + 1) * step])
            nll -= sum(scores)
            count += len(scores)
            print(f"window {i + 1}: ppl {math.exp(nll / count):.4f} ({time.time() - t0:.0f} s)", flush=True)
    finally:
        decoder.close()
    print(f"WikiText-2 ppl on the device: {math.exp(nll / count):.4f} over {count} tokens")


if __name__ == "__main__":
    main()
