"""Quantize a checkpoint with round to nearest (RTN) or GPTQ.

    python quantize.py --model Qwen3-8B-dir --rtn --out qwen3.bundle
    python quantize.py --model Qwen3-8B-dir --calib train.txt --samples 32 --out qwen3-gptq.bundle
    python quantize.py --model LiquidAI-LFM2-1.2B-dir --out lfm2.bundle
    python quantize.py --model LiquidAI-LFM2-8B-A1B-dir --rtn --out lfm2-8b-a1b.bundle
    python quantize.py --model ... --eval lfm2.bundle --text wikitext2_test.txt

RTN reads one layer at a time, with symmetric 4-bit codes and one fp16
scale per 64 columns. Qwen3's embedding and head each have 8-bit rows.
For an untied head the panel has zero rows up to the next multiple of 512.
The reference scores just the vocabulary in the config.

LFM2-MoE packs with RTN only, one expert at a time
([docs/lfm2_moe.md](docs/lfm2_moe.md)).

Qwen3 GPTQ calibrates the projections layer by layer, keeping the same
8-bit RTN embedding and head. Use a disk-backed TMPDIR for the packed
projection codes (about 3.7 GB of scratch space for Qwen3-8B).

LFM2 also supports GPTQ, layer by layer. Its tied embedding / LM head is 8-bit, one
scale per row: 4 bits there cost about 1.4 % perplexity, 8 bits 69 MB per
token more. WikiText-2 perplexity (40 windows of 1024 tokens; bf16 16.29):

| projections | head | ppl |
|---|---|---:|
| 4-bit, groups of 64, GPTQ | 8-bit | 16.68 |
| 4-bit, groups of 128, GPTQ | 8-bit | 16.82 |
| 4-bit, groups of 64, round to nearest | 8-bit | 17.14 |

`--eval` runs the bundle through the reference model with the device's
arithmetic: its dequantized weights, and each projection's input rounded to
int16 with one scale per row, as the decode kernels do. Use --prefill for
the FP16 prefill reference or --w8a8 for token-batch integer prefill
(LFM2-MoE: its W8A8 prefill, each window a 1024-row batch).
"""

from __future__ import annotations

import argparse
import os

import torch

from engine.model.config import Config
from engine.model.reference import LazyWeights
from engine.model.windows import text_windows
from engine.weights import bundle
from engine.weights.evaluate import BundleModel, StreamedBundleModel, StreamedW8A8Model, perplexity
from engine.weights.gptq import _Q4Store, calibrate
from engine.weights.q4 import build_tensors
from engine.weights.q4_layout import GROUP


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="the checkpoint directory (safetensors + config.json)")
    p.add_argument("--out", help="write the bundle here")
    p.add_argument("--rtn", action="store_true", help="round to nearest, 4-bit groups of 64 and 8-bit embedding and head")
    p.add_argument("--calib", help="calibration text (default: WikiText-2 train)")
    p.add_argument("--samples", type=int, default=64, help="calibration windows of 1024 tokens")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group", type=int, default=GROUP)
    p.add_argument("--head-bits", type=int, default=8)
    p.add_argument("--eval", help="measure the perplexity of this bundle")
    p.add_argument("--text", help="evaluation text (default: WikiText-2 test)")
    p.add_argument("--windows", type=int, default=40)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--prefill", action="store_true", help="evaluate fp16 prefill projection arithmetic")
    p.add_argument("--w8a8", action="store_true", help="evaluate the token-batch int16-output prefill")
    p.add_argument("--arch", choices=("v73", "v75", "v79"), default="v79", help="backend half math for --w8a8")
    args = p.parse_args()
    if (args.prefill or args.w8a8) and not args.eval:
        p.error("--prefill and --w8a8 require --eval")

    if args.rtn and (args.bits, args.group, args.head_bits) != (4, GROUP, 8):
        p.error("--rtn uses --bits 4 --group 64 --head-bits 8")
    if args.out:
        c = Config.from_hf(args.model)
        q = None
        if not args.rtn:
            if c.model_type not in ("lfm2", "qwen3"):
                p.error("GPTQ is for LFM2 and Qwen3. Use --rtn for this checkpoint.")
            q = calibrate(args.model, args.calib or _wikitext("train"), args.samples, args.bits, args.group, args.head_bits, args.device)
        try:
            tensors, quant = build_tensors(c, LazyWeights(args.model), q)
            bundle.write(args.out, c.to_dict(), tensors, quant)
        finally:
            if isinstance(q, _Q4Store):
                q.close()
        print(f"wrote {args.out}: {os.path.getsize(args.out) / 1e6:.0f} MB")
    if args.eval:
        config = Config.from_dict(bundle.read_header(args.eval)["config"])
        windows = text_windows(args.model, args.text or _wikitext("test"), config.bos, args.windows)
        if args.prefill or args.w8a8:
            if config.model_type in ("qwen3", "lfm2_moe"):
                if args.prefill:
                    p.error("Qwen3 and LFM2-MoE support --w8a8 or streamed decode evaluation")
                model = StreamedW8A8Model(args.eval, arch=args.arch)
            else:
                model = BundleModel(args.eval, prefill_int8=frozenset(), token_batch=args.w8a8, arch=args.arch)
        else:
            model = StreamedBundleModel(args.eval)
        print(f"{args.eval}: WikiText-2 ppl {perplexity(model, windows):.4f}")


def _wikitext(split: str) -> str:
    from datasets import load_dataset

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"wikitext2_{split}.txt")
    if not os.path.exists(path):
        rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
        open(path, "w").write("\n\n".join(rows if split == "test" else rows[:20000]))
    return path


if __name__ == "__main__":
    main()
