"""Convert an LFM checkpoint to an FP16 bundle."""

import argparse
import os

from engine.model.config import Config
from engine.model.reference import load_hf_weights
from engine.weights import bundle
from engine.weights.fp16 import build_tensors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="the checkpoint directory (safetensors + config.json)")
    p.add_argument("--out", required=True, help="write the bundle here")
    args = p.parse_args()
    c = Config.from_hf(args.model)
    c.require_device_model(fp16=True)
    w = load_hf_weights(args.model, dtype=None)
    head = w.get("lm_head.weight")
    assert head is None or head is w["model.embed_tokens.weight"], "the LM head is the embedding"
    changed = total = 0
    worst = 0.0
    for t in (t for name, t in w.items() if name != "lm_head.weight"):
        d = (t.half().float() - t.float()).abs()
        changed += int((d > 0).sum())
        total += t.numel()
        worst = max(worst, float(d.max()))
    print(f"fp16 moves {changed} of {total} weights ({100 * changed / total:.3f} %), by at most {worst:.3g}")
    bundle.write(args.out, c.to_dict(), build_tensors(c, w), {})
    print(f"wrote {args.out}: {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
