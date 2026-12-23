# LFM2-8B-A1B (LFM2-MoE) on the host

[LLM examples](../README.md) · [LFM2-1.2B](lfm2.md)

The host reference runs `LiquidAI/LFM2-8B-A1B`, LFM2 with a sparse mixture
of experts (MoE) in its FFNs. `quantize.py --rtn` packs it into a Q4
bundle, and `quantize.py --eval` scores the bundle on the host with the
decode kernels' arithmetic. Its staged Q4 decode kernel is
[below](#decode-kernel); the DSP runtime does not run it yet, and
`convert.py` rejects the model.

## Model

LFM2-8B-A1B has 24 layers: 18 short convs of 3 taps and 6 full-attention
layers (2, 6, 10, 14, 18 and 21), with 32 query heads of 64 that share 8 KV
heads. The embedding and the head are tied. Layers 0 and 1 have a dense
SwiGLU FFN of 7168 hidden units. Each of layers 2 to 23 has 32 SwiGLU
experts of 1792 hidden units, and each token uses 4 of them:

- the router scores each expert with a sigmoid of a linear map of the FFN input;
- it selects the 4 experts with the highest scores plus a learned per-expert
  bias, which affects only the selection;
- it weights each selected expert's output by its score, divided by the sum
  of the 4 scores plus 1e-6.

[`engine/model/config.py`](../engine/model/config.py) reads
`model_type: lfm2_moe` into a `Config` whose `moe` field holds these
settings (`Config.is_moe`, `Config.moe_layers`). It rejects variants that
the reference would misread: shared experts, a scoring function other than
the sigmoid, grouped routing, convolution biases and RoPE scaling.

## Reference

[`engine/model/reference.py`](../engine/model/reference.py) computes in
fp32 from the bf16 checkpoint.

- Each expert runs once, on all the tokens that selected it, and the
  experts add their weighted outputs in expert order, as in transformers.
- Ties go to the lower expert index, as the device's top-k will.
  `torch.topk`, which transformers uses, leaves the order of ties unspecified.
- transformers computes the router's scores in bf16, the reference in fp32,
  so a few close routes differ.

With `LazyWeights`, the reference holds one layer at a time in fp32. The
experts are the exception: they are read from the memory-mapped checkpoint
when a token selects them, so a decode step reads 4 experts per layer.

    import torch
    from engine.model.config import Config
    from engine.model.reference import LazyWeights, Model
    from engine.model.text import Text

    MODEL = "/path/to/LFM2-8B-A1B"
    model, text = Model(Config.from_hf(MODEL), LazyWeights(MODEL)), Text(MODEL)
    ids = text.chat([{"role": "user", "content": "What is 17 times 23?"}])
    print(text.decode(model.generate(torch.tensor(ids), 64)))

`perplexity` in [`engine/weights/evaluate.py`](../engine/weights/evaluate.py)
scores the WikiText-2 windows of `quantize.py --eval` with this model, one
layer at a time. Over 16 windows of 1024 tokens (BOS and 1023 tokens of the
text), the reference scores **15.5202** on the bf16 checkpoint. On the same
windows, with the same tokenizer, it scores 15.2902 on LFM2-1.2B's bf16
checkpoint. These windows score every position. `llama-perplexity -c 1024`
scores only the second half of each window, where the context is at least
512 tokens. Scored that way, over its 16 chunks, LFM2-8B-A1B leads:
12.7029 against 13.0000.

On an 8-core laptop CPU with three threads and a 2 GB memory limit, the 16
windows took 18 minutes at 1.1 GB peak RSS. A decode step took about 12 s,
spent mostly mapping and widening the 3.1 GB of bf16 weights it reads, so
the host reference is for checking, not for chat.

## Q4 bundle

Pack with round to nearest (GPTQ does not support MoE yet), one expert at a
time:

    python quantize.py --model "$MODEL" --rtn --out lfm2-8b-a1b-rtn.bundle

The bundle has LFM2's tensors, with `ffn.w13` and `ffn.w2` for the two dense
layers only, and adds the experts, stacked on a flattened (MoE layer,
expert) axis: entry `l * 32 + e` is expert `e` of MoE layer `l`.

| tensor | shape | contents |
|---|---|---|
| `moe.w13` | [704, 1, 3584, 2048] | 4-bit panel: an expert's w1 rows, then its w3 rows |
| `moe.w2` | [704, 2, 2048, 896] | 4-bit panel: an expert's w2 in two K-slices of 896 columns |
| `moe.router` | [22, 32, 2048] | fp32, the bf16 router weights exactly |
| `moe.bias` | [22, 32] | fp32 expert bias, as stored |
| `ffn.w2` | [2, 8, 2048, 896] | the dense layers' w2 in the experts' K-slice width |

Each 4-bit tensor has fp16 scales per 64 columns, blocked by 128 rows, in
`<name>.scale`. The header's config holds `model_type: lfm2_moe` and the
`moe` settings.

`quantize.py --eval` (`StreamedBundleModel` in
[`engine/weights/evaluate.py`](../engine/weights/evaluate.py)) follows the
decode kernel:

- the router logits are fp32 sums from the normed vector, in the decode
  kernel's order (`engine/weights/moe.py`, which the simulator tests check
  against the kernel);
- the sigmoid is computed in fp64 and rounded to fp32. The kernel's, the
  accurate HVX sigmoid, is within 9e-7 of it, so the two route alike except
  where two experts' scores lie within about 2e-6;
- each selected expert rounds its input and hidden vectors to int16 and
  multiplies w2 one K-slice at a time;
- the weighted expert outputs are summed best first and then added to the
  residual.

The RTN bundle is 4.63 GB. Packing took 2.5–4.5 minutes at 0.65 GB peak
RSS, and scoring a window with the decode arithmetic takes about 75 s on
the host. Weight groups that are all zero get the smallest normal fp16
scale, 2^-14: 41,280 in `moe.w13` and 117,984 in `conv.in_proj`, from dead
conv channels. Every quant entry therefore records `normal_scales: true`.

WikiText-2 perplexity over 40 windows of 1024 tokens:

| | ppl |
|---|---:|
| bf16 checkpoint, host reference | 17.6940 |
| RTN Q4 bundle, decode arithmetic (`quantize.py --eval`) | 16.6987 |

The bundle scores below the checkpoint because LFM2-8B-A1B is overconfident
on this text, not because rounding helps.
- Its bf16 logits do best divided by 1.2, with 10 % lower perplexity over
  the first 4 windows. LFM2-1.2B's do best as they are.
- Rounding noise softens the predictions. It costs 0.11 nats a token where
  the checkpoint is right (NLL below 2), and saves 0.36 to 1.0 where it is
  confidently wrong (NLL above 5).

Compare quantizations of this model with each other, window by window,
rather than with bf16.

## Decode kernel

[`engine/kernels/lfm/decode_moe_q4.py`](../engine/kernels/lfm/decode_moe_q4.py)
runs one token through a stage, a contiguous range of the layers, a call.
The bundle is larger than one DSP process maps, so a placement cuts the
model into stages, as Qwen3's decode is cut:

- the first stage reads the step's token by DMA and embeds it; the last runs
  the tied int8 head, 64 rows at a time, and writes the next token, or the
  log-probability of the forced one;
- the fp32 residual goes from each stage to the next by DMA, in `xs`, and
  each stage keeps its own KV cache and conv state;
- `stage_shapes` gives the shape and dtype of each of a stage's arguments:
  its slices of the bundle's stacks (`stage_ranges`; entries `l * 32` to
  `l * 32 + 31` of `moe.w13` and `moe.w2` for MoE layer `l`), and 128-byte
  placeholders for what the stage never reads.

The layers are unrolled, and four workers share each one as in LFM2's
decode. In a MoE layer every worker routes the token with the accurate HVX
sigmoid ([`common/moe.py`](../engine/kernels/common/moe.py)) and runs the
expert of one of the 4 selection slots. The experts stream in rings of their
own, while the next layer's first blocks are already in flight. A MoE layer
meets three times: after the operator, after `out_proj` and after the
experts. Each worker then adds the 4 weighted outputs to its own copy of the
whole residual, so `x` in DDR is written again only after the next
operator's meeting.

At the phone's first placement, cut at layer 13, with 4096 positions:

| stage | worker arena | VTCM, 4 workers and the router | DMA queue | lowering |
|---|---:|---:|---:|---:|
| layers 0–12 | 1,106,048 B | 4.47 MiB | 12 groups | 49 s |
| layers 13–23 | 1,458,688 B | 5.81 MiB | 12 groups | 53 s |

In hexagon-sim, on a small model with every kind of layer
(`tiny_lfm2_moe_decode`), in one, two or three stages, the kernels take the
reference's routes and greedy tokens, with logits within 2.1e-4 of
`BundleModel`'s.
