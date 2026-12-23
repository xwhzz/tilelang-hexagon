# LFM2-8B-A1B (LFM2-MoE) on the host

[LLM examples](../README.md) · [LFM2-1.2B](lfm2.md)

The host reference runs `LiquidAI/LFM2-8B-A1B`, LFM2 with a sparse mixture
of experts (MoE) in its FFNs. It has no bundle format or device kernels
yet: `quantize.py` and `convert.py` reject the checkpoint, and so does the
DSP runtime.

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
