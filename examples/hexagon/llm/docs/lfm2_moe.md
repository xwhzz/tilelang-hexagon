# LFM2-8B-A1B (LFM2-MoE) on Hexagon

[LLM examples](../README.md) · [LFM2-1.2B](lfm2.md) · [Placements](placements.md) · [Phone commands](#phone-commands-android-v79) · [Board commands](#board-commands-sa8650-linux-v73) · [Prefill kernel](#prefill-kernel)

The host reference runs `LiquidAI/LFM2-8B-A1B`, LFM2 with a sparse mixture
of experts (MoE) in its FFNs. `quantize.py --rtn` packs it into a Q4
bundle, and `quantize.py --eval` scores the bundle on the host with the
decode kernels' arithmetic. On the device, `generate.py`, `bench.py` and
`ppl.py` run the bundle through its [staged Q4 decode](#decode-kernel), on
two processes of the phone's cDSP, on both cDSPs of the SA8650 board, or
on one process with streamed weights ([placements](#placements)). Prompts
run through its [W8A8 prefill](#prefill-kernel), a batch of rows a
pipeline step through the same stages. `convert.py` rejects the model: its
device kernels need the Q4 bundle.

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
  kernel's order (`engine/weights/moe.py`). The kernel's HVX dot products
  keep each lane's sum in qf32 and round it once: in hexagon-sim they give
  the same bits on v79, and lie within 5e-8 of the logit's sum of absolute
  products on v73;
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

## Placements

The bundle is larger than the 3960 MiB a DSP process maps, so every
placement cuts the layers into [stages](#decode-kernel) that run in strict
order for each token. A stage's experts are 32 a layer, all mapped: the
routes only choose which of them a worker reads.

| Placement | Options | Stages at 4096 positions | Mapped per process |
|---|---|---|---|
| Layer split, one cDSP | `--processes auto` (the default) or `--processes 2` | layers 0–12 and 13–23, a process each | 2.30 and 2.23 GiB |
| Layer split, both SA8650 cDSPs | `--domains 3,4` | the same, one on each cDSP | 2.30 and 2.23 GiB |
| Tensor parallel, both SA8650 cDSPs | `--tensor-parallel` | all 24 layers, half of each on either cDSP | 2.24 and 2.21 GiB |
| Streamed weights, one process | `--streamed` | three stages of eight layers | 3.32 GiB at most, 2.91 GiB of it streamed |

- **Layer split.** `--processes auto` takes the fewest processes that fit,
  two, and cuts where the larger process maps the least. The first process
  holds the embedding, the last the head, and each its layers' weights,
  KV cache and conv state. A larger `--processes` count or a `--domains`
  list with repeated IDs splits further.
- **Both cDSPs.** `--domains 3,4` runs the same two stages, the first on
  cDSP0 and the second on cDSP1, in strict turns.
- **Streamed weights.** One process maps only the current and the next
  stage's weights. The planner takes the fewest stages, from three, of equal
  layer counts whose largest pair of consecutive stages fits beside the
  resident KV, embedding, head and scratch: three of eight layers up to
  16K positions on the phone and four of six at 32K. KV always stays
  resident; `--streamed-kv` is Qwen3's. On the board, prefer `--domains
  3,4`: [releasing streamed mappings](placements.md#mapping-budgets) is slow
  there.
- **Tensor parallel.** `--tensor-parallel` runs every layer on both cDSPs
  at once, in the [decode](#tensor-parallel-decode) and the
  [prefill](#tensor-parallel-prefill).
- `--overlap` does not run LFM2-MoE yet.

The planner checks each placement's mappings, the [per-target
budgets](placements.md#mapping-budgets) and the 2 GiB limit of a buffer
before it opens a Session. A stage's experts' w1 and w3 map as a buffer of
their own, 1.37 GB for 11 MoE layers, and the rest of its weights as
another. The [prefill](#prefill-kernel) adds 64 and 54 MiB to the two
processes at 1024 rows: the batch's residual and each process's scratch,
which its stages share. With tensor parallelism it adds 58 MiB to each
process, two thirds of it the ranks' exchanges. `--max-pos` sets the context
and the token capacity, 4096 by default and a multiple of 128 (of 64 with
`--prefill-rows none`). The fp32 KV cache takes 24 KiB a position for the 6
attention layers, half of it in each process of the layer split.
These planner limits use the RTN bundle, with token slots equal to the
context. Each row gives the last context that fits and the next one the
planner rejects, with the prefill and with prompts through forced decode
(`--prefill-rows none`):

| Target and placement | Last fit | First rejection | Last fit, forced decode | First rejection, forced decode |
|---|---:|---:|---:|---:|
| Phone, layer split, two processes | 138240 | 138368 | 143616 | 143680 |
| Phone, streamed weights (24 stages at the limit) | 137216 | 137344 | 139904 | 139968 |
| Board, layer split on `--domains 3,4` or `3,3` | 106752 | 106880 | 112192 | 112256 |
| Board, streamed weights (24 stages at the limit) | 121344 | 121472 | 124096 | 124160 |
| Board, tensor parallel, one process pair | 106880 | 107008 | 111808 | 111872 |

So the phone's layer split covers the model's 128K context, and so do two
tensor-parallel process pairs on the board. Streamed
weights take more stages as the resident KV grows: three at 4096 positions,
four at 32K on the phone, and 24, a layer each, at the limit.

Each stage is a kernel of its own, since a stage unrolls its layers;
stages of the same layer kinds in the same order share one. The first run
of a placement lowers and builds its kernels: for the 8B, about a minute to
lower and two to four minutes to build each. Later runs reuse them. One
tensor-parallel pair's decode kernel holds all 24 layers: about two and a
half minutes to lower and six to build. Its prefill kernel, whose layers run
in a loop, takes half a minute and one minute.

## Phone commands (Android, v79)

Copy the full bundle to the phone, and keep the bundle or its
[header](qwen3.md#copy-the-header) on the host. `MODEL` needs only the
tokenizer's files. Use domain 3 and run one command at a time.

    H=lfm2-8b-a1b-rtn.bundle
    D=/data/local/tmp/lfm2-8b-a1b-rtn.bundle
    MODEL=/path/to/LFM2-8B-A1B

    # Layer split: two resident processes on one cDSP
    python bench.py "$H" "$D" --pp 0 --tg 128
    python bench.py "$H" "$D" --pp 512,1024 --tg 0

    # Streamed weights: one process
    python bench.py "$H" "$D" --streamed --pp 0 --tg 128

    python generate.py "$H" "$D" "$MODEL" --show-ids --max-new 32 \
        --prompt "Explain why the sky looks blue during the day in two short paragraphs."
    python ppl.py "$H" "$D" "$MODEL" --text wikitext2_test.txt --windows 4

`generate.py` prefills the prompt, prints the reply as its tokens arrive
and stops on the end of the turn. `bench.py --pp N` measures the prefill
of an N-token prompt; it reports `prefill: W8A8, 6 workers, 512 or 1024
rows a batch`. `--prefill-rows none` runs prompts through forced decode
instead, a token a step. `ppl.py` scores through forced decode, as for the
other models.

## Board commands (SA8650 Linux, v73)

Set `H` and `MODEL` as above and `D` to the bundle's path on the board.

    D=/data/local/tmp/lfm2-8b-a1b-rtn.bundle

    # Layer split across both cDSPs, in strict turns
    python bench.py "$H" "$D" --domains 3,4 --pp 0 --tg 128
    python bench.py "$H" "$D" --domains 3,4 --pp 512,1024 --tg 0

    # Tensor parallel: every layer on both cDSPs
    python bench.py "$H" "$D" --tensor-parallel --pp 0 --tg 128
    python bench.py "$H" "$D" --tensor-parallel --pp 512,1024 --tg 0

    python generate.py "$H" "$D" "$MODEL" --domains 3,4 --show-ids --max-new 32 \
        --prompt "Explain why the sky looks blue during the day in two short paragraphs."
    python ppl.py "$H" "$D" "$MODEL" --domains 3,4 --text wikitext2_test.txt --windows 4

## Measurements

These measurements use the RTN bundle at 4096 positions. Each figure is the mean of two `bench.py` runs, alternated with the previous version. A run gives the median of 5.

| Placement | Device | pp512 (t/s) | pp1024 (t/s) | tg128 (t/s) |
|---|---|---:|---:|---:|
| Layer split, two processes on cDSP 3 | v79 phone | 2862 | 4087 | 64.1 |
| Layer split over cDSP 3 and 4 (`--domains 3,4`) | v73 board | 1771 | 2419 | 50.4 |
| llama.cpp, official Q4_0 GGUF, two virtual sessions | v79 phone | 2071 | 2709 | 47.05 |
| llama.cpp, official Q4_0 GGUF, one windowed session | v79 phone | 2118 | 2783 | 46.56 |

- **Prefill and decode.** `pp512` runs one 512-row batch through the W8A8 prefill, and `pp1024` one 1024-row batch.
- **Weight bandwidth.** A decode token reads 896 MB of weights, so the phone streams about 57 GB/s and the board about 45 GB/s.
- **Streamed weights in one process** ran within 1–2 % of the layer split in decode and prefill when last measured.
- **llama.cpp** is build `15fcfc7`, measured with `llama-bench -p 512,1024 -n 128 -r 5`, using its integer HMX matmuls (`GGML_HEXAGON_MM_SELECT=3`). Its runs read `LiquidAI/LFM2-8B-A1B-GGUF`'s `LFM2-8B-A1B-Q4_0.gguf`.
- **Greedy decode.** For the prompt above, the 32 reply tokens equal the host's on the phone and on the board, through the prefill and through forced decode alike. The host runs the prefill's emulation and the decode reference, and is teacher-forced with the device's tokens.
- **Perplexity.**
  - On 4 WikiText-2 windows through forced decode, the phone scores 16.2160 and the board 16.2206, against 16.2308 for the host's decode arithmetic.
  - The prefill's host emulation scores 16.3176 on the same windows, 0.5 % above. LFM2-1.2B's W8A8 prefill shows the same cost.
- **Where the prefill's time goes.** `--profile-prefill` reports cycles per phase, layer and worker. At 512 rows on the phone, the experts' gate/up and down take most of the batch, and their Q4-to-int8 weight conversion is about a third of it. Every expert is converted once a batch, however few rows it has, so longer batches amortize it.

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

## Tensor-parallel decode

`--tensor-parallel` splits every layer over the board's two cDSPs, on one
process pair, or on two that also split the layers, by
[Qwen3's rules](placements.md#both-cdsps-on-the-board). It gives the layer
split's tokens, logits, scores, KV and conv state bit for bit. Each rank of
a pair has:

- half the output rows of every row range of each projection: a rank's
  `conv.in_proj` has half of each of its three ranges, `ffn.w13` and
  `moe.w13` half of w1 and half of w3;
- half the KV heads with their query groups, and its own channels of the
  conv state;
- half the vocabulary of the embedding and the head.

Both ranks read one copy of the router, the biases, the norms and the conv
taps. Each worker of either rank owns an eighth of the rows, and the two
workers of the same number run the same expert, half its rows each.

The ranks exchange vectors by DMA and meet at four gang barriers a layer:

| exchange | buffer | then |
|---|---|---|
| the operator's output | `mix` | `out_proj` |
| the residual after `out_proj` | `x` | both ranks route the same bits |
| the FFN's hidden units, the 4 experts' one after another | `ff` | the int16 scale from the whole vector, and w2 |
| the residual after the FFN | `x` | the next layer |

A buffer is written again only after another exchange, by when the peer has
read it. The first pair adds one barrier for the token's embedding, the
last pair one for the logits. The last exchange of the first pair leaves
the residual in `x`, which the second pair reads.

A rank's halves are not contiguous in the bundle: the 8B has 11,264 row
ranges in its experts alone. The Decoder loads whole experts into a buffer on
process 0, a batch at a time, and one request copies the batch's halves to
both ranks. The bundle's format does not change.

Prompts run through the [tensor-parallel prefill](#tensor-parallel-prefill).
`--streamed`, `--overlap` and `--profile-decode` cannot be combined with
`--tensor-parallel`.

LFM2-8B-A1B at 4096 positions, tg128 in tokens/s, two sessions each. How
fast a cDSP reads the SA8650's DDR depends on the physical address: about
45 GB/s in some regions and 36 GB/s in others. So the same code runs at
different speeds depending on the pages its weights get.

| Placement | Mostly fast memory | Mostly slow memory |
|---|---:|---:|
| Layer split, `--domains 3,4` | 50.3, 51.5 | 43.9, 43.6 |
| Tensor parallel, one pair | 59.4, 57.7 | 44.9, 44.0 |

## Prefill kernel

[`engine/kernels/lfm/prefill_moe_w8a8.py`](../engine/kernels/lfm/prefill_moe_w8a8.py)
runs a batch of prompt rows through a stage a call, on the decode's stages:
the same weights, KV cache and conv state, from which the decode then
continues. As in Qwen3's prefill, a pipeline step takes one batch through
every stage. The first stage embeds the batch's tokens, and the batch's
fp32 residual goes from stage to stage by DMA, in `batch_x`. A stage's
layers run in a loop. LFM2's [W8A8 prefill](lfm2.md#token-batch-w8a8-prefill)
supplies the conv and attention operators and the dense FFN of layers 0
and 1, whose eight w2 K-slices it multiplies 128 rows at a time. A MoE
layer's FFN groups the batch's rows by expert:

1. **Routing pass.** Eight rows at a time, each worker normalizes its rows
   and computes their router logits with the decode's HVX dot products, from
   the layer's router, which worker 0 brings into VTCM during `out_proj`. It
   routes each row with the decode's macro (the accurate HVX sigmoid, the
   top 4 with ties to the lower expert, the weights divided exactly) and
   quantizes the rows to int8 codes, which go to DDR, with a scale a row.
2. **Routing table.** The workers sort the routes by expert, each the rows
   it routed, from each group of 8 rows' counts: each expert's count and
   offset, its rows' tokens and weights in token order, and the
   row of each token's k-th expert.
3. **Experts.** For each expert with rows, the workers gather the rows'
   codes from DDR by DMA, eight a wave, into the packed activations. They
   run LFM2's w1 and w3 panel loop and SwiGLU over them, in blocks of 64
   rows (an expert has 32 rows at the median at 512 rows), quantize the
   hidden rows with the routing weight folded into each row's scale, and run
   w2 over its two K-slices, in passes of up to 512 rows. The rows go to the
   expert's place in `expert_out`, in DDR. An expert without rows does
   nothing but meet the others at the barriers, since the grid's control
   flow cannot depend on data.
4. **Combine.** Each token adds its 4 experts' rows to its residual, in
   top-k order: the decode's sum.

A batch is 512 rows, or 1024 for prompts of 1024 rows or more (`--prefill-rows
auto`, whose kernel's arena holds 1024 rows). A fixed `--prefill-rows` takes a
multiple of 128. A batch converts every expert's weights to int8, so its
time depends little on its rows. Prompts of one or two tokens run through
forced decode, which reads only the selected experts.

`--profile-prefill` builds the prefill kernels with a phase profile
([`profile_prefill.py`](../engine/kernels/common/profile_prefill.py)), and
`bench.py` prints the last run's pcycles by batch, layer, phase and worker:

    python bench.py "$H" "$D" --pp 512,1024 --tg 0 --profile-prefill

A phase runs from one barrier to the next, its wait at the barrier
included. A MoE layer's phases are the routing pass, the routing table,
then the gather, gate/up (SwiGLU is its epilogue), hidden quantize and
down of every expert, summed over the 32 experts, and the combine. The
counters split them: the wait at the barrier, I/O and weight waits, weight
conversion, HMX GEMM, epilogues, quantization, and the routing pass's
router logits and routes. Then each expert's rows, and each worker's cycles
from its gather to its last barrier. Without the option the kernels are
unchanged; measure throughput without it.

At the phone's cut at layer 13, with 4096 positions:

| stage | target, workers | rows | VTCM in all | DMA queue | lowering | compile |
|---|---|---:|---:|---:|---:|---:|
| layers 0–12 | v79, 6 | 512 | 6.66 MiB | 152 | 27 s | 94 s |
| layers 13–23 | v79, 6 | 512 | 6.58 MiB | 43 | 18 s | 47 s |
| layers 0–12 | v79, 6 | 1024 | 7.83 MiB | 152 | 35 s | 97 s |
| layers 13–23 | v79, 6 | 1024 | 7.74 MiB | 43 | 24 s | 47 s |
| layers 0–12 | v73, 4 | 1024 | 6.04 MiB | 16 | 30 s | 57 s |
| layers 13–23 | v73, 4 | 1024 | 5.98 MiB | 16 | 21 s | 32 s |

`BundleModel(..., token_batch=True)` and `StreamedW8A8Model` in
[`engine/weights/evaluate.py`](../engine/weights/evaluate.py) emulate the
prefill's arithmetic on the host, in its batches: the decode's routes, each
expert's rows in token order with the dense FFN's W8A8 arithmetic, the
routing weights in the hidden rows' scales, and the top-k-order sum.
`quantize.py --eval --w8a8` scores the bundle with it, each window a
1024-row batch, as the adaptive kernel runs it. On the first 4 WikiText-2
windows of 1024 tokens:

| arithmetic | ppl |
|---|---:|
| decode (`quantize.py --eval`) | 16.2308 |
| W8A8 prefill (`quantize.py --eval --w8a8`) | 16.3176 |

The prefill's int8 activations cost 0.5 %, as LFM2-1.2B's do (16.3278
against 16.2385). In hexagon-sim, which has no HMX, the routing pass, the
routing table, the gathers, the hidden rows with their routing weights,
the expert rows' stores and the combine match NumPy on v79 and v73: the
router logits as the decode's do, the routes from their scores, the
weights and the combined rows bit for bit. On the
device, the tiny model's state after the prefill is checked against forced
decode and, a layer at a time, against the host's emulation
(`test_tilelang_hexagon_llm_lfm2_moe_prefill.py`).

### Tensor-parallel prefill

With `--tensor-parallel` the same kernel builder makes a kernel for the two
ranks of a pair, on the weights and state of the
[tensor-parallel decode](#tensor-parallel-decode). It leaves the layer
split's KV, conv state and residual bit for bit, so the tokens and logits
that follow are the same too. Each rank computes half the output columns of
every projection and expert, over all the rows of the batch. A MoE layer has
five gang barriers:

| exchange | buffer | then |
|---|---|---|
| the operator's output | `hid` | its quantization from whole rows, and `out_proj` |
| the residual after `out_proj` | `batch_x` | the routing pass |
| the FFN input's codes, and the rows' scales, experts, weights and counts | `codes`, `routes` | both ranks build the same routing table |
| the hidden rows of all the experts | `hidden` | their quantization from whole rows, and w2 |
| the residual after the experts | `batch_x` | the next layer |

- **Routing pass.** The ranks split the rows: the eight workers take groups
  of 8 rows in turn, so a rank routes every other 32 rows.
- **Experts.** The layer split runs an expert from its gather to its down
  before the next. Here one loop runs the gather and gate/up of every
  expert, each into its rows of `hidden`, and after a single exchange
  another loop runs every hidden quantize and down. An exchange for each
  expert would add 31 barriers a layer.
- **Dense layers** have four barriers. Their hidden rows go through `hid`,
  and both ranks quantize the FFN's input.
- The first pair adds a barrier after the batch's embedding, of which each
  rank computes the rows of its half of the vocabulary.
- When a barrier fails, because the peer stopped, the workers skip the rest
  of the batch's work but still meet at every barrier.

It runs on four workers per cDSP. `--prefill-rows`, `--no-w8a8` and
`--profile-prefill` work as in the layer split. The profile lists rank 0's
workers, then rank 1's. A phase's wait at its barrier includes the wait for
the peer, and an expert's cycles are those of its two parts, without the
exchange between them.

At 4096 positions, on four v73 workers:

| layers of the pair | rows | VTCM in all | DMA queue | lowering | compile |
|---|---:|---:|---:|---:|---:|
| 0–23 | 512 | 4.88 MiB | 32 | 23 s | 61 s |
| 0–23 | 1024 | 6.06 MiB | 32 | 32 s | 62 s |
| 0–12, of two pairs | 1024 | 6.06 MiB | 32 | 29 s | 62 s |
| 13–23, of two pairs | 1024 | 6.00 MiB | 32 | 22 s | 34 s |

LFM2-8B-A1B prefill in tokens/s, two sessions each, in the
[fast and slow memory](#tensor-parallel-decode) of the board:

| Placement | Memory | pp512 | pp1024 |
|---|---|---:|---:|
| Layer split, `--domains 3,4` | mostly fast | 1775, 1771 | 2411, 2411 |
| Layer split, `--domains 3,4` | mostly slow | 1759, 1744 | 2399, 2368 |
| Tensor parallel, one pair | mostly fast | 2492, 2524 | 3448, 3528 |
| Tensor parallel, one pair | mostly slow | 2416, 2390 | 3367, 3344 |

In hexagon-sim, with a stand-in for the HMX GEMMs, the tiny model's whole
batches on one and two pairs leave the layer split's KV, conv state,
residual and tokens bit for bit, and each gang barrier separates accesses
that nothing else orders (`test_tilelang_hexagon_llm_lfm2_moe_gang_sim.py`).
On the board, both match the layer split bit for bit, with the tiny model
(`test_tilelang_hexagon_llm_lfm2_moe_prefill.py`) and with LFM2-8B-A1B.
