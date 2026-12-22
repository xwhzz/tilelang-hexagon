# LFM2, LFM3 and Qwen3 on Hexagon

LFM2-1.2B (`LiquidAI/LFM2-1.2B`; LFM2.5-1.2B has the same architecture) on the
v79 cDSP, every operation a TileLang kernel, at batch 1. LFM3-1.7B
(`LiquidAI/LFM3-1.7B`) runs unquantized
([#179](https://github.com/xwhzz/tilelang-hexagon/issues/179)): its reference,
its fp16 bundle, its decode and its prefill are here (see [LFM3](#lfm3)). The
[Qwen3](#qwen3) section covers its Q4 stages. The other
sections are LFM2's.

The kernels yield the DSP's compute resources at cooperative checkpoints by
default ([#262](https://github.com/xwhzz/tilelang-hexagon/pull/262), see
[LFM3](#lfm3)). Unless a section says otherwise, its measurements predate them;
every kernel factory takes `cooperative=False` to build the kernel they were
measured with.

| File | |
|---|---|
| `model.py` | The PyTorch reference for LFM2, LFM3 and Qwen3 with explicit decode state. |
| `quantize.py` | GPTQ for LFM2, RTN bundle packing and streamed Qwen3 decode and prefill references. |
| `convert.py` | The fp16 bundle of an LFM2 or LFM3 checkpoint: its projections in HMX's Crouton tiles. |
| `bundle.py` | The bundle file: one header and every tensor the kernels read, in their layouts. |
| `stream.py` | The weight streams of the kernels (4-bit panels or fp16 Crouton tiles), and the decode's w4a16 GEMV blocks. |
| `decode.py` | LFM2's Q4 decode kernel and the `Decoder` interface for all three models. |
| `decode_fp16.py` | The fp16 decode kernel for LFM2 and LFM3, one token per call and one kernel per stage. |
| `stages.py` | Layer placement, buffer planning and execution for fp16 and Qwen3 Q4. |
| `prefill_qwen3.py` | Sliced Q4 panels, W8A8 HMX and grouped flash attention for Qwen3. |
| `decode_qwen3.py` | Qwen3 Q4 decode with fp16 tiled KV, one token per stage call. |
| `prefill_fp16.py` | The fp16 bundle's prefill kernel: a chunk of 256 rows of a prompt a call, on HMX, a kernel for each stage of the layers. |
| `prefill_int8.py` | The default prefill of a group-64 Q4 bundle: token batches of a prompt through W8A8 GEMMs on HMX, layer by layer, in one call. |
| `w8a8.py` | The W8A8 prefill's bundle check (`validate_q4`) and the NumPy reference of its integer maps. |
| `prefill.py` | The 4-bit prefill kernel (`--no-w8a8`): a prompt in chunks of 128 rows on HMX, in one call. |
| `text.py` | The checkpoint's tokenizer and chat template, on the host, without transformers. |
| `generate.py` | Chat on the device: the reply streams as it is generated. |
| `bench.py` | Prompt processing and token generation on the device, in the style of llama-bench. |
| `ppl.py` | The bundle's perplexity on the device. |
| `passkey.py` | Passkey retrieval at a long context on the device. |
| `tiny.py` | Small random LFM2, LFM3 and Qwen3 models for tests. |
| `OPTIMIZATION.md` | How the decode and the prefill got fast: each step's measured gain, what did not help, where the time goes, and what is left. |

## Qwen3

`Decoder` prefills an untied Qwen3 Q4 bundle in batches of 512 tokens by
default. Generation leaves the last prompt token for decode. Both kernels
use the same fp16 tiled KV, including after an unaligned prefix. The host
can use a header copy when the device has the full bundle.

    python generate.py qwen3.header /data/local/tmp/qwen3.bundle Qwen3-8B \
        --prompt "Why is the sky blue?" --no-think --show-ids --max-new 32
    python bench.py qwen3.header /data/local/tmp/qwen3.bundle --pp 512,1024 --tg 0 --processes 2
    python bench.py qwen3.header /data/local/tmp/qwen3.bundle --pp 1024,2048,4096 --tg 0 --domains 3,4 --overlap
    python bench.py qwen3.header /data/local/tmp/qwen3.bundle --pp 512,1024,2048,4096 --tg 128 --tensor-parallel
    python bench.py qwen3.header /data/local/tmp/qwen3.bundle --pp 1024 --tg 0 --prefill-rows 1024 --profile-prefill
    python bench.py qwen3.header /data/local/tmp/qwen3.bundle --pp 0 --tg 128 --streamed --prefill-rows none
    python bench.py qwen3.header /data/local/tmp/qwen3.bundle --streamed-kv --max-pos 33024 --depth 32768 --pp 0 --tg 128
    python ppl.py qwen3.header /data/local/tmp/qwen3.bundle Qwen3-8B --text wikitext2_test.txt --windows 1

Qwen3 W8A8 uses six workers on v79 and four on v73. Use `--workers 4`
for a smaller grid on v79. A 1024-row batch uses four workers on either
target. For decode only, pass `--no-w8a8` or set `w8a8=False` or
`prefill_rows=None` in Python. `bench.py` also accepts `--prefill-rows none`.
`ppl.py` always scores with forced decode.

Each pipeline step passes one batch or one decode token through the
stages in order. By default each step finishes before the next begins.

- By default the planner uses the fewest processes that fit the context,
  with one resident stage each. For Qwen3-8B this gives 18/18 layers at
  4096 positions and 11/14/11 at `--max-pos 32768`. Use `--processes N`
  to request a count. On a dual-cDSP Linux board, `--domains 3,4` places
  two processes on separate cDSPs. The list determines the process count.
- `--overlap` selects two resident stages on SA8650 domains 3 and 4.
  During W8A8 prefill, domain 3 starts batch k+1 while domain 4 finishes
  batch k. The stages alternate between two DMA-only residual slots.
  Domain 3 waits for domain 4 to finish batch k before reusing its slot
  for k+2. Each stage keeps its own KV and scratch. A single batch and
  all decode tokens still run in strict turns. Omit `--overlap` and keep
  `--domains 3,4` for a strict comparison with the same layer split.
- `--streamed` uses one process and maps each stage's packed weights on
  demand. It keeps KV resident when possible. At 4096 positions with
  512-row prefill, Qwen3-8B uses four stages of nine layers. For longer
  contexts where no such plan fits, it also streams each stage's K and V.
  Use `--streamed-kv` to force
  this placement even for a small model. Both keep the embedding, head,
  rotary tables and scratch resident.
- `--tensor-parallel` runs a single gang stage on SA8650 domains 3 and 4.
  Each cDSP holds half the output rows of every projection, half the KV
  heads with their query groups, and half the padded vocabulary for both
  embedding and classification. By default both cDSPs prefill each 512-token
  batch together using W8A8, four workers per cDSP and the same weight
  shards and KV as decode. Use `--tensor-parallel --no-w8a8` for decode only.
  Use a 4096-position context for Qwen3-8B. Both halves stay resident, so
  a 32K cache exceeds the per-process budget.

In Python, pass `processes=2`, `domains=[3, 4]`, `overlap=True`, `streamed=True`,
`streamed_kv=True` or `tensor_parallel=True` to `Decoder`. The planner
checks the mapping budget before opening a session. With streamed KV,
each stage has a read-only weight allocation and two writable cache
allocations shared by prefill and decode. The current and next stage must
fit together, including the wrap between steps. The full cache still
occupies device memory. The runtime flushes writable data before unmapping.
On v79, decode reads the prefix by DMA and stores only the new position
through cache. Each stage declares the 32-position tile containing that
token in every K head and V panel for flush and invalidation. Prefill
retains whole-buffer maintenance.

For each candidate cut the Qwen3 and FP16 planners charge whole 4 KiB
pages for weights, KV, scratch, temporary allocations and control pages,
plus the peak streamed window. A shared buffer counts in each process
that maps it. The process VA allowance is 3960 MiB. On SA8650 the planner
also allows 3584 MiB per IOVA bank, assuming one bank per FastRPC session
even on the same cDSP. The recycler separately limits streamed grants to
3072 MiB per domain by default. A plan can fit these limits and still
fail if device memory is fragmented.

On v79 the planner allows 3072 MiB total when streaming writable KV. This
leaves address space for the runtime and for gaps between mappings. The
weights-only plan keeps its existing budget. With 512-row W8A8 prefill,
Qwen3-8B uses nine four-layer stages at both 32768 and 33024 positions.
Use 33024 positions for tg128 after a 32768-token prefix to allow room for
generation and the 256-position alignment.

Qwen3 has no initial BOS. The generation benchmark starts from token 0.
Perplexity scores tokens 1 through 1023 in each 1024-token text window.

The first prefill stage embeds. All stages read and update a shared DMA-only
fp32 residual `[tb, dim]` for the batch. The last stage stops there. Each worker keeps
converted 64-channel panels across the batch. For the 8B model, each
activation row gets two independent scales after RMSNorm. The down
projection visits six slices in pairs and carries the fp32 sum through DDR.
Only the final pass adds the residual. Each group of four query heads
shares a 128-position K/V tile.

Both staged and tensor-parallel Qwen3 prefill enable
`hexagon.batch_panel_loads`. When the packed Q4 input and factors are
disjoint from the int8 output, each conversion helper computes eight
128-byte vectors before storing them. This lets HVX reuse each packed
load across both nibble halves and share the conversion factors across
the group. The VTCM layout and the row reductions stay the same.

For Qwen3, `--profile-prefill` prints the last run's device time and a
summary before the raw phase and worker rows. Each stage and phase total
sums the layers and batches and averages the parallel workers, including
both ranks in tensor-parallel mode. With overlap, cycles on different
cDSPs can coincide.
Shares use the sum of layer intervals, including barriers. Embedding,
stage handoffs and RPC are outside the layer marks. The gate timers
overlap the epilogue, and I/O waits can fall inside the epilogue or
quantization. Chunk counts sum all workers. Measure throughput separately
without profiling, using the median in the benchmark table.

The host reference `StreamedW8A8Model` converts one layer at a time and
uses the SDK simulator for binary16 math tables. The Qwen3 kernel and
reference both zero the subnormal tail of sigmoid so that a very negative
gate cannot amplify the fast sigmoid's minimum output.

    python quantize.py --model Qwen3-8B --eval qwen3.bundle \
        --text wikitext2_test.txt --windows 1 --w8a8 --arch v79

`decode.make_decode(c, shapes, max_pos, max_tokens, layers)` selects the
Qwen3 kernel for untied Q4 bundles with full attention and 128-wide heads.
Pass the whole bundle's tensor shapes and a contiguous layer range. Omitting
the range builds a single stage for all layers. `stages.open_qwen3`
binds one decode kernel per role (first, middle, last or single) for
`Session.pipeline`. Prefill stages with the same role and layer count
share a kernel. Decode can also share a role across different lengths.
All FULL layers in a stage run in one loop. Each worker prefetches the next
layer's QKV blocks while finishing the current layer, switching to the head
on the last layer of the last stage.

Each strict-turn stage takes `decode_qwen3.BUNDLE_ARGS` in order. Use `stage_shapes` for
local extents and slice each entry of `STACKS` on the layer axis, including
the scales. Supply `decode_fp16.rope_tables` and the stage's own tiled K and V,
each logically `[kv_heads, len(layers) * max_pos, 128]`. Context capacity is
a multiple of 256 up to 40960. For a direct call, use
`Session.of_lowered([decode_qwen3.lower_stage(func)])`. This gives Session
the minimum buffer spans for one layer while the compiler uses static
layout bounds. The caller checks the full spans for all layers, token IDs
and capacity.

Pass the stage's fp32 scratch (`x`, `mix`, `ff`, `cand`), token and output
buffers, sampling parameters, then the DMA-only fp32 residual `xs` and
`len(layers), pos0, n_forced, Session.STEP`. Step `t` reads token `t` at position
`pos0 + t`. The first stage embeds. The last writes only the real vocabulary
logits and either scores a forced next token or generates it. The untied
int8 head uses one scale per row across all columns. Padding never enters
the softmax or the sampling distribution.

For tensor-parallel prefill, each rank embeds the rows it owns and converts
its half of each projection once per batch. On 8B this takes 736 panels per
rank per layer. Both ranks write directly to disjoint columns of two DMA-only
buffers. Attention and SwiGLU use fp16 `[tb, max(dim, ff)]`. The O and down
residuals use fp32 `[tb, dim]`. After each barrier the next input pack reads
full rows with DMA lookahead. Alternating the buffers puts a barrier between
each read and the next overwrite. Partial down sums and queries stay local.
With `--profile-prefill` the first four workers belong to domain 3 and the
next four to domain 4. The maximum includes time waiting for the other rank.

For tensor-parallel decode both members share one kernel. `GANG_ARGS` replaces
`xs` with the resident control page passed to `Session.pipeline`. The rank
precedes the four step scalars. Each member keeps all K slices of its rows
and caches only its own KV heads. The vocabulary owner broadcasts the
embedding. Workers gather attention outputs, the post-attention residual,
SwiGLU outputs and the final residual by DMA in every layer. Each exchange
finishes its writes before worker zero enters the cross-cDSP barrier between
two local grid checkpoints. One final exchange publishes logits and proposals
in vocabulary order. Rank zero scores or writes the next token before the
pipeline joins the members. Only real logits are returned to the caller.

To profile a single P4 generation run on the board, use

    python bench.py qwen3.header /path/on/board/qwen3.bundle --tensor-parallel \
        --profile-decode --pp 0 --tg 128 --runs 1

The tables show mean pcycles per token in the last run, summed over layers.
Read each rank's worker-zero timeline separately. The barrier column includes
arrival skew. Other workers wait for that leader at the second local grid sync.
Weight wait measures explicit waits in the projection and head streams.
Exchange DMA includes outstanding weights drained there and the embedding
owner's row lookup and conversion. KV work and any pending loads drained by
attention count toward the attention phase. The head includes its final norm,
logits and token selection. Read all worker counters from
`Decoder.decode_profile(n)` as `[rank, step, worker, phase, field]`.
Time throughput with profiling disabled to exclude the cost of timer reads.

For Qwen3-8B Q4 on SA8650, each P4 leader averaged about 120 million
pcycles per token over tg128. All entries below are in millions of pcycles.

| Rank | Total | Weight wait | GEMV | Local sync | Barrier | Exchange DMA | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 119.8 | 60.4 | 36.1 | 2.6 | 3.7 | 8.5 | 8.5 |
| 1 | 119.7 | 62.5 | 36.1 | 2.6 | 1.5 | 8.7 | 8.4 |

Weight phases streamed about 32 GB/s per rank, or 64 GB/s combined against
a measured dual-cDSP ceiling of about 72 GB/s. Barriers took only 1–3% of
each leader's time. In unprofiled ABBA comparisons, prefetching across
exchanges, delaying the first exchange and shifting gate/up rows to domain 3
each won one pair and lost the other. The largest average gain was about
0.6%. Sessions varied by about 2.7% (12.50 vs 12.17 t/s) regardless of
schedule. All greedy IDs matched. P4 keeps the original schedule.

## Weights

Projections are 4-bit, with an fp16 scale per 64 columns (GPTQ, layer by
layer). The tied embedding and LM head are 8-bit, one scale per row. Each
projection's input is rounded to int16 with one scale per row, as on the
device. WikiText-2 perplexity (40 windows of 1024 tokens):

| | ppl |
|---|---:|
| bf16 | 16.29 |
| bundle, device arithmetic (`quantize.py --eval`) | 16.683 |
| bundle, on the device (`ppl.py`) | 16.684 |

`ppl.py` scores the same windows on the device, with the decode, every token
forced (`Decoder.score`).

The bundle streams 685.2 MB (10^6 bytes) per token, of 819.8 MB on disk (the
embedding is read one row a token).

    python quantize.py --model LFM2-1.2B --out lfm2.bundle
    python quantize.py --model LFM2-1.2B --eval lfm2.bundle

A projection is stored in slices of 2048 columns, so `ffn.w2` [2048, 8192] is
four [2048, 2048] slices, and every block that a worker streams, 128 rows of a
slice, is one contiguous 128 KB with its 8 KB of scales.

## Decode

One kernel call generates the tokens of a generation (`Decoder.generate`): the
loop over tokens runs on the DSP. Four worker programs meet at
`T.sync_grid()` between a token's phases, four a layer and one after the LM
head, and, with cooperative checkpoints, after each block of attention keys and
every 16 blocks of the LM head. Each worker owns matching shares of every layer, so nothing else needs
a barrier:

- its slice of the model dimension: the rows of each projection that writes
  the residual, and the conv channels;
- its query heads and the two KV heads they share;
- its slice of the FFN's hidden units, in both w1 and w3, so SwiGLU is local;
- its slice of the vocabulary, whose argmax it proposes.

Weights stream by DMA through a ring of VTCM slots per worker, three blocks
ahead of the one it multiplies, across phases and from one token into the
next. A block's GEMV is one `T.gemm_blockscaled` call: the int16 input times
the 4-bit codes on HVX, exactly in int32 per group, weighed by the scales into
fp32.

The bundle, the KV cache and the conv state stay on the device in one session
(`tilelang.hexagon.runtime.session`), each of the bundle's tensors in a
resident buffer of its own (`bundle.load`).

On v79, with the bundle above (685.2 MB a token), decode runs at **81 t/s,
12.3 ms a token** over 140 steps (a 13-token prompt and 128 new tokens): it
streams 55.7 GB/s, 98% of the 57 GB/s that DMA reaches on the DSP. Its greedy
tokens match `BundleModel`'s, the reference with the device's arithmetic,
token for token.

The head also samples on the device: at a temperature, a sample is the argmax
of the logits over the temperature plus Gumbel noise, from a hash of (seed,
position, token) that a decode call computes in rounds of add, rotate and xor
(hexagon-clang 19 miscompiles a vector product shifted right, so it multiplies
nothing). And for every forced token it writes the log-probability the step
gives it, the scores of `Decoder.score`.

## Prefill

On a group-64 Q4 bundle (`quantize.py`'s), the `Decoder` prefills with the
[token-batch W8A8 kernel](#token-batch-w8a8-prefill) by default, on as many
workers as the DSP runs at once (`Session.worker_capacity`: 6 on the v79
phone's cDSP, 4 on the v73 board's). `Decoder(w8a8=False)`, `--no-w8a8` on
the command line, opts out for the 4-bit prefill below; `w8a8=True`
(`--w8a8`) requires the W8A8 one and fails on a bundle without it. The fp16
bundle has its own prefill ([LFM3's prefill](#lfm3s-prefill)), and
`prefill_rows=None` runs prompts through the decode.

The 4-bit prefill runs a prompt in chunks of 128 rows, all in one kernel call
(`prefill.py`), on HMX, and `Decoder.generate` prefills the prompt but its last
token, which the decode's first step runs. The four workers keep the decode's
shares of every projection, and a chunk's activations stay in VTCM that the
workers share (`global.vtcm`): its residual, the normalized input of a layer's
GEMMs, and their output or a part of the FFN's hidden units.

- **GEMMs.** Each block a worker streams, 128 rows of a projection, is one
  `T.gemm_blockscaled` by the whole chunk: HVX dequantizes the block's 4-bit
  weights once for all 128 rows, and the workers take turns at HMX, each
  dequantizing and running its epilogues while another multiplies.
- **Epilogues.** They fuse the short conv's gates and its causal conv over time,
  SwiGLU, the q/k norms and RoPE, and the residual adds, into the residual
  itself. The kernel has fast math, and SwiGLU and the softmax compute in fp16,
  which their results are.
- **Attention.** Per KV head, against the KV cache in blocks of 128 positions with
  an online softmax: HMX multiplies the scores and P V, and a block of keys and
  values packs once for the four query heads it serves. The scores stay in the
  fp16 tiles HMX stores them in, where the mask, the row maxima and exp2 work,
  and P goes straight into the tiles P V reads.
- **Layers.** One loop at run time, which reads each layer's kind from a table:
  the kernel's code does not grow with the depth.

On v79, each prompt one kernel call, timed on the phone around its FastRPC
call:

| prompt | ms | t/s |
|---:|---:|---:|
| 40 | 23.2 | 1728 |
| 128 | 21.0 | 6101 |
| 256 | 41.6 | 6157 |
| 512 | 86.6 | 5915 |
| 1024 | 176.2 | 5813 |
| 2048 | 373.6 | 5482 |

The prefill's keys and values match the decode's, a token a step, to 4.3e-3
at most (the last attention layer's keys), and the tokens generated after it
match the decode's.

### Token-batch W8A8 prefill

On a group-64 Q4 LFM2 bundle, the `Decoder`, and so `generate.py` and
`bench.py`, prefill with the layer-major integer kernel (`prefill_int8.py`)
by default (`--no-w8a8` opts out). It converts each weight panel once
per token batch and uses a separate activation scale per row and
per FFN down-projection slice. The KV cache and convolution history feed
the same decode kernel. Longer prompts run several batches in one DSP call.

`bench.py --pp 512,1024 --tg 0` times it, on the v79 phone's six workers.
On v79, alternating with llama.cpp's integer HMX path in the same session
(two rounds each), it ran pp512 at 12896-13478 t/s (llama.cpp 9365-9418,
1.38-1.43x) and pp1024 at 13897-13952 t/s (llama.cpp 8999-9007, 1.54-1.55x);
the fp16 prefill ran 6134 and 6095 t/s in the same session. Host WikiText-2
perplexity of its numerics on the RTN bundle (16 windows) is 16.3278, against
16.2385 for fp16.
The default uses 512-row batches for requests shorter than 1,024 tokens. For
longer requests it uses 1,024 rows when the target VTCM budget permits. Set
`--prefill-rows` to fix the batch size (a multiple of 128). The workers
default to the DSP's worker capacity, which the session asks the device
for; `--workers` runs fewer (a cooperative grid of more fails with
`TL_ERR_GRID`). `--profile-prefill` prints DSP cycles by batch, layer and phase. It
also breaks down weight submission, DMA waits, weight conversion, fused GEMM,
epilogues and activation quantization for every worker. For the host reference, use
`quantize.py --model CHECKPOINT --eval BUNDLE --text CORPUS --windows 16 --w8a8`.
It uses the Hexagon SDK simulator from `HEXAGON_TOOLS_ROOT` to evaluate the
binary16 math for `--arch` (v79 by default).

### Numerical checks

For the Q4 bundle, `BundleModel` rounds projection inputs to int16 with one
scale per row and evaluates the dequantized weights in fp32. The HMX prefill
rounds its activation and weight operands to fp16 and also uses fp16
intermediates for softmax and SwiGLU. Rounding differences between these
arithmetic paths can accumulate across layers and affect their logits.

The tiny-model Q4 regression tests use separate references and comparisons.

- `test_decode_matches_the_reference` checks greedy tokens and final logits
  against `BundleModel`, with `rtol=1e-3` and an absolute tolerance of
  `1e-3 * max(abs(reference_logits))`.
- `test_prefill_matches_the_reference` checks the 4-bit prefill's
  (`w8a8=False`) valid KV entries and convolution state against the plain `Model` using the bundle's dequantized weights, with
  `max(abs(actual - reference)) / max(abs(reference)) < 5e-3`, then checks
  continuation tokens against `BundleModel`.
- The WikiText-2 comparison above scores forced tokens through decode.
  `ppl.py` constructs its decoder with `prefill_rows=None`.

## On the device

The commands push the bundle with `adb` (Android). On a Linux board reached over
SSH, copy it to a path on the board (`scp`) and pass that path instead.

    adb push lfm2.bundle /data/local/tmp/lfm2.bundle
    python generate.py lfm2.bundle /data/local/tmp/lfm2.bundle LFM2-1.2B --prompt "What is 17 times 23?"
    python bench.py lfm2.bundle /data/local/tmp/lfm2.bundle --pp 512,1024 --tg 128
    python ppl.py lfm2.bundle /data/local/tmp/lfm2.bundle LFM2-1.2B --text wikitext2_test.txt

The device reads the bundle's tensors from its copy, and the host needs only
the header: a copy of the file's first `data_offset` bytes
(`bundle.read_header`) serves as the first argument.

`generate.py` renders the checkpoint's chat template and tokenizes on the
host (it needs `tokenizers` and `jinja2`), prefills the prompt and streams the
reply, a decode call per 16 tokens; `--temperature` and `--seed` sample.
Interactive `--chat` prefills the full conversation on each turn. Add
`--reuse-prefix` to reuse tokens already consumed by the DSP. If EOS interrupted
a decoded chunk, the decoder can resume at the prior prompt's convolution
checkpoint. A changed chat template or an overwritten sliding window can
require full replay. When both routes run one prefill tile, resuming partway
through it can take longer on the DSP because the suffix reads earlier keys
and values. The first token can still arrive sooner because restoring a device
checkpoint avoids uploading zeroed convolution state. Skipping a whole tile
can reduce both times. Changing where prefill and decode meet can also change
rounding and produce a different reply with the same sampling seed. Each
`--prompt` starts fresh.

Greedy, on v79:

    > What is 17 times 23?
    To find the product of 17 and 23, we can use the standard multiplication
    method or leverage the distributive property of multiplication over addition.
    ...
    Therefore, 17 times 23 is 391.
    [prompt 17 tokens, prefill 21 ms; 105 tokens, decode 80.8 t/s; 1.59 s in all]

    > Translate to French: The weather is nice today.
    Le temps est agréable aujourd'hui.
    ...

`bench.py` reports the median of 5 runs. A run is one kernel call, timed on
the phone around its FastRPC call: the call's overhead is included;
tokenization and the round trip to the PC that drives the phone are not.

| test | ms | t/s |
|---|---:|---:|
| pp128 | 21.0 | 6101 |
| pp512 | 86.6 | 5915 |
| pp1024 | 176.2 | 5813 |
| tg128 | 1597.1 | 80.1 |

For reference, on the same chip: [Liquid AI's model
card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) gives NexaML on
the NPU 4391 t/s prefill and 82 t/s decode for LFM2.5-1.2B (LFM2-1.2B's
architecture, other weights), with a 1K-token prompt and 100 new tokens,
without saying how they are timed. On this phone, nexa's demo app decodes at
65-68 t/s and prefills a 40-token prompt at 1.1-1.5k t/s. llama.cpp's
Hexagon backend (Q4_0, `llama-bench -p 512,1024 -n 0 -ngl 99 --device HTP0`)
runs pp512 at 9365-9418 t/s and pp1024 at 8999-9007 t/s with its integer HMX
matmuls (`GGML_HEXAGON_MM_SELECT=3`); see the W8A8 prefill below.

## LFM3

LFM3-1.7B has 24 layers: 13 short convs of 7 taps, 6 of full attention and 5
of sliding attention over the last 256 positions, each followed by a SwiGLU
FFN of 7680 hidden units. Each branch's output is normed too (sandwich norm),
and each head's attention output is gated by a sigmoid of the layer's input.
`model.py` matches Liquid AI's implementation (the checkpoint's own code, on
transformers 5): on a 700-token prompt, which spans the sliding window, its
logits are within 1.5e-4 of it (relative 4.5e-6), and every argmax agrees.

Its weights stay unquantized. `convert.py` writes them in fp16, which moves
0.029 % of them, by at most 3e-8; on the bundle's weights, the reference's
logits are within 1.7e-4 of the official ones (relative 5.0e-6).

    python convert.py --model LFM3-1.7B --out lfm3.bundle

Each projection is stored as the HMX weight operand it is, in Crouton tiles,
so that the prefill's HMX and the decode's HVX multiply the same copy, and
the parts that one phase multiplies (B, C and x; w1 and w3; a KV head's
queries, key, value and gates) interleave by panels of 32 channels. The
bundle is 3463.4 MB, and a decoded token reads 3461.9 MB of it: at the DMA's
57 GB/s, 16.5 tokens/s at most.

One session holds it: the DSP's 4 GB of addresses fit its tensors as a buffer
each, allocated the largest first (1440 MiB for the FFN's w1 and w3 down to
137.5 MiB for the attention's projections), where seven buffers of 512 MiB
are as many as map. On the phone, the 14 buffers are allocated in 0.4 s and
read from the device's copy in 0.6 s.

### LFM3's decode

`decode_fp16.py` decodes the fp16 bundle as `decode.py` decodes the 4-bit one:
4 workers, with synchronization between layer phases, each worker's share of every
projection streaming by DMA a panel of 32 channels at a time and multiplied on
HVX straight from the HMX weight layout (`T.gemm` of a weight-layout B). A
worker owns one KV head of LFM3 with its four query heads and their gates.
Every worker keeps the residual stream in fp32 and adds each branch's whole
output, normed over all of it (the sandwich norm needs the workers' sums of
squares, which they write beside their slices). Projections take their inputs
in fp16. The KV cache is fp16, in HMX's tiles (keys as the transposed weight
operand of q K^T, values as the weight operand of P V). Both kernels bring
its blocks into VTCM by DMA: decode multiplies them on HVX and prefill on
HMX. Both kernels declare it write-through
(`T.annotate_write_through`): each key and value goes back to DDR as it is
written, so that the prefill's many DMA loads of it skip their writeback.

All four kernel factories, the 4-bit LFM2 ones and the FP16 LFM2/LFM3 ones,
enable cooperative resource checkpoints by default. They check for pending
resource requests between layer phases, after each attention KV block, and after
every 16 completed decode LM-head blocks. A yield drains pending DMA and preserves the VTCM state,
including prefetched weights/KV and the running attention or sampling reductions.
Without a request, these points synchronize the workers without releasing
resources. The factories accept `cooperative=False` for controlled comparisons.
Checkpoint placement bounds the work between checks, not a wall-clock response
time; see the [cooperative kernel contract](../../../docs/hexagon_dsl_kernels.md).
The performance figures below were measured before cooperative checkpoints were
enabled. On SA8650 (v73) they changed LFM3-1.7B's pp2048 by +0.5% and its tg128
by -4.5% (#262).

On v79 (`bench.py`, tg128, timed on the phone around the kernel's FastRPC
call), LFM3-1.7B decodes at **16.7 tokens/s, 60.0 ms a token**: 3461.9 MB a
token at 57.7 GB/s, the DMA's top rate. After a chat prompt, its first 64
greedy tokens match the checkpoint's own code (transformers 5.22, fp32) one
for one.

### LFM3's prefill

`prefill_fp16.py` runs a prompt in chunks of 256 rows: a chunk a kernel call,
all of them in one FastRPC call (`Session.pipeline`). The bundle's fp16 tiles
are HMX's weight operand as they are: each worker streams the decode's share
of every projection, a panel of 32 channels a block, and multiplies it by the
whole chunk on HMX, with nothing to dequantize. When an incremental prefill
ends near the context limit, a final chunk whose padded rows would exceed
the KV cache runs its real tokens through the resident decode stages.

- **VTCM.** A chunk's activations stay in VTCM the workers share:
  - the normalized input and the hidden units, which HMX reads;
  - the branch outputs, in fp32, into which the output projections' GEMMs write
    and the FFN's parts add, and which LFM3's sandwich norm normalizes over each
    row before the residual add.

  The residual itself is in DDR, a worker's rows moving by DMA two slots deep.
  Only DMA moves it (`T.annotate_dma_only`), so its transfers skip the cache
  maintenance a DDR buffer the DSP also reads or writes needs.
- **Attention** runs per query head, in blocks of 64 rows against 128 keys at a
  time, with an online softmax in base 2. Blocks of keys and values come from
  the cache into HMX's operands by DMA, a block ahead, with no pack; so do the
  queries, which go to DDR in HMX's activation tiles.
- **The sandwich norm's** row sums of squares come from the output
  projections' GEMMs: each panel's epilogue adds its share, while HVX waits
  for the weights anyway. The residual add then reads each branch output once,
  and squares the new rows for the next norm as it makes them.
- **The last layer's** output projection and FFN feed nothing a prefill leaves
  (the decode runs the prompt's last token), so it skips them.

On v79 (`bench.py`, median of 3, timed on the phone around the kernel's FastRPC
call):

| test | ms | t/s |
|---|---:|---:|
| pp256 | 62.3 | 4109 |
| pp512 | 120.9 | 4233 |
| pp1024 | 246.8 | 4150 |
| pp2048 | 509.5 | 4019 |

A chunk streams 2835 MB of weights: for 1024 tokens, 205 ms of GEMM phases at
55 GB/s, near the DMA's top rate, while HMX's multiplies alone would take
174 ms at 8.1 cycles a 32 x 32 x 32 op. A cycle profile puts the rest of pp1024 in four
places:
- attention, mostly HVX: exp2, the row sums and the output's rescaling (17 ms);
- the residual adds and norms, HVX passes over each chunk's rows (16 ms);
- the barriers (8 ms);
- the embedding, each token's row gathered from the head's tiles as 1024 DMA
  rows of 4 bytes (3.5 ms). Where it takes no DSP process more, the Decoder
  now writes a row-major copy of the embedding when it opens the bundle
  (`decode_fp16.make_embedding`), a token's row one 4 KB transfer: the phase
  alone, 1024 tokens over four workers, went from 3.1 to 0.5 ms (#203), below
  the end-to-end runs' noise of a few ms.

[OPTIMIZATION.md](OPTIMIZATION.md#lfm3-17b-in-fp16) has how each step got
here and what did not work.

After a chat prompt, prefilled, the first 64 greedy tokens still match the
checkpoint's own code.

    python bench.py lfm3.head /data/local/tmp/lfm3.bundle --pp 512,1024 --tg 128

### LFM3 on the device

    python generate.py lfm3.head /data/local/tmp/lfm3.bundle LFM3-1.7B --prompt "What is 17 times 23?"
    python ppl.py lfm3.head /data/local/tmp/lfm3.bundle LFM3-1.7B --text wikitext2_test.txt --windows 16

LFM3's chat template opens the reply with a `<think>` section, which the model
closes before it answers; `--no-think` asks for the answer alone. Greedy, on
v79:

    > What is 17 times 23?
    We need to compute 17 times 23. That's a simple multiplication. 17 * 23. We
    can do 17 * 20 = 340, and 17 * 3 = 51, sum = 391. ...
    Thus final answer: \boxed{391}.</think>To find the product of 17 and 23, we
    can multiply directly:
    ...
    Thus, the result is 391.
    [prompt 18 tokens, prefill 63 ms; 197 tokens, decode 16.7 t/s; 12.96 s in all]

With `--no-think`:

    > Translate to French: The weather is nice today.
    Le temps est beau aujourd'hui.
    [prompt 22 tokens, prefill 63 ms; 7 tokens, decode 16.6 t/s; 1.09 s in all]

The prefill runs whole chunks of 256 rows, so a short prompt takes as long as
256 tokens do.

WikiText-2 perplexity, 16 windows of 1024 tokens (BOS and 1023 tokens of the
text, each window scored token by token):

| | ppl |
|---|---:|
| the reference (`model.py`) in fp32 on the bundle's weights, on the host | 15.8812 |
| the same, each projection's input rounded to fp16 as on the device | 15.8814 |
| the bundle, on the device (`ppl.py`) | 15.8834 |

The device scores every token with the decode (`Decoder.score`). Besides the
fp16 inputs of its projections, its attention multiplies the fp16 KV cache by
queries and probabilities rounded to fp16, which the host reference keeps in
fp32.

### LFM3's long contexts

LFM3-1.7B's checkpoint goes to 262144 positions. Its KV cache is fp16, a run
of rows for each attention layer (`decode_fp16.kv_plan`):
- max_pos rows for each of the 6 full-attention layers;
- a ring of 1024 positions for each of the 5 sliding-window layers, which see
  the last 256, with a pad of 512 rows on either side for the prefill's
  chunks.

`max_pos` must be a multiple of 256, the decode's cache block size.
At 256K positions that is 3 GiB of keys and values, plus 256 MiB of RoPE
tables.

A DSP process has 4 GB of addresses, and the bundle takes 3.3 GiB of them. One
process holds 48K positions (3947 MiB of buffers), but not 64K. Past that,
the Decoder splits the layers into stages, one per DSP process of its session
(`processes="auto"`, `stages.plan_fp16`). The planner checks the actual
buffer requests, including shared mappings, placeholders and scratch,
before opening the session. A fixed process count must also fit. The session
allocates resident buffers largest first, preserving request order on ties.

- Each process maps its stage's slices of the weights, its own KV cache and
  conv state, and the RoPE tables if it attends.
- The last stage maps the head, which runs the LM head. The first embeds the
  token from a row-major copy of the embedding, which it maps instead of the
  head; in one process, the copy maps beside the head up to 10K positions,
  and past them the token's pairs come from the head's tiles
  (`decode_fp16.row_major_embedding`): a process more would cost more than
  the copy saves (pp1024 +1.8%, tg128 +1.7% at 16K).
- Feasible cuts minimize the largest weight, KV and RoPE total. From 64K to 256K that
  is two stages, layers [0, 12) and [12, 24).

A decode step or a prefill chunk goes through the stages in turn
(`Session.pipeline`). Each process caches its own lines, so what crosses
processes goes by DMA:
- the residual, through a buffer only DMA moves;
- the last stage's token, written back to DDR as it is written, which the
  first stage reads.

The VTCM and HMX change hands on the DSP at each turn. A call to the device
may take 600 s, so a long prompt's chunks, and a long generation's steps, go
in calls of at most 128 (`Decoder.CALL_STEPS`).

On v79 (`bench.py`, one run per table entry, timed on the phone around the
FastRPC calls). pp is a prompt of that length from position 0; tg128 is 128
tokens after an untimed prefill of that length. The prefill figures are from
PR #224; the decode figures include the DMA cache loads of #225, on the same
phone:

| positions | processes | pp (#224) | tg128 (#225) |
|---|---:|---:|---:|
| 32768 | 1 | 15.24 s, 2150 t/s | 14.22 t/s |
| 65280 | 2 | 46.2 s, 1412 t/s | 12.84 t/s |
| 130816 | 2 | 172.8 s, 757 t/s | 10.67 t/s |
| 261888 | 2 | 679.5 s, 385 t/s | 7.06 t/s |

In #224's comparison at 32K, two processes against one cost the prefill
nothing measurable (15.22 against 15.24 s). A token took 0.8 ms more (11001
against 10900 ms for 128 tokens); 0.14 ms of that was the VTCM's two handoffs,
which the resource manager zeroes.

The SA8650 Linux board (v73) runs the stages too, as further sessions of its
cDSP that the agent opens by URI. At 65536 positions, over two processes, a
65280-token prompt took 119.4 s (547 t/s), and tg128 after it ran at 8.4 t/s.
At 32K, one process and two gave the same tokens and bitwise-identical logits
(prefill 38.0 against 39.2 s).

The decode reads the full-attention layers' whole cache every token. At 128K
that is 1.6 GB on top of the 3.46 GB of weights, so 11.4 t/s at the DMA's
rate; at 256K it is 3.2 GB, so 8.6 t/s. The
[optimization record](OPTIMIZATION.md#lfm3s-decode-the-kv-cache-by-dma)
describes the cache loads and their measured gain.

`passkey.py` hides a five-digit key at 10% of a filler text and asks for it
at the end. #224 measured:
- At 48K, one process and two give the same reply with the key, `60494`.
  Their last logits are within 0.013 of each other (the prefill's results
  move by an fp16 step with its kernels, #220).
- At 250561 tokens, over two processes, the greedy reply starts with the key:
  `60494    60494The`. The prompt's prefill takes 698 s (359 t/s), and the
  reply decodes at 4.1 t/s.

    python bench.py lfm3.head /data/local/tmp/lfm3.bundle --max-pos 262144 --pp 261888 --tg 0 --runs 1
    python bench.py lfm3.head /data/local/tmp/lfm3.bundle --max-pos 262144 --depth 261888 --pp 0 --tg 128 --runs 1
    python passkey.py lfm3.head /data/local/tmp/lfm3.bundle LFM3-1.7B --max-pos 262144 --tokens 261000
