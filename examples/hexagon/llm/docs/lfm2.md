# LFM2-1.2B on Hexagon

[LLM examples](../README.md) · [Device commands](#on-the-device) · [W8A8 prefill](#token-batch-w8a8-prefill) · [Optimization record](optimization.md)

The example runs `LiquidAI/LFM2-1.2B` at batch 1 on the v79 cDSP.
LFM2.5-1.2B uses the same architecture. The host handles text and the
DSP runs the model, including sampling. Follow the [Hexagon setup guide](../../../../docs/hexagon_env_setup.md)
and run these commands on the host from `examples/hexagon/llm`.

## Weights

Use a local checkpoint directory with the config, safetensors and
tokenizer files. By default `quantize.py` uses WikiText-2 training text
for GPTQ and test text for evaluation. Use `--calib` and `--text` to
supply local files.

    python quantize.py --model LFM2-1.2B --out lfm2.bundle
    python quantize.py --model LFM2-1.2B --eval lfm2.bundle

Projections are 4-bit, with an fp16 scale per 64 columns (GPTQ, layer by
layer). The tied embedding and LM head are 8-bit, one scale per row. Each
projection's input is rounded to int16 with one scale per row, as on the
device. On the first 16 WikiText-2 test windows of 1024 tokens, the host
reference gave the following perplexities with 64 training windows for
GPTQ calibration.

| Model | Float | GPTQ before | GPTQ with signed scales |
|---|---:|---:|---:|
| LFM2-1.2B | 15.2902 | 15.7410 | **15.4388** |

The following host and device results used 40 windows of 1024 tokens
and a bundle packed before the scale search.

| | ppl |
|---|---:|
| bf16 | 16.29 |
| bundle, device arithmetic (`quantize.py --eval`) | 16.683 |
| bundle, on the device (`ppl.py`) | 16.684 |

`ppl.py` scores the same windows on the device, with the decode, every token
forced (`Decoder.score`).

The bundle streams 685.2 MB (10^6 bytes) per token, of 819.8 MB on disk (the
embedding is read one row a token).

A projection is stored in slices of 2048 columns, so `ffn.w2` [2048, 8192] is
four [2048, 2048] slices, and every block that a worker streams, 128 rows of a
slice, is one contiguous 128 KB with its 8 KB of scales.

[`engine/weights/q4.py`](../engine/weights/q4.py) packs the tensors and
[`engine/weights/bundle.py`](../engine/weights/bundle.py) writes the header
and data. For an unquantized LFM2 bundle use `convert.py` and the
[fp16 kernels shared with LFM3](lfm3.md#decode).

## On the device

Copy the full bundle to the phone. For a Linux board reached over SSH,
use `scp` to copy it to the board and pass that path as the second argument.

    adb push lfm2.bundle /data/local/tmp/lfm2.bundle
    python generate.py lfm2.bundle /data/local/tmp/lfm2.bundle LFM2-1.2B --prompt "What is 17 times 23?"
    python bench.py lfm2.bundle /data/local/tmp/lfm2.bundle --pp 512,1024 --tg 128
    python ppl.py lfm2.bundle /data/local/tmp/lfm2.bundle LFM2-1.2B --text wikitext2_test.txt

The device reads the tensors from its copy. The first argument can also
be a [header copy](qwen3.md#prepare-the-bundle-and-header) containing the
first `data_offset` bytes. Read the offset with `engine.weights.bundle.read_header`.

`generate.py` uses [`engine/model/text.py`](../engine/model/text.py) to
render the chat template and tokenize on the host. This requires
`tokenizers` and `jinja2`. The DSP prefills the prompt and sends each
sampled token as it is produced. It stops at EOS, the template's
end-of-turn ID or `--max-new`. The CLI hides a stop ID but counts its
decode step. Use `--temperature` and `--seed` to sample. Use `--chunk 16`
to select the plain kernel and check for stops on the host after each
chunk. A bare `--chunk` also selects 16.

Interactive `--chat` prefills the full conversation on each turn. Add
`--reuse-prefix` to reuse tokens already consumed by the DSP. After a
streamed turn these are the prompt and all predictions except the last.
If the template changes the prefix or a host chunk ran past EOS, the
decoder can restore the prior prompt's convolution checkpoint or replay
the conversation. When both routes run one prefill tile, resuming partway
through it can take longer on the DSP because the suffix reads earlier keys
and values. The first token can still arrive sooner because restoring a device
checkpoint avoids uploading zeroed convolution state. Skipping a whole tile
can reduce both times. Changing where prefill and decode meet can also change
rounding and produce a different reply with the same sampling seed. Each
`--prompt` starts fresh.

### Limits

LFM2 Q4 runs in one process (`--processes auto` or `--processes 1`).
`--max-pos` defaults to 4096. Use a multiple of 128 for W8A8 prefill or
64 for the Q4 prefill and forced decode. The prompt and reply must fit
the context. [`engine/runtime/placement.py`](../engine/runtime/placement.py)
checks these options. The fp16 path can [split layers across processes](placements.md).

### Greedy replies on v79

These examples used the earlier host chunks.

    > What is 17 times 23?
    To find the product of 17 and 23, we can use the standard multiplication
    method or leverage the distributive property of multiplication over addition.
    ...
    Therefore, 17 times 23 is 391.
    [prompt 17 tokens, prefill 21 ms; 105 tokens, decode 80.8 t/s; 1.59 s in all]

    > Translate to French: The weather is nice today.
    Le temps est agréable aujourd'hui.
    ...

### Benchmark results

These v79 measurements use the [4-bit prefill](#prefill) (`--no-w8a8`).
The [W8A8 prefill](#token-batch-w8a8-prefill) is now the default for
group-64 Q4 bundles. `bench.py` reports the median of 5 runs. Each run
times one kernel call on the phone, including FastRPC overhead. The
timer excludes tokenization and the round trip to the host.

| test | ms | t/s |
|---|---:|---:|
| pp128 | 21.0 | 6101 |
| pp512 | 86.6 | 5915 |
| pp1024 | 176.2 | 5813 |
| tg128 | 1597.1 | 80.1 |

On the same chip, [Liquid AI's model
card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) gives NexaML on
the NPU 4391 t/s prefill and 82 t/s decode for LFM2.5-1.2B (LFM2-1.2B's
architecture, other weights), with a 1K-token prompt and 100 new tokens,
without saying how they are timed. On this phone, nexa's demo app decodes at
65-68 t/s and prefills a 40-token prompt at 1.1-1.5k t/s. llama.cpp's
Hexagon backend (Q4_0, `llama-bench -p 512,1024 -n 0 -ngl 99 --device HTP0`)
runs pp512 at 9365-9418 t/s and pp1024 at 8999-9007 t/s with its integer HMX
matmuls (`GGML_HEXAGON_MM_SELECT=3`).

## Decode

[`engine/runtime/decoder.py`](../engine/runtime/decoder.py) binds the
[Q4 decode kernel](../engine/kernels/lfm/decode_q4.py). The four workers
stream weights through [`engine/kernels/common/stream.py`](../engine/kernels/common/stream.py).
The LFM figures predate [cooperative checkpoints](lfm3.md#cooperative-checkpoints)
unless noted otherwise.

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
resident buffer of its own (`engine.weights.bundle.load`).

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

### Streaming from the Q4 token loop

Open `Decoder(path, device_path, stream_q4=True)` for token events. Each
Session compiles one decode variant. The plain default is the reference
path for `ppl.py`, `passkey.py` and `bench.py`. Compare fixed-length tg
with and without `--stream-decode` to include event delivery with EOS
disabled.

    from contextlib import closing
    from engine.runtime.decoder import Decoder

    decoder = Decoder(path, device_path, stream_q4=True)
    try:
        with closing(decoder.stream(prompt, 64, stop_tokens=[decoder.c.eos])) as reply:
            for token_ids in reply:
                print(token_ids[0])
    finally:
        decoder.close()

Each list includes one ID, including a matching stop ID. Exhausting the
generator records the consumed prefix for `reuse=True`. Closing early
requests cancellation, joins the worker and discards that prefix. On a
streaming Decoder, `run`, `score` and fixed-length `generate` also use
the dynamic pipeline, with an empty stop table. An explicit `chunk`
groups the results and checks stops on the host. A plain Decoder uses
16-token chunks by default.

The low-level [LFM2 Q4 helper](../engine/runtime/lfm_q4.py) supports
`open_q4(..., stream=True)`. The default keeps the direct decode call.
For streaming, write the forced IDs to `bufs["tokens"]` and the inverse
temperature (zero for greedy) and seed to `bufs["sampling"]` as usual.
Then call

    ids, consumed, result = lfm_q4.run_stream(session, bufs, pos0, n, n_forced, stops=[c.eos], on_token=callback)

The helper binds up to eight stop IDs, padded with `-1`, between `sampling`
and `pos0`. One dynamic pipeline step on process 0 runs up to `n` decode
steps. Worker zero emits each sampled ID with tag 0, including a matching
stop. Forced IDs produce scores and never trigger a stop. A truthy
`callback(id)` requests cancellation. Tokens sampled before the DSP sees
the request still reach the callback and count toward the result.

Use `consumed = n_forced - 1 + len(ids)` to advance the KV and convolution
state position. The final sampled ID has been emitted and has yet to be
consumed. `result.steps` counts the single pipeline step. The workers agree
on the exit at a grid checkpoint and drain the speculative weight transfers
before returning. The cooperative variant moves its sampling checkpoint
to this decision, keeping the checkpoint count unchanged.

## Prefill

With a group-64 Q4 bundle, `Decoder` defaults to the
[token-batch W8A8 kernel](#token-batch-w8a8-prefill). It uses the DSP's
worker capacity (`Session.worker_capacity`), 6 on the v79 phone and 4 on
the v73 board. Use `--no-w8a8` (`w8a8=False`) for 4-bit prefill, or
`--w8a8` (`w8a8=True`) to require W8A8 and fail on an incompatible
bundle. The fp16 bundle has its [own prefill](lfm3.md#prefill).
`prefill_rows=None` runs prompts through decode.

The [4-bit prefill kernel](../engine/kernels/lfm/prefill_q4.py) processes
the prompt in chunks of 128 rows on HMX, all in one kernel call.
`Decoder.generate` leaves the last prompt token for the first decode step.
The four workers keep the same projection slices as in decode. They share
VTCM (`global.vtcm`) for the residual, normalized GEMM inputs and the
GEMM outputs or part of the FFN's hidden units.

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

Each prompt below took one kernel call on v79. The phone timed the FastRPC call.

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
`bench.py`, prefill with the layer-major integer kernel ([`engine/kernels/lfm/prefill_w8a8.py`](../engine/kernels/lfm/prefill_w8a8.py))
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

[`engine/weights/w8a8.py`](../engine/weights/w8a8.py) checks the bundle
with `validate_q4` and supplies NumPy reference maps.

## Numerical checks

For the Q4 bundle, [`BundleModel`](../engine/weights/evaluate.py) rounds projection inputs to int16 with one
scale per row and evaluates the dequantized weights in fp32. Its rounding,
`quantize_int16`, takes the decode kernels' steps in fp32: the multiplier
32767 / amax, the product, then a half away from zero, so a product at
exactly k + 0.5 rounds away from zero. v73 decodes compute the same codes.
On v79 the product and the sum are qfloat, which gives the same codes unless
the compiler copies a product to another register before the sum. Then a
product that fp32 rounds up to k + 0.5 rounds toward zero instead. The v79
LFM2 decode copies some of its products and the Qwen3 decode none. The HMX prefill
rounds its activation and weight operands to fp16 and also uses fp16
intermediates for softmax and SwiGLU. Rounding differences between these
arithmetic paths can accumulate across layers and affect their logits.

[`engine/model/tiny.py`](../engine/model/tiny.py) creates random fp32 weights.
[`engine/weights/tiny_q4.py`](../engine/weights/tiny_q4.py) builds RTN
fixtures for LFM2 and Qwen3. The LFM2 device tests in
`testing/python/hexagon/` use separate references for decode and prefill.

- [`test_decode_matches_the_reference`](../../../../testing/python/hexagon/test_tilelang_hexagon_llm_lfm_decode.py)
  checks greedy tokens and final logits
  against `BundleModel`, with `rtol=1e-3` and an absolute tolerance of
  `1e-3 * max(abs(reference_logits))`.
- [`test_prefill_matches_the_reference`](../../../../testing/python/hexagon/test_tilelang_hexagon_llm_lfm_prefill.py)
  checks the 4-bit prefill's
  (`w8a8=False`) valid KV entries and convolution state against the plain `Model` using the bundle's dequantized weights, with
  `max(abs(actual - reference)) / max(abs(reference)) < 5e-3`, then checks
  continuation tokens against `BundleModel`.
- The WikiText-2 comparison above scores forced tokens through decode.
  `ppl.py` constructs its decoder with `prefill_rows=None`.
