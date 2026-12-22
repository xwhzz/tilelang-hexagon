# LFM3-1.7B on Hexagon

[LLM examples](../README.md) · [Device commands](#on-the-device) · [Long contexts](#long-contexts) · [Optimization record](optimization.md#lfm3-17b-in-fp16)

Use a local `LiquidAI/LFM3-1.7B` checkpoint
([#179](https://github.com/xwhzz/tilelang-hexagon/issues/179)).
Follow the [Hexagon setup guide](../../../../docs/hexagon_env_setup.md) and
run the commands on the host from `examples/hexagon/llm`.

## Model and fp16 bundle

LFM3-1.7B has 24 layers: 13 short convs of 7 taps, 6 of full attention and 5
of sliding attention over the last 256 positions, each followed by a SwiGLU
FFN of 7680 hidden units. Each branch's output is normed too (sandwich norm),
and each head's attention output is gated by a sigmoid of the layer's input.
[`engine/model/reference.py`](../engine/model/reference.py) matches Liquid AI's implementation (the checkpoint's own code, on
transformers 5): on a 700-token prompt, which spans the sliding window, its
logits are within 1.5e-4 of it (relative 4.5e-6), and every argmax agrees.

Its weights stay unquantized. `convert.py` writes them in fp16, which moves
0.029 % of them, by at most 3e-8; on the bundle's weights, the reference's
logits are within 1.7e-4 of the official ones (relative 5.0e-6).

    python convert.py --model LFM3-1.7B --out lfm3.bundle

The converter uses [`engine/weights/fp16.py`](../engine/weights/fp16.py).
Copy the full `lfm3.bundle` to `/data/local/tmp/lfm3.bundle` on the phone
or substitute its absolute path on the board. The commands below use a
local header copy, `lfm3.head`. The full host bundle works in its place.

    python - <<'PY'
    from engine.weights import bundle

    size = bundle.read_header("lfm3.bundle")["data_offset"]
    with open("lfm3.bundle", "rb") as src, open("lfm3.head", "wb") as dst:
        dst.write(src.read(size))
    PY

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

## On the device

    python bench.py lfm3.head /data/local/tmp/lfm3.bundle --pp 512,1024 --tg 128
    python generate.py lfm3.head /data/local/tmp/lfm3.bundle LFM3-1.7B --prompt "What is 17 times 23?"
    python ppl.py lfm3.head /data/local/tmp/lfm3.bundle LFM3-1.7B --text wikitext2_test.txt --windows 16

`generate.py` streams one token at a time and stops exactly on the
tokenizer's EOS, the template's end-of-turn ID or `--max-new`.
Use `--chunk 16` to restore host chunks. For fixed-length tg128 with
[token events](placements.md#token-streaming), add `--stream-decode` to
the benchmark command. The measurements below use ordinary decode.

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
| the reference (`engine/model/reference.py`) in fp32 on the bundle's weights, on the host | 15.8812 |
| the same, each projection's input rounded to fp16 as on the device | 15.8814 |
| the bundle, on the device (`ppl.py`) | 15.8834 |

The device scores every token with the decode (`Decoder.score`). Besides the
fp16 inputs of its projections, its attention multiplies the fp16 KV cache by
queries and probabilities rounded to fp16, which the host reference keeps in
fp32.

## Decode

[`engine/kernels/lfm/decode_fp16.py`](../engine/kernels/lfm/decode_fp16.py)
uses the same division of work as [LFM2 Q4 decode](lfm2.md#decode).
Four workers synchronize between layer phases. Each worker streams
its share of every projection by DMA, one panel of 32 channels at a
time, and multiplies it on HVX straight from the HMX weight layout
(`T.gemm` of a weight-layout B). Each worker owns one KV head of LFM3
with its four query heads and their gates.
Every worker keeps the residual stream in fp32 and adds each branch's whole
output, normed over all of it (the sandwich norm needs the workers' sums of
squares, which they write beside their slices). Projections take their inputs
in fp16. The KV cache is fp16, in HMX's tiles (keys as the transposed weight
operand of q K^T, values as the weight operand of P V). Both kernels bring
its blocks into VTCM by DMA: decode multiplies them on HVX and prefill on
HMX. Both kernels declare it write-through
(`T.annotate_write_through`): each key and value goes back to DDR as it is
written, so that the prefill's many DMA loads of it skip their writeback.

On v79 (`bench.py`, tg128, timed on the phone around the kernel's FastRPC
call), LFM3-1.7B decodes at **16.7 tokens/s, 60.0 ms a token**: 3461.9 MB a
token at 57.7 GB/s, the DMA's top rate. After a chat prompt, its first 64
greedy tokens match the checkpoint's own code (transformers 5.22, fp32) one
for one.

## Cooperative checkpoints

The LFM2 Q4 and LFM2/LFM3 fp16 decode and prefill factories
enable cooperative resource checkpoints by default. They check for pending
resource requests between layer phases, after each attention KV block, and after
every 16 completed decode LM-head blocks. A yield drains pending DMA and preserves the VTCM state,
including prefetched weights/KV and the running attention or sampling reductions.
Without a request, these points synchronize the workers without releasing
resources. The factories accept `cooperative=False` for controlled comparisons.
Checkpoint placement bounds the work between checks. The
[cooperative kernel contract](../../../../docs/hexagon_dsl_kernels.md)
gives no wall-clock response guarantee.

Unless noted otherwise, the LFM measurements predate these checkpoints.
On SA8650 (v73) they changed LFM3-1.7B's pp2048 by +0.5% and its tg128
by -4.5% (#262).

## Prefill

[`engine/kernels/lfm/prefill_fp16.py`](../engine/kernels/lfm/prefill_fp16.py)
runs a prompt in chunks of 256 rows, one kernel invocation per stage per
chunk. `Session.pipeline` groups up to 128 chunks into one FastRPC call
per process. HMX reads the bundle's fp16 tiles directly.
Each worker streams the decode's share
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
  (`engine.kernels.lfm.decode_fp16.make_embedding`), a token's row one 4 KB transfer: the phase
  alone, 1024 tokens over four workers, went from 3.1 to 0.5 ms (#203), below
  the end-to-end runs' noise of a few ms.

The [optimization record](optimization.md#lfm3-17b-in-fp16) covers the
individual changes and experiments.

After a chat prompt, prefilled, the first 64 greedy tokens still match the
checkpoint's own code.

## Long contexts

LFM3-1.7B's checkpoint goes to 262144 positions. Its KV cache is fp16, a run
of rows for each attention layer (`engine.kernels.common.kv.kv_plan`):
- max_pos rows for each of the 6 full-attention layers;
- a ring of 1024 positions for each of the 5 sliding-window layers, which see
  the last 256, with a pad of 512 rows on either side for the prefill's
  chunks.

For `bench.py` and `generate.py`, `--max-pos` defaults to 4096.
Use a multiple of 256, the decode cache block size. At 256K positions that is 3 GiB of keys and values, plus 256 MiB of RoPE
tables.

On v79 the bundle takes 3.3 GiB of a DSP process's 4 GB address space.
One process holds 48K positions (3947 MiB of buffers). At 64K the
`Decoder` splits the layers into stages, one per DSP process in the Session
(`processes="auto"`, `engine.runtime.stages.plan_fp16`). The planner checks the actual
buffer requests, including shared mappings, placeholders and scratch,
before opening the session. A fixed process count must also fit. The session
allocates resident buffers largest first, preserving request order on ties.

- Each process maps its stage's slices of the weights, its own KV cache and
  conv state, and the RoPE tables if it attends.
- The last stage maps the head, which runs the LM head. The first embeds the
  token from a row-major copy of the embedding, which it maps instead of the
  head; in one process, the copy maps beside the head up to 10K positions,
  and past them the token's pairs come from the head's tiles
  (`engine.runtime.stages.row_major_embedding`): a process more would cost more than
  the copy saves (pp1024 +1.8%, tg128 +1.7% at 16K).
- Feasible cuts minimize the largest weight, KV and RoPE total. From 64K to 256K that
  is two stages, layers [0, 12) and [12, 24).

Each decode step or prefill chunk goes through the stages in turn
(`Session.pipeline`). Each process has its own cache. The stages exchange
the residual through a DMA-only buffer. The last stage writes the token
through to DDR for the first stage to read.

VTCM and HMX change hands on the DSP at each turn. The agent call
timeout defaults to 600 s. The [pipeline runner](../engine/runtime/stages.py)
splits prefill and ordinary decode into calls of at most 128 steps
(`Decoder.CALL_STEPS`). Dynamic generation can use all available token
slots in one call. For long replies approaching the timeout, use
`--chunk 16`. See the [per-target mapping budgets](placements.md#mapping-budgets).

The v79 table uses one `bench.py` run per entry, timed on the phone
around the FastRPC calls. Each pp run starts at position 0. Each tg128
run generates 128 tokens after an untimed prefill at the listed depth.
Prefill results come from #224. Decode results include the DMA cache
loads from #225 on the same phone.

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

On the SA8650 Linux board (v73), the agent opens additional FastRPC
sessions on the same cDSP by URI. At 65536 positions, over two processes, a
65280-token prompt took 119.4 s (547 t/s), and tg128 after it ran at 8.4 t/s.
At 32K, one process and two gave the same tokens and bitwise-identical logits
(prefill 38.0 against 39.2 s).

The decode reads the full-attention layers' whole cache every token. At 128K
that is 1.6 GB on top of the 3.46 GB of weights, so 11.4 t/s at the DMA's
rate; at 256K it is 3.2 GB, so 8.6 t/s. The
[optimization record](optimization.md#lfm3s-decode-the-kv-cache-by-dma)
describes the cache loads and their measured gain.

### Passkey retrieval

`passkey.py` hides a five-digit key at 10% of a filler text and asks for it
at the end. #224 measured:
- At 48K, one process and two give the same reply with the key, `60494`.
  Their last logits are within 0.013 of each other (the prefill's results
  move by an fp16 step with its kernels, #220).
- At 250561 tokens, over two processes, the greedy reply starts with the key:
  `60494    60494The`. The prompt's prefill takes 698 s (359 t/s), and the
  reply decodes at 4.1 t/s.

Run the long-context benchmarks and retrieval test from the same
directory as the [device commands](#on-the-device).

    python bench.py lfm3.head /data/local/tmp/lfm3.bundle --max-pos 262144 --pp 261888 --tg 0 --runs 1
    python bench.py lfm3.head /data/local/tmp/lfm3.bundle --max-pos 262144 --depth 261888 --pp 0 --tg 128 --runs 1
    python passkey.py lfm3.head /data/local/tmp/lfm3.bundle LFM3-1.7B --max-pos 262144 --tokens 261000
