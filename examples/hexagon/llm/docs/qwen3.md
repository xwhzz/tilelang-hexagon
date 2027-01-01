# Qwen3-8B on Hexagon

[LLM examples](../README.md) · [Placements](placements.md) · [Throughput](#measured-throughput) · [Context limits](#context-and-mapping-limits)

We recommend **GPTQ** for Qwen3-8B. It closed **74%** of the
[WikiText-2 perplexity gap](#wikitext-2-perplexity) between round-to-nearest
(RTN) and bf16. Both Q4 bundles use the same format and device kernels.

Use **two resident processes** on a v79 phone for a 4096-position context,
or **one process with streamed KV** for a 32K prompt. On the SA8650 Linux
board, **tensor parallelism** uses both v73 cDSPs for every batch and token.
All placements use the same Q4 bundle. The host tokenizes text. The DSP
runs prefill, decode and sampling.

## Prepare the bundle and header

Follow the [Hexagon setup guide](../../../../docs/hexagon_env_setup.md) for the
target. Run the commands on the host from `examples/hexagon/llm`. Set
`MODEL` to a local `Qwen/Qwen3-8B` checkpoint with `config.json` and the
safetensors shards. The writer needs CPU PyTorch, TileLang and `safetensors`.
For GPTQ, also install `tokenizers` and provide the WikiText-2 training
split as `wikitext2_train.txt`. Choose one packing method.

### GPTQ (recommended)

[`engine/weights/gptq.py`](../engine/weights/gptq.py) calibrates the Q4
projections one layer at a time. This command uses 32 training windows
of 1024 tokens each. The embedding and head keep their int8 RTN weights.

    MODEL=/path/to/Qwen3-8B
    B=qwen3-8b-gptq.bundle
    OMP_NUM_THREADS=3 python quantize.py --model "$MODEL" --device cpu \
        --calib wikitext2_train.txt --samples 32 --bits 4 --group 64 --head-bits 8 --out "$B"

Calibration and packing took **3 h 52 min** on an 8-core CPU-only host
with three OpenMP threads and `CPUQuota=400%`. Peak RSS was 2.84 GB.
Allow about 3.7 GB in a disk-backed `TMPDIR` for the temporary file
and 4.94 GB for the output bundle.

### RTN (quick option)

RTN packs one layer at a time in minutes and needs no calibration text.

    MODEL=/path/to/Qwen3-8B
    B=qwen3-8b-rtn.bundle
    python quantize.py --model "$MODEL" --rtn --out "$B"

### Copy the header

Run this step for the bundle you chose. The example names give
`qwen3-8b-gptq.header` or `qwen3-8b-rtn.header`.

    H="${B%.bundle}.header"
    python - "$B" "$H" <<'PY'
    import sys
    from engine.weights import bundle

    source, header = sys.argv[1:]
    size = bundle.read_header(source)["data_offset"]
    with open(source, "rb") as src, open(header, "wb") as dst:
        dst.write(src.read(size))
    PY

The bundle stores signed 4-bit projections with one fp16 scale per
64 columns. The embedding and untied output head each use int8 weights
with one scale per row. The head has 152064 rows for 151936 tokens.
Sampling and scoring exclude the 128 padding rows.

Copy the **full bundle** to a file readable by the device agent. Set `D` to
that absolute path on the target, for example `/data/local/tmp/qwen3-8b-gptq.bundle`.
Keep the matching header on the host (4096 bytes for this bundle).
The first argument to each device example can also be the full host bundle.
The second is always the device file. Regenerate the header when repacking.

- `bench.py` needs only the header as model input on the host.
- `generate.py` and `ppl.py` also need `tokenizers`, `jinja2` and the
  checkpoint's `tokenizer.json` and `tokenizer_config.json`. Keep
  `chat_template.jinja` and `special_tokens_map.json` if supplied separately.
  The original weight shards are unnecessary after packing.
- Host reference evaluation with `quantize.py --eval` reads the full bundle.

## WikiText-2 perplexity

Each check used the first 16 disjoint windows of 1024 tokens from the
WikiText-2 test split. Qwen3 omits the beginning-of-sequence token,
so each window contributes 1023 targets, or 16368 in total. The
[host Q4 reference](../engine/weights/evaluate.py) uses the device's
decode arithmetic, rounding projection inputs to int16 as the LFM2
[numerical checks](lfm2.md#numerical-checks) describe. On the v79 phone,
`ppl.py` used forced decode on two processes. Dashes indicate unmeasured
device results.

| Model | Weights | Host | v79 phone |
|---|---|---:|---:|
| Qwen3-8B | bf16 (#544) | 9.8812 | — |
| Qwen3-8B | RTN Q4 (#544) | 10.4336 | — |
| Qwen3-8B | GPTQ Q4 before the scale search | **10.0273** | **10.0273** |
| Qwen3-0.6B | bf16 | 21.306 | — |
| Qwen3-0.6B | RTN Q4 | 26.464 | — |
| Qwen3-0.6B | GPTQ Q4 with signed scales | **22.5728** | — |

On 8B, GPTQ raised perplexity by 1.48% over bf16 and RTN by 5.59%.
The phone and host GPTQ scores agree to all four reported decimal places.

For Qwen3-0.6B, both conversions below used the same 32 training
windows and 16 test windows. The earlier GPTQ bundle scored 23.2438
on those test windows.

| Model | Float | GPTQ before | GPTQ with signed scales |
|---|---:|---:|---:|
| Qwen3-0.6B | 21.3064 | 23.2694 | **22.5728** |

Qwen3-0.6B's tied embedding and output head are supported only on the
host. The device kernels require untied weights.

GPTQ changes only the 4-bit codes and scales. The bundle format and kernels
are those of RTN, so throughput is the same. Alternating RTN and GPTQ
sessions (RTN, GPTQ, GPTQ, RTN) measured the same pp512, pp1024 and tg128
on the v79 phone within the run's thermal drift. On the SA8650, tensor-parallel
tg128 alternated between two session-to-session levels for both bundles.

To reproduce the 8B GPTQ scores, use the full bundle on the host for the
first command and the matching header and phone copy for the second.

    D="/data/local/tmp/$B"
    python quantize.py --model "$MODEL" --eval "$B" --text wikitext2_test.txt --windows 16
    python ppl.py "$H" "$D" "$MODEL" --text wikitext2_test.txt --windows 16 --processes 2

## Phone commands (Android, v79)

With every Qwen3 placement, `generate.py` prints the reply as tokens arrive. Decode stops
on the tokenizer's EOS, the template's end-of-turn token (normally the
same `<|im_end|>` on Qwen3) or `--max-new`. Add `--chunk 16` to compare
with host chunks. The summary counts completed decode steps, including
the stop token, which is omitted from `--show-ids` reply IDs.
For tg128 with [token events](placements.md#token-streaming), add
`--stream-decode` to a benchmark command. `--streamed` selects streamed
weights independently of how tokens are delivered.

Use domain 3 and run one command at a time. Set `B`, `H` and `MODEL`
as above. The first run builds and deploys the kernels
and can take several minutes.

    D="/data/local/tmp/$B"
    python generate.py "$H" "$D" "$MODEL" --processes 2 --no-think --show-ids --max-new 32 \
        --prompt "Explain why the sky looks blue during the day in two short paragraphs."

    # Layer split: two resident processes on one cDSP
    python bench.py "$H" "$D" --processes 2 --pp 512,1024 --tg 128

    # Streamed weights: one process, resident KV
    python bench.py "$H" "$D" --streamed --pp 512,1024 --tg 128

    # Streamed weights and KV: one process
    python bench.py "$H" "$D" --streamed-kv --max-pos 33024 --pp 32768 --tg 0 --runs 1
    python bench.py "$H" "$D" --streamed-kv --max-pos 33024 --depth 32768 --pp 0 --tg 128 --runs 1

    # Layer split: the resident comparison at the same depth
    python bench.py "$H" "$D" --processes 3 --max-pos 33024 --depth 32768 --pp 0 --tg 128 --runs 1

At 4096 positions, the layer split puts 18 layers in each process, and
streamed weights use four groups of nine layers with resident KV. See
[layer split and streamed weights](placements.md#layer-split-and-streamed-weights-on-one-cdsp)
for the mapping schedule and the long-context splits.

## Board commands (SA8650 Linux, v73)

In the board environment set `H` to the same host header and `D` to the
bundle's location on the board. Domain 3 is cDSP0 and domain 4 is cDSP1.
Each command opens one process on each cDSP, except the last, which opens two.

    H=qwen3-8b-gptq.header
    D=/path/on/board/qwen3-8b-gptq.bundle

    # Layer split: strict turns across both cDSPs
    python bench.py "$H" "$D" --domains 3,4 --pp 512,1024,2048,4096 --tg 128

    # Overlapped prefill: overlap successive prefill batches across both cDSPs
    python bench.py "$H" "$D" --domains 3,4 --overlap --pp 512,1024,2048,4096 --tg 128

    # Tensor parallel: split every layer across both cDSPs for prefill and decode
    python bench.py "$H" "$D" --domains 3,4 --tensor-parallel --pp 512,1024,2048,4096 --tg 128

    # Tensor parallel on two process pairs, for long contexts
    python bench.py "$H" "$D" --domains 3,4,3,4 --tensor-parallel --max-pos 33024 --depth 32768 --pp 0 --tg 128 --runs 1

[The layer split and overlapped prefill](placements.md#both-cdsps-on-the-board)
both put 18 layers on each cDSP. Overlapped prefill also overlaps
successive prefill batches. Tensor parallel splits every layer across
the two cDSPs for both prefill and decode. Without `--domains`, it opens a
[second pair of processes](placements.md#both-cdsps-on-the-board) when the context needs one.

## Measured throughput

Rates are in tokens/s for one sequence. The TileLang tables below use
the **8B RTN bundle**. The 4096-position results are medians of five
`bench.py` runs on commit `d4342502`. W8A8 prefill used 512 rows per
batch with six workers on the phone and four on the board.

On the v79 phone, we ran RTN, GPTQ, GPTQ and RTN in that order (ABBA).
Differences in pp512, pp1024 and tg128 throughput were within thermal drift.

`ppN` measures prefill of a random N-token prompt. `tg128` measures 128
greedy decode steps starting with token ID 0. Decode starts at position
zero unless `--depth` specifies a prefix. `bench.py` times pipeline execution
and FastRPC on the agent. It excludes setup, tokenization and the host
round trip.

**Snapdragon 8 Elite phone (v79)**

| Placement | Decode depth | pp512 | pp1024 | Prefix prefill | tg128 |
|---|---:|---:|---:|---:|---:|
| Layer split, two processes | 0 | 1758.7 | 1658.2 | — | 13.8 |
| Streamed weights, resident KV | 0 | 1768.4 | 1660.7 | — | 13.7 |
| llama.cpp Q4_0, two virtual sessions | 0 | 1709 | 1582 | — | 10.95 |
| llama.cpp Q4_0, one windowed session | 0 | 1740 | 1569 | — | 10.58 |
| Layer split, three processes (#572) | 16384 | — | — | 558.7 | 8.28 |
| Streamed weights and KV (#572) | 16384 | — | — | 539.2 | 8.26 |
| Layer split, three processes (#566) | 32768 | — | — | 307.5 | 5.85 |
| Streamed weights and KV (#566) | 32768 | — | — | 302.6 | 5.92 |

At 4096 positions, streamed weights used four nine-layer stages. The llama.cpp rows
are five-run `llama-bench` means from build `15fcfc7` with a Q4_0 GGUF,
fp16 KV and a 1024-token microbatch. The weight formats, batch sizes
and timing scopes differ.

The 16K and 32K rows each report one run. Prefix prefill covers the
entire prompt. `tg128` excludes that time and starts at the listed depth.
In the separate 16K correctness check (`--strict`, #572), the layer split
(11/14/11 layers) and streamed KV (5/5/5/5/5/5/6) matched bit for bit on the last 512-row
prefill batch, all 151936 final logits, 216 KV probes and 128 greedy IDs.
At 32K, all 128 greedy IDs agreed (#566).

**SA8650 board (v73), domains 3 and 4**

| Placement | pp512 | pp1024 | pp2048 | pp4096 | tg128 |
|---|---:|---:|---:|---:|---:|
| Layer split, strict turns | 880.6 | 814.4 | 706.3 | 558.1 | 10.5 |
| Overlapped prefill, strict decode | 870.4 | 1021.7 | 1039.8 | 917.0 | 10.6 |
| Tensor parallel | 1390.6 | 1307.3 | 1161.5 | 948.5 | 12.5 |

Board decode varies with the board's state. With the same code, tensor-parallel tg128
ranged from about 10.3 to 12.5 t/s across sessions and reboots, and prefill
moved by a few percent. DSP-side power votes did not change it.

Two process pairs run as fast as one within that variation. Alternating
one, two, two and one pair at 4096 positions gave tg128 of 12.0, 11.1, 11.8
and 10.9 t/s with the GPTQ bundle.

At 33024 positions, with the GPTQ bundle and one run each:

| Placement | pp32768 | tg128 at depth 32768 |
|---|---:|---:|
| Layer split, `--domains 3,4,3,4` | 141.5 | 3.4 |
| Tensor parallel, two pairs | 267.7 | 5.0 |

There is no full-NPU llama.cpp number for this board. Its Hexagon backend
opens only one cDSP per process on this BSP. A split that keeps some layers
on the CPU runs, but far slower.

## Context and mapping limits

`--max-pos` sets the context and token capacity. It defaults to 4096 and
must be a multiple of 256 up to 40960. A 32768-token prefix plus 128 decode
steps needs 33024 positions after alignment.

These **planner limits** use the RTN bundle, fixed placements, token slots
equal to the context capacity and profiling off. Where enabled, W8A8
prefill uses 512 rows and four workers. Each row gives the last capacity
that fits and the next one the planner rejects.
Actual device memory, driver reservations and fragmentation can reduce the
usable context.

| Target and fixed placement | Last fit | First rejection |
|---|---:|---:|
| Phone, layer split, two processes | 22016 | 22272 |
| Board, layer split, two processes on domains 3,4 or 3,3 | 16896 | 17152 |
| Board, overlapped prefill | 16640 | 16896 |
| Board, tensor parallel with prefill | 16896 | 17152 |
| Board, tensor parallel, decode only (`--no-w8a8`) | 17152 | 17408 |
| Board, tensor parallel on two pairs, `--domains 3,4,3,4` | 40960 | — |

The other tensor-parallel rows fix `--domains 3,4`. 40960 is the kernels' own limit. Without a fixed process count
or domain list, tensor parallel can add a second process pair and the layer
split can add a process.
At 20480 positions the planner selects 11/14/11 on v73 and 18/18 on v79.
At 33024 positions, `--streamed-kv` uses nine four-layer stages on
v79 and eight stages alternating four and five layers on v73.

The 36 full-attention layers keep fp16 keys and values for every
position, 144 KiB per position in total. At 33024 positions allow about
9.2 GiB for allocations, plus runtime headroom. Streaming reduces the
peak mapped at once. See the [per-target budgets](placements.md#mapping-budgets)
and [pipeline step counts](placements.md#kernel-invocations-pipeline-steps-and-agent-calls).

## Prefill options and scoring

W8A8 prefill defaults to 512 rows with six workers on v79 and four on v73.
Use `--workers 4` for a smaller grid on v79. A 1024-row batch uses four
workers on either target. To use forced decode for the prompt, pass
`--no-w8a8` or `--prefill-rows none` (`w8a8=False` or `prefill_rows=None`).
Overlap requires W8A8. `ppl.py` always uses [forced decode](#wikitext-2-perplexity).

For a phone run with a local WikiText-2 test file, the first command
scores one window. The second profiles prefill on a synthetic prompt.

    python ppl.py "$H" "$D" "$MODEL" --text wikitext2_test.txt --windows 1 --processes 2
    python bench.py "$H" "$D" --processes 2 --pp 1024 --tg 0 --prefill-rows 1024 --profile-prefill

The host reference `engine.weights.evaluate.StreamedW8A8Model` converts one layer at a time and
uses the SDK simulator for binary16 math tables. The fast half sigmoid
returns +0 where the exact value is below the smallest normal binary16, so
a very negative gate adds nothing to SwiGLU, whatever its up value.

    python quantize.py --model "$MODEL" --eval "$B" \
        --text wikitext2_test.txt --windows 1 --w8a8 --arch v79

For the host decode reference, omit `--w8a8`.

## Kernel details

### W8A8 prefill

The [prefill kernel](../engine/kernels/qwen3/prefill_w8a8.py) runs one
batch per step. [`engine/kernels/common/profile_prefill.py`](../engine/kernels/common/profile_prefill.py)
defines the phase counters.

In the layer-split placements the first prefill stage embeds. The stages
pass a DMA-only fp32 residual `[tb, dim]` for the batch. The last stage
stops before the output head. Each worker keeps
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

### Q4 decode

`engine.kernels.make_decode(c, shapes, max_pos, max_tokens, layers)` selects the
Qwen3 kernel for untied Q4 bundles with full attention and 128-wide heads.
Pass the whole bundle's tensor shapes and a contiguous layer range. Omitting
the range builds a single stage for all layers. `engine.runtime.stages.open_qwen3`
binds one decode kernel per role (first, middle, last or single) for
`Session.pipeline`. Prefill stages with the same role and layer count
share a kernel, as do the two ranks of a tensor-parallel pair. Decode can also share a role across different lengths.
All FULL layers in a stage run in one loop. Each worker prefetches the next
layer's QKV blocks while finishing the current layer, switching to the head
on the last layer of the last stage.

In [`engine/kernels/qwen3/decode_q4.py`](../engine/kernels/qwen3/decode_q4.py),
each strict-turn stage takes `BUNDLE_ARGS` in order. Use `stage_shapes`
for local extents and slice each entry of `STACKS` on the layer axis,
including the scales. Supply `engine.kernels.common.rope.rope_tables`
and the stage's own tiled K and V, each logically `[kv_heads, len(layers) * max_pos, 128]`. For a direct call, use
`Session.of_lowered([decode_q4.lower_stage(func)])` with
`from engine.kernels.qwen3 import decode_q4`. This gives Session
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

See [streamed KV retirement](placements.md#layer-split-and-streamed-weights-on-one-cdsp) for
the tiles written by each token.

### Tensor-parallel kernels

For tensor-parallel prefill, each rank embeds the rows it owns and converts
its half of each projection once per batch. On 8B this takes 736 panels per
rank per layer. Both ranks write directly to disjoint columns of two DMA-only
buffers. Attention and SwiGLU use fp16 `[tb, max(dim, ff)]`. The O and down
residuals use fp32 `[tb, dim]`. After each barrier the next input pack reads
full rows with DMA lookahead. Alternating the buffers puts a barrier between
each read and the next overwrite. Partial down sums and queries stay local.
With `--profile-prefill` the first four workers belong to domain 3 and the
next four to domain 4. The maximum includes time waiting for the other rank.

With two process pairs each pair runs a contiguous layer range. Only the
first pair embeds, and only the last reads the head. The first pair's last
exchange leaves the residual in the shared `[tb, dim]` buffer for prefill
or in `x` for decode, and the second pair reads it by DMA after both
members have joined.

For tensor-parallel decode both members share one kernel. `GANG_ARGS` replaces
`xs` with the resident control page passed to `Session.pipeline`. The rank
precedes the four step scalars. Each member keeps all K slices of its rows
and caches only its own KV heads. The vocabulary owner broadcasts the
embedding. Workers gather attention outputs, the post-attention residual,
SwiGLU outputs and the final residual by DMA in every layer. Each exchange
finishes its writes before worker zero enters the cross-cDSP barrier between
two local grid checkpoints. One final exchange publishes logits and proposals
in vocabulary order. Rank zero scores or writes the next token before the
pipeline joins the members. With two pairs this is rank zero of the last
pair. Only real logits are returned to the caller.

## Tensor-parallel decode profile

This command profiles one tensor-parallel generation run on the board.

    python bench.py "$H" "$D" --tensor-parallel \
        --profile-decode --pp 0 --tg 128 --runs 1

The tables show mean pcycles per token in the last run, summed over layers.
Read each rank's worker-zero timeline separately. The barrier column includes
arrival skew. Other workers wait for that leader at the second local grid sync.
Weight wait measures explicit waits in the projection and head streams.
Exchange DMA includes outstanding weights drained there and the embedding
owner's row lookup and conversion. KV work and any pending loads drained by
attention count toward the attention phase. The head includes its final norm,
logits and token selection. Read all worker counters from
`Decoder.decode_profile(n)` as `[rank, step, worker, phase, field]`. With two
process pairs, each rank sums the pairs. The time a pair waits for its turn is not
included, and `embed` also counts the second pair's load of the residual.
[`engine/kernels/common/profile_decode.py`](../engine/kernels/common/profile_decode.py)
defines the fields. Time throughput with profiling disabled to exclude
the cost of timer reads.

For Qwen3-8B Q4 on SA8650, each tensor-parallel leader averaged about 120 million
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
schedule. All greedy IDs matched. Tensor parallel keeps the original schedule.
