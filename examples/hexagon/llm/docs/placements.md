# Model placement on Hexagon

[LLM examples](../README.md) · [Qwen3 commands](qwen3.md#phone-commands-android-v79) · [LFM2-MoE placements](lfm2_moe.md#placements) · [LFM3 long contexts](lfm3.md#long-contexts)

A process is a FastRPC session on one cDSP. A stage describes the work a
process or group of processes performs in one pipeline step. These can
differ in number. For example, a single process can run four Qwen3 stages
in sequence, or two processes can run one stage together.

## Choosing a placement

| Model and target | Options | Execution |
|---|---|---|
| LFM2 Q4 | `--processes auto` or `--processes 1` | One resident process, all layers in a kernel |
| LFM2 or LFM3 fp16 | `--processes auto` or a fixed count | Resident layer ranges in strict order |
| Qwen3 layer split, one cDSP | `--processes auto` or a fixed count | One resident process per layer range |
| Qwen3 streamed weights, one cDSP | `--streamed` or `--streamed-kv` | One process, several stages |
| Qwen3 layer split, both cDSPs | `--domains 3,4` | Two resident stages in strict order |
| Qwen3 overlapped prefill, both cDSPs | `--domains 3,4 --overlap` | Overlap successive W8A8 prefill batches |
| Qwen3 tensor parallel, both cDSPs | `--tensor-parallel` | Split every layer across two ranks, on one or two process pairs |
| LFM2-MoE layer split, one cDSP | `--processes auto` or a fixed count | One resident process per layer range |
| LFM2-MoE streamed weights, one cDSP | `--streamed` | One process, several stages, resident KV |
| LFM2-MoE layer split, both cDSPs | `--domains 3,4` | Two resident stages in strict order |
| LFM2-MoE tensor parallel, both cDSPs | `--tensor-parallel` | Split every layer across two ranks, on one or two process pairs; prompts run through forced decode |

The phone uses domain 3. The SA8650 Linux board has cDSP0 (domain 3)
and cDSP1 (domain 4). For Qwen3 and LFM2-MoE, `--domains` lists one ID
per process in order. Repeating an ID puts multiple processes on that cDSP.
A fixed `--processes` count must match the length of the list.

`generate.py` and `bench.py` accept the same placement options.
`ppl.py` uses forced decode, so it cannot overlap prefill. In Python,
pass the corresponding keywords to
[`Decoder`](../engine/runtime/decoder.py), for example `processes=2`,
`streamed=True`, `streamed_kv=True`, `domains=[3, 4]`, `overlap=True`
or `tensor_parallel=True`. The domain and weight streaming options, overlap
and tensor parallelism require an untied Qwen3 Q4 bundle. An LFM2-MoE
bundle takes the domains, tensor parallelism and weight streaming, with resident KV
([LFM2-MoE placements](lfm2_moe.md#placements)).

## Layer split and streamed weights on one cDSP

On the v79 phone, the **layer split** divides Qwen3-8B's 36 layers into
contiguous stages. One process holds each stage's weights and KV. The default
`--processes auto` chooses the fewest resident processes that fit.
At 4096 positions the split is 18/18.
At 32768 and 33024 it is 11/14/11. Stages take strict turns.

With **streamed weights**, one process keeps only the current and next
stages' weights mapped.
`--streamed` keeps KV resident when it fits (four stages of nine layers
at 4096 positions with 512-row prefill). Otherwise K and V follow the
weights. `--streamed-kv` forces both to stream even at short contexts.
With 512-row prefill at 33024 positions
this gives nine stages of four layers. Both modes keep the embedding,
head, RoPE tables and scratch resident.

With streamed KV, v79 decode reads the prefix by DMA. The new token's
cached stores fall in one 32-position tile per K head and V panel of
each local layer. The kernel declares these tiles for flush and
invalidation before unmapping. Prefill retains
[whole-buffer maintenance](../../../../docs/hexagon_backend.md#cache-maintenance-at-retirement).

## Both cDSPs on the board

For Qwen3-8B at 4096 positions, the **layer split** runs the first 18
layers on domain 3, then the last 18 on domain 4.
**Overlapped prefill** uses the same split. Domain 3 can start batch *k+1* while domain 4
finishes batch *k*. Two DMA-only residual slots alternate. Domain 3 waits
for the consumer of batch *k* before reusing its slot for *k+2*. A single
batch and all decode tokens still run in strict turns.

**Tensor parallel** runs gang stages with two members. Each cDSP holds half the
output rows of each projection, half the KV heads with their query groups,
and half the vocabulary for embedding and classification. The two ranks
exchange vectors within each layer.

One process pair runs all layers in one gang. When a process cannot map
its half of the model and KV, two pairs split the layers as well. Processes
0 and 1 run the first range on domains 3 and 4, then processes 2 and 3
run the rest. The pairs take strict turns within each token and each
prefill batch, so both cDSPs always work on the same layer. The first
pair holds the embedding and the last pair the final norm and head. The
cut balances these endpoints with the layers. The last exchange of the
first pair leaves the complete residual in a DMA-only buffer, which the
second pair reads.

- `--tensor-parallel` alone, or with `--processes auto`, takes the fewest
  pairs that fit. Qwen3-8B uses one pair at 4096 positions and two at 32768.
  LFM2-8B-A1B uses one pair at 4096 positions.
- `--processes 2` or `4` fixes the number of processes, as do
  `--domains 3,4` and `--domains 3,4,3,4`.
- Two pairs are the limit. A probe with four processes on each cDSP hung
  both cDSPs.
- LFM2-MoE also halves each expert and the conv state. It has
  [no batched prefill](lfm2_moe.md#tensor-parallel-decode) on this
  placement yet.

Overlapped prefill requires two resident processes on domains 3 and 4.
It cannot be combined with tensor parallelism, nor either of them with
weight streaming.

See the [board commands](qwen3.md#board-commands-sa8650-linux-v73)
and the [gang and ring protocol](../../../../docs/hexagon_backend.md#gang-stages-and-overlapped-steps-on-sa8650).

## Mapping budgets

[`engine/runtime/placement.py`](../engine/runtime/placement.py) checks the
model, target and options. [`engine/runtime/stages.py`](../engine/runtime/stages.py)
plans layer ranges, buffers and execution. With `--processes auto`, the
resident planners choose the fewest processes that fit. The runtime
allocates resident buffers largest first.

The Qwen3 and fp16 planners check each candidate split before opening a
Session. They charge whole 4 KiB pages for the weights, KV, scratch,
temporary allocations and control pages. Shared buffers count in each
process that maps them. The plans include the Session's lazy 64 KiB
dynamic scheduling page on each process and a 32-byte stop table
on the process running the control stage. With streamed weights, the peak
includes the largest adjacent pair of stages, including the last-to-first
transition.

- Each DSP process has a **3960 MiB** virtual address budget.
- On v73, every placement also has a **3584 MiB** total IOVA allowance
  per FastRPC session. The planner assumes one I/O virtual address bank
  per session even for two processes on one cDSP. The Linux recycler
  separately limits outstanding streamed registrations to **3072 MiB**
  per domain by default.
- On v79, streaming writable KV lowers the **total** mapping budget to
  **3072 MiB**. For Qwen3-8B at 33024 positions with streamed KV, the plan budgets 1,300,291,584 resident bytes
  and 1,902,387,200 streamed bytes. Only the latter is the Session's
  `streamed_budget`. Streaming weights alone keeps the 3960 MiB limit.

Streaming changes which buffers are mapped. The full weights and cache
still occupy device memory. Qwen3-8B's 36 full-attention layers keep fp16 keys
and values for every position (144 KiB per position in total). Allow
about 9.2 GiB for allocations at 33024 positions, plus runtime headroom.

Prefer resident stages on the board. [Recycling IOVA on Linux v73](../../../../docs/hexagon_backend.md#sa8650-iova-recycling)
cost about 80 µs/MiB to release a mapping on this BSP. A 4576 MiB synthetic
workload took 273.5 ms/step with prefetch, against a 90.5 ms scaled
resident estimate (#546).

See the [Qwen3 context limits](qwen3.md#context-and-mapping-limits)
and the [LFM3 stage splits](lfm3.md#long-contexts).

## Kernel invocations, pipeline steps and agent calls

- A **kernel invocation** runs one stage member on one process.
- A **pipeline step** covers all stages for one prefill batch or one decode
  token on Qwen3, LFM2-MoE and LFM fp16. With 512-row batches, pp1024 takes
  two steps. LFM2 Q4 runs the entire decode loop inside one kernel invocation.
- An **agent call** sends one [`Session.pipeline` schedule](../../../../docs/hexagon_backend.md#pipeline-steps-and-turns).
  Ordinary calls send up to 128 steps at once. The agent issues one
  pipeline FastRPC per participating process for the entire schedule.

| One tg128 agent call at 4096 positions | Steps | Ordinary invocations | Invocations with token events | Pipeline FastRPCs |
|---|---:|---:|---:|---:|
| Layer split or overlapped prefill, two stages | 128 | 256 | 384 | 2 |
| Streamed weights, four stages in one process | 128 | 512 | 640 | 1 |
| Tensor parallel, two concurrent members of one gang | 128 | 256 | 384 | 2 |
| Tensor parallel, two pairs, a gang each | 128 | 512 | 640 | 4 |

`engine.runtime.stages.run_pipeline` continues longer ordinary runs with
`Session.STEP + s0` and sums the agent times. On staged models, prefill,
forced scoring and the default `bench.py` run use this path. LFM2 Q4
tg128 uses one direct invocation by default, or one dynamic pipeline
step with one invocation for `--stream-decode`.

## Token streaming

`generate.py` prefills all but the last prompt token, then feeds that
token to decode. On every Qwen3 and LFM2-MoE placement and on LFM fp16, a final control stage
reads each prediction by DMA, emits a token event and stops on EOS, the
template's end-of-turn ID or the requested count. Forced prompt tokens
produce no events. The stage runs on the head's process. With tensor
parallelism this is rank 0 of the last pair, after both members finish. Decode always uses strict turns.

On [LFM2 Q4](lfm2.md#streaming-from-the-q4-token-loop), the kernel emits
tokens and checks stops inside its own loop. One dynamic pipeline step
covers a whole token window. `generate.py` selects this variant by default.
In Python, open `Decoder(..., stream_q4=True)` to select it. A plain
LFM2 Q4 Decoder defaults to 16-token chunks. Each Session has one decode
variant.

`Decoder.stream(prompt, n_new, stop_tokens=[eos])` yields singleton lists
including the stopping token. The CLI hides this token. Python callers
can supply up to eight vocabulary IDs. Omitting them requests exactly
`n_new` predictions. A dynamic call can fill the available token slots,
including one input slot for the previous prediction. A longer request
continues with that prediction in slot zero of the next call.

Finish or close the generator before using the same Decoder again.
On early close the next callback requests cancellation and the generator
joins its worker. Already admitted work may finish. The next chat turn
starts fresh after an interrupted call. With `--chat --reuse-prefix`,
a completed turn retains the prompt and all predictions except the last,
which has yet to be fed back. If the template changes the prefix, the
decoder restores a compatible prompt checkpoint or starts over.

Use `generate.py --chunk 16` or `Decoder.stream(..., chunk=16)` to check
stop IDs on the host after each chunk. Up to 15 extra steps can run.
`--chunk` opens the plain LFM2 Q4 kernel. Passing `chunk` to an already
open Decoder keeps its kernel. For very long requests, choose a chunk size
that fits the Session's 600 s call timeout. Token events do not extend it.

`bench.py --stream-decode` measures a fixed number of steps with events
and no stop IDs on all three model families. Agent time includes the event
drain and excludes prompt preparation, the host round trip and printing.
Token events are independent of `--streamed` and `--streamed-kv`, which
only control the weight and KV mappings.
