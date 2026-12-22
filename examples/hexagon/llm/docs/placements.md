# Model placement on Hexagon

[LLM examples](../README.md) · [Qwen3 commands](qwen3.md#phone-commands-android-v79) · [LFM3 long contexts](lfm3.md#long-contexts)

A process is a FastRPC session on one cDSP. A stage describes the work a
process or group of processes performs in one pipeline step. These can
differ in number. For example, a single process can run four Qwen3 stages
in sequence, or two processes can run one stage together.

## Choosing a placement

| Model and target | Options | Execution |
|---|---|---|
| LFM2 Q4 | `--processes auto` or `--processes 1` | One resident process, all layers in a kernel |
| LFM2 or LFM3 fp16 | `--processes auto` or a fixed count | Resident layer ranges in strict order |
| Qwen3 P1, one cDSP | `--processes auto` or a fixed count | One resident process per layer range |
| Qwen3 P2, one cDSP | `--streamed` or `--streamed-kv` | One process, several stages |
| Qwen3 P1, both cDSPs | `--domains 3,4` | Two resident stages in strict order |
| Qwen3 P3, both cDSPs | `--domains 3,4 --overlap` | Overlap successive W8A8 prefill batches |
| Qwen3 P4, both cDSPs | `--domains 3,4 --tensor-parallel` | Split every layer across two ranks |

The phone uses domain 3. The SA8650 Linux board has cDSP0 (domain 3)
and cDSP1 (domain 4). For Qwen3, `--domains` lists one ID per process
in order. Repeating an ID puts multiple processes on that cDSP.
A fixed `--processes` count must match the length of the list.

`generate.py` and `bench.py` accept the same placement options.
`ppl.py` uses forced decode, so it cannot overlap prefill. In Python,
pass the corresponding keywords to
[`Decoder`](../engine/runtime/decoder.py), for example `processes=2`,
`streamed=True`, `streamed_kv=True`, `domains=[3, 4]`, `overlap=True`
or `tensor_parallel=True`. The domain and streaming options, overlap
and tensor parallelism require an untied Qwen3 Q4 bundle.

## P1 and P2 on one cDSP

On the v79 phone, **P1** splits Qwen3-8B's 36 layers into contiguous
stages. One process holds each stage's weights and KV. The default
`--processes auto` chooses the fewest resident processes that fit.
At 4096 positions the split is 18/18.
At 32768 and 33024 it is 11/14/11. Stages take strict turns.

**P2** keeps the current and next stages' weights mapped in one process.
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

For Qwen3-8B at 4096 positions, **P1** runs the first 18 layers on
domain 3, then the last 18 on domain 4.
**P3** uses the same split. Domain 3 can start batch *k+1* while domain 4
finishes batch *k*. Two DMA-only residual slots alternate. Domain 3 waits
for the consumer of batch *k* before reusing its slot for *k+2*. A single
batch and all decode tokens still run in strict turns.

**P4** runs one gang stage with two members. Each cDSP holds half the
output rows of each projection, half the KV heads with their query groups,
and half the vocabulary for embedding and classification. The two ranks
exchange vectors within each layer. P3 and P4 each require two resident
processes on domains 3 and 4. They cannot be combined with each other or
with streaming.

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
process that maps them. For streaming, the peak includes the largest
adjacent pair of stages, including the last-to-first transition.

- Each DSP process has a **3960 MiB** virtual address budget.
- On v73, every placement also has a **3584 MiB** total IOVA allowance
  per FastRPC session. The planner assumes one I/O virtual address bank
  per session even for two processes on one cDSP. The Linux recycler
  separately limits outstanding streamed registrations to **3072 MiB**
  per domain by default.
- On v79, streaming writable KV lowers the **total** mapping budget to
  **3072 MiB**. For Qwen3-8B at 33024 positions P2 needs 1,300,221,952 resident bytes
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
  token. With 512-row batches, pp1024 takes two steps.
- An **agent call** sends one [`Session.pipeline` schedule](../../../../docs/hexagon_backend.md#pipeline-steps-and-turns).
  The Qwen3 runner sends up to 128 steps at once. The agent issues one
  pipeline FastRPC per participating process for the entire schedule.

| One tg128 agent call at 4096 positions | Steps | Kernel invocations | Pipeline FastRPCs |
|---|---:|---:|---:|
| P1 or P3, two stages | 128 | 256 | 2 |
| P2, four stages in one process | 128 | 512 | 1 |
| P4, two concurrent members of one gang | 128 | 256 | 2 |

`engine.runtime.stages.run_pipeline` continues longer runs with `Session.STEP + s0` and
sums the agent times. `generate.py` normally returns 16 tokens per chunk.
It prefills all but the last prompt token, then feeds that token to decode.

LFM fp16 also uses the pipeline. [LFM2 Q4](lfm2.md#decode) runs the
decode loop inside a kernel, so a kernel invocation can cover many tokens.
