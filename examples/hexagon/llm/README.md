# LFM2, LFM3, Qwen3 and LFM2-MoE on Hexagon

These examples run one sequence at a time on Qualcomm Hexagon. The host
packs a checkpoint and tokenizes text, and TileLang kernels on the DSP run
prefill, decode and sampling. An [exported package](docs/native.md) does without
the host.

4-bit GPTQ fits a signed scale per group with a short search. Bundles packed
before that still load, and packing them again improves their quality.

## Guides

| Guide | Contents |
|---|---|
| [LFM2-1.2B](docs/lfm2.md) | GPTQ bundle, W8A8 and Q4 prefill, chat, perplexity and phone measurements |
| [LFM3-1.7B](docs/lfm3.md) | fp16 bundle, cooperative checkpoints and long contexts up to 256K |
| [Qwen3-8B](docs/qwen3.md) | GPTQ and RTN, phone and board commands, throughput, context limits and profiling |
| [LFM2-8B-A1B](docs/lfm2_moe.md) | LFM2-MoE: host reference, RTN bundle, staged decode and W8A8 prefill on the phone and the board |
| [Placements](docs/placements.md) | Resident processes, streaming, both SA8650 cDSPs, overlap, tensor parallelism and mapping budgets |
| [Running without Python](docs/native.md) | Packages that chat and generate on the device: export, `llm`, C interface |
| [Optimization record](docs/optimization.md) | LFM2 and LFM3 measurements, kernel changes and experiments |

## Quick start

Follow the [Hexagon setup guide](../../../docs/hexagon_env_setup.md).
Run the commands on the host from `examples/hexagon/llm` with local
checkpoint directories. For each v79 phone example, run the first command,
copy the full bundle to the path under `/data/local/tmp/` on the phone,
then run the second command. The host can use the full bundle or just its
[header](docs/qwen3.md#prepare-the-bundle-and-header).

`generate.py` streams one token at a time on all four model families.
It stops on EOS or the chat template's end of turn. Use `--chunk 16` for
the previous host chunks and the plain LFM2 Q4 kernel. For a timed
comparison, run `bench.py` with and without `--stream-decode`.
See [token streaming](docs/placements.md#token-streaming).

### LFM2-1.2B

    python quantize.py --model LFM2-1.2B --out lfm2.bundle
    python generate.py lfm2.bundle /data/local/tmp/lfm2.bundle LFM2-1.2B --prompt "What is 17 times 23?"

### LFM3-1.7B

    python convert.py --model LFM3-1.7B --out lfm3.bundle
    python generate.py lfm3.bundle /data/local/tmp/lfm3.bundle LFM3-1.7B --no-think --prompt "What is 17 times 23?"

### Qwen3-8B

We recommend **GPTQ** for its [lower perplexity](docs/qwen3.md#wikitext-2-perplexity).
Calibration and packing took 3 h 52 min on an 8-core CPU host. Use a local
WikiText-2 training file and a disk-backed `TMPDIR` for about 3.7 GB of
temporary data.

    OMP_NUM_THREADS=3 python quantize.py --model Qwen3-8B --device cpu \
        --calib wikitext2_train.txt --samples 32 --bits 4 --group 64 --head-bits 8 \
        --out qwen3-8b-gptq.bundle
    python bench.py qwen3-8b-gptq.bundle /data/local/tmp/qwen3-8b-gptq.bundle --processes 2 --pp 512,1024 --tg 128

For a quick run, [round-to-nearest packing](docs/qwen3.md#rtn-quick-option)
(`--rtn`) takes minutes and needs no calibration text.
See also the [SA8650 board commands](docs/qwen3.md#board-commands-sa8650-linux-v73).

### LFM2-8B-A1B

The decode and the W8A8 prefill run on two processes of the phone's
cDSP.

    python quantize.py --model LFM2-8B-A1B --rtn --out lfm2-8b-a1b-rtn.bundle
    python generate.py lfm2-8b-a1b-rtn.bundle /data/local/tmp/lfm2-8b-a1b-rtn.bundle LFM2-8B-A1B --prompt "What is 17 times 23?"

See the [placements and board commands](docs/lfm2_moe.md#placements).

## Layout

| Package | Role |
|---|---|
| [`engine/model/`](engine/model/) | Model configuration, PyTorch reference, tokenizer, chat template and tiny fixtures |
| [`engine/weights/`](engine/weights/) | Bundle I/O, GPTQ, RTN, fp16 conversion, panel layouts and host evaluation |
| [`engine/kernels/common/`](engine/kernels/common/) | Weight streams, attention, KV, normalization, RoPE, sampling and profiling |
| [`engine/kernels/lfm/`](engine/kernels/lfm/) | Q4 and fp16 decode, staged LFM2-MoE Q4 decode and W8A8 prefill, Q4, W8A8 and fp16 prefill |
| [`engine/kernels/qwen3/`](engine/kernels/qwen3/) | Staged and tensor-parallel Q4 decode and W8A8 prefill |
| [`engine/runtime/`](engine/runtime/) | `Decoder`, CLI options, placement checks, buffer planning, pipeline execution and export |
| [`native/`](native/) | The device program `llm` and its C interface, for exported packages |

Run the seven command-line scripts from this directory.
[`quantize.py`](quantize.py) packs Q4 and evaluates bundles on the host.
[`convert.py`](convert.py) packs fp16 LFM weights. To run a model,
[`generate.py`](generate.py) streams replies, [`bench.py`](bench.py) times
prefill and generation, [`ppl.py`](ppl.py) scores text and
[`passkey.py`](passkey.py) tests retrieval in a long prompt.

By default the kernels yield DSP resources at [cooperative checkpoints](docs/lfm3.md#cooperative-checkpoints)
([#262](https://github.com/xwhzz/tilelang-hexagon/pull/262)). Qwen3 measurements
include them. LFM measurements predate them unless stated otherwise.
The LFM Q4 and fp16 kernel factories accept `cooperative=False` for
those comparisons. The W8A8 prefill always uses a cooperative grid.
