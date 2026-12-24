"""LFM2, LFM3, Qwen3 and LFM2-MoE in the style of llama-bench: prompt
processing (ppN, a random prompt of N tokens through the prefill) and token
generation (tgN, N tokens after a one-token prompt, greedy or sampled at
`--temperature`), each the median of `--runs` runs. A run is timed on the
phone around the kernel's FastRPC calls (`Decoder.last_run_seconds`). With
`--depth D`, each test runs after D positions of context, a random prompt
prefilled outside its timing (llama-bench's -d): tgN @ dD decodes at
positions D on.
Use `--stream-decode` for a dynamic tg run with one event per token.

    python bench.py <bundle> <bundle on the device> --pp 512,1024 --tg 128
    python bench.py <bundle> <bundle on the device> --max-pos 36864 --pp 32768 --tg 0
    python bench.py <bundle> <bundle on the device> --max-pos 36864 --depth 32768 --pp 0 --tg 128
    python bench.py <bundle> <bundle on the device> --max-pos 262144 --depth 245760 --pp 16384 --tg 0

The bundle is read on the host for its header and on the device for its
tensors (push it there once). Without a prefill kernel (`--prefill-rows
none`), ppN runs the prompt through the decode, a token a step. Qwen3 defaults
to 512-row W8A8 prefill on all placements, including `--tensor-parallel`.
Use four workers for 1024 rows or `--no-w8a8` for forced decode.
A group-64 LFM2 Q4 bundle prefills with W8A8 on as many workers as
the DSP runs (`--workers`); `--no-w8a8` runs the 4-bit prefill. The fp16
bundle runs over as many DSP processes as its context needs (`--processes
auto`), its layers split among them (stages.plan_stages). LFM2-MoE prefills
with its W8A8 kernel on the layer split (`--processes`, `--domains`) or
`--streamed`, in 512-row batches, or 1024-row batches for ppN of 1024 or
more; `--prefill-rows none` and `--tensor-parallel` run the prompt through
forced decode.
"""

import argparse
import statistics
import time

import torch

from engine.kernels.common import profile_decode as prof
from engine.kernels.common.profile_prefill import COUNTERS, MOE_COUNTERS, MOE_PHASES, PHASES
from engine.weights import bundle
from engine.runtime.decoder import Decoder
from engine.runtime.cli import add_placement_arguments, add_prefill_arguments, placement_options, prefill_options
from engine.model.config import Config


def prefill_name(decoder) -> str:
    """Which prefill the decoder runs, for the report."""
    if not decoder.prefill_rows:
        return "none (the decode, a token a step)"
    if decoder.w8a8:
        if decoder.moe:
            rows = "512 or 1024 rows" if decoder.adaptive_prefill else f"{decoder.prefill_rows} rows"
            return f"W8A8, {decoder.prefill_workers} workers, {rows} a batch"
        return f"W8A8, {decoder.prefill_workers} workers"
    return "fp16" if decoder.fp16 else "4-bit"


def print_qwen3_prefill_profile(stages, rows, n, seconds, workers, counters):
    """Sum layer work across batches, then average concurrent workers."""
    print(f"Qwen3 pp{n} last run {seconds * 1000:.3f} ms including embedding, handoffs and RPC")
    print("Layer intervals in Mcycles per worker, including barriers. Embedding and RPC are outside the marks.")
    cycles = workers.double() / 1e6
    for b, batch in enumerate(cycles):
        valid = min(rows, n - b * rows)
        # Tensor-parallel ranks cover the same layers. Their workers
        # already share the worker axis of the profile.
        for lo, hi in dict.fromkeys((st.layers.start, st.layers.stop) for st in stages):
            elapsed = batch[lo:hi].sum(dim=(0, 2)).mean().item()
            print(f"batch {b} rows {valid} layers [{lo},{hi}) {elapsed:.3f}")

    phases = cycles.sum(dim=(0, 1))  # worker, phase
    total = phases.sum(dim=1).mean().item()
    if total <= 0:
        raise ValueError("no positive layer cycles in the prefill profile")
    print(f"all layers {total:.3f} Mcycles per worker")
    print("phase mean share min max | counter means in Mcycles, chunk counts summed over workers")
    print("Timers overlap. Epilogue includes gate work. Both epilogue and quantize can include I/O waits.")
    totals = counters.sum(dim=(0, 1, 2))
    for i, name in enumerate(PHASES):
        times = phases[:, i]
        avg = times.mean().item()
        fields = []
        for label, value in zip(COUNTERS, totals[i].tolist(), strict=True):
            if value:
                amount = str(value) if label.endswith(" chunks") else f"{value / workers.shape[2] / 1e6:.3f}"
                fields.append(f"{label}={amount}")
        print(f"{name} {avg:.3f} {avg / total:.2%} {times.min():.3f} {times.max():.3f} | " + " ".join(fields))


def print_moe_prefill_profile(decoder, n, seconds, phases, counters):
    """LFM2-MoE's phases are durations from one barrier to the next, summed
    over a layer's experts. Print each worker's phases that ran, with their
    counters, then each expert's rows and each worker's cycles for it."""
    print(f"LFM2-MoE pp{n} last run {seconds * 1000:.3f} ms including embedding, handoffs and RPC")
    print("Pcycles per worker. A phase runs from one barrier to the next, the wait at the barrier included.")
    print("Timers overlap: LFM2's norm passes and the hidden quantize count their I/O waits in quantize, and epilogue includes gate work.")
    print("batch layer phase worker phase_cycles " + " | ".join(MOE_COUNTERS))
    for b, batch in enumerate(phases.tolist()):
        for l, layer in enumerate(batch):
            for i, name in enumerate(MOE_PHASES):
                if any(worker[i] for worker in layer):
                    for w, worker in enumerate(layer):
                        print(b, l, name, w, worker[i], *counters[b, l, w, i].tolist())
    rows, cycles = decoder.prefill_expert_profile(n)
    print("batch layer expert rows cycles_by_worker")
    for b in range(rows.shape[0]):
        for l in range(rows.shape[1]):
            if decoder.c.is_moe_layer(l):
                for e in range(rows.shape[3]):
                    print(b, l, e, rows[b, l, 0, e].item(), *cycles[b, l, :, e].tolist())


def print_decode_profile(decoder, n):
    """Use each rank's leader for an additive timeline. Keep worker skew visible."""
    cycles = decoder.decode_profile(n).double().mean(dim=1)
    print(f"Last run, mean pcycles per token over {n} steps, summed over layers")
    print("Worker 0 per rank. Barrier includes arrival skew. DMA includes pending transfers drained at exchange.")
    print("Other includes norms, quantization, weight submits, KV attention, epilogues and timer overhead.")
    print("rank domain phase " + " ".join(prof.FIELDS) + " other")
    for rank, workers in enumerate(cycles):
        leader = workers[0]
        for label, row in zip((*prof.PHASES, "all"), (*leader, leader.sum(dim=0)), strict=True):
            rest = row[0] - row[1:].sum()
            print(rank, decoder.session.domains[rank], label, *(round(v) for v in row.tolist()), round(rest.item()))
        print(
            f"rank {rank} local_sync by worker (includes nonleader wait for worker 0)",
            *(round(v) for v in workers[:, :, prof.SYNC].sum(1).tolist()),
        )


def _lengths(value):
    parts = value.split(",")
    if not all(part.strip().isdecimal() for part in parts):
        raise argparse.ArgumentTypeError("expected comma-separated nonnegative lengths (0 disables the test)")
    return [int(part) for part in parts if int(part)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bundle")
    p.add_argument("device_bundle")
    p.add_argument("--pp", type=_lengths, default="512,1024", help="comma-separated prompt lengths")
    p.add_argument("--tg", type=_lengths, default="128", help="comma-separated generation lengths")
    p.add_argument("--stream-decode", action="store_true", help="measure tg with token events and no early stop")
    p.add_argument("--temperature", type=float, default=0.0, help="sample the generated tokens (0: greedy)")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--depth", type=int, default=0, help="positions of context before each test, prefilled untimed")
    add_placement_arguments(p)
    add_prefill_arguments(p)
    p.add_argument("--profile-prefill", action="store_true", help="report cycles per W8A8 phase")
    p.add_argument(
        "--profile-decode", action="store_true", help="report tensor-parallel decode pcycles per phase and rank for the last tg run"
    )
    args = p.parse_args()
    pp, tg, depth = args.pp, args.tg, args.depth
    capacity = args.max_pos if args.max_pos is not None else 4096
    if args.runs <= 0 or depth < 0:
        p.error("--runs must be positive and --depth must be nonnegative")
    if args.profile_decode and not tg:
        p.error("--profile-decode requires a nonzero --tg")
    if args.stream_decode and not tg:
        p.error("--stream-decode requires a nonzero --tg")
    if args.profile_prefill and not pp:
        p.error("--profile-prefill requires a nonzero --pp")
    if not pp and not tg:
        p.error("provide at least one nonzero --pp or --tg")
    if depth + max(pp + tg) > capacity:
        p.error(f"--depth plus each --pp or --tg length must fit --max-pos {capacity}")
    if tg and max(tg) + 1 > capacity:
        p.error(f"--tg needs one extra token slot, use at most {capacity - 1} with --max-pos {capacity}")
    # Only the Qwen3 and LFM2-MoE stages can suppress the final prediction at capacity.
    if (
        args.prefill_rows is None
        and capacity in pp
        and Config.from_dict(bundle.read_header(args.bundle)["config"]).model_type not in ("qwen3", "lfm2_moe")
    ):
        p.error(f"LFM --pp with --prefill-rows none needs one extra token slot, use at most {capacity - 1} with --max-pos {capacity}")
    t0 = time.time()
    try:
        decoder = Decoder(
            args.bundle,
            args.device_bundle,
            stream_q4=args.stream_decode,
            profile_prefill=args.profile_prefill,
            profile_decode=args.profile_decode,
            **placement_options(args),
            **prefill_options(args),
        )
    except ValueError as error:
        p.error(str(error))
    try:
        _run(decoder, args, time.time() - t0)
    finally:
        decoder.close()


def _run(decoder, args, seconds):
    pp, tg = args.pp, args.tg
    # Both ranks of a tensor-parallel pair run the same layers.
    stages = " ".join(dict.fromkeys(f"[{st.layers.start}, {st.layers.stop})" for st in getattr(decoder, "stages", [])))
    if (decoder.qwen3 or decoder.moe) and stages:
        if args.tensor_parallel:
            stages += " tensor parallel"
        stages += f" on domains {decoder.session.domains}"
        if args.overlap:
            stages += ", overlapped prefill (two slots), strict decode"
        if args.streamed or args.streamed_kv:
            kv = "streamed" if decoder.stages[0].kv[0].streamed else "resident"
            stages += f", {kv} KV, {decoder.session.streamed_budget} streamed bytes at once"
    print(f"session ready in {seconds:.0f} s; prefill: {prefill_name(decoder)}" + (f"; the layers' stages: {stages}" if stages else ""))
    torch.manual_seed(0)
    depth = args.depth
    prompt = torch.randint(1000 if decoder.c.vocab > 1000 else 0, decoder.c.vocab, (depth + max(pp + [1]),)).tolist()
    # Qwen3 has no BOS. Use a fixed real vocabulary ID for all placements.
    start = decoder.c.bos if decoder.c.bos is not None else 0

    def prefill(tokens, pos0=0):
        if decoder.prefill_rows or decoder.qwen3 or decoder.moe:
            decoder.prefill(tokens, pos0)
        else:
            decoder.run(tokens, pos0, len(tokens), len(tokens))

    def measure(run) -> tuple[float, float]:
        times = []
        for _ in range(args.runs):
            decoder.reset()
            if depth:
                prefill(prompt[:depth])
            run()
            times.append(decoder.last_run_seconds())
        return statistics.median(times), times[-1]

    at = f" @ d{depth}" if depth else ""
    if args.stream_decode:
        print("tg uses dynamic decode with token events")

    print("| test | ms | t/s |\n|---|---:|---:|")
    for n in pp:
        s, last = measure(lambda n=n: prefill(prompt[depth : depth + n], depth))
        print(f"| pp{n}{at} | {s * 1e3:.1f} | {n / s:.1f} |", flush=True)
        if decoder.profile_prefill and decoder.moe:
            print_moe_prefill_profile(decoder, n, last, *decoder.prefill_profile(n, details=True))
        elif decoder.profile_prefill:
            workers, counters = decoder.prefill_profile(n, details=True)
            if decoder.qwen3:
                print_qwen3_prefill_profile(decoder.stages, decoder.prefill_rows, n, last, workers, counters)
            cycles = workers.amax(2)
            print("Last run, maximum worker cycles per batch and layer")
            print("batch layer " + " | ".join(PHASES))
            for b, batch in enumerate(cycles.tolist()):
                for l, layer in enumerate(batch):
                    print(b, l, *layer)
            print("Per-worker pcycles and gate chunk counts (epilogue and quantize include their own I/O waits)")
            print("batch layer phase worker phase_cycles " + " | ".join(COUNTERS))
            for b, batch in enumerate(workers.tolist()):
                for l, layer in enumerate(batch):
                    for phase, name in enumerate(PHASES):
                        if name == "attention" and l not in decoder.c.attention_layers:
                            continue
                        for w, phases in enumerate(layer):
                            print(b, l, name, w, phases[phase], *counters[b, l, w, phase].tolist())

    def decode(n):
        if args.stream_decode:
            # Keep the same untimed depth prefix and never stop tg early.
            for _ in decoder._stream_decode([start], depth, n, args.temperature, 0, ()):
                pass
        else:
            decoder.run([start], depth, n, 1, args.temperature)

    for n in tg:
        s, _ = measure(lambda n=n: decode(n))
        print(f"| tg{n}{at} | {s * 1e3:.1f} | {n / s:.1f} |", flush=True)
        if decoder.profile_decode:
            print_decode_profile(decoder, n)


if __name__ == "__main__":
    main()
