"""Shared argument adapters for prefill and placement."""

import argparse


def _auto_or_count(value, *, allow_none=False):
    if allow_none and value == "none":
        return None
    if value == "auto":
        return value
    if not value.isdecimal() or int(value) < 1:
        choices = "auto, none" if allow_none else "auto"
        raise argparse.ArgumentTypeError(f"expected {choices} or a positive integer, got {value!r}")
    return int(value)


def _domains(value):
    try:
        return [int(d) for d in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated cDSP IDs, e.g. 3,4, got {value!r}") from None


def add_prefill_arguments(parser) -> None:
    """The command line's choice of the 4-bit bundle's prefill, as the
    Decoder's `w8a8` and `prefill_workers` (prefill_options)."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--no-w8a8",
        dest="w8a8",
        action="store_const",
        const=False,
        default=None,
        help="use the legacy 4-bit prefill on LFM2 or forced decode on Qwen3 and LFM2-MoE",
    )
    group.add_argument(
        "--w8a8", dest="w8a8", action="store_const", const=True, help="require the W8A8 prefill (an error if the bundle cannot)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="W8A8 prefill workers (Qwen3 supports four or six, with four for 1024 rows; four per cDSP with --tensor-parallel)",
    )
    parser.add_argument(
        "--prefill-rows",
        default="auto",
        type=lambda value: _auto_or_count(value, allow_none=True),
        help="prefill chunk size, auto or none for forced decode (Qwen3 supports 128/256/512/1024, LFM2 and LFM2-MoE multiples of 128)",
    )


def prefill_options(args) -> dict:
    return {"w8a8": args.w8a8, "prefill_workers": args.workers, "prefill_rows": args.prefill_rows}


def add_placement_arguments(parser, *, scoring=False) -> None:
    """Options shared by generation, benchmarking and perplexity scoring."""
    parser.add_argument("--max-pos", type=int, help="set both context and token capacity (default 4096)")
    parser.add_argument(
        "--processes",
        type=_auto_or_count,
        default="auto",
        help="DSP processes (auto chooses the fewest that fit, 2 or 4 with --tensor-parallel)",
    )
    parser.add_argument("--domains", type=_domains, help="Qwen3 and LFM2-MoE FastRPC domains in process order, e.g. 3,4")
    parser.add_argument(
        "--streamed", action="store_true", help="Qwen3 and LFM2-MoE: stream weights on one process (Qwen3 also KV, if needed)"
    )
    parser.add_argument("--streamed-kv", action="store_true", help="Qwen3: stream both weights and KV even at short contexts")
    parser.add_argument(
        "--overlap",
        action="store_true",
        help=argparse.SUPPRESS if scoring else "Qwen3: overlap W8A8 prompt batches on domains 3,4 (strict decode)",
    )
    parser.add_argument(
        "--tensor-parallel",
        action="store_true",
        help="Qwen3 and LFM2-MoE: split every layer across cDSP domains 3 and 4, on one or two process pairs",
    )


def placement_options(args) -> dict:
    opts = {}
    if args.max_pos is not None:
        opts.update(max_pos=args.max_pos, max_tokens=args.max_pos)
    if args.processes != "auto":
        opts["processes"] = args.processes
    if args.domains is not None:
        opts["domains"] = args.domains
    if args.streamed:
        opts["streamed"] = True
    if args.streamed_kv:
        opts["streamed_kv"] = True
    if args.overlap:
        opts["overlap"] = True
    if args.tensor_parallel:
        opts["tensor_parallel"] = True
    return opts
