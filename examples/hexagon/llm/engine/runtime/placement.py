"""Normalize model and placement options before any kernel lowering or Session access."""

from dataclasses import dataclass

from ..kernels.common import profile_decode as prof
from ..kernels.qwen3.prefill_w8a8 import schedule
from ..model.config import Config
from ..weights.w8a8 import validate_q4

# Plan one SA8650 Linux context bank per FastRPC session,
# including additional sessions opened on the same cDSP.
V73_BANK_LIMIT = 3584 << 20
# A 3734 MiB peak on v79 failed to map the next stage's V at 33024
# positions. Allow space for runtime allocations and gaps between mappings.
V79_STREAMED_KV_LIMIT = 3072 << 20
# Tensor-parallel process pairs, each with one process on either cDSP. Two
# pairs are validated on the board. A probe with four hung both cDSPs.
MAX_PAIRS = 2


def target_arch(target=None) -> str:
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.target import hexagon_arch

    return hexagon_arch(target) or hexagon_arch(determine_target("hexagon", return_object=True))


@dataclass(frozen=True)
class Placement:
    # With "auto" processes, tensor parallel repeats its domains per pair.
    processes: int | str
    domains: tuple[int, ...] | None
    streamed: bool
    streamed_kv: bool
    arch: str | None
    overlap: bool
    tensor_parallel: bool
    rows: int | None
    workers: int | None
    w8a8: bool
    adaptive: bool
    profile_prefill: bool
    profile_decode: bool


def select_w8a8(header: dict, prefill_rows, w8a8: bool | None, *, config=None) -> bool:
    """Whether a Decoder of this bundle runs the token-batch W8A8 prefill
    (prefill_w8a8.py). By default (`w8a8` None) it does whenever it can: on a
    4-bit bundle whose projections are signed Q4 in groups of 64
    (w8a8.validate_q4), with a prefill (`prefill_rows` not None). Otherwise
    LFM can use its own 4-bit or fp16 prefill. Qwen3 has no other prefill
    and uses forced decode on opt-out. `w8a8` True requires the W8A8 prefill."""
    if w8a8 is False:
        return False
    if config is None:
        config = Config.from_dict(header["config"])
    if not header["quant"]:
        reason = "the fp16 bundle has no Q4 projections"
    elif prefill_rows is None:
        reason = "prefill_rows=None runs prompts through the decode (--prefill-rows none conflicts with --w8a8)"
    else:
        try:
            validate_q4(header, config)
            reason = None
        except ValueError as error:
            reason = str(error)
    if reason is not None:
        if w8a8 or (config.model_type in ("qwen3", "lfm2_moe") and prefill_rows is not None):
            raise ValueError(f"the W8A8 prefill is unavailable: {reason} (--w8a8)")
        return False
    if config.model_type in ("lfm2", "lfm2_moe") and prefill_rows != "auto" and (prefill_rows <= 0 or prefill_rows % 128):
        alternative = (
            "--prefill-rows none (prefill_rows=None) for forced decode" if config.is_moe else "--no-w8a8 (w8a8=False) for the 4-bit prefill"
        )
        raise ValueError(
            f"--prefill-rows for {'LFM2-MoE' if config.is_moe else 'LFM2'} W8A8 must be a positive multiple of 128 rows, got {prefill_rows}. Use {alternative}"
        )
    return True


def _stage_processes(c, processes, domains, *, streamed, streamed_kv, overlap, tensor_parallel, rows, family):
    """Validate physical placement before choosing layer cuts."""
    from tilelang.hexagon.runtime.session import Session

    stream_flag = "--streamed-kv" if streamed_kv else "--streamed"
    if domains is not None:
        if not isinstance(domains, (tuple, list)) or not domains or any(type(d) is not int or d not in (3, 4) for d in domains):
            raise ValueError(f"--domains must list cDSP IDs 3 or 4 in process order, got {domains!r}")
        domains = tuple(domains)
    if overlap and tensor_parallel:
        raise ValueError("--overlap requires strict stage order within each batch and conflicts with --tensor-parallel")
    if overlap and rows is None:
        raise ValueError("--overlap requires W8A8 prefill and conflicts with --no-w8a8 or --prefill-rows none")
    if overlap:
        if streamed or processes not in ("auto", 2) or domains not in (None, (3, 4)):
            raise ValueError(
                "--overlap requires two resident processes on --domains 3,4. "
                f"Use --processes auto or 2 without {stream_flag}, got --processes {processes}, --domains {domains}, {stream_flag}={streamed}"
            )
        domains = (3, 4)
    if tensor_parallel:
        return _pair_processes(c, processes, domains, streamed, stream_flag)
    if domains is not None:
        if processes not in ("auto", len(domains)):
            raise ValueError(f"--domains must list one domain per process, got {domains} with --processes {processes}")
        if any(domains.count(d) > Session.MAX_PROCESSES for d in domains):
            raise ValueError(f"--domains {domains} exceeds {Session.MAX_PROCESSES} processes per cDSP")
        processes = len(domains)
    if streamed and processes not in ("auto", 1):
        raise ValueError(f"{stream_flag} uses one process, got --processes {processes} and --domains {domains}")
    most = min(c.layers, Session.MAX_PROCESSES * (len(set(domains)) if domains else 1))
    if processes != "auto" and processes > most:
        raise ValueError(f"{family} --processes must be auto or 1 to {most}, got {processes}")
    return processes, domains


def _pair_processes(c, processes, domains, streamed, stream_flag):
    """Each pair runs its layers as one gang. "auto" leaves the number of
    pairs to the planner. Explicit domains fix it."""
    choices = {2 * n: (3, 4) * n for n in range(1, min(c.layers, MAX_PAIRS) + 1)}
    count = processes if domains is None else len(domains)
    chosen = (3, 4) if count == "auto" else choices.get(count)
    if streamed or processes not in ("auto", count) or chosen is None or domains not in (None, chosen):
        listed = " or ".join(",".join(map(str, d)) for d in choices.values())
        raise ValueError(
            f"--tensor-parallel requires resident process pairs on --domains {listed}. "
            f"Use --processes auto or {' or '.join(map(str, choices))} without {stream_flag}, "
            f"got --processes {processes}, --domains {domains}, {stream_flag}={streamed}"
        )
    return count, chosen


def _moe_options(*, streamed_kv, overlap, tensor_parallel, prefill_rows, prefill_workers, w8a8, profile_prefill, profile_decode):
    """Reject what LFM2-MoE's stages cannot run yet. Return its prefill rows:
    W8A8 by default; --no-w8a8 or --prefill-rows none run prompts through
    forced decode, as tensor parallel always does."""
    if overlap:
        raise ValueError("LFM2-MoE does not overlap prefill batches yet. Use --domains 3,4 without --overlap")
    if streamed_kv:
        raise ValueError("LFM2-MoE keeps its KV resident. Use --streamed to stream its weights")
    if profile_decode:
        raise ValueError("--profile-decode reports only Qwen3's phases, not LFM2-MoE's")
    if w8a8 is False:
        if prefill_rows not in ("auto", None):
            raise ValueError(f"--no-w8a8 uses forced decode on LFM2-MoE and conflicts with --prefill-rows {prefill_rows}")
        return None
    if tensor_parallel:
        if w8a8 or prefill_rows not in ("auto", None) or prefill_workers is not None or profile_prefill:
            raise ValueError(
                "LFM2-MoE has no W8A8 prefill with --tensor-parallel yet: prompts run through forced decode. "
                "Remove --w8a8, --workers, --profile-prefill and any --prefill-rows count, or use --domains 3,4 without --tensor-parallel"
            )
        return None
    return prefill_rows


def normalize_placement(
    c: Config,
    header,
    max_pos,
    max_tokens,
    processes="auto",
    *,
    domains=None,
    streamed=False,
    streamed_kv=False,
    overlap=False,
    tensor_parallel=False,
    prefill_rows="auto",
    prefill_workers=None,
    w8a8=None,
    profile_prefill=False,
    profile_decode=False,
    offline=False,
    target=None,
) -> Placement:
    """Resolve one Decoder request. Offline plans can describe another target."""
    from tilelang.hexagon.runtime.session import Session

    fp16 = not header["quant"]
    c.require_device_model(fp16=fp16)
    qwen3 = c.model_type == "qwen3"
    # Qwen3 and LFM2-MoE place their decode stages over processes and domains.
    staged = qwen3 or c.is_moe
    for name, value in (
        ("streamed", streamed),
        ("streamed_kv", streamed_kv),
        ("overlap", overlap),
        ("tensor_parallel", tensor_parallel),
        ("profile_prefill", profile_prefill),
        ("profile_decode", profile_decode),
        ("w8a8", w8a8),
    ):
        if type(value) is not bool and not (name == "w8a8" and value is None):
            raise ValueError(f"{name} must be a bool" + (" or None" if name == "w8a8" else ""))
    streamed = streamed or streamed_kv
    if processes != "auto" and (type(processes) is not int or processes < 1):
        raise ValueError(f"--processes must be auto or a positive integer, got {processes!r}")
    if type(max_tokens) is not int or max_tokens < 2:
        raise ValueError(f"max_tokens requires at least two token slots, got {max_tokens!r}")
    if prefill_rows not in (None, "auto") and (type(prefill_rows) is not int or prefill_rows < 1):
        raise ValueError(f"--prefill-rows must be auto, none or a positive integer, got {prefill_rows!r}")
    if prefill_workers is not None and (type(prefill_workers) is not int or prefill_workers < 1):
        raise ValueError(f"--workers must be a positive integer, got {prefill_workers!r}")
    profile_decode = prof.enabled(profile_decode, tensor_parallel, error="--profile-decode requires --tensor-parallel")
    if c.is_moe:
        prefill_rows = _moe_options(
            streamed_kv=streamed_kv,
            overlap=overlap,
            tensor_parallel=tensor_parallel,
            prefill_rows=prefill_rows,
            prefill_workers=prefill_workers,
            w8a8=w8a8,
            profile_prefill=profile_prefill,
            profile_decode=profile_decode,
        )
    elif not qwen3:
        if streamed or domains is not None or tensor_parallel or overlap:
            raise ValueError(
                "--streamed, --streamed-kv, --domains, --overlap and --tensor-parallel require untied Qwen3 Q4. LFM2-MoE takes --streamed, --domains and --tensor-parallel"
            )
        if not fp16 and processes not in ("auto", 1):
            raise ValueError(f"LFM2 Q4 supports --processes auto or 1, got {processes}")
    elif w8a8 is False:
        if prefill_rows not in ("auto", None):
            raise ValueError(f"--no-w8a8 uses forced decode on Qwen3 and conflicts with --prefill-rows {prefill_rows}")
        prefill_rows = None

    use_int8 = select_w8a8(header, prefill_rows, w8a8, config=c)
    if not use_int8:
        if prefill_workers is not None:
            raise ValueError("--workers requires W8A8 prefill. Remove --no-w8a8 or --prefill-rows none and use a group-64 Q4 bundle")
        if profile_prefill:
            raise ValueError("--profile-prefill requires W8A8 prefill. Remove --no-w8a8 or --prefill-rows none")
    rows = (512 if use_int8 else 256 if fp16 else 128) if prefill_rows == "auto" else prefill_rows
    alignment = 256 if qwen3 or fp16 else 128 if use_int8 else 64
    if type(max_pos) is not int or max_pos <= 0 or max_pos % alignment or (qwen3 and max_pos > 40960):
        limit = " in [256, 40960]" if qwen3 else ""
        raise ValueError(f"--max-pos requires a positive {alignment}-aligned context{limit}, got {max_pos!r}")
    adaptive = use_int8 and not qwen3 and prefill_rows == "auto" and min(max_tokens, max_pos) >= 1024
    if rows and not use_int8:
        if fp16 and (rows % 64 or rows > 512):
            raise ValueError(f"fp16 --prefill-rows must be a multiple of 64 up to 512, got {rows}")
        if not fp16 and rows % 32:
            raise ValueError(f"LFM2 Q4 --prefill-rows must be a multiple of 32, got {rows}")

    if staged:
        processes, domains = _stage_processes(
            c,
            processes,
            domains,
            streamed=streamed,
            streamed_kv=streamed_kv,
            overlap=overlap,
            tensor_parallel=tensor_parallel,
            rows=rows,
            family="Qwen3" if qwen3 else "LFM2-MoE",
        )

    workers = prefill_workers
    # Offline plans naming the second cDSP describe the board even when
    # generated in the phone SDK environment.
    arch = None
    if staged or workers is not None:
        arch = "v73" if offline and target is None and domains and 4 in domains else target_arch(target)
    if c.is_moe and rows and workers is None:
        # The DSP's worker capacity, which the stages' cooperative grids take.
        workers = 6 if arch == "v79" else 4
    if qwen3 and rows:
        if workers is None:
            workers = 6 if arch == "v79" and rows <= 512 and not tensor_parallel else 4
        if tensor_parallel and workers != 4:
            raise ValueError(f"--tensor-parallel W8A8 prefill needs four workers per cDSP, got --workers {workers}")
        schedule(c, {k: t["shape"] for k, t in header["tensors"].items()}, rows, workers)
    if not offline and arch in ("v73", "v79") and workers is not None:
        capacity = 4 if arch == "v73" else 6
        if workers > capacity:
            allowed = "4" if qwen3 else f"1 to {capacity}"
            raise ValueError(f"{arch} supports {allowed} workers, got --workers {workers}")
    if staged and not offline:
        from tilelang.hexagon.runtime.config import domain_id, hlos

        selected = domains or (domain_id(),)
        if domains is None and selected[0] not in (3, 4):
            raise ValueError(f"TILELANG_HEXAGON_DOMAIN={selected[0]} is not a supported cDSP. Choose --domains 3 or 4")
        if 4 in selected and (hlos() == "android" or arch == "v79"):
            raise ValueError(
                f"--domains {selected} requires cDSP 4 on SA8650 Linux. "
                f"Use domain 3 without --overlap or --tensor-parallel on {arch} {hlos()}"
            )
        Session._placement(len(domains) if domains else 1 if processes == "auto" else processes, None, domains)
    return Placement(
        processes=processes,
        domains=domains,
        streamed=streamed,
        streamed_kv=streamed_kv,
        arch=arch,
        overlap=overlap,
        tensor_parallel=tensor_parallel,
        rows=rows,
        workers=workers,
        w8a8=use_int8,
        adaptive=adaptive,
        profile_prefill=profile_prefill,
        profile_decode=profile_decode,
    )


def prefill_worker_count(requested: int | None, capacity: int) -> int:
    """The W8A8 prefill's workers: `requested`, or the DSP's `capacity`
    (Session.worker_capacity) when None. The kernel takes any count from 1,
    but its cooperative grid needs all of them at once, and a DSP runs at
    most `capacity` (6 on the v79 phone, 4 on the v73 board): more fail with
    TL_ERR_GRID."""
    if requested is None:
        return capacity
    if not 1 <= requested <= capacity:
        raise ValueError(f"the W8A8 prefill runs 1 to {capacity} workers on this DSP, got --workers {requested}")
    return requested
