"""Host-side layer placement, resident buffers and execution of LFM stages.

A stage is identified by its position in the pipeline. Only placement assigns
a process. Today each stage has one process and all its buffers stay mapped.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from itertools import combinations
from typing import TYPE_CHECKING

import torch

import bundle
from model import Config

if TYPE_CHECKING:
    from tilelang.hexagon.runtime.session import DeviceBuffer, Session

# Stay below the agent's 600 s call timeout even for long-context prefills.
CALL_STEPS = 128


@dataclass
class Stage:
    index: int
    layers: range
    process: int
    first: bool
    last: bool
    # Bound once the session has allocated the plan.
    decode: list = field(default_factory=list)
    prefill: list = field(default_factory=list)
    kv: list = field(default_factory=list)
    conv_state: DeviceBuffer | None = None


def placements(layers: int, processes, cost: Callable[[range], int]):
    """Try the fewest processes first, then cuts in order of peak layer cost.

    The FP16 cost preserves the existing cut preference and tie order. Only
    the complete buffer plan decides whether a candidate fits.
    """
    from tilelang.hexagon.runtime.session import Session

    most = min(layers, Session.MAX_PROCESSES)
    if processes != "auto" and not 1 <= processes <= most:
        raise ValueError(f"LFM's {layers} layers run on 1 to {most} DSP processes, not {processes}")

    cost = cache(cost)

    def ranges(cuts):
        bounds = (0, *cuts, layers)
        return [range(a, b) for a, b in zip(bounds, bounds[1:])]

    for count in range(1, most + 1) if processes == "auto" else [processes]:
        choices = (ranges(cuts) for cuts in combinations(range(1, layers), count - 1))
        for parts in sorted(choices, key=lambda parts: max(map(cost, parts))):
            yield [Stage(i, part, process=i, first=i == 0, last=i == count - 1) for i, part in enumerate(parts)]


@dataclass
class Buffer:
    nbytes: int
    processes: list[int] | None
    fill: Callable[[DeviceBuffer, str, str | None], None] | None


class BufferPlan:
    """One entry per allocation. Shared buffers count once in each mapping."""

    def __init__(self, processes: int, budget: int):
        self.budget = budget
        self.processes = processes
        self.buffers: dict[str | tuple, Buffer] = {}
        # Extra allocations with disjoint lifetimes, outside the resident set.
        self.temporary = [0] * processes

    def add(self, key, nbytes: int, processes=None, fill=None) -> None:
        if key in self.buffers:
            raise ValueError(f"duplicate buffer {key}")
        self.buffers[key] = Buffer(nbytes, processes, fill)

    def check(self) -> list[int]:
        """Check all mappings before opening a session or allocating a buffer."""
        totals = self.temporary.copy()
        for key, buf in self.buffers.items():
            if not 0 < buf.nbytes < 1 << 31:
                raise ValueError(f"buffer {key} needs {buf.nbytes} bytes, expected a positive size below 2 GiB")
            mapped = range(self.processes) if buf.processes is None else set(buf.processes)
            if not mapped or any(not 0 <= p < self.processes for p in mapped):
                raise ValueError(f"buffer {key} has invalid process mappings {buf.processes}")
            for p in mapped:
                totals[p] += buf.nbytes
        for p, total in enumerate(totals):
            if self.temporary[p] >= 1 << 31:
                raise ValueError(f"process {p} needs a temporary buffer of {self.temporary[p]} bytes, expected below 2 GiB")
            if total > self.budget:
                raise ValueError(f"process {p} needs {total} bytes including scratch, budget {self.budget} bytes")
        return totals

    def allocate(self, session: Session, path: str, device_path: str | None) -> dict:
        # A process's address space fragments under large buffers. Preserve
        # request order on ties, including the zero-filled placeholders.
        self.check()
        result = {}
        for key, buf in sorted(self.buffers.items(), key=lambda item: -item[1].nbytes):
            result[key] = session.buffer(buf.nbytes, buf.processes)
            if buf.fill is not None:
                buf.fill(result[key], path, device_path)
        return result


def run_pipeline(session: Session, stages: list[Stage], first: int, args: list, steps: int, call_steps: int = CALL_STEPS) -> float:
    """Run consecutive steps of a decode or prefill, summing device call times."""
    seconds = 0.0
    for s0 in range(0, steps, call_steps):
        calls = [(session.kernels[first + st.index], st.process, [*a, session.STEP + s0]) for st, a in zip(stages, args, strict=True)]
        session.pipeline(calls, min(call_steps, steps - s0))
        seconds += session.last_run_seconds()
    return seconds


def _fp16_buffers(c: Config, header: dict, max_pos: int, max_tokens: int, rows: int | None, stages: list[Stage], row_major: bool):
    """FP16's resident set and initializers, in the original request order."""
    import decode_fp16 as fp
    import prefill_fp16

    plan = BufferPlan(len(stages), fp.PROCESS_BUDGET)
    D, F, HD = c.dim, c.ff, c.head_dim

    def tensor(key, name, processes=None, start=0, count=None):
        # Empty stacks still need one slice for the kernel's unused argument.
        nbytes = bundle.part_nbytes(header, name, count)

        def fill(buf, path, device_path):
            bundle.load_part(buf, path, header, name, start, count, device_path)

        plan.add(key, nbytes or bundle.part_nbytes(header, name, 1), processes, fill if nbytes else None)

    # Defer the large tables until allocation, sharing one computation.
    @cache
    def tables():
        return fp.rope_tables(c, max_pos)

    heads = [s.process for s in stages if s.last or (s.first and not row_major)]
    attends = [s.process for s in stages if any(c.is_attention(i) for i in s.layers)]
    rope = fp.RopeLayout(c)
    for key, size in (("tokens", max_tokens * 4), ("logits", c.vocab * 4), ("scores", max_tokens * 4), ("sampling", 8), ("xs", D * 4)):
        plan.add(key, size)
    if rows:
        plan.add("x", rows * D * 4)
    tensor("final_norm", "final_norm")
    tensor("head", "head", heads)
    if row_major:
        plan.add("embed", fp.embedding_nbytes(c), [stages[0].process])
    for j, key in enumerate(("cos", "sin")):
        plan.add(key, rope.nbytes(max_pos), attends, lambda buf, path, device, j=j: buf.write(tables()[j]))

    for st in stages:
        i, procs = st.index, [st.process]
        for name, kind in fp.STACKS.items():
            if name in header["tensors"]:
                tensor((i, name), name, procs, *fp.stack_range(c, kind, st.layers))
        if st.process not in heads:
            plan.add((i, "head"), fp.TILE * 2 * fp.TILE * 2, procs)
        if not st.first:
            plan.add((i, "embed"), fp.TILE * 2, procs)
        if st.process not in attends:
            for key in ("cos", "sin"):
                plan.add((i, key), rope.nbytes(fp.EMPTY_ROWS), procs)
        kv_rows = fp.kv_plan(c, max_pos, st.layers)[2] or fp.EMPTY_ROWS
        for key in ("kv_k", "kv_v"):
            plan.add((i, key), c.kv_heads * kv_rows * HD * 2, procs)
        convs = max(fp.stack_range(c, "conv", st.layers)[1], 1)
        plan.add((i, "conv_state"), convs * (c.conv_taps - 1) * D * 4, procs)
        for j, size in enumerate((D * 2, D * 4, F * 2, fp.NW * 4, fp.NW * 4 * 4)):
            plan.add((i, "scratch", j), size, procs)
        if rows:
            kinds = torch.tensor(prefill_fp16.kinds_table(c, max_pos, st.layers), dtype=torch.int32)
            plan.add((i, "kinds"), kinds.nbytes, procs, lambda buf, path, device, k=kinds: buf.write(k))
            plan.add((i, "qs"), c.heads * rows * HD * 2, procs)

    # The embedding transfer buffer is freed before the first chat backup.
    backup = sum(plan.buffers[s.index, "conv_state"].nbytes for s in stages)
    part = fp.embedding_blocks(c) * fp.TILE * D * 2 if row_major and stages[0].process not in heads else 0
    plan.temporary[stages[0].process] = max(backup, part)
    return plan


def plan_fp16(c: Config, header: dict, max_pos: int, processes, max_tokens: int, rows: int | None):
    """Choose the first placement whose actual FP16 allocations fit.

    Prefer the row-major copy, but in a single process drop it before
    considering a split. Even a forced process count must fit the budget.
    """
    import decode_fp16 as fp

    def cost(layers):
        return fp.stage_bytes(c, header, max_pos, layers)

    failure = None
    for stages in placements(c.layers, processes, cost):
        ranges = [s.layers for s in stages]
        preferred = fp.row_major_embedding(c, header, max_pos, ranges)
        for row_major in (True, False) if preferred and len(stages) == 1 else (preferred,):
            plan = _fp16_buffers(c, header, max_pos, max_tokens, rows, stages, row_major)
            try:
                plan.check()
            except ValueError as error:
                failure = str(error)
                continue
            return stages, plan, row_major
    raise ValueError(f"no FP16 stage placement fits at {max_pos} positions (processes={processes}): {failure}")


def _write_embedding(session, process, c, header, embed, head, path, device_path):
    """Convert the tied head on the first process, loading a part at a time
    when that process does not map the head."""
    import decode_fp16 as fp

    blocks = fp.embedding_blocks(c)
    nbytes = blocks * fp.TILE * c.dim * 2
    kernel = session.kernels[-1]
    part = session.buffer(nbytes, [process]) if head is None else None
    for first in range(0, c.vocab // fp.TILE, blocks):
        start = first * fp.TILE * c.dim * 2
        if head is None:
            bundle.load_bytes(part, path, header, "head", start, nbytes, device_path)
        kernel(part if head is None else head.at(start, nbytes), embed, first, process=process)
    if part is not None:
        part.free()


def _bind_fp16(c, stages, bufs, row_major, rows):
    """Bind the kernel arguments by key, including each stage's placeholders."""
    import decode_fp16 as fp
    import prefill_fp16

    shared = [bufs[k] for k in ("tokens", "logits", "scores", "sampling", "xs")]
    for st in stages:
        i = st.index
        weights = {k: bufs[i, k] for k in fp.STACKS if (i, k) in bufs}
        weights["final_norm"] = bufs["final_norm"]
        weights["head"] = bufs.get((i, "head"), bufs["head"])
        weights["embed"] = bufs["embed" if row_major else "head"] if st.first else bufs[i, "embed"]
        tables = [bufs.get((i, k), bufs[k]) for k in ("cos", "sin")]
        st.kv = [bufs[i, "kv_k"], bufs[i, "kv_v"]]
        st.conv_state = bufs[i, "conv_state"]
        state = [*tables, *st.kv, st.conv_state]
        scratch = [bufs[i, "scratch", j] for j in range(5)]
        st.decode = [*fp.bundle_args(c, weights), *state, *scratch, *shared]
        if rows:
            st.prefill = [*prefill_fp16.prefill_args(c, weights), *state, bufs[i, "kinds"], bufs["x"], bufs[i, "qs"], bufs["tokens"]]


def open_fp16(c: Config, header: dict, path: str, device_path: str | None, max_pos: int, max_tokens: int, rows: int | None, processes):
    """Plan before opening the session, then allocate, initialize and bind."""
    import decode_fp16 as fp
    import prefill_fp16
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.runtime.session import Session

    stages, plan, row_major = plan_fp16(c, header, max_pos, processes, max_tokens, rows)
    target = determine_target("hexagon", return_object=True)
    kernels = [(fp.make_decode(c, max_pos, max_tokens, st.layers, row_major_embedding=row_major), []) for st in stages]
    if rows:
        kernels += [
            (prefill_fp16.make_prefill(c, rows, max_pos, max_tokens, st.layers, target=target, row_major_embedding=row_major), [])
            for st in stages
        ]
    if row_major:
        kernels.append((fp.make_embedding(c), []))

    session = Session(kernels, target=target, processes=plan.processes)
    try:
        bufs = plan.allocate(session, path, device_path)
        if row_major:
            first = stages[0].process
            head = bufs["head"] if first in plan.buffers["head"].processes else None
            _write_embedding(session, first, c, header, bufs["embed"], head, path, device_path)
        _bind_fp16(c, stages, bufs, row_major, rows)
    except BaseException:
        session.close()
        raise
    return session, stages, row_major, bufs
