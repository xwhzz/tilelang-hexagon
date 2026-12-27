"""Host-side layer placement, buffer planning and execution of decoder stages.

Stages run in pipeline order. Several can share a process and equal stages
can use the same kernel with different weights and cache buffers.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cache, partial
from itertools import accumulate, combinations, pairwise, product
from math import prod
from queue import SimpleQueue
from threading import Event, Thread
from typing import TYPE_CHECKING

import torch

from ..kernels.common import profile_decode as prof, kv, rope as rotary
from ..kernels.common.control import MAX_STOPS, make_control
from ..kernels.common.profile_prefill import PROFILE_WORDS
from ..kernels.common.q4 import NW
from ..kernels.lfm import decode_fp16 as fp, decode_moe_q4 as moe, prefill_fp16, prefill_moe_w8a8 as moe_prefill
from ..kernels.lfm.decode_q4 import rope_tables as lfm_rope_tables
from ..kernels.qwen3 import decode_q4 as q, prefill_w8a8
from ..model.config import Config
from ..weights import bundle
from ..weights.panels import TILE
from ..weights.q4_layout import BLOCK, GROUP, HEAD_BLOCK, PROJECTIONS, projection_args
from .placement import MAX_PAIRS, V73_BANK_LIMIT, V79_STREAMED_KV_LIMIT, Placement, normalize_placement, target_arch

if TYPE_CHECKING:
    from tilelang.hexagon.runtime.session import DeviceBuffer, Session

# Stay below the agent's 600 s call timeout even for long-context prefills.
CALL_STEPS = 128
# The producer may run one batch ahead of the consumer.
PREFILL_SLOTS = 2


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
    kernel: int | None = None
    # Set for the two concurrent members of a tensor-parallel gang. Its
    # members are consecutive, rank zero first.
    rank: int | None = None
    control: DeviceBuffer | None = None
    prefill_kernel: int | None = None
    # Only the producer of a two-stage prefill ring owns this edge.
    prefill_control: DeviceBuffer | None = None


def _stages(parts, streamed=False):
    return [Stage(i, part, process=0 if streamed else i, first=i == 0, last=i == len(parts) - 1) for i, part in enumerate(parts)]


def _gang_stages(parts):
    """Pair g runs parts[g] on processes 2g and 2g + 1."""
    return [
        Stage(2 * g + rank, part, 2 * g + rank, first=g == 0, last=g == len(parts) - 1, rank=rank)
        for g, part in enumerate(parts)
        for rank in range(2)
    ]


def gangs(items: list) -> list:
    """Split one item per tensor-parallel process into [rank zero, rank one] pairs."""
    return [items[i : i + 2] for i in range(0, len(items), 2)]


def placements(layers: int, processes, cost: Callable[[range], int]):
    """Try the fewest processes first, then cuts in order of peak layer cost.

    The FP16 cost preserves the existing cut preference and tie order. Only
    the complete buffer plan decides whether a candidate fits.
    """
    from tilelang.hexagon.runtime.session import Session

    most = min(layers, Session.MAX_PROCESSES)
    if processes != "auto" and not 1 <= processes <= most:
        raise ValueError(f"LFM's {layers} layers support --processes auto or 1 to {most}, got {processes}")

    cost = cache(cost)

    def ranges(cuts):
        bounds = (0, *cuts, layers)
        return [range(a, b) for a, b in zip(bounds, bounds[1:])]

    for count in range(1, most + 1) if processes == "auto" else [processes]:
        choices = (ranges(cuts) for cuts in combinations(range(1, layers), count - 1))
        for parts in sorted(choices, key=lambda parts: max(map(cost, parts))):
            yield _stages(parts)


@dataclass
class Buffer:
    nbytes: int
    processes: list[int] | None
    fill: Callable[[DeviceBuffer, str, str | None], None] | None
    stream_stage: int | None = None
    writable: bool = False

    @property
    def streamed(self) -> bool:
        return self.stream_stage is not None


class BufferPlan:
    """One entry per allocation. Shared buffers count once in each mapping."""

    def __init__(self, processes: int, budget: int, *, page_size: int = 1, turn_bytes: int = 0):
        self.budget = budget
        self.limit = "process VA"
        self.turn_bytes = turn_bytes
        self.schedule_bytes = 0
        self.grant_limit = None
        self.processes = processes
        self.page_size = page_size
        self.buffers: dict[str | tuple, Buffer] = {}
        self.views = {}
        # Extra allocations with disjoint lifetimes, outside the resident set.
        self.temporary = [0] * processes

    @classmethod
    def for_target(cls, processes, arch, *, streamed=False, streamed_kv=False, gang=False):
        """Budget a candidate before choosing the layer cut.

        Each PD has its own VA and (on SA8650) context bank. The Linux
        recycler also caps outstanding *streamed* grants across a domain.
        Only streamed weights use that channel, always with just one PD.
        """
        from tilelang.hexagon.runtime.session import _DEFAULT_IOVA_BUDGET, _TURN_BYTES

        recycle = arch == "v73" and streamed
        # Overlapped prefill also decodes in strict turns. Tensor parallel only
        # uses its explicit gang control buffer. A lone v73 recycler uses the page for grants.
        turn = recycle or (processes > 1 and not gang)
        plan = cls(processes, PROCESS_BUDGET, page_size=4096, turn_bytes=_TURN_BYTES if turn else 0)
        if arch == "v73" and plan.budget > V73_BANK_LIMIT:
            plan.budget, plan.limit = V73_BANK_LIMIT, "v73 IOVA bank"
        if arch == "v79" and streamed_kv and plan.budget > V79_STREAMED_KV_LIMIT:
            plan.budget, plan.limit = V79_STREAMED_KV_LIMIT, "v79 streamed KV"
        if recycle:
            plan.grant_limit = _DEFAULT_IOVA_BUDGET
        return plan

    def add_generation(self, process):
        from tilelang.hexagon.runtime.session import _SchedulePage

        # Session allocates its page lazily on every PD. Reserve its ID,
        # address-table entry and bytes even alongside the chat checkpoint.
        self.schedule_bytes = _SchedulePage.BYTES
        self.add("stops", MAX_STOPS * 4, [process])

    def add(self, key, nbytes: int, processes=None, fill=None, *, stream_stage: int | None = None, writable: bool = False) -> None:
        if key in self.buffers or key in self.views:
            raise ValueError(f"duplicate buffer {key}")
        if stream_stage is not None and self.processes != 1:
            raise ValueError("streamed stages share one process")
        if writable and stream_stage is None:
            raise ValueError("writable requires a streamed stage")
        self.buffers[key] = Buffer(nbytes, processes, fill, stream_stage, writable)

    def pack(self, key, parts, processes, *, stream_stage: int | None = None):
        """Pack (key, bytes, initializer) triples into one fd with HVX-aligned views."""
        end = 0
        initializers = []
        for name, size, init in parts:
            if size <= 0 or name in self.buffers or name in self.views:
                raise ValueError(f"invalid packed buffer {name} of {size} bytes")
            self.views[name] = (key, end, size)
            if init is not None:
                initializers.append((end, size, init))
            end += -(-size // 128) * 128

        def fill(buf, path, device_path):
            for start, size, init in initializers:
                init(buf.at(start, size), path, device_path)

        self.add(key, self._mapped(end), processes, fill, stream_stage=stream_stage)

    def _mapped(self, nbytes):
        return -(-nbytes // self.page_size) * self.page_size

    @property
    def streamed_budget(self) -> int:
        """Peak current plus next stage, including the wrap between steps.

        Each streamed root belongs to one stage. Charge its whole mapping
        once, regardless of how many views either kernel uses.
        """
        totals = {}
        for b in self.buffers.values():
            if b.stream_stage is not None:
                i = b.stream_stage
                totals[i] = totals.get(i, 0) + self._mapped(b.nbytes)
        sizes = [totals[i] for i in sorted(totals)]
        if len(sizes) < 2:
            return sum(sizes)
        return max(size + sizes[i - 1] for i, size in enumerate(sizes))

    def check(self) -> list[int]:
        """Check all mappings before opening a session or allocating a buffer."""
        from tilelang.hexagon.runtime.session import _MAX_BUFFERS

        # Views share the agent handle of their root. A turn page consumes
        # one resident address-table slot, but no agent buffer ID.
        schedule = int(bool(self.schedule_bytes))
        if len(self.buffers) + schedule + int(any(self.temporary)) > _MAX_BUFFERS:
            raise ValueError("stage plan exceeds the session buffer limit")
        handles = [int(bool(self.turn_bytes)) + schedule + int(bool(n)) for n in self.temporary]
        streamed = self.streamed_budget
        if self.grant_limit is not None and streamed > self.grant_limit:
            raise ValueError(f"streamed window needs {streamed} bytes, domain IOVA grant budget {self.grant_limit} bytes")
        totals = [self._mapped(n) + self.turn_bytes + self.schedule_bytes + streamed for n in self.temporary]
        for key, buf in self.buffers.items():
            if not 0 < buf.nbytes < 1 << 31:
                raise ValueError(f"buffer {key} needs {buf.nbytes} bytes, expected a positive size below 2 GiB")
            mapped = range(self.processes) if buf.processes is None else set(buf.processes)
            if not mapped or any(not 0 <= p < self.processes for p in mapped):
                raise ValueError(f"buffer {key} has invalid process mappings {buf.processes}")
            if not buf.streamed:
                for p in mapped:
                    handles[p] += 1
                    totals[p] += self._mapped(buf.nbytes)
        for p, total in enumerate(totals):
            if handles[p] > _MAX_BUFFERS:
                raise ValueError(f"process {p} exceeds the resident mapping limit")
            if self.temporary[p] >= 1 << 31:
                raise ValueError(f"process {p} needs a temporary buffer of {self.temporary[p]} bytes, expected below 2 GiB")
            if total > self.budget:
                raise ValueError(f"process {p} needs {total} bytes including scratch, {self.limit} budget {self.budget} bytes")
        return totals

    def allocate(self, session: Session, path: str, device_path: str | None) -> dict:
        # A process's address space fragments under large buffers. Preserve
        # request order on ties, including the zero-filled placeholders.
        self.check()
        result = {}
        for key, buf in sorted(self.buffers.items(), key=lambda item: -item[1].nbytes):
            options = {"streamed": True, "writable": buf.writable} if buf.streamed else {}
            result[key] = session.buffer(buf.nbytes, buf.processes, **options)
            if buf.fill is not None:
                buf.fill(result[key], path, device_path)
        for key, (root, start, size) in self.views.items():
            result[key] = result[root].at(start, size)
        return result


def members(session: Session, stages: list[Stage], first: int, args: list, s0: int):
    calls = []
    for st, a in zip(stages, args, strict=True):
        index = st.prefill_kernel if first and st.prefill_kernel is not None else st.kernel
        k = st.index if index is None else index
        calls.append((session.kernels[first + k], st.process, [*a, session.STEP + s0]))
    return calls


@contextmanager
def stream_pipeline(run: Callable[[Callable[[int], bool]], tuple[list[int], int]]):
    """Run a blocking decode with a cancellable token callback.

    Queue token IDs followed by (all IDs, consumed inputs) or the error.
    """
    # At most one event per output slot. Never block the RPC drain on
    # the consumer, especially while close() is waiting for the worker.
    events = SimpleQueue()
    cancel = Event()

    def receive(token):
        if not cancel.is_set():
            events.put(token)
        return cancel.is_set()

    def dispatch():
        try:
            events.put(run(receive))
        except BaseException as error:
            events.put(error)

    worker = Thread(target=dispatch, name="hexagon-decode")
    worker.start()
    try:
        yield events
    finally:
        cancel.set()
        worker.join()


def run_pipeline(session: Session, stages: list[Stage], first: int, args: list, steps: int, call_steps: int = CALL_STEPS) -> float:
    """Run consecutive steps of a decode or prefill, summing device call times."""
    seconds = 0.0
    for s0 in range(0, steps, call_steps):
        calls = members(session, stages, first, args, s0)
        count = min(call_steps, steps - s0)
        control = stages[0].control
        if first and count > 1 and stages[0].prefill_control is not None:
            producer, consumer = calls
            session.pipeline([session.Stage(producer, ring_depth=PREFILL_SLOTS), consumer], count, control=stages[0].prefill_control)
        elif control is None:
            session.pipeline(calls, count)
        else:
            session.pipeline(gangs(calls), count, control=control)
        seconds += session.last_run_seconds()
    return seconds


# The bundle's tensors stacked over layers: over every layer, the attention
# layers or the conv layers. A stage of a model split over DSP processes maps
# its layers' slices of each.
STACKS = {
    "conv.in_proj": "conv",
    "conv": "conv",
    "attn.qkv": "attention",
    "q_norm": "attention",
    "k_norm": "attention",
    "out_proj": "layer",
    "ffn.w13": "layer",
    "ffn.w2": "layer",
    "op_norm": "layer",
    "ffn_norm": "layer",
    "post_op_norm": "layer",
    "post_ffn_norm": "layer",
}

# The budget for all mappings (stages.BufferPlan) on a DSP process, of its 4
# GB of addresses: LFM3-1.7B's at 48K positions, 3947 MiB, mapped in one;
# at 64K, 4155 MiB, they did not.
PROCESS_BUDGET = 3960 << 20


def embedding_nbytes(c: Config) -> int:
    """The bytes of the row-major embedding [vocab, dim] (make_embedding)."""
    return c.vocab * c.dim * 2


def stack_range(c: Config, kind: str, layers: range) -> tuple:
    """The first index and the count, in a stack of `kind`, of the slices of
    `layers`."""

    def of(i: int) -> bool:
        return kind == "layer" or (kind == "attention") == c.is_attention(i)

    return sum(of(i) for i in range(layers.start)), sum(of(i) for i in layers)


def stage_bytes(c: Config, header: dict, max_pos: int, layers: range, row_major_embedding: bool = False) -> int:
    """The bytes a stage of `layers` maps that grow with the model and the
    context: its slices of the weights, the head in the last stage and the
    embedding in the first (the head again, or a row-major copy:
    make_embedding), its KV cache and the RoPE tables."""
    total = sum(
        stack_range(c, STACKS[name], layers)[1] * (t["nbytes"] // t["shape"][0]) for name, t in header["tensors"].items() if name in STACKS
    )
    head = header["tensors"]["head"]["nbytes"]
    if layers.stop == c.layers:
        total += head
    if layers.start == 0 and row_major_embedding:
        total += embedding_nbytes(c)
    elif layers.start == 0 and layers.stop != c.layers:
        total += head
    total += 2 * c.kv_heads * kv.kv_plan(c, max_pos, layers)[2] * c.head_dim * 2
    if any(c.is_attention(i) for i in layers):
        total += 2 * rotary.RopeLayout(c).nbytes(max_pos)
    return total


def plan_stages(c: Config, header: dict, max_pos: int, processes="auto", *, max_tokens: int = 4096, prefill_rows: int | None = 256) -> list:
    """Layer ranges of the FP16 plan, using Decoder's default scratch sizes."""
    stages, _, _ = plan_fp16(c, header, max_pos, processes, max_tokens, prefill_rows)
    return [s.layers for s in stages]


def row_major_embedding(c: Config, header: dict, max_pos: int, stages: list) -> bool:
    """Whether the first stage should try a row-major
    copy of the embedding (make_embedding), a transfer of 2 * dim bytes a
    token, rather than from the head's tiles, where a token's pairs lie 128
    bytes apart (about six times slower in the prefill on v79). Only where
    the copy takes no process more: past one stage, whose first maps it
    instead of the head, and in one if it maps beside the head (up to 10K
    positions of LFM3-1.7B). The planner also checks the full scratch budget."""
    return len(stages) > 1 or stage_bytes(c, header, max_pos, stages[0], True) <= PROCESS_BUDGET


def _fp16_buffers(
    c: Config, header: dict, max_pos: int, max_tokens: int, rows: int | None, stages: list[Stage], row_major: bool, arch: str
):
    """FP16's resident set and initializers, in the original request order."""
    plan = BufferPlan.for_target(len(stages), arch)
    plan.add_generation(stages[-1].process)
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
        return rotary.rope_tables(c, max_pos)

    heads = [s.process for s in stages if s.last or (s.first and not row_major)]
    attends = [s.process for s in stages if any(c.is_attention(i) for i in s.layers)]
    rope = rotary.RopeLayout(c)
    for key, size in (("tokens", max_tokens * 4), ("logits", c.vocab * 4), ("scores", max_tokens * 4), ("sampling", 8), ("xs", D * 4)):
        plan.add(key, size)
    if rows:
        plan.add("x", rows * D * 4)
    tensor("final_norm", "final_norm")
    tensor("head", "head", heads)
    if row_major:
        plan.add("embed", embedding_nbytes(c), [stages[0].process])
    for j, key in enumerate(("cos", "sin")):
        plan.add(key, rope.nbytes(max_pos), attends, lambda buf, path, device, j=j: buf.write(tables()[j]))

    for st in stages:
        i, procs = st.index, [st.process]
        for name, kind in STACKS.items():
            if name in header["tensors"]:
                tensor((i, name), name, procs, *stack_range(c, kind, st.layers))
        if st.process not in heads:
            plan.add((i, "head"), TILE * 2 * TILE * 2, procs)
        if not st.first:
            plan.add((i, "embed"), TILE * 2, procs)
        if st.process not in attends:
            for key in ("cos", "sin"):
                plan.add((i, key), rope.nbytes(kv.EMPTY_ROWS), procs)
        kv_rows = kv.kv_plan(c, max_pos, st.layers)[2] or kv.EMPTY_ROWS
        for key in ("kv_k", "kv_v"):
            plan.add((i, key), c.kv_heads * kv_rows * HD * 2, procs)
        convs = max(stack_range(c, "conv", st.layers)[1], 1)
        plan.add((i, "conv_state"), convs * (c.conv_taps - 1) * D * 4, procs)
        for j, size in enumerate((D * 2, D * 4, F * 2, fp.NW * 4, fp.NW * 4 * 4)):
            plan.add((i, "scratch", j), size, procs)
        if rows:
            kinds = torch.tensor(prefill_fp16.kinds_table(c, max_pos, st.layers), dtype=torch.int32)
            plan.add((i, "kinds"), kinds.nbytes, procs, lambda buf, path, device, k=kinds: buf.write(k))
            plan.add((i, "qs"), c.heads * rows * HD * 2, procs)

    # The embedding transfer buffer is freed before the first chat backup.
    backup = sum(plan.buffers[s.index, "conv_state"].nbytes for s in stages)
    part = fp.embedding_blocks(c) * TILE * D * 2 if row_major and stages[0].process not in heads else 0
    plan.temporary[stages[0].process] = max(backup, part)
    return plan


def plan_fp16(c: Config, header: dict, max_pos: int, processes, max_tokens: int, rows: int | None, *, target=None):
    """Choose the first placement whose actual FP16 allocations fit.

    Prefer the row-major copy, but in a single process drop it before
    considering a split. Even a forced process count must fit the budget.
    """

    def cost(layers):
        return stage_bytes(c, header, max_pos, layers)

    arch = target_arch(target)
    failure = None
    for stages in placements(c.layers, processes, cost):
        ranges = [s.layers for s in stages]
        preferred = row_major_embedding(c, header, max_pos, ranges)
        for row_major in (True, False) if preferred and len(stages) == 1 else (preferred,):
            plan = _fp16_buffers(c, header, max_pos, max_tokens, rows, stages, row_major, arch)
            try:
                plan.check()
            except ValueError as error:
                failure = str(error)
                continue
            return stages, plan, row_major
    raise ValueError(f"no FP16 stage placement fits at {max_pos} positions (processes={processes}): {failure}")


def _write_embedding(session, kernel, process, c, header, embed, head, path, device_path):
    """Convert the tied head on the first process, loading a part at a time
    when that process does not map the head."""

    blocks = fp.embedding_blocks(c)
    nbytes = blocks * TILE * c.dim * 2
    part = session.buffer(nbytes, [process]) if head is None else None
    for first in range(0, c.vocab // TILE, blocks):
        start = first * TILE * c.dim * 2
        if head is None:
            bundle.load_bytes(part, path, header, "head", start, nbytes, device_path)
        kernel(part if head is None else head.at(start, nbytes), embed, first, process=process)
    if part is not None:
        part.free()


def _bind_fp16(c, stages, bufs, row_major, rows):
    """Bind the kernel arguments by key, including each stage's placeholders."""
    shared = [bufs[k] for k in ("tokens", "logits", "scores", "sampling", "xs")]
    for st in stages:
        i = st.index
        weights = {k: bufs[i, k] for k in STACKS if (i, k) in bufs}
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
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.runtime.session import Session

    target = determine_target("hexagon", return_object=True)
    stages, plan, row_major = plan_fp16(c, header, max_pos, processes, max_tokens, rows, target=target)
    kernels = [(fp.make_decode(c, max_pos, max_tokens, st.layers, row_major_embedding=row_major), []) for st in stages]
    if rows:
        kernels += [
            (prefill_fp16.make_prefill(c, rows, max_pos, max_tokens, st.layers, target=target, row_major_embedding=row_major), [])
            for st in stages
        ]
    if row_major:
        embedding = len(kernels)
        kernels.append((fp.make_embedding(c), []))
    kernels.append((make_control(max_tokens, cached_tokens=len(stages) == 1), []))

    session = Session(kernels, target=target, processes=plan.processes)
    try:
        bufs = plan.allocate(session, path, device_path)
        if row_major:
            first = stages[0].process
            head = bufs["head"] if first in plan.buffers["head"].processes else None
            _write_embedding(session, session.kernels[embedding], first, c, header, bufs["embed"], head, path, device_path)
        _bind_fp16(c, stages, bufs, row_major, rows)
    except BaseException:
        session.close()
        raise
    return session, stages, row_major, bufs


def _validate_qwen3(c, header):
    """Check the writer's layouts as well as the kernel's logical shapes."""
    tensors = header["tensors"]
    shapes = {k: tuple(t["shape"]) for k, t in tensors.items()}
    q.stage_shapes(c, shapes, range(c.layers))
    for name in q.BUNDLE_ARGS:
        t = tensors[name]
        dtype, bits, layout = "float32", 32, "row_major"
        if name in PROJECTIONS or name == "head":
            bits, group, block = (8, c.dim, HEAD_BLOCK) if name == "head" else (4, GROUP, BLOCK)
            meta = header["quant"].get(name, {})
            if (meta.get("bits"), meta.get("group"), meta.get("block")) != (bits, group, block):
                raise ValueError(f"invalid quantization for {name}")
            if name == "head" and meta.get("padded_rows") != shapes[name][2]:
                raise ValueError("invalid padded_rows for head")
            dtype, layout = f"int{bits}", "panel"
        elif name == "embed":
            dtype, bits = "int8", 8
        elif name.endswith(".scale") and name != "embed.scale":
            dtype, bits = "float16", 16
        if (t["dtype"], t["layout"], t["nbytes"]) != (dtype, layout, prod(shapes[name]) * bits // 8):
            raise ValueError(f"invalid dtype, layout or byte count for {name}")


def _shard(header, st, name, rows):
    """Pack this rank's half of each row range in every (layer, K slice) of its stage.

    The ranges are multiples of a whole panel or scale block. Consequently
    the byte intervals are identical fractions for codes and scales, even
    for the two parts of W13 and the three parts of QKV.
    """
    t = header["tensors"][name]
    rank, key = st.rank, (st.index, name)
    if name in ("embed", "embed.scale"):
        # The writer pads the head only. Reserve matching embedding slots
        # for both ranks but never read beyond the real vocabulary.
        half = rows[0] // 2
        start = rank * half
        count = min(half, t["shape"][0] - start)

        def embed(buf, path, device_path):
            if count > 0:
                bundle.load_part(buf, path, header, name, start, count, device_path)

        return key, bundle.part_nbytes(header, name, half), embed

    count, slices = t["shape"][:2]
    layers = st.layers if name in q.STACKS else range(count)
    planes = len(layers) * slices
    stride = t["nbytes"] // (count * slices * sum(rows))

    def fill(buf, path, device_path):
        src, dst = layers.start * slices * sum(rows) * stride, 0
        for _ in range(planes):
            for span in rows:
                n = span // 2 * stride
                bundle.load_bytes(buf.at(dst, n), path, header, name, src + rank * n, n, device_path)
                src += 2 * n
                dst += n

    return key, planes * sum(rows) * stride // 2, fill


def _gang_buffers(plan, c, header, max_pos, max_tokens, stages, tensor):
    """Tensor parallel. The last pair shares its norms, head outputs and
    sampling state. Earlier pairs map placeholders for the head's arguments.
    Weights and KV are private to each process."""
    from tilelang.hexagon.runtime.session import Session

    kv = c.kv_heads * c.head_dim
    padded = header["tensors"]["head"]["shape"][2]
    projections = {"attn.qkv": (c.dim, kv, kv), "out_proj": (c.dim,), "ffn.w13": (c.ff, c.ff), "ffn.w2": (c.dim,)}
    layer_norms = ("op_norm", "ffn_norm", "q_norm", "k_norm")
    outputs = {"scores": max_tokens * 4, "sampling": 8, "logits": padded * 4, "cand": 2 * q.gang_workers(c) * 4 * 4}
    *_, last = pairs = gangs(stages)
    head_procs = [st.process for st in last] if len(pairs) > 1 else None
    norms = [(k, *tensor(k, last[0])[1:]) for k in layer_norms]
    plan.pack("norms", [*norms, tensor("final_norm")], head_procs)
    for st in stages:
        p, procs = st.index, [st.process]
        weights = [_shard(header, st, name + suffix, rows) for name, rows in projections.items() for suffix in ("", ".scale")]
        if not st.last:
            weights += [tensor(k, st) for k in layer_norms]
        plan.pack((p, "weights"), weights, procs)
        for name, present in (("embed", st.first), ("head", st.last)):
            if present:
                parts = [_shard(header, st, name + suffix, (padded,)) for suffix in ("", ".scale")]
                plan.pack((p, name + "_rows"), parts, procs)
        for key in ("kv_k", "kv_v"):
            plan.add((p, key), len(st.layers) * max_pos * (kv // 2) * 2, procs)
        # Absent arguments are never accessed but still need their formal extents.
        absent = {} if st.first else dict.fromkeys(("embed", "embed.scale"), 128)
        if not st.last:
            absent.update(outputs)
            absent.update(dict.fromkeys(("head", "head.scale", "final_norm", "logits"), 128))
        if absent:
            plan.pack((p, "scratch"), [((p, k), size, None) for k, size in absent.items()], procs)

    # One stage per pair and the control stage of a token stream.
    plan.add("control", Session.control_bytes(len(pairs) + 1))
    plan.add("tokens", max_tokens * 4)
    for key, size in outputs.items():
        plan.add(key, size, head_procs)
    plan.add("x", c.dim * 4)
    plan.add("mix", c.dim * 4)
    plan.add("ff", c.ff * 4)


def _qwen3_buffers(
    c: Config,
    header: dict,
    max_pos: int,
    max_tokens: int,
    stages: list[Stage],
    streamed: bool,
    *,
    arch: str,
    streamed_kv=False,
    tensor_parallel=False,
    overlap=False,
    rows=None,
    workers=4,
    profile=False,
) -> BufferPlan:
    """Pack the read-only stacks separately from each stage's K and V."""
    plan = BufferPlan.for_target(1 if streamed else len(stages), arch, streamed=streamed, streamed_kv=streamed_kv, gang=tensor_parallel)
    first, last = stages[0].process, stages[-1].process
    plan.add_generation(stages[-2].process if tensor_parallel else last)

    def tensor(name, st=None):
        start, count = (st.layers.start, len(st.layers)) if st else (0, None)

        def fill(buf, path, device_path):
            bundle.load_part(buf, path, header, name, start, count, device_path)

        return ((st.index, name) if st else name, bundle.part_nbytes(header, name, count), fill)

    @cache
    def tables():
        return rotary.rope_tables(c, max_pos)

    rope = rotary.RopeLayout(c)
    for j, key in enumerate(("cos", "sin")):
        plan.add(key, rope.nbytes(max_pos), fill=lambda buf, path, device, j=j: buf.write(tables()[j]))
    if tensor_parallel:
        _gang_buffers(plan, c, header, max_pos, max_tokens, stages, tensor)
        if rows:
            plan.add("batch_x", rows * c.dim * 4)
            # Attention and SwiGLU publish into the same shared rows, with
            # the O exchange between them. Only local columns need partials.
            plan.add("hid", rows * max(c.dim, c.ff) * 2)
            for st in stages:
                p = st.index
                words = -(-max_tokens // rows) * len(st.layers) * workers * PROFILE_WORDS if profile else 1
                scratch = {"partial": rows * (c.dim // 2) * 4, "queries": rows * (c.dim // 2) * 2, "prefill_times": words * 8}
                plan.pack((p, "prefill"), [((p, k), size, None) for k, size in scratch.items()], [st.process])
        return plan
    plan.add("xs", c.dim * 4)
    if rows:
        plan.add("batch_x", (PREFILL_SLOTS if overlap else 1) * rows * c.dim * 4)
        if overlap:
            from tilelang.hexagon.runtime.session import Session

            plan.add("prefill_control", Session.control_bytes(len(stages)))
        # On a streamed process strict turns can share the same workspace.
        for process in range(plan.processes):
            scratch = {"hid": rows * max(c.dim, c.ff) * 2, "partial": rows * c.dim * 4, "queries": rows * c.dim * 2}
            plan.pack((process, "prefill"), [((process, k), size, None) for k, size in scratch.items()], [process])
    plan.add("tokens", max_tokens * 4, sorted({first, last}))
    plan.add("logits", c.vocab * 4, [last])
    plan.add("scores", max_tokens * 4, [last])
    plan.add("sampling", 8, [last])
    embed = ("embed", "embed.scale")
    head = ("head", "head.scale", "final_norm")
    plan.pack("embedding", [tensor(k) for k in embed], [first])
    plan.pack("classifier", [tensor(k) for k in head], [last])

    for st in stages:
        i, procs = st.index, [st.process]
        plan.pack((i, "weights"), [tensor(k, st) for k in q.STACKS], procs, stream_stage=i if streamed else None)
        positions = kv.kv_plan(c, max_pos, st.layers)[2]
        cache_bytes = c.kv_heads * positions * c.head_dim * 2
        for key in ("kv_k", "kv_v"):
            plan.add((i, key), cache_bytes, procs, stream_stage=i if streamed_kv else None, writable=streamed_kv)

        # Absent arguments are never accessed but still need their full
        # formal extents. Keep them private to avoid extra endpoint mappings.
        local = {"x": c.dim * 4, "mix": c.dim * 4, "ff": c.ff * 4, "cand": q.NW * 4 * 4}
        if rows:
            words = -(-max_tokens // rows) * len(st.layers) * workers * PROFILE_WORDS if profile else 1
            local["times"] = words * 8
        if not st.first:
            local.update(dict.fromkeys(embed, 128))
        if not st.last:
            local.update(dict.fromkeys(head, 128))
            local.update(logits=128, scores=max_tokens * 4, sampling=8)
        if not st.first and not st.last:
            local["tokens"] = max_tokens * 4
        plan.pack((i, "scratch"), [((i, k), size, None) for k, size in local.items()], procs)
    return plan


def plan_qwen3(
    c: Config,
    header: dict,
    max_pos: int,
    processes,
    max_tokens: int,
    *,
    target=None,
    streamed=False,
    streamed_kv=False,
    domains=None,
    overlap=False,
    tensor_parallel=False,
    profile_decode=False,
    rows=None,
    workers=4,
    profile=False,
):
    """The layer split balances equal-cost FULL layers plus the two resident
    endpoints.

    Streamed weights keep endpoints and scratch resident. Prefer resident KV when it
    fits, unless explicitly streaming KV with the weights. Space cuts
    evenly to minimize the largest cyclic pair of stage mappings.
    Overlapped prefill overlaps batches of two resident stages on separate
    cDSPs. Tensor parallel runs one gang per process pair, with a resident
    half of the pair's layers on each domain.
    """
    placement = normalize_placement(
        c,
        header,
        max_pos,
        max_tokens,
        processes,
        domains=domains,
        streamed=streamed,
        streamed_kv=streamed_kv,
        overlap=overlap,
        tensor_parallel=tensor_parallel,
        prefill_rows=rows,
        prefill_workers=workers if rows is not None else None,
        profile_prefill=profile,
        profile_decode=profile_decode,
        offline=True,
        target=target,
    )
    return _plan_qwen3(c, header, max_pos, max_tokens, placement)


def _plan_qwen3(c, header, max_pos, max_tokens, placement: Placement):
    from tilelang.hexagon.runtime.session import Session

    _validate_qwen3(c, header)
    processes, domains = placement.processes, placement.domains
    streamed, overlap = placement.streamed, placement.overlap
    rows, workers, profile = placement.rows, placement.workers, placement.profile_prefill
    tp = placement.tensor_parallel
    limit = Session.MAX_PROCESSES * (len(set(domains)) if domains else 1)
    if streamed:
        # With only two stages a current/next pair maps every weight.
        counts = range(min(3, c.layers), c.layers + 1)
    elif tp:
        # A count of pairs. Both ranks of a pair hold the same layers.
        counts = range(1, min(c.layers, MAX_PAIRS) + 1) if processes == "auto" else [processes // 2]
    else:
        most = min(c.layers, limit)
        counts = range(1, most + 1) if processes == "auto" else [processes]

    per_layer = sum(bundle.part_nbytes(header, k, 1) for k in q.STACKS) + c.kv_heads * c.head_dim * max_pos * 4
    # Writable mappings need a cache flush at retirement. Keep the short
    # context path free of that cost even when it needs more weight stages.
    cache_modes = (False, True) if streamed and not placement.streamed_kv else (placement.streamed_kv,)
    for stream_cache, count in product(cache_modes, counts):
        if streamed:
            bounds = [i * c.layers // count for i in range(count + 1)]
        else:
            # Each stage needs at least one layer. Adding each remaining
            # equal increment to the lightest stage minimizes peak load.
            sizes, extra = [1] * count, [0] * count
            extra[0] += sum(bundle.part_nbytes(header, k) for k in ("embed", "embed.scale"))
            extra[-1] += sum(bundle.part_nbytes(header, k) for k in ("head", "head.scale", "final_norm")) + c.vocab * 4
            for _ in range(c.layers - count):
                sizes[min(range(count), key=lambda i: sizes[i] * per_layer + extra[i])] += 1
            bounds = accumulate(sizes, initial=0)
        ranges = [range(a, b) for a, b in pairwise(bounds)]
        parts = _gang_stages(ranges) if tp else _stages(ranges, streamed)
        plan = _qwen3_buffers(
            c,
            header,
            max_pos,
            max_tokens,
            parts,
            streamed,
            arch=placement.arch,
            streamed_kv=stream_cache,
            tensor_parallel=tp,
            overlap=overlap,
            rows=rows,
            workers=workers,
            profile=profile,
        )
        if placement.profile_decode:
            size = prod(prof.shape(max_tokens, q.gang_workers(c))) * 8
            for st in parts:
                plan.add((st.index, "times"), size, [st.process])
        try:
            plan.check()
        except ValueError as error:
            failure = str(error)
            continue
        return parts, plan
    message = f"no Qwen3 placement fits at {max_pos} positions (processes={processes}, streamed={streamed}): {failure}"
    if tp and processes != "auto":
        message += _larger_pairs(_plan_qwen3, c, header, max_pos, max_tokens, placement)
    raise ValueError(message)


def _larger_pairs(plan, c, header, max_pos, max_tokens, placement: Placement) -> str:
    """For a tensor-parallel request that does not fit: the options of more
    process pairs, if their complete `plan` does."""
    for pairs in range(placement.processes // 2 + 1, min(c.layers, MAX_PAIRS) + 1):
        larger = replace(placement, processes=2 * pairs, domains=(3, 4) * pairs)
        try:
            plan(c, header, max_pos, max_tokens, larger)
        except ValueError:
            continue
        return f". Use --processes {larger.processes} or --domains {','.join(map(str, larger.domains))}"
    return ""


def open_qwen3(
    c: Config,
    header: dict,
    path: str,
    device_path: str | None,
    max_pos: int,
    max_tokens: int,
    placement: Placement,
):
    """Share identical stage kernels, including both ranks of each gang."""
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.target import hexagon_arch
    from tilelang.hexagon.runtime.session import Session, lower_kernels

    stages, plan = _plan_qwen3(c, header, max_pos, max_tokens, placement)
    streamed, domains, overlap = placement.streamed, placement.domains, placement.overlap
    tensor_parallel, profile_decode = placement.tensor_parallel, placement.profile_decode
    if tensor_parallel:
        domains = domains[:2] * len(gangs(stages))
    rows, workers, profile = placement.rows, placement.workers, placement.profile_prefill
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}
    target = determine_target("hexagon", return_object=True)
    kernels, indices = [], {}
    prefills, batch_indices = [], {}
    for st in stages:
        key = (st.first, st.last)
        if key not in indices:
            indices[key] = len(kernels)
            func = q.make_decode(
                c,
                shapes,
                max_pos,
                max_tokens,
                st.layers,
                tensor_parallel=tensor_parallel,
                profile=profile_decode,
                streamed_kv=hexagon_arch(target) == "v79" and plan.buffers[st.index, "kv_k"].streamed,
            )
            kernels.append(q.lower_stage(func, target))
        st.kernel = indices[key]
        if rows:
            # Decode takes a runtime layer count. Prefill has fixed layer
            # strides for the tiled KV and the per-batch profile buffer.
            batch_key = (*key, len(st.layers))
            if batch_key not in batch_indices:
                batch_indices[batch_key] = len(prefills)
                slots = PREFILL_SLOTS if overlap else 1
                fn = prefill_w8a8.make_prefill(
                    c,
                    shapes,
                    rows,
                    max_pos,
                    max_tokens,
                    st.layers,
                    workers=workers,
                    profile=profile,
                    target=target,
                    slots=slots,
                    tensor_parallel=tensor_parallel,
                )
                prefills.extend(lower_kernels([(fn, [])], target))
            st.prefill_kernel = batch_indices[batch_key]

    options = {"streamed_budget": plan.streamed_budget} if streamed else {}
    control = lower_kernels([(make_control(max_tokens), [])], target)
    session = Session.of_lowered(
        kernels + prefills + control, dsp_arch=hexagon_arch(target), processes=plan.processes, domains=domains, **options
    )
    try:
        required = q.gang_workers(c) if tensor_parallel else q.NW
        if rows:
            required = max(required, workers)
        if min(session.worker_capacities) < required:
            raise ValueError(f"Qwen3 needs {required} workers on every process")
        bufs = plan.allocate(session, path, device_path)
        if overlap:
            stages[0].prefill_control = bufs["prefill_control"]
        keys = q.GANG_ARGS if tensor_parallel else q.BUFFER_ARGS
        if profile_decode:
            keys = (*keys, "times")
        for st in stages:
            st.kv = [bufs[st.index, k] for k in ("kv_k", "kv_v")]

            def local(k, i=st.index):
                return bufs[i, k] if (i, k) in bufs else bufs[k]

            st.decode = [local(k) for k in keys]
            # Session's static signature describes one layer. Check every
            # stack and cache against the full span before binding the count.
            params = session.kernels[st.kernel].plans
            for name, buf, param in zip(keys, st.decode, params[: len(keys)], strict=True):
                if name in q.LAYER_ARGS and buf.nbytes != len(st.layers) * param.nbytes:
                    raise ValueError(f"invalid {name} buffer for {len(st.layers)} layers")
            if tensor_parallel:
                st.control = bufs["control"]
                st.decode.append(st.rank)
            st.decode.append(len(st.layers))
            if rows:
                st.prefill = [local(k) for k in (*q.STACKS, "embed", "embed.scale", "cos", "sin", "kv_k", "kv_v", "batch_x")]
                st.prefill += [bufs["hid"] if tensor_parallel else bufs[st.process, "hid"]]
                st.prefill += [bufs[st.process, k] for k in ("partial", "queries")]
                st.prefill += [local("prefill_times" if tensor_parallel else "times"), local("tokens")]
                if tensor_parallel:
                    st.prefill += [st.control, st.rank]
        if tensor_parallel:
            # DMA publishes whole worker stripes. Hide the padded last rows.
            bufs["logits"] = bufs["logits"].at(0, c.vocab * 4)
    except BaseException:
        session.close()
        raise
    return session, stages, bufs


# The bits of each dtype of the LFM2-MoE stage kernel's arguments.
_BITS = {"int4": 4, "int8": 8, "uint8": 8, "int32": 32, "float16": 16, "float32": 32}
# The prefill's scratch on each process, which its stages share.
MOE_SCRATCH = ("hid", "queries", "codes", "expert_out")
# A stage's slices of the experts' w1 and w3, the bulk of its weights, map
# as a buffer of their own: with the rest of its slices, a stage of
# LFM2-8B-A1B would pass a buffer's 2 GiB.
MOE_EXPERTS = ("moe.w13", "moe.w13.scale")
# The buffer that tensor-parallel halves load through, unless a layer is larger.
LOAD_BYTES = 32 << 20


def _arg_nbytes(arg: tuple) -> int:
    shape, dtype = arg
    return prod(shape) * _BITS[dtype] // 8


# The rows of each projection, in the ranges that gang members halve.
def _moe_rows(c: Config) -> dict:
    D, F, KV = c.dim, c.moe.ff, c.kv_heads * c.head_dim
    return {
        "conv.in_proj": (D, D, D),
        "attn.qkv": (D, KV, KV),
        "out_proj": (D,),
        "ffn.w13": (c.ff, c.ff),
        "ffn.w2": (D,),
        "moe.w13": (F, F),
        "moe.w2": (D,),
    }


def lfm2_moe_stage_bytes(c: Config, header: dict, max_pos: int, layers: range, members: int = 1) -> int:
    """The bytes a stage of LFM2-MoE's `layers` maps that grow with the model
    and the context: its slices of the stacks (decode_moe_q4.stage_ranges),
    the embedding in the first stage, the head and its logits in the last,
    and its fp32 KV cache and the RoPE tables where it attends. Each of two
    `members` maps half of the projections, the embedding, the head and the KV."""
    parts = {name: bundle.part_nbytes(header, name, count) for name, (_, count) in moe.stage_ranges(c, layers).items() if count}
    split = projection_args(moe.PROJECTIONS)
    total = sum(n // members if name in split else n for name, n in parts.items())
    if layers.start == 0:
        total += sum(bundle.part_nbytes(header, k) for k in ("embed", "embed.scale")) // members
    if layers.stop == c.layers:
        total += sum(bundle.part_nbytes(header, k) for k in ("head", "head.scale")) // members
        total += bundle.part_nbytes(header, "final_norm") + c.vocab * 4
    attention = sum(map(c.is_attention, layers))
    if attention:
        total += 2 * attention * c.kv_heads // members * max_pos * c.head_dim * 4 + 2 * max_pos * c.head_dim // 2 * 4
    return total


def _validate_lfm2_moe(c: Config, header: dict):
    """Check the writer's dtypes, layouts and quantization. The stages check
    the shapes (decode_moe_q4.stage_shapes)."""
    for name in moe.BUNDLE_ARGS:
        t = header["tensors"].get(name)
        if t is None:  # A stack of a kind of layer the model lacks.
            continue
        if name in moe.PROJECTIONS or name == "head":
            bits, group, block = (8, c.dim, HEAD_BLOCK) if name == "head" else (4, GROUP, BLOCK)
            meta = header["quant"].get(name, {})
            if (meta.get("bits"), meta.get("group"), meta.get("block")) != (bits, group, block):
                raise ValueError(f"invalid quantization for {name}")
            dtype, layout = f"int{bits}", "panel"
        elif name == "embed":
            dtype, bits, layout = "int8", 8, "row_major"
        elif name.endswith(".scale") and name != "embed.scale":
            dtype, bits, layout = "float16", 16, "row_major"
        else:
            dtype, bits, layout = "float32", 32, "row_major"
        if (t["dtype"], t["layout"], t["nbytes"]) != (dtype, layout, prod(t["shape"]) * bits // 8):
            raise ValueError(f"invalid dtype, layout or byte count for {name}")


def _lfm2_moe_buffers(
    c: Config,
    header: dict,
    max_pos: int,
    max_tokens: int,
    stages: list[Stage],
    streamed: bool,
    *,
    arch: str,
    rows: int | None = None,
    profile: tuple | None = None,
) -> BufferPlan:
    """Each stage's slices in two packs below 2 GiB, the experts' w1 and w3
    (MOE_EXPERTS) and the rest, which streamed weights map only in the
    stage's turn; its KV cache in resident buffers of their own; its other
    arguments in one more, with 128-byte placeholders for those it never
    reads (decode_moe_q4.stage_shapes). The embedding, the head, the token
    and the RoPE tables map only on the processes whose stages read them.

    With `rows`, the W8A8 prefill's batches: their residual, batch_x, on
    every process, and each process's scratch, which its stages share, as
    they run in turn (prefill_moe_w8a8.prefill_shapes). With `profile`, the
    prefill's (workers, adaptive), each stage's phase profile beside its
    process's scratch (prefill_moe_w8a8.profile_shape)."""
    plan = BufferPlan.for_target(1 if streamed else len(stages), arch, streamed=streamed)
    first, last = stages[0].process, stages[-1].process
    plan.add_generation(last)
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}

    def tensor(key, name, start=0, count=None):
        def fill(buf, path, device_path):
            bundle.load_part(buf, path, header, name, start, count, device_path)

        return key, bundle.part_nbytes(header, name, count), fill

    @cache
    def tables():
        return lfm_rope_tables(c, max_pos)

    attends = sorted({st.process for st in stages if any(map(c.is_attention, st.layers))})
    if attends:
        for j, key in enumerate(("cos", "sin")):
            plan.add(key, max_pos * c.head_dim // 2 * 4, attends, lambda buf, path, device, j=j: buf.write(tables()[j]))
    plan.add("xs", c.dim * 4)
    plan.add("tokens", max_tokens * 4, sorted({first, last}))
    for key, size in (("logits", c.vocab * 4), ("scores", max_tokens * 4), ("sampling", 8)):
        plan.add(key, size, [last])
    plan.pack("embedding", [tensor(k, k) for k in ("embed", "embed.scale")], [first])
    plan.pack("classifier", [tensor(k, k) for k in ("head", "head.scale", "final_norm")], [last])

    for st in stages:
        i, procs = st.index, [st.process]
        args = moe.stage_shapes(c, shapes, st.layers, max_pos, max_tokens)
        if not all(map(c.is_attention, st.layers)):
            # The chat checkpoint copies every conv state to process 0.
            plan.temporary[0] += _arg_nbytes(args["conv_state"])
        packs = {"experts": [], "weights": []}
        for name, (start, count) in moe.stage_ranges(c, st.layers).items():
            if count:
                packs["experts" if name in MOE_EXPERTS else "weights"].append(tensor((i, name), name, start, count))
            else:
                packs["weights"].append(((i, name), _arg_nbytes(args[name]), None))
        for key, parts in packs.items():
            if parts:
                plan.pack((i, key), parts, procs, stream_stage=i if streamed else None)
        local = ["conv_state", "x", "mix", "ff", "part", "cand"]
        if any(map(c.is_attention, st.layers)):
            for key in ("kv_k", "kv_v"):
                plan.add((i, key), _arg_nbytes(args[key]), procs)
        else:
            local += ["kv_k", "kv_v", "cos", "sin"]
        if not st.first:
            local += ["embed", "embed.scale"]
        if not st.last:
            local += ["head", "head.scale", "final_norm", "logits", "scores", "sampling"]
        if not (st.first or st.last):
            local.append("tokens")
        plan.pack((i, "scratch"), [((i, k), _arg_nbytes(args[k]), None) for k in local], procs)
    if rows:
        plan.add("batch_x", rows * c.dim * 4)
        for process in sorted({st.process for st in stages}):
            args = [moe_prefill.prefill_shapes(c, shapes, st.layers, rows, max_pos, max_tokens) for st in stages if st.process == process]
            scratch = [((process, k), max(_arg_nbytes(a[k]) for a in args), None) for k in MOE_SCRATCH]
            if profile:
                for st in stages:
                    if st.process == process:
                        shape = moe_prefill.profile_shape(c, st.layers, rows, max_tokens, *profile)
                        scratch.append(((st.index, "times"), prod(shape) * 8, None))
            plan.pack((process, "prefill"), scratch, [process])
    return plan


def _load_buffer_bytes(c: Config, header: dict) -> int:
    """The size of the buffer that the gangs' halves load through: at least
    one layer's K-slice of every projection."""
    planes = [t["nbytes"] // prod(t["shape"][:2]) for name, t in header["tensors"].items() if name in projection_args(_moe_rows(c))]
    return max(LOAD_BYTES, *planes)


def _lfm2_moe_gang_buffers(
    c: Config,
    header: dict,
    max_pos: int,
    max_tokens: int,
    stages: list[Stage],
    *,
    arch: str,
    rows: int | None = None,
    profile: tuple | None = None,
) -> BufferPlan:
    """Tensor parallel (decode_moe_q4.GANG_ARGS). A process holds its half of
    its pair's projections and experts (_load_halves), KV and conv state. The
    two ranks share the router, norms and conv taps. All processes map the
    residual, the exchanges and the tokens, the last pair the head's outputs.

    With `rows`, the W8A8 prefill's buffers (prefill_moe_w8a8.GANG_ARGS): all
    processes map those that the ranks share, and each has its own scratch
    and, with `profile` (workers, adaptive), its phase profile."""
    from tilelang.hexagon.runtime.session import Session

    plan = BufferPlan.for_target(len(stages), arch, gang=True)
    pairs = gangs(stages)
    plan.add_generation(pairs[-1][0].process)
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}
    split = projection_args(moe.PROJECTIONS)

    @cache
    def tables():
        return lfm_rope_tables(c, max_pos)

    attends = [st.process for st in stages if any(map(c.is_attention, st.layers))]
    if attends:
        for j, key in enumerate(("cos", "sin")):
            plan.add(key, max_pos * c.head_dim // 2 * 4, attends, lambda buf, path, device, j=j: buf.write(tables()[j]))
    conv_bytes = 0
    for pair in pairs:
        layers, procs = pair[0].layers, [st.process for st in pair]
        args = moe.stage_shapes(c, shapes, layers, max_pos, max_tokens, tensor_parallel=True)
        size = {k: _arg_nbytes(a) for k, a in args.items()}
        ranges = moe.stage_ranges(c, layers)

        def tensor(name, start=0, count=None, *, key=pair[0].index, size=size):
            def fill(buf, path, device_path):
                bundle.load_part(buf, path, header, name, start, count, device_path)

            return (key, name), size[name], fill

        common = [tensor(name, *ranges[name]) for name in moe.STACKS if name not in split and ranges[name][1]]
        if pair[0].last:
            common.append(tensor("final_norm"))
            for key in ("logits", "scores", "sampling", "cand"):
                plan.add(key, size[key], procs)
        plan.pack((pair[0].index, "common"), common, procs)
        for st in pair:
            i, own = st.index, [st.process]
            halves = [name for name in split if ranges[name][1]]
            for key, names in (("experts", MOE_EXPERTS), ("weights", [n for n in halves if n not in MOE_EXPERTS])):
                parts = [((i, name), size[name], None) for name in names if name in halves]
                if parts:
                    plan.pack((i, key), parts, own)
            for name, present in (("embed", st.first), ("head", st.last)):
                if present:
                    plan.pack((i, name + "_rows"), [_shard(header, st, name + s, (c.vocab,)) for s in ("", ".scale")], own)
            local = ["conv_state", "part"]
            if st.process in attends:
                for key in ("kv_k", "kv_v"):
                    plan.add((i, key), size[key], own)
            else:
                local += ["kv_k", "kv_v", "cos", "sin"]
            local += [name for name in moe.STACKS if not ranges[name][1]]
            if not st.first:
                local += ["embed", "embed.scale"]
            if not st.last:
                local += ["head", "head.scale", "final_norm", "logits", "scores", "sampling", "cand"]
            plan.pack((i, "scratch"), [((i, k), size[k], None) for k in local], own)
            if ranges["conv"][1]:
                conv_bytes += size["conv_state"]
    # One stage per pair and the control stage of a token stream.
    plan.add("control", Session.control_bytes(len(pairs) + 1))
    for key in ("tokens", "x", "mix", "ff"):
        plan.add(key, size[key])
    if rows:
        sizes = [
            {
                k: _arg_nbytes(a)
                for k, a in moe_prefill.prefill_shapes(c, shapes, pair[0].layers, rows, max_pos, max_tokens, tensor_parallel=True).items()
            }
            for pair in pairs
        ]
        # The pairs run in turn, so one copy serves both.
        for key in moe_prefill.SHARED:
            plan.add(key, max(size[key] for size in sizes))
        for pair, size in zip(pairs, sizes, strict=True):
            for st in pair:
                scratch = [((st.process, k), size[k], None) for k in MOE_SCRATCH if k not in moe_prefill.SHARED]
                if profile:
                    shape = moe_prefill.profile_shape(c, st.layers, rows, max_tokens, *profile)
                    scratch.append(((st.index, "times"), prod(shape) * 8, None))
                plan.pack((st.process, "prefill"), scratch, [st.process])
    # The load buffer is freed before the first chat checkpoint, which copies
    # every conv state to process 0.
    plan.temporary[0] = max(conv_bytes, _load_buffer_bytes(c, header))
    return plan


def _load_halves(session: Session, c: Config, header: dict, stages: list[Stage], bufs: dict, path: str, device_path: str | None):
    """Load each rank's half of every row range of its pair's projections.

    An expert's halves are small and interleaved: LFM2-8B-A1B has over ten
    thousand. One request loads many layers' or experts' rows into a buffer
    on process 0, and one more copies all their halves to both ranks."""
    from tilelang.hexagon.runtime.sequence import MAX_OPERATIONS
    from tilelang.hexagon.runtime.session import Copy

    rows = _moe_rows(c)
    whole = session.buffer(_load_buffer_bytes(c, header), [0])
    for pair in gangs(stages):
        ranges = moe.stage_ranges(c, pair[0].layers)
        for name in projection_args(moe.PROJECTIONS):
            start, count = ranges[name]
            if not count:
                continue
            t, spans = header["tensors"][name], rows[name.removesuffix(".scale")]
            slices = t["shape"][1]
            plane = t["nbytes"] // (t["shape"][0] * slices)
            row = plane // sum(spans)
            batch = min(whole.nbytes // plane, MAX_OPERATIONS // (2 * len(spans)))
            for first in range(0, count * slices, batch):
                n = min(batch, count * slices - first)
                bundle.load_bytes(whole, path, header, name, (start * slices + first) * plane, n * plane, device_path)
                copies = []
                for p in range(n):
                    src, dst = p * plane, (first + p) * plane // 2
                    for span in spans:
                        half = span // 2 * row
                        copies += [Copy(whole, bufs[st.index, name], half, src + st.rank * half, dst) for st in pair]
                        src, dst = src + 2 * half, dst + half
                session.run_sequence(copies)
    whole.free()


def plan_lfm2_moe(
    c: Config,
    header: dict,
    max_pos: int,
    processes,
    max_tokens: int,
    *,
    target=None,
    streamed=False,
    domains=None,
    tensor_parallel=False,
    prefill_rows=None,
):
    """LFM2-MoE's stages and buffers, chosen before any Session.

    The layer split takes the fewest processes that fit (two for
    LFM2-8B-A1B), one stage each, cut where the largest process maps the
    least. Streamed weights take the fewest stages from three, of equal
    layer counts, whose largest pair of consecutive stages fits beside the
    resident KV, endpoints and scratch. `prefill_rows` adds the W8A8
    prefill's buffers ("auto": the adaptive kernel's 1024 rows), None prompts
    through forced decode. Tensor parallel takes the fewest process pairs that
    fit, cut alike.
    """
    placement = normalize_placement(
        c,
        header,
        max_pos,
        max_tokens,
        processes,
        domains=domains,
        streamed=streamed,
        tensor_parallel=tensor_parallel,
        prefill_rows=prefill_rows,
        offline=True,
        target=target,
    )
    return _plan_lfm2_moe(c, header, max_pos, max_tokens, placement)


def _plan_lfm2_moe(c: Config, header: dict, max_pos: int, max_tokens: int, placement: Placement):
    from tilelang.hexagon.runtime.session import Session

    _validate_lfm2_moe(c, header)
    processes, domains, streamed = placement.processes, placement.domains, placement.streamed
    members = 2 if placement.tensor_parallel else 1

    # An adaptive prefill's kernel takes 1024-row batches.
    rows = 1024 if placement.adaptive else placement.rows

    def plan(parts):
        stages = _gang_stages(parts) if placement.tensor_parallel else _stages(parts, streamed)
        return stages, _checked_moe_buffers(c, header, max_pos, max_tokens, stages, placement, rows)

    failure = None
    if streamed:
        # With two stages a current/next pair maps every weight.
        for count in range(min(3, c.layers), c.layers + 1):
            bounds = [i * c.layers // count for i in range(count + 1)]
            try:
                return plan([range(a, b) for a, b in pairwise(bounds)])
            except ValueError as error:
                failure = str(error)
    else:
        # The most stages: of a process each, or of a pair.
        limit = MAX_PAIRS if placement.tensor_parallel else Session.MAX_PROCESSES * (len(set(domains)) if domains else 1)
        cost = cache(partial(lfm2_moe_stage_bytes, c, header, max_pos, members=members))
        for count in range(1, min(c.layers, limit) + 1) if processes == "auto" else [processes // members]:
            empty = BufferPlan.for_target(count, placement.arch)
            cuts = ([range(a, b) for a, b in pairwise((0, *cut, c.layers))] for cut in combinations(range(1, c.layers), count - 1))
            # Report why the best cut of the most processes tried fails.
            failure = None
            for parts in sorted(cuts, key=lambda parts: max(map(cost, parts))):
                worst = max(parts, key=cost)
                if cost(worst) > empty.budget:
                    # The cost is part of a process's mapping, and each later
                    # cut costs at least as much on some process.
                    failure = failure or (
                        f"layers {worst.start} to {worst.stop - 1} need at least {cost(worst)} bytes on a process, "
                        f"{empty.limit} budget {empty.budget} bytes"
                    )
                    break
                try:
                    return plan(parts)
                except ValueError as error:
                    failure = failure or str(error)
    message = f"no LFM2-MoE placement fits at {max_pos} positions (processes={processes}, streamed={streamed}): {failure}"
    if placement.tensor_parallel and processes != "auto":
        message += _larger_pairs(_plan_lfm2_moe, c, header, max_pos, max_tokens, placement)
    raise ValueError(message)


def _checked_moe_buffers(c, header, max_pos, max_tokens, stages, placement: Placement, rows) -> BufferPlan:
    """The buffers of the placement's `stages` with a prefill of `rows`, if they fit."""
    options = {"arch": placement.arch, "rows": rows, "profile": _moe_profile(placement)}
    if placement.tensor_parallel:
        buffers = _lfm2_moe_gang_buffers(c, header, max_pos, max_tokens, stages, **options)
    else:
        buffers = _lfm2_moe_buffers(c, header, max_pos, max_tokens, stages, placement.streamed, **options)
    buffers.check()
    return buffers


def _moe_profile(placement: Placement) -> tuple | None:
    """The (workers, adaptive) of a profiled LFM2-MoE prefill, else None."""
    return (placement.workers, placement.adaptive) if placement.rows and placement.profile_prefill else None


# Lowering errors that a smaller prefill batch avoids.
_VTCM_ERRORS = ("simultaneous VTCM arenas", "bytes of VTCM, more than the target's", "A worker's VTCM arena takes")


def _lfm2_moe_prefills(c: Config, shapes: dict, stages: list[Stage], max_pos: int, max_tokens: int, placement: Placement, target):
    """Lower a prefill kernel for each distinct stage, the adaptive 1024-row
    kernel if the target's VTCM holds it, else 512 rows. Returns the lowered
    kernels and the placement with the rows taken."""
    from tilelang.hexagon.runtime.session import lower_kernels
    from tvm.error import InternalError

    keys = {}
    for st in stages:
        # The prefill writes no token: the same first stage and layer kinds
        # make the same kernel.
        key = (st.first, tuple((c.is_attention(i), c.is_moe_layer(i)) for i in st.layers))
        st.prefill_kernel = keys.setdefault(key, len(keys))
    distinct = {}
    for st in stages:
        distinct.setdefault(st.prefill_kernel, st.layers)
    grid = {"workers": placement.workers, "profile": placement.profile_prefill, "tensor_parallel": placement.tensor_parallel}
    for rows in (1024, 512) if placement.adaptive else (placement.rows,):
        adaptive = placement.adaptive and rows == 1024
        kernels = [
            (moe_prefill.make_prefill(c, shapes, rows, max_pos, max_tokens, distinct[i], adaptive=adaptive, target=target, **grid), [])
            for i in range(len(keys))
        ]
        try:
            return lower_kernels(kernels, target), replace(placement, rows=rows, adaptive=adaptive)
        except InternalError as error:
            if not adaptive or not any(msg in str(error) for msg in _VTCM_ERRORS):
                raise


def open_lfm2_moe(c: Config, header: dict, path: str, device_path: str | None, max_pos: int, max_tokens: int, placement: Placement):
    """Plan before lowering. Stages of the same layer kinds share a kernel.
    Then allocate, load and bind each stage's arguments. Returns the Session,
    the stages, the buffers and the placement, whose prefill rows are the
    ones the target's VTCM holds."""
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.target import hexagon_arch
    from tilelang.hexagon.runtime.session import Session, lower_kernels

    stages, plan = _plan_lfm2_moe(c, header, max_pos, max_tokens, placement)
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}
    target = determine_target("hexagon", return_object=True)
    kernels, indices = [], {}
    for st in stages:
        # A stage kernel unrolls its layers: the same kinds in the same order,
        # and the same ends, make the same kernel.
        key = (st.first, st.last, tuple((c.is_attention(i), c.is_moe_layer(i)) for i in st.layers))
        if key not in indices:
            indices[key] = len(kernels)
            kernels.append((moe.make_decode(c, shapes, max_pos, max_tokens, st.layers, tensor_parallel=placement.tensor_parallel), []))
        st.kernel = indices[key]
    lowered = lower_kernels(kernels, target)
    if placement.rows:
        prefills, taken = _lfm2_moe_prefills(c, shapes, stages, max_pos, max_tokens, placement, target)
        if taken != placement:
            # The same stages, with the smaller batch's scratch.
            plan = _checked_moe_buffers(c, header, max_pos, max_tokens, stages, taken, taken.rows)
            placement = taken
        lowered += prefills
    lowered += lower_kernels([(make_control(max_tokens), [])], target)
    options = {"streamed_budget": plan.streamed_budget} if placement.streamed else {}
    domains = placement.domains
    if placement.tensor_parallel:
        domains = domains[:2] * len(gangs(stages))
    session = Session.of_lowered(lowered, dsp_arch=hexagon_arch(target), processes=plan.processes, domains=domains, **options)
    try:
        required = max(NW, placement.workers or 0)
        if min(session.worker_capacities) < required:
            raise ValueError(f"LFM2-MoE needs {required} workers on every process, for its decode and its prefill (--workers)")
        bufs = plan.allocate(session, path, device_path)
        if placement.tensor_parallel:
            _load_halves(session, c, header, stages, bufs, path, device_path)
        _bind_lfm2_moe(session, stages, bufs, prefill=(c, shapes, placement.rows, max_pos, max_tokens) if placement.rows else None)
    except BaseException:
        session.close()
        raise
    return session, stages, bufs, placement


def _bind_lfm2_moe(session: Session, stages: list[Stage], bufs: dict, *, prefill=None):
    """Each stage's arguments by name: its own buffer where it has one, else
    its pair's, else the shared one, and with `prefill` (c, shapes, rows, max_pos,
    max_tokens), its prefill's, the scratch a view of its process's or, in a
    gang, of the shared one, and the stage's phase profile if the plan has
    one. Each must be its kernel parameter's size exactly."""
    decodes = len({st.kernel for st in stages})

    def check(st, kernel, names, args):
        params = session.kernels[kernel].plans[: len(names)]
        for name, buf, param in zip(names, args, params, strict=True):
            if buf.nbytes != param.nbytes:
                raise ValueError(f"stage {st.index}'s {name} buffer has {buf.nbytes} bytes, its kernel takes {param.nbytes}")

    for st in stages:

        def arg(key, st=st):
            # A pair's common buffers go by its rank zero.
            for k in ((st.index, key), (st.index - (st.rank or 0), key)):
                if k in bufs:
                    return bufs[k]
            return bufs[key]

        names = moe.BUFFER_ARGS if st.rank is None else moe.GANG_ARGS
        st.decode = [arg(k) for k in names]
        st.kv = [arg("kv_k"), arg("kv_v")]
        st.conv_state = arg("conv_state")
        check(st, st.kernel, names, st.decode)
        if st.rank is not None:
            st.control = bufs["control"]
            st.decode.append(st.rank)
        if prefill:
            c, shapes, rows, max_pos, max_tokens = prefill
            tp = st.rank is not None
            a = moe_prefill.prefill_shapes(c, shapes, st.layers, rows, max_pos, max_tokens, tensor_parallel=tp)
            shared = moe_prefill.SHARED if tp else ()
            scratch = {k: bufs[k if k in shared else (st.process, k)].at(0, _arg_nbytes(a[k])) for k in {*MOE_SCRATCH, *shared}}
            names = moe_prefill.GANG_ARGS if tp else moe_prefill.BUFFER_ARGS
            if (st.index, "times") in bufs:
                # After the tokens, before a gang's control page.
                end = names.index("tokens") + 1
                scratch["times"], names = bufs[st.index, "times"], (*names[:end], "times", *names[end:])
            st.prefill = [scratch[k] if k in scratch else arg(k) for k in names]
            check(st, decodes + st.prefill_kernel, names, st.prefill)
            if tp:
                st.prefill.append(st.rank)
