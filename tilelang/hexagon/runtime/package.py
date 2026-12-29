"""Offline Sessions, and packages a client replays without Python.

An :class:`OfflineSession` lowers and builds its kernels like a
:class:`~.session.Session` but contacts no device. It records the allocations,
host writes, file loads, kernel calls and sequences made on it as the package's
*setup*. A *program* is one more request, kept as a template whose
:class:`Param` scalars are filled in for each call:

    files = {"weights": FileSpec("/data/local/tmp/model.bin", size)}
    with OfflineSession([(step, [])], files=files) as s:
        weights, state = s.buffer(size), s.buffer(4096)
        weights.load("/data/local/tmp/model.bin")
        stages = [(s.kernels[0], 0, [weights, state, s.STEP + Param("first")])]
        s.program("decode", lambda: s.pipeline(stages, Param("steps"), dynamic=True))
        s.view("state", state)
        s.write_package("model.package")

:func:`offline` makes existing code that opens a Session open an offline one.
:func:`load_package` reads a package back.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import NamedTuple

from . import sequence, session
from .client import Executable, build_executable
from .config import hlos
from .sequence import Run, SequenceResult, SequenceTiming
from .session import DeviceBuffer, Param, PipelineResult, Session

FORMAT = 1
MANIFEST, SETUP, REQUESTS = "manifest.json", "setup.bin", "requests.bin"

# What Session.worker_capacity reports on each architecture's supported device.
WORKER_CAPACITY = {"v79": 6, "v73": 4}

_ALIGN = 128
_MAX_PATH = 1023  # bytes of a path the agent accepts
_SCALARS = {"int32_t": "int32", "uint32_t": "uint32", "float": "float32"}
_CODES = {"int32": "<i", "uint32": "<I", "float32": "<f"}
_RANGES = {"int32": (-(1 << 31), (1 << 31) - 1), "uint32": (0, (1 << 32) - 1)}
# Both pipeline headers start with the operation byte and one int32.
_STEPS_OFFSET = struct.calcsize("<Bi")
_BUFFER_KINDS = (session._RESIDENT, session._STREAMED, session._WORD, session._WHEN, session._UNLESS)


class FileSpec(NamedTuple):
    """A file on the device: the path the code loads it from, and its size."""

    device_path: str
    nbytes: int


# ---- settings and the offline context ---------------------------------------
@dataclass(frozen=True)
class _Settings:
    worker_capacity: int | None = None
    files: Mapping[str, FileSpec] = field(default_factory=dict)

    def capacity(self, arch: str | None) -> int:
        if self.worker_capacity is not None:
            return self.worker_capacity
        if arch not in WORKER_CAPACITY:
            raise ValueError(f"the worker capacity of {arch} is not known offline, pass worker_capacity=")
        return WORKER_CAPACITY[arch]

    def session_class(self, cls):
        if cls is Session:
            return OfflineSession
        if not issubclass(cls, OfflineSession):
            raise RuntimeError(f"{cls.__name__} would open a live session inside package.offline()")
        return cls


def _checked_files(files) -> dict[str, FileSpec]:
    checked, paths = {}, set()
    for name, spec in files.items():
        path, nbytes = spec
        if not isinstance(name, str) or not name or name == SETUP:
            raise ValueError(f"{name!r} cannot name a package file")
        if not isinstance(path, str) or not 0 < len(path.encode()) <= _MAX_PATH or path in paths:
            raise ValueError(f"file {name!r} needs a device path of its own, of at most {_MAX_PATH} bytes")
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError(f"file {name!r} needs its size in bytes")
        paths.add(path)
        checked[name] = FileSpec(path, nbytes)
    return checked


@contextlib.contextmanager
def offline(*, worker_capacity: int | None = None, files: Mapping[str, FileSpec] | None = None):
    """Open every Session made in this context offline.

    ``Session(...)`` and ``Session.of_lowered(...)`` return an
    :class:`OfflineSession`, and ``device_worker_capacity`` answers with
    ``worker_capacity``, by default the architecture's. A setting left out
    comes from the enclosing context. Not for use from several threads.
    """
    if worker_capacity is not None and (type(worker_capacity) is not int or worker_capacity < 1):
        raise ValueError("worker_capacity must be a positive integer")
    previous = session._offline
    settings = previous or _Settings()
    if worker_capacity is not None:
        settings = replace(settings, worker_capacity=worker_capacity)
    if files is not None:
        settings = replace(settings, files=_checked_files(files))
    session._offline = settings
    try:
        yield
    finally:
        session._offline = previous


# ---- programs ---------------------------------------------------------------
@dataclass(frozen=True)
class Program:
    """One request template. ``record`` is its manifest entry."""

    record: dict
    request: bytes

    def encode(self, **params) -> bytes:
        """The request with every parameter filled in."""
        specs = {spec["name"]: spec for spec in self.record["params"]}
        if params.keys() != specs.keys():
            raise TypeError(f"program {self.record['name']} takes parameters {sorted(specs)}, got {sorted(params)}")
        words = {}
        for name, value in params.items():
            spec = specs[name]
            if spec["type"] != "float32":
                value = sequence._integer(value, f"parameter {name}")
                if not spec["min"] <= value <= spec["max"]:
                    raise ValueError(f"parameter {name} must be from {spec['min']} to {spec['max']}, not {value}")
            words[name] = struct.pack(_CODES[spec["type"]], value)
        wire = bytearray(self.request)
        for patch in self.record["patches"]:
            wire[patch["offset"] : patch["offset"] + 4] = words[patch["param"]]
        return bytes(wire)


def _marker(place: int) -> bytes:
    """Four nonzero bytes naming a place: a positive int32 and a normal float32."""
    return bytes([1 + place % 127, 1 + place // 127 % 127, 1 + place // 127**2, 0x41])


def _find_markers(base: bytes, marked: bytes, count: int) -> list[int]:
    """The offset of each marker, from the same request encoded with zeros."""
    offsets, at = {}, 0
    if len(base) == len(marked):
        while at < len(base):
            if base[at] == marked[at]:
                at += 1
                continue
            low, middle, high, _ = marked[at : at + 4].ljust(4, b"\0")
            place = low - 1 + 127 * (middle - 1) + 127**2 * (high - 1)
            if marked[at : at + 4] != (_marker(place) if 0 <= place < count else None) or place in offsets:
                break
            offsets[place] = at
            at += 4
    if at < len(base) or len(offsets) != count:
        raise RuntimeError("could not locate the parameters in the encoded request")
    return [offsets[place] for place in range(count)]


def _samples(specs, seed: str):
    """Parameter sets to check a template with: each type's extremes, then random ones."""
    rng = random.Random(seed)
    floats = [0.0, -0.0, 1.0, -2.75, 0.1, math.inf, -struct.unpack("<f", b"\xff\xff\x7f\x7f")[0], 1e-45]

    def extremes(spec):
        if spec["type"] == "float32":
            return floats
        low, high = spec["min"], spec["max"]
        return [min(max(value, low), high) for value in (0, low, high, 1, -1)]

    choices = {spec["name"]: extremes(spec) for spec in specs}
    for i in range(len(floats)):
        yield {name: values[i % len(values)] for name, values in choices.items()}
    for _ in range(8):
        yield {
            spec["name"]: rng.uniform(-1e6, 1e6) if spec["type"] == "float32" else rng.randint(spec["min"], spec["max"]) for spec in specs
        }


def _fill(plan, value, fill):
    """`value` with its Param, if any, replaced by fill(name, type)."""
    step = isinstance(value, session._Step)
    param = value.first if step else value
    if plan is None or not isinstance(param, Param):
        return value  # The encoder reports a wrong number of arguments.
    if not plan.is_scalar:
        raise TypeError(f"{param} stands for a scalar, not for buffer argument {plan.index}")
    filled = fill(param.name, _SCALARS[plan.ctype])
    return session._Step(filled) if step else filled


def _fill_args(kernel, args, fill) -> list:
    return [_fill(kernel.plans[i] if i < len(kernel.plans) else None, value, fill) for i, value in enumerate(args)]


def _members(stage) -> list:
    if isinstance(stage, Session.Stage):
        stage = stage.members
    return list(stage) if not stage or isinstance(stage[0], (list, tuple)) else [stage]


def _fill_stage(stage, fill):
    members = [(kernel, process, _fill_args(kernel, args, fill)) for kernel, process, args in _members(stage)]
    return replace(stage, members=members) if isinstance(stage, Session.Stage) else members


def _describe(plan, value) -> str:
    if isinstance(value, DeviceBuffer):
        return f"{'streamed' if value.streamed else 'buffer'} {value.id}+{value.offset}"
    if isinstance(value, Session.Word):
        return f"word {value.buffer.id}+{value.buffer.offset + value.offset}"
    if isinstance(value, session._Step):
        return f"step + {_describe(plan, value.first)}"
    if isinstance(value, Param):
        return f"param {value.name}"
    return f"{_SCALARS[plan.ctype]} {value}"


def _describe_call(kernel, process, args) -> dict:
    return {"kernel": kernel.name, "process": process, "args": [_describe(*pair) for pair in zip(kernel.plans, args)]}


def _describe_stage(stage) -> dict:
    described = {"members": [_describe_call(*member) for member in _members(stage)]}
    if isinstance(stage, Session.Stage):
        if stage.ring_depth:
            described["ring_depth"] = stage.ring_depth
        for guard in ("when", "unless"):
            if getattr(stage, guard) is not None:
                described[guard] = _describe(None, getattr(stage, guard))
    return described


def _describe_operation(op) -> dict:
    if isinstance(op, Run):
        return _describe_call(op.kernel, 0, op.args)
    src, dst = (f"buffer {b.id}+{b.offset + at}" for b, at in ((op.src, op.src_offset), (op.dst, op.dst_offset)))
    return {"copy": src, "to": dst, "size": sequence._integer(op.nbytes, "copy size")}


@dataclass
class _Call:
    """The one call a program makes. ``encode(fill, steps)`` runs the ordinary
    encoder with values in place of the parameters."""

    encode: Callable[[Callable, int], bytes]
    describe: Callable[[], dict]  # after encode: the rest of the manifest entry
    buffers: Callable[[], set[int]]  # after encode: the buffers the request names
    steps: object = None
    stages: int = 0


# ---- the session --------------------------------------------------------------
class OfflineSession(Session):
    """A :class:`Session` that records its calls and contacts no device.

    Takes Session's arguments, ``worker_capacity`` (the grid workers of every
    process, by default the architecture's) and ``files``, the
    :class:`FileSpec` of each file on the device that buffers load, by name.
    Kernel calls and sequences outside :meth:`program` join the setup and must
    succeed when it is replayed. They take resident buffers and scalars only.
    Nothing can be read back, and pipelines run only in programs.
    """

    def __init__(self, kernels, *, worker_capacity: int | None = None, files: Mapping[str, FileSpec] | None = None, **options):
        with offline(worker_capacity=worker_capacity, files=files):
            super().__init__(kernels, **options)

    @classmethod
    def of_lowered(cls, lowered, *, worker_capacity: int | None = None, files: Mapping[str, FileSpec] | None = None, **options):
        with offline(worker_capacity=worker_capacity, files=files):
            return super().of_lowered(lowered, **options)

    def _connect(self, serial, ready_timeout) -> None:
        settings = session._offline
        self._capacities = dict.fromkeys(range(self.processes), settings.capacity(self._dsp_arch))
        self._files = dict(settings.files)
        self._hlos = hlos()
        self._setup, self._requests = [], bytearray()
        self._stored, self._setup_bytes = {}, 0  # digest -> offset in setup.bin
        self._programs, self._views = {}, {}
        self._pinned = {}  # buffer id -> the program or view that names it
        self._captured = None  # the calls of the program being exported
        self._closed = False

    def close(self) -> None:
        """Invalidate the buffers. The recorded data stays, for :meth:`write_package`."""
        if getattr(self, "_closed", True):
            return
        self._closed = True
        for allocation in self._allocations.values():
            allocation.alive = False
        self._allocations = {}

    @contextlib.contextmanager
    def _exchange(self, timeout=None):
        if self._closed:
            raise ValueError("the Hexagon session is closed")
        yield

    # ---- setup ------------------------------------------------------------
    @property
    def setup(self) -> tuple[dict, ...]:
        """The steps recorded so far, as the manifest lists them."""
        return tuple(dict(record) for record in self._setup)

    def _store_request(self, wire: bytes) -> dict:
        at = len(self._requests)
        self._requests += wire
        return {"offset": at, "size": len(wire)}

    def _record(self, op: str, wire: bytes, **fields) -> None:
        self._setup.append({"op": op, "request": self._store_request(wire), **fields})

    def _outside_program(self, what: str) -> None:
        if self._captured is not None:
            raise ValueError(f"{what} belongs in the setup, not in a program's call")

    def _allocate(self, request: bytes) -> int:
        self._allocation_request = request
        # The agent's rule.
        return next((i for i in range(session._MAX_BUFFERS) if i not in self._allocations), -1)

    def buffer(
        self, nbytes: int, processes=None, *, streamed: bool = False, writable: bool = False, dma_only: bool = False
    ) -> DeviceBuffer:
        buf = super().buffer(nbytes, processes, streamed=streamed, writable=writable, dma_only=dma_only)
        self._record(
            "alloc",
            self._allocation_request,
            id=buf.id,
            generation=buf._allocation.generation,
            size=buf.nbytes,
            processes=list(buf.processes),
            streamed=streamed,
            writable=writable,
            **({"dma_only": True} if dma_only else {}),
        )
        return buf

    def _free(self, bid: int, allocation) -> None:
        self._outside_program("DeviceBuffer.free")
        if bid in self._pinned:
            raise ValueError(f"buffer {bid} is used by {self._pinned[bid]} and must stay allocated")
        self._record("free", self._free_request(bid, allocation.streamed), id=bid, streamed=allocation.streamed)
        allocation.alive = False
        del self._allocations[bid]

    def _record_load(self, bid: int, offset: int, size: int, name: str, start: int, expect: int) -> None:
        request = self._load_request(bid, offset, size, start)
        self._record("load", request, id=bid, offset=offset, size=size, file=name, start=start, expect=expect)

    def _write(self, bid: int, offset: int, raw: bytes | memoryview) -> None:
        self._outside_program("DeviceBuffer.write")
        if not len(raw):
            return
        key = hashlib.sha256(raw).digest()
        if key not in self._stored:
            with open(os.path.join(self._workdir, SETUP), "ab") as f:
                f.write(raw)
                f.write(bytes(-len(raw) % _ALIGN))
            self._stored[key] = self._setup_bytes
            self._setup_bytes += len(raw) + -len(raw) % _ALIGN
        self._record_load(bid, offset, len(raw), SETUP, self._stored[key], len(raw))

    def _load(self, bid: int, offset: int, nbytes: int, path: str, start: int) -> int:
        self._outside_program("DeviceBuffer.load")
        name = next((name for name, spec in self._files.items() if spec.device_path == path), None)
        if name is None:
            raise ValueError(f"declare {path!r} in files= to load it offline")
        start = sequence._integer(start, "a load's start")
        if start < 0:
            raise ValueError("a load starts at byte 0 or later")
        expect = min(nbytes, max(0, self._files[name].nbytes - start))
        self._record_load(bid, offset, nbytes, name, start, expect)
        return expect

    def _read(self, bid: int, offset: int, n: int) -> bytes:
        raise RuntimeError("DeviceBuffer.read needs a device, an offline Session has none")

    def last_run_seconds(self) -> float:
        """Zero: nothing runs offline."""
        return 0.0

    def _run(self, kernel, given: list, process: int):
        for i, (plan, value) in enumerate(zip(kernel.plans, given)):
            if not plan.is_scalar and not isinstance(value, DeviceBuffer):
                raise ValueError(f"argument {i} of {kernel.name} must be a resident buffer offline, inline tensors are not recorded")
        if self._captured is None:
            self._record("run", self._run_request(kernel, given, process).wire, call=_describe_call(kernel, process, given))
            return
        self._captured.append(
            _Call(
                lambda fill, steps: self._run_request(kernel, _fill_args(kernel, given, fill), process).wire,
                lambda: {"reply": "run", "retire": [], "calls": [_describe_call(kernel, process, given)]},
                lambda: {value.id for value in given if isinstance(value, DeviceBuffer)},
            )
        )

    def run_sequence(self, operations, *, timeout: float = session.CALL_TIMEOUT) -> SequenceResult:
        """Record a sequence. The result is a success with zero timings."""
        if self._closed:
            raise ValueError("the Hexagon session is closed")
        operations = tuple(islice(operations, sequence.MAX_OPERATIONS + 1))
        session._timeout_seconds(timeout, "sequence timeout")
        runs = tuple(SequenceTiming(i, op.kernel.index, 0) for i, op in enumerate(operations) if isinstance(op, Run))
        counts = {"operations": len(operations), "runs": len(runs)}

        def encode(fill, steps=None):
            filled = [Run(op.kernel, _fill_args(op.kernel, op.args, fill)) if isinstance(op, Run) else op for op in operations]
            return sequence.encode(self, filled)[1]

        def buffers():
            values = [value for op in operations for value in (op.args if isinstance(op, Run) else (op.src, op.dst))]
            return {value.id for value in values if isinstance(value, DeviceBuffer)}

        if self._captured is None:
            self._record("sequence", sequence.encode(self, operations)[1], **counts)
        else:

            def describe():
                return {"reply": "sequence", "retire": [], **counts, "calls": [_describe_operation(op) for op in operations]}

            self._captured.append(_Call(encode, describe, buffers))
        return SequenceResult(len(operations), runs, 0)

    def pipeline(self, stages, steps, *, prefetch=None, control=None, dynamic=False, on_event=None, debug_words=False) -> PipelineResult:
        """The call of a :meth:`program`. Raises outside one."""
        if self._captured is None:
            raise RuntimeError("Session.pipeline runs offline only as the call of OfflineSession.program")
        stages = list(stages)
        request = None

        def encode(fill, steps):
            nonlocal request, control
            filled = [_fill_stage(stage, fill) for stage in stages]
            request = self._pipeline_request(filled, steps, prefetch, control, dynamic, on_event, debug_words)
            # The program needs its control buffer for as long as it can run.
            control = control or request.temporary
            return request.wire

        def describe():
            # Status bytes after which the agent's processes cannot be used.
            retire = [session._STREAM_ERROR] if request.grouped else []
            if request.grouped and (request.dynamic or self._multiple_domains or self._recycle_iova):
                retire.append(session._TURN_TIMEOUT)
            described = {
                "reply": "dynamic" if request.dynamic else "status",
                "retire": retire,
                "stages": len(stages),
                "processes": [{"process": p, "stages": [stage.index for stage in local]} for p, local in request.groups.items()],
                "calls": [_describe_stage(stage) for stage in stages],
            }
            return described | ({"steps_param": steps.name} if isinstance(steps, Param) else {"steps": request.steps})

        def buffers():
            words = (stage.words for local in request.groups.values() for stage in local)
            used = {w[i + 1] for w in words for i in range(0, len(w), 3) if w[i] in _BUFFER_KINDS}
            return used | ({control.id} if control else set()) | ({self._schedule_id} if request.dynamic else set())

        self._captured.append(_Call(encode, describe, buffers, steps, len(stages)))
        return PipelineResult(0, False)

    def pipeline_batch(self, items, *, call_limit_ms, control=None) -> session.PipelineBatchResult:
        """Record a fixed batch, including its per-item limit. Timings are zero."""
        if self._closed:
            raise ValueError("the Hexagon session is closed")
        used = set()
        wire, temporary = self._batch_request(items, call_limit_ms, control, used)
        fields = {"items": len(items), "call_limit_ms": call_limit_ms}
        if self._captured is None:
            self._record("batch", wire, **fields)
            if temporary is not None:
                temporary.free()
        else:

            def describe():
                return {"reply": "batch", "retire": [session._STREAM_ERROR, session._TURN_TIMEOUT], **fields}

            self._captured.append(_Call(lambda fill, steps: wire, describe, lambda: used))
        return session.PipelineBatchResult((0,) * len(items), 0)

    # ---- export -----------------------------------------------------------
    def program(self, name: str, call: Callable[[], object], *, max_steps: int | None = None) -> Program:
        """Export the one kernel call, pipeline, fixed batch or sequence that ``call()``
        makes on this session as the program ``name``.

        A :class:`Param` can replace a scalar argument, the ``k`` of
        ``Session.STEP + k`` and a pipeline's ``steps``. The streamed and IOVA
        budgets are checked for ``max_steps`` steps, by default for as many as
        the wire format allows, and the parameter is limited to that. Buffers
        the call allocates, and the schedule and control pages it needs, join
        the setup.

        The template is compared with the ordinary encoder's requests for
        several parameter sets, and a difference raises RuntimeError.
        """
        if self._closed:
            raise ValueError("the Hexagon session is closed")
        self._outside_program("OfflineSession.program")
        if not isinstance(name, str) or not name or name in self._programs:
            raise ValueError(f"a program needs a name of its own, not {name!r}")
        self._captured = captured = []
        try:
            call()
        finally:
            self._captured = None
        if len(captured) != 1:
            raise ValueError(f"program {name!r} must make exactly one request, not {len(captured)}")
        (made,) = captured
        steps, top = made.steps, made.steps
        specs = {}
        if isinstance(steps, Param):
            top = min((1 << 31) - 1, ((1 << 32) - 1) // max(made.stages, 1))
            if max_steps is not None:
                if type(max_steps) is not int or not 1 <= max_steps <= top:
                    raise ValueError(f"max_steps must be an integer from 1 to {top}")
                top = max_steps
            specs[steps.name] = {"name": steps.name, "type": "int32", "min": 0, "max": top}
        elif max_steps is not None:
            raise ValueError("max_steps requires a Param as the pipeline's steps")

        places = []

        def zero(param, kind):
            spec = specs.setdefault(param, {"name": param, "type": kind} | dict(zip(("min", "max"), _RANGES.get(kind, ()))))
            if spec["type"] != kind:
                raise ValueError(f"parameter {param} of program {name!r} is both {spec['type']} and {kind}")
            places.append((param, kind))
            return 0.0 if kind == "float32" else 0

        marks = iter(range(1 << 32))
        base = bytearray(made.encode(zero, top))
        marked = made.encode(lambda param, kind: struct.unpack(_CODES[kind], _marker(next(marks)))[0], top)
        patches = [
            {"offset": at, "param": param, "type": kind}
            for at, (param, kind) in zip(_find_markers(bytes(base), marked, len(places)), places)
        ]
        if isinstance(steps, Param):
            base[_STEPS_OFFSET : _STEPS_OFFSET + 4] = bytes(4)
            patches.insert(0, {"offset": _STEPS_OFFSET, "param": steps.name, "type": "int32"})
        record = {"name": name, "params": list(specs.values()), "patches": patches, **made.describe()}
        _check_json(record, f"program {name!r}")
        program = Program(record, bytes(base))
        for values in _samples(record["params"], name):
            expected = made.encode(
                lambda param, kind, values=values: values[param], values[steps.name] if isinstance(steps, Param) else steps
            )
            if program.encode(**values) != expected:
                raise RuntimeError(f"program {name!r} differs from the ordinary encoding for {values}")
        self._programs[name] = program
        for bid in made.buffers():
            self._pinned.setdefault(bid, f"program {name!r}")
        return program

    def view(self, name: str, buffer: DeviceBuffer, *, dma_only: bool = False) -> None:
        """Name the bytes of ``buffer`` that the package's user reads or writes."""
        if not isinstance(name, str) or not name or name in self._views:
            raise ValueError(f"a view needs a name of its own, not {name!r}")
        if buffer.session is not self:
            raise ValueError("a view's buffer must belong to this session")
        allocation = buffer._live_allocation()
        if dma_only is not allocation.dma_only:
            raise ValueError("view dma_only must match its allocation")
        if dma_only and (buffer.nbytes != allocation.nbytes or any(v["buffer"] == buffer.id for v in self._views.values())):
            raise ValueError("a dma_only view must own its entire allocation exclusively")
        self._views[name] = {"name": name, "buffer": buffer.id, "offset": buffer.offset, "size": buffer.nbytes}
        if dma_only:
            self._views[name]["dma_only"] = True
        self._pinned.setdefault(buffer.id, f"view {name!r}")

    def write_package(
        self,
        path,
        *,
        user: Mapping | None = None,
        extra: Mapping[str, bytes] | None = None,
        overwrite: bool = False,
        executable: bool | Executable = False,
        verbose: bool = False,
    ) -> None:
        """Write the package directory ``path``, which appears complete or not at all.

        ``user`` is the caller's own part of the manifest: dicts, lists,
        strings, integers and booleans. ``extra`` holds the contents of further
        files for the caller's program, by name. An existing directory must be empty,
        or hold a package that ``overwrite=True`` replaces.

        ``executable=True`` builds the command-line tool ``tl_package`` for the
        package's device and adds it. An :class:`~.client.Executable` builds
        other sources against the same client.
        """
        skel = os.path.basename(self._artifacts.dsp_skel)
        requests = bytearray(self._requests)
        programs = []
        for program in self._programs.values():
            programs.append({**program.record, "request": {"offset": len(requests), "size": len(program.request)}})
            requests += program.request
        manifest = {
            "format": FORMAT,
            "iface": self._iface,
            "skel": skel,
            "target": {
                "arch": self._dsp_arch,
                "hlos": self._hlos,
                "domains": list(self.domains),
                "multiple_domains": self._multiple_domains,
                "workers": list(self.worker_capacities),
                "streamed_budget": self.streamed_budget,
                "iova_budget": self.iova_budget,
                "recycle_iova": self._recycle_iova,
                "rpc_pm_qos": self._rpc_pm_qos,
            },
            "data": [{"name": SETUP, "size": self._setup_bytes}, {"name": REQUESTS, "size": len(requests)}],
            "files": [{"name": name, "path": spec.device_path, "size": spec.nbytes} for name, spec in self._files.items()],
            "setup": self._setup,
            "programs": programs,
            "views": list(self._views.values()),
            "user": {} if user is None else user,
        }
        if not isinstance(manifest["user"], dict):
            raise ValueError("user must be a dict")
        if executable is True:
            executable = Executable()
        if executable:
            if not isinstance(executable, Executable):
                raise TypeError("executable must be a bool or an Executable")
            if executable.name in (MANIFEST, SETUP, REQUESTS, skel):
                raise ValueError(f"the package has another file named {executable.name}")
            manifest["executable"] = executable.name
        extra = dict(extra or {})
        for name in extra:
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", name):
                raise ValueError(f"{name!r} is not a file name for a package")
            if name in (MANIFEST, SETUP, REQUESTS, skel, manifest.get("executable")):
                raise ValueError(f"the package has another file named {name}")
        _check_json(manifest, "manifest")
        # Follow a symbolic link, so that the directory it names is replaced.
        path = os.path.realpath(path)
        _check_destination(path, overwrite)
        program = self._build_executable(executable, verbose) if executable else None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        staging = tempfile.mkdtemp(prefix=f".{os.path.basename(path)}.", dir=os.path.dirname(path))
        try:
            new, old = os.path.join(staging, "new"), os.path.join(staging, "old")
            os.mkdir(new)
            with open(os.path.join(new, MANIFEST), "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, allow_nan=False, indent=1)
                f.write("\n")
            with open(os.path.join(new, REQUESTS), "wb") as f:
                f.write(requests)
            if self._setup_bytes:
                shutil.copyfile(os.path.join(self._workdir, SETUP), os.path.join(new, SETUP))
            else:
                open(os.path.join(new, SETUP), "wb").close()
            shutil.copyfile(self._artifacts.dsp_skel, os.path.join(new, skel))
            for name, contents in extra.items():
                with open(os.path.join(new, name), "wb") as f:
                    f.write(contents)
            if program:
                shutil.copyfile(program, os.path.join(new, executable.name))
                os.chmod(os.path.join(new, executable.name), 0o755)
            if os.path.isdir(path):
                os.rename(path, old)
            try:
                os.rename(new, path)
            except BaseException:
                if os.path.isdir(old):
                    os.rename(old, path)
                raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _build_executable(self, executable: Executable, verbose: bool) -> str:
        if hlos() != self._hlos:
            raise RuntimeError(f"the session was opened for {self._hlos}, TILELANG_HEXAGON_HLOS is now {hlos()}")
        workdir = os.path.join(tempfile.mkdtemp(prefix="client_", dir=self._workdir), "project")
        return build_executable(
            executable, self._workdir, workdir, self._iface, sdk=self._sdk, arch=self._dsp_arch, hlos=self._hlos, verbose=verbose
        )


def _check_destination(path: str, overwrite: bool) -> None:
    if not os.path.lexists(path):
        return
    if not os.path.isdir(path):
        raise FileExistsError(f"{path} is not a directory")
    if not os.listdir(path):
        return
    if not overwrite:
        raise FileExistsError(f"{path} is not empty, pass overwrite=True to replace a package")
    try:
        with open(os.path.join(path, MANIFEST), encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        manifest = None
    if not isinstance(manifest, dict) or not {"format", "iface", "skel"} <= manifest.keys():
        raise FileExistsError(f"{path} holds no package to overwrite")


def _check_json(value, where: str) -> None:
    """The subset of JSON a small parser on the device reads."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where}: key {key!r} is not a string")
            _check_json(key, where)
            _check_json(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_json(item, f"{where}[{i}]")
    elif isinstance(value, str):
        if any(ord(c) < 0x20 or 0xD800 <= ord(c) < 0xE000 for c in value):
            raise ValueError(f"{where}: {value!r} holds characters that a package cannot store")
    elif isinstance(value, int):
        if not -(1 << 63) <= value < 1 << 63:
            raise ValueError(f"{where}: {value} does not fit in an int64")
    else:
        raise ValueError(f"{where}: a package stores no {type(value).__name__}, only dicts, lists, strings, integers and booleans")


# ---- reading ------------------------------------------------------------------
@dataclass(frozen=True)
class Package:
    """A package read by :func:`load_package`."""

    path: str
    manifest: dict
    requests: bytes
    programs: dict[str, Program]

    def request(self, record: dict) -> bytes:
        """The request bytes of a setup record or program."""
        at, size = record["request"]["offset"], record["request"]["size"]
        if at < 0 or size < 1 or at + size > len(self.requests):
            raise ValueError(f"{self.path}: a request lies outside {REQUESTS}")
        return self.requests[at : at + size]


def load_package(path) -> Package:
    """Read a package directory and check that its parts fit together."""
    path = os.fspath(path)
    with open(os.path.join(path, MANIFEST), encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError(f"{path} is not a package of format {FORMAT}")
    _check_json(manifest, "manifest")
    for data in manifest["data"]:
        if os.path.getsize(os.path.join(path, data["name"])) != data["size"]:
            raise ValueError(f"{path}: {data['name']} does not have {data['size']} bytes")
    for name in (manifest["skel"], *([manifest["executable"]] if "executable" in manifest else [])):
        if not os.path.isfile(os.path.join(path, name)):
            raise ValueError(f"{path}: {name} is missing")
    with open(os.path.join(path, REQUESTS), "rb") as f:
        package = Package(path, manifest, f.read(), {})
    for record in manifest["setup"]:
        package.request(record)
    for record in manifest["programs"]:
        program = Program(record, package.request(record))
        if any(not 0 <= patch["offset"] <= len(program.request) - 4 for patch in record["patches"]):
            raise ValueError(f"{path}: a patch of program {record['name']!r} lies outside its request")
        package.programs[record["name"]] = program
    return package
