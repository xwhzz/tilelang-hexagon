"""Offline Sessions, request templates and packages, without a device."""

import hashlib
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
from types import SimpleNamespace

import pytest
import torch

from tilelang.engine.param import KernelParam
from tilelang.hexagon.runtime import build, config, device, env, linux_runtime, package, sequence, session
from tilelang.hexagon.runtime.package import FileSpec, OfflineSession, load_package, offline
from tilelang.hexagon.runtime.session import Copy, Param, Run, Session
from session_test_utils import ARCH, streamed_kernels
from test_tilelang_hexagon_sequence import _params as agent_params
from test_tilelang_hexagon_sequence import native_agent as native_agent

STEP = Session.STEP
VECTOR, INT, UINT, FLOAT = KernelParam("int32", [32]), *(KernelParam(t, []) for t in ("int32", "uint32", "float32"))
KERNELS = [("read", [VECTOR, INT]), ("mix", [VECTOR, VECTOR, INT, UINT, FLOAT]), ("none", [])]


class _LoggedSocket:
    """Scripted replies, and a log of every call the client makes."""

    def __init__(self):
        self.replies, self.log, self.timeout = [], [], session.CALL_TIMEOUT

    def sendall(self, data):
        self.log.append(("send", bytes(data)))

    def recv(self, count):
        self.log.append(("recv", count))
        reply = self.replies.pop(0) if self.replies else b""
        if isinstance(reply, Exception):
            raise reply
        if len(reply) > count:
            self.replies.insert(0, reply[count:])
        return reply[:count]

    def gettimeout(self):
        return self.timeout

    def settimeout(self, timeout):
        self.timeout = timeout
        self.log.append(("timeout", timeout))

    def close(self):
        self.log.append(("close",))


def _live_session(domains=(3,), recycle=False):
    """A live Session past its startup, on a scripted socket."""
    s = Session.__new__(Session)
    s._closed, s._holds_device, s.processes = False, False, len(domains)
    s._domains, s._multiple_domains, s._recycle_iova = tuple(domains), len(set(domains)) > 1, recycle
    s._conn, s._sock = SimpleNamespace(cleanup=lambda: None), _LoggedSocket()
    s._allocations, s._buffer_generations, s._capacities = {}, {}, {}
    s.kernels = [session.SessionKernel(s, i, name, params, []) for i, (name, params) in enumerate(KERNELS)]
    return s


def _live_buffer(s, *args, **kwargs):
    free = next(i for i in range(256) if i not in s._allocations)
    s._sock.replies.append(struct.pack("<i", free))
    return s.buffer(*args, **kwargs)


# Requests whose encoding must not change, by the kind of pipeline or
# operation: (domains, recycling, call(session, buffer factory)).
def _static(s, new):
    a = new(256)
    read, mix, none = s.kernels
    s.pipeline([(read, 0, [a.at(128), 7])], 3)
    s.pipeline([(mix, 0, [a, a.at(128), STEP + 5, 1 << 31, -0.5])], 0)


def _turns(s, new):
    a, b = new(256), new(128, processes=[1])
    read, mix, none = s.kernels
    s.pipeline([(read, 1, [b, STEP]), (mix, 0, [a, a, -1, 2, 1.5])], 4)


def _grouped(s, new):
    a = new(256)
    read, _, none = s.kernels
    s.pipeline([(read, 0, [a, STEP + 1]), (none, 1, []), (read, 0, [a.at(128), 9])], 5, prefetch=False)


def _streamed(s, new):
    a, b = new(4096, streamed=True), new(8192, streamed=True, writable=True)
    read, mix, _ = s.kernels
    s.pipeline([(read, 0, [a, STEP]), (mix, 0, [b, a.at(128), 3, 4, 0.25])], 6)
    b.free()


def _dynamic(s, new):
    a = new(128)
    s.pipeline([(s.kernels[0], 0, [a, STEP])], 2, dynamic=True)
    s.pipeline([(s.kernels[0], 0, [a, 8])], 2, on_event=lambda e: None)


def _guarded(s, new):
    a, flags = new(128), new(128)
    read, _, none = s.kernels
    stages = [s.Stage((read, 0, [a, s.Word(flags, 8)]), when=s.Word(flags, 4)), s.Stage((none, 0, []), unless=s.Word(flags, 0))]
    s.pipeline(stages, 3, debug_words=True)


def _gang(s, new):
    a, control = new(128), new(s.control_bytes(2))
    read = s.kernels[0]
    pair = [(read, 0, [a, STEP]), (read, 1, [a, 2])]
    s.pipeline([pair, (read, 1, [a, 3])], 4, control=control)
    s.pipeline([pair], 4)
    s.pipeline([pair], 2, dynamic=True)


def _ring(s, new):
    a, w = new(256), new(4096, streamed=True)
    read = s.kernels[0]
    stages = [s.Stage((read, 0, [w, STEP]), ring_depth=2), s.Stage((read, 1, [a, STEP + 1]))]
    s.pipeline(stages, 7)
    s.pipeline(stages, 7, dynamic=True, prefetch=False)


def _sequence(s, new):
    a, b = new(256), new(256)
    read, mix, none = s.kernels
    ops = [Run(read, (a.at(128), -3)), Copy(a, b, 77, 5, 9), Run(mix, (a, b, 1, 1 << 31, 0.1)), Run(none, ())]
    s.run_sequence(ops, timeout=30)


def _run(s, new):
    a = new(256)
    read, mix, none = s.kernels
    read(a.at(128), -7)
    mix(a, a, 1, (1 << 32) - 1, 2.5)
    none()


def _buffers(s, new):
    a = new(300)
    a.write(b"abc", 4)
    a.write(bytes(range(256)), 0)
    a.at(128).load("/data/bundle", 4096)
    b = new(1 << 17, streamed=True)
    b.write(b"\x07" * (1 << 17))
    a.free()
    new(64)
    b.free()


PIPELINES = {
    "static": ((3,), False, _static),
    "turns": ((3, 3), False, _turns),
    "grouped": ((3, 3), False, _grouped),
    "streamed": ((3,), False, _streamed),
    "streamed iova": ((3,), True, _streamed),
    "dynamic": ((3,), False, _dynamic),
    "guarded": ((3,), False, _guarded),
    "gang": ((3, 4), False, _gang),
    "ring": ((3, 4), False, _ring),
    "ring iova": ((3, 4), True, _ring),
}
OPERATIONS = {"sequence": ((3,), False, _sequence), "run": ((3,), False, _run), "buffers": ((3,), False, _buffers)}


def _success(s, wire):
    """The agent's reply to one request that succeeds."""
    op = wire[0]
    if op in (session._OP_ALLOC, session._OP_STREAM, session._OP_IOVA_STREAM):
        return struct.pack("<i", next(i for i in range(256) if i not in s._allocations))
    if op == session._OP_LOAD:
        return struct.pack("<q", 12)
    if op in (session._OP_STAGES, session._OP_EDGES) and struct.unpack_from("<i", wire, 17)[0] & session._DYNAMIC:
        return struct.pack("<BBIB", 0, 0, struct.unpack_from("<i", wire, 5)[0], 0)
    if op == sequence.OP_SEQUENCE:
        runs = [(0, 0), (2, 1), (3, 2)]  # the ones of _sequence
        return struct.pack("<IIIIIq", 4, 0xFFFFFFFF, 0, 0, 3, 9) + b"".join(struct.pack("<IIq", i, k, 1) for i, k in runs)
    return b"" if op == session._OP_FREE else b"\0"


def _replying(s):
    """Reply to every complete request, so that a call can run to its end."""
    sock, send = s._sock, s._sock.sendall
    pending = [0]

    def sendall(data):
        send(data)
        data = bytes(data)
        if pending[0]:  # a large write's payload follows its header
            pending[0] -= len(data)
            return
        if data[0] == session._OP_WRITE and len(data) == 21:
            pending[0] = struct.unpack_from("<Q", data, 13)[0]
        reply = _success(s, data)
        if reply:
            sock.replies.append(reply)

    sock.sendall = sendall
    return s


def _failures(domains, recycle, reply, call):
    """The log of one call answered with `reply`, its error and the state it leaves."""
    s = _live_session(domains, recycle)
    a = _live_buffer(s, 256)
    _live_buffer(s, 65536)
    s._schedule_id = 1
    s._sock.replies = list(reply)
    try:
        outcome = repr(call(s, a))
    except Exception as error:
        outcome = f"{type(error).__name__}: {error}"
    state = s._closed, getattr(s, "_broken", False), sorted(s._allocations)
    return s._sock.log, outcome, state


def _raising(event):
    raise ValueError("callback")


def _error_cases():
    ok = [struct.pack("<i", 2)]
    event = struct.pack("<BBHIIii", 1, 0, 1, 0, 0, 5, 6)
    final = struct.pack("<BBIB", 0, 0, 1, 3)
    one = lambda s, a, **k: s.pipeline([(s.kernels[0], 0, [a, STEP])], 2, **k)  # noqa: E731
    gang = lambda s, a, **k: s.pipeline([[(s.kernels[0], p, [a, STEP]) for p in range(2)]], 2, **k)  # noqa: E731
    single, both = ((3,), False), ((3, 4), False)
    yield from (
        (*single, [b"\1"], one),
        (*single, [b"\xff"], one),
        (*single, [b"\xfd"], one),
        (*single, [], one),
        (*single, [TimeoutError("slow")], one),
        (*single, [event, final], lambda s, a: one(s, a, on_event=lambda e: True)),
        (*single, [event * 2, final], lambda s, a: one(s, a, on_event=_raising)),
        (*single, [struct.pack("<BBIB", 0, 3, 1, 1)], lambda s, a: one(s, a, dynamic=True)),
        (*single, [b"\0\xfd", bytes(5)], lambda s, a: one(s, a, dynamic=True)),
        (*single, [TimeoutError("slow")], lambda s, a: one(s, a, dynamic=True)),
        (*both, ok + [b"\1"], gang),
        (*both, ok + [b"\xfd"], gang),
        (*both, ok + [b"\xfe"], gang),
        (*both, ok + [TimeoutError("slow")], gang),
        (*both, [struct.pack("<i", -1)], gang),
        (*both, [struct.pack("<i", -2)], gang),
        (*both, ok + [final], lambda s, a: gang(s, a, dynamic=True)),
        (*single, [b"\4"], lambda s, a: s.kernels[0](a, 1)),
        (*single, [], lambda s, a: s.kernels[0](a, 1)),
        (*single, [b"\0" + bytes(128)], lambda s, a: s.kernels[0](None, 1).tolist()),
        (*single, [b"\1"], lambda s, a: a.write(b"x")),
        (*single, [struct.pack("<q", -1)], lambda s, a: a.load("/none")),
        (*single, [struct.pack("<i", 0)], lambda s, a: s.buffer(128)),
        (*single, [struct.pack("<i", 300)], lambda s, a: s.buffer(128)),
        (*single, [], lambda s, a: a.free()),
        (*single, [struct.pack("<IIIIIq", 0, 0, 1, 14, 0, 0)], lambda s, a: s.run_sequence([Copy(a, a, 4)])),
        (*single, [b"\0"], lambda s, a: s.run_sequence([Copy(a, a, 4)])),
        # Rejected before anything is sent.
        (*single, [], lambda s, a: one(s, a, control=a)),
        (*single, [], lambda s, a: s.pipeline([], 1)),
        (*single, [], lambda s, a: s.pipeline([(s.kernels[0], 0, [a])], 1, prefetch=1)),
        (*single, [], lambda s, a: s.pipeline([(s.kernels[0], 0, [a])], -1)),
        (*single, [], lambda s, a: s.pipeline([(s.kernels[0], 0, [a])], -1, on_event=3)),
        (*single, [], lambda s, a: s.pipeline([(s.kernels[0], 0, [a, 1.5])], 1 << 31, debug_words=3)),
        (*both, [], lambda s, a: gang(s, a, control=a)),
    )


def _digest(log):
    return hashlib.sha256(repr(log).encode()).hexdigest()[:16]


# Every socket call of the cases above, recorded before requests were encoded
# apart from being sent. A deliberate protocol change must update them.
GOLDEN = {
    "static": "7ae51ca0d9b4217d",
    "turns": "7faf0dd551407969",
    "grouped": "f64be642c01a90c4",
    "streamed": "6b72cd6299f3f01f",
    "streamed iova": "0eebedfd7f20dbad",
    "dynamic": "271576a814649dd0",
    "guarded": "ffc7407d0b834c37",
    "gang": "0a0631f44b63fe8a",
    "ring": "4857540eb788f735",
    "ring iova": "aecbc3f6f048ba5a",
    "sequence": "ce2dcceaf459b232",
    "run": "74acc6827128d520",
    "buffers": "53021b9b73fa336e",
    "error 0": "6ac7457cd4984026",
    "error 1": "6ba8966b41df149a",
    "error 2": "86b9b7a015d7e432",
    "error 3": "6ff6611fd2d45b62",
    "error 4": "679db7d7c7492282",
    "error 5": "97ea321179ee743a",
    "error 6": "bc23e0ee9d2300a8",
    "error 7": "8cd41c5250794c9c",
    "error 8": "102bbdc4ca46c7c0",
    "error 9": "b2def0bcbdc6338e",
    "error 10": "435fe5fe49083f40",
    "error 11": "868e26a3854ce6cd",
    "error 12": "f3dbc528428acfc9",
    "error 13": "c6a5bceae1c14c75",
    "error 14": "5217f98a7e8a8e4c",
    "error 15": "671c6d2906d5558b",
    "error 16": "582968498ac06ece",
    "error 17": "286f1aefa470f6d9",
    "error 18": "7ebf8eb75621d51d",
    "error 19": "aa2caefdabc1df39",
    "error 20": "0db617d3a1f9f817",
    "error 21": "9f3e2c73b662b12b",
    "error 22": "daac87958aed0218",
    "error 23": "daac87958aed0218",
    "error 24": "534cbc864ed9e496",
    "error 25": "d179229918efe163",
    "error 26": "fc11d2764bb25ce5",
    "error 27": "770a02f3bec644b4",
    "error 28": "acae9cb4f7a7ee83",
    "error 29": "03a3696db4c06395",
    "error 30": "3f74ff7f02d83d03",
    "error 31": "97658b6f291a48fc",
    "error 32": "05cd14a9b9d45825",
    "error 33": "bd545b3281677a13",
}


def _golden():
    found = {}
    for name, (domains, recycle, call) in (PIPELINES | OPERATIONS).items():
        s = _replying(_live_session(domains, recycle))
        call(s, s.buffer)
        assert not s._closed
        found[name] = _digest(s._sock.log)
        assert any(entry[0] == "send" for entry in s._sock.log)
    for i, case in enumerate(_error_cases()):
        found[f"error {i}"] = _digest(_failures(*case))
    return found


def test_live_sessions_keep_their_wire_operations_and_errors():
    assert _golden() == GOLDEN


# ---- offline ------------------------------------------------------------------
LOWERED = [(name, f"int {name}();", params, []) for name, params in KERNELS]
V73, V79 = ({"kind": "hexagon", "mcpu": f"hexagon{arch}"} for arch in ("v73", "v79"))
FILES = {"weights": FileSpec("/data/bundle", 10000)}


@pytest.fixture
def no_device(monkeypatch):
    """Any route to a device fails the test."""

    def refuse(*args, **kwargs):
        pytest.fail("an offline Session contacted a device")

    monkeypatch.setattr(session, "DEVICE_LOCK", SimpleNamespace(acquire=refuse, release=refuse))
    monkeypatch.setattr(device.AdbConnection, "__init__", refuse)
    monkeypatch.setattr(device.AdbConnection, "list_devices", refuse)
    monkeypatch.setattr(linux_runtime.LinuxConnection, "from_environment", refuse)
    monkeypatch.setattr(config, "device_serial", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(Session, "_start", refuse)


@pytest.fixture
def fake_build(no_device, monkeypatch, tmp_path):
    """Sessions "build" without an SDK, for v79 Android unless a test asks otherwise."""
    monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "android")

    class SDK:
        def __init__(self, dsp_arch="v79"):
            self.dsp_arch = dsp_arch

        def validate(self):
            return self

    def compiled(project, iface, **kwargs):
        skel = tmp_path / f"lib{iface}_skel.so"
        skel.write_bytes(b"skel")
        return build.FastRPCArtifacts(dsp_skel=str(skel))

    monkeypatch.setattr(env, "HexagonSDK", SDK)
    monkeypatch.setattr(build, "build_cmake_fastrpc", compiled)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("an offline Session started a process"))


def _open_offline(domains=(3,), recycle=False, monkeypatch=None, **options):
    if monkeypatch is not None and (recycle or len(domains) > 1):
        monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "linux")
    return OfflineSession.of_lowered(
        LOWERED, dsp_arch="v73" if recycle else "v79", processes=len(domains), domains=list(domains), files=FILES, **options
    )


def test_fixed_batch_control_and_buffers(fake_build, monkeypatch):
    with _open_offline((3, 4), monkeypatch=monkeypatch) as s:
        a, b, published = (s.buffer(128) for _ in range(3))
        k = s.kernels[0]
        gang = [(k, 0, (a, 3)), (k, 1, (b, 4))]
        items = [[gang], s.Publish(published)]
        result = s.pipeline_batch(items, call_limit_ms=17)
        assert result.item_ns == (0, 0) and len(s._allocations) == 3
        assert [step["op"] for step in s.setup[-3:]] == ["alloc", "batch", "free"]
        control = s.buffer(s.control_bytes(1))
        p = s.program("fixed", lambda: s.pipeline_batch(items, call_limit_ms=17, control=control))
        assert struct.unpack_from("<BIII", p.request) == (session._OP_BATCH, 2, len(p.request) - 13, 17)
        for buf in (a, b, published, control):
            with pytest.raises(ValueError, match="must stay allocated"):
                buf.free()
        with pytest.raises(TypeError, match="fixed"):
            s.program("vary", lambda: s.pipeline_batch([[(k, 0, (a, Param("x")))]], call_limit_ms=17))


# Programs over every kind of request: (domains, recycling, values, make(session, value)),
# where value(name) is a Param offline and a number live.
def _template_static(s, new, v):
    a = new(256)
    return lambda: s.pipeline([(s.kernels[1], 0, [a, a.at(128), STEP + v("i"), v("u"), v("f")])], v("steps"))


def _template_turns(s, new, v):
    a = new(256)
    read = s.kernels[0]
    return lambda: s.pipeline([(read, 1, [a, v("i")]), (read, 0, [a, v("i")])], v("steps"))


def _template_grouped(s, new, v):
    a = new(256)
    read, mix, none = s.kernels
    stages = [(read, 0, [a, STEP + v("steps")]), (none, 1, []), (mix, 0, [a, a, v("i"), v("u"), v("f")])]
    return lambda: s.pipeline(stages, v("steps"), prefetch=False)


def _template_streamed(s, new, v):
    a, b = new(4096, streamed=True), new(8192, streamed=True, writable=True)
    read, mix, _ = s.kernels
    return lambda: s.pipeline([(read, 0, [a, STEP]), (mix, 0, [b, a.at(128), v("i"), v("u"), v("f")])], v("steps"))


def _template_dynamic(s, new, v):
    a = new(128)
    return lambda: s.pipeline([(s.kernels[0], 0, [a, v("i")])], v("steps"), on_event=lambda e: None)


def _template_guarded(s, new, v):
    a, flags = new(128), new(128)
    read = s.kernels[0]
    stages = [s.Stage((read, 0, [a, s.Word(flags, 8)]), when=s.Word(flags, 4)), s.Stage((read, 0, [a, v("i")]), unless=s.Word(flags, 0))]
    return lambda: s.pipeline(stages, v("steps"), debug_words=True)


def _template_gang(s, new, v):
    a = new(128)
    pair = [(s.kernels[0], p, [a, STEP + v("i")]) for p in range(2)]
    return lambda: s.pipeline([pair, pair], v("steps"), dynamic=True)


def _template_gang_control(s, new, v):
    a, control = new(128), new(s.control_bytes(1))
    return lambda: s.pipeline([[(s.kernels[0], p, [a, v("i")]) for p in range(2)]], v("steps"), control=control)


def _template_ring(s, new, v):
    a, w = new(256), new(4096, streamed=True)
    read = s.kernels[0]
    stages = [s.Stage((read, 0, [w, STEP + v("i")]), ring_depth=2), (read, 1, [a, v("i")])]
    return lambda: s.pipeline(stages, v("steps"))


def _template_sequence(s, new, v):
    a, b = new(256), new(256)
    read, mix, none = s.kernels
    return lambda: s.run_sequence([Run(read, (a, v("i"))), Copy(a, b, 77, 5, 9), Run(mix, (a, b, v("i"), v("u"), v("f"))), Run(none, ())])


def _template_run(s, new, v):
    a = new(256)
    return lambda: s.kernels[1](a, a.at(128), v("i"), v("u"), v("f"))


VALUES = {"steps": 5, "i": -9, "u": (1 << 32) - 2, "f": -0.3}
TEMPLATES = {
    "static": ((3,), False, "status", _template_static),
    "turns": ((3, 3), False, "status", _template_turns),
    "grouped": ((3, 3), False, "status", _template_grouped),
    "streamed": ((3,), False, "status", _template_streamed),
    "streamed iova": ((3,), True, "status", _template_streamed),
    "dynamic": ((3,), False, "dynamic", _template_dynamic),
    "guarded": ((3,), False, "dynamic", _template_guarded),
    "gang": ((3, 4), False, "dynamic", _template_gang),
    "gang control": ((3, 4), False, "status", _template_gang_control),
    "ring": ((3, 4), False, "status", _template_ring),
    "ring iova": ((3, 4), True, "status", _template_ring),
    "sequence": ((3,), False, "sequence", _template_sequence),
    "run": ((3,), False, "run", _template_run),
}
CALLS = (session._OP_RUN, session._OP_PIPELINE, session._OP_STAGES, session._OP_EDGES, sequence.OP_SEQUENCE)


@pytest.mark.parametrize("kind", TEMPLATES)
def test_templates_equal_the_live_requests(kind, fake_build, monkeypatch, tmp_path):
    domains, recycle, reply, make = TEMPLATES[kind]
    s = _open_offline(domains, recycle, monkeypatch)
    program = s.program("p", make(s, s.buffer, Param))
    assert program.record["reply"] == reply
    s.write_package(tmp_path / "out")
    loaded = load_package(tmp_path / "out")

    names = {spec["name"] for spec in program.record["params"]}
    for values in (VALUES, VALUES | {"steps": 0, "i": (1 << 31) - 1, "f": 1e30}):
        live = _replying(_live_session(domains, recycle))
        make(live, live.buffer, values.__getitem__)()
        sent = [data for op, *rest in live._sock.log if op == "send" for data in rest]
        (wire,) = [data for data in sent if data[0] in CALLS]
        chosen = {name: values[name] for name in names}
        assert program.encode(**chosen) == loaded.programs["p"].encode(**chosen) == wire
        # The setup holds the same allocations, the lazy pages included.
        allocations = [data for data in sent if data[0] in (session._OP_ALLOC, session._OP_STREAM, session._OP_IOVA_STREAM)]
        assert [loaded.request(record) for record in loaded.manifest["setup"]] == allocations


def test_a_pipeline_program_tells_how_to_read_its_reply(fake_build, monkeypatch):
    s = _open_offline((3, 4), monkeypatch=monkeypatch)
    a = s.buffer(128)
    read = s.kernels[0]
    pair = [(read, p, [a, STEP + Param("first")]) for p in range(2)]
    record = s.program("p", lambda: s.pipeline([(read, 1, [a, 3]), pair], Param("steps"), dynamic=True), max_steps=128).record
    assert record["steps_param"] == "steps" and record["stages"] == 2 and record["retire"] == [254, 253]
    assert record["processes"] == [{"process": 1, "stages": [0, 1]}, {"process": 0, "stages": [1]}]
    assert record["params"] == [
        {"name": "steps", "type": "int32", "min": 0, "max": 128},
        {"name": "first", "type": "int32", "min": -(1 << 31), "max": (1 << 31) - 1},
    ]
    assert [patch["param"] for patch in record["patches"]] == ["steps", "first", "first"]
    assert record["calls"][0] == {"members": [{"kernel": "read", "process": 1, "args": ["buffer 0+0", "int32 3"]}]}
    assert record["calls"][1]["members"][0]["args"] == ["buffer 0+0", "step + param first"]
    # A fixed number of steps is part of the request.
    record = s.program("fixed", lambda: s.pipeline([(read, 1, [a, 3])], 7)).record
    assert record["steps"] == 7 and not record["params"] and not record["patches"]
    # Each program that needs a control page keeps one, the schedule page is shared.
    s.program("again", lambda: s.pipeline([pair], 1, dynamic=True))
    assert [r["size"] for r in s._setup] == [128, 65536, 4096, 4096]


def test_budgets_are_checked_for_the_steps_a_program_may_run(fake_build, monkeypatch):
    s = _open_offline((3,), True, monkeypatch, streamed_budget=8192, iova_budget=8192)
    bufs = [s.buffer(4096, streamed=True) for _ in range(2)] + [s.buffer(8192, streamed=True), s.buffer(128)]
    a, _, big, small = bufs
    read = s.kernels[0]
    stages = [(read, 0, [buf, STEP]) for buf in (a, small, big)]
    call = lambda: s.pipeline(stages, Param("steps"))  # noqa: E731
    with pytest.raises(ValueError, match="12288 streamed bytes"):
        s.program("many", call)
    program = s.program("one", call, max_steps=1)
    assert program.encode(steps=1) != program.encode(steps=0)
    with pytest.raises(ValueError, match="from 0 to 1"):
        program.encode(steps=2)
    s.streamed_budget = 1 << 20
    with pytest.raises(ValueError, match="12288 streamed IOVA"):
        s.program("many", call, max_steps=2)


def test_program_rejects_what_it_cannot_represent(fake_build, monkeypatch):
    s = _open_offline()
    a = s.buffer(256)
    read, mix, none = s.kernels
    for call, error, message in [
        (lambda: None, ValueError, "exactly one request, not 0"),
        (lambda: (read(a, 1), read(a, 1)), ValueError, "not 2"),
        (lambda: read(Param("x"), 1), ValueError, "resident buffer"),
        (lambda: s.pipeline([(read, 0, [Param("x"), 1])], 1), TypeError, "scalar"),
        (lambda: s.pipeline([(read, 0, [a])], 1), TypeError, "takes all its 2 arguments"),
        (lambda: s.pipeline([(mix, 0, [a, a, 1, 1, STEP + Param("x")])], 1), ValueError, "integer scalar"),
        (lambda: s.pipeline([(mix, 0, [a, a, Param("x"), Param("x"), 0.0])], 1), ValueError, "both int32 and uint32"),
        (lambda: s.pipeline([(mix, 0, [a, a, 1, 1, Param("n")])], Param("n")), ValueError, "both int32 and float32"),
        (lambda: s.run_sequence([Copy(a, None, 4)]), ValueError, "belong to this session"),
        (lambda: a.write(b"x"), ValueError, "belongs in the setup"),
        (lambda: a.load("/data/bundle"), ValueError, "belongs in the setup"),
        (lambda: a.free(), ValueError, "belongs in the setup"),
        (lambda: s.program("inner", none), ValueError, "belongs in the setup"),
    ]:
        with pytest.raises(error, match=message):
            s.program("p", call)
    with pytest.raises(ValueError, match="no other offset"):
        STEP + 1 + Param("x")
    with pytest.raises(ValueError, match="no other offset"):
        STEP + Param("x") + 1
    with pytest.raises(ValueError, match="max_steps requires"):
        s.program("p", lambda: s.pipeline([(none, 0, [])], 1), max_steps=2)
    for bad in (0, True, 1 << 31):
        with pytest.raises(ValueError, match="max_steps must be"):
            s.program("p", lambda: s.pipeline([(none, 0, [])], Param("n")), max_steps=bad)
    program = s.program("p", lambda: mix(a, a, Param("i"), Param("u"), Param("f")))
    with pytest.raises(ValueError, match="name of its own"):
        s.program("p", none)
    with pytest.raises(TypeError, match="takes parameters"):
        program.encode(i=1, u=2)
    for bad in ({"i": 1 << 31}, {"i": True}, {"i": 1.0}, {"u": -1}):
        with pytest.raises(ValueError, match="parameter"):
            program.encode(**({"i": 0, "u": 0, "f": 0.0} | bad))


def test_export_fails_when_the_template_differs(fake_build, monkeypatch):
    s = _open_offline()
    a = s.buffer(256)
    plan = s.kernels[0].plans[1]
    # An encoding that depends on the value in more places than its own word.
    monkeypatch.setattr(type(plan), "scalar_word", lambda self, value: value if value < 1000 or value == 0x41010101 else 0)
    with pytest.raises(RuntimeError, match="differs from the ordinary encoding"):
        s.program("p", lambda: s.kernels[0](a, Param("i")))
    monkeypatch.setattr(type(plan), "scalar_word", lambda self, value: 7)
    with pytest.raises(RuntimeError, match="could not locate"):
        s.program("p", lambda: s.kernels[0](a, Param("i")))
    assert not s._programs


def test_ids_and_generations_follow_the_agent(fake_build):
    s = _open_offline()
    bufs = [s.buffer(128) for _ in range(4)]
    bufs[2].free()
    bufs[0].free()
    with pytest.raises(ValueError, match="no longer live"):
        bufs[0].write(b"x")
    again = [s.buffer(64), s.buffer(64, streamed=True), s.buffer(64)]
    assert [(b.id, b._allocation.generation) for b in bufs + again] == [(0, 1), (1, 1), (2, 1), (3, 1), (0, 2), (2, 2), (4, 1)]
    for _ in range(256 - 5):
        s.buffer(1)
    with pytest.raises(RuntimeError, match="could not allocate"):
        s.buffer(1)
    allocs = [r for r in s._setup if r["op"] == "alloc"]
    assert len(allocs) == 7 + 251
    assert [(r["id"], r["generation"], r["streamed"]) for r in allocs[4:7]] == [(0, 2, False), (2, 2, True), (4, 1, False)]


def test_setup_records_calls_in_order_and_stores_equal_writes_once(fake_build, tmp_path):
    s = _open_offline()
    a, b = s.buffer(1024), s.buffer(512, streamed=True)
    a.write(torch.arange(50, dtype=torch.int32), 4)
    b.write(b"\x05" * 200)
    a.at(128).write(torch.arange(50, dtype=torch.int32))
    a.write(b"")
    assert a.at(256, 300).load("/data/bundle", 4096) == 300
    assert b.load("/data/bundle", 9900) == 100 and b.load("/data/bundle", 20000) == 0
    assert s.kernels[0](a, 7) is None
    result = s.run_sequence([Run(s.kernels[0], (a, 1)), Copy(a, a, 4, 0, 8)])
    assert result.completed_operations == 2 and [run.operation_index for run in result.runs] == [0]
    b.free()
    s.view("out", a.at(128, 64))
    s.close()  # keeps the recorded data
    s.write_package(tmp_path / "out", user={"stops": [1, 2], "chat": True, "text": 'a "b" \\ é'})
    p = load_package(tmp_path / "out")
    data = (tmp_path / "out" / "setup.bin").read_bytes()
    assert data == torch.arange(50, dtype=torch.int32).numpy().tobytes() + bytes(56) + b"\x05" * 200 + bytes(56)
    setup = p.manifest["setup"]
    assert [r["op"] for r in setup] == ["alloc"] * 2 + ["load"] * 6 + ["run", "sequence", "free"]
    keys = ("id", "offset", "size", "file", "start", "expect")
    assert [tuple(r[k] for k in keys) for r in setup[2:8]] == [
        (0, 4, 200, "setup.bin", 0, 200),
        (1, 0, 200, "setup.bin", 256, 200),
        (0, 128, 200, "setup.bin", 0, 200),
        (0, 256, 300, "weights", 4096, 300),
        (1, 0, 512, "weights", 9900, 100),
        (1, 0, 512, "weights", 20000, 0),
    ]
    assert p.manifest["views"] == [{"name": "out", "buffer": 0, "offset": 128, "size": 64}]
    assert p.manifest["user"] == {"stops": [1, 2], "chat": True, "text": 'a "b" \\ é'}
    assert p.manifest["files"] == [{"name": "weights", "path": "/data/bundle", "size": 10000}]
    assert p.manifest["target"] == {
        "arch": "v79",
        "hlos": "android",
        "domains": [3],
        "multiple_domains": False,
        "workers": [6],
        "streamed_budget": 512 << 20,
        "iova_budget": 3 << 30,
        "recycle_iova": False,
        "rpc_pm_qos": False,
    }
    assert (tmp_path / "out" / p.manifest["skel"]).read_bytes() == b"skel" and p.manifest["skel"] == f"lib{p.manifest['iface']}_skel.so"

    # The recorded requests are the live ones, a file load's without its path.
    live = _replying(_live_session())
    c, d = live.buffer(1024), live.buffer(512, streamed=True)
    live._load(0, 256, 300, "/data/bundle", 4096)
    live.kernels[0](c, 7)
    d.free()
    sent = [entry[1] for entry in live._sock.log if entry[0] == "send"]
    recorded = [p.request(setup[i]) for i in (0, 1, 5, 8, 10)]
    recorded[2] += struct.pack("<I", 12) + b"/data/bundle"
    assert recorded == sent


def test_offline_errors_name_the_operation(fake_build):
    s = _open_offline()
    a = s.buffer(128)
    out = session.SessionKernel(s, 0, "fill", [VECTOR, INT], [0])
    for call, error, message in [
        (lambda: a.read(), RuntimeError, "DeviceBuffer.read"),
        (lambda: s.pipeline([(s.kernels[0], 0, [a, 1])], 1), RuntimeError, "Session.pipeline"),
        (lambda: s.kernels[0](torch.zeros(32, dtype=torch.int32), 1), ValueError, "inline tensors"),
        (lambda: out(1), ValueError, "inline tensors"),
        (lambda: a.load("/other"), ValueError, "declare '/other'"),
        (lambda: a.load("/data/bundle", -1), ValueError, "byte 0"),
        (lambda: a.write(bytes(129)), ValueError, "overrun"),
        (lambda: s.kernels[0](a.at(0, 64), 1), ValueError, "takes 128 bytes"),
        (lambda: s.run_sequence([]), ValueError, "1 to 4096"),
    ]:
        with pytest.raises(error, match=message):
            call()
    assert len(s._setup) == 1  # nothing of a rejected call is recorded
    assert s.last_run_seconds() == 0
    s.view("a", a)
    with pytest.raises(ValueError, match="view 'a'"):
        a.free()
    b = s.buffer(128)
    s.program("p", lambda: s.kernels[0](b, Param("i")))
    with pytest.raises(ValueError, match="program 'p'"):
        b.free()
    s.close()
    s.close()
    for call in (lambda: s.buffer(1), lambda: a.write(b"x"), lambda: s.run_sequence([]), lambda: s.program("q", s.kernels[2])):
        with pytest.raises(ValueError, match="closed|no longer live"):
            call()


@pytest.mark.parametrize(
    "files",
    [
        {"setup.bin": ("/a", 1)},
        {"": ("/a", 1)},
        {"a": ("", 1)},
        {"a": ("/a", -1)},
        {"a": ("/a", 1), "b": ("/a", 1)},
        {"a": ("/" * 1024, 1)},
    ],
)
def test_bad_files_are_rejected_before_building(fake_build, monkeypatch, files):
    monkeypatch.setattr(session, "write_project", lambda *a, **k: pytest.fail("must reject before build"))
    with pytest.raises(ValueError, match="file"):
        OfflineSession([], files=files)


def test_worker_capacity_and_context(fake_build, monkeypatch):
    new, lowered = Session, Session.of_lowered  # as code that imported them earlier holds them
    capacity = session.device_worker_capacity
    monkeypatch.setattr(session, "_WORKER_CAPACITIES", {})
    with offline(files=FILES):
        assert (capacity(V79), capacity(V73)) == (6, 4)
        s = lowered(LOWERED, dsp_arch="v79", processes=2)
        assert type(s) is OfflineSession and s.worker_capacities == (6, 6) and s.worker_capacity_for(1) == 6
        assert s.buffer(128).load("/data/bundle") == 128
        assert type(new([], target=V73)) is OfflineSession
        with offline(worker_capacity=3):
            assert capacity(V79) == 3
            inner = new([], target=V79)
            assert inner.worker_capacity == 3 and inner._files == FILES
        assert capacity(V79) == 6
        with pytest.raises(RuntimeError, match="live session"):
            type("Custom", (Session,), {}).of_lowered([])
        with pytest.raises(ValueError, match="processes"):
            new([], processes=9)
    assert OfflineSession.of_lowered([], dsp_arch="v75", worker_capacity=2).worker_capacity == 2
    with pytest.raises(ValueError, match="pass worker_capacity"):
        OfflineSession.of_lowered([], dsp_arch="v75")
    with pytest.raises(ValueError, match="positive integer"):
        OfflineSession([], worker_capacity=0)
    assert session._offline is None and not session._WORKER_CAPACITIES
    with pytest.raises(KeyError), offline(worker_capacity=1):
        raise KeyError
    assert session._offline is None and type(Session.__new__(Session)) is Session


@pytest.mark.parametrize("bad", [1.5, None, [1, float("nan")], {1: 2}, {"a": "line\n"}, 1 << 63, b"x", "\ud800"])
def test_manifest_values_are_restricted(fake_build, tmp_path, bad):
    s = _open_offline()
    with pytest.raises(ValueError, match=r"manifest\.user\.key"):
        s.write_package(tmp_path / "out", user={"key": bad})
    assert not (tmp_path / "out").exists()


def test_a_package_carries_extra_files(fake_build, tmp_path):
    s = _open_offline()
    s.write_package(tmp_path / "out", extra={"table.bin": b"\0abc"})
    assert (tmp_path / "out" / "table.bin").read_bytes() == b"\0abc"
    for name, message in (("setup.bin", "another file named"), ("../x", "not a file name"), ("", "not a file name")):
        with pytest.raises(ValueError, match=message):
            s.write_package(tmp_path / "bad", extra={name: b""})
    assert not (tmp_path / "bad").exists()


def test_packages_replace_only_packages(fake_build, tmp_path, monkeypatch):
    s = _open_offline()
    out = tmp_path / "deep" / "out"
    s.write_package(out)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        s.write_package(out)
    (out / "stale").write_text("")
    s.buffer(128)
    s.write_package(out, overwrite=True)
    assert sorted(p.name for p in out.iterdir()) == sorted(["manifest.json", "setup.bin", "requests.bin", f"lib{s._iface}_skel.so"])
    assert len(load_package(out).manifest["setup"]) == 1
    s.buffer(128)
    with monkeypatch.context() as patch:
        patch.setattr(package.shutil, "copyfile", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            s.write_package(out, overwrite=True)
    assert len(load_package(out).manifest["setup"]) == 1
    assert [p.name for p in out.parent.iterdir()] == ["out"]
    other = tmp_path / "other"
    other.mkdir()
    s.write_package(other)  # an empty directory
    other = tmp_path / "extension"
    other.mkdir()
    (other / "manifest.json").write_text('{"name": "not a package"}')
    with pytest.raises(FileExistsError, match="no package"):
        s.write_package(other, overwrite=True)
    (out / "requests.bin").write_bytes(b"")
    with pytest.raises(ValueError, match=r"requests\.bin does not have"):
        load_package(out)
    manifest = json.loads((out / "manifest.json").read_text())
    (out / "manifest.json").write_text(json.dumps(manifest | {"format": 2}))
    with pytest.raises(ValueError, match="format 1"):
        load_package(out)


class _Client:
    """What a client without Python does: replay the setup, then run programs."""

    def __init__(self, path, connection, files):
        self.package, self.connection = load_package(path), connection
        for record in self.package.manifest["setup"]:
            wire, op = self.package.request(record), record["op"]
            if op == "load":
                name = str(path / "setup.bin") if record["file"] == "setup.bin" else files[record["file"]]
                wire += struct.pack("<I", len(name)) + name.encode()
            connection.sendall(wire)
            if op == "alloc":
                assert self.receive("<i") == (record["id"],)
            elif op == "load":
                assert self.receive("<q") == (record["expect"],)
            elif op == "run" or op == "free" and record["streamed"]:
                assert self.receive("<B") == (0,)
            elif op == "sequence":
                self.sequence(record)

    def receive(self, form):
        size = struct.calcsize(form)
        data = b""
        while len(data) < size:
            part = self.connection.recv(size - len(data))
            assert part, "the agent closed the connection"
            data += part
        return struct.unpack(form, data)

    def sequence(self, record):
        completed, failed, stage, status, count, _ = self.receive("<IIIIIq")
        assert (completed, failed, stage, status, count) == (record["operations"], 0xFFFFFFFF, 0, 0, record["runs"])
        self.receive(f"<{16 * count}s")

    def run(self, name, **params):
        program = self.package.programs[name]
        self.connection.sendall(program.encode(**params))
        reply = program.record["reply"]
        if reply == "sequence":
            self.sequence(program.record)
        elif reply != "dynamic":
            assert self.receive("<B") == (0,)
        else:
            while self.receive("<B") == (1,):
                _, count = self.receive("<BH")
                self.receive(f"<{16 * count}s")
            status, steps, flags = self.receive("<BIB")
            assert status == 0
            return steps, flags

    def view(self, name):
        view = next(v for v in self.package.manifest["views"] if v["name"] == name)
        self.connection.sendall(struct.pack("<BiQQ", session._OP_READ, view["buffer"], view["offset"], view["size"]))
        assert self.receive("<B") == (0,)
        return self.receive(f"<{view['size']}s")[0]


def test_an_agent_replays_a_package(native_agent, no_device, monkeypatch, tmp_path):
    """The generated agent, built for the host, gives a replayed package and a
    live Session the same buffers."""
    bundle = tmp_path / "bundle"
    bundle.write_bytes(bytes(range(200)))
    lowered = [(f"kernel_{i}", "", agent_params()[:1] if i == 3 else agent_params(), []) for i in range(4)]

    def setup(s):
        gone, a, b = s.buffer(128), s.buffer(256), s.buffer(256)
        gone.free()
        c = s.buffer(256, streamed=True)
        a.write(b"\1\0\0\0" * 8)
        b.at(128).load(str(bundle), 100)
        c.write(b"\3" * 64)
        s.kernels[0](a, 3)
        s.run_sequence([Run(s.kernels[0], (a, 2)), Copy(a, b, 64)])
        return a, b, c

    def programs(s, a, b, c, v):
        k = s.kernels[0]
        return {
            "run": lambda: k(b, v("x")),
            "sequence": lambda: s.run_sequence([Run(k, (b, v("x"))), Copy(b, a, 100, 0, 128)]),
            # The fake kernel fails an ungrouped pipeline that runs any step.
            "static": lambda: s.pipeline([(k, 0, [a, v("x")])], v("none")),
            "stats": lambda: s.kernels[3](b),  # with the scalar the pipeline got
            "dynamic": lambda: s.pipeline([(k, 0, [c, s.STEP + v("x")]), (k, 0, [a, v("x")])], v("steps"), dynamic=True),
        }

    def connect():
        proc = subprocess.Popen([str(native_agent), "0", "1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        started.append(proc)
        port = int(re.fullmatch(rb"AGENT_READY port=(\d+)\n", proc.stdout.readline())[1])
        connection = socket.socket()
        connection.settimeout(10)
        started.append(connection)
        assert connection.connect_ex(("127.0.0.1", port)) == 0
        return connection

    values = {"x": 5, "steps": 3, "none": 0}
    monkeypatch.setattr(build, "build_cmake_fastrpc", lambda *a, **k: build.FastRPCArtifacts(dsp_skel=str(tmp_path / "libseq_skel.so")))
    (tmp_path / "libseq_skel.so").write_bytes(b"skel")
    sdk = SimpleNamespace(dsp_arch="v79")
    sdk.validate = lambda: sdk
    s = OfflineSession.of_lowered(lowered, sdk=sdk, dsp_arch="v79", files={"weights": FileSpec(str(bundle), 200)})
    bufs = setup(s)
    for name, call in programs(s, *bufs, Param).items():
        s.program(name, call)
    for name, buf in zip("abc", bufs):
        s.view(name, buf)
    s.write_package(tmp_path / "out")

    started = []
    try:
        client = _Client(tmp_path / "out", connect(), {"weights": str(bundle)})
        live = _live_session()
        live._sock = connect()
        live.kernels = [session.SessionKernel(live, i, name, params, []) for i, (name, _, params, _) in enumerate(lowered)]
        live_bufs = setup(live)
        calls = programs(live, *live_bufs, values.__getitem__)
        for name, call in [(None, None), *calls.items()]:
            if name is not None:
                call()
                params = {spec["name"]: values[spec["name"]] for spec in client.package.programs[name].record["params"]}
                assert client.run(name, **params) == ((3, 0) if name == "dynamic" else None)
            seen = [client.view(view) for view in "abc"]
            assert seen == [buf.read() for buf in live_bufs]
            assert any(map(any, seen))
        client.connection.sendall(bytes([session._OP_CLOSE_STREAM]))
        assert client.receive("<B") == (0,)
        live.close()
    finally:
        for item in started:
            if isinstance(item, socket.socket):
                item.close()
            else:
                item.kill()
                item.communicate()


def test_a_real_skel_is_packaged_offline(no_device, monkeypatch, tmp_path):
    if ARCH not in ("v73", "v79"):
        pytest.skip("requires a v73 or v79 build environment")
    try:
        env.HexagonSDK().validate()
    except env.HexagonEnvError as error:
        pytest.skip(str(error))
    s = OfflineSession.of_lowered(streamed_kernels()[:2], dsp_arch=ARCH)
    weight, state = s.buffer(128, streamed=True), s.buffer(128)
    state.write(b"\1" * 128)
    s.program("advance", lambda: s.pipeline([(s.kernels[0], 0, [weight, state, STEP + Param("first")])], Param("steps")))
    s.view("state", state)
    s.write_package(tmp_path / "out")
    p = load_package(tmp_path / "out")
    skel = (tmp_path / "out" / p.manifest["skel"]).read_bytes()
    assert skel == Path(s._artifacts.dsp_skel).read_bytes() and skel[:4] == b"\x7fELF"
    assert p.manifest["target"]["arch"] == ARCH and p.manifest["target"]["workers"] == [{"v73": 4, "v79": 6}[ARCH]]
    assert p.manifest["target"]["recycle_iova"] == (ARCH == "v73" and os.environ.get("TILELANG_HEXAGON_HLOS") == "linux")
    assert p.programs["advance"].encode(first=2, steps=3)


def test_dma_only_contract(fake_build, monkeypatch):
    with _open_offline() as phone, pytest.raises(ValueError, match="Linux v73"):
        phone.buffer(256, dma_only=True)
    with _open_offline((3, 4), True, monkeypatch) as s:
        with pytest.raises(ValueError, match="128-byte"):
            s.buffer(129, dma_only=True)
        with pytest.raises(ValueError, match="resident"):
            s.buffer(128, streamed=True, dma_only=True)
        a = s.buffer(256, dma_only=True)
        assert s.setup[-1]["dma_only"] and a.at(128).dma_only
        request = s._allocation_request
        with pytest.raises(ValueError, match="128-byte"):
            a.at(0, 129)
        with pytest.raises(ValueError, match="128-byte"):
            a.at(1, 128)
        with pytest.raises(ValueError, match="Publish"):
            s.pipeline_batch([s.Publish(a)], call_limit_ms=25)
        with pytest.raises(ValueError, match="annotate_dma_only"):
            s.pipeline_batch([[(s.kernels[0], 0, [a, 0])]], call_limit_ms=25)
        with pytest.raises(ValueError, match="entire allocation"):
            s.view("part", a.at(128), dma_only=True)
        with pytest.raises(ValueError, match="must match"):
            s.view("cached", a)
        s.view("all", a, dma_only=True)
        with pytest.raises(ValueError, match="exclusively"):
            s.view("alias", a, dma_only=True)
        b = s.buffer(256)
        assert "dma_only" not in s.setup[-1]
        s.view("ordinary", b)
        with pytest.raises(ValueError, match="must match"):
            s.view("overlap", b, dma_only=True)
    live = _live_session((3, 4), True)
    live._dsp_arch, live._hlos = "v73", "linux"
    buf = _live_buffer(live, 256, dma_only=True)
    assert live._sock.log[0] == ("send", request)
    assert request == struct.pack("<BQI", session._OP_DMA_ALLOC, 256, 3)
    with pytest.raises(ValueError, match="annotate_dma_only"):
        live.kernels[0](buf, 0)
    with pytest.raises(ValueError, match="Publish"):
        live.pipeline_batch([live.Publish(buf)], call_limit_ms=25)
    live.close()


def test_dma_only_survives_lowering_and_export(fake_build, monkeypatch, tmp_path):
    from tilelang.hexagon import language as T

    @T.prim_func
    def transfer(x: T.Tensor((256,), "uint8"), y: T.Tensor((256,), "uint8")):
        with T.Kernel(2, num_workers=2) as w:
            T.annotate_dma_only(x, y)
            tile = T.alloc_shared((128,), "uint8")
            T.dma_copy(x[w * 128 : w * 128 + 128], tile)
            T.dma_wait(0)
            T.dma_copy(tile, y[w * 128 : w * 128 + 128])
            T.dma_wait(0)

    monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "linux")
    lowered = session.lower_kernels([(transfer, [1])])
    with OfflineSession.of_lowered(lowered, dsp_arch="v73") as s:
        a, b = (s.buffer(256, dma_only=True) for _ in range(2))
        s.view("in", a, dma_only=True)
        s.view("out", b, dma_only=True)
        s.program("copy", lambda: s.pipeline_batch([[(s.kernels[0], 0, [a, b])]], call_limit_ms=25))
        s.write_package(tmp_path / "pkg")
        manifest = json.loads((tmp_path / "pkg" / package.MANIFEST).read_text())
        assert all(view["dma_only"] for view in manifest["views"])


def test_grouped_batch_wire_and_times(fake_build, monkeypatch, tmp_path):
    def steps(s, x):
        left = [(s.kernels[0], 0, (x.at(0, 128), 1))]
        right = [(s.kernels[0], 1, (x.at(128), 2))]
        return [s.Independent(left * 2, right, group=s.ListGroup(2, 10, 8)), s.Independent(left, right)]

    with _open_offline((3, 4), True, monkeypatch) as s:
        items = steps(s, s.buffer(256))
        p = s.program("both", lambda: s.pipeline_batch(items, call_limit_ms=18))
        assert s.setup[-1]["size"] == 4096 and s.setup[-1]["dma_only"]
        wire = p.encode()
        assert struct.unpack_from("<5I", wire, 13) == (session._BATCH_GROUP, 2, 10, 8, 1)
        s.write_package(tmp_path / "pkg")
    assert load_package(tmp_path / "pkg").programs["both"].encode() == wire
    live = _live_session((3, 4), True)
    live._dsp_arch, live._hlos = "v73", "linux"
    items = steps(live, _live_buffer(live, 256))
    live._sock.replies.extend([struct.pack("<i", 1), struct.pack("<5q", 0, 0, 320, 110, 200)])
    result = live.pipeline_batch(items, call_limit_ms=18)
    assert result.item_ns == (110, 200) and result.board_wall_ns == 320
    assert ("send", wire) in live._sock.log
    live._sock.replies.append(struct.pack("<5q", session._TURN_TIMEOUT, 2, 130, 10, 120))
    with pytest.raises(TimeoutError, match="item 1"):
        live.pipeline_batch(items, call_limit_ms=18)
    assert live._closed


def test_grouped_batch_requires_visibility_and_budget(fake_build, monkeypatch):
    with _open_offline((3, 4), True, monkeypatch) as s:
        a, b, c = (s.buffer(128) for _ in range(3))
        k = s.kernels[0]

        def pair(x, y, group=None, join=True):
            return s.Independent([(k, 0, [x, 0])], [(k, 1, [y, 0])], join=join, group=group)

        g = s.ListGroup(2, 12, 8)
        first = pair(a, b, g)
        # A larger ARM deadline includes dispatch and drain without
        # increasing either the declared work cap or the peer timeout.
        s.pipeline_batch([pair(a, b, s.ListGroup(2, 24, 12)), pair(a, b)], call_limit_ms=40)
        for bad in (s.ListGroup(2, 25, 1), s.ListGroup(2, 16, 13)):
            with pytest.raises(ValueError):
                s.pipeline_batch([pair(a, b, bad), pair(a, b)], call_limit_ms=40)
        for bad in (
            s.ListGroup(3, 1, 1),
            s.ListGroup(1, 1, 1),
            s.ListGroup(2, 13, 8),
            s.ListGroup(2, 1, 13),
            s.ListGroup(2, True, 1),
            s.ListGroup(2, 1, 0),
        ):
            with pytest.raises(ValueError):
                s.pipeline_batch([pair(a, b, bad), pair(a, b)], call_limit_ms=20)
        for other in (s.Publish(a), pair(a, b, g), pair(a, b, join=False)):
            with pytest.raises(ValueError):
                s.pipeline_batch([first, other], call_limit_ms=20)
        with pytest.raises(ValueError, match="publication"):
            s.pipeline_batch([first, pair(c, a)], call_limit_ms=20)
        k._dma_only = frozenset([0])
        with pytest.raises(ValueError, match="overlaps"):
            s.pipeline_batch([first, pair(c, c)], call_limit_ms=20)
        s.pipeline_batch([first, pair(c, a)], call_limit_ms=20)
        k._dma_only = frozenset()
        k._readonly = frozenset([0])
        s.pipeline_batch([first, pair(a, a)], call_limit_ms=20)
    with _open_offline((3, 4), monkeypatch=monkeypatch) as phone, pytest.raises(ValueError, match="Linux v73"):
        phone.pipeline_batch([phone.Independent([], [], group=g)] * 2, call_limit_ms=20)


def test_grouped_exchange_uses_lowered_access(fake_build, monkeypatch):
    from session_test_utils import N, dma_step

    monkeypatch.setenv("TILELANG_HEXAGON_HLOS", "linux")
    [(name, source, params, out)] = session.lower_kernels([(dma_step, [1])])
    # An edited source string cannot carry proof of DMA-only access.
    for code in (source, str(source)):
        with OfflineSession.of_lowered([(name, code, params, out)], dsp_arch="v73", processes=2, domains=[3, 4]) as s:
            x, y, a, b = [s.buffer(4 * N) for _ in range(4)]
            k = s.kernels[0]
            send = s.Independent([(k, 0, [x, a])], [(k, 1, [y, b])], group=s.ListGroup(2, 10, 8))
            receive = s.Independent([(k, 0, [b, x])], [(k, 1, [a, y])])
            if code is source:
                s.pipeline_batch([send, receive], call_limit_ms=18)
                with pytest.raises(ValueError, match="overlaps"):
                    s.pipeline_batch([send, s.Independent([(k, 0, [a, x])], [(k, 1, [x, y])])], call_limit_ms=18)
            else:
                with pytest.raises(ValueError, match="publication"):
                    s.pipeline_batch([send, receive], call_limit_ms=18)
