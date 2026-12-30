"""Resident sequence framing and cache-visible dependencies on a native agent."""

import os
from pathlib import Path
import re
import select
import shutil
import socket
import struct
import subprocess
from types import SimpleNamespace

import pytest

from tilelang.engine.param import KernelParam
from tilelang.hexagon.runtime import fastrpc, sequence, session
from tilelang.hexagon.runtime.session import Copy, Run, SequenceError


def _params():
    return [KernelParam("int32", [32]), KernelParam("int32", [])]


@pytest.fixture(scope="module")
def native_agent(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a native C compiler is required")
    root = tmp_path_factory.mktemp("sequence-agent")
    contracts = [(f"kernel_{i}", "", fastrpc._plan(_params()[:1] if i == 3 else _params(), [])) for i in range(4)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fastrpc, "PD_SETUP", "")
        (root / "agent.c").write_text(session.gen_agent("seq_test", contracts))
    headers = {
        "AEEStdErr.h": "typedef int AEEResult;\n#define AEE_SUCCESS 0\n#define AEE_EBADPARM 14\n#define AEE_ENOMEMORY 2\n",
        "remote.h": """#pragma once
#include <stdint.h>
typedef uint64_t remote_handle64;
#define FASTRPC_RESERVE_NEW_SESSION 1
#define FASTRPC_GET_URI 2
typedef struct { char *domain_name, *session_name; int domain_name_len, session_name_len, session_id, effective_domain_id; } remote_rpc_reserve_new_session_t;
typedef struct { char *domain_name, *module_uri, *uri; int domain_name_len, module_uri_len, uri_len, session_id; } remote_rpc_get_uri_t;
int remote_session_control(int, void*, unsigned int);
enum { RPC_DISABLE_QOS, RPC_PM_QOS };
enum { DSPRPC_CONTROL_LATENCY = 1 };
struct remote_rpc_control_latency { uint32_t enable, latency; };
int remote_handle64_control(remote_handle64, uint32_t, void*, uint32_t);
""",
        "rpcmem.h": """#include <stdint.h>
#define RPCMEM_HEAP_ID_SYSTEM 0
#define RPCMEM_DEFAULT_FLAGS 0
#define RPCMEM_FLAG_UNCACHED 1
#define FASTRPC_MAP_FD 0
#define FASTRPC_MAP_FD_DELAYED 1
void* rpcmem_alloc(int, int, int);
void rpcmem_free(void*);
int rpcmem_to_fd(void*);
int fastrpc_mmap(int, int, void*, int, uint64_t, int);
int fastrpc_munmap(int, int, void*, uint64_t);
""",
        "dsp_capabilities_utils.h": """#define CDSP_DOMAIN_ID 3
#define CDSP_DOMAIN_NAME "cdsp"
#define CDSP1_DOMAIN_ID 4
#define MAX_DOMAIN_URI_SIZE 32
typedef struct { const char* uri; } domain;
static domain* get_domain(int id) {
  static domain ds[] = {{"&_dom=cdsp"}, {"&_dom=cdsp1"}};
  return id == 3 || id == 4 ? &ds[id - 3] : 0;
}
""",
        "seq_test.h": """#include <stdint.h>
#include "remote.h"
#define seq_test_URI "sequence"
int seq_test_stream(remote_handle64, int32_t, uint32_t, int32_t);
int seq_test_stages(remote_handle64, const int32_t*, int, int32_t, int32_t, int32_t, uint32_t, int32_t);
int seq_test_worker_capacity(remote_handle64, int32_t*);
int seq_test_pipeline(remote_handle64, int32_t, const int32_t*, int, int32_t, int32_t, int32_t, int32_t);
int seq_test_open(const char*, remote_handle64*);
int seq_test_close(remote_handle64);
int seq_test_release(remote_handle64, int32_t);
int seq_test_sync(remote_handle64, int32_t, uint32_t, uint32_t, int32_t);
int seq_test_run(remote_handle64, int32_t, const int32_t*, int, const uint8_t*, int, uint8_t*, int);
""",
    }
    for name, text in headers.items():
        (root / name).write_text(text)
    harness = Path(__file__).with_name("session_sequence_host.c")
    executable = root / "agent"
    flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if os.environ.get("TL_SEQUENCE_SANITIZERS") == "1" else []
    result = subprocess.run(
        [
            compiler,
            "-std=c11",
            "-D_POSIX_C_SOURCE=200809L",
            "-D_DARWIN_C_SOURCE",
            "-O1",
            "-pthread",
            *flags,
            "-I",
            str(root),
            str(harness),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return executable


@pytest.fixture
def agent(native_agent, request):
    value = getattr(request, "param", 1)
    processes, fault = value if isinstance(value, tuple) else (value, None)
    domains = tuple(processes) if isinstance(processes, list) else (3,) * processes
    processes = len(domains)
    env = os.environ.copy()
    if len(set(domains)) > 1 or isinstance(fault, str):
        env["TL_TEST_TRACE"] = "1"
    if isinstance(fault, str):
        env["TL_TEST_RELEASE_TRACE"] = "1"
        env[f"TL_TEST_{fault}"] = "1"
    elif fault is not None:
        env["TL_TEST_FAIL_CREATE_AFTER"] = str(fault)
    args = [str(native_agent), "0", str(processes)]
    if len(set(domains)) > 1:
        args.append(",".join(map(str, domains)))
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    # The generated main flushes this line only after its real TCP listener is ready.
    if not select.select([proc.stdout], [], [], 5)[0]:
        proc.kill()
        _, error = proc.communicate()
        pytest.fail(f"native agent startup timed out: {error!r}")
    ready = proc.stdout.readline()
    if not re.fullmatch(rb"AGENT_READY port=\d+\n", ready):
        proc.kill()
        _, error = proc.communicate()
        pytest.fail(f"invalid native agent ready line: {ready!r}, {error!r}")
    connection = socket.create_connection(("127.0.0.1", int(ready.split(b"=")[1])), timeout=5)
    connection.settimeout(5)
    instance = session.Session.__new__(session.Session)
    instance.processes = processes
    instance._domains, instance._multiple_domains, instance._capacities = domains, len(set(domains)) > 1, {}
    instance._sock, instance._proc = connection, proc
    instance._closed, instance._holds_device = False, False
    instance._allocations, instance._buffer_generations = {}, {}
    instance._conn = SimpleNamespace(cleanup=lambda: None)
    instance.kernels = [session.SessionKernel(instance, i, f"kernel_{i}", _params()[:1] if i == 3 else _params(), []) for i in range(4)]
    try:
        yield instance
    finally:
        instance.close()
        error = proc.stderr.read().decode()
        proc.stderr.close()
        quarantined = fault in ("DSP_RELEASE", "HOST_UNREGISTER", "ROLLBACK", "IOVA_NO_MAP", "IOVA_RETIRE")
        assert proc.returncode == (124 if fault in ("HUNG_RPC", "HUNG_IOVA") else int(quarantined)), error
        assert "ERROR:" not in error and "runtime error:" not in error, error


@pytest.mark.parametrize(("count", "spec"), [(2, "3,"), (3, "3,4"), (2, "3,4,3"), (2, "3,x"), (5, "4"), (2, "3,0"), (9, "3")])
def test_agent_rejects_invalid_domain_list_before_open(native_agent, count, spec):
    result = subprocess.run(
        [native_agent, "0", str(count), spec, "100"], capture_output=True, timeout=5, env=dict(os.environ, TL_TEST_TRACE="1")
    )
    assert result.returncode == 1 and not result.stdout and not result.stderr


def test_agent_closes_first_domain_if_second_open_fails(native_agent):
    result = subprocess.run(
        [native_agent, "0", "2", "3,4", "100"],
        capture_output=True,
        timeout=5,
        env=dict(os.environ, TL_TEST_TRACE="1", TL_TEST_FAIL_OPEN="1"),
    )
    assert result.returncode == 1 and not result.stdout
    assert result.stderr.splitlines() == [b"open sequence&_dom=cdsp", b"opening process 1 failed: 0xe", b"close 0"]


@pytest.mark.parametrize("agent", [[3, 4]], indirect=True)
def test_open_close_across_domains_needs_no_shared_fd(agent):
    agent.close()
    assert agent._proc.stderr.read().splitlines() == [b"open sequence&_dom=cdsp", b"open sequence&_dom=cdsp1", b"close 0", b"close 1"]


@pytest.mark.parametrize(
    ("agent", "message"),
    [(([3, 4], "FAIL_TURN_MAP"), "mapping or RPC failed"), (([3, 4], "TURN_TIMEOUT"), "turn timed out")],
    indirect=["agent"],
)
def test_cross_domain_turn_failure_retires_both_processes(agent, message):
    buf = agent.buffer(128)
    k = agent.kernels[0]
    # No shared turn page or polling for a single participant.
    if "mapping" in message:
        agent.pipeline([(k, 1, [buf, 0])], 1)
    with pytest.raises(RuntimeError, match=message):
        agent.pipeline([(k, 0, [buf, 0]), (k, 1, [buf, 1])], 1)
    assert agent._closed
    trace = agent._proc.stderr.read().decode().splitlines()
    assert trace[-2:] == ["close 0", "close 1"]
    if "mapping" in message:
        assert [line for line in trace if line.startswith("unmap ")] == ["unmap 100 3", "unmap 100 4", "unmap 101 3"]


@pytest.mark.parametrize("agent", [[4, 3, 3, 4, 4, 3, 3, 4]], indirect=True)
def test_extended_domains_and_shared_buffers(agent, tmp_path):
    assert agent.worker_capacities == tuple(range(1, 9))
    assert agent.worker_capacity == 1
    resident = agent.buffer(128, [0, 2, 7])
    weight = agent.buffer(128, [1, 4, 6], streamed=True)
    path = tmp_path / "input"
    path.write_bytes(b"abcd")
    for buf in (resident, weight):
        buf.write(b"0123")
        assert buf.load(str(path)) == 4 and buf.read(4) == b"abcd"
    k = agent.kernels[0]
    k(resident, 1, process=7)
    assert _ints(resident)[1] == int.from_bytes(b"abcd", "little") + 1
    agent.pipeline([(k, 6, [weight, 1]), (k, 0, [resident, 2]), (k, 6, [weight, 3]), (k, 4, [weight, 4])], 2)
    agent.close()
    trace = agent._proc.stderr.read().decode().splitlines()
    expected = [(4, 0), (3, 0), (3, 1), (4, 1), (4, 2), (3, 2), (3, 3), (4, 3)]
    assert trace[:8] == ["open sequence&_dom=cdsp" + ("1" if d == 4 else "") + (f"&_session={k}" if k else "") for d, k in expected]
    ids = [d | k << 16 for d, k in expected]
    # A single allocation per buffer, plus the turn page at first pipeline.
    fds = list(dict.fromkeys(int(line.split()[1]) for line in trace if line.startswith("map ")))
    assert len(fds) == 3
    for fd, procs, delayed, modes in [
        (fds[0], [0, 2, 7], 0, [0, 0, 1, 1]),
        (fds[1], [1, 4, 6], 1, [0, 0]),
        (fds[2], range(8), 0, [0]),
    ]:
        assert [line for line in trace if line.startswith(f"map {fd} ")] == [f"map {fd} {ids[p]} {delayed}" for p in procs]
        assert [line for line in trace if line.startswith(f"unmap {fd} ")] == [f"unmap {fd} {ids[p]}" for p in procs]
        syncs = [line for line in trace if line.startswith(f"sync {fd} ")]
        assert syncs == [f"sync {fd} {p} {mode}" for mode in modes for p in procs]
    assert trace[-8:] == [f"close {p}" for p in range(8)]


def _ints(buffer):
    return list(struct.unpack(f"<{buffer.nbytes // 4}i", buffer.read()))


@pytest.mark.parametrize("partial_request", [False, True])
def test_control_socket_eof_exits_even_while_launcher_stdin_stays_open(agent, partial_request):
    # A legacy adbd PTY need not propagate the launcher's stdin EOF. Losing
    # the sole control socket must still release buffers and close FastRPC.
    buffer = agent.buffer(128)
    agent.kernels[0](buffer, 7)
    if partial_request:
        agent._sock.sendall(bytes([session._OP_ALLOC]) + b"\x80\0")
    agent._sock.close()
    agent._broken = True  # Deliberate transport loss, not a normal SHUTDOWN.
    assert not agent._proc.stdin.closed
    assert agent._proc.wait(timeout=5) == 0


def test_agent_exits_if_no_control_connection_arrives(native_agent):
    proc = subprocess.Popen(
        [str(native_agent), "0", "1", "3", "100"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        # Keep stdin open throughout: the startup deadline owns this cleanup.
        assert select.select([proc.stdout], [], [], 5)[0]
        assert re.fullmatch(rb"AGENT_READY port=\d+\n", proc.stdout.readline())
        assert proc.wait(timeout=5) == 0
        assert not proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()


@pytest.mark.parametrize("processes", [1, 2])
def test_normal_close_propagates_dsp_failure(native_agent, processes, monkeypatch):
    monkeypatch.setenv("TL_TEST_CLOSE_ERROR", "1")
    proc = subprocess.Popen([str(native_agent), "0", str(processes)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    instance = None
    try:
        assert select.select([proc.stdout], [], [], 5)[0]
        ready = proc.stdout.readline()
        connection = socket.create_connection(("127.0.0.1", int(ready.split(b"=")[1])), timeout=5)
        instance = session.Session.__new__(session.Session)
        instance._closed, instance._holds_device = False, False
        instance._sock, instance._proc = connection, proc
        instance._conn = SimpleNamespace(cleanup=lambda: None)
        with pytest.raises(RuntimeError, match=r"exited \(1\) during normal close"):
            instance.close()
        assert instance._closed and proc.returncode == 1
        errors = proc.stderr.read().decode()
        for p in range(processes):
            assert f"process {p} close failed: 0x1005" in errors
    finally:
        if instance is not None:
            instance.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stderr.close()


def _stats(agent):
    buffer = agent.buffer(128)
    agent.kernels[3](buffer)
    out = _ints(buffer)[:3]
    buffer.free()
    return out


def test_sequence_resident_feedback_cache_lines_and_timings(agent):
    tokens, history = agent.buffer(128), agent.buffer(128)
    tokens.write(struct.pack("<i", 10))
    operations = []
    for i in range(5):
        operations.extend(
            [
                Run(agent.kernels[0], (tokens, i + 1)),
                Copy(tokens, history, 4, src_offset=4, dst_offset=i * 4),
                Copy(tokens, tokens, 4, src_offset=4),
            ]
        )
    result = agent.run_sequence(operations)
    assert result.completed_operations == 15
    assert [run.operation_index for run in result.runs] == [0, 3, 6, 9, 12]
    assert all(run.kernel_index == 0 and run.arm_call_ns >= 0 for run in result.runs)
    assert result.arm_call_ns_sum == sum(run.arm_call_ns for run in result.runs)
    assert result.board_wall_ns >= result.arm_call_ns_sum
    assert _ints(history)[:5] == [11, 13, 16, 20, 25]
    assert _ints(tokens)[0] == 25 and _ints(tokens)[31] == 5
    assert _stats(agent) == [5, 5, 5]


def test_copy_memmove_overlap_and_unaligned_bytes(agent):
    buffer = agent.buffer(256)
    before = bytes(range(256))
    buffer.write(before)
    expected = bytearray(before)
    expected[5:205] = expected[1:201]
    agent.run_sequence([Copy(buffer, buffer, 200, src_offset=1, dst_offset=5)])
    assert buffer.read() == expected
    assert agent.run_sequence([Copy(buffer, buffer, 0, src_offset=256, dst_offset=256)]).completed_operations == 1


@pytest.mark.parametrize("raw", [0x1003, -2147482611])
def test_kernel_failure_preserves_raw_status_and_stops_before_copy(agent, raw):
    source, target = agent.buffer(128), agent.buffer(128)
    with pytest.raises(SequenceError) as failure:
        agent.run_sequence([Run(agent.kernels[0], (source, 7)), Run(agent.kernels[1], (source, raw)), Copy(source, target, 128)])
    error = failure.value
    assert (error.failed_index, error.failure_stage, error.raw_status) == (1, "run", raw & 0xFFFFFFFF)
    assert error.result.completed_operations == 1 and len(error.result.runs) == 2
    assert _ints(source)[1:3] == [7, 1] and _ints(target) == [0] * 32
    assert _stats(agent) == [2, 2, 2]


@pytest.mark.parametrize("sync", [1, 2])
def test_cache_sync_failure_stops_copy_and_next_run(agent, sync):
    source, target = agent.buffer(128), agent.buffer(128)
    source.write(struct.pack("<i", 19))
    with pytest.raises(SequenceError) as failure:
        agent.run_sequence([Run(agent.kernels[2], (source, sync)), Copy(source, target, 4), Run(agent.kernels[0], (source, 1))])
    error = failure.value
    assert (error.failed_index, error.failure_stage, error.raw_status) == (1, "copy", 0x80000073)
    assert error.result.completed_operations == 1 and len(error.result.runs) == 1
    assert _ints(target)[0] == 0 and _stats(agent) == [1, 1, 1]


def test_freed_views_cannot_alias_reallocated_buffer(agent):
    base = agent.buffer(256)
    view = base.at(128)
    old_generation = base._allocation.generation
    base.free()
    replacement = agent.buffer(256)
    assert replacement.id == base.id and replacement._allocation.generation == old_generation + 1
    for stale in (base, view):
        for operation in (
            lambda stale=stale: stale.read(),
            lambda stale=stale: stale.write(b"x"),
            stale.free,
            lambda stale=stale: agent.kernels[0](stale, 1),
            lambda stale=stale: agent.run_sequence([Copy(stale, replacement, 1)]),
        ):
            with pytest.raises(ValueError, match="no longer live"):
                operation()
    assert replacement.read() == bytes(256)


def test_host_prevalidation_rejects_bad_descriptors_without_execution(agent):
    buffer = agent.buffer(256)
    other = session.Session.__new__(session.Session)
    other._closed = True
    foreign = session.DeviceBuffer(other, buffer.id, 128, _allocation=buffer._allocation)
    cases = [
        [],
        [object()],
        [Run(agent.kernels[0], (buffer,))],
        [Run(agent.kernels[0], (buffer, 1 << 31))],
        [Run(agent.kernels[0], (buffer, 1.5))],
        [Run(agent.kernels[0], (None, 1))],
        [Copy(buffer, buffer, -1)],
        [Copy(buffer, buffer, 1, src_offset=1 << 64)],
        [Copy(buffer, foreign, 1)],
        [Copy(buffer, buffer, 257)],
        [Copy(buffer, buffer, 0)] * (sequence.MAX_OPERATIONS + 1),
    ]
    for ops in cases:
        with pytest.raises(ValueError):
            agent.run_sequence(ops)
    with pytest.raises(ValueError, match="128-byte"):
        buffer.at(4)
    assert _stats(agent) == [0, 0, 0]


def test_agent_prevalidation_checks_later_operations_before_any_execution(agent):
    buffer = agent.buffer(128)
    operations, wire = sequence.encode(agent, [Run(agent.kernels[0], (buffer, 1)), Copy(buffer, buffer, 4)])
    # Damage the second Copy's source offset after Python validation.
    bad = bytearray(wire)
    copy = 9 + 12 + 2 * 24
    struct.pack_into("<Q", bad, copy + 4 + 8 + 16, 1 << 63)
    agent._sock.sendall(bad)
    with pytest.raises(SequenceError) as failure:
        sequence.receive(agent, operations)
    assert failure.value.failure_stage == "validation" and failure.value.failed_index == 1
    assert failure.value.result.completed_operations == 0 and not failure.value.result.runs
    assert _ints(buffer) == [0] * 32 and _stats(agent) == [0, 0, 0]


def test_agent_rejects_stale_generation_even_if_buffer_id_is_live(agent):
    buffer = agent.buffer(128)
    operations, wire = sequence.encode(agent, [Run(agent.kernels[0], (buffer, 1))])
    buffer.free()
    replacement = agent.buffer(128)
    assert replacement.id == buffer.id
    agent._sock.sendall(wire)
    with pytest.raises(SequenceError) as failure:
        sequence.receive(agent, operations)
    assert failure.value.failure_stage == "validation" and failure.value.result.completed_operations == 0
    assert _ints(replacement) == [0] * 32


def test_default_run_and_timing_protocol_remain_usable(agent):
    buffer = agent.buffer(128)
    agent.kernels[0](buffer, 9)
    assert _ints(buffer)[1] == 9
    assert agent.last_run_seconds() >= 0
    agent.run_sequence([Run(agent.kernels[0], (buffer, 11))])
    agent.kernels[0](buffer, 13)
    assert _ints(buffer)[1] == 13 and _stats(agent) == [3, 3, 3]


@pytest.mark.parametrize("damage", ["kernel", "arity", "kind", "scalar_offset", "alignment", "size", "truncated", "trailing", "count"])
def test_malformed_wire_contracts_execute_nothing_and_recover(agent, damage):
    buffer = agent.buffer(128)
    operations, wire = sequence.encode(agent, [Run(agent.kernels[0], (buffer, 1))])
    bad = bytearray(wire)
    if damage == "kernel":
        struct.pack_into("<I", bad, 13, 4)
    elif damage == "arity":
        struct.pack_into("<I", bad, 17, 0xFFFFFFFF)
    elif damage == "kind":
        struct.pack_into("<I", bad, 21, 1)  # Inline inputs are not a sequence argument.
    elif damage == "scalar_offset":
        struct.pack_into("<Q", bad, 53, 128)
    elif damage == "alignment":
        struct.pack_into("<Q", bad, 29, 4)
    elif damage == "size":
        struct.pack_into("<Q", bad, 29, 128)  # Aligned, but the kernel's 128 bytes do not fit.
    elif damage == "truncated":
        bad = bad[:-1]
        struct.pack_into("<I", bad, 1, len(bad) - 9)
    elif damage == "trailing":
        bad += b"x"
        struct.pack_into("<I", bad, 1, len(bad) - 9)
    else:
        struct.pack_into("<I", bad, 5, sequence.MAX_OPERATIONS + 1)
    agent._sock.sendall(bad)
    with pytest.raises(SequenceError) as failure:
        sequence.receive(agent, operations)
    assert failure.value.failure_stage == "validation"
    assert failure.value.result.completed_operations == 0
    assert _stats(agent) == [0, 0, 0]
    assert agent.run_sequence(operations).completed_operations == 1


def test_maximum_operation_count_and_long_recurrence(agent):
    buffer = agent.buffer(128)
    result = agent.run_sequence([Copy(buffer, buffer, 0)] * sequence.MAX_OPERATIONS)
    assert result.completed_operations == sequence.MAX_OPERATIONS and not result.runs
    ops = [
        op
        for _ in range(519)
        for op in (Run(agent.kernels[0], (buffer, 1)), Copy(buffer, buffer, 4, src_offset=4), Copy(buffer, buffer, 0))
    ]
    result = agent.run_sequence(ops)
    assert result.completed_operations == 1557 and len(result.runs) == 519
    assert _ints(buffer)[0] == 519 and _stats(agent) == [519, 519, 519]


def test_view_free_and_session_close_invalidate_all_views(agent):
    buffer = agent.buffer(256)
    view = buffer.at(128)
    view.free()
    with pytest.raises(ValueError, match="no longer live"):
        buffer.read()
    live = agent.buffer(128)
    agent.close()
    with pytest.raises(ValueError, match="no longer live"):
        live.read()
    with pytest.raises(ValueError, match="closed"):
        agent.buffer(128)


def test_lost_allocation_reply_closes_session_and_invalidates_views(agent, monkeypatch):
    live = agent.buffer(128)

    def lost(_):
        raise ConnectionError("allocation reply lost")

    monkeypatch.setattr(agent, "_recv", lost)
    with pytest.raises(ConnectionError, match="reply lost"):
        agent.buffer(128)
    assert agent._closed and not live._allocation.alive
    assert agent._buffer_generations[live.id] == 1


@pytest.mark.parametrize(
    "response",
    [
        struct.pack("<IIIIIq", 0, 0, 2, 0x8000040D, 0, 10),  # Failed Run timing missing.
        struct.pack("<IIIIIq", 0, 0, 3, 1, 0, 10),  # Run reported as Copy failure.
        struct.pack("<IIIIIq", 1, 0, 2, 1, 0, 10),  # Completed and failed index disagree.
        struct.pack("<IIIIIq", 0, 0xFFFFFFFF, 0, 0, 0, 10),  # Incomplete success.
        struct.pack("<IIIIIq", 0, 0xFFFFFFFF, 1, 0, 0, 0),  # Failure without status.
    ],
)
def test_malformed_response_closes_session_without_replaying(agent, monkeypatch, response):
    buffer = agent.buffer(128)
    monkeypatch.setattr(agent, "_recv", lambda n: response)
    with pytest.raises(RuntimeError, match="Hexagon sequence"):
        agent.run_sequence([Run(agent.kernels[0], (buffer, 1))])
    assert agent._closed and not buffer._allocation.alive


def test_payload_limit_and_forged_kernel_identity(agent, monkeypatch):
    buffer = agent.buffer(128)
    forged = session.SessionKernel(agent, 123456, "forged", _params(), [])
    with pytest.raises(ValueError, match="kernel must belong"):
        agent.run_sequence([Run(forged, (buffer, 1))])
    monkeypatch.setattr(sequence, "MAX_BYTES", 59)
    with pytest.raises(ValueError, match="payload may not exceed"):
        agent.run_sequence([Run(agent.kernels[0], (buffer, 1))])
    assert _stats(agent) == [0, 0, 0]


def test_invalid_allocation_size_does_not_close_session(agent):
    buffer = agent.buffer(128)
    for size in (1.5, "128", -1, 0, 1 << 31):
        with pytest.raises(ValueError):
            agent.buffer(size)
    assert buffer.read() == bytes(128) and not agent._closed


@pytest.mark.parametrize("size", [0, 1 << 31, 1 << 32, (1 << 64) - 1])
def test_agent_rejects_oversized_alloc_before_narrowing_and_preserves_generations(agent, size):
    agent._sock.sendall(bytes([session._OP_ALLOC]) + struct.pack("<QI", size, 1))
    assert struct.unpack("<i", agent._recv(4)) == (-1,)
    buffer = agent.buffer(128)
    assert buffer.id == 0 and buffer._allocation.generation == 1
    assert agent.run_sequence([Run(agent.kernels[0], (buffer, 7))]).completed_operations == 1
    assert _ints(buffer)[1] == 7


def test_failed_free_closes_session_and_invalidates_views(agent, monkeypatch):
    buffer = agent.buffer(128)
    sock = agent._sock

    class BrokenFree:
        def sendall(self, data):
            if data[0] == session._OP_FREE:
                raise ConnectionError("FREE send failed")
            return sock.sendall(data)

        def close(self):
            sock.close()

    monkeypatch.setattr(agent, "_sock", BrokenFree())
    with pytest.raises(ConnectionError, match="FREE send failed"):
        buffer.free()
    assert agent._closed and not buffer._allocation.alive


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_resident_sequence_on_device():
    source = """#include <stdint.h>
int32_t feedback(int32_t* values, int32_t scalar) {
  values[1] = values[0] + scalar;
  values[31] += 1;
  return 0;
}
"""
    failure = """#include <stdint.h>
int32_t fail_after_write(int32_t* values, int32_t status) {
  values[2] += 1;
  return status;
}
"""
    with session.Session.of_lowered([("feedback", source, _params(), []), ("fail_after_write", failure, _params(), [])]) as device:
        tokens, history = device.buffer(128), device.buffer(128)
        tokens.write(struct.pack("<i", 10))
        operations = []
        for i in range(8):
            operations.extend(
                [
                    Run(device.kernels[0], (tokens, i + 1)),
                    Copy(tokens, history, 4, src_offset=4, dst_offset=i * 4),
                    Copy(tokens, tokens, 4, src_offset=4),
                ]
            )
        result = device.run_sequence(operations)
        assert result.completed_operations == 24 and len(result.runs) == 8
        assert result.board_wall_ns >= result.arm_call_ns_sum > 0
        assert _ints(history)[:8] == [11, 13, 16, 20, 25, 31, 38, 46]
        assert _ints(tokens)[0] == 46 and _ints(tokens)[31] == 8
        before = history.read()
        with pytest.raises(SequenceError) as error:
            # The DSP dispatcher adds KERNEL_STATUS_BASE to the kernel's TL_ERR_*.
            device.run_sequence([Run(device.kernels[1], (tokens, 3)), Copy(tokens, history, 128)])
        assert (error.value.failed_index, error.value.raw_status, error.value.result.completed_operations) == (0, 0x1003, 0)
        assert len(error.value.result.runs) == 1 and history.read() == before
        assert _ints(tokens)[2] == 1
        # Reuse the same synchronized connection after a kernel failure.
        assert device.run_sequence([Copy(tokens, history, 4)]).completed_operations == 1
        assert _ints(history)[0] == 46


@pytest.mark.parametrize("agent", [2], indirect=True)
def test_sequence_copies_sync_all_mapped_processes(agent):
    # Process 1 dirties its own cache. ARM Copy must publish it and invalidate
    # process 0's old destination line before process 0 consumes the copy.
    source = agent.buffer(128, processes=[1])
    target = agent.buffer(128)
    agent.kernels[0](target, 99, process=0)
    agent.kernels[0](source, 17, process=1)
    result = agent.run_sequence([Copy(source, target, 4, src_offset=4), Run(agent.kernels[0], (target, 3))])
    assert result.completed_operations == 2
    assert _ints(target)[:2] == [17, 20]
    with pytest.raises(ValueError, match="mapped into"):
        agent.run_sequence([Run(agent.kernels[0], (source, 1))])


@pytest.mark.parametrize("agent", [2], indirect=True)
def test_agent_sequence_rejects_unmapped_run_before_execution(agent):
    shared = agent.buffer(128)
    private = agent.buffer(128, processes=[1])
    operations, wire = sequence.encode(agent, [Run(agent.kernels[0], (shared, 1))])
    bad = bytearray(wire)
    struct.pack_into("<I", bad, 25, private.id)
    agent._sock.sendall(bad)
    with pytest.raises(SequenceError) as error:
        sequence.receive(agent, operations)
    assert error.value.failure_stage == "validation"
    assert error.value.result.completed_operations == 0
    assert _stats(agent) == [0, 0, 0]


def test_pipeline_and_sequence_have_distinct_wire_operations(agent):
    buffer = agent.buffer(128)
    # The fake DSP only accepts zero pipeline steps; this checks framing and
    # dispatch coexistence, not DSP pipeline execution or synchronization.
    agent.pipeline([(agent.kernels[0], 0, (buffer, 1))], 0)
    assert agent.run_sequence([Run(agent.kernels[0], (buffer, 7))]).completed_operations == 1
    assert _ints(buffer)[1] == 7


@pytest.mark.parametrize("agent,process", [((1, 0), 0), ((2, 0), 1)], indirect=["agent"])
def test_single_stage_pipeline_reuses_the_calling_thread_and_recovers(agent, process):
    # The first pthread_create would fail. A single stage calls FastRPC on
    # the agent thread, including when it selects a non-default DSP process.
    buffer = agent.buffer(128, processes=[process])
    stages = [(agent.kernels[0], process, (buffer, 1))]
    for _ in range(256):
        agent.pipeline(stages, 0)
    # The native fake DSP rejects nonzero steps. Its complete error reply
    # leaves the same connection usable by the next pipeline and direct run.
    with pytest.raises(RuntimeError, match="FastRPC call failed"):
        agent.pipeline(stages, 1)
    # The agent forwards STEP's offset for the DSP to expand on each step.
    agent.pipeline([(agent.kernels[0], process, (buffer, session.Session.STEP + 17))], 0)
    assert agent.last_run_seconds() >= 0
    stats = agent.buffer(128)
    agent.kernels[3](stats)
    values = _ints(stats)
    assert values[3:9] == [258, 0, 0, process, session._STEP, 17]
    agent.kernels[0](buffer, 7, process=process)
    assert _ints(buffer)[1] == 7


@pytest.mark.parametrize("agent,created", [((3, 1), 1), ((3, 2), 2)], indirect=["agent"])
def test_pipeline_thread_creation_failure_starts_no_stage_and_recovers(agent, created):
    buffer = agent.buffer(128)
    stages = [(agent.kernels[0], p, (buffer, 1)) for p in range(3)]
    with pytest.raises(RuntimeError, match="FastRPC call failed"):
        agent.pipeline(stages, 4)
    stats = agent.buffer(128)
    agent.kernels[3](stats)
    before = _ints(stats)
    assert before[3] == 0  # No stage entered its FastRPC pipeline call.
    assert before[4] == before[5] == created
    agent.pipeline(stages, 0)
    agent.kernels[3](stats)
    after = _ints(stats)
    assert after[3] == 3 and after[4] == after[5] == before[4] + 3
    assert agent.run_sequence([Run(agent.kernels[0], (buffer, 7))]).completed_operations == 1
    assert _ints(buffer)[1] == 7


@pytest.mark.parametrize("agent", [2], indirect=True)
def test_streamed_pipeline_groups_by_process_and_budgets_whole_allocations(agent, tmp_path):
    k = agent.kernels[0]
    agent.streamed_budget = 384
    a = agent.buffer(256, streamed=True)
    b = agent.buffer(128, [0], streamed=True)
    c = agent.buffer(256, [0], streamed=True)
    d = agent.buffer(256, [1], streamed=True)
    view = a.at(128)
    assert view.streamed
    view.write(b"weight")
    assert view.read(6) == b"weight"
    path = tmp_path / "data"
    path.write_bytes(b"replacement")
    assert view.load(str(path)) == 11
    assert view.read(11) == b"replacement"

    def stage(buf, process=0):
        return (k, process, [buf, session.Session.STEP + 5])

    # Distinct processes have independent budgets. Aliases and repeated
    # arguments count once, but a 128-byte view still costs 256 bytes.
    stages = [stage(view), stage(d, 1), stage(a), stage(b), stage(c)]
    agent.pipeline(stages, 1)
    with pytest.raises(ValueError, match="512 streamed bytes"):
        agent.pipeline(stages, 2)  # last -> first
    with pytest.raises(ValueError, match="512 streamed bytes"):
        agent.pipeline([stage(view), stage(d, 1), stage(c)], 1, prefetch=False)
    with pytest.raises(ValueError, match="runs on process"):
        agent.pipeline([stage(b, 1)], 1)
    agent.pipeline([stage(a), stage(b), stage(a)], 2, prefetch=False)
    stats = agent.buffer(128)
    agent.pipeline([stage(stats), stage(stats)], 1)
    agent.kernels[3](stats)
    assert _ints(stats)[3:6] == [4, 2, 2]
    view.free()
    with pytest.raises(ValueError, match="no longer live"):
        agent.pipeline([stage(a)], 1)
    replacement = agent.buffer(128)
    assert replacement.id == a.id and not replacement.streamed
    k(replacement, 1)


@pytest.mark.parametrize("agent", [2], indirect=True)
def test_streamed_host_update_requires_every_process(agent, tmp_path):
    state = agent.buffer(128)
    weight = agent.buffer(256, streamed=True).at(128)
    weight.write(b"old")
    path = tmp_path / "update"
    path.write_bytes(b"new")
    for update in (lambda: weight.write(b"new"), lambda: weight.load(str(path))):
        agent.kernels[2](state, 2)  # reject the second notification
        with pytest.raises(session._KernelError):
            update()
        assert weight.read(3) == b"old"
    assert weight.load(str(path)) == 3
    assert weight.read(3) == b"new"


@pytest.mark.parametrize(("agent", "registered"), [(([3, 4], "SECOND_MAP"), 1), (([3, 4], "SECOND_STREAM"), 2)], indirect=["agent"])
def test_stream_registration_rolls_back_before_reusing_slot(agent, registered):
    with pytest.raises(RuntimeError, match="could not allocate"):
        agent.buffer(128, streamed=True)
    replacement = agent.buffer(128, [0], streamed=True)
    assert replacement.id == 0 and replacement._allocation.generation == 1
    replacement.free()
    agent.close()
    trace = agent._proc.stderr.read().decode().splitlines()
    assert sum(line.startswith("map 100 ") for line in trace) == registered
    for p in range(registered):
        assert trace.index(f"release 100 {p}") < trace.index(f"unmap 100 {3 + p}") < trace.index("free 100")
    assert trace.index("free 100") < trace.index("map 101 3 1")


@pytest.mark.parametrize("agent", [([3, 4], "ROLLBACK")], indirect=True)
def test_failed_stream_rollback_quarantines_and_closes(agent):
    with pytest.raises(RuntimeError, match="rollback unconfirmed.*quarantined"):
        agent.buffer(128, streamed=True)
    assert agent._closed
    trace = agent._proc.stderr.read().decode().splitlines()
    assert trace.count("release 100 0") == 1 and "unmap 100 3" not in trace
    assert trace.index("release 100 1") < trace.index("unmap 100 4")
    assert "free 100" not in trace and trace[-1] == "retained 100 at close 1"


@pytest.mark.parametrize(("agent", "host"), [(([3, 4], "DSP_RELEASE"), False), (([3, 4], "HOST_UNREGISTER"), True)], indirect=["agent"])
@pytest.mark.parametrize("explicit", [True, False])
def test_unconfirmed_stream_release_invalidates_session(agent, host, explicit):
    weight = agent.buffer(128, streamed=True)
    other = agent.buffer(128)
    agent.pipeline([(agent.kernels[0], 0, [weight, 1])], 1)
    with pytest.raises(RuntimeError, match="streamed release unconfirmed.*quarantined"):
        if explicit:
            weight.free()
        else:
            agent.close()
    assert agent._closed and not weight._allocation.alive and not other._allocation.alive
    with pytest.raises(ValueError, match="closed"):
        agent.buffer(128)
    trace = agent._proc.stderr.read().decode().splitlines()
    assert "free 100" not in trace and "free 101" in trace
    for p in range(2):
        assert trace.count(f"release 100 {p}") == 1 and f"unmap 100 {3 + p}" not in trace
        assert trace.index(f"release 100 {p}") < trace.index(f"close {p}") < trace.index(f"retained 100 at close {p}")
        assert trace.count(f"failed unmap 100 {3 + p}") == int(host)


def test_streamed_buffers_require_stages_and_explicit_writes(agent):
    k = agent.kernels[0]
    ro = agent.buffer(128, streamed=True)
    with pytest.raises(ValueError, match="pipeline"):
        k(ro, 1)
    with pytest.raises(ValueError, match="pipeline"):
        agent.run_sequence([Run(k, (ro, 1))])
    with pytest.raises(ValueError, match="writable"):
        agent.buffer(128, writable=True)
    with pytest.raises(ValueError, match="prefetch"):
        agent.pipeline([(k, 0, [ro, 1])], 1, prefetch=2)
    k.out_idx = [0]
    with pytest.raises(ValueError, match="writable"):
        agent.pipeline([(k, 0, [ro, 1])], 1)
    state = agent.buffer(128, streamed=True, writable=True)
    agent.pipeline([(k, 0, [state, 1])], 1)
    with pytest.raises(RuntimeError, match="closing the session"):
        agent.pipeline([(agent.kernels[1], 0, [ro, 0])], 1)
    assert agent._closed
    with pytest.raises(ValueError, match="no longer live"):
        state.read()


@pytest.mark.parametrize("budget", [True, -1, 0, 2**32, 1.5])
def test_bad_streamed_budget_fails_before_build(budget):
    with pytest.raises(ValueError, match="streamed_budget"):
        session.Session.of_lowered([], streamed_budget=budget)


@pytest.mark.parametrize("agent", [[4, 3, 4]], indirect=True)
def test_gang_and_ring_protocol(agent):
    k = agent.kernels[0]
    page = agent.buffer(4096)
    page.write(b"\x01" * 4096)
    weight = agent.buffer(128, streamed=True)
    a, b, c = ((k, p, [weight, agent.STEP]) for p in range(3))
    agent.pipeline([a, [b, c], b], 4, control=page)
    assert page.read(128) == bytes(128)
    agent.pipeline([agent.Stage([b, a], ring_depth=2), agent.Stage(c, ring_depth=3), b], 6, prefetch=False)
    assert len(agent._allocations) == 2  # automatically allocated page released
    agent.close()
    trace = agent._proc.stderr.read().decode().splitlines()
    for p in range(3):
        assert [line for line in trace if line.startswith(f"edge {p} ")] == [
            f"edge {p} {i} {depth} {mask}"
            for depths, masks in [([0, 0, 0], [2, 3, 1]), ([2, 3, 0], [3, 2, 1])]
            for i, (depth, mask) in enumerate(zip(depths, masks))
        ]


@pytest.mark.parametrize("agent", [[3, 4, 3]], indirect=True)
def test_gang_rejects_invalid_schedules_before_launch(agent):
    k = agent.kernels[0]
    buf = agent.buffer(128)
    a, b, c = ((k, p, [buf, 1]) for p in range(3))
    for invalid in ([], [a, a], [a, c], [a, b, c]):
        with pytest.raises(ValueError, match="gang"):
            agent.pipeline([invalid], 1)
    for depth in (-1, True, 2**31, 1.5):
        with pytest.raises(ValueError, match="ring_depth"):
            agent.pipeline([agent.Stage(a, depth), b], 2)
    for invalid in ([agent.Stage(a, 2)], [agent.Stage(a, 2), b, a], [agent.Stage(a, 2), c]):
        with pytest.raises(ValueError, match="ring_depth|both cDSPs"):
            agent.pipeline(invalid, 2)
    for page in (buf, agent.buffer(4096, [0]), agent.buffer(4096, streamed=True), agent.buffer(8192).at(128)):
        with pytest.raises(ValueError, match="control"):
            agent.pipeline([[a, b]], 1, control=page)
    with pytest.raises(ValueError, match="control"):
        agent.pipeline([a, b], 1, control=buf)
    control = agent.buffer(4096)
    with pytest.raises(ValueError, match="separate from control"):
        agent.pipeline([agent.Stage([a, b], when=agent.Word(control, 0))], 1, control=control)
    for size in (0, True, 2.5, 1025):
        with pytest.raises(ValueError):
            agent.control_bytes(size)
    assert agent.control_bytes(20) >= (6 + 2 * 20) * 128
    assert _ints(buf) == [0] * 32


@pytest.mark.parametrize("agent", [[3, 4, 3]], indirect=True)
def test_agent_rejects_two_gang_members_on_same_domain(agent):
    page = agent.buffer(4096)
    # Bypass host validation. Stage 0 illegally names PDs 0 and 2.
    wire = struct.pack("<BiiiIiiii", session._OP_EDGES, 2, 1, 1, 4096, 0, 45000, page.id, 0)
    for p in (0, 2):
        wire += struct.pack("<11i", p, 9, 0, 0, 2, 0, page.id, 0, 3, 1, 0)
    agent._sock.sendall(wire)
    assert agent._sock.recv(1) == b""
    agent._broken = True


@pytest.mark.parametrize("agent", [([3, 4], "LATE_RPC")], indirect=True)
def test_gang_agent_deadline_allows_rpc_cleanup(agent, monkeypatch):
    monkeypatch.setattr(session, "CALL_TIMEOUT", 6.1)
    buf = agent.buffer(128)
    with pytest.raises(RuntimeError, match="DSP state unknown.*timed out"):
        agent.pipeline([[(agent.kernels[0], p, [buf, 1]) for p in range(2)]], 1)
    assert agent._closed
    trace = agent._proc.stderr.read().decode().splitlines()
    assert trace[-2:] == ["close 0", "close 1"]


@pytest.mark.parametrize("agent", [([3, 4], "HUNG_RPC")], indirect=True)
def test_gang_stuck_driver_exits_without_freeing_live_arguments(agent, monkeypatch):
    monkeypatch.setattr(session, "CALL_TIMEOUT", 6.1)
    agent._sock.settimeout(8)
    buf = agent.buffer(128)
    with pytest.raises(RuntimeError, match="DSP state unknown"):
        agent.pipeline([[(agent.kernels[0], p, [buf, 1]) for p in range(2)]], 1)
    assert agent._closed and agent._proc.returncode == 124
    trace = agent._proc.stderr.read().decode()
    assert "FastRPC did not return after abort" in trace and "unmap " not in trace


@pytest.mark.parametrize("budget", [0, -1, 1 << 32, True, 3.5])
def test_bad_iova_budget_fails_before_build(budget):
    with pytest.raises(ValueError, match="iova_budget"):
        session.Session.of_lowered([], iova_budget=budget)


@pytest.mark.parametrize("agent", [[4, 3, 4]], indirect=True)
def test_iova_recycling_across_gangs_and_rings(agent):
    agent._recycle_iova = True
    agent.iova_budget = 8192
    k = agent.kernels[0]
    weight = agent.buffer(4096, streamed=True)
    weight.at(128).write(b"updated")
    a, b, c = ((k, p, [weight.at(128), agent.STEP]) for p in range(3))
    agent.pipeline([a, [b, c]], 2)
    agent.pipeline([agent.Stage([a, b], 2), c], 1, prefetch=False)
    weight.free()
    # Reusing the logical id must not inherit a previous registration.
    never = agent.buffer(4096, streamed=True)
    assert never.id == weight.id
    never.free()
    agent.close()
    trace = agent._proc.stderr.read().decode().splitlines()
    # One fd in three PDs. Only actual map requests register it.
    maps = [line.split() for line in trace if line.startswith("map ") and line.endswith(" 1")]
    assert len(maps) == 9 and len({row[1] for row in maps}) == 1
    for domain in (4, 3, 4 | 1 << 16):
        assert trace.count(f"unmap {maps[0][1]} {domain}") == 3


@pytest.mark.parametrize("agent", [2], indirect=True)
def test_streamed_iova_validation(agent):
    agent._recycle_iova = True
    agent.iova_budget = 8192
    a = agent.buffer(4097, streamed=True).at(128, 128)
    b = agent.buffer(128, streamed=True)
    mid = agent.buffer(128)
    k = agent.kernels[0]

    def stage(buf, p=0):
        return k, p, [buf, agent.STEP]

    # Alias the same whole fd, with a nonstreamed gap before the other.
    plan = [stage(a), stage(a), stage(mid), stage(b)]
    agent.pipeline(plan, 1)
    with pytest.raises(ValueError, match="12288 streamed IOVA"):
        agent.pipeline(plan, 2)  # wrap
    with pytest.raises(ValueError, match="12288 streamed IOVA"):
        agent.pipeline([stage(a), stage(b, 1)], 1)  # same domain
    agent.pipeline([stage(b), stage(b, 1)], 2)  # reuse after local validation errors


@pytest.mark.parametrize(
    ("agent", "registered", "unregisters"),
    [((1, "IOVA_REGISTER"), False, 0), ((1, "IOVA_RETIRE"), True, 1), ((1, "IOVA_NO_MAP"), True, 0)],
    indirect=["agent"],
)
def test_recycle_driver_error_closes_session(agent, registered, unregisters):
    agent._recycle_iova = True
    weight = agent.buffer(128, streamed=True)
    with pytest.raises(RuntimeError, match="mapping or RPC failed"):
        agent.pipeline([(agent.kernels[0], 0, [weight, 1])], 1)
    assert agent._closed
    trace = agent._proc.stderr.read().decode().splitlines()
    assert trace.count("map 100 3 1") == int(registered)
    assert trace.count("failed unmap 100 3") == unregisters
    if registered:
        assert "free 100" not in trace and trace[-1] == "retained 100 at close 0"
        assert "unmap 100 3" not in trace
    else:
        assert "free 100" in trace


@pytest.mark.parametrize("agent", [(1, "HUNG_IOVA")], indirect=True)
def test_stalled_iova_service_exits_without_freeing_live_request(agent, monkeypatch):
    agent._recycle_iova = True
    monkeypatch.setattr(session, "CALL_TIMEOUT", 6.1)
    agent._sock.settimeout(8)
    weight = agent.buffer(128, streamed=True)
    with pytest.raises(RuntimeError, match="DSP state unknown"):
        agent.pipeline([(agent.kernels[0], 0, [weight, 1])], 1)
    assert agent._closed and agent._proc.returncode == 124


@pytest.mark.parametrize("agent", [(1, 0), (1, 1), ([4, 3], 2)], indirect=True)
def test_partial_iova_thread_launch_starts_no_rpc(agent):
    agent._recycle_iova = True
    weight = agent.buffer(128, streamed=True)
    plan = [(agent.kernels[0], p, [weight, 1]) for p in range(agent.processes)]
    with pytest.raises(session._KernelError):
        agent.pipeline(plan, 1)
    assert weight.read(4) == bytes(4)
    agent.close()
    assert not any(line.startswith("map ") and line.endswith(" 1") for line in agent._proc.stderr.read().decode().splitlines())


@pytest.mark.parametrize("agent", [1, 2, [3, 4]], indirect=True)
def test_dynamic_event_order_and_wrap(agent):
    buf = agent.buffer(128)
    count = 781
    stages = [(agent.kernels[0], p, [buf, count]) for p in range(agent.processes)]
    plan = [stages] if agent._multiple_domains else stages
    seen = []
    assert agent.pipeline(plan, 1, on_event=seen.append) == (1, False, False)
    for p in range(agent.processes):
        stage = 0 if agent._multiple_domains else p
        assert [e for e in seen if e.process == p] == [session.PipelineEvent(p, 0, stage, -17 - p, i) for i in range(count)]
    # A cancel racing the final frame is one-way, and cannot spill into the next call.
    agent._sock.sendall(bytes([session._OP_CANCEL]))
    assert agent.pipeline(plan, 1, dynamic=True) == (1, False, False)
    assert agent.pipeline(stages, 0) == (0, False, False)


@pytest.mark.parametrize("agent", [(1, "FINAL_DRAIN")], indirect=True)
def test_dynamic_final_drain_after_caller_exit(agent):
    buf = agent.buffer(128)
    seen = []
    assert agent.pipeline([(agent.kernels[0], 0, [buf, 256])], 1, on_event=seen.append) == (1, False, False)
    assert seen == [(0, 0, 0, -17, i) for i in range(256)]


@pytest.mark.parametrize("agent", [([3, 4], "EVENT_DEADLINE")], indirect=True)
def test_dynamic_events_do_not_extend_watchdog(agent, monkeypatch):
    monkeypatch.setattr(session, "CALL_TIMEOUT", 6.2)
    buf = agent.buffer(128)
    seen = []
    with pytest.raises(RuntimeError, match="DSP state unknown.*timed out"):
        agent.pipeline([[(agent.kernels[0], p, [buf, 1]) for p in range(2)]], 1, on_event=seen.append)
    assert agent._closed and len(seen) > 2


def test_dynamic_callback_failure_drains_and_preserves_session(agent):
    buf = agent.buffer(128)
    plan = [(agent.kernels[0], 0, [buf, -1])]
    seen = []
    error = RuntimeError("callback failed")

    def callback(event):
        seen.append(event.value)
        raise error

    with pytest.raises(RuntimeError) as exc:
        agent.pipeline(plan, 4, on_event=callback)
    assert exc.value is error and seen == [-1]

    def cancel(event):
        seen.append(event.value)
        return True

    for steps in (1, 4):
        seen.clear()
        assert agent.pipeline(plan, steps, on_event=cancel) == (1, steps > 1, True)
        assert seen == [-1, -2]
    assert agent.pipeline(plan, 0, dynamic=True) == (0, False, False)
    assert agent.pipeline(plan, 0) == (0, False, False)


@pytest.mark.parametrize("agent", [(1, "SLOW_IOVA")], indirect=True)
def test_dynamic_events_service_iova_during_socket_backpressure(agent):
    agent._recycle_iova = True
    weight = agent.buffer(128, streamed=True)
    seen = []
    plan = [(agent.kernels[0], 0, [weight, agent.STEP])]
    assert agent.pipeline(plan, 4, on_event=seen.append) == (4, False, False)
    assert seen == [(0, i, 0, -17, i) for i in range(4)]
    weight.free()


@pytest.mark.parametrize("agent", [(1, 0), (1, 1), (2, 2)], indirect=True)
def test_dynamic_launch_failure_joins_service(agent):
    buf = agent.buffer(128)
    plan = [(agent.kernels[0], p, [buf, 1]) for p in range(agent.processes)]
    with pytest.raises(session._KernelError):
        agent.pipeline(plan, 1, dynamic=True)
    assert agent.pipeline(plan, 1, dynamic=True) == (1, False, False)


def test_dynamic_socket_eof_cancels_active_caller(agent):
    buf = agent.buffer(128)

    def disconnect(event):
        agent._sock.shutdown(socket.SHUT_WR)

    with pytest.raises(RuntimeError, match="DSP state unknown"):
        agent.pipeline([(agent.kernels[0], 0, [buf, -1])], 4, on_event=disconnect)
    assert agent._closed


@pytest.mark.parametrize("agent", [([3, 4], 2)], indirect=True)
def test_multi_domain_pipeline_reuses_callers(agent):
    # A third pthread_create would fail. Closing the native stub also checks
    # that every caller has joined before the first process handle closes.
    buf = agent.buffer(128)
    stages = [(agent.kernels[0], p, (buf, 1)) for p in (0, 1)]
    for _ in range(128):
        agent.pipeline([stages], 0)
    stats = agent.buffer(128)
    agent.kernels[3](stats)
    assert _ints(stats)[3:6] == [256, 2, 0]


@pytest.mark.parametrize("agent", [([3, 4], 1)], indirect=True)
def test_multi_domain_partial_launch_starts_no_rpc_and_recovers(agent):
    buf = agent.buffer(128)
    stages = [(agent.kernels[0], p, (buf, 1)) for p in (0, 1)]
    with pytest.raises(RuntimeError, match="FastRPC call failed"):
        agent.pipeline([stages], 1)
    stats = agent.buffer(128)
    agent.kernels[3](stats)
    assert _ints(stats)[3:6] == [0, 1, 0]
    agent.pipeline([stages], 0)
    agent.kernels[3](stats)
    assert _ints(stats)[3:6] == [2, 2, 0]
    agent.close()
    trace = agent._proc.stderr.read().decode().splitlines()
    assert trace[-2:] == ["close 0", "close 1"]


@pytest.mark.parametrize("agent", [([3, 4], "BATCH")], indirect=True)
def test_batch_unequal_lists_join_and_publish(agent):
    x = agent.buffer(256)
    left, right = x.at(0, 128), x.at(128, 128)
    add, _, meet, _ = agent.kernels
    pair = agent.Independent(
        [(meet, 0, (left, 0)), (add, 0, (left, 3)), (add, 0, (left, 5))],
        [(meet, 1, (right, 0)), (add, 1, (right, 11))],
    )
    # Both primed lines must be invalidated before readers switch sides.
    prime = [(add, 1, (left, 0)), (add, 0, (right, 0))]
    finish = [(add, 1, (left, 7)), (add, 0, (right, 13))]
    items = [[prime], pair, agent.Publish(right), agent.Publish(left), [finish]]
    result = agent.pipeline_batch(items, call_limit_ms=500)
    assert len(result.item_ns) == len(items) and result.board_wall_ns >= sum(result.item_ns) > 0
    assert _ints(x)[::32] == [15, 24]
    assert len(agent._allocations) == 1
    # Reuse both resident callers for short and unequal schedules.
    for _ in range(8):
        agent.pipeline_batch([agent.Independent([finish[0]], [finish[1]]), [finish[0]]], call_limit_ms=500)
    stats = agent.buffer(128)
    agent.kernels[3](stats)
    assert _ints(stats)[3:6] == [30, 2, 0]
    assert _ints(x)[::32] == [127, 128]


@pytest.mark.parametrize("agent", [([3, 4], "BATCH")], indirect=True)
def test_batch_independent_continuation(agent):
    x = agent.buffer(256)
    left, right = x.at(0, 128), x.at(128, 128)
    add, _, meet, _ = agent.kernels
    # The mock rendezvous only completes if the right caller can enter
    # the second RPC while the left caller is still in the first.
    first = agent.Independent([(meet, 0, (left, 0))], [(add, 1, (right, 7))], join=False)
    last = agent.Independent([(add, 0, (left, 5))], [(meet, 1, (right, 0)), (add, 1, (right, 2))])
    result = agent.pipeline_batch([first, last, agent.Publish(x)], call_limit_ms=500)
    assert _ints(x)[::32] == [5, 9]
    assert len(result.item_ns) == 3 and min(result.item_ns) > 0
    assert result.board_wall_ns >= sum(result.item_ns)


@pytest.mark.parametrize("agent", [([3, 4], "BATCH")], indirect=True)
@pytest.mark.parametrize("limit", [40, 41])
def test_bounded_independent_dispatch(agent, limit):
    x, y = agent.buffer(128), agent.buffer(128)
    add = agent.kernels[0]
    left, right = [(add, 0, (x, 1))], [(add, 1, (y, 1))]
    items = [left, agent.Independent(left, right, join=False), agent.Independent(left, right)]
    agent.pipeline_batch(items, call_limit_ms=limit)
    agent.close()
    trace = agent._proc.stderr.read().decode()
    for process in (0, 1):
        assert trace.count(f"resident list {process}\n") == (2 if limit == 40 else 0)


@pytest.mark.parametrize("agent", [([4, 3], "BATCH")], indirect=True)
def test_batch_continuation_renews_each_deadline(agent):
    x, y = agent.buffer(128), agent.buffer(128)
    add = agent.kernels[0]
    # A negative add delays the mock by 50 ms per RPC.
    slow = [(add, 0, (x, -1))]
    fast = [(add, 1, (y, 3))]
    items = [agent.Independent(slow, fast, join=i == 3) for i in range(4)]
    result = agent.pipeline_batch(items, call_limit_ms=160)
    assert result.board_wall_ns > 160_000_000 and max(result.item_ns) < 160_000_000
    assert _ints(x)[0] == 4 and _ints(y)[0] == 12


@pytest.mark.parametrize("agent", [([3, 4], "BATCH")], indirect=True)
@pytest.mark.parametrize("failure", ["late", "kernel", "transport"])
def test_batch_continuation_drains_on_error(agent, failure):
    x, y = agent.buffer(128), agent.buffer(128)
    add, fail = agent.kernels[:2]
    first = agent.Independent([(add, 0, (x, 1))], [(add, 1, (y, 2))], join=False)
    bad = (add, 0, (x, -3)) if failure == "late" else (fail, 0, (x, 14 if failure == "transport" else 0x1003))
    mid = agent.Independent([bad], [(add, 1, (y, 5))], join=False)
    last = agent.Independent([(add, 0, (x, 99))], [(add, 1, (y, 6))])
    with pytest.raises(TimeoutError if failure == "late" else RuntimeError, match="batch item 1"):
        agent.pipeline_batch([first, mid, last, [(add, 0, (x, 101))]], call_limit_ms=20 if failure == "late" else 500)
    if failure == "kernel":
        agent.pipeline_batch([[(add, 0, (x, 7))]], call_limit_ms=500)
        assert _ints(x)[0] == 8
    else:
        assert agent._closed
        trace = agent._proc.stderr.read().decode()
        assert "batch 0 -1 0 99\n" not in trace and "batch 0 -1 0 101\n" not in trace


@pytest.mark.parametrize("agent", [([4, 3], "BATCH")], indirect=True)
@pytest.mark.parametrize("failing", [0, 1])
def test_batch_kernel_error_drains_peer_before_reuse(agent, failing):
    x = agent.buffer(128)
    add, fail = agent.kernels[:2]
    work = (add, 1 - failing, (x, -17))
    lists = [[(fail, failing, (x, 0x1003))], [work]]
    with pytest.raises(RuntimeError, match="batch item 1 failed"):
        agent.pipeline_batch([[work], agent.Independent(*lists[:: 1 if failing == 0 else -1]), [work]], call_limit_ms=500)
    assert _ints(x)[0] == 34
    agent.pipeline_batch([[(add, 1 - failing, (x, 1))]], call_limit_ms=500)
    assert _ints(x)[0] == 35


@pytest.mark.parametrize("agent", [([3, 4], "BATCH")], indirect=True)
@pytest.mark.parametrize("failure", ["transport", "late", "single"])
def test_batch_unsafe_failure_retires_after_join(agent, failure):
    x = agent.buffer(128)
    add, fail = agent.kernels[:2]
    slow = (add, 1, (x, -1))
    if failure == "transport":
        step = agent.Independent([(fail, 0, (x, 14))], [slow])
    elif failure == "late":
        step = agent.Independent([(add, 0, (x, 0))], [slow])
    else:
        step = [slow]
    limit = 500 if failure == "transport" else 10
    with pytest.raises(RuntimeError if failure == "transport" else TimeoutError, match="batch item 0"):
        agent.pipeline_batch([step, [(add, 1, (x, 99))]], call_limit_ms=limit)
    assert agent._closed and not x._allocation.alive
    trace = agent._proc.stderr.read().decode()
    assert "drained 1" in trace and " 99\n" not in trace


@pytest.mark.parametrize("agent", [([3, 4], 1)], indirect=True)
def test_batch_partial_launch_starts_neither_side(agent):
    x = agent.buffer(128)
    step = agent.Independent(*[[(agent.kernels[0], p, (x, 0))] for p in range(2)])
    with pytest.raises(RuntimeError, match="batch item 0 failed"):
        agent.pipeline_batch([step], call_limit_ms=500)
    stats = agent.buffer(128)
    agent.kernels[3](stats)
    assert _ints(stats)[3] == 0
    agent.pipeline_batch([step], call_limit_ms=500)
    agent.kernels[3](stats)
    assert _ints(stats)[3:6] == [2, 2, 0]


@pytest.mark.parametrize("agent", [[3, 4, 3]], indirect=True)
def test_batch_validates_all_items_before_launch(agent):
    x = agent.buffer(128)
    a, b, c = [(agent.kernels[0], p, [x, 1]) for p in range(3)]
    for bad in (
        [],
        agent.Independent([], [b]),
        agent.Independent([a, b], [b]),
        agent.Independent([a], [c]),
        agent.Independent([[a, b]], [b]),
        [agent.Stage(a, when=agent.Word(x, 0))],
        [agent.Stage(a, ring_depth=2), b],
        agent.Publish(agent.buffer(128, streamed=True)),
        agent.Publish(x.at(128, 0)),
        [(agent.kernels[0], 1, [agent.buffer(128, processes=[0]), 1])],
    ):
        with pytest.raises(ValueError):
            agent.pipeline_batch([[a], bad], call_limit_ms=20)
    pending = agent.Independent([a], [b], join=False)
    for tail in ([], [agent.Publish(x)], [[a]], [agent.Independent([c], [b])], [agent.Independent([b], [a])]):
        with pytest.raises(ValueError, match="join"):
            agent.pipeline_batch([pending, *tail], call_limit_ms=20)
    for limit in (0, -1, True, 3.5, 2**31):
        with pytest.raises(ValueError, match="call_limit_ms"):
            agent.pipeline_batch([[a]], call_limit_ms=limit)
    with pytest.raises(ValueError, match="control"):
        agent.pipeline_batch([[[a, b]]], control=x, call_limit_ms=20)
    x.free()
    with pytest.raises(ValueError, match="live"):
        agent.pipeline_batch([agent.Publish(x)], call_limit_ms=20)
    stats = agent.buffer(128)
    agent.kernels[3](stats)
    assert _ints(stats)[3] == 0


@pytest.mark.parametrize("agent", [([3, 4, 3], "BATCH")], indirect=True)
@pytest.mark.parametrize("damage", ["domain", "extra", "short", "offset", "depth", "dynamic", "missing", "swapped"])
def test_batch_native_validation_precedes_first_call(agent, damage):
    x = agent.buffer(128)
    a, b = [(agent.kernels[0], p, [x, 1]) for p in range(2)]
    data = agent._batch_item([a])[0] + agent._batch_item(agent.Independent([a], [b]))[0]
    if damage == "extra":
        data += bytes(1)
    elif damage == "short":
        data.pop()
    elif damage == "missing":
        struct.pack_into("<I", data, len(data) - 28 * 4, session._BATCH_CONTINUE)
    elif damage == "swapped":
        data = agent._batch_item(agent.Independent([b], [a], join=False))[0] + agent._batch_item(agent.Independent([a], [b]))[0]
    else:
        # Last item has a 6-word header and two 11-word schedules.
        pos, value = {"domain": (-11, 2), "offset": (-4, 128), "depth": (-26, 2), "dynamic": (-23, 32)}[damage]
        struct.pack_into("<I", data, len(data) + 4 * pos, value)
    agent._sock.sendall(struct.pack("<BIII", session._OP_BATCH, 2, len(data), 500) + data)
    assert agent._sock.recv(1) == b""
    agent._broken = True
    agent.close()
    assert "batch " not in agent._proc.stderr.read().decode()


@pytest.mark.parametrize("bad", [(0, 1, 1, 1), (0, 0, 1, 2), (1, 2, 1, 1), (0, 0, 1, -1), (0, 0, 50000000, 50000000)])
def test_batch_inconsistent_timings_close_session(agent, bad, monkeypatch):
    x = agent.buffer(128)
    monkeypatch.setattr(agent, "_recv", lambda n: struct.pack("<4q", *bad))
    with pytest.raises(RuntimeError, match="batch reply"):
        agent.pipeline_batch([[(agent.kernels[0], 0, (x, 1))]], call_limit_ms=40)
    assert agent._closed


@pytest.mark.parametrize("agent", [[3, 4]], indirect=True)
@pytest.mark.parametrize("failed_sync", [1, 4])
def test_batch_publication_failure_retires_session(agent, failed_sync):
    x = agent.buffer(128)
    agent.kernels[2](x, failed_sync)
    with pytest.raises(RuntimeError, match="batch item 0 RPC or cache sync failed"):
        agent.pipeline_batch([agent.Publish(x)], call_limit_ms=500)
    assert agent._closed and not x._allocation.alive
