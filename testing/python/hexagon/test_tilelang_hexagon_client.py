"""The C client that runs a package on the device, on the host over the fake
DSP of test_tilelang_hexagon_sequence.py, and its command-line tool there and
on devices.

Device tests need TL_HEXAGON_DEVICE_TEST=1 and TL_HEXAGON_CLIENT_CASE, one of
``DEVICE_CASES`` or ``latency``, one case per process.
"""

import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import uuid
from types import SimpleNamespace

import pytest

from tilelang.env import env as tilelang_env
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime import build, client, device, env, package, session
from tilelang.hexagon.runtime.config import device_serial, remote_dir
from tilelang.hexagon.runtime.client import Executable
from tilelang.hexagon.runtime.package import FileSpec, OfflineSession, Param
from tilelang.hexagon.runtime.session import Copy, Run, Session
from session_test_utils import ARCH, streamed_kernels
from test_tilelang_hexagon_package import _live_session
from test_tilelang_hexagon_package import no_device as no_device
from test_tilelang_hexagon_sequence import _params as agent_params
from test_tilelang_hexagon_sequence import native_agent as native_agent

HERE = Path(__file__).parent
LOWERED = [(f"kernel_{i}", "", agent_params()[:1] if i == 3 else agent_params(), []) for i in range(4)]
SANITIZERS = {
    "": [],
    "address": ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer"],
    "thread": ["-fsanitize=thread"],
}


# ---- a package for the fake DSP ------------------------------------------------
def _setup(s, bundle):
    everywhere = list(range(s.processes))
    gone, a, b = s.buffer(128, everywhere, streamed=True), s.buffer(256, everywhere), s.buffer(256, everywhere)
    gone.free()
    c = s.buffer(256, everywhere, streamed=True)
    a.write(b"\1\0\0\0" * 8)
    b.at(128).load(str(bundle), 100)
    c.write(b"\3" * 64)
    s.kernels[0](a, 3)
    s.run_sequence([Run(s.kernels[0], (a, 2)), Copy(a, b, 64)])
    return a, b, c


def _programs(s, a, b, c, v):
    k, failing, _, stats = s.kernels
    last = s.processes - 1
    return {
        "run": lambda: k(b, v("x")),
        "stats": lambda: stats(b),  # with the scalar the last ungrouped pipeline got
        "sequence": lambda: s.run_sequence([Run(k, (b, v("x"))), Copy(b, a, 100, 0, 128)]),
        # The fake kernel fails an ungrouped pipeline that runs any step.
        "static": lambda: s.pipeline([(k, 0, [a, v("x")])], v("steps")),
        "dynamic": lambda: s.pipeline([(k, last, [c, v("x")])], v("steps"), dynamic=True),
        "hold": lambda: s.pipeline([(k, last, [a, v("x")])], v("steps"), dynamic=True),
        "fail": lambda: failing(b, v("x")),
        "sequence_fail": lambda: s.run_sequence([Copy(b, a, 100), Run(failing, (b, v("x")))]),
        "fatal": lambda: s.pipeline([(failing, 0, [a, v("x")])], v("steps"), dynamic=True),
    }


PIPELINES = ("static", "dynamic", "hold", "fatal")


@pytest.fixture(scope="module", params=[(3,), (3, 4)], ids=["one-domain", "two-domains"])
def host(request, native_agent, tmp_path_factory):
    """An exported package, and how to compile programs for it and the fake DSP."""
    domains = request.param
    root = tmp_path_factory.mktemp("client")
    bundle = root / "bundle"
    bundle.write_bytes(bytes(range(200)))
    skel = root / "libseq_skel.so"
    skel.write_bytes(b"skel")
    sdk = SimpleNamespace(dsp_arch="v79")
    sdk.validate = lambda: sdk
    with pytest.MonkeyPatch.context() as patch:
        # Two domains exist on Linux only.
        patch.setenv("TILELANG_HEXAGON_HLOS", "linux" if len(domains) > 1 else "android")
        patch.setattr(build, "build_cmake_fastrpc", lambda *a, **k: build.FastRPCArtifacts(dsp_skel=str(skel)))
        s = OfflineSession.of_lowered(
            LOWERED,
            sdk=sdk,
            dsp_arch="v79",
            processes=len(domains),
            domains=list(domains),
            rpc_pm_qos=len(domains) == 2,
            files={"weights": FileSpec(str(bundle), 200)},
            worker_capacity=1,
        )
        buffers = _setup(s, bundle)
        for name, call in _programs(s, *buffers, Param).items():
            s.program(name, call, **({"max_steps": 8} if name in PIPELINES else {}))
        if len(domains) == 2:
            k = s.kernels[0]
            s.program("resident", lambda: s.pipeline([(k, 0, [buffers[0], 3]), (k, 1, [buffers[1], 4])], 1))
        a, b, _ = buffers
        s.pipeline_batch([s.Publish(a)], call_limit_ms=500)
        left = [(s.kernels[0], 0, (a, 5))]
        right = [(s.kernels[0], 1, (b, 7))]
        first = s.Independent(left, right) if len(domains) == 2 else left
        s.program("batch", lambda: s.pipeline_batch([first, s.Publish(a), [(s.kernels[0], len(domains) - 1, (a, 9))]], call_limit_ms=500))
        s.program("late", lambda: s.pipeline_batch([[(s.kernels[0], 0, (a, -3))]], call_limit_ms=10))
        for name, buffer in zip("abc", buffers):
            s.view(name, buffer)
        s.write_package(root / "package", user={"model": "test"})
        hlos = package.hlos()
    (root / client.WIRE_HEADER).write_text(client.gen_wire_header(s._iface, hlos, "v79"))

    def compiled(name, sources, sanitizer="", agent=True):
        """A program of the client, `sources` and the embedded agent."""
        executable = root / f"{name}-{sanitizer}"
        if executable.exists():
            return executable
        flags = ["-O1", "-g", "-pthread", *SANITIZERS[sanitizer]]
        objects = []
        if agent:
            objects.append(str(root / f"agent-{sanitizer}.o"))
            command = ["cc", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-DTL_AGENT_EMBEDDED", *flags, "-I", str(native_agent.parent)]
            subprocess.run([*command, "-c", str(HERE / "session_sequence_host.c"), "-o", objects[0]], check=True, timeout=120)
        templates = Path(client.template_dir())
        result = subprocess.run(
            ["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", *flags, "-I", str(root), "-I", str(templates)]
            + [str(templates / "session_client.c"), str(templates / "json.c"), *map(str, sources), *objects, "-lm", "-o", str(executable)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        return executable

    return SimpleNamespace(root=root, package=root / "package", bundle=bundle, domains=domains, compiled=compiled)


def _tool(host, sanitizer=""):
    return host.compiled("tl_package", [Path(client.template_dir()) / client.TOOL_SOURCE], sanitizer)


def _run(*args, status=0, timeout=60, **variables):
    result = subprocess.run([*map(str, args)], capture_output=True, text=True, timeout=timeout, env=dict(os.environ, **variables))
    assert result.returncode == status, (result.returncode, result.stdout[-2000:], result.stderr[-4000:])
    assert "Sanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr[-4000:]
    return result


def _copy(host, tmp_path):
    """The package's copy, its manifest, and a function that stores a changed one."""
    path = tmp_path / "copy"
    shutil.copytree(host.package, path)
    manifest = json.loads((path / package.MANIFEST).read_text())
    return path, manifest, lambda: (path / package.MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False))


# ---- on the host ----------------------------------------------------------------
def test_the_tool_and_a_live_session_agree(host, native_agent, tmp_path):
    """Every kind of program gives the same results, events and buffers."""
    data = tmp_path / "data"
    data.write_bytes(bytes(range(77, 109)))
    calls = [("stats", 5, None), ("run", 5, None), ("sequence", -7, None), ("static", 9, 0), ("stats", 5, None), ("dynamic", 3, 3)]
    calls += [("dynamic", 300, 2), ("dynamic", 0, 0), ("hold", -1, 3), ("run", 1 << 30, None), ("sequence", 2, None)]
    arguments = [host.package, "--write", f"a={data}@128", "--events"]
    for i, (name, x, steps) in enumerate(calls):
        params = ([] if name == "stats" else [f"x={x}"]) + ([] if steps is None else [f"steps={steps}"])
        arguments += ["--cancel", "0"] if name == "hold" else []
        arguments += ["--run", name, *params]
        arguments += [part for view in "abc" for part in ("--read", f"{view}={tmp_path / f'{i}{view}'}")]
        if name == "hold":
            arguments += ["--cancel", "100"]
    result = _run(_tool(host), *arguments)
    lines = result.stdout.splitlines()

    args = [str(native_agent), "0", str(len(host.domains)), *([",".join(map(str, host.domains))] if len(host.domains) > 1 else [])]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    connection = None
    try:
        port = int(re.fullmatch(rb"AGENT_READY port=(\d+)\n", proc.stdout.readline())[1])
        connection = socket.create_connection(("127.0.0.1", port), timeout=10)
        live = _live_session(host.domains)
        live._sock = connection
        live.kernels = [session.SessionKernel(live, i, name, params, []) for i, (name, _, params, _) in enumerate(LOWERED)]
        buffers = _setup(live, host.bundle)
        buffers[0].at(128).write(data.read_bytes())
        expected = []
        for i, (name, x, steps) in enumerate(calls):
            if name in ("dynamic", "hold"):
                k, last = live.kernels[0], live.processes - 1
                seen = []
                got = live.pipeline(
                    [(k, last, [buffers[2 if name == "dynamic" else 0], x])],
                    steps,
                    on_event=lambda e, seen=seen, name=name: seen.append(e) or name == "hold",
                )
                expected += [f"event process={e.process} step={e.step} stage={e.stage} tag={e.tag} value={e.value}" for e in seen]
                assert len(seen) == (2 if name == "hold" else x)
                result = (got.steps, int(got.stopped), int(got.cancelled), 0)
            else:
                _programs(live, *buffers, {"x": x, "steps": steps}.__getitem__)[name]()
                result = (steps or 0, 0, 0, 2 if name == "sequence" else 0)
            expected.append("run {}: steps={} stopped={} cancelled={} operations={}".format(name, *result))
            assert [(tmp_path / f"{i}{view}").read_bytes() for view in "abc"] == [buffer.read() for buffer in buffers], name
        assert lines == expected
        live.close()
    finally:
        if connection:
            connection.close()
        proc.stdin.close()
        proc.wait(timeout=10)
        proc.stdout.close()
        proc.stderr.close()


@pytest.mark.parametrize("sanitizer", SANITIZERS)
@pytest.mark.parametrize("case", ["cancels", "opens", "uses"])
def test_calls_cancels_and_opens(host, case, sanitizer):
    if sanitizer == "thread" and not shutil.which("setarch"):
        pytest.skip("ThreadSanitizer needs setarch -R")
    program = host.compiled("client_test", [HERE / "session_client_host.c"], sanitizer)
    # ThreadSanitizer does not know the mappings of a kernel with more address bits to randomize.
    prefix = ["setarch", "-R"] if sanitizer == "thread" else []
    result = _run(*prefix, program, case, host.package, TEST_FAIL_AT=str(len(host.domains) - 1))
    assert result.stdout.endswith("ok\n")


def test_pipeline_batch(host, tmp_path):
    tool = _tool(host)
    out = tmp_path / "a"
    log = _run(tool, host.package, "--run", "batch", "--read", f"a={out}", TL_TEST_BATCH="1")
    assert "items=3 batch_ns=" in log.stdout
    assert struct.unpack_from("<i", out.read_bytes())[0] == 15
    late = _run(tool, host.package, "--run", "late", TL_TEST_BATCH="1", status=1)
    assert "batch item 0 failed: timed out" in late.stderr

    path, manifest, write = _copy(host, tmp_path)
    manifest["programs"][-1]["call_limit_ms"] = 1
    write()
    assert "fixed batch request" in _run(tool, path, status=1).stderr


def test_batch_rejects_bad_replies(host, tmp_path):
    path, steps, calls = _scripted(host, tmp_path)
    for bad in [(0, 1, 9, 8), (0, 0, 1, 8), (0, 0, 1, -1), (0, 0, 600000000, 500000000)]:
        steps[-1] = struct.pack("<4q", *bad)
        (path / "replies").write_bytes(b"".join(steps + calls))
        assert "invalid batch" in _run(_fuzzer(host), path, "once", status=1).stderr


def test_failed_join_keeps_the_process_alive(host):
    if len(host.domains) == 2:
        program = host.compiled("client_test", [HERE / "session_client_host.c"])
        _run(program, "failed_join", host.package, TL_TEST_FAIL_JOIN="1")


def test_embedded_pm_qos(host, tmp_path):
    path, manifest, write = _copy(host, tmp_path)
    enabled = len(host.domains) == 2
    assert manifest["target"]["rpc_pm_qos"] is enabled

    def votes(status=0, **env):
        log = _run(_tool(host), path, "--run", "stats", status=status, TL_TEST_TRACE="1", **env).stderr
        return [line for line in log.splitlines() if line.startswith("vote ")]

    assert votes() == (["vote 0 1", "vote 1 1", "vote 0 0", "vote 1 0"] if enabled else [])
    if enabled:
        assert votes(1, TL_TEST_FAIL_VOTE="1") == ["vote 0 1", "vote 1 1", "vote 0 0"]
    del manifest["target"]["rpc_pm_qos"]
    write()
    assert votes() == []


def test_the_tool_reports_errors(host, tmp_path):
    tool = _tool(host)
    assert "usage" in _run(tool, status=2).stderr
    for arguments, status, text in [
        (["--run"], 2, "unknown operation: --run"),
        (["--jump"], 2, "unknown operation"),
        (["--run", "run"], 1, "needs parameter 'x'"),
        (["--run", "run", "x"], 2, "NAME=VALUE"),
        (["--run", "run", "x=1.5"], 1, "must be an integer"),
        (["--run", "fail", "x=0x1004"], 1, "program fail failed"),
        (["--run", "fatal", "x=1", "steps=2"], 1, "Close the session"),
        (["--read", "z=/dev/null"], 2, "no view"),
        (["--read", "a=/nonexistent/x"], 1, "/nonexistent/x"),
        (["--write", "a=/nonexistent/x"], 1, "/nonexistent/x"),
        (["--write", f"a={host.bundle}@100"], 1, "200 bytes at 100"),
        (["--file", "other=/dev/null"], 1, "no file named 'other'"),
        (["--file", "weights"], 2, "NAME=PATH"),
        (["--repeat", "0"], 2, "expected a count"),
    ]:
        assert text in _run(tool, host.package, *arguments, status=status).stderr
    elsewhere = tmp_path / "weights@1"
    elsewhere.write_bytes(host.bundle.read_bytes())
    path, manifest, store = _copy(host, tmp_path)
    manifest["files"][0]["path"] = "/nonexistent/weights"
    store()
    assert "another path for 'weights'" in _run(tool, path, status=1).stderr
    _run(tool, path, "--file", f"weights={elsewhere}", "--reopen", "--run", "run", "x=1")
    timed = _run(tool, host.package, "--ping", "20", "--repeat", "30", "--time", "--run", "dynamic", "x=9", "steps=3").stdout
    assert re.search(r"^empty requests us: n=20 median=.* p99=.* max=", timed, re.M)
    assert re.search(r"^calls us: n=30 ", timed, re.M) and re.search(r"^event intervals us: n=240 ", timed, re.M)


def _change(manifest, path, value):
    *parents, last = path
    for key in parents:
        manifest = manifest[key]
    if value is KeyError:
        del manifest[last]
    else:
        manifest[last] = value


# (path, value, text of the error). The setup of _setup: alloc, alloc, alloc,
# free, alloc, load, load, load, run, sequence.
MANIFEST_ERRORS = [
    (["format"], 2, "not a package of format"),
    (["format"], KeyError, "not a package of format"),
    (["iface"], "tl_session_other", "was built for"),
    (["target", "arch"], "v73", "was built for"),
    (["target", "hlos"], "qnx", "was built for"),
    (["target", "domains"], [], "target.domains"),
    (["target", "domains"], [3] * 9, "target.domains"),
    (["target", "workers"], [1, 1, 1], "target.workers"),
    (["target", "workers", 0], 64, "needs 64 DSP workers on process 0, this device has 1"),
    (["target", "recycle_iova"], 1, "recycle_iova"),
    (["target", "rpc_pm_qos"], 1, "rpc_pm_qos"),
    (["skel"], "../skel", "does not name"),
    (["skel"], "missing.so", "missing.so"),
    (["data"], [], "does not name"),
    (["data", 0, "size"], 7, "setup.bin has"),
    (["data", 1, "size"], 7, "requests.bin has"),
    (["files", 0, "size"], 201, "bundle has 200 bytes, not 201"),
    (["files", 0, "path"], "/nonexistent", "/nonexistent"),
    (["files", 0, "name"], "setup.bin", "taken"),
    (["files"], [], "not in 'files'"),
    (["setup"], {}, "'setup' is not an array"),
    (["setup", 0], 5, "setup[0]"),
    (["setup", 0, "op"], "jump", "unknown operation"),
    (["setup", 0, "op"], "free", "setup[0]"),
    (["setup", 0, "id"], 1, "setup[1] reuses a buffer id"),
    (["setup", 0, "id"], 256, "'id' from 0 to 255"),
    (["setup", 0, "size"], 127, "differs from its request"),
    (["setup", 0, "generation"], 2, "out of order"),
    (["setup", 0, "processes"], [8], "outside the target's"),
    (["setup", 0, "request", "offset"], 1 << 40, "setup[0] needs an integer 'offset'"),
    (["setup", 0, "request", "size"], 12, "differs from its request"),
    (["setup", 0, "request"], KeyError, "'offset'"),
    (["setup", 1, "id"], 0, "out of order"),
    (["setup", 3, "id"], 5, "not allocated"),
    (["setup", 5, "id"], 200, "outside an allocated buffer"),
    (["setup", 5, "size"], 1 << 20, "outside an allocated buffer"),
    (["setup", 5, "offset"], 250, "outside an allocated buffer"),
    (["setup", 5, "file"], "other", "not in 'files'"),
    (["setup", 5, "expect"], 1, "other bytes than its file"),
    (["setup", 8, "op"], "sequence", "setup[8]"),
    (["setup", 9, "op"], "run", "incomplete kernel call"),
    (["setup", 9, "operations"], 3, "counts other operations"),
    (["programs", 1, "name"], "run", "name of another program"),
    (["programs", 0, "reply"], "none", "unknown reply"),
    (["programs", 0, "reply"], "dynamic", "programs[0]"),
    (["programs", 0, "retire"], [256], "retire"),
    (["programs", 0, "params", 0, "type"], "int64", "unknown type"),
    (["programs", 0, "params", 0, "min"], 1 << 40, "'min'"),
    (["programs", 0, "params", 0, "name"], "z", "unknown parameter"),
    (["programs", 0, "patches", 0, "offset"], 5, "outside its request's arguments"),
    (["programs", 0, "patches", 0, "offset"], 1 << 30, "outside its request's arguments"),
    (["programs", 0, "patches", 0, "type"], "float32", "unknown parameter"),
    (["programs", 4, "reply"], "status", "programs[4]"),
    (["programs", 4, "stages"], 2, "programs[4]"),
    (["programs", 4, "steps_param"], "x", "as its steps"),
    (["programs", 4, "processes", 0, "stages"], [3], "programs[4]"),
    (["programs", 4, "processes", 0, "process"], 8, "'process'"),
    (["views", 1, "name"], "a", "name of another view"),
    (["views", 0, "dma_only"], True, "view dma_only differs"),
    (["views", 0, "size"], 257, "outside an allocated buffer"),
    (["views", 0, "buffer"], 77, "outside an allocated buffer"),
]


@pytest.mark.parametrize("sanitizer", ["address"])
def test_damaged_packages_are_refused_before_the_dsp_opens(host, tmp_path, sanitizer):
    tool = _tool(host, sanitizer)
    path, original, _ = _copy(host, tmp_path)
    text = json.dumps(original)

    def refused(problem):
        error = _run(tool, path, status=1, TL_TEST_TRACE="1").stderr
        assert problem in error, (problem, error)
        # Only the worker counts are the device's to answer.
        assert ("open " in error) == ("DSP workers" in problem), error

    for where, value, problem in MANIFEST_ERRORS:
        if where[1:2] == ["workers"] and value == [1, 1, 1]:
            value = value[: 3 - len(host.domains) + 1] if len(host.domains) == 1 else value
        changed = json.loads(text)
        _change(changed, where, value)
        (path / package.MANIFEST).write_text(json.dumps(changed))
        refused(problem)
    for damaged in [
        "",
        "{",
        text[:-1],
        text[: len(text) // 2],
        text + "x",
        "[]",
        "null",
        "[" * 100000,
        text.replace('"format"', '"iface"', 1),
    ]:
        (path / package.MANIFEST).write_text(damaged)
        refused("manifest.json" if damaged not in ("[]",) else "not a package")
    (path / package.MANIFEST).write_text(text)
    for name in (package.SETUP, package.REQUESTS):
        content = (path / name).read_bytes()
        (path / name).write_bytes(content[:-1])
        refused(f"{name} has {len(content) - 1} bytes, not {len(content)}")
        (path / name).unlink()
        refused(name)
        (path / name).write_bytes(content)
    _run(tool, path)


# ---- scripted replies -------------------------------------------------------------
def _replies(manifest, wire):
    """What the agent answers to the setup, as (step, reply) pairs, and then to
    session_client_fuzz.c's calls."""

    def sequence(record):
        operations, at = [], 9
        request = wire[record["request"]["offset"] :][: record["request"]["size"]]
        for i in range(record["operations"]):
            kind, kernel, count = struct.unpack_from("<III", request, at)
            operations += [struct.pack("<IIq", i, kernel, 7)] if kind == 0 else []
            at += 12 + 24 * count if kind == 0 else 52
        return struct.pack("<IIIIIq", record["operations"], 0xFFFFFFFF, 0, 0, record["runs"], 99) + b"".join(operations)

    steps = [struct.pack("<i", workers) for workers in manifest["target"]["workers"]]
    for record in manifest["setup"]:
        if record["op"] == "alloc":
            steps.append(struct.pack("<i", record["id"]))
        elif record["op"] == "load":
            steps.append(struct.pack("<q", record["expect"]))
        elif record["op"] == "batch":
            steps.append(struct.pack("<4q", 0, 0, 9, 8))
        elif record["op"] == "sequence":
            steps.append(sequence(record))
        else:
            steps.append(b"\0" if record["op"] == "run" or record["streamed"] else b"")
    process = len(manifest["target"]["workers"]) - 1
    events = b"".join(struct.pack("<IIii", step, 0, -4, value) for step, value in [(0, 0), (0, 5), (2, 1)])
    program = next(p for p in manifest["programs"] if p["name"] == "sequence")
    calls = [b"\0", sequence(program), b"\0"]
    calls += [
        struct.pack("<BBH", 1, process, 3) + events,
        struct.pack("<BBH", 1, process, 1) + events[:16],
        struct.pack("<BBIB", 0, 0, 3, 0),
    ]
    return steps, calls


def _scripted(host, tmp_path):
    path, manifest, _ = _copy(host, tmp_path)
    steps, calls = _replies(manifest, (path / package.REQUESTS).read_bytes())
    return path, steps, calls


def test_a_driver_that_hangs_does_not_hang_the_close(host, tmp_path):
    """The thread is left to itself, and cleans up when it ends after all."""
    path, steps, calls = _scripted(host, tmp_path)
    (path / "replies").write_bytes(b"".join(steps + calls))
    _run(_fuzzer(host), path, "once", status=3, TEST_AGENT_HANGS="1")


def _fuzzer(host):
    return host.compiled("client_fuzz", [HERE / "session_client_fuzz.c"], "address", agent=False)


def test_a_replay_that_differs_names_the_step_and_both_values(host, tmp_path):
    fuzzer = _fuzzer(host)
    path, steps, calls = _scripted(host, tmp_path)
    (path / "replies").write_bytes(b"".join(steps + calls))
    _run(fuzzer, path, "once")
    first = len(host.domains)
    for step, reply, text in [
        (0, struct.pack("<i", 5), "setup[0], alloc of buffer 0, failed: expected id 0, the agent gave 5"),
        (3, b"\xff", "setup[3], free of buffer 0, failed: expected status 0, got the FastRPC call failed"),
        (
            4,
            struct.pack("<i", -1),
            "setup[4], alloc of buffer 0, failed: expected id 0, the agent could not allocate and map the memory (-1)",
        ),
        (5, struct.pack("<q", 3), "failed: expected 32 bytes, the agent read 3 from"),
        (6, struct.pack("<q", -1), "setup[6], load of 'weights' into buffer 2, failed: expected 100 bytes, the agent could not read"),
        (8, b"\xff", "setup[8], run of kernel 'kernel_0', failed: expected status 0, got the FastRPC call failed"),
        (8, b"\x04", "setup[8], run of kernel 'kernel_0', failed: expected status 0, got"),
        (
            9,
            struct.pack("<IIIIIq", 0, 0, 2, 0x1004, 1, 5) + struct.pack("<IIq", 0, 0, 1),
            "setup[9], sequence, failed in a kernel at operation 0",
        ),
        (9, struct.pack("<IIIIIq", 7, 0, 2, 0x1004, 1, 5), "invalid sequence reply"),
    ]:
        changed = list(steps)
        changed[first + step] = reply
        (path / "replies").write_bytes(b"".join(changed + calls))
        assert text in _run(fuzzer, path, "once", status=1).stderr


def test_wrong_replies_break_the_session(host, tmp_path):
    fuzzer = _fuzzer(host)
    path, steps, calls = _scripted(host, tmp_path)
    process = len(host.domains) - 1
    event = struct.pack("<IIii", 0, 0, 1, 2)
    for reply, text in [
        (b"\2", "invalid event frame"),
        (struct.pack("<BBH", 1, 7, 1) + event, "invalid event frame"),
        (struct.pack("<BBH", 1, process, 0), "invalid event frame"),
        (struct.pack("<BBH", 1, process, 257), "invalid event frame"),
        (struct.pack("<BBH", 1, process, 1) + struct.pack("<IIii", 3, 0, 1, 2), "invalid event"),
        (struct.pack("<BBH", 1, process, 1) + struct.pack("<IIii", 0, 1, 1, 2), "invalid event"),
        (struct.pack("<BBIB", 0, 0, 2, 0), "invalid final reply"),
        (struct.pack("<BBIB", 0, 0, 4, 1), "invalid final reply"),
        (struct.pack("<BBIB", 0, 0, 0, 1), "invalid final reply"),
        (struct.pack("<BBIB", 0, 0, 3, 4), "invalid final reply"),
        (struct.pack("<BBIBB", 0, 0, 3, 0, 0), "invalid final reply"),
        (struct.pack("<BBIB", 0, session._TURN_TIMEOUT, 3, 0), "a pipeline turn timed out"),
    ]:
        (path / "replies").write_bytes(b"".join([*steps, *calls[:3], reply]))
        assert text in _run(fuzzer, path, "once", status=2).stderr


@pytest.mark.parametrize("name", [package.MANIFEST, package.REQUESTS, "replies"])
def test_random_damage_is_harmless(host, tmp_path, name):
    path, steps, calls = _scripted(host, tmp_path)
    (path / "replies").write_bytes(b"".join(steps + calls))
    result = _run(_fuzzer(host), path, name, int(os.environ.get("TL_CLIENT_MUTATIONS", 3000)), 20240601, timeout=600)
    used, refused = map(int, re.match(r"used (\d+) refused (\d+)", result.stdout).groups())
    # Mutations of values that nothing checks leave a usable package.
    assert used and refused, result.stdout


# ---- builds ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "options",
    [
        {"name": "../x"},
        {"name": ""},
        {"sources": "main.c"},
        {"sources": ["/nonexistent.c"]},
        {"include_dirs": ["/nonexistent"]},
    ],
)
def test_an_executable_is_checked(options):
    with pytest.raises(ValueError):
        Executable(**options)


def test_the_client_is_no_part_of_a_skel(no_device, monkeypatch, tmp_path):
    """Changes to it keep the cached DSP builds."""
    templates = tmp_path / "tl_templates" / "hexagon"
    shutil.copytree(Path(client.template_dir()), templates / "host")
    (templates / "ops.h").write_text("1")
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(sys.modules["tilelang.env"], "TILELANG_TEMPLATE_PATH", str(tmp_path))
    monkeypatch.setattr(tilelang_env, "is_cache_enabled", lambda: True)
    sdk = SimpleNamespace(sdk_root="s", ndk_root="n", cmake_root="c")
    source = templates / "host" / "session_client.c"

    def entries():
        return [build._cache_entry(str(project), "x", sdk, "v79", "android", sources) for sources in (None, [str(source)])]

    skel, program = entries()
    source.write_text("changed")
    assert entries()[0] == skel and entries()[1] != program
    program = entries()[1]
    (templates / "ops.h").write_text("2")
    assert entries()[0] != skel and entries()[1] == program


DRIVER = """#include <condition_variable>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <vector>
#include "driver.h"
#include "session_client.h"
int main(int argc, char** argv) {
  std::map<std::string, std::vector<int>> words;
  try {
    words[argv[0]].push_back(std::stoi(argv[1]) + ANSWER + std::random_device{}() % 2);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
  }
  std::thread([&] { std::ifstream f(argv[0]); int v; f >> v; words[""] = {v}; }).join();
  char error[256];
  tl_session* s = tl_session_open(argv[1], nullptr, error, sizeof(error));
  tl_param first = tl_param_integer("first", 1);
  tl_program_run(s, "advance", &first, 1, nullptr, nullptr, nullptr);
  return tl_session_close(s, error, sizeof(error)) + std::regex_match("a", std::regex("a+"));
}
"""


def test_executables_are_built_for_the_device(no_device, monkeypatch, tmp_path):
    """The tool and a C++ program, by the real toolchains, with ABI checks in the build."""
    if ARCH not in ("v73", "v79"):
        pytest.skip("requires a v73 or v79 build environment")
    try:
        env.HexagonSDK().validate()
    except env.HexagonEnvError as exc:
        pytest.skip(str(exc))
    s = OfflineSession.of_lowered(streamed_kernels()[:2], dsp_arch=ARCH)
    w, state = s.buffer(128, streamed=True), s.buffer(128)
    s.program("advance", lambda: s.pipeline([(s.kernels[0], 0, [w, state, s.STEP + Param("first")])], 2))
    built = []
    run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda argv, *a, **k: built.append(argv) or run(argv, *a, **k))

    def write(executable):
        built.clear()
        s.write_package(tmp_path / "out", overwrite=True, executable=executable)
        manifest = json.loads((tmp_path / "out" / package.MANIFEST).read_text())
        path = tmp_path / "out" / manifest["executable"]
        assert os.access(path, os.X_OK) and path.read_bytes()[18:20] == b"\xb7\0"
        package.load_package(tmp_path / "out")
        return path.name, sum(str(argv[0]).endswith(("gcc", "g++", "build_cmake")) for argv in built)

    (tmp_path / "include").mkdir()
    header, source = tmp_path / "include" / "driver.h", tmp_path / "driver.cc"
    header.write_text("#define ANSWER 42\n")
    source.write_text(DRIVER)
    driver = Executable("driver", [source], [tmp_path / "include"])
    if not tilelang_env.is_cache_enabled():
        pytest.skip("requires the build cache")
    assert write(True)[0] == "tl_package"
    assert write(True) == ("tl_package", 0)  # cached
    name, compiled = write(driver)
    assert name == "driver" and compiled
    assert write(driver) == ("driver", 0)
    header.write_text("#define ANSWER 43\n")
    assert write(driver)[1]
    source.write_text(DRIVER + "// changed\n")
    assert write(driver)[1]
    assert write(True) == ("tl_package", 0)
    with pytest.raises(ValueError, match="another file"):
        s.write_package(tmp_path / "out", overwrite=True, executable=Executable("setup.bin"))
    source.write_text("#error no\n")
    with pytest.raises(RuntimeError):
        s.write_package(tmp_path / "other", executable=driver)
    assert not (tmp_path / "other").exists()


# ---- on devices -----------------------------------------------------------------------
DELAY = """
static inline int32_t client_delay(int32_t ms) {
  uint64_t start = HAP_perf_get_qtimer_count();
  while (HAP_perf_get_qtimer_count() - start < 19200ULL * ms)
    asm volatile("pause(#64)");
  return 0;
}
"""


@T.prim_func
def work(output: T.Tensor((128,), "int32"), step: T.int32, tag: T.int32, stop: T.int32, delay: T.int32):
    """Emits (tag, step), waits `delay` ms, and stops the pipeline at step `stop`."""
    with T.Kernel(1):
        T.import_source(DELAY)
        T.evaluate(T.call_extern("int32", "tl_sched_emit", tag, step))
        T.evaluate(T.call_extern("int32", "client_delay", delay))
        output[step] = output[step] + 3 * step + tag
        if step == stop:
            T.evaluate(T.call_extern("int32", "tl_sched_stop"))


WEIGHTS = struct.pack("<3072i", *(i * 7 % 1000 for i in range(3072)))
BOARD = ARCH == "v73"
PAIR = (3, 4) if BOARD else (3, 3)
# Per case: the processes' domains, and the runs as (program, parameters).
DEVICE_CASES = {
    "programs": (
        (3,),
        [
            ("kernel", {"x": 2}),
            ("sequence", {"x": 3}),
            ("static", {"x": 1, "steps": 5}),
            ("streamed", {"x": 0, "steps": 100}),
            ("streamed", {"x": 7, "steps": 0}),
            ("events", {"x": 4, "stop": -1, "steps": 90}),
            ("events", {"x": -9, "stop": 6, "steps": 20}),
        ],
    ),
    "strict": (PAIR, [("strict", {"x": 5, "stop": -1, "steps": 40}), ("strict", {"x": 6, "stop": 3, "steps": 40})]),
    # Opens the processes twice.
    "reopen": (PAIR, [("strict", {"x": 5, "stop": 9, "steps": 40})]),
}
if BOARD:
    DEVICE_CASES["gang"] = ((3, 4), [("gang", {"x": 5, "stop": -1, "steps": 64}), ("gang", {"x": 6, "stop": 3, "steps": 64})])
    # A stop leaves the outputs of steps already started unspecified.
    DEVICE_CASES["ring"] = ((3, 4), [("ring", {"x": 5, "stop": -1, "steps": 64})])


def _device_setup(s, weights):
    """The weights and the views' buffers, for a live or offline Session."""
    streamed, resident, state, out = s.buffer(8192, streamed=True), s.buffer(4096), s.buffer(512), s.buffer(512)
    outputs = [s.buffer(512, [p]) for p in range(s.processes)]
    streamed.load(weights)
    resident.load(weights, 8192)
    state.write(struct.pack("<128i", *range(128)))
    out.write(b"\xff" * 512)
    for output in outputs:
        output.write(bytes(512))
    s.kernels[1](resident, state, 1)
    s.run_sequence([Run(s.kernels[1], (resident, state, 2)), Copy(state, out, 256)])
    return SimpleNamespace(
        streamed=streamed, resident=resident, views={"state": state, "out": out, **{f"output{p}": b for p, b in enumerate(outputs)}}
    )


def _device_programs(s, buffers, v):
    """name -> pipeline(on_event) or call."""
    kernel, advance, save = s.kernels
    state, out, *outputs = buffers.views.values()
    resident, step = buffers.resident, s.STEP

    def member(p, delay=0):
        return (kernel, p, [outputs[p], step, v("x"), v("stop"), delay])

    def pipeline(plan):
        return lambda on_event=None: s.pipeline(plan(), v("steps"), dynamic=True, on_event=on_event)

    programs = {
        "kernel": lambda: advance(resident, state, v("x")),
        "sequence": lambda: s.run_sequence([Run(advance, (resident, state, v("x"))), Copy(state, out, 512)]),
        "static": lambda: s.pipeline([(advance, 0, [resident, state, step + v("x")]), (save, 0, [state, out, step + v("x")])], v("steps")),
        # Recycles its mappings where the DSP needs it.
        "streamed": lambda: s.pipeline(
            [(advance, 0, [buffers.streamed.at(4096), state, step + v("x")]), (save, 0, [state, out, step + v("x")])], v("steps")
        ),
        "events": pipeline(lambda: [member(0), (advance, 0, [buffers.streamed, state, step])]),
        "latency": pipeline(lambda: [member(0, 2)]),
    }
    if s.processes > 1:
        programs = {
            "strict": pipeline(lambda: [member(0), member(1)]),
            "gang": pipeline(lambda: [[member(0), member(1)]]),
            "ring": pipeline(lambda: [s.Stage(member(0), ring_depth=2), member(1)]),
        }
        if len(set(s.domains)) == 1:
            programs = {"strict": programs["strict"]}
    return programs


@pytest.fixture(scope="module")
def device_kernels():
    if ARCH not in ("v73", "v79"):
        pytest.skip("requires a v73 or v79 build environment")
    try:
        env.HexagonSDK().validate()
    except env.HexagonEnvError as exc:
        pytest.skip(str(exc))
    return session.lower_kernels([(work, [0])]) + streamed_kernels()[:2]


def _export(lowered, domains, weights, path):
    s = OfflineSession.of_lowered(
        lowered, dsp_arch=ARCH, processes=len(domains), domains=list(domains), files={"weights": FileSpec(weights, len(WEIGHTS))}
    )
    buffers = _device_setup(s, weights)
    for name, call in _device_programs(s, buffers, Param).items():
        s.program(name, call, max_steps=128 if name != "kernel" and name != "sequence" else None)
    for name, buffer in buffers.views.items():
        s.view(name, buffer)
    s.write_package(path, executable=True)
    return list(buffers.views)


@pytest.mark.parametrize("domains", sorted({case[0] for case in DEVICE_CASES.values()}))
def test_the_device_packages_export(device_kernels, no_device, tmp_path, domains):
    _export(device_kernels, domains, "/data/local/tmp/weights", tmp_path / "package")
    assert os.access(tmp_path / "package" / "tl_package", os.X_OK)


@contextlib.contextmanager
def _device():
    """A connection with a private directory, holding the device lock."""
    if package.hlos() == "linux":
        from tilelang.hexagon.runtime.linux_runtime import LinuxConnection

        connection = LinuxConnection.from_environment()
    else:
        connection = device.AdbConnection(serial=device_serial(), workdir=f"{remote_dir('android')}/client_{uuid.uuid4().hex}")
    held = device.DEVICE_LOCK.acquire()
    try:
        yield connection
    finally:
        try:
            connection.cleanup()
        finally:
            if held:
                device.DEVICE_LOCK.release()


def _deploy(connection, path, tmp_path):
    (tmp_path / "weights").write_bytes(WEIGHTS)
    for local in [tmp_path / "weights", *path.iterdir()]:
        connection.push(str(local))

    def tool(*arguments):
        command = " ".join(shlex.quote(str(a)) for a in arguments)
        code, output = connection.shell(
            f"cd {shlex.quote(connection.workdir)} && chmod 755 tl_package && ./tl_package . {command}", timeout=120
        )
        assert code == 0, output
        return output.splitlines()

    return tool


CLIENT_CASE = os.environ.get("TL_HEXAGON_CLIENT_CASE")
DEVICE = pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not CLIENT_CASE,
    reason="select one client case explicitly",
)


@DEVICE
@pytest.mark.skipif(CLIENT_CASE == "latency", reason="its own test")
def test_the_tool_and_a_live_session_agree_on_a_device(device_kernels, tmp_path):
    """The tool runs first and exits, then a live Session makes the same calls."""
    domains, calls = DEVICE_CASES[CLIENT_CASE]
    with _device() as connection:
        weights = f"{connection.workdir}/weights"
        views = _export(device_kernels, domains, weights, tmp_path / "package")
        tool = _deploy(connection, tmp_path / "package", tmp_path)
        arguments = ["--events"]
        if CLIENT_CASE == "reopen":
            arguments += ["--run", "strict", "x=1", "stop=-1", "steps=9", "--reopen"]
        for i, (name, params) in enumerate(calls):
            arguments += ["--run", name, *(f"{key}={value}" for key, value in params.items())]
            arguments += [part for view in views for part in ("--read", f"{view}={connection.workdir}/{i}.{view}")]
        lines = tool(*arguments)
        if CLIENT_CASE == "reopen":
            lines = lines[next(i for i, line in enumerate(lines) if line.startswith("run ")) + 1 :]

        with Session.of_lowered(device_kernels, dsp_arch=ARCH, processes=len(domains), domains=list(domains)) as live:
            buffers = _device_setup(live, weights)
            for i, (name, params) in enumerate(calls):
                seen = []
                program = _device_programs(live, buffers, params.get)[name]
                dynamic = "stop" in params
                got = program(seen.append) if dynamic else program()
                end = next(at for at, line in enumerate(lines) if line.startswith("run "))
                events, result, lines = lines[:end], lines[end], lines[end + 1 :]
                # Processes interleave as they happen to.
                for p in range(len(domains)):
                    expected = [
                        f"event process={p} step={e.step} stage={e.stage} tag={e.tag} value={e.value}" for e in seen if e.process == p
                    ]
                    assert [line for line in events if line.startswith(f"event process={p} ")] == expected
                assert len(events) == len(seen) and bool(seen) == dynamic
                steps = params.get("steps", 0)
                stopped = dynamic and 0 <= params["stop"] < steps
                if dynamic:
                    assert got == (params["stop"] + 1 if stopped else steps, stopped, False)
                    steps = got.steps
                operations = 2 if name == "sequence" else 0
                assert result == f"run {name}: steps={steps} stopped={int(stopped)} cancelled=0 operations={operations}"
                for view in views:
                    connection.pull(f"{connection.workdir}/{i}.{view}", str(tmp_path / "view"))
                    assert (tmp_path / "view").read_bytes() == buffers.views[view].read(), (name, view)
            assert not lines
    print(f"{CLIENT_CASE}: {len(calls)} calls agree")


@DEVICE
@pytest.mark.skipif(CLIENT_CASE != "latency", reason="select TL_HEXAGON_CLIENT_CASE=latency")
def test_client_latency_on_a_device(device_kernels, tmp_path):
    """Steps of 2 ms: the event intervals, and a cancel from the callback to the reply."""
    with _device() as connection:
        _export(device_kernels, (3,), f"{connection.workdir}/weights", tmp_path / "package")
        tool = _deploy(connection, tmp_path / "package", tmp_path)
        run = ["--run", "latency", "x=1", "stop=-1", "steps=100"]
        lines = tool("--ping", 5000, "--time", "--repeat", 20, *run, "--repeat", 100, "--cancel", 4, *run, "--run", "kernel", "x=1")
    print("\n".join(lines))
    timed = [line for line in lines if " median=" in line]
    assert [line.split(" us:")[0] for line in timed] == [
        "empty requests",
        "calls",
        "event intervals",
        "calls",
        "event intervals",
        "cancel to reply",
        "calls",
    ]
    cancelled = [line for line in lines if line.startswith("run latency") and "cancelled=1" in line]
    assert len(cancelled) == 1 and "stopped=1" in cancelled[0]
    steps = int(re.search(r"steps=(\d+)", cancelled[0])[1])
    # The step that emitted the event may be the last, or a few follow it.
    assert 5 <= steps <= 35
