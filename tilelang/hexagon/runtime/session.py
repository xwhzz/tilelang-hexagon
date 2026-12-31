"""Device sessions share kernels and buffers across FastRPC processes.

A :class:`Session` holds one agent process on the HLOS and one or more
DSP processes (one PD, VTCM grant and worker pool per process), with every
kernel it was given built into one skel. Its :class:`DeviceBuffer` objects live
in the session. By default the agent maps rpcmem into the DSP once (``fastrpc_mmap`` with
``FASTRPC_MAP_FD``), which kernels then reach by file descriptor, without the
cache maintenance FastRPC does for the buffers of every call. Weights, KV
caches and recurrent state stay on the device across calls and kernels.
Streamed buffers stay in rpcmem too, with temporary whole-buffer DSP
addresses during a pipeline.

A kernel parameter takes, per call, a :class:`DeviceBuffer` (resident: no
copy), a tensor (copied in, as with a standalone kernel), or a Python number for an
int32, uint32 or float32 scalar. Its ``out_idx`` parameters come back as tensors unless a
:class:`DeviceBuffer` is passed for them too.

The host writes a buffer's bytes with :meth:`DeviceBuffer.write`, or has the
agent read them from a byte range of a file on the device
(:meth:`DeviceBuffer.load`). Each process first writes back and drops its
resident copies of the lines written. Read-only streamed buffers invalidate
changed lines at the next map. Writable streamed buffers flush and invalidate
on retirement. :meth:`DeviceBuffer.read` writes resident DSP lines back first.
Buffers are uncached on the CPU.

    session = Session([(prefill, [3]), (decode, [4])])
    weights = session.buffer(nbytes)
    weights.load("/data/local/tmp/model.bin")
    logits = session.kernels[0](tokens, weights, state)
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import json
import math
import operator
import os
import re
import select
import shutil
import socket
import struct
import tempfile
import time
import uuid
import weakref
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from tilelang.hexagon.codegen import _GeneratedSource, single_device_kernel

from . import events, fastrpc, iova
from .device import DEVICE_LOCK
from . import sequence
from .sequence import Copy, Run, SequenceError, SequenceResult, SequenceTiming  # noqa: F401
from .tensor import byte_buffer, check_writeback, pack_buffer, unpack_buffer

# Seconds one call to the agent may take, its transfers included.
CALL_TIMEOUT = 600.0


class _KernelError(RuntimeError):
    """A complete error reply: the stream remains synchronized."""


def _timeout_seconds(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be finite and positive") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


# Parameter kinds of a run, with their two values.
_RESIDENT = 0  # (fd, byte offset)
_INPUT = 1  # (byte offset into the inputs, 0)
_OUTPUT = 2  # (byte offset into the outputs, 0)
_SCALAR = 3  # (value, 0)
_STEP = 4  # a pipeline stage's step index plus `first`, filled in at each step: (first, 0)
_INOUT = 5  # (shared byte offset in the inline input and output blocks, size)

# Agent operations.
_OP_CLOSE, _OP_RUN, _OP_SHUTDOWN, _OP_ALLOC, _OP_FREE, _OP_WRITE, _OP_READ, _OP_LOAD, _OP_TIMING, _OP_PIPELINE = range(10)
# 10 is sequence.OP_SEQUENCE.
_OP_WORKER_CAPACITY = 11
_OP_STREAM, _OP_STAGES = 12, 13
_OP_PROCESS_CAPACITY = 14
_OP_EDGES = 15  # grouped schedules with a shared control fd and per-edge depths
_EDGE_SCHEDULE, _SECOND_DSP = 4, 8  # grouped RPC flags
_OP_IOVA_STREAM = 16  # record metadata now, register on first DSP use
_OP_FREE_STREAM, _OP_CLOSE_STREAM = 17, 18  # acknowledged releases, resident frames stay unchanged
_OP_CANCEL = 19  # one-way, also accepted after a dynamic call
_OP_BATCH = 20  # static grouped pipelines and cache publication
_OP_FILL, _OP_INSPECT = 21, 22  # in-process client only
_OP_DMA_ALLOC = 23
_MAX_BATCH_ITEMS, _MAX_BATCH_BYTES = 256, 4 << 20
_BATCH_STAGES, _BATCH_GANG, _BATCH_INDEPENDENT, _BATCH_PUBLISH, _BATCH_CONTINUE = range(5)
_BATCH_GROUP, _GROUP_LISTS, _RESIDENT_LIST = 5, 128, 256
_MAX_LISTS, _MAX_WORK_MS, _MAX_WAIT_MS, _MAX_GROUP_MS = 15, 24, 12, 40
_BATCH_STAGE_HEADER = struct.Struct("<6I")
_ROLLBACK_ERROR = -2  # allocation failed and registration rollback is unconfirmed
_RECYCLE_IOVA = 16  # grouped RPC flag
_DYNAMIC = 32  # grouped RPC flag, adds a schedule page and a framed reply
_DEBUG_WORDS = 64  # dynamic calls only, emit each guard and indirect scalar read
_DEFAULT_IOVA_BUDGET = 3 << 30
_MAX_EDGE_STAGES = 1024
_PROCESSES_PER_DOMAIN = 4
_BOUND_TURN_WAIT = 2  # grouped RPC flags, bit zero enables prefetch
_STREAMED = 6  # (fd, byte offset) resolved again on each use
_WORD, _WHEN, _UNLESS = 7, 8, 9  # resident int32, optional final guard triple
_MAX_SCHEDULE_WORDS = 1 << 18
_TURN_TIMEOUT = 253  # timed out waiting for a turn, dependency or ring space
_STREAM_ERROR = 254  # mapping state unsafe, retire the session
# tl_agent_serve's own statuses, past main's.
AGENT_IN_USE, AGENT_UNUSABLE = 3, 4
_DEFAULT_STREAMED_BUDGET = 512 << 20

# A pipeline's turn word (the skel's tl_turn_wait): a stage that fails leaves
# it, and the stages waiting for their turns give up with this status.
_TURN_GAVE_UP = fastrpc.KERNEL_STATUS_BASE + 0xFF

# Inline arguments start on register boundaries, as kernels assume.
_ALIGN = 128
_MAX_BUFFERS = 256
_TURN_BYTES = 4096


class _SchedulePage:
    """Shared with schedule.h. Offsets are in 128-byte cache lines."""

    BYTES, VERSION, PROCESSES = 65536, 2, 8
    HEADER, STOPS, CANCEL, SINGLE_ABORT = 0, 1, 9, 10
    WRITES, READS, RINGS, RING_BYTES = 16, 24, 32, 4096
    RECORD_BYTES = struct.calcsize("<IIii")
    CAPACITY = RING_BYTES // RECORD_BYTES


def _align(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


# ---------------------------------------------------------------------------
# The project: IDL, skel and agent of a set of kernels.
# ---------------------------------------------------------------------------


def gen_idl(iface: str) -> str:
    return (
        '#include "AEEStdDef.idl"\n'
        '#include "remote.idl"\n\n'
        f"interface {iface} : remote_handle64 {{\n"
        "   AEEResult run(in int32 kernel, in sequence<int32> args, in sequence<uint8> inputs, rout sequence<uint8> outputs);\n"
        "   AEEResult pipeline(in int32 kernel, in sequence<int32> args, in int32 steps, in int32 stage, in int32 stages, in int32 turn);\n"
        "   AEEResult sync(in int32 fd, in uint32 offset, in uint32 size, in int32 writeback);\n"
        "   AEEResult release(in int32 fd);\n"
        "   AEEResult worker_capacity(rout int32 workers);\n"
        "   AEEResult stream(in int32 fd, in uint32 bytes, in int32 writable);\n"
        "   AEEResult stages(in sequence<int32> schedule, in int32 steps, in int32 total, in int32 turn, in uint32 budget, in int32 flags);\n"
        "};\n"
    )


def _dispatch_source(calls: str) -> str:
    """Keep large kernel frames off a FastRPC thread whose requested stack
    was not applied. The Session protocol serializes calls; semaphore handoffs
    retain arguments until completion and publish the kernel's status."""
    return f"""
// Prevent kernel frames from being inlined into the FastRPC dispatcher.
static __attribute__((noinline)) AEEResult tl_session_invoke(int kernel, void** a, tl_kernel_resources* list = nullptr) {{
  switch (kernel) {{
{calls}  default: return AEE_EBADPARM;
  }}
}}

static AEEResult tl_session_execution_open() {{
  return tl_hexagon_open() == 0 ? AEE_SUCCESS : AEE_EFAILED;
}}
static AEEResult tl_session_execution_close() {{
  int status = tl_hexagon_close();
  return status == TL_OK ? AEE_SUCCESS : (AEEResult)({fastrpc.KERNEL_STATUS_BASE:#x} + status);
}}

// Single kernels own their take/give, including kernel-error cleanup.
static AEEResult tl_session_execute(int kernel, void** args) {{
  return tl_session_invoke(kernel, args);
}}

// A session executes either on its FastRPC caller or one persistent thread.
// HMX enable/disable must run on the same execution thread as the kernels.
static struct {{
  qurt_thread_t thread;
  qurt_sem_t go, done;
  void* stack;
  int started, stopping;
  AEEResult (*run)(void*);
  void* job;
  AEEResult status;
}} tl_session_dispatch;

static void tl_session_worker(void*) {{
  tl_session_dispatch.status = tl_session_execution_open();
  qurt_sem_up(&tl_session_dispatch.done);
  if (tl_session_dispatch.status != AEE_SUCCESS) return;
  for (;;) {{
    qurt_sem_down(&tl_session_dispatch.go);
    if (tl_session_dispatch.stopping) break;
    tl_session_dispatch.status = tl_session_dispatch.run(tl_session_dispatch.job);
    qurt_sem_up(&tl_session_dispatch.done);
  }}
  tl_session_dispatch.status = tl_session_execution_close();
}}

static AEEResult tl_session_join_worker() {{
  int status;
  // An already-exited thread has no stack owner left either.
  int joined = qurt_thread_join(tl_session_dispatch.thread, &status);
  if (joined != QURT_EOK && joined != QURT_ENOTHREAD) return AEE_EFAILED;
  tl_session_dispatch.started = 0;
  qurt_sem_destroy(&tl_session_dispatch.go);
  qurt_sem_destroy(&tl_session_dispatch.done);
  free(tl_session_dispatch.stack);
  tl_session_dispatch.stack = 0;
  return AEE_SUCCESS;
}}

static AEEResult tl_session_dispatch_open() {{
  qurt_thread_attr_t caller;
  if (qurt_thread_attr_get(qurt_thread_get_id(), &caller) != QURT_EOK) return AEE_EFAILED;
  if (caller.stack_size >= {fastrpc.PD_THREAD_STACK}) {{
    return tl_session_execution_open();
  }}
  tl_session_dispatch.stack = malloc({fastrpc.PD_THREAD_STACK});
  if (!tl_session_dispatch.stack) return AEE_ENOMEMORY;
  tl_session_dispatch.stopping = 0;
  qurt_sem_init_val(&tl_session_dispatch.go, 0);
  qurt_sem_init_val(&tl_session_dispatch.done, 0);
  qurt_thread_attr_t worker;
  qurt_thread_attr_init(&worker);
  qurt_thread_attr_set_stack_addr(&worker, tl_session_dispatch.stack);
  qurt_thread_attr_set_stack_size(&worker, {fastrpc.PD_THREAD_STACK});
  qurt_thread_attr_set_priority(&worker, caller.priority);
  if (qurt_thread_create(&tl_session_dispatch.thread, &worker, tl_session_worker, 0) != QURT_EOK) {{
    qurt_sem_destroy(&tl_session_dispatch.go);
    qurt_sem_destroy(&tl_session_dispatch.done);
    free(tl_session_dispatch.stack);
    tl_session_dispatch.stack = 0;
    return AEE_EFAILED;
  }}
  tl_session_dispatch.started = 1;
  qurt_sem_down(&tl_session_dispatch.done);
  AEEResult status = tl_session_dispatch.status;
  if (status != AEE_SUCCESS) {{
    AEEResult joined = tl_session_join_worker();
    if (joined != AEE_SUCCESS) return joined;
  }}
  return status;
}}

// The job and its captures live until done. As for a single kernel, the
// QuRT go/done semaphore pair publishes the job and joins before reuse.
template<typename Fn>
static AEEResult tl_session_dispatch_job(Fn job) {{
  if (!tl_session_dispatch.started) return job();
  tl_session_dispatch.run = [](void* p) {{ return (*static_cast<Fn*>(p))(); }};
  tl_session_dispatch.job = &job;
  qurt_sem_up(&tl_session_dispatch.go);
  qurt_sem_down(&tl_session_dispatch.done);
  return tl_session_dispatch.status;
}}

static AEEResult tl_session_dispatch_run(int kernel, void** args) {{
  return tl_session_dispatch_job([=]() {{ return tl_session_execute(kernel, args); }});
}}

static AEEResult tl_session_dispatch_close() {{
  if (!tl_session_dispatch.started) {{
    return tl_session_execution_close();
  }}
  tl_session_dispatch.stopping = 1;
  qurt_sem_up(&tl_session_dispatch.go);
  AEEResult joined = tl_session_join_worker();
  return joined == AEE_SUCCESS ? tl_session_dispatch.status : joined;
}}
"""


def _kernel_args(plans) -> str:
    return ", ".join(pl.scalar_expr(f"(intptr_t)a[{j}]") if pl.is_scalar else f"({pl.ctype}*)a[{j}]" for j, pl in enumerate(plans))


def _skel_headers(iface: str) -> str:
    return (
        "#include <AEEStdErr.h>\n#include <HAP_mem.h>\n#include <HAP_perf.h>\n#include <qurt.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n#include <type_traits>\n"
        f'#include "{iface}.h"\n\n'
        + fastrpc.SKEL_INCLUDES
        + "#include <tl_templates/hexagon/worker_capacity.h>\n#include <tl_templates/hexagon/gang.h>\n"
        + "#include <tl_templates/hexagon/schedule.h>\n"
        + "#include <tl_templates/hexagon/stream_access.h>\n"
    )


_OUTLINED_LOOP = re.compile(r"^static __attribute__\(\(noinline\)\) (?:TL_HEXAGON_IEEE_ARITHMETIC )?void (\w+)\(", re.MULTILINE)


def gen_dsp(iface: str, kernels: Sequence[tuple[str, str, list]], external: dict[int, str] | None = None) -> str:
    """The session dispatcher, with indexed kernel entries. For separate kernel
    units, `external` supplies the generated resource preamble by index."""
    parts = [
        "// Auto-generated FastRPC skel of a tilelang Hexagon session.\n",
        _skel_headers(iface),
    ]
    if external:
        parts.insert(0, "#define TL_HEXAGON_SEPARATE_KERNELS 1\n")
    for i, (name, source, _) in enumerate(kernels):
        if external and i in external:
            parts += [external[i], f'extern "C" int tl_session_external_{i}(void**);\n']
        else:
            # Variants share a translation unit, and the entry macro cannot rename a longer token.
            helpers = [h for h in _OUTLINED_LOOP.findall(source) if h.startswith(name + "_")]
            parts.append(f"\n// ---- kernel {i}: {name} ----\n#define {name} tl_session_kernel_{i}\n")
            parts.extend(f"#define {h} tl_session_{i}_{h}\n" for h in helpers)
            parts.append(f"{source}\n")
            parts.extend(f"#undef {h}\n" for h in helpers)
            parts.append(f"#undef {name}\n")
    parts.append("\n" + fastrpc.RUN_KERNEL)
    parts.append("static qurt_sem_t* tl_stage_wake;\n")
    ahead = []
    # An opaque source in this translation unit can redefine a sibling's helpers.
    managed = all(
        isinstance(src, _GeneratedSource) and src.startswith((fastrpc.NO_RESOURCES, fastrpc.MANAGED_RESOURCES)) for _, src, _ in kernels
    )
    for i, (_, source, plans) in enumerate(kernels):
        if external and i in external:
            source = external[i]
            call = f"tl_session_external_{i}(a)"
        else:
            call = f"tl_session_kernel_{i}({_kernel_args(plans)})"
        parts.append(
            f"static AEEResult tl_session_call_{i}(void** a, tl_kernel_resources* list) {{\n"
            f"  (void)a;\n  return {fastrpc.run_kernel_entry(source, managed_session=managed)}([&]() {{ return {call}; }}, list);\n}}\n"
        )
        # Negative indices are private to the grouped dispatcher. Start the
        # next map after the current run has acquired its resources and
        # entered the kernel callback, even on a separate execution thread.
        ahead.append(
            f"  case {~i}: if (!tl_stage_wake) return AEE_EBADPARM;\n"
            f"    return {fastrpc.run_kernel_entry(source, managed_session=managed)}([&]() {{\n"
            f"      qurt_sem_up(tl_stage_wake); tl_stage_wake = nullptr; return {call}; }});\n"
        )
    calls = "".join(f"  case {i}: return tl_session_call_{i}(a, list);\n" for i in range(len(kernels))) + "".join(ahead)
    max_params = max([len(plans) for _, _, plans in kernels] + [1])
    parts.append(_dispatch_source(calls))
    parts.append(f"""
// The DSP address of each resident buffer, by its fd.
#define TL_SESSION_MAPS {_MAX_BUFFERS}
static struct {{ int fd; uint8_t* base; }} tl_session_maps[TL_SESSION_MAPS];
static int tl_session_nmaps;

static uint8_t* tl_session_address(int fd) {{
  for (int i = 0; i < tl_session_nmaps; ++i)
    if (tl_session_maps[i].fd == fd) return tl_session_maps[i].base;
  void* vaddr = 0;
  uint64 paddr = 0;
  if (tl_session_nmaps == TL_SESSION_MAPS || HAP_mmap_get(fd, &vaddr, &paddr) != 0) return 0;
  tl_session_maps[tl_session_nmaps].fd = fd;
  tl_session_maps[tl_session_nmaps].base = (uint8_t*)vaddr;
  ++tl_session_nmaps;
  return (uint8_t*)vaddr;
}}

// A pipeline's turn word, which every process of the session maps: the turn of
// a stage in a step is step * stages + stage, and a stage that fails leaves
// TL_TURN_FAILED. The processes' caches are their own, so a read drops the
// line first and a write cleans it to DDR.
#define TL_TURN_FAILED 0xffffffffu
static uint32_t tl_turn_read(volatile uint32_t* t) {{
  asm volatile("dcinva(%0)" ::"r"(t) : "memory");
  return *t;
}}
static void tl_turn_write(volatile uint32_t* t, uint32_t v) {{
  *t = v;
  asm volatile("dccleaninva(%0)" ::"r"(t) : "memory");
}}
// Wait for turn `mine`: spin a while, as a short stage passes the turn on soon,
// then sleep between looks, so that a waiting process leaves the HW threads to
// the one that runs. 0, or nonzero when a stage failed.
#define TL_TURN_SPINS 512
// QuRT sleep timers start at 100 us. Shorter requests can return immediately,
// letting idle PDs starve the active PD's workers at grid checkpoints.
#define TL_TURN_SLEEP_US QURT_TIMER_MIN_DURATION
#define TL_TURN_TIMEOUT -2
#define TL_TURN_STOPPED -3
static int tl_turn_wait(volatile uint32_t* t, uint32_t mine, volatile uint32_t* abort = nullptr,
                        bool bounded = false, tl_sched::stop_check stop = {{}}) {{
  // A broken cross-cDSP handoff must not leave a PD polling indefinitely.
  // The 19.2 MHz qtimer bounds only this wait, never a running kernel or RPC.
  const uint64_t start = bounded ? HAP_perf_get_qtimer_count() : 0;
  for (unsigned spins = 0;; ++spins) {{
    if (abort && tl_turn_read(abort)) return -1;
    uint32_t now = tl_turn_read(t);
    if (now == mine) return 0;
    if (now == TL_TURN_FAILED) return -1;
    if (stop()) return TL_TURN_STOPPED;
    if (spins < TL_TURN_SPINS)
      asm volatile("pause(#255)");
    else {{
      if (bounded && HAP_perf_get_qtimer_count() - start >= 30 * 19200000ULL) return TL_TURN_TIMEOUT;
      qurt_sleep(TL_TURN_SLEEP_US);
    }}
  }}
}}

#define TL_STAGE_PARAMS {max_params}
#define TL_DYNAMIC {_DYNAMIC}
#define TL_DEBUG_WORDS {_DEBUG_WORDS}
#define TL_GUARD_TAG ({Session.GUARD_TAG})
#define TL_WORD_TAG ({Session.WORD_TAG})
#define TL_RECYCLE_IOVA {_RECYCLE_IOVA}
#define TL_EDGE_SCHEDULE {_EDGE_SCHEDULE}
#define TL_SECOND_DSP {_SECOND_DSP}
#define TL_MAX_EDGE_STAGES {_MAX_EDGE_STAGES}
#define TL_BOUND_TURN_WAIT {_BOUND_TURN_WAIT}
#define TL_STAGE_TIMEOUT {fastrpc.KERNEL_STATUS_BASE + _TURN_TIMEOUT:#x}
#define TL_STAGE_GAVE_UP {_TURN_GAVE_UP:#x}
#define TL_RESIDENT {_RESIDENT}
#define TL_STREAMED {_STREAMED}
#define TL_STEP {_STEP}
#define TL_SCALAR {_SCALAR}
#define TL_WORD {_WORD}
#define TL_WHEN {_WHEN}
#define TL_UNLESS {_UNLESS}
#define TL_KERNEL_STATUS_BASE {fastrpc.KERNEL_STATUS_BASE:#x}
#define TL_RESIDENT_LIST {_RESIDENT_LIST}
#define TL_MAX_LISTS {_MAX_LISTS}
#define TL_MAX_LIST_WAIT_MS {_MAX_WAIT_MS}
#include <tl_templates/hexagon/session_pipeline.h>
#include <tl_templates/hexagon/session_lists.h>

#ifdef __cplusplus
extern "C" {{
#endif

AEEResult {iface}_stream(remote_handle64 h, int32 fd, uint32 bytes, int32 writable) {{
  (void)h;
  return tl_stream_register(fd, bytes, writable);
}}

AEEResult {iface}_stages(remote_handle64 h, const int32* schedule, int words, int32 steps, int32 total,
                          int32 turn, uint32 budget, int32 flags) {{
  (void)h;
  if (flags == {_GROUP_LISTS} || flags == ({_GROUP_LISTS} | TL_SECOND_DSP))
    return tl_lists::run(schedule, words, total, turn, budget, !!(flags & TL_SECOND_DSP));
  return tl_session_stages(schedule, words, steps, total, turn, budget, flags);
}}

AEEResult {iface}_open(const char* uri, remote_handle64* h) {{
  (void)uri; *h = 0;
  return tl_session_dispatch_open();
}}

AEEResult {iface}_release(remote_handle64 h, int32 fd) {{
  (void)h;
  if (auto* b = tl_stream_find(fd)) {{
    if (!tl_stream_drop(*b)) return AEE_EFAILED;
    *b = tl_stream_buffers[--tl_stream_count];
    return AEE_SUCCESS;
  }}
  for (int i = 0; i < tl_session_nmaps; ++i) {{
    if (tl_session_maps[i].fd != fd) continue;
    HAP_mmap_put(fd);
    tl_session_maps[i] = tl_session_maps[--tl_session_nmaps];
    return AEE_SUCCESS;
  }}
  return AEE_SUCCESS;
}}

AEEResult {iface}_close(remote_handle64 h) {{
  (void)h;
  bool ok = true;
  while (tl_stream_count > 0)
    if (!tl_stream_drop(tl_stream_buffers[--tl_stream_count])) ok = false;
  while (tl_session_nmaps > 0) {{ HAP_mmap_put(tl_session_maps[tl_session_nmaps - 1].fd); --tl_session_nmaps; }}
  AEEResult rc = tl_session_dispatch_close();
  return ok ? rc : AEE_EFAILED;
}}

// The worker pool's capacity on this DSP (worker_capacity.h), for the host.
AEEResult {iface}_worker_capacity(remote_handle64 h, int32* workers) {{
  (void)h;
  *workers = tl_num_workers();
  return AEE_SUCCESS;
}}

AEEResult {iface}_sync(remote_handle64 h, int32 fd, uint32 offset, uint32 size, int32 writeback) {{
  (void)h;
  if (auto* b = tl_stream_find(fd)) {{
    // No live VA between calls. Defer cache maintenance to acquire().
    return writeback ? AEE_EBADPARM : b->host_write(offset, size);
  }}
  uint8_t* base = tl_session_address(fd);
  if (!base) return AEE_EBADPARM;
  if (size == 0) return AEE_SUCCESS;
  // Before the host reads the bytes, the DSP's dirty lines of them go to DDR;
  // before it writes them, they go there too and the DSP's copies go. A dirty
  // line left behind would overwrite the host's bytes when evicted, and an
  // invalidate on its own writes dirty lines back.
  int rc = qurt_mem_cache_clean((qurt_addr_t)(base + offset), size, writeback ? QURT_MEM_CACHE_FLUSH : QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
  return rc == QURT_EOK ? AEE_SUCCESS : AEE_EFAILED;
}}

AEEResult {iface}_run(remote_handle64 h, int32 kernel, const int32* args, int argsLen, const uint8* inputs, int inputsLen, uint8* outputs, int outputsLen) {{
  (void)h;
  void* a[{max_params}];
  int n = argsLen / 3;
  if (n > {max_params}) return AEE_EBADPARM;
  for (int i = 0; i < n; ++i) {{
    int kind = args[3 * i], v = args[3 * i + 1], o = args[3 * i + 2];
    if (kind == {_RESIDENT}) {{
      uint8_t* base = tl_session_address(v);
      if (!base) return AEE_EBADPARM;
      a[i] = base + (unsigned int)o;
    }} else if (kind == {_INPUT}) {{
      a[i] = (void*)(inputs + v);
    }} else if (kind == {_OUTPUT}) {{
      a[i] = (void*)(outputs + v);
    }} else if (kind == {_INOUT}) {{
      if (v < 0 || o < 0 || v > inputsLen || o > inputsLen - v ||
          v > outputsLen || o > outputsLen - v) return AEE_EBADPARM;
      a[i] = (void*)(outputs + v);
      if (o) {{
        memcpy(a[i], inputs + v, o);
        // The kernel may read or overwrite this memory exclusively by DMA.
        if (qurt_mem_cache_clean((qurt_addr_t)a[i], o, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE) != QURT_EOK) return AEE_EFAILED;
      }}
    }} else {{
      a[i] = (void*)(intptr_t)v;
    }}
  }}
  return tl_session_dispatch_run(kernel, a);
}}

// A stage of a pipeline: `steps` runs of the kernel, each in its turn, with
// its _STEP arguments set to the step's index plus their first.
AEEResult {iface}_pipeline(remote_handle64 h, int32 kernel, const int32* args, int argsLen, int32 steps, int32 stage, int32 stages, int32 turn) {{
  (void)h;
  // A lone resident stage needs no shared turn or address-table slot.
  volatile uint32_t* word = stages > 1 ? (volatile uint32_t*)tl_session_address(turn) : nullptr;
  if (stages > 1 && !word) return AEE_EBADPARM;
  void* a[{max_params}];
  int at_step[{max_params}], nstep = 0;
  uint32_t first[{max_params}];
  int n = argsLen / 3, ok = n <= {max_params};
  for (int i = 0; ok && i < n; ++i) {{
    int kind = args[3 * i], v = args[3 * i + 1], o = args[3 * i + 2];
    if (kind == {_RESIDENT}) {{
      uint8_t* base = tl_session_address(v);
      ok = base != 0;
      if (ok) a[i] = base + (unsigned int)o;
    }} else if (kind == {_STEP}) {{
      first[nstep] = v;
      at_step[nstep++] = i;
    }} else if (kind == {_SCALAR}) {{
      a[i] = (void*)(intptr_t)v;
    }} else {{
      ok = 0;
    }}
  }}
  if (!ok) {{
    if (word) tl_turn_write(word, TL_TURN_FAILED);
    return AEE_EBADPARM;
  }}
  for (int step = 0; step < steps; ++step) {{
    uint32_t mine = (uint32_t)step * (uint32_t)stages + (uint32_t)stage;
    if (word && tl_turn_wait(word, mine, word + 32) != 0) return {_TURN_GAVE_UP:#x};
    for (int j = 0; j < nstep; ++j) a[at_step[j]] = (void*)(uintptr_t)(first[j] + step);
    AEEResult r = tl_session_dispatch_run(kernel, a);
    if (r != AEE_SUCCESS) {{
      if (word) tl_turn_write(word, TL_TURN_FAILED);
      return r;
    }}
    if (word) tl_turn_write(word, mine + 1);
  }}
  return AEE_SUCCESS;
}}

#ifdef __cplusplus
}}
#endif
""")
    return "".join(parts)


def gen_agent(iface: str, kernels=()) -> str:
    """The agent owns the DSP processes, rpcmem buffers and a TCP socket
    (reached through the transport's loopback tunnel) for host operations.

    Compiled with ``TL_AGENT_EMBEDDED`` it has no ``main``. It then serves a
    client in its own process through ``tl_agent_serve`` (session_client.c)."""
    return f"""// Auto-generated agent of a tilelang Hexagon session.
#include <AEEStdErr.h>
#include <remote.h>
#include "rpcmem.h"
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <poll.h>
#include <signal.h>
#include "dsp_capabilities_utils.h"
#include "{iface}.h"

// Process indices in the protocol are independent of FastRPC's session
// numbers, which restart at zero on each domain. Only the connection and
// mapping layer needs to know where a process lives.
#define PROCESSES_PER_DOMAIN {_PROCESSES_PER_DOMAIN}
#define MAX_PROCESSES (2 * PROCESSES_PER_DOMAIN)
static remote_handle64 g_handles[MAX_PROCESSES];
static int g_domains[MAX_PROCESSES];  // effective ids for mmap/munmap
static struct {{ int domain, session; }} g_placement[MAX_PROCESSES];
static int g_processes, g_multiple_domains;

// Accept the original scalar domain argument or a comma-separated domain
// per process. Reject a bad placement before opening the first PD.
static int configure_processes(int count, const char* spec) {{
  if (count < 1 || count > MAX_PROCESSES) return -1;
  int list = spec && strchr(spec, ',');
  for (int p = 0; p < count; ++p) {{
    int domain_id = CDSP_DOMAIN_ID;
    if (spec) {{
      if (*spec < '0' || *spec > '9') return -1;
      char* end;
      long value = strtol(spec, &end, 10);
      if (value < 0 || value > INT32_MAX) return -1;
      domain_id = (int)value;
      if (list && p + 1 < count) {{
        if (*end != ',') return -1;
        spec = end + 1;
      }} else if (*end) return -1;
    }}
    int session = 0;
    for (int i = 0; i < p; ++i) session += g_placement[i].domain == domain_id;
    if (session >= PROCESSES_PER_DOMAIN) return -1;
    g_placement[p].domain = domain_id;
    g_placement[p].session = session;
    if (domain_id != g_placement[0].domain) g_multiple_domains = 1;
  }}
  for (int p = 0; p < count; ++p) {{
    int d = g_placement[p].domain;
    if (!get_domain(d)) return -1;
    if (g_multiple_domains && d != CDSP_DOMAIN_ID && d != CDSP1_DOMAIN_ID) return -1;
#ifdef __ANDROID__
    if (count > 1 && d != CDSP_DOMAIN_ID) return -1;
#endif
  }}
  g_processes = count;
  return 0;
}}

static int read_full(int fd, void* buf, size_t n) {{
  size_t got = 0;
  while (got < n) {{ ssize_t r = read(fd, (char*)buf + got, n - got); if (r <= 0) return -1; got += (size_t)r; }}
  return 0;
}}
static int write_full(int fd, const void* buf, size_t n) {{
  size_t put = 0;
  while (put < n) {{ ssize_t w = write(fd, (const char*)buf + put, n - put); if (w <= 0) return -1; put += (size_t)w; }}
  return 0;
}}

// A status byte and its payload in one write: adb relays each write as a
// packet, and a small packet followed by another waits out a delayed ACK.
static int reply(int fd, unsigned char status, const void* data, size_t n) {{
  struct iovec io[2] = {{{{&status, 1}}, {{(void*)data, n}}}};
  ssize_t w = writev(fd, io, n ? 2 : 1);
  if (w <= 0) return -1;
  // The rest of the payload, if writev stopped short.
  size_t sent = (size_t)w - 1;
  return sent < n ? write_full(fd, (const char*)data + sent, n - sent) : 0;
}}

// Uncached CPU rpcmem except for DMA-only allocations. procs tracks descriptors to release, including
// uncertain stream RPCs. held tracks outstanding recycler grants only.
#define MAX_BUFFERS {_MAX_BUFFERS}
static struct session_buffer {{
  uint8_t* ptr;
  int fd;
  uint64_t size, generation;
  uint32_t procs, held;
  int streamed, recycle, quarantined, dma_only;
}} g_buffers[MAX_BUFFERS];

// A pipeline's turn word, which every process maps (the skel's tl_turn_wait).
#define TURN_BYTES {_TURN_BYTES}
static uint8_t* g_turn; static int g_turn_fd = -1, g_turn_mapped;

// The duration of the last run's FastRPC call.
static int64_t g_last_run_ns;

// The inline arguments of a run, grown as calls need.
static uint8_t* g_inputs; static uint32_t g_inputs_size;
static uint8_t* g_outputs; static uint32_t g_outputs_size;

static uint8_t* grow(uint8_t* buf, uint32_t* size, uint32_t need) {{
  if (need <= *size) return buf;
  if (buf) rpcmem_free(buf);
  uint32_t n = need < 4096 ? 4096 : need;
  buf = (uint8_t*)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, n);
  *size = buf ? n : 0;
  return buf;
}}

// Each domain's first process uses its default session. Android reserves
// additional sessions. Linux takes the local session number in the URI and
// extended mapping id, but PD controls still take the base domain.
static int open_process(int p) {{
  int domain_id = g_placement[p].domain;
  int session = g_placement[p].session;
  int mapped = domain_id;  // the domain buffers map into
  char uri[512];
  if (session == 0) {{
    domain* d = get_domain(domain_id);
    if (!d) {{ fprintf(stderr, "get_domain failed\\n"); return -1; }}
    snprintf(uri, sizeof(uri), "%s%s", {iface}_URI, d->uri);
  }} else {{
#ifndef __ANDROID__
    domain* d = get_domain(domain_id);
    if (!d) {{ fprintf(stderr, "get_domain failed\\n"); return -1; }}
    snprintf(uri, sizeof(uri), "%s%s&_session=%d", {iface}_URI, d->uri, session);
    mapped = domain_id | session << 16;
#else
    char name[16]; snprintf(name, sizeof(name), "tl_process%d", session);
    remote_rpc_reserve_new_session_t r; memset(&r, 0, sizeof(r));
    r.domain_name = (char*)CDSP_DOMAIN_NAME; r.domain_name_len = strlen(CDSP_DOMAIN_NAME);
    r.session_name = name; r.session_name_len = strlen(name);
    int e = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, &r, sizeof(r));
    if (e != AEE_SUCCESS) {{ fprintf(stderr, "reserving process %d failed: 0x%x\\n", p, e); return -1; }}
    domain_id = mapped = (int)r.effective_domain_id;
    remote_rpc_get_uri_t u; memset(&u, 0, sizeof(u));
    u.domain_name = (char*)CDSP_DOMAIN_NAME; u.domain_name_len = strlen(CDSP_DOMAIN_NAME);
    u.session_id = r.session_id; u.module_uri = (char*){iface}_URI; u.module_uri_len = strlen({iface}_URI);
    u.uri = uri; u.uri_len = sizeof(uri);
    e = remote_session_control(FASTRPC_GET_URI, &u, sizeof(u));
    if (e != AEE_SUCCESS) {{ fprintf(stderr, "the URI of process %d failed: 0x%x\\n", p, e); return -1; }}
#endif
  }}
{fastrpc.PD_SETUP}  int e = {iface}_open(uri, &g_handles[p]);
  if (e != AEE_SUCCESS) {{ fprintf(stderr, "opening process %d failed: 0x%x\\n", p, e); return -1; }}
  g_domains[p] = mapped;
  return 0;
}}

// The turn word, mapped into every process.
static int open_turn(void) {{
  g_turn = (uint8_t*)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, TURN_BYTES);
  g_turn_fd = g_turn ? rpcmem_to_fd(g_turn) : -1;
  if (g_turn_fd < 0) return -1;
  for (int p = 0; p < g_processes; ++p) {{
    if (fastrpc_mmap(g_domains[p], g_turn_fd, g_turn, 0, TURN_BYTES, FASTRPC_MAP_FD) != 0) return -1;
    ++g_turn_mapped;
  }}
  return 0;
}}

// One FastRPC call per participating process for all its stages and steps.
// Workers do not enter FastRPC until every caller thread exists. Otherwise a
// started DSP stage could wait forever for a turn assigned to a missing one.
struct launch_gate {{
  pthread_mutex_t mutex;
  int run;
  pthread_cond_t done;
  int remaining, count, iova_error, expired, cli, disconnected;
  struct timespec start;
  int failed;  // stop dispatching independent calls after a sibling fails
}};

// The driver kept a call or a thread. Never free a schedule or a buffer
// underneath it. The agent program exits. In a client's process this thread
// stays instead, with the gate, and the client sees EOF.
#ifdef TL_AGENT_EMBEDDED
static void abandon_calls(int cli) {{
  shutdown(cli, SHUT_RDWR);
  for (;;) pause();
}}
#else
static void abandon_calls(int cli) {{
  (void)cli;
  _exit(124);
}}
#endif

struct stage {{
  int32_t kernel, process, n, steps, index, stages;
  int32_t* args;
  AEEResult result;
  struct launch_gate* gate;
  // For a grouped call, args holds all this process's stages in turn order.
  int words, flags, turn;
  int deadline_ms;
  uint8_t* control;  // explicit resident page for gang and ring schedules
  uint32_t* schedule_page;  // on the first caller, shared with the service thread
  uint32_t budget, iova_budget;
  // Only static, independent calls in a validated batch can be linked.
  struct stage* next;
  int64_t finished_ns;
  int failed;
}};
#define TL_SINGLE_ABORT {_SchedulePage.SINGLE_ABORT * _ALIGN // 4}
#define TL_CANCEL {_SchedulePage.CANCEL * _ALIGN // 4}
#define TL_WRITES {_SchedulePage.WRITES * _ALIGN // 4}
#define TL_READS {_SchedulePage.READS * _ALIGN // 4}
#define TL_RINGS {_SchedulePage.RINGS * _ALIGN // 4}
#define TL_RING_CAPACITY {_SchedulePage.CAPACITY}
#define TL_RECORD_BYTES {_SchedulePage.RECORD_BYTES}
#define TL_OP_CANCEL {_OP_CANCEL}
{iova.AGENT}
{events.AGENT}
static int64_t tl_seq_now(void);
static int64_t launch_ns(struct launch_gate* gate) {{
  return (int64_t)gate->start.tv_sec * 1000000000 + gate->start.tv_nsec;
}}

static inline void dma_sync(void* p, uint64_t size);

static void* run_stage(void* arg) {{
  struct stage* s = (struct stage*)arg;
  pthread_mutex_lock(&s->gate->mutex);
  int run = s->gate->run;
  pthread_mutex_unlock(&s->gate->mutex);
  if (!run) return 0;
  if (s->words) {{
    struct stage* part = s;
    int64_t begin = s->next ? launch_ns(s->gate) : 0;
    do {{
      s->result = {iface}_stages(g_handles[part->process], part->args, part->words, part->steps,
                                 part->stages, part->turn, part->budget, part->flags);
      if (!s->next) break;
      // Do not join the other caller here. Keep per-RPC deadlines, including
      // launch overhead on the first part. The guard reads this under mutex.
      int64_t end = tl_seq_now();
      pthread_mutex_lock(&s->gate->mutex);
      part->finished_ns = end;
      if (!s->result && end - begin >= (int64_t)(s->deadline_ms - 6000) * 1000000)
        s->result = {fastrpc.KERNEL_STATUS_BASE + _TURN_TIMEOUT:#x};
      if (s->result) part->failed = s->gate->failed = 1;
      part = s->gate->failed || s->gate->expired ? NULL : part->next;
      pthread_mutex_unlock(&s->gate->mutex);
      begin = end;
    }} while (part);
  }} else {{
    s->result = {iface}_pipeline(g_handles[s->process], s->kernel, s->args, 3 * s->n, s->steps, s->index, s->stages, s->turn);
  }}
  // Even the resident RPC may fail before the skel can publish its failed
  // turn. A completing peer cannot overwrite the separate abort line.
  if (s->result && s->turn >= 0) {{
    uint8_t* page = s->control ? s->control : g_turn;
    __atomic_store_n((uint32_t*)(page + 128), 1, __ATOMIC_RELEASE);
    if (s->flags & {_GROUP_LISTS}) dma_sync(page + 128, 128);
  }}
  // A timed batch also waits for callers without a turn page.
  if (s->gate->count) {{
    pthread_mutex_lock(&s->gate->mutex);
    if (!--s->gate->remaining) pthread_cond_signal(&s->gate->done);
    pthread_mutex_unlock(&s->gate->mutex);
  }}
  return 0;
}}

// Multi-domain pipelines can make thousands of short calls per session.
// FastRPC mirrors each calling thread on the DSP. Reuse one caller per
// process and retire all callers before unmapping or closing the Session.
struct resident_caller {{
  pthread_t thread;
  struct stage* job;
  int started;
}};
static struct resident_caller callers[MAX_PROCESSES];
static pthread_mutex_t caller_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t caller_changed = PTHREAD_COND_INITIALIZER;
static int caller_stop;

static void* serve_caller(void* arg) {{
  struct resident_caller* c = arg;
  pthread_mutex_lock(&caller_lock);
  for (;;) {{
    while (!c->job && !caller_stop) pthread_cond_wait(&caller_changed, &caller_lock);
    if (!c->job) break;
    struct stage* job = c->job;
    pthread_mutex_unlock(&caller_lock);
    run_stage(job);
    pthread_mutex_lock(&caller_lock);
    c->job = NULL;
    pthread_cond_broadcast(&caller_changed);
  }}
  pthread_mutex_unlock(&caller_lock);
  return NULL;
}}

// The launch gate stays locked until every caller is ready, including on a
// partial launch. The agent submits one pipeline at a time.
static int submit_caller(struct stage* job) {{
  struct resident_caller* c = callers + job->process;
  pthread_mutex_lock(&caller_lock);
  if (!c->started)
    c->started = pthread_create(&c->thread, NULL, serve_caller, c) == 0;
  int ready = c->started && !c->job;
  if (ready) {{
    c->job = job;
    pthread_cond_broadcast(&caller_changed);
  }}
  pthread_mutex_unlock(&caller_lock);
  return ready;
}}

static void drain_caller(int process) {{
  pthread_mutex_lock(&caller_lock);
  while (callers[process].job) pthread_cond_wait(&caller_changed, &caller_lock);
  pthread_mutex_unlock(&caller_lock);
}}

static int stop_callers(void) {{
  pthread_mutex_lock(&caller_lock);
  caller_stop = 1;
  pthread_cond_broadcast(&caller_changed);
  pthread_mutex_unlock(&caller_lock);
  for (int p = 0; p < g_processes; ++p)
    if (callers[p].started && pthread_join(callers[p].thread, NULL)) return 1;
  memset(callers, 0, sizeof(callers));
  caller_stop = 0;
  return 0;
}}

// Wait for RPC completion before joining caller threads. Never cancel a
// thread that still owns a FastRPC request or free its schedule underneath it.
static int wait_callers(struct launch_gate* gate, struct timespec start, int ms) {{
  start.tv_sec += ms / 1000;
  start.tv_nsec += (long)(ms % 1000) * 1000000L;
  if (start.tv_nsec >= 1000000000L) {{ ++start.tv_sec; start.tv_nsec -= 1000000000L; }}
  while (gate->remaining)
    if (pthread_cond_timedwait(&gate->done, &gate->mutex, &start)) return gate->remaining;
  return 0;
}}

// Called with the gate locked. A dedicated watchdog lets a single-PD
// pipeline reuse the agent's original FastRPC thread on every invocation.
static void guard_callers(struct stage* st) {{
  struct launch_gate* gate = st->gate;
  struct timespec start = gate->start;
  int limit = st->deadline_ms - 6000;
  while (wait_callers(gate, start, limit)) {{
    if (!st->next) break;
    // A pair can take longer than one call limit overall. Of the calls
    // still in flight, watch the one with the earliest absolute deadline.
    int64_t oldest = INT64_MAX;
    for (int i = 0; i < gate->count; ++i) {{
      struct stage* part = &st[i];
      int64_t begin = launch_ns(gate);
      while (part && part->finished_ns) {{
        begin = part->finished_ns;
        part = part->failed ? NULL : part->next;
      }}
      if (part && begin < oldest) oldest = begin;
    }}
    if (oldest == INT64_MAX) return;
    start.tv_sec = oldest / 1000000000;
    start.tv_nsec = oldest % 1000000000;
    if (tl_seq_now() - oldest >= (int64_t)limit * 1000000) break;
  }}
  if (!gate->remaining) return;
  gate->expired = 1;
  // Independent lists share no turn page. They must finish on their own.
  if (st->turn >= 0 || st->schedule_page || st->iova_budget) abort_pipeline(st, gate->count);
  if (wait_callers(gate, start, st->deadline_ms - 1000)) {{
    fprintf(stderr, "FastRPC did not return after abort, DSP state unknown\\n");
    abandon_calls(gate->cli);
  }}
}}

static void* watch_single(void* arg) {{
  struct stage* st = (struct stage*)arg;
  pthread_mutex_lock(&st->gate->mutex);
  if (st->gate->run) guard_callers(st);
  pthread_mutex_unlock(&st->gate->mutex);
  return NULL;
}}

static int pipeline_reply(int cli, const struct stage* st, int count, uint8_t status) {{
  if (!st->schedule_page) return reply(cli, status, 0, 0);
  // The agent's mapping is uncached. All callers have joined and each
  // writer published its own line before leaving the dispatch.
  uint32_t done = st->steps;
  uint8_t stopped = 0;
  for (int i = 0; i < count; ++i) {{
    int p = st[i].process;
    uint32_t* line = st->schedule_page + ({_SchedulePage.STOPS} + p) * {_ALIGN // 4};
    uint32_t at = __atomic_load_n(line, __ATOMIC_ACQUIRE);
    if (at && at <= done) {{ done = at; stopped = 1; }}
  }}
  uint8_t final[6] = {{status}};
  memcpy(final + 1, &done, 4);
  final[5] = stopped | (__atomic_load_n(st->schedule_page + TL_CANCEL, __ATOMIC_ACQUIRE) ? 2 : 0);
  return reply(cli, 0, final, sizeof(final));  // type 0: final frame
}}

static int execute_pipeline(int cli, struct stage* st, int count, int ok, int limit_ms);
static int launch_pipeline(int cli, struct stage* st, int count, int ok) {{
  int status = execute_pipeline(cli, st, count, ok, 0);
  if (status < 0) return 1;
  int rc = pipeline_reply(cli, st, count, status);
  int bounded = st->schedule_page || (st->flags & {_BOUND_TURN_WAIT});
  return rc || (st->words && (status == {_STREAM_ERROR} || (status == {_TURN_TIMEOUT} && bounded)));
}}

// Takes ownership of the schedules. A negative result requires EOF without a reply.
static int execute_pipeline(int cli, struct stage* st, int count, int ok, int limit_ms) {{
  int grouped = st[0].words != 0;
  int turns = st->turn >= 0 && !st->control && count > 1;
  if (turns) *(volatile uint32_t*)(g_turn + 128) = 0;
  if (turns) *(volatile uint32_t*)g_turn = 0;
  for (int p = 0; turns && p < g_processes; ++p) {{
    if ({iface}_sync(g_handles[p], g_turn_fd, 0, 256, 0) != AEE_SUCCESS) {{
      // A stage must not wait on a turn whose initialization failed.
      for (int i = 0; i < count; ++i) free(st[i].args);
      return limit_ms ? {_STREAM_ERROR} : 255;
    }}
  }}
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  struct launch_gate gate = {{.mutex = PTHREAD_MUTEX_INITIALIZER}};
  int started = 0, guarded = 0;
  int recycle = st[0].iova_budget != 0;
  int dynamic = st->schedule_page != NULL;
  int service_needed = recycle || dynamic;
  int bounded = limit_ms || dynamic || (st[0].flags & {_BOUND_TURN_WAIT});
  if (recycle)
    for (int i = 0; i < count; ++i) memset(iova_channel(st[i].process), 0, 384);
  if (limit_ms || count > 1 || service_needed) {{
    // guard_callers reserves six seconds for cleanup after the call budget.
    if (limit_ms)
      for (int i = 0; i < count; ++i) st[i].deadline_ms = limit_ms + 6000;
    // The original resident and strict grouped frames have no deadline
    // field. Bound the whole call by the existing socket timeout, never
    // impose a per-turn deadline on a long same-domain kernel.
    if (!st[0].deadline_ms) st[0].deadline_ms = {math.ceil(CALL_TIMEOUT * 1000)};
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) == 0) {{
      guarded = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0 && pthread_cond_init(&gate.done, &attr) == 0;
      pthread_condattr_destroy(&attr);
    }}
    if (!guarded) ok = 0;
  }}
  if (ok && count == 1 && !service_needed && !limit_ms) {{
    // Reuse this caller's FastRPC thread for a single process. Repeatedly
    // creating callers can exhaust the DSP's mirrored thread resources.
    gate.run = 1;
    st[0].gate = &gate;
    run_stage(&st[0]);
    started = 1;
  }} else {{
    pthread_t threads[MAX_PROCESSES], service;
    pthread_mutex_lock(&gate.mutex);
    gate.start = t0;
    gate.count = count;
    gate.cli = cli;
    int direct = service_needed && count == 1;
    int resident = (g_multiple_domains || limit_ms) && !direct;
    for (int i = 0; i < count; ++i) st[i].gate = &gate;  // before any thread reads one
    int servicing = service_needed && ok && pthread_create(&service, NULL, dynamic ? run_dynamic : run_iova, st) == 0;
    if (service_needed && !servicing) ok = 0;
    for (; ok && started < count; ++started) {{
      if (resident) {{
        if (!submit_caller(&st[started])) break;
      }} else if (pthread_create(&threads[started], 0, direct ? watch_single : run_stage, &st[started]) != 0) break;
    }}
    gate.run = ok && started == count;
    gate.remaining = started + servicing;
    // timedwait releases the launch gate. Keep five seconds to retire the
    // mappings and one second to send the reply before the socket timeout.
    if (guarded && gate.run && !direct) guard_callers(st);
    pthread_mutex_unlock(&gate.mutex);
    if (direct && gate.run) run_stage(st);
    for (int i = 0; i < started; ++i) {{
      if (resident) drain_caller(st[i].process);
      else if (pthread_join(threads[i], 0)) abandon_calls(cli);
    }}
    if (servicing && pthread_join(service, 0)) abandon_calls(cli);
  }}
  if (guarded) pthread_cond_destroy(&gate.done);
  pthread_mutex_destroy(&gate.mutex);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  g_last_run_ns = (int64_t)(t1.tv_sec - t0.tv_sec) * 1000000000 + (t1.tv_nsec - t0.tv_nsec);
  // Prefer the first actual error over peers that stopped waiting for it.
  // A lone give-up still means the pipeline did not complete successfully.
  unsigned char status = (!ok || started < count) ? 255 : 0;
  int gave_up = 0;
  for (int i = 0; i < started && status == 0; ++i) {{
    AEEResult e = st[i].result;
    if (e == {_TURN_GAVE_UP:#x}) {{ gave_up = 1; continue; }}
    if (e == AEE_SUCCESS) continue;
    status = (e > {fastrpc.KERNEL_STATUS_BASE:#x} && e < {fastrpc.KERNEL_STATUS_BASE + 255:#x}) ? (unsigned char)(e - {fastrpc.KERNEL_STATUS_BASE:#x}) : 255;
  }}
  if (status == 0 && gave_up) status = 255;
  // Even if another process also failed, unsafe mapping/transport errors
  // take precedence. Never accept a later kernel in one of these PDs.
  if (grouped && gate.run) {{
    for (int i = 0; i < started; ++i) {{
      AEEResult e = st[i].result;
      if (bounded && e == {fastrpc.KERNEL_STATUS_BASE + _TURN_TIMEOUT:#x}) {{
        status = {_TURN_TIMEOUT};
        break;
      }}
      if (e && e != {_TURN_GAVE_UP:#x} &&
          !(e > {fastrpc.KERNEL_STATUS_BASE:#x} && e < {fastrpc.KERNEL_STATUS_BASE + _STREAM_ERROR:#x}))
        status = {_STREAM_ERROR};
    }}
  }}
  for (int i = 0; i < count; ++i) free(st[i].args);
  if (gate.iova_error) status = {_STREAM_ERROR};
  if (gate.expired) {{
    // Only bounded grouped frames reserve the timeout status. Send EOF
    // for older frames to avoid reporting a recoverable kernel error.
    if (!bounded) return -1;
    status = {_TURN_TIMEOUT};
  }}
  return gate.disconnected ? -1 : status;
}}

// Each process caches its own lines of a buffer: a host access syncs them all.
// DMA-only allocations have a cached ARM mapping. Clean to the point of
// coherency after every CPU store and invalidate before acquiring bytes
// from DMA (also before partial stores, to preserve untouched bytes).
// The session serializes borrowers and device work. No other allocation
// shares a line, including at the ends of the mapped range.
static inline unsigned dma_line_size(void) {{
#if defined(__aarch64__) && !defined(__ANDROID__)
  uint64_t ctr;
  __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
  return 4u << ((ctr >> 16) & 15);
#else
  return 0;
#endif
}}

static inline void dma_sync(void* p, uint64_t size) {{
#if defined(__aarch64__) && !defined(__ANDROID__)
  uintptr_t line = dma_line_size(), begin = (uintptr_t)p, end = begin + size;
  for (uintptr_t a = begin & ~(line - 1); a < end; a += line)
    __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
  __asm__ volatile("dsb sy" ::: "memory");
#else
  (void)p; (void)size;
#endif
}}

static int sync_buffer(int id, uint64_t offset, uint64_t size, int writeback) {{
  if (g_buffers[id].dma_only) {{
    dma_sync(g_buffers[id].ptr + offset, size);
    return AEE_SUCCESS;
  }}
  // Streamed DSP writes were flushed on exit. Notify every PD of host
  // writes, including file loads, before changing any bytes.
  if (g_buffers[id].streamed && writeback) return AEE_SUCCESS;
  for (int p = 0; p < g_processes; ++p) {{
    if (!(g_buffers[id].procs >> p & 1)) continue;
    int status = {iface}_sync(g_handles[p], g_buffers[id].fd, (uint32_t)offset, (uint32_t)size, writeback);
    if (status != AEE_SUCCESS) return status;
  }}
  return AEE_SUCCESS;
}}

// Release and registration rollback share the same ordering. A lost RPC
// reply can leave a live DSP mapping. Never unregister it on speculation.
// A recycler grant still held after join either lacked DSP retirement
// (including a failed first map) or failed host unregistration. Do not
// attempt a second driver operation in either case.
static int free_buffer(int id) {{
  struct session_buffer* b = &g_buffers[id];
  if (!b->ptr) return 0;
  if (b->quarantined) return -1;
  for (int p = 0; p < g_processes; ++p) {{
    unsigned bit = 1u << p;
    if (!(b->procs & bit)) continue;
    int rc = {iface}_release(g_handles[p], b->fd);
    if (!rc && !b->recycle) rc = fastrpc_munmap(g_domains[p], b->fd, b->ptr, b->size);
    if (rc || (b->held & bit)) {{
      fprintf(stderr, "quarantined buffer %d fd %d process %d: release 0x%x held %u\\n",
              id, b->fd, p, rc, b->held & bit);
      b->quarantined = 1;
    }}
  }}
  // Leave quarantined storage owned by the process through all PD closes,
  // even if close itself fails. Only process exit can reclaim it safely.
  if (b->quarantined) return -1;
  rpcmem_free(b->ptr);
  b->ptr = NULL;
  return 0;
}}

{sequence.agent_source(iface, kernels)}

// Each group is a process and a flat list of (turn index, kernel, count,
// argument triples). Count includes an optional trailing guard triple.
// Validate the merged order before starting any RPC:
// a missing or duplicate turn could leave every process blocked.
struct stage_reader {{
  int cli;
  const uint8_t* data;
  size_t left;
}};
static int read_stage(struct stage_reader* in, void* dest, size_t bytes) {{
  if (!in->data) return read_full(in->cli, dest, bytes);
  if (bytes > in->left) return 1;
  memcpy(dest, in->data, bytes);
  in->data += bytes;
  in->left -= bytes;
  return 0;
}}

struct stage_plan {{
  struct stage st[MAX_PROCESSES];
  int count, control;
}};
static void discard_plan(struct stage_plan* plan) {{
  for (int i = 0; i < plan->count; ++i) free(plan->st[i].args);
}}

static int reset_control(int control, uint32_t stages) {{
  uint32_t bytes = (6 + 2 * stages) * {_ALIGN}u;
  if (sync_buffer(control, 0, bytes, 0) != AEE_SUCCESS) return 1;
  memset(g_buffers[control].ptr, 0, bytes);
  return 0;
}}

// Socket pipelines and bounded, in-memory batch items use the same validator.
static int read_stages(struct stage_reader* in, int edges, int independent, struct stage_plan* out) {{
  uint32_t h[5]; // processes, steps, stages, VA budget, flags
  if (read_stage(in, h, sizeof(h)) || !h[0] || h[0] > (unsigned)g_processes ||
      h[1] > INT32_MAX || !h[2] || h[2] > INT32_MAX || (uint64_t)h[1] * h[2] > UINT32_MAX ||
      !h[3] || (h[4] & ~(1u | {_RECYCLE_IOVA}u | {_DYNAMIC}u | {_DEBUG_WORDS}u)) ||
      ((h[4] & {_DEBUG_WORDS}) && !(h[4] & {_DYNAMIC}))) return 1;
  if (in->data && (h[1] != 1 || h[4] || (independent && (h[0] != 2 || !g_multiple_domains)))) return 1;
  struct stage* st = out->st;
  out->count = h[0];
  int used = 0, at[MAX_PROCESSES] = {{0}};
  int32_t control = -1, page = -1, *plan = 0;
  int recycle = !!(h[4] & {_RECYCLE_IOVA});
  uint32_t iova_budget = 0;
  if (!in->data && (edges || recycle) && (read_stage(in, &st[0].deadline_ms, 4) || st[0].deadline_ms <= 6000)) return 1;
  if (recycle && (read_stage(in, &iova_budget, 4) || !iova_budget)) return 1;
  int prefix = recycle ? 2 : 0;
  if (h[4] & {_DYNAMIC}) {{
    if (read_stage(in, &page, 4) || page < 0 || page >= MAX_BUFFERS ||
        !g_buffers[page].ptr || g_buffers[page].fd < 0 || g_buffers[page].streamed || g_buffers[page].dma_only ||
        g_buffers[page].size < {_SchedulePage.BYTES}) return 1;
    prefix += 3;
  }}
  if (edges) {{
    if (!g_multiple_domains || h[0] < 2 || h[2] > {_MAX_EDGE_STAGES} ||
        read_stage(in, &control, 4) || control < 0 || control >= MAX_BUFFERS ||
        control == page || !g_buffers[control].ptr || g_buffers[control].streamed || g_buffers[control].dma_only ||
        g_buffers[control].size < (6 + 2 * h[2]) * {_ALIGN}u) return 1;
    // Prefix each PD's local schedule with depths and domain masks. The
    // agent derives the masks from the actual placements and member lists.
    prefix += 2 * (int)h[2];
    plan = (int32_t*)calloc(prefix, sizeof(int32_t));
    if (!plan || read_stage(in, plan, 4u * h[2])) goto invalid;
    for (unsigned j = 0; j < h[2]; ++j) {{
      if (plan[j] < 0 || (in->data && plan[j]) || (j + 1 == h[2] ? plan[j] != 0 : !!plan[j] != !!plan[0])) goto invalid;
    }}
  }}
  for (unsigned i = 0; i < h[0]; ++i) {{
    int32_t group[2];
    if (read_stage(in, group, sizeof(group))) goto invalid;
    int p = group[0], n = group[1];
    if (p < 0 || p >= g_processes || (used & (1 << p)) || n < 3 || n > {_MAX_SCHEDULE_WORDS}) goto invalid;
    if (independent && i && g_placement[p].domain == g_placement[st[0].process].domain) goto invalid;
    used |= 1 << p;
    st[i].process = p; st[i].words = n; st[i].steps = h[1]; st[i].stages = h[2];
    st[i].budget = h[3]; st[i].flags = h[4]; st[i].iova_budget = iova_budget;
    st[i].args = (int32_t*)malloc(4u * (n + prefix));
    if (!st[i].args || read_stage(in, st[i].args + prefix, 4u * n)) goto invalid;
  }}
  int active = 0;
  for (int index = 0; index < (int)h[2]; ++index) {{
    int mask = 0;
    int32_t guard[3] = {{0}};
    for (unsigned i = 0; i < h[0]; ++i) {{
      int32_t* record = st[i].args + prefix + at[i];
      if (at[i] == st[i].words || record[0] != index) continue;
      if (st[i].words - at[i] < 3 || (!edges && mask)) goto invalid;
      int bit = g_placement[st[i].process].domain == CDSP1_DOMAIN_ID ? 2 : 1;
      if (mask & bit) goto invalid;
      unsigned kernel = record[1], n = record[2];
      if (kernel >= TL_SEQ_KERNELS || n > (unsigned)(st[i].words - at[i] - 3) / 3) goto invalid;
      unsigned arity = tl_seq_kernels[kernel].count;
      // Compare ids before replacing them with fds. A gang cannot admit
      // one member while the other skips the rendezvous.
      if (n != arity) {{
        if (page < 0 || n != arity + 1) goto invalid;
        int32_t* condition = record + 3 + arity * 3;
        if (condition[0] != {_WHEN} && condition[0] != {_UNLESS}) goto invalid;
        if (mask && memcmp(guard, condition, sizeof(guard))) goto invalid;
        memcpy(guard, condition, sizeof(guard));
      }} else if (guard[0]) goto invalid;
      mask |= bit;
      for (unsigned j = 0; j < n; ++j) {{
        int32_t* arg = record + 3 + j * 3;
        unsigned param = tl_seq_kernels[kernel].first + j;
        unsigned id = arg[1], offset = arg[2];
        if (j == arity || arg[0] == {_WORD}) {{
          if (page < 0 || (j < arity && !tl_seq_params[param].integer) ||
              id >= MAX_BUFFERS || id == (unsigned)page || id == (unsigned)control ||
              !g_buffers[id].ptr || g_buffers[id].fd < 0 || g_buffers[id].streamed || g_buffers[id].dma_only ||
              !(g_buffers[id].procs >> st[i].process & 1) || offset % 4 ||
              (uint64_t)offset + 4 > g_buffers[id].size) goto invalid;
          arg[1] = g_buffers[id].fd;
          continue;
        }}
        if (tl_seq_params[param].scalar) {{
          if (arg[0] != {_SCALAR} && arg[0] != {_STEP}) goto invalid;
          continue;
        }}
        if (id >= MAX_BUFFERS || id == (unsigned)page || !g_buffers[id].ptr || (in->data && g_buffers[id].streamed) || !(g_buffers[id].procs >> st[i].process & 1) ||
            (g_buffers[id].streamed && g_buffers[id].recycle != recycle) ||
            (g_buffers[id].dma_only && !tl_seq_params[param].dma_only) ||
            arg[0] != (g_buffers[id].streamed ? {_STREAMED} : {_RESIDENT}) ||
            offset % {_ALIGN} || offset > g_buffers[id].size ||
            tl_seq_params[param].bytes > g_buffers[id].size - offset) goto invalid;
        arg[1] = g_buffers[id].fd;
      }}
      at[i] += 3 + 3 * n;
    }}
    if (!mask) goto invalid;
    if (edges) plan[h[2] + index] = mask;
    active |= mask;
  }}
  for (unsigned i = 0; i < h[0]; ++i)
    if (at[i] != st[i].words) goto invalid;
  if (edges && (active != 3 || (g_buffers[control].procs & used) != (unsigned)used)) goto invalid;
  if (page >= 0) {{
    if ((g_buffers[page].procs & used) != (unsigned)used) goto invalid;
    st->schedule_page = (uint32_t*)g_buffers[page].ptr;
    memset(st->schedule_page, 0, {_SchedulePage.BYTES});
    st->schedule_page[{_SchedulePage.HEADER * _ALIGN // 4}] = {_SchedulePage.VERSION};
    for (unsigned i = 0; i < h[0]; ++i)
      if ({iface}_sync(g_handles[st[i].process], g_buffers[page].fd, 0, {_SchedulePage.BYTES}, 0) != AEE_SUCCESS)
        goto failed;
  }}
  out->control = control;
  if (edges && !in->data && reset_control(control, h[2])) goto failed;
  if ((recycle || (!edges && !independent && h[0] > 1)) && !g_turn && open_turn()) goto failed;
  for (unsigned i = 0; i < h[0]; ++i) {{
    st[i].turn = independent || h[0] == 1 ? -1 : g_turn_fd;
    if (recycle || (!independent && g_multiple_domains && h[0] > 1)) st[i].flags |= {_BOUND_TURN_WAIT};
    st[i].words += prefix;
    int32_t* dst = st[i].args;
    if (recycle) {{
      *dst++ = g_turn_fd;
      *dst++ = st[i].process;
    }}
    if (page >= 0) {{
      *dst++ = g_buffers[page].fd;
      *dst++ = st[i].process;
      *dst++ = used;
    }}
    if (edges) {{
      memcpy(dst, plan, 8u * h[2]);
      st[i].turn = g_buffers[control].fd;
      st[i].control = g_buffers[control].ptr;
      st[i].flags |= {_EDGE_SCHEDULE};
      if (g_placement[st[i].process].domain == CDSP1_DOMAIN_ID) st[i].flags |= {_SECOND_DSP};
    }}
  }}
  free(plan);
  return 0;
failed:
  free(plan);
  return {_STREAM_ERROR};
invalid:
  free(plan);
  return 1;
}}

static int serve_stages(int cli, int edges) {{
  struct stage_reader reader = {{.cli = cli}};
  struct stage_plan plan = {{0}};
  int error = read_stages(&reader, edges, 0, &plan);
  if (!error) return launch_pipeline(cli, plan.st, plan.count, 1);
  if (error == {_STREAM_ERROR}) pipeline_reply(cli, plan.st, plan.count, error);
  discard_plan(&plan);
  return 1;
}}

struct batch_item {{
  struct stage_plan plan;
  uint32_t kind;
  uint32_t lists, work_ms, wait_ms, page;
  uint32_t publish[3]; // allocation id, offset, size when there is no schedule
}};

static int read_batch_item(struct stage_reader* in, struct batch_item* item) {{
  uint32_t kind;
  if (read_stage(in, &kind, 4) || kind > {_BATCH_GROUP}) return 1;
  if (kind == {_BATCH_GROUP}) {{
    uint32_t h[4];
    if (read_stage(in, h, sizeof(h)) || h[0] < 2 || h[0] > {_MAX_LISTS} ||
        !h[1] || h[1] > {_MAX_WORK_MS} || !h[2] || h[2] > {_MAX_WAIT_MS} ||
        h[3] >= MAX_BUFFERS || !g_buffers[h[3]].dma_only || !g_buffers[h[3]].ptr ||
        g_buffers[h[3]].size != 4096 || read_stage(in, &kind, 4) || kind != {_BATCH_INDEPENDENT}) return 1;
    item->lists = h[0]; item->work_ms = h[1]; item->wait_ms = h[2]; item->page = h[3];
  }}
  item->kind = kind;
  if (kind != {_BATCH_PUBLISH})
    return read_stages(in, kind == {_BATCH_GANG},
                       kind == {_BATCH_INDEPENDENT} || kind == {_BATCH_CONTINUE}, &item->plan);
  uint32_t* v = item->publish;
  if (read_stage(in, v, sizeof(item->publish)) || v[0] >= MAX_BUFFERS) return 1;
  const struct session_buffer* b = &g_buffers[v[0]];
  return !b->ptr || b->streamed || b->dma_only || !v[2] || v[1] > b->size || v[2] > b->size - v[1];
}}

// Keep the original item numbers on the wire and in replies. Build both
// schedules before launching any work. The service never waits on a third
// caller to submit the next list.
static int group_lists(struct batch_item* items) {{
  struct session_buffer* page = &g_buffers[items->page];
  for (int lane = 0; lane < 2; ++lane) {{
    struct stage* first = &items->plan.st[lane];
    if (!(page->procs >> first->process & 1)) return 1;
    int size = 1;
    for (unsigned j = 0; j < items->lists; ++j) {{
      struct stage* part = &items[j].plan.st[lane];
      if (items[j].kind != {_BATCH_INDEPENDENT} || (j && items[j].lists) ||
          part->process != first->process || part->budget != first->budget ||
          part->words > {_MAX_SCHEDULE_WORDS} - size - 2) return 1;
      size += part->words + 2;
    }}
    int32_t* args = (int32_t*)malloc(4u * size);
    if (!args) return 1;
    int32_t* pos = args;
    *pos++ = items->wait_ms;
    for (unsigned j = 0; j < items->lists; ++j) {{
      struct stage* part = &items[j].plan.st[lane];
      *pos++ = part->words;
      *pos++ = part->stages;
      memcpy(pos, part->args, 4u * part->words);
      pos += part->words;
    }}
    free(first->args);
    first->args = args;
    first->words = size;
    first->stages = items->lists;
    first->turn = page->fd;
    first->control = page->ptr;
    first->flags = {_GROUP_LISTS} | (lane ? {_SECOND_DSP} : 0);
  }}
  return 0;
}}

// Charge the DSP span through the later arrival of each prefix, and
// dispatch, waiting and drain overhead left over to the final item.
// Return the index of the last completed or failing list.
static unsigned group_times(struct batch_item* item, int64_t elapsed, int64_t* out, int* status) {{
  uint32_t* page = (uint32_t*)g_buffers[item->page].ptr;
  dma_sync(page, 4096);
  uint32_t base = 0;
  int64_t previous = 0;
  for (unsigned j = 0; j < item->lists; ++j) {{
    const uint32_t* a = page + 64 * (j + 1);
    const uint32_t* b = a + 32;
    if (!j) base = (int32_t)(a[1] - b[1]) < 0 ? a[1] : b[1];
    if (a[0] != 1 || b[0] != 1 || j + 1 == item->lists ||
        (*status && !a[64] && !b[64])) {{
      if (!*status && (a[0] != 1 || b[0] != 1)) *status = {_STREAM_ERROR};
      out[j] = elapsed - previous;
      return j;
    }}
    uint32_t last = (int32_t)(a[2] - b[2]) > 0 ? a[2] : b[2];
    int64_t ns = (uint64_t)(last - base) * 625 / 12;
    if (ns < previous || ns > elapsed) {{
      *status = {_STREAM_ERROR};
      return j;
    }}
    out[j] = ns - previous;
    previous = ns;
  }}
  return 0;
}}

static int run_batch_item(int cli, struct batch_item* item, int limit_ms) {{
  struct stage_plan* plan = &item->plan;
  if (!plan->count) {{
    uint32_t* v = item->publish;
    // Flush every possible writer before dropping any process's stale lines.
    if (sync_buffer(v[0], v[1], v[2], 1) || sync_buffer(v[0], v[1], v[2], 0)) return {_STREAM_ERROR};
    return 0;
  }}
  if (item->lists) {{
    void* p = g_buffers[item->page].ptr;
    memset(p, 0, 4096);
    dma_sync(p, 4096);
  }}
  if (plan->control >= 0 && reset_control(plan->control, plan->st->stages)) return {_STREAM_ERROR};
  // Only independent lists have no turns, streamed arguments or gang
  // dependencies. Mark every RPC in a bounded chain, including join=False.
  if (!item->lists && limit_ms <= {_MAX_GROUP_MS} &&
      (item->kind == {_BATCH_INDEPENDENT} || item->kind == {_BATCH_CONTINUE}))
    for (int i = 0; i < plan->count; ++i)
      for (struct stage* part = &plan->st[i]; part; part = part->next)
        part->flags = {_RESIDENT_LIST};
  int count = plan->count;
  plan->count = 0; // execute_pipeline takes ownership, even on failure
  return execute_pipeline(cli, plan->st, count, 1, limit_ms);
}}

static int serve_batch(int cli) {{
  uint32_t header[3];
  if (read_full(cli, header, sizeof(header))) return 1;
  uint32_t count = header[0], bytes = header[1], limit = header[2];
  if (!count || count > {_MAX_BATCH_ITEMS} || !bytes || bytes > {_MAX_BATCH_BYTES} ||
      !limit || limit > INT32_MAX - 6000) return 1;
  uint8_t* payload = (uint8_t*)malloc(bytes);
  struct batch_item* items = (struct batch_item*)calloc(count, sizeof(*items));
  // Status, one-based failed item (zero on success), wall time, item times.
  int64_t times[3 + {_MAX_BATCH_ITEMS}] = {{0}};
  struct stage_reader reader = {{.data = payload, .left = bytes}};
  int rc = 1;
  if (!items || !payload || read_full(cli, payload, bytes)) goto done;
  for (unsigned i = 0; i < count; ++i)
    if (read_batch_item(&reader, &items[i])) goto done;
  if (reader.left) goto done;
  for (unsigned i = 0; i < count; ++i) {{
    if (items[i].lists) {{
      if (items[i].lists > count - i || items[i].work_ms + items[i].wait_ms > limit ||
          group_lists(&items[i])) goto done;
      i += items[i].lists - 1;
      continue;
    }}
    if (items[i].kind != {_BATCH_CONTINUE}) continue;
    if (i + 1 == count || items[i+1].lists || (items[i+1].kind != {_BATCH_CONTINUE} &&
                           items[i+1].kind != {_BATCH_INDEPENDENT})) goto done;
    for (int j = 0; j < 2; ++j) {{
      struct stage* here = &items[i].plan.st[j];
      here->next = &items[i+1].plan.st[j];
      if (here->process != here->next->process) goto done;
    }}
  }}
  int64_t start = tl_seq_now();
  for (unsigned i = 0; i < count; ++i) {{
    int64_t t = tl_seq_now();
    // The ARM deadline also covers dispatch and scheduling after the
    // RPC. Work and peer waiting are separate admission budgets.
    unsigned bound = items[i].lists && limit > {_MAX_GROUP_MS} ? {_MAX_GROUP_MS} : limit;
    int status = run_batch_item(cli, &items[i], bound);
    if (status < 0) goto done;
    // For each skipped join, charge wall time until both callers finished
    // that prefix. The final item includes draining the callers as usual.
    int64_t end = tl_seq_now();
    if (items[i].lists) {{
      if (end - t >= (int64_t)bound * 1000000) status = {_TURN_TIMEOUT};
      unsigned last = group_times(&items[i], end - t, times + 3 + i, &status);
      i += last;
      if (!status) continue;
      times[0] = status;
      times[1] = i + 1;
      break;
    }}
    while (items[i].kind == {_BATCH_CONTINUE}) {{
      struct stage* pair = items[i].plan.st;
      if (!pair[0].finished_ns || !pair[1].finished_ns || pair[0].failed || pair[1].failed) break;
      int64_t a = pair[0].finished_ns, b = pair[1].finished_ns;
      int64_t boundary = a > b ? a : b;
      if (boundary - t >= (int64_t)limit * 1000000) {{ status = {_TURN_TIMEOUT}; break; }}
      times[3+i++] = boundary - t;
      t = boundary;
    }}
    times[3+i] = end - t;
    if (times[3+i] >= (int64_t)limit * 1000000) status = {_TURN_TIMEOUT};
    if (status) {{
      times[0] = status;
      times[1] = i + 1;
      break;
    }}
  }}
  times[2] = tl_seq_now() - start;
  rc = write_full(cli, times, (count + 3) * sizeof(int64_t)) ||
       times[0] == {_STREAM_ERROR} || times[0] == {_TURN_TIMEOUT};
done:
  if (items) for (unsigned i = 0; i < count; ++i) discard_plan(&items[i].plan);
  free(items);
  free(payload);
  return rc;
}}

// One operation of the host; nonzero ends the connection.
#ifdef TL_AGENT_EMBEDDED
// An embedded FILL borrows storage until the next request. Finish its
// CPU stores before serving any operation (including FREE and SHUTDOWN).
static void* dma_fill;
static uint64_t dma_fill_bytes;
#endif

static int serve(int cli, unsigned char op, int* running) {{
  if (op == {_OP_CANCEL}) return 0;  // raced with the final frame
  if (op == {_OP_CLOSE}) return 1;
  if (op == {_OP_SHUTDOWN}) {{ *running = 0; return 1; }}
  if (op == {_OP_CLOSE_STREAM}) {{
    int failed = 0;
    for (int i = 0; i < MAX_BUFFERS; ++i)
      if (g_buffers[i].streamed && free_buffer(i)) failed = 1;
    reply(cli, failed, 0, 0);
    return 1;
  }}
  if (op == {_OP_BATCH}) return serve_batch(cli);
  if (op == {sequence.OP_SEQUENCE}) return tl_serve_sequence(cli);
  if (op == {_OP_RUN}) {{
    int32_t head[4];  // kernel, number of args, inline output bytes, process
    if (read_full(cli, head, sizeof(head)) || head[3] < 0 || head[3] >= g_processes) return 1;
    int32_t n = head[1];
    uint32_t out_bytes = (uint32_t)head[2];
    int32_t* args = (int32_t*)malloc(sizeof(int32_t) * 3 * (n > 0 ? n : 1));
    uint32_t in_bytes = 0;
    if (read_full(cli, args, sizeof(int32_t) * 3 * n) || read_full(cli, &in_bytes, 4)) {{ free(args); return 1; }}
    g_inputs = grow(g_inputs, &g_inputs_size, in_bytes ? in_bytes : 1);
    g_outputs = grow(g_outputs, &g_outputs_size, out_bytes ? out_bytes : 1);
    if (!g_inputs || !g_outputs) {{ free(args); return 1; }}
    if (read_full(cli, g_inputs, in_bytes)) {{ free(args); return 1; }}
    // Resident arguments name buffers; the DSP takes their fds.
    for (int i = 0; i < n; ++i) {{
      if (args[3 * i] != {_RESIDENT}) continue;
      int id = args[3 * i + 1];
      if (id >= 0 && id < MAX_BUFFERS && g_buffers[id].dma_only &&
          ((unsigned)head[0] >= TL_SEQ_KERNELS || (unsigned)i >= tl_seq_kernels[head[0]].count ||
           !tl_seq_params[tl_seq_kernels[head[0]].first + i].dma_only)) {{ free(args); return 1; }}
      args[3 * i + 1] = (id >= 0 && id < MAX_BUFFERS && g_buffers[id].ptr && (g_buffers[id].procs >> head[3] & 1)) ? g_buffers[id].fd : -1;
    }}
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int e = {iface}_run(g_handles[head[3]], head[0], args, 3 * n, g_inputs, (int)in_bytes, g_outputs, (int)out_bytes);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    g_last_run_ns = (int64_t)(t1.tv_sec - t0.tv_sec) * 1000000000 + (t1.tv_nsec - t0.tv_nsec);
    free(args);
    // 0, a kernel's TL_ERR_* status, or 255 for another error.
    unsigned char status = e == AEE_SUCCESS ? 0 : (e > {fastrpc.KERNEL_STATUS_BASE:#x} && e < {fastrpc.KERNEL_STATUS_BASE + 255:#x}) ? (unsigned char)(e - {fastrpc.KERNEL_STATUS_BASE:#x}) : 255;
    return reply(cli, status, g_outputs, status == 0 ? out_bytes : 0);
  }}
  if (op == {_OP_TIMING}) return write_full(cli, &g_last_run_ns, 8);
  if (op == {_OP_WORKER_CAPACITY} || op == {_OP_PROCESS_CAPACITY}) {{
    int32_t p = 0, workers = 0;
    if (op == {_OP_PROCESS_CAPACITY} && read_full(cli, &p, 4)) return 1;
    if (p < 0 || p >= g_processes || {iface}_worker_capacity(g_handles[p], &workers) != AEE_SUCCESS || workers < 1)
      workers = 0;
    return write_full(cli, &workers, 4);
  }}
  if (op == {_OP_PIPELINE} && g_multiple_domains) return 1; // mixed sessions use grouped schedules
  if (op == {_OP_PIPELINE}) {{
    int32_t head[2];  // stages, steps
    if (read_full(cli, head, sizeof(head)) || head[0] < 1 || head[0] > g_processes) return 1;
    struct stage st[MAX_PROCESSES] = {{0}};
    int ok = 1, read = 0;
    for (int i = 0; i < head[0]; ++i, ++read) {{
      int32_t sh[3];  // kernel, process, number of args
      st[i].args = 0;
      if (read_full(cli, sh, sizeof(sh)) || sh[1] < 0 || sh[1] >= g_processes || sh[2] < 0) break;
      st[i].kernel = sh[0]; st[i].process = sh[1]; st[i].n = sh[2];
      st[i].steps = head[1]; st[i].index = i; st[i].stages = head[0];
      st[i].turn = head[0] > 1 ? g_turn_fd : -1;
      st[i].args = (int32_t*)malloc(sizeof(int32_t) * 3 * (sh[2] > 0 ? sh[2] : 1));
      if (!st[i].args || read_full(cli, st[i].args, sizeof(int32_t) * 3 * sh[2])) {{ ++read; break; }}
      // Resident arguments name buffers the stage's process maps; the DSP takes their fds.
      for (int j = 0; j < sh[2]; ++j) {{
        int kind = st[i].args[3 * j];
        if (kind == {_SCALAR} || kind == {_STEP}) continue;
        if (kind != {_RESIDENT}) {{
          for (int k = 0; k <= i; ++k) free(st[k].args);
          return 1;
        }}
        int id = st[i].args[3 * j + 1];
        int mapped = id >= 0 && id < MAX_BUFFERS && g_buffers[id].ptr && (g_buffers[id].procs >> sh[1] & 1);
        if (mapped && g_buffers[id].dma_only)
          mapped = (unsigned)sh[0] < TL_SEQ_KERNELS && (unsigned)j < tl_seq_kernels[sh[0]].count &&
                   tl_seq_params[tl_seq_kernels[sh[0]].first + j].dma_only;
        ok = ok && mapped;
        st[i].args[3 * j + 1] = mapped ? g_buffers[id].fd : -1;
      }}
    }}
    if (read < head[0]) {{
      for (int i = 0; i < read; ++i) free(st[i].args);
      return 1;
    }}
    return launch_pipeline(cli, st, head[0], ok);
  }}
  if (op == {_OP_ALLOC} || op == {_OP_DMA_ALLOC} || op == {_OP_STREAM} || op == {_OP_IOVA_STREAM}) {{
    int recycle = op == {_OP_IOVA_STREAM};
    int dma_only = op == {_OP_DMA_ALLOC};
    int streamed = op != {_OP_ALLOC} && !dma_only;
    uint8_t writable = 0;
    uint64_t size = 0; uint32_t procs = 0;
    if (read_full(cli, &size, 8) || read_full(cli, &procs, 4)) return 1;
    if (streamed && (read_full(cli, &writable, 1) || writable > 1)) return 1;
    int32_t id = -1;
    if (dma_only && (size % 128 || !dma_line_size() || dma_line_size() > 128))
      return write_full(cli, &id, 4);
    // rpcmem_alloc takes int; validate before narrowing or zeroing its result.
    if (size == 0 || size >= (UINT64_C(1) << 31)) return write_full(cli, &id, 4);
    for (int i = 0; i < MAX_BUFFERS; ++i) if (!g_buffers[i].ptr) {{ id = i; break; }}
    if (id >= 0) {{
      uint8_t* p = (uint8_t*)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, dma_only ? RPCMEM_DEFAULT_FLAGS : RPCMEM_FLAG_UNCACHED, (int)size);
      int fd = p ? rpcmem_to_fd(p) : -1;
      struct session_buffer* b = &g_buffers[id];
      b->ptr = p; b->fd = fd; b->size = size; b->procs = 0;
      b->streamed = streamed; b->recycle = recycle; b->dma_only = dma_only;
      int ok = p && fd >= 0 && procs && (!dma_only || !((uintptr_t)p % 128));
      for (int q = 0; ok && q < g_processes; ++q) {{
        if (!(procs >> q & 1)) continue;
        if (!recycle && fastrpc_mmap(g_domains[q], fd, p, 0, size,
                                    streamed ? FASTRPC_MAP_FD_DELAYED : FASTRPC_MAP_FD)) break;
        // release is idempotent for a missing descriptor. Include this PD
        // even if the stream RPC registered it but lost its reply.
        b->procs |= 1u << q;
        if (streamed) ok = {iface}_stream(g_handles[q], fd, (uint32_t)size, writable) == AEE_SUCCESS;
      }}
      if (!ok || b->procs != procs) {{
        if (free_buffer(id)) {{
          id = {_ROLLBACK_ERROR};
          write_full(cli, &id, 4);
          return 1;
        }}
        id = -1;
      }} else {{
        memset(p, 0, size);
        if (dma_only) dma_sync(p, size);
        ++b->generation;
      }}
    }}
    return write_full(cli, &id, 4);
  }}
  if (op == {_OP_STAGES} || op == {_OP_EDGES}) return serve_stages(cli, op == {_OP_EDGES});
  if (op == {_OP_FREE} || op == {_OP_FREE_STREAM}) {{
    int32_t id;
    if (read_full(cli, &id, 4) || id < 0 || id >= MAX_BUFFERS || !g_buffers[id].ptr ||
        g_buffers[id].streamed != (op == {_OP_FREE_STREAM})) return 1;
    int failed = free_buffer(id) != 0;
    if (op == {_OP_FREE_STREAM} && reply(cli, failed, 0, 0)) return 1;
    return failed;
  }}
  int access = op == {_OP_WRITE} || op == {_OP_READ} || op == {_OP_LOAD};
#ifdef TL_AGENT_EMBEDDED
  access |= op == {_OP_FILL} || op == {_OP_INSPECT};
#endif
  if (access) {{
    int32_t id; uint64_t offset, size;
    if (read_full(cli, &id, 4) || read_full(cli, &offset, 8) || read_full(cli, &size, 8)) return 1;
    int ok = id >= 0 && id < MAX_BUFFERS && g_buffers[id].ptr && offset <= g_buffers[id].size && size <= g_buffers[id].size - offset;
#ifdef TL_AGENT_EMBEDDED
    // Only the local client can borrow a resident address. It keeps the
    // session busy until it finishes reading or writing, including against close.
    if (op == {_OP_FILL} || op == {_OP_INSPECT}) {{
      if (!ok || g_buffers[id].streamed) return reply(cli, 1, NULL, 0);
      // A full-line overwrite needs no read of the previous contents.
      int overwrite = g_buffers[id].dma_only && op == {_OP_FILL} && !(offset % 128) && !(size % 128);
      if (!overwrite && sync_buffer(id, offset, size, op == {_OP_INSPECT}))
        return reply(cli, 1, NULL, 0);
      void* address = (char*)g_buffers[id].ptr + offset;
      if (op == {_OP_FILL} && g_buffers[id].dma_only) {{
        dma_fill = address;
        dma_fill_bytes = size;
      }}
      return reply(cli, 0, &address, sizeof(address));
    }}
#endif
    if (op == {_OP_LOAD}) {{
      // The file's bytes from `start` on into the `size` bytes at `offset`,
      // as many as it has: the start, the path's length and the path follow.
      uint64_t start; uint32_t n;
      char path[1024];
      if (read_full(cli, &start, 8) || read_full(cli, &n, 4) || n >= sizeof(path) || read_full(cli, path, n)) return 1;
      path[n] = 0;
      int64_t got = -1;
      FILE* f = ok ? fopen(path, "rb") : 0;
      if (f) {{
        if (fseeko(f, (off_t)start, SEEK_SET) == 0 && sync_buffer(id, offset, size, 0) == AEE_SUCCESS) {{
          got = (int64_t)fread(g_buffers[id].ptr + offset, 1, size, f);
          if (g_buffers[id].dma_only) dma_sync(g_buffers[id].ptr + offset, size);
        }}
        fclose(f);
      }}
      return write_full(cli, &got, 8);
    }}
    if (op == {_OP_WRITE}) {{
      // The bytes come either way, so the wire stays in step.
      if (ok) ok = sync_buffer(id, offset, size, 0) == AEE_SUCCESS;
      uint8_t* dst = ok ? g_buffers[id].ptr + offset : 0;
      uint8_t chunk[65536];
      for (uint64_t done = 0; done < size;) {{
        uint64_t n = size - done < sizeof(chunk) ? size - done : sizeof(chunk);
        if (read_full(cli, dst ? dst + done : chunk, n)) return 1;
        done += n;
      }}
      if (ok && g_buffers[id].dma_only) dma_sync(dst, size);
      unsigned char status = ok ? 0 : 1;
      return write_full(cli, &status, 1);
    }}
    if (ok) ok = sync_buffer(id, offset, size, 1) == AEE_SUCCESS;
    return reply(cli, ok ? 0 : 1, ok ? g_buffers[id].ptr + offset : 0, ok ? size : 0);
  }}
  return 1;
}}

// Keep default sessions usable without the optional per-handle control.
#pragma weak remote_handle64_control
static int set_pm_qos(int p, int enable) {{
  struct remote_rpc_control_latency request = {{enable ? RPC_PM_QOS : RPC_DISABLE_QOS, enable ? 100u : 0u}};
  if (!remote_handle64_control) {{
    fprintf(stderr, "FastRPC PM QoS needs remote_handle64_control\\n");
    return -1;
  }}
  int status = remote_handle64_control(g_handles[p], DSPRPC_CONTROL_LATENCY, &request, sizeof(request));
  if (status) fprintf(stderr, "process %d PM QoS %s failed: 0x%x\\n", p, enable ? "enable" : "disable", status);
  return status;
}}

// Serve one client until it disconnects or shuts the session down.
static void serve_connection(int cli) {{
  int running = 1;
  for (;;) {{
    unsigned char op;
    int closed = read_full(cli, &op, 1);
#ifdef TL_AGENT_EMBEDDED
    if (dma_fill) {{
      dma_sync(dma_fill, dma_fill_bytes);
      dma_fill = NULL;
    }}
#endif
    if (closed || serve(cli, op, &running)) break;
  }}
  if (stop_callers()) abandon_calls(cli);
  close(cli);
}}

// Open every process, and the turn word they share. 0 when all are open.
static int open_session(int* opened, int* voted, int pm_qos) {{
  *opened = *voted = 0;
  while (*opened < g_processes && !open_process(*opened)) ++*opened;
  if (*opened != g_processes) return 1;
  if (pm_qos) {{
    while (*voted < *opened && !set_pm_qos(*voted, 1)) ++*voted;
    if (*voted != *opened) return 1;
  }}
  return g_processes == 1 || g_multiple_domains || open_turn() == 0 ? 0 : 1;
}}

// Release everything, also after an open that failed. Returns the exit status.
static int close_session(int opened, int voted, int result) {{
  for (int i = 0; i < MAX_BUFFERS; ++i)
    if (free_buffer(i)) result = 1;
  if (g_inputs) rpcmem_free(g_inputs);
  if (g_outputs) rpcmem_free(g_outputs);
  if (g_turn) {{
    int failed = 0;
    for (int p = 0; p < g_turn_mapped; ++p)
      if ({iface}_release(g_handles[p], g_turn_fd) ||
          fastrpc_munmap(g_domains[p], g_turn_fd, g_turn, TURN_BYTES)) failed = 1;
    if (failed) result = 1;
    else rpcmem_free(g_turn);
  }}
  int close_status = 0;
  for (int p = 0; p < voted; ++p)
    if (set_pm_qos(p, 0)) result = 1;
  for (int p = 0; p < opened; ++p) {{
    int status = {iface}_close(g_handles[p]);
    if (status) {{
      fprintf(stderr, "process %d close failed: 0x%x\\n", p, status);
      if (!close_status) close_status = status;
    }}
  }}
  return close_status ? 1 : result;
}}

#ifdef TL_AGENT_EMBEDDED
// The state above holds one session. A clean close allows another, storage
// that could not be released does not: only process exit reclaims it.
static int g_embedded;  // 0 free, 1 open, 2 unusable

// Opens the processes and serves requests on the connected fd until it closes
// or a shutdown. Closes fd in every case. Returns main's status, or
// {AGENT_IN_USE} while another session is open, {AGENT_UNUSABLE} after one that did not close cleanly.
int tl_agent_serve(int fd, int processes, const char* domains, int pm_qos) {{
  int unused = 0;
  if (!__atomic_compare_exchange_n(&g_embedded, &unused, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE)) {{
    close(fd);
    return unused == 1 ? {AGENT_IN_USE} : {AGENT_UNUSABLE};
  }}
  // The caller keeps its signal dispositions. Block signals on this thread and
  // the ones it starts: the caller's handlers must not interrupt a transfer,
  // and writing to a client that left must not raise SIGPIPE.
  sigset_t blocked, previous, pending;
  sigfillset(&blocked);
  const int faults[] = {{SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGTRAP, SIGABRT, SIGSYS}};
  for (unsigned i = 0; i < sizeof(faults) / sizeof(*faults); ++i) sigdelset(&blocked, faults[i]);
  pthread_sigmask(SIG_BLOCK, &blocked, &previous);
  sigpending(&pending);
  int had_sigpipe = sigismember(&pending, SIGPIPE);
  memset(g_handles, 0, sizeof(g_handles));
  memset(g_domains, 0, sizeof(g_domains));
  memset(g_placement, 0, sizeof(g_placement));
  memset(g_buffers, 0, sizeof(g_buffers));
  g_processes = g_multiple_domains = 0;
  g_turn = g_inputs = g_outputs = 0;
  g_turn_fd = -1;
  g_turn_mapped = 0;
  g_inputs_size = g_outputs_size = 0;
  g_last_run_ns = 0;
  configure_service();
  int opened = 0, result = 1;
  if (configure_processes(processes, domains)) {{
    close(fd);
    __atomic_store_n(&g_embedded, 0, __ATOMIC_RELEASE);
  }} else {{
    int voted;
    int failed = open_session(&opened, &voted, pm_qos);
    if (failed) close(fd);  // before a slow teardown, the client is waiting
    else serve_connection(fd);
    // A failed open is not a failed release.
    int status = close_session(opened, voted, 0);
    result = failed || status;
    __atomic_store_n(&g_embedded, status ? 2 : 0, __ATOMIC_RELEASE);
  }}
  sigpending(&pending);
  if (!had_sigpipe && sigismember(&pending, SIGPIPE)) {{
    // Discard ours before the caller's mask returns.
    sigset_t sigpipe;
    sigemptyset(&sigpipe);
    sigaddset(&sigpipe, SIGPIPE);
    sigtimedwait(&sigpipe, NULL, &(const struct timespec){{0, 0}});
  }}
  pthread_sigmask(SIG_SETMASK, &previous, NULL);
  return result;
}}
#else
static int serve_session(int port, int connect_timeout_ms) {{
  int srv = socket(AF_INET, SOCK_STREAM, 0);
  int opt = 1; setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  struct sockaddr_in addr; memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET; addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); addr.sin_port = htons((unsigned short)port);
  if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) < 0) {{ perror("bind"); close(srv); return 2; }}
  socklen_t len = sizeof(addr);
  getsockname(srv, (struct sockaddr*)&addr, &len);
  listen(srv, 1);
  printf("AGENT_READY port=%d\\n", ntohs(addr.sin_port)); fflush(stdout);
  // One control connection owns this Session. Its EOF also handles legacy
  // adbd, which may keep the shell's stdin open after the host disappears.
  // During a dynamic call the service thread also watches for EOF.
  struct pollfd incoming = {{srv, POLLIN, 0}};
  int cli = poll(&incoming, 1, connect_timeout_ms) > 0 && (incoming.revents & POLLIN) ? accept(srv, 0, 0) : -1;
  close(srv);
  if (cli >= 0) {{
    setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
    serve_connection(cli);
  }}
  return 0;
}}

int main(int argc, char** argv) {{
  configure_service();
  // A lost release acknowledgement must still reach the PD close loop.
  signal(SIGPIPE, SIG_IGN);
  // The port to listen on, 0 for one the kernel picks, which it reports.
  int port = argc > 1 ? atoi(argv[1]) : 0;
  int connect_timeout_ms = argc > 4 ? atoi(argv[4]) : 30000;
  if (connect_timeout_ms <= 0 || configure_processes(argc > 2 ? atoi(argv[2]) : 1, argc > 3 ? argv[3] : 0))
    return 1;
  int opened, voted, result = 1;
  int pm_qos = argc > 5 && !strcmp(argv[5], "pm");
  if (!open_session(&opened, &voted, pm_qos)) result = serve_session(port, connect_timeout_ms);
  return close_session(opened, voted, result);
}}
#endif
"""


def write_project(workdir: str, kernels: Sequence[tuple[str, str, list]], *, isolate_imports: bool = False) -> tuple[str, str]:
    """Write the session's FastRPC project; returns (project_dir, iface)."""
    from tilelang.env import TILELANG_TEMPLATE_PATH

    digest = hashlib.sha256("\0".join(source for _, source, _ in kernels).encode())
    if isolate_imports:
        digest.update(b"\0isolated imports")
    iface = f"tl_session_{digest.hexdigest()[:10]}"
    os.makedirs(workdir, exist_ok=True)
    external = {}
    units = {}
    if isolate_imports and len(kernels) > 1:
        for i, (name, source, plans) in enumerate(kernels):
            preamble, imported, _ = source.partition("\n// TL_HEXAGON_IMPORTED_SOURCE\n")
            if imported:
                # The dispatcher's open/close still sees the union of the generated
                # resource declarations. Each compiler invocation owns its C imports.
                external[i] = preamble + "\n"
                # An included header could redefine the backend's resource flags.
                # Let the preprocessor catch a mismatch with the dispatcher's policy.
                flags = ("TL_HEXAGON_USES_VTCM", "TL_HEXAGON_USES_HMX", "TL_HEXAGON_USES_COOPERATIVE")
                declarations = preamble.splitlines()
                changed = " || ".join(f"!defined({flag})" if f"#define {flag} 1" in declarations else f"defined({flag})" for flag in flags)
                units[f"{iface}_kernel_{i}.cc"] = (
                    f"#define TL_HEXAGON_SEPARATE_KERNELS 1\n{_skel_headers(iface)}\n#define {name} tl_session_kernel_{i}\n{source}\n#undef {name}\n"
                    f'#if {changed}\n#error "Imported source changed the generated Hexagon resource requirements"\n#endif\n'
                    f'extern "C" __attribute__((visibility("hidden"))) int tl_session_external_{i}(void** a) {{\n'
                    f"  (void)a; return tl_session_kernel_{i}({_kernel_args(plans)});\n}}\n"
                )
    files = {
        f"{iface}.idl": gen_idl(iface),
        f"{iface}_dsp.cc": gen_dsp(iface, kernels, external),
        f"{iface}_agent.c": gen_agent(iface, kernels),
        "CMakeLists.txt": fastrpc.gen_cmake(iface, TILELANG_TEMPLATE_PATH, agent=True, kernel_files=units),
        **units,
    }
    for fn, content in files.items():
        with open(os.path.join(workdir, fn), "w") as f:
            f.write(content)
    return workdir, iface


# ---------------------------------------------------------------------------
# The host side.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Param:
    """A named scalar of a request template (:mod:`.package`), filled in when the
    request is sent. Only an offline Session's programs accept it."""

    name: str


class _Step:
    """Session.STEP: a pipeline stage's step index, an argument; plus `first`
    (``Session.STEP + first``)."""

    def __init__(self, first: int | Param = 0):
        self.first = first

    def __add__(self, first: int | Param) -> _Step:
        if isinstance(first, Param) or isinstance(self.first, Param):
            if self.first != 0:
                raise ValueError("Session.STEP + Param(name) takes no other offset")
            return _Step(first)
        return _Step(self.first + int(first))

    def __repr__(self) -> str:
        return f"Session.STEP + {self.first}" if self.first else "Session.STEP"


@dataclass
class _BufferAllocation:
    id: int
    nbytes: int
    generation: int
    alive: bool = True
    processes: tuple = (0,)
    streamed: bool = False
    writable: bool = False
    dma_only: bool = False


@dataclass
class DeviceBuffer:
    """``nbytes`` of device memory of a :class:`Session`, from ``offset``."""

    session: Session
    id: int
    nbytes: int
    offset: int = 0
    processes: tuple = (0,)  # the DSP processes it is mapped into
    _allocation: _BufferAllocation | None = None

    @property
    def streamed(self) -> bool:
        """Whether this allocation uses temporary DSP addresses."""
        return self._live_allocation().streamed

    @property
    def dma_only(self) -> bool:
        """Whether all DSP accesses to this allocation must use DMA."""
        return self._live_allocation().dma_only

    def _live_allocation(self) -> _BufferAllocation:
        allocation = self._allocation
        if (
            allocation is None
            or not allocation.alive
            or allocation.id != self.id
            or allocation.processes != self.processes
            or getattr(self.session, "_closed", True)
            or getattr(self.session, "_allocations", {}).get(self.id) is not allocation
        ):
            raise ValueError("the resident buffer allocation is no longer live")
        if self.offset < 0 or self.nbytes < 0 or self.offset > allocation.nbytes or self.nbytes > allocation.nbytes - self.offset:
            raise ValueError("the resident buffer view is outside its allocation")
        if allocation.dma_only and (self.offset % _ALIGN or self.nbytes % _ALIGN):
            raise ValueError("dma_only requires whole 128-byte lines")
        return allocation

    def at(self, offset: int, nbytes: int | None = None) -> DeviceBuffer:
        """The bytes from ``offset`` on, as an argument: a register boundary."""
        allocation = self._live_allocation()
        if offset % _ALIGN:
            raise ValueError(f"a resident argument starts on a {_ALIGN}-byte boundary, not at {offset}")
        n = self.nbytes - offset if nbytes is None else nbytes
        if offset < 0 or n < 0 or offset + n > self.nbytes:
            raise ValueError(f"bytes [{offset}, {offset + n}) are not in a buffer of {self.nbytes}")
        if allocation.dma_only and n % _ALIGN:
            raise ValueError("dma_only requires whole 128-byte lines")
        return DeviceBuffer(self.session, self.id, n, self.offset + offset, self.processes, allocation)

    def write(self, data, offset: int = 0) -> None:
        """Write a tensor's (or a byte string's) bytes at ``offset``."""
        self._live_allocation()
        raw = byte_buffer(data)
        if offset < 0 or offset + len(raw) > self.nbytes:
            raise ValueError(f"{len(raw)} bytes at {offset} overrun a buffer of {self.nbytes}")
        self.session._write(self.id, self.offset + offset, raw)

    def read(self, nbytes: int | None = None, offset: int = 0) -> bytes:
        self._live_allocation()
        n = self.nbytes - offset if nbytes is None else nbytes
        if offset < 0 or n < 0 or offset > self.nbytes or n > self.nbytes - offset:
            raise ValueError("read range is outside its resident buffer view")
        return self.session._read(self.id, self.offset + offset, n)

    def load(self, device_path: str, start: int = 0) -> int:
        """Read the file at ``device_path`` on the device, from byte ``start``
        on, into the buffer: as many bytes as the buffer holds, or as the file
        has past ``start``. Returns how many it read."""
        self._live_allocation()
        return self.session._load(self.id, self.offset, self.nbytes, device_path, start)

    def free(self) -> None:
        self.session._free(self.id, self._live_allocation())


class SessionKernel:
    """A kernel of a :class:`Session`, called like a compiled kernel."""

    def __init__(self, session: Session, index: int, name: str, params, out_idx):
        self.session = session
        self.index = index
        self.name = name
        self.params = list(params)
        n = len(self.params)
        self.out_idx = [i if i >= 0 else n + i for i in out_idx]
        self._writable = ()  # Set by JIT adapters with lowered parameter access metadata.
        self._dma_only = frozenset()
        self._readonly = frozenset()
        self.plans = fastrpc._plan(self.params, [])

    def __call__(self, *args, process: int = 0):
        """``args`` fill the parameters outside ``out_idx`` in order, and the
        ``out_idx`` ones come back as tensors, in ``out_idx`` order (one
        output alone, not in a list). Passing every parameter instead
        decides each one: an ``out_idx`` parameter given a DeviceBuffer is
        written there, one given None comes back. The kernel runs on DSP
        process ``process`` of the session."""
        if not 0 <= process < self.session.processes:
            raise ValueError(f"{self.name} runs on one of processes 0 to {self.session.processes - 1}, not {process}")
        if len(args) == len(self.params):
            given = list(args)
        elif len(args) == len(self.params) - len(self.out_idx):
            it = iter(args)
            given = [None if i in self.out_idx else next(it) for i in range(len(self.params))]
        else:
            raise TypeError(
                f"{self.name} takes {len(self.params) - len(self.out_idx)} arguments (or all {len(self.params)}), got {len(args)}"
            )
        return self.session._run(self, given, process)


@functools.cache
def _compiler_stamp() -> str:
    """What a kernel's lowering depends on besides the kernel: tilelang's
    version and native libraries (as the kernel cache stamps them), and its
    Python sources, where operators such as the GEMMs lower."""
    import tilelang
    from tilelang.cache.kernel_cache import KernelCache

    digest = hashlib.sha256(f"{tilelang.__version__}|{KernelCache._get_tilelang_lib_stamp()}".encode())
    root = os.path.dirname(os.path.abspath(tilelang.__file__))
    for path, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".py"):
                digest.update(os.path.relpath(os.path.join(path, name), root).encode() + b"\0")
                with open(os.path.join(path, name), "rb") as f:
                    digest.update(f.read())
    return digest.hexdigest()


def _lower(func, target, configs: dict) -> tuple[str, str]:
    """The name and the source of a kernel lowered under `configs`, from the
    cache when it holds them: a megakernel lowers in about a minute, its key
    takes a fraction of a second (its script, the target, the configs and
    the compiler)."""
    import tilelang
    from tilelang import tvm
    from tilelang.env import env

    path = None
    if env.is_cache_enabled():
        key = hashlib.sha256()
        for part in (func.script(show_meta=True), str(target), json.dumps(configs, sort_keys=True, default=str), _compiler_stamp()):
            key.update(part.encode() + b"\0")
        path = os.path.join(env.TILELANG_CACHE_DIR, "hexagon_lowered", key.hexdigest() + ".json")
        with contextlib.suppress(OSError, ValueError, KeyError):
            with open(path) as f:
                entry = json.load(f)
            source = entry["source"]
            if entry.get("source_digest") == hashlib.sha256(source.encode()).hexdigest():
                source = _GeneratedSource(source)
                source.readonly = frozenset(entry["readonly"])
            return entry["name"], source
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3, config=configs):
        art = tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False)
    source = _GeneratedSource(art.kernel_source)
    attrs = single_device_kernel(art.device_mod).attrs
    source.readonly = frozenset(map(int, attrs.get("tl.readonly_param_indices", ())))
    name = str(attrs["global_symbol"])
    if path is not None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{uuid.uuid4().hex}.tmp"
        staging = open(tmp, "x")  # noqa: SIM115
        try:
            with staging as f:
                json.dump(
                    {
                        "name": name,
                        "source": source,
                        "readonly": sorted(source.readonly),
                        "source_digest": hashlib.sha256(source.encode()).hexdigest(),
                    },
                    f,
                )
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise
    return name, source


def _dma_only_indices(func):
    from tilelang import tvm

    # Codegen has checked these declarations. Keep their parameter
    # indices even on a cache hit. Handwritten sources have no proof.
    declared = set()

    def collect_dma(node):
        if isinstance(node, tvm.tirx.SBlock) and "tl.hexagon_dma_only" in node.annotations:
            declared.update(node.annotations["tl.hexagon_dma_only"])
        return isinstance(node, tvm.tirx.Stmt)

    tvm.tirx.stmt_functor.pre_order_visit(func.body, collect_dma)
    return frozenset(i for i, p in enumerate(func.params) if p in func.buffer_map and func.buffer_map[p].data in declared)


def lower_kernels(kernels, target="hexagon") -> list[tuple[str, str, list, list]]:
    """The (name, source, params, out_idx) of each (prim_func, out_idx) pair,
    each lowered under its own pass configs (``T.annotate_pass_configs``), as
    ``tilelang.compile`` lowers it. Lowered sources are cached on disk
    (``$TILELANG_CACHE_DIR/hexagon_lowered``), as built skels are."""
    from tilelang import tvm
    from tilelang.backend.target import determine_target
    from tilelang.engine.lower import extrac_params

    # Callers can embed these sources together in one translation unit. Keep
    # the conservative queue policy when any import can change another kernel's
    # private queue macros, including in older unmarked sources.
    kernels = list(kernels)
    imports_c = False

    def check_import(node):
        nonlocal imports_c
        if isinstance(node, tvm.tirx.AttrStmt):
            imports_c |= node.attr_key == "pragma_import_c"
        elif isinstance(node, tvm.tirx.SBlock):
            imports_c |= "pragma_import_c" in node.annotations
        # Imported C is attached to a statement. Skip arithmetic subtrees.
        return not imports_c and isinstance(node, tvm.tirx.Stmt)

    for func, _ in kernels:
        tvm.tirx.stmt_functor.pre_order_visit(func.body, check_import)
        if imports_c:
            break
    target = determine_target(target, return_object=True)
    lowered = []
    for func, out_idx in kernels:
        configs = dict(func.attrs["tilelang_pass_configs"]) if func.attrs and "tilelang_pass_configs" in func.attrs else {}
        if imports_c:
            configs["tl.hexagon_disable_dma_load_only"] = True
        name, source = _lower(func, target, configs)
        if isinstance(source, _GeneratedSource):
            source.dma_only_indices = _dma_only_indices(func)
        out = list(out_idx) if isinstance(out_idx, (list, tuple)) else ([] if out_idx is None else [out_idx])
        lowered.append((name, source, extrac_params(func), out))
    return lowered


class PipelineEvent(NamedTuple):
    """One emission, with zero-based process, step and global stage indices."""

    process: int
    step: int
    stage: int
    tag: int
    value: int


class PipelineBatchResult(NamedTuple):
    """Device monotonic nanoseconds per joined item and across the entire batch."""

    item_ns: tuple[int, ...]
    board_wall_ns: int


class PipelineResult(NamedTuple):
    """Completed steps, a stop bound, and whether the agent observed cancellation."""

    steps: int
    stopped: bool
    cancelled: bool = False


@dataclass
class _PipelineStage:
    """One process's work at a global stage index."""

    index: int
    kernel: int
    process: int
    streamed: dict[int, int]  # allocation id -> full fd length
    words: list[int]
    word_ids: tuple[int, ...] = ()


class _PipelineRequest(NamedTuple):
    """One encoded pipeline call, and what reading its reply takes."""

    wire: bytes
    steps: int
    groups: dict[int, list[_PipelineStage]]
    grouped: bool
    dynamic: bool
    bounded: bool  # the agent bounds the call, so a timeout is not the socket's
    temporary: DeviceBuffer | None  # the control buffer allocated for this call


class _RunRequest(NamedTuple):
    """One encoded kernel call, and where its inline outputs come back."""

    wire: bytes
    out_bytes: int
    outputs: list[tuple[int, int]]  # (parameter, offset in the reply)
    writebacks: dict[int, int]


def _adjacent_allocations(stages, i, steps):
    following = stages[(i + 1) % len(stages)].streamed if steps > 1 or i + 1 < len(stages) else {}
    return (stages[i].streamed | following).values()


def _check_iova_budget(groups, domains, steps, budget):
    # All pending releases are acknowledged before another grant. Thus
    # pending + live cannot exceed the adjacent union, even with prefetch.
    # Different PDs may retain mappings across turns. Charge their peaks
    # together within each domain, including duplicate fd registrations.
    totals = {}
    for p, stages in groups.items():
        peak = 0
        for i in range(len(stages)):
            size = sum((n + 4095) & ~4095 for n in _adjacent_allocations(stages, i, steps))
            peak = max(peak, size)
        domain = domains[p]
        totals[domain] = totals.get(domain, 0) + peak
        if totals[domain] > budget:
            raise ValueError(f"domain {domain} needs {totals[domain]} streamed IOVA bytes, iova_budget is {budget}")


def _stage_schedule(process: int, local: list[_PipelineStage], steps: int, budget: int) -> bytes:
    """Check adjacent unions, including the wrap only when another step follows."""
    schedule = []
    for j, stage in enumerate(local):
        size = sum(_adjacent_allocations(local, j, steps))
        if size > budget:
            raise ValueError(f"process {process} stage {stage.index} and its successor need {size} streamed bytes, budget {budget}")
        schedule.extend((stage.index, stage.kernel, len(stage.words) // 3, *stage.words))
        if len(schedule) > _MAX_SCHEDULE_WORDS:
            raise ValueError("pipeline schedule exceeds 1 MiB per process")
    return struct.pack(f"<ii{len(schedule)}i", process, len(schedule), *schedule)


# Set while package.offline() is active: Session's constructors then open its
# session class, and device_worker_capacity answers from its settings.
_offline = None


class Session:
    """Kernels sharing one agent and its resident buffers.

    A session runs on ``processes`` DSP processes (user PDs), each with its own
    4 GB of addresses, so that a model larger than one process's addresses can
    spread over several. Every process loads the session's kernels; a buffer is
    registered in the processes it names, and a kernel runs on the process it is
    called on. The processes take turns at VTCM and HMX: a run takes them and
    gives them back when it ends, using upstream cached contexts. This does not
    preempt a running kernel. Each process caches its own lines of a
    buffer, so data one process's kernel writes reaches another's only by DMA
    (``T.annotate_dma_only``); by default host access synchronizes every
    process that maps the buffer. A pipeline (:meth:`pipeline`) runs steps of kernels
    on several processes with one FastRPC call each, the processes taking
    their turns on the DSP. Calls on one Session must be serialized, including
    buffer operations, pipeline and run_sequence.

    All processes use ``domain`` by default. On the SA8650 Linux BSP,
    ``domains=[3, 4]`` places two processes on separate cDSPs in one agent.
    Ordinary stages take strict turns. Gang stages run concurrently on
    different domains and rings can overlap successive steps."""

    streamed_budget = _DEFAULT_STREAMED_BUDGET
    iova_budget = _DEFAULT_IOVA_BUDGET
    _recycle_iova = False
    prefetch = True
    _multiple_domains = False
    _schedule_id: int | None = None
    _rpc_pm_qos = False

    def __new__(cls, *args, **kwargs):
        return super().__new__(_offline.session_class(cls) if _offline is not None else cls)

    # This limit applies independently to each FastRPC domain.
    MAX_PROCESSES = _PROCESSES_PER_DOMAIN

    @classmethod
    def _placement(cls, processes, domain, domains) -> tuple[int, ...]:
        """Resolve and validate placement before lowering or building."""
        from .config import check_domain, domain_id, hlos

        if isinstance(processes, bool) or not isinstance(processes, int) or not 1 <= processes <= 2 * cls.MAX_PROCESSES:
            raise ValueError(f"a session runs on 1 to {cls.MAX_PROCESSES} DSP processes per domain, got {processes}")
        if domains is None:
            placement = (domain_id() if domain is None else check_domain(domain),) * processes
        else:
            if domain is not None:
                raise ValueError("specify either domain or domains")
            if not isinstance(domains, (list, tuple)) or len(domains) != processes:
                raise ValueError(f"domains must list one domain per process, expected {processes}")
            placement = tuple(check_domain(d, f"domains[{p}]") for p, d in enumerate(domains))
        unique = set(placement)
        for d in unique:
            if placement.count(d) > cls.MAX_PROCESSES:
                raise ValueError(f"a session runs on 1 to {cls.MAX_PROCESSES} DSP processes per domain, got {placement.count(d)} on {d}")
        if len(unique) > 1 and unique != {3, 4}:
            raise ValueError("multi-domain sessions require cDSP domains 3 and 4")
        if processes > 1 and hlos() == "android" and unique != {3}:
            raise NotImplementedError("multiple DSP processes on Android require the default cDSP domain")
        return placement

    # In a pipeline stage's arguments, the step's index.
    STEP = _Step()

    # Reserved PipelineEvent tags for pipeline(debug_words=True).
    GUARD_TAG = -(1 << 31)
    WORD_TAG = GUARD_TAG + 1

    def __init__(
        self,
        kernels,
        *,
        target="hexagon",
        serial: str | None = None,
        verbose: bool = False,
        ready_timeout: float = 30.0,
        processes: int = 1,
        domain: int | None = None,
        domains: Sequence[int] | None = None,
        isolate_imports: bool = False,
        streamed_budget: int = _DEFAULT_STREAMED_BUDGET,
        prefetch: bool = True,
        iova_budget: int = _DEFAULT_IOVA_BUDGET,
        rpc_pm_qos: bool = False,
    ):
        """``kernels``: (prim_func, out_idx) pairs, compiled into one skel for
        the DSP the target names, which ``processes`` DSP processes load.
        ``domain`` is the FastRPC domain of the DSP the session runs on (3 for
        cDSP0, 4 for cDSP1), ``TILELANG_HEXAGON_DOMAIN`` when None.
        Alternatively, ``domains`` lists one domain per process. Each domain
        has its own session numbering, starting at zero.
        ``streamed_budget`` caps simultaneously mapped streamed bytes per
        process (default 512 MiB), excluding resident buffers. ``prefetch``
        lets a QuRT helper map one local stage ahead. On v73 Linux,
        ``iova_budget`` caps streamed IOVA per domain (default 3 GiB).
        Leave separate headroom for resident buffers and runtime use.
        ``rpc_pm_qos=True`` requests a 100 µs FastRPC CPU wake-up latency
        target on each handle. It can increase power use. Opening fails
        if the host library rejects the request."""
        from tilelang.backend.target import determine_target
        from tilelang.hexagon.target import hexagon_arch

        placement = self._placement(processes, domain, domains)
        target = determine_target(target, return_object=True)
        self._open(
            lower_kernels(kernels, target),
            None,
            hexagon_arch(target),
            serial,
            verbose,
            ready_timeout,
            placement,
            isolate_imports,
            streamed_budget,
            prefetch,
            iova_budget,
            rpc_pm_qos,
        )

    @classmethod
    def of_lowered(
        cls,
        lowered,
        *,
        sdk=None,
        dsp_arch: str | None = None,
        serial: str | None = None,
        verbose: bool = False,
        ready_timeout: float = 30.0,
        processes: int = 1,
        domain: int | None = None,
        domains: Sequence[int] | None = None,
        isolate_imports: bool = False,
        streamed_budget: int = _DEFAULT_STREAMED_BUDGET,
        prefetch: bool = True,
        iova_budget: int = _DEFAULT_IOVA_BUDGET,
        rpc_pm_qos: bool = False,
    ) -> Session:
        """A session of kernels lowered already, (name, source, params,
        out_idx) each as :func:`lower_kernels` gives them: a compiled kernel
        (tilelang.compile) is a session of one."""
        session = cls.__new__(cls)
        placement = cls._placement(processes, domain, domains)
        session._open(
            lowered,
            sdk,
            dsp_arch,
            serial,
            verbose,
            ready_timeout,
            placement,
            isolate_imports,
            streamed_budget,
            prefetch,
            iova_budget,
            rpc_pm_qos,
        )
        return session

    def _open(
        self,
        lowered,
        sdk,
        dsp_arch: str | None,
        serial: str | None,
        verbose: bool,
        ready_timeout: float,
        placement: tuple[int, ...],
        isolate_imports: bool = False,
        streamed_budget: int = _DEFAULT_STREAMED_BUDGET,
        prefetch: bool = True,
        iova_budget: int = _DEFAULT_IOVA_BUDGET,
        rpc_pm_qos: bool = False,
    ) -> None:
        from .build import build_cmake_fastrpc
        from .env import HexagonSDK

        self._closed = True
        self._allocations = {}
        self._capacities = {}
        self._buffer_generations = {}
        ready_timeout = _timeout_seconds(ready_timeout, "ready_timeout")
        if ready_timeout > ((1 << 31) - 1) / 1000:
            raise ValueError("ready_timeout exceeds the agent's millisecond limit")
        if isinstance(streamed_budget, bool) or not isinstance(streamed_budget, int) or not 0 < streamed_budget < 1 << 32:
            raise ValueError("streamed_budget must be an integer from 1 to 2**32 - 1 bytes per process")
        if not isinstance(prefetch, bool):
            raise ValueError("prefetch must be a bool")
        if type(iova_budget) is not int or not 0 < iova_budget < 1 << 32:
            raise ValueError("iova_budget must be an integer from 1 to 2**32 - 1 bytes per domain")
        if not isinstance(rpc_pm_qos, bool):
            raise ValueError("rpc_pm_qos must be a bool")
        self._rpc_pm_qos = rpc_pm_qos
        self.iova_budget = iova_budget
        self.streamed_budget = streamed_budget
        self.prefetch = prefetch
        self.processes = len(placement)
        self._domains = placement
        self._multiple_domains = len(set(placement)) > 1
        self.verbose = verbose
        # The session's FastRPC project and build tree, removed with it.
        self._workdir = tempfile.mkdtemp(prefix="tl_hexagon_session_")
        weakref.finalize(self, shutil.rmtree, self._workdir, True)
        project, iface = write_project(
            self._workdir,
            [(name, source, fastrpc._plan(params, [])) for name, source, params, _ in lowered],
            isolate_imports=isolate_imports,
        )
        sdk = (sdk or (HexagonSDK(dsp_arch=dsp_arch) if dsp_arch else HexagonSDK())).validate()
        self._sdk, self._iface, self._dsp_arch = sdk, iface, dsp_arch or sdk.dsp_arch
        self._recycle_iova = iova.needs_recycling(self._dsp_arch)
        self._artifacts = build_cmake_fastrpc(project, iface, sdk=sdk, dsp_arch=dsp_arch, verbose=verbose)
        self.kernels = [SessionKernel(self, i, name, params, out) for i, (name, _, params, out) in enumerate(lowered)]
        from .config import hlos

        self._hlos = hlos()
        for kernel, (_, source, _, _) in zip(self.kernels, lowered):
            kernel._dma_only = getattr(source, "dma_only_indices", frozenset())
            if isinstance(source, _GeneratedSource):
                kernel._readonly = getattr(source, "readonly", frozenset())
        self._connect(serial, ready_timeout)

    def _connect(self, serial: str | None, ready_timeout: float) -> None:
        """Deploy the built session and start its agent."""
        from .config import device_serial, hlos, remote_dir
        from .device import AdbConnection

        if hlos() == "linux":
            from .linux_runtime import LinuxConnection

            self._conn = LinuxConnection.from_environment(serial)
        else:
            self._conn = AdbConnection(
                serial=serial or device_serial(),
                workdir=f"{remote_dir('android')}/session_{uuid.uuid4().hex}",
            )
        self._device_dir = self._conn.workdir
        self._holds_device = DEVICE_LOCK.acquire()
        self._closed = False
        try:
            self._start(ready_timeout)
        except BaseException:
            with contextlib.suppress(Exception):
                self.close()
            raise
        atexit.register(self.close)

    @property
    def domains(self) -> tuple[int, ...]:
        """The FastRPC domain of each process, in process order."""
        return self._domains

    @property
    def domain(self) -> int:
        """The FastRPC domain of process 0."""
        return self.domains[0]

    @property
    def worker_capacity(self) -> int:
        """The maximum concurrent grid workers on process 0.

        Limited by HW threads and 128-byte HVX contexts. A cooperative
        grid of more programs fails with ``TL_ERR_GRID``.
        """
        return self.worker_capacity_for(0)

    @property
    def worker_capacities(self) -> tuple[int, ...]:
        """Worker capacities in process order, queried once per process."""
        return tuple(self.worker_capacity_for(p) for p in range(self.processes))

    def worker_capacity_for(self, process: int) -> int:
        """Query and cache the grid capacity of one DSP process."""
        if isinstance(process, bool) or not isinstance(process, int) or not 0 <= process < self.processes:
            raise ValueError(f"expected a process from 0 to {self.processes - 1}, got {process}")
        if process not in self._capacities:
            # Preserve the original process-0 request byte.
            request = struct.pack("<Bi", _OP_PROCESS_CAPACITY, process) if process else bytes([_OP_WORKER_CAPACITY])
            with self._exchange():
                self._sock.sendall(request)
                (workers,) = struct.unpack("<i", self._recv(4))
            if workers < 1:
                raise RuntimeError(f"Hexagon session: process {process} did not report its worker capacity")
            self._capacities[process] = workers
        return self._capacities[process]

    # ---- lifecycle --------------------------------------------------------
    def _start(self, ready_timeout: float) -> None:
        for local in (self._artifacts.dsp_skel, self._artifacts.agent_exe):
            self._conn.push(local)
        exe = os.path.join(self._device_dir, os.path.basename(self._artifacts.agent_exe))
        # Only the launcher needs physical placement. All buffer masks and
        # execution requests continue to use logical process numbers.
        placement = ",".join(map(str, self.domains)) if self._multiple_domains else str(self.domain)
        args = ["0", str(self.processes), placement, str(math.ceil(ready_timeout * 1000))]
        if self._rpc_pm_qos:
            args.append("pm")
        self._proc = self._conn.start_host_binary(exe, args)
        # select() keeps a silent agent from blocking past the deadline, and
        # the reads take what the pipe holds, unbuffered: a buffered readline
        # could leave AGENT_READY where select() does not see it. What the
        # agent prints before it is ready is its diagnosis, should it not get
        # there.
        deadline = time.monotonic() + ready_timeout
        printed = b""
        while (ready_line := re.search(rb"AGENT_READY port=(\d+)\r?\n", printed)) is None:
            if self._proc.poll() is not None:
                printed += self._proc.stdout.read()
                raise RuntimeError(
                    f"Hexagon session agent exited ({self._proc.returncode}) before ready:\n{printed.decode(errors='replace')}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"Hexagon session agent did not report ready in time:\n{printed.decode(errors='replace')}")
            ready, _, _ = select.select([self._proc.stdout], [], [], min(0.2, remaining))
            if ready:
                printed += os.read(self._proc.stdout.fileno(), 4096)
        self._host_port = self._conn.forward_port(int(ready_line.group(1)))
        for _ in range(100):
            try:
                self._sock = socket.create_connection(("127.0.0.1", self._host_port), timeout=2.0)
                self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                # A call may move hundreds of MB or run long: not the connect's timeout.
                self._sock.settimeout(CALL_TIMEOUT)
                return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("could not connect to the Hexagon session agent")

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        streamed = False
        for allocation in getattr(self, "_allocations", {}).values():
            streamed |= allocation.streamed
            allocation.alive = False
        self._allocations = {}
        with contextlib.suppress(Exception):
            atexit.unregister(self.close)
        close_error = None
        try:
            shutdown_sent = False
            if getattr(self, "_sock", None) is not None:
                if not getattr(self, "_broken", False):
                    try:
                        self._sock.sendall(bytes([_OP_CLOSE_STREAM if streamed else _OP_SHUTDOWN]))
                        shutdown_sent = True
                        if streamed:
                            self._sock.settimeout(10)
                            self._check_release()
                    except Exception as error:
                        close_error = RuntimeError(f"Hexagon session shutdown request failed: {error}")
                with contextlib.suppress(Exception):
                    self._sock.close()
            if getattr(self, "_proc", None) is not None:
                # EOF also wakes the remote watchdog if no socket was opened.
                if not shutdown_sent and self._proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        self._proc.stdin.close()
                try:
                    exit_code = self._proc.wait(timeout=10)
                    if shutdown_sent and exit_code and close_error is None:
                        close_error = RuntimeError(f"Hexagon session agent exited ({exit_code}) during normal close")
                except Exception as error:
                    if shutdown_sent:
                        close_error = RuntimeError(f"Hexagon session agent did not complete normal close: {error}")
                    if self._proc.stdin is not None:
                        with contextlib.suppress(Exception):
                            self._proc.stdin.close()
                    with contextlib.suppress(Exception):
                        self._proc.terminate()
                        self._proc.wait(timeout=5)
                    if self._proc.poll() is None:
                        with contextlib.suppress(Exception):
                            self._proc.kill()
                            self._proc.wait()
                if self._proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        self._proc.stdin.close()
                with contextlib.suppress(Exception):
                    self._proc.stdout.close()
            if getattr(self, "_host_port", None):
                with contextlib.suppress(Exception):
                    self._conn.remove_forward(self._host_port)
            try:
                self._conn.cleanup()
            except Exception as error:
                # A lost network can prevent immediate remote removal, but
                # must never keep the host device lock held or hide startup's error.
                warnings.warn(f"Hexagon session cleanup failed: {error}", RuntimeWarning, stacklevel=2)
        finally:
            if self._holds_device:
                self._holds_device = False
                DEVICE_LOCK.release()
        if close_error is not None:
            raise close_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except Exception as error:
                warnings.warn(f"Hexagon session close failed after an earlier error: {error}", RuntimeWarning, stacklevel=2)

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()

    # ---- wire -------------------------------------------------------------
    @contextlib.contextmanager
    def _exchange(self, timeout=None):
        """Never reuse a stream after an incomplete wire operation.

        Kernel/sequence errors have complete replies and may be recovered
        from. Transport failures and interruptions invalidate every buffer.
        """
        if self._closed:
            raise ValueError("the Hexagon session is closed")
        previous = None
        changed_timeout = False
        failure = None
        try:
            if timeout is not None:
                previous = self._sock.gettimeout()
                self._sock.settimeout(timeout)
                changed_timeout = True
            yield
        except BaseException as error:
            failure = error
            if not isinstance(error, (_KernelError, SequenceError)):
                self._broken = True
                with contextlib.suppress(BaseException):
                    self.close()
            raise
        finally:
            if changed_timeout and not self._closed:
                try:
                    self._sock.settimeout(previous)
                except BaseException:
                    self._broken = True
                    with contextlib.suppress(BaseException):
                        self.close()
                    if failure is None:
                        raise

    def _recv(self, n: int) -> bytes:
        chunks, got = [], 0
        while got < n:
            c = self._sock.recv(min(n - got, 1 << 22))
            if not c:
                raise RuntimeError("the Hexagon session agent closed the connection")
            chunks.append(c)
            got += len(c)
        return b"".join(chunks)

    def _check_resident(
        self, kernel: SessionKernel, i: int, buf: DeviceBuffer, process: int, *, pipeline: bool = False
    ) -> _BufferAllocation:
        """Argument ``i`` of ``kernel``, run on ``process``, may be ``buf``."""
        if buf.session is not self:
            raise ValueError(f"argument {i} of {kernel.name} is a buffer of another session")
        allocation = buf._live_allocation()
        if allocation.dma_only and i not in kernel._dma_only:
            raise ValueError(f"argument {i} of {kernel.name} requires T.annotate_dma_only")
        if allocation.streamed:
            if not pipeline:
                raise ValueError("streamed buffers require Session.pipeline")
            if (i in kernel.out_idx or i in kernel._writable) and not allocation.writable:
                raise ValueError(f"streamed output {i} of {kernel.name} requires writable=True")
        if buf.offset % _ALIGN:
            raise ValueError(f"a resident argument starts on a {_ALIGN}-byte boundary")
        if buf.nbytes < kernel.plans[i].nbytes:
            raise ValueError(f"argument {i} of {kernel.name} takes {kernel.plans[i].nbytes} bytes, its buffer has {buf.nbytes}")
        if process not in buf.processes:
            raise ValueError(f"argument {i} of {kernel.name} runs on process {process}, its buffer is mapped into {list(buf.processes)}")
        return allocation

    @dataclass(frozen=True)
    class Word:
        """An int32 read at stage admission from a resident buffer.

        The byte offset is relative to the supplied view and must be a
        multiple of four. Map the buffer in every process that reads it.
        Kernel writers must use DMA into a DMA-only buffer and finish
        before the reading stage. See :meth:`Session.pipeline`.
        """

        buffer: DeviceBuffer
        offset: int

    def _pipeline_word(self, word: Session.Word, process: int, kind: int) -> list[int]:
        if not isinstance(word, Session.Word) or not isinstance(word.buffer, DeviceBuffer):
            raise TypeError("a pipeline word requires Session.Word(buffer, offset)")
        buf = word.buffer
        if buf.session is not self:
            raise ValueError("Session.Word buffer belongs to another session")
        if buf.streamed or buf.dma_only:
            raise ValueError("Session.Word requires a resident buffer")
        if process not in buf.processes:
            raise ValueError(f"Session.Word buffer is not mapped in process {process}")
        offset = operator.index(word.offset)
        if isinstance(word.offset, bool) or offset < 0 or offset + 4 > buf.nbytes or offset % 4 or buf.offset % 4:
            raise ValueError("Session.Word offset must be 4-byte aligned and within the buffer view")
        return [kind, buf.id, buf.offset + offset]

    def _pipeline_member(self, index: int, kernel: SessionKernel, process: int, args) -> _PipelineStage:
        """Encode one member independently of group placement and turn order."""
        if kernel.session is not self or not 0 <= process < self.processes:
            raise ValueError(f"{kernel.name} runs on one of processes 0 to {self.processes - 1} of its session, not {process}")
        if len(args) != len(kernel.plans):
            raise TypeError(f"{kernel.name} takes all its {len(kernel.plans)} arguments in a pipeline, got {len(args)}")
        needed = {}
        words = []
        word_ids = []
        for i, (plan, value) in enumerate(zip(kernel.plans, args)):
            if isinstance(value, Param) or (isinstance(value, _Step) and isinstance(value.first, Param)):
                raise TypeError("a pipeline batch or live pipeline needs fixed values for Param arguments")
            if isinstance(value, Session.Word):
                if not plan.is_integer_scalar:
                    raise ValueError(f"argument {i} of {kernel.name}: Session.Word requires a 32-bit integer scalar")
                words += self._pipeline_word(value, process, _WORD)
                word_ids.append(value.buffer.id)
            elif isinstance(value, _Step):
                if not plan.is_scalar:
                    raise ValueError(f"argument {i} of {kernel.name} is a buffer; Session.STEP stands for a scalar")
                if plan.ctype == "float":
                    raise ValueError("Session.STEP requires an integer scalar parameter")
                words += [_STEP, plan.scalar_word(value.first), 0]
            elif plan.is_scalar:
                words += [_SCALAR, plan.scalar_word(value), 0]
            elif isinstance(value, DeviceBuffer):
                allocation = self._check_resident(kernel, i, value, process, pipeline=True)
                if allocation.streamed:
                    needed[value.id] = allocation.nbytes
                words += [_STREAMED if allocation.streamed else _RESIDENT, value.id, value.offset]
            else:
                raise TypeError(f"argument {i} of {kernel.name}: a pipeline takes device buffers and scalars")
        return _PipelineStage(index, kernel.index, process, needed, words, tuple(word_ids))

    @dataclass(frozen=True)
    class Stage:
        """A member triple or list of triples with an optional guard and ring.

        Supply a positive depth on every edge except the final stage for
        overlap. Zero means no outgoing ring. Kernels use STEP modulo the
        depth to address slots. Pass one Session.Word as ``when`` (nonzero)
        or ``unless`` (zero) to condition the entire stage, including a gang.
        """

        members: Sequence
        ring_depth: int | None = 0
        when: Session.Word | None = field(default=None, kw_only=True)
        unless: Session.Word | None = field(default=None, kw_only=True)

    @staticmethod
    def control_bytes(stages: int) -> int:
        """Size of the dedicated resident control buffer for this many stages."""
        if type(stages) is not int or not 1 <= stages <= _MAX_EDGE_STAGES:
            raise ValueError(f"expected 1 to {_MAX_EDGE_STAGES} stages for a shared control buffer")
        return max(4096, (6 + 2 * stages) * _ALIGN)

    def _pipeline_plan(self, stages):
        records = []
        depths = []
        for index, stage in enumerate(stages):
            depth = None
            guard = None
            if isinstance(stage, Session.Stage):
                if stage.when is not None and stage.unless is not None:
                    raise ValueError("a stage cannot specify both when and unless")
                guard = stage.when if stage.when is not None else stage.unless
                kind = _WHEN if stage.when is not None else _UNLESS
                depth = stage.ring_depth
                stage = stage.members
            if depth is not None and (type(depth) is not int or not 0 <= depth < 1 << 31):
                raise ValueError("ring_depth must be a nonnegative int32")
            depths.append(depth or 0)
            if not stage:
                raise ValueError("an empty gang has no members")
            members = stage if isinstance(stage[0], (list, tuple)) else [stage]
            if len(members) > 2:
                raise ValueError("a gang has at most two members on distinct cDSPs")
            local = [self._pipeline_member(index, *member) for member in members]
            if len(local) == 2 and (not self._multiple_domains or self.domains[local[0].process] == self.domains[local[1].process]):
                raise ValueError("gang members must run on distinct cDSPs")
            if guard is not None:
                for record in local:
                    record.words += self._pipeline_word(guard, record.process, kind)
                    record.word_ids += (guard.buffer.id,)
            records.extend(local)
        if any(depths) and (depths[-1] or not all(depths[:-1])):
            raise ValueError("set ring_depth on every stage except the last")
        groups = {}
        for record in records:
            groups.setdefault(record.process, []).append(record)
        if any(depths) and (not self._multiple_domains or len({self.domains[p] for p in groups}) < 2):
            raise ValueError("overlapped steps require both cDSPs")
        return records, groups, depths

    @dataclass(frozen=True)
    class ListGroup:
        """Fuse this many adjacent joined pairs, including the marked one.

        work_ms bounds the combined work on the critical path. timeout_ms
        bounds cumulative waiting on either lane, including delayed launch.
        """

        count: int
        work_ms: int
        timeout_ms: int

    @dataclass(frozen=True)
    class Independent:
        """Two nonempty lists of triples on distinct cDSPs.

        With ``join=False`` each process advances to its own next list
        immediately. The next item must use the same ordered process pair.
        Keep both branches independent all the way to the next join.
        """

        left: Sequence
        right: Sequence
        join: bool = True
        group: Session.ListGroup | None = None

    @dataclass(frozen=True)
    class Publish:
        """Write back and invalidate a resident view across all its mapped processes."""

        buffer: DeviceBuffer

    def _batch_item(self, item, used=None):
        if isinstance(item, Session.Publish):
            buf = item.buffer
            if not isinstance(buf, DeviceBuffer) or buf.session is not self or buf.streamed or buf.dma_only or not buf.nbytes:
                raise ValueError("Publish needs a nonempty resident view of this session")
            if used is not None:
                used.add(buf.id)
            return struct.pack("<4I", _BATCH_PUBLISH, buf.id, buf.offset, buf.nbytes), 0, set()

        independent = isinstance(item, Session.Independent)
        if independent:
            if not item.left or not item.right:
                raise ValueError("each independent list needs at least one stage")
            stages = [*item.left, *item.right]
        else:
            stages = item
        if not stages:
            raise ValueError("a pipeline batch item needs at least one stage")
        records, groups, depths = self._pipeline_plan(stages)
        if any(depths) or any(r.streamed or r.word_ids for r in records):
            raise ValueError("a pipeline batch requires static resident stages without guards or rings")
        if used is not None:
            for r in records:
                used.update(r.words[i + 1] for i in range(0, len(r.words), 3) if r.words[i] == _RESIDENT)
        edges = len(records) != len(stages)
        kind = _BATCH_GANG if edges else _BATCH_STAGES
        if independent:
            split = len(item.left)
            sides = records[:split], records[split:]
            if edges or len(groups) != 2 or any(len({r.process for r in side}) != 1 for side in sides):
                raise ValueError("an independent list must contain triples for a single process")
            if len({self.domains[p] for p in groups}) != 2:
                raise ValueError("independent lists require distinct cDSPs")
            if type(item.join) is not bool:
                raise ValueError("join must be a boolean")
            kind = _BATCH_INDEPENDENT if item.join else _BATCH_CONTINUE
        size = self.control_bytes(len(stages)) if edges else 0
        wire = bytearray(_BATCH_STAGE_HEADER.pack(kind, len(groups), 1, len(stages), self.streamed_budget, 0))
        if edges:
            # Patch the control id once the largest gang schedule is known.
            wire += bytes(4 * (1 + len(stages)))
        for process, local in groups.items():
            wire += _stage_schedule(process, local, 1, self.streamed_budget)
        return wire, size, tuple(groups)

    def _list_group(self, items, group, limit):
        if self._dsp_arch != "v73" or self._hlos != "linux":
            raise ValueError("grouped lists require Linux v73")
        if not isinstance(group, Session.ListGroup) or any(type(x) is not int for x in (group.count, group.work_ms, group.timeout_ms)):
            raise ValueError("expected a ListGroup with integer count and budgets")
        if not 2 <= group.count <= min(_MAX_LISTS, len(items)) or not 1 <= group.timeout_ms <= _MAX_WAIT_MS:
            raise ValueError(f"need 2 to {_MAX_LISTS} complete lists and a timeout of 1 to {_MAX_WAIT_MS} ms")
        if not 1 <= group.work_ms <= _MAX_WORK_MS:
            raise ValueError(f"group work must be between 1 and {_MAX_WORK_MS} ms")
        if group.work_ms + group.timeout_ms > limit:
            raise ValueError("group work plus timeout exceeds the call limit")
        # Compare whole bound views, including line padding. Only proven
        # read-only arguments may share cached lines between these lanes.
        lines = {}
        words = [1, 1]
        pair = None
        for j, item in enumerate(items[: group.count]):
            if not isinstance(item, Session.Independent) or not item.join or (j and item.group is not None):
                raise ValueError("a group needs consecutive joined Independent pairs")
            if not item.left or not item.right:
                raise ValueError("empty grouped list")
            current = (item.left[0][1], item.right[0][1])
            if pair and current != pair:
                raise ValueError("a group needs the same ordered processes")
            pair = current
            for lane, ops in enumerate((item.left, item.right)):
                words[lane] += 2
                for kernel, _, args in ops:
                    words[lane] += 3 + 3 * len(args)
                    if words[lane] > _MAX_SCHEDULE_WORDS:
                        raise ValueError("grouped schedule exceeds 1 MiB per process")
                    for i, arg in enumerate(args):
                        if not isinstance(arg, DeviceBuffer):
                            continue
                        start = arg.offset
                        end = start + ((arg.nbytes + _ALIGN - 1) // _ALIGN) * _ALIGN
                        read = i in kernel._readonly and i not in kernel.out_idx and i not in kernel._writable
                        dma = i in kernel._dma_only
                        for lo, hi, other, readonly, other_dma in lines.get((arg.id, 1 - lane), ()):
                            if start >= hi or lo >= end or (read and readonly):
                                continue
                            if not (dma and other_dma):
                                raise ValueError(f"grouped lists need publication for cached buffer {arg.id}")
                            if other == j:
                                raise ValueError(f"grouped list {j} overlaps peer DMA buffer {arg.id}")
                        lines.setdefault((arg.id, lane), []).append((start, end, j, read, dma))

    def _batch_request(self, items, call_limit_ms, control, used=None):
        if not 1 <= len(items) <= _MAX_BATCH_ITEMS:
            raise ValueError(f"a pipeline batch needs 1 to {_MAX_BATCH_ITEMS} items")
        if type(call_limit_ms) is not int or not 1 <= call_limit_ms <= (1 << 31) - 6001:
            raise ValueError("call_limit_ms must be a positive integer with room for cleanup")
        wire = bytearray()
        patches = []
        processes = set()
        required = 0
        pending = None
        groups = []
        for index, item in enumerate(items):
            if isinstance(item, Session.Independent) and item.group is not None:
                if pending:
                    raise ValueError("a continuation cannot enter a list group")
                group = item.group
                self._list_group(items[index:], group, call_limit_ms)
                groups.append(len(wire) + 16)
                wire += struct.pack("<5I", _BATCH_GROUP, group.count, group.work_ms, group.timeout_ms, 0)
            data, size, mapped = self._batch_item(item, used)
            pair = mapped if isinstance(item, Session.Independent) else None
            if pending is not None and pair != pending:
                raise ValueError("join=False requires another Independent with the same ordered processes")
            pending = pair if pair is not None and not item.join else None
            if size:
                required = max(required, size)
                processes.update(mapped)
                patches.append(len(wire) + _BATCH_STAGE_HEADER.size)
            wire += data
            if len(wire) > _MAX_BATCH_BYTES:
                raise ValueError("pipeline batch exceeds 4 MiB")
        if pending is not None:
            raise ValueError("the last Independent must join")
        if groups:
            # No kernel or host view ever receives this page. Reuse it
            # across serialized calls, including captured batch programs.
            if getattr(self, "_list_page", None) is None:
                self._list_page = self.buffer(4096, dma_only=True)
            for offset in groups:
                struct.pack_into("<I", wire, offset, self._list_page.id)
            if used is not None:
                used.add(self._list_page.id)
        temporary = None
        if control is not None:
            if not required:
                raise ValueError("control requires gang stages in the batch")
            if (
                not isinstance(control, DeviceBuffer)
                or control.session is not self
                or control.streamed
                or control.dma_only
                or control.offset
                or control.nbytes < required
                or not processes.issubset(control.processes)
            ):
                raise ValueError(f"control must be a shared resident buffer of at least {required} bytes at offset zero")
        elif required:
            temporary = control = self.buffer(required, processes=sorted(processes))
        for offset in patches:
            struct.pack_into("<I", wire, offset, control.id)
        if used is not None and control is not None:
            used.add(control.id)
        return struct.pack("<BIII", _OP_BATCH, len(items), len(wire), call_limit_ms) + wire, temporary

    def pipeline_batch(self, items: Sequence, *, call_limit_ms: int, control: DeviceBuffer | None = None) -> PipelineBatchResult:
        """Submit static pipelines together, joining after each item by default.

        Each item is one iteration of ordinary :meth:`pipeline` stages (including
        gangs), an :class:`Independent` pair, or a :class:`Publish` operation.
        Only resident buffers and direct scalars are supported. Independent
        lists have no intermediate turns or cache handoffs. Keep writers on
        disjoint cache lines and publish cached results before changing readers.

        On Linux v73, set group=Session.ListGroup(count, work_ms, timeout_ms)
        on the first of consecutive joined pairs to share a single call per
        lane. One item time is still returned for each pair. The limit covers
        the whole group. Use separate views for simultaneously live packets.

        Supply a reusable control buffer for gangs, or one is allocated for
        this batch. For Independent items with ``join=False``, each side has
        a separate limit per call. Time is charged up to the later completion
        of each prefix, with final join costs in the last item. A faster side
        may have advanced on failure. All other limits cover a complete item.
        A limit cannot preempt a running DSP kernel. Split long lists beforehand.
        An overrun or unsafe RPC failure retires the Session. No item is retried.
        Elapsed device times include publication and dispatch, excluding request
        transfer, initial validation and the reply.
        """
        wire, temporary = self._batch_request(items, call_limit_ms, control)
        try:
            count = len(items)
            with self._exchange():
                self._sock.sendall(wire)
                status, failed, wall, *times = struct.unpack(f"<{count + 3}q", self._recv(8 * (count + 3)))
                if (
                    not 0 <= status <= 255
                    or not 0 <= failed <= count
                    or bool(status) != bool(failed)
                    or min(times) < 0
                    or wall < sum(times)
                    or (failed and any(times[failed:]))
                    or any(ns >= call_limit_ms * 1_000_000 for ns in times[: failed - 1 if failed else count])
                ):
                    raise RuntimeError("invalid Hexagon pipeline batch reply")
                if status == _TURN_TIMEOUT:
                    raise TimeoutError(f"pipeline batch item {failed - 1} timed out, closing the session")
                if status == _STREAM_ERROR:
                    raise RuntimeError(f"pipeline batch item {failed - 1} RPC or cache sync failed, closing the session")
                if status:
                    self._status(f"pipeline batch item {failed - 1}", grouped=True, status=status)
                return PipelineBatchResult(tuple(times), wall)
        finally:
            if temporary is not None and not self._closed:
                temporary.free()

    def pipeline(
        self,
        stages,
        steps: int,
        *,
        prefetch: bool | None = None,
        control: DeviceBuffer | None = None,
        dynamic: bool = False,
        on_event: Callable[[PipelineEvent], object] | None = None,
        debug_words: bool = False,
    ) -> PipelineResult:
        """Run ordered ``(kernel, process, args)`` stages for each of ``steps`` steps.

        A list of triples at one stage runs as a gang on distinct cDSPs.
        Pass a dedicated shared resident buffer as both ``control=`` and an
        argument to members calling ``tl_gang_barrier``. The Session resets
        its counters on each call. Without a kernel barrier it can allocate
        the page automatically. Use :class:`Stage` with outgoing ring depths
        to overlap steps. Otherwise stages and steps run in strict order.

        Return ``PipelineResult(steps, stopped, cancelled)``. With ``dynamic=True``, a
        kernel can call ``tl_sched_stop()`` to finish the current step and
        stop. The count includes that step, even on a last-step request.
        Strict schedules start no later step. In a ring, already admitted
        stages of later steps can finish with unspecified outputs. Without a
        request, or with the default ``dynamic=False``, the result is
        ``(steps, False, False)``. Dynamic calls share one 64 KiB resident buffer.

        Passing ``on_event`` enables dynamic scheduling. One worker per process
        may call ``tl_sched_emit(tag, value)``. Each call queues one record in a
        256-entry ring. A full ring blocks for up to five seconds. The host
        invokes ``on_event(PipelineEvent(process, step, stage, tag, value))``
        in arrival order, preserving each process's order. Without a callback
        it drains and discards events. Do not reenter this Session from the callback.

        A truthy return sends one cancellation request. If the callback raises,
        the host requests cancellation, drains the reply without further callbacks
        and re-raises the exception. The first stage to observe cancellation
        asks to finish its step and stop. Kernels can poll ``tl_sched_cancelled()``.
        A late request can set ``cancelled`` without shortening the run.

        A ``Session.Word`` as a 32-bit integer argument or a stage's
        ``when`` or ``unless`` guard enables dynamic scheduling. A skipped
        stage still signals completion. Use DMA into a DMA-only buffer to
        publish words before their readers. Strict schedules allow earlier
        stages or steps, edge schedules require a predecessor, and rings
        require a same-step predecessor. Keep the value stable until all
        readers finish. With ``debug_words=True``, each process emits the
        raw guard value (GUARD_TAG), then each indirect argument (WORD_TAG)
        in parameter order, including for skipped stages.

        Each participating process gets one FastRPC call. Arguments are device
        buffers, scalars and ``Session.STEP + k`` for the step index plus k.
        Data exchanged between processes must move by DMA. Each pair of
        consecutive stages on a process must fit its streamed budget together,
        including the last and first across steps. Views count their entire
        allocation once. ``prefetch=False`` maps inline for this invocation.
        Dynamic strict schedules can prefetch across steps and retire
        unused mappings on stop. Dynamic rings always map inline.
        Gang, ring and IOVA waits each have a five-second DSP deadline. Ordinary
        multi-domain turns retain their 30-second limit. Expiration or a
        mapping failure aborts the pipeline and retires the Session.
        """
        request = self._pipeline_request(stages, steps, prefetch, control, dynamic, on_event, debug_words)
        steps, dynamic, temporary = request.steps, request.dynamic, request.temporary
        try:
            # One write: adb relays each as a packet (see the agent's reply()).
            with self._exchange():
                self._sock.sendall(request.wire)
                if not dynamic:
                    self._status("a pipeline", grouped=request.grouped)
                    return PipelineResult(steps, False)
                result, callback_error = self._pipeline_frames(request.groups, steps, on_event)
        except (OSError, RuntimeError) as exc:
            if self._closed and not isinstance(exc, _KernelError):
                if isinstance(exc, TimeoutError) and not request.bounded:
                    raise TimeoutError(f"Hexagon pipeline timed out, DSP state unknown: {exc}") from exc
                raise RuntimeError(f"Hexagon pipeline stopped, DSP state unknown: {exc}") from exc
            raise
        finally:
            if temporary is not None and not self._closed:
                temporary.free()
        # The exchange completed. A user exception must not poison the Session.
        if callback_error is not None:
            raise callback_error
        return result

    def _pipeline_request(self, stages, steps, prefetch, control, dynamic, on_event, debug_words) -> _PipelineRequest:
        """Check and encode a :meth:`pipeline` call. Allocates the schedule page
        and a control buffer when the call needs them."""
        stages = list(stages)
        if not stages:
            raise ValueError("a pipeline needs at least one stage")
        if prefetch is None:
            prefetch = self.prefetch
        if not isinstance(prefetch, bool):
            raise ValueError("prefetch must be a bool")
        if not isinstance(dynamic, bool):
            raise ValueError("dynamic must be a bool")
        if not isinstance(debug_words, bool):
            raise ValueError("debug_words must be a bool")
        if on_event is not None:
            if not callable(on_event):
                raise TypeError("on_event must be callable")
            dynamic = True
        steps = operator.index(steps)
        if steps >= 1 << 31 or steps * len(stages) >= 1 << 32:
            raise ValueError("pipeline steps or turn numbers overflow the wire format")
        if steps < 0:
            raise ValueError(f"a pipeline runs 0 steps or more, not {steps}")
        records, groups, depths = self._pipeline_plan(stages)
        dynamic = dynamic or debug_words or any(record.word_ids for record in records)
        edges = len(records) != len(stages) or any(depths)
        recycle = self._recycle_iova and any(record.streamed for record in records)
        if control is not None and not edges:
            raise ValueError("control requires gang stages or a ring")
        grouped = dynamic or self._multiple_domains or len(groups) != len(stages) or any(record.streamed for record in records)
        if not grouped:
            # Preserve the original resident pipeline frame, including stage order.
            wire = [struct.pack("<Bii", _OP_PIPELINE, len(stages), steps)]
            for stage in records:
                words = stage.words
                wire.append(struct.pack(f"<iii{len(words)}i", stage.kernel, stage.process, len(words) // 3, *words))
        else:
            op = _OP_EDGES if edges else _OP_STAGES
            flags = int(prefetch) | (_RECYCLE_IOVA if recycle else 0) | (_DYNAMIC if dynamic else 0)
            if debug_words:
                flags |= _DEBUG_WORDS
            wire = [struct.pack("<BiiiIi", op, len(groups), steps, len(stages), self.streamed_budget, flags)]
            for process, local in groups.items():
                wire.append(_stage_schedule(process, local, steps, self.streamed_budget))
        if recycle:
            _check_iova_budget(groups, self.domains, steps, self.iova_budget)
        temporary = None
        if edges:
            size = self.control_bytes(len(stages))
            if control is not None and (
                not isinstance(control, DeviceBuffer)
                or control.session is not self
                or control.streamed
                or control.dma_only
                or control.offset
                or control.nbytes < size
                or not groups.keys() <= set(control.processes)
            ):
                raise ValueError(f"control must be a shared resident buffer of at least {size} bytes at offset zero")
            if control is not None and any(control.id in record.word_ids for record in records):
                raise ValueError("Session.Word requires a buffer separate from control")
        extra = b""
        if edges or recycle:
            extra = struct.pack("<i", math.ceil(CALL_TIMEOUT * 1000))
        if recycle:
            extra += struct.pack("<I", self.iova_budget)
        if dynamic:
            if self._schedule_id is None:
                self._schedule_id = self.buffer(_SchedulePage.BYTES).id
            extra += struct.pack("<i", self._schedule_id)
        if edges:
            if control is None:
                temporary = control = self.buffer(size, processes=list(groups))
            extra += struct.pack(f"<i{len(depths)}i", control.id, *depths)
        if extra:
            wire.insert(1, extra)
        return _PipelineRequest(b"".join(wire), steps, groups, grouped, dynamic, edges or recycle, temporary)

    def _pipeline_frames(self, groups, steps, on_event):
        sent_cancel = False
        callback_error = None
        indices = {p: {stage.index for stage in local} for p, local in groups.items()}
        while True:
            kind = self._recv(1)[0]
            if kind == 0:
                status, done, flags = struct.unpack("<BIB", self._recv(6))
                stopped = bool(flags & 1)
                if flags & ~3 or done > steps or (not stopped and done != steps) or (stopped and not done):
                    raise RuntimeError("invalid dynamic pipeline reply")
                try:
                    self._status("a pipeline", grouped=True, status=status, dynamic=True)
                except _KernelError:
                    if callback_error is None:
                        raise
                return PipelineResult(done, stopped, bool(flags & 2)), callback_error
            if kind != 1:
                raise RuntimeError("invalid dynamic pipeline frame type")
            process, count = struct.unpack("<BH", self._recv(3))
            if process not in indices or not 1 <= count <= _SchedulePage.CAPACITY:
                raise RuntimeError("invalid dynamic pipeline event header")
            records = self._recv(count * _SchedulePage.RECORD_BYTES)
            for step, stage, tag, value in struct.iter_unpack("<IIii", records):
                if step >= steps or stage not in indices[process]:
                    raise RuntimeError("invalid dynamic pipeline event")
                if on_event is None or callback_error is not None:
                    continue
                try:
                    cancel = bool(on_event(PipelineEvent(process, step, stage, tag, value)))
                except BaseException as exc:
                    callback_error = exc
                    cancel = True
                if cancel and not sent_cancel:
                    self._sock.sendall(bytes([_OP_CANCEL]))
                    sent_cancel = True

    def _status(self, what: str, *, grouped: bool = False, status: int | None = None, dynamic: bool = False) -> None:
        if status is None:
            status = self._recv(1)[0]
        if grouped and (dynamic or self._multiple_domains or self._recycle_iova) and status == _TURN_TIMEOUT:
            if dynamic:
                raise RuntimeError("Hexagon session: dynamic pipeline timed out, closing the session")
            raise RuntimeError("Hexagon session: a DSP pipeline turn timed out, closing the session")
        if grouped and status == _STREAM_ERROR:
            # A failed HAP map can wedge a subsequent kernel in the same PD.
            # Raise through _exchange so even future operations cannot run.
            raise RuntimeError("Hexagon session: a pipeline mapping or RPC failed, closing the session")
        if status != 0:
            reason = fastrpc.KERNEL_STATUS.get(status, f"status {status}") if status != 255 else "the FastRPC call failed"
            raise _KernelError(f"Hexagon session: {what} failed: {reason}")

    # ---- buffers ----------------------------------------------------------
    def buffer(
        self, nbytes: int, processes=None, *, streamed: bool = False, writable: bool = False, dma_only: bool = False
    ) -> DeviceBuffer:
        """Allocate zeroed rpcmem under 2 GiB in the listed processes (default all).

        By default the buffer stays mapped. Each process has 4 GB of addresses
        and large buffers fragment them. On a v79, seven of 512 MiB map and an eighth does not,
        while 3.5 GB of model weights map as a buffer per tensor, the largest
        first.

        A streamed buffer maps only during pipeline stages. Linux v73
        registers on demand and releases IOVA after DSP unmap. Elsewhere
        the registration lasts until free. Host access is unchanged. Set
        ``writable=True`` for any streamed buffer a kernel writes, including
        in-place updates.

        dma_only=True dedicates whole lines to DMA on Linux v73.
        Every kernel parameter receiving this buffer must declare it with
        T.annotate_dma_only. The agent maintains the ARM cache locally.
        """
        if not isinstance(streamed, bool) or not isinstance(writable, bool) or (writable and not streamed):
            raise ValueError("streamed and writable must be bools and writable=True requires streamed=True")
        try:
            nbytes = operator.index(nbytes)
        except TypeError:
            raise ValueError("a resident buffer size must be an integer") from None
        if not 0 < nbytes < 1 << 31:
            raise ValueError(f"a resident buffer holds 1 byte to 2 GiB - 1, not {nbytes}")
        if self._closed:
            raise ValueError("the Hexagon session is closed")
        if not isinstance(dma_only, bool) or (dma_only and (streamed or nbytes % _ALIGN)):
            raise ValueError("dma_only requires a resident allocation of whole 128-byte lines")
        if dma_only and (self._dsp_arch != "v73" or self._hlos != "linux"):
            raise ValueError("dma_only requires Linux v73")
        procs = range(self.processes) if processes is None else list(processes)
        if not procs or any(not 0 <= p < self.processes for p in procs):
            raise ValueError(f"a buffer is mapped into some of processes 0 to {self.processes - 1}, not {list(procs)}")
        mask = sum(1 << p for p in set(procs))
        if streamed:
            op = _OP_IOVA_STREAM if self._recycle_iova else _OP_STREAM
            request = struct.pack("<BQIB", op, nbytes, mask, writable)
        else:
            request = bytes([_OP_DMA_ALLOC if dma_only else _OP_ALLOC]) + struct.pack("<QI", nbytes, mask)
        with self._exchange():
            bid = self._allocate(request)
            if bid == _ROLLBACK_ERROR:
                raise RuntimeError("Hexagon session: allocation rollback unconfirmed, buffer quarantined, closing the session")
            if bid < 0:
                raise _KernelError(f"Hexagon session: could not allocate and map {nbytes} bytes")
            if bid >= _MAX_BUFFERS or bid in self._allocations:
                raise RuntimeError("invalid Hexagon session allocation reply")
            # Bookkeeping is part of the exchange: an interruption after the
            # reply must not leave the agent's generation ahead of the host's.
            generation = self._buffer_generations.get(bid, 0) + 1
            self._buffer_generations[bid] = generation
            allocation = _BufferAllocation(
                bid, nbytes, generation, processes=tuple(sorted(set(procs))), streamed=streamed, writable=writable, dma_only=dma_only
            )
            self._allocations[bid] = allocation
            return DeviceBuffer(self, bid, nbytes, processes=allocation.processes, _allocation=allocation)

    def _allocate(self, request: bytes) -> int:
        """The id the agent gives a new buffer, or a negative status."""
        self._sock.sendall(request)
        return struct.unpack("<i", self._recv(4))[0]

    def _check_release(self) -> None:
        if self._recv(1)[0]:
            raise RuntimeError("Hexagon session: streamed release unconfirmed, buffer quarantined, closing the session")

    @staticmethod
    def _free_request(bid: int, streamed: bool) -> bytes:
        return struct.pack("<Bi", _OP_FREE_STREAM if streamed else _OP_FREE, bid)

    def _free(self, bid: int, allocation: _BufferAllocation) -> None:
        with self._exchange():
            self._sock.sendall(self._free_request(bid, allocation.streamed))
            if allocation.streamed:
                self._check_release()
            allocation.alive = False
            del self._allocations[bid]

    def _write(self, bid: int, offset: int, raw: bytes | memoryview) -> None:
        header = struct.pack("<BiQQ", _OP_WRITE, bid, offset, len(raw))
        with self._exchange():
            # Send a small request in one socket write for ADB latency. Large
            # payloads go directly from the caller's storage to the socket.
            if len(raw) <= 64 * 1024:
                self._sock.sendall(header + raw)
            else:
                self._sock.sendall(header)
                self._sock.sendall(raw)
            self._status("a buffer write")

    def _read(self, bid: int, offset: int, n: int) -> bytes:
        wire = bytes([_OP_READ]) + struct.pack("<iQQ", bid, offset, n)
        with self._exchange():
            self._sock.sendall(wire)
            self._status("a buffer read")
            return self._recv(n)

    @staticmethod
    def _load_request(bid: int, offset: int, nbytes: int, start: int) -> bytes:
        """A load request up to its path: the path's length (uint32) and bytes follow."""
        return struct.pack("<BiQQQ", _OP_LOAD, bid, offset, nbytes, start)

    def _load(self, bid: int, offset: int, nbytes: int, path: str, start: int) -> int:
        raw = path.encode()
        wire = self._load_request(bid, offset, nbytes, start) + struct.pack("<I", len(raw)) + raw
        with self._exchange():
            self._sock.sendall(wire)
            (got,) = struct.unpack("<q", self._recv(8))
            if got < 0:
                raise _KernelError(f"Hexagon session: could not read {path} on the device")
            return got

    def last_run_seconds(self) -> float:
        """How long the last kernel run's FastRPC call took, timed by the agent
        on the device: the run without the host's round trip."""
        with self._exchange():
            self._sock.sendall(bytes([_OP_TIMING]))
            (ns,) = struct.unpack("<q", self._recv(8))
            return ns * 1e-9

    # ---- runs -------------------------------------------------------------
    def run_sequence(self, operations, *, timeout: float = CALL_TIMEOUT) -> SequenceResult:
        """Execute a bounded, explicit Run/Copy list with one agent round trip.

        All descriptors are validated before execution. A failed operation
        stops the sequence and raises SequenceError with partial timings;
        even the failed operation may have partial side effects. Effects
        remain and are never replayed automatically.
        Each Run retains the normal per-call DSP resource scope. Copies use
        byte offsets, while Run buffer arguments remain 128-byte aligned.

        ``timeout`` bounds each socket operation, including the wait for the
        entire sequence's reply (600 seconds by default). Increase it for
        longer sequences. A timeout closes the Session without replaying the
        list; it does not preempt a running FastRPC kernel.
        """
        if self._closed:
            raise ValueError("the Hexagon session is closed")
        operations, wire = sequence.encode(self, operations)
        timeout = _timeout_seconds(timeout, "sequence timeout")
        with self._exchange(timeout):
            self._sock.sendall(wire)
            return sequence.receive(self, operations)

    def _run_request(self, kernel: SessionKernel, given: list, process: int) -> _RunRequest:
        """Check and encode one kernel call."""
        args, inputs, outputs = [], bytearray(), []
        # Inline read/write parameters occupy a common prefix in both wire
        # blocks. Their initial values and updates travel in the same RUN.
        writebacks = {}
        for i in kernel._writable:
            value = given[i]
            if value is None or isinstance(value, DeviceBuffer):
                continue
            plan = kernel.plans[i]
            check_writeback(kernel.params, kernel.plans, given, i)
            raw = pack_buffer(value, kernel.params[i], plan, kernel.name)
            writebacks[i] = len(inputs)
            outputs.append((i, len(inputs)))
            inputs += raw + bytes(_align(len(raw)) - len(raw))
        out_bytes = len(inputs)
        for i, plan in enumerate(kernel.plans):
            value = given[i]
            if i in writebacks:
                args += [_INOUT, writebacks[i], plan.nbytes]
            elif plan.is_scalar:
                args += [_SCALAR, plan.scalar_word(value), 0]
            elif isinstance(value, DeviceBuffer):
                self._check_resident(kernel, i, value, process)
                args += [_RESIDENT, value.id, value.offset]
            elif value is None:
                args += [_OUTPUT, out_bytes, 0]
                outputs.append((i, out_bytes))
                out_bytes = _align(out_bytes + plan.nbytes)
            else:
                raw = pack_buffer(value, kernel.params[i], plan, kernel.name)
                args += [_INPUT, len(inputs), 0]
                inputs += raw + bytes(_align(len(raw)) - len(raw))
        # The outputs come back in out_idx order, as a compiled kernel's do;
        # any other parameter given None after them.
        rank = {i: k for k, i in enumerate(kernel.out_idx)}
        outputs.sort(key=lambda output: rank.get(output[0], len(rank) + output[0]))
        head = struct.pack("<iiii", kernel.index, len(args) // 3, out_bytes, process)
        wire = b"".join([bytes([_OP_RUN]), head, struct.pack(f"<{len(args)}i", *args), struct.pack("<I", len(inputs)), inputs])
        return _RunRequest(wire, out_bytes, outputs, writebacks)

    def _run(self, kernel: SessionKernel, given: list, process: int):
        wire, out_bytes, outputs, writebacks = self._run_request(kernel, given, process)
        # One write: adb relays each as a packet (see the agent's reply()).
        with self._exchange():
            self._sock.sendall(wire)
            self._status(f"kernel {kernel.name}")
            raw = self._recv(out_bytes)
        results = []
        for i, offset in outputs:
            param = kernel.params[i]
            plan = kernel.plans[i]
            chunk = raw[offset : offset + plan.nbytes]
            result = unpack_buffer(chunk, param)
            if i in writebacks:
                given[i].detach().copy_(result.reshape(given[i].shape))
            else:
                results.append(result)
        if not results:
            return None
        return results[0] if len(results) == 1 else results


# The worker capacity of each DSP asked so far, by (HLOS, architecture,
# device, domain): the hardware does not change while a process runs.
_WORKER_CAPACITIES: dict[tuple, int] = {}


def device_worker_capacity(target="hexagon", *, serial: str | None = None, domain: int | None = None) -> int:
    """The :attr:`Session.worker_capacity` of the DSP a session of ``target``
    on this device and ``domain`` would run on, for sizing kernels before
    building the session that runs them. The first call for a DSP opens a
    session of no kernels to ask it; later calls return the answer."""
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.target import hexagon_arch

    from .config import check_domain, device_serial, domain_id, hlos

    target = determine_target(target, return_object=True)
    if _offline is not None:
        return _offline.capacity(hexagon_arch(target))
    key = (hlos(), hexagon_arch(target), serial or device_serial(), domain_id() if domain is None else check_domain(domain))
    if key not in _WORKER_CAPACITIES:
        with Session([], target=target, serial=serial, domain=domain) as probe:
            _WORKER_CAPACITIES[key] = probe.worker_capacity
    return _WORKER_CAPACITIES[key]
