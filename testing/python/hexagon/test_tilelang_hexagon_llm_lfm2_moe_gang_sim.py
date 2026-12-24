"""Tensor-parallel LFM2-MoE decode on the SDK's instruction simulator, bit for
bit against the layer split.

The simulator has one cDSP. Here both members of a gang are fibers of one
program: each grid worker runs until its next local or gang barrier. The
Decoder plans, loads and binds as on the board, into host memory, and each
pipeline call runs its real kernels in the simulator on those buffers.

A DMA copy happens as late as its wait allows, or at once, and both must give
the same bits. Every copy of a shared buffer is also logged with the gang
barriers around it. Overlapping accesses of the two members, one of them a
write, must have a barrier between them.
"""

import os
import struct
import subprocess

import pytest
import torch

from tilelang.hexagon.runtime import session as runtime
from test_tilelang_hexagon_llm_lfm2_moe_decode import ROOT
from test_tilelang_hexagon_llm_lfm2_moe_decode_sim import DMA
from test_tilelang_hexagon_llm_lfm2_moe_stages import HostSession, moe_bundle as moe_bundle
from test_tilelang_hexagon_llm_lfm_decode_sim import _tool

from engine.runtime.decoder import Decoder

pytestmark = pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1" or os.environ.get("HEXAGON_DSP_ARCH") != "v73",
    reason="requires the Hexagon SDK simulator and a v73 environment",
)

FIBERS = """
#pragma once
extern "C" void fiber_swap(void **save, void *load);
asm(R"(
  .text
  .p2align 4
  .globl fiber_swap
  .type fiber_swap,@function
fiber_swap:
  allocframe(#48)
  memd(r29+#0) = r17:16
  memd(r29+#8) = r19:18
  memd(r29+#16) = r21:20
  memd(r29+#24) = r23:22
  memd(r29+#32) = r25:24
  memd(r29+#40) = r27:26
  memw(r0+#0) = r29
  r29 = r1
  r17:16 = memd(r29+#0)
  r19:18 = memd(r29+#8)
  r21:20 = memd(r29+#16)
  r23:22 = memd(r29+#24)
  r25:24 = memd(r29+#32)
  r27:26 = memd(r29+#40)
  r30 = add(r29,#48)
  dealloc_return
  .size fiber_swap, .-fiber_swap
)");
struct Fiber { void *sp; void (*fn)(void *); void *arg; int rank; bool live; };
// One fiber a member, which starts its four workers, after the main program.
static Fiber fibers[11];
alignas(2048) static uint8_t stacks[11][1 << 17];
static int running;
static void fiber_yield() {
  int from = running, to = from;
  do to = (to + 1) % 11; while (!fibers[to].live);
  if (to == from) return;
  running = to;
  fiber_swap(&fibers[from].sp, fibers[to].sp);
}
static void fiber_main() {
  Fiber &f = fibers[running];
  f.fn(f.arg);
  f.live = false;
  fiber_yield();
  assert(false);
}
static void fiber_start(int i, int rank, void (*fn)(void *), void *arg) {
  assert(!fibers[i].live);
  uint32_t *top = (uint32_t *)(stacks[i] + sizeof stacks[i]) - 2;
  top[0] = 0;
  top[1] = (uint32_t)(uintptr_t)fiber_main;
  fibers[i] = {(uint8_t *)top - 48, fn, arg, rank, true};
}
static int current_rank() { return fibers[running].rank; }
"""

WORKERS = """
#pragma once
alignas(2048) static uint8_t arenas[2][4][1 << 20];
static unsigned arrived[2], epoch[2];
// Gang barriers that each member entered and left.
static unsigned entered[2], left[2];
static unsigned tl_vtcm_worker_arenas(unsigned n, unsigned shared = 0) { assert(n <= sizeof arenas[0][0]); return n; }
template<class DMA> struct tl_cooperative_dma_scope {
  tl_cooperative_dma_scope(DMA&, int) {}
};
template<class DMA> int tl_cooperative_checkpoint(int, DMA&) {
  int r = current_rank();
  unsigned e = epoch[r];
  if (++arrived[r] == 4) {
    arrived[r] = 0;
    ++epoch[r];
  }
  while (epoch[r] == e) fiber_yield();
  return TL_OK;
}
template<bool, class Body> int tl_cooperative_parallel_for(int n, int workers, unsigned, Body body) {
  assert(n == 4 && workers == 4);
  struct Job { Body *body; int i; bool done; } jobs[4];
  auto run = [](void *p) {
    Job &j = *(Job*)p;
    int rc = (*j.body)(j.i, arenas[current_rank()][j.i]);
    assert(rc == TL_OK);
    j.done = true;
  };
  int r = current_rank();
  for (int i = 0; i < 4; ++i) {
    jobs[i] = {&body, i, false};
    fiber_start(3 + r * 4 + i, r, run, &jobs[i]);
  }
  for (int i = 0; i < 4; ++i)
    while (!jobs[i].done) fiber_yield();
  return TL_OK;
}
static int32_t tl_gang_barrier(void *) {
  int r = current_rank();
  ++entered[r];
  while (entered[1 - r] < entered[r]) fiber_yield();
  ++left[r];
  return 0;
}
static int32_t tl_gang_ok() { return 1; }
"""

VTCM = """
#pragma once
alignas(2048) static uint8_t shared_vtcm[2][1 << 16];
static uint8_t *tl_vtcm_arena() { return shared_vtcm[current_rank()]; }
static unsigned tl_vtcm_arena_bytes() { return sizeof shared_vtcm[0]; }
"""

# The decode simulator's queue, which copies at the wait that retires a group.
# EAGER copies at submission. Both log the copies of shared buffers.
LOG = """
struct Access { const char *begin, *end; int rank; bool write; unsigned from, until; };
static Access accesses[1 << 14];
static unsigned n_accesses;
static bool is_shared(const char *p);
static int log_access(const char *p, unsigned bytes, bool write) {
  if (!is_shared(p)) return -1;
  assert(n_accesses < sizeof accesses / sizeof *accesses);
  int r = current_rank();
  accesses[n_accesses] = {p, p + bytes, r, write, left[r], ~0u};
  return n_accesses++;
}
static bool ordered(const Access &a, const Access &b) { return a.until < b.from; }
static int check_accesses() {
  for (unsigned i = 0; i < n_accesses; ++i)
    for (unsigned j = 0; j < i; ++j) {
      Access &a = accesses[i], &b = accesses[j];
      if (a.rank != b.rank && (a.write || b.write) && a.begin < b.end && b.begin < a.end && !ordered(a, b) && !ordered(b, a)) {
        printf("unordered accesses at barriers %u-%u and %u-%u\\n", a.from, a.until, b.from, b.until);
        return 1;
      }
    }
  n_accesses = 0;
  return 0;
}
"""


def _dma_stub() -> str:
    text = DMA.replace("#pragma once\n", "#pragma once\n" + LOG)
    for old, new in (
        ("rows, group; } q[D];", "rows, group; int log[2]; } q[D];"),
        (
            "bytes, rows, dma.committed};",
            "bytes, rows, dma.committed,\n    {log_access((const char*)src, (rows - 1) * ss + bytes, false),"
            " log_access((const char*)dst, (rows - 1) * ds + bytes, true)}};\n"
            "  if (EAGER) for (unsigned r = 0; r < rows; ++r) memcpy((char*)dst + r * ds, (const char*)src + r * ss, bytes);",
        ),
        (
            "for (unsigned r = 0; r < c.rows; ++r) memcpy(c.dst",
            "for (int i : c.log) if (i >= 0) accesses[i].until = entered[current_rank()];\n"
            "    if (!EAGER) for (unsigned r = 0; r < c.rows; ++r) memcpy(c.dst",
        ),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text


CTYPES = {"int4": "int8_t", "int8": "int8_t", "int32": "int32_t", "float16": "half", "float32": "float"}


class SimSession(HostSession):
    """HostSession's buffers with the real kernels. The first pipeline call
    builds one program for its stages, which every later call must repeat."""

    directory = None
    eager = False

    def _free(self, bid, allocation):
        allocation.alive = False
        self.storage[bid] = bytearray()

    @classmethod
    def of_lowered(cls, lowered, **options):
        self = super().of_lowered(lowered, **options)
        self.sources = [src for _, src, _, _ in lowered]
        self.program = None
        return self

    def _build(self, calls):
        tmp = SimSession.directory / f"sim{len(list(SimSession.directory.iterdir()))}"
        headers = tmp / "tl_templates/hexagon"
        headers.mkdir(parents=True)
        for name, text in (("worker", ""), ("vtcm", VTCM), ("dma", _dma_stub()), ("cooperative", WORKERS)):
            (headers / f"{name}.h").write_text(text)
        (tmp / "fibers.h").write_text(FIBERS)
        used = sorted({kernel.index for gang in calls for kernel, _, _ in gang})
        for k in used:
            (tmp / f"kernel{k}.cc").write_text(f"#define decode_kernel decode{k}\n{self.sources[k]}\n#undef decode_kernel\n")
        self.live = [i for i, data in enumerate(self.storage) if data]
        members, shared = [], set()
        for g, gang in enumerate(calls):
            for r, (kernel, _, args) in enumerate(gang):
                named = args[: len(kernel.plans) - 3 - (len(gang) == 2)]
                pointers = [f"({CTYPES[str(p.dtype)]}*)(b{b.id} + {b.offset})" for p, b in zip(kernel.params, named)]
                scalars = [str(r)] * (len(gang) == 2) + ["pos0", "forced", "first + t"]
                members.append(f"static void member{g}_{r}(void *) {{ status |= decode{kernel.index}({', '.join(pointers + scalars)}); }}")
            if len(gang) == 2:
                ids = [{b.id for b in args if isinstance(b, runtime.DeviceBuffer)} for _, _, args in gang]
                shared |= ids[0] & ids[1]
        runs = []
        for g, gang in enumerate(calls):
            runs += [f"fiber_start({1 + r}, {r}, member{g}_{r}, 0);" for r in range(len(gang))]
            runs.append("while (fibers[1].live || fibers[2].live) fiber_yield();")
            runs.append("if (status || check_accesses()) return 3;")
        nl = "\n"
        sizes = {i: len(self.storage[i]) for i in self.live}
        (tmp / "sim.cc").write_text(f"""
#include <assert.h>
#include <hexagon_standalone.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define EAGER {int(SimSession.eager)}
#include "fibers.h"
#include <tl_templates/hexagon/common.h>
#include <tl_templates/hexagon/cooperative.h>
{nl.join(f'#include "kernel{k}.cc"' for k in used)}
{nl.join(f"alignas(128) static uint8_t b{i}[{n}];" for i, n in sizes.items())}
static bool is_shared(const char *p) {{
  const uint8_t *q = (const uint8_t*)p;
  return {" || ".join(f"(q >= b{i} && q < b{i} + sizeof b{i})" for i in sorted(shared)) or "false"};
}}
static int pos0, forced, first, t, status;
{nl.join(members)}
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  int head[4];
  if (!in || !out || !fread(head, sizeof head, 1, in)) return 1;
  pos0 = head[0], forced = head[1], first = head[2];
  {nl.join(f"if (!fread(b{i}, sizeof b{i}, 1, in)) return 2;" for i in sizes)}
  if (fgetc(in) != EOF) return 2;
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  fibers[0].live = true;
  for (t = 0; t < head[3]; ++t) {{
    {nl.join(runs)}
  }}
  {nl.join(f"fwrite(b{i}, 1, sizeof b{i}, out);" for i in sizes)}
  return fclose(out);
}}
""")
        flags = "-mv73 -mhvx -mhvx-length=128B -O2 -std=c++17 -fno-exceptions -mllvm --disable-handle-qfp -mllvm -hexagon-insert=false"
        command = [_tool("hexagon-clang++"), *flags.split(), "-I", tmp, "-I", ROOT / "src", tmp / "sim.cc", "-o", tmp / "sim"]
        subprocess.run(command, check=True, timeout=600)
        return tmp

    def pipeline(self, calls, steps, *, control=None):
        _, groups, _ = self._pipeline_plan(calls)
        gangs = [stage if isinstance(stage, list) else [stage] for stage in calls]
        assert (control is not None) == (len(gangs[0]) == 2)
        layout = [[(k.index, [(b.id, b.offset) for b in args if isinstance(b, runtime.DeviceBuffer)]) for k, _, args in g] for g in gangs]
        if self.program is None:
            self.program, self.layout = self._build(gangs), layout
        assert layout == self.layout
        pos0, forced, step = gangs[0][0][2][-3:]
        with (self.program / "in.bin").open("wb") as f:
            f.write(struct.pack("4i", pos0, forced, step.first, steps))
            for i in self.live:
                f.write(self.storage[i])
        sim = [_tool("hexagon-sim"), "-mv73", "--simulated_returnval", self.program / "sim", "--", "in.bin", "out.bin"]
        subprocess.run(sim, cwd=self.program, check=True, timeout=1800)
        with (self.program / "out.bin").open("rb") as f:
            for i in self.live:
                self.storage[i][:] = f.read(len(self.storage[i]))
            assert not f.read(1)


@pytest.fixture
def sim_session(monkeypatch, tmp_path):
    from tilelang.hexagon.runtime import config

    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(runtime, "Session", SimSession)
    monkeypatch.setattr(SimSession, "directory", tmp_path)


def _run(path, **options) -> tuple:
    """Greedy, scored, sampled and chat tokens, and the tensors they leave."""
    d = Decoder(path, max_pos=128, max_tokens=32, prefill_rows=None, **options)
    try:
        prompt = [1, 523, 77, 3001]
        ids, logits = d.run(prompt, 0, 7, len(prompt))
        tensors = [logits, d.conv_states(), *(t for k, v, _ in d.kv_positions(7) for t in (k, v))]
        scores = d.score([4095, 2048, 2047, 9, 1024])
        d.reset()
        sampled, logits = d.run(prompt, 0, 5, len(prompt), 1.5, 37)
        tensors.append(logits)
        # The second turn departs from the first after its prompt.
        reply = next(d.stream(prompt, 3, chunk=3, reuse=True))
        turn = [t for part in d.stream([*prompt, reply[0], 91, 7], 2, chunk=2, reuse=True) for t in part]
        tensors.append(d.conv_states())
        return (ids, scores, sampled, reply, turn), tensors
    finally:
        d.close()


@pytest.fixture(scope="module")
def layer_split():
    return {}


@pytest.mark.parametrize("eager", [False, True], ids=["late_dma", "early_dma"])
@pytest.mark.parametrize("processes", [2, 4])
def test_gangs_match_the_layer_split(moe_bundle, sim_session, monkeypatch, layer_split, processes, eager):
    _, path = moe_bundle
    if not layer_split:
        layer_split["run"] = _run(path, processes=1)
    monkeypatch.setattr(SimSession, "eager", eager)
    values, tensors = _run(path, tensor_parallel=True, processes=processes)
    want, want_tensors = layer_split["run"]
    assert values == want
    assert all(torch.isfinite(t).all() for t in tensors)
    for a, b in zip(tensors, want_tensors, strict=True):
        assert torch.equal(a, b)
