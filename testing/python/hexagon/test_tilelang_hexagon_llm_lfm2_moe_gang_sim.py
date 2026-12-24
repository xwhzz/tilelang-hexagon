"""Tensor-parallel LFM2-MoE decode and W8A8 prefill on the SDK's instruction
simulator, bit for bit against the layer split.

The simulator has one cDSP. Here both members of a gang are fibers of one
program: each grid worker runs until its next local or gang barrier. The
Decoder plans, loads and binds as on the board, into host memory, and each
pipeline call runs its real kernels in the simulator on those buffers.

A DMA copy happens as late as its wait allows, or at once, and both must give
the same bits. Every copy of a shared buffer is also logged with the gang
barriers around it. Overlapping accesses of the two members, one of them a
write, must have a barrier between them.

The simulator has no HMX. The prefill's GEMMs run on a stand-in with the same
operand layouts (HMX, HMX_INT), for both placements, so that whole batches
compare. What this cannot show: HMX's own arithmetic and its sharing between
workers, caches, DMA hardware, races between a member's own workers, and two
cDSPs that run at once.
"""

import os
import struct
import subprocess

import pytest
import torch

from tilelang.hexagon.runtime import session as runtime
from test_tilelang_hexagon_llm_lfm2_moe_decode import ROOT
from test_tilelang_hexagon_llm_lfm2_moe_decode_sim import DMA
from test_tilelang_hexagon_llm_lfm2_moe_prefill import HOST_MEDIAN_TOL, HOST_TOL
from test_tilelang_hexagon_llm_lfm2_moe_stages import HostSession, moe_bundle as moe_bundle
from test_tilelang_hexagon_llm_lfm_decode_sim import _tool

from engine.kernels.lfm import prefill_moe_w8a8 as moe_prefill
from engine.runtime.decoder import Decoder
from engine.weights.evaluate import BundleModel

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
alignas(2048) static uint8_t stacks[11][1 << 18];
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
// Gang barriers that each member entered and left. From the barrier `failing`
// on none waits, as after a timeout.
static unsigned entered[2], left[2], failing;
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
  if (failing && entered[r] >= failing) return -1;
  while (entered[1 - r] < entered[r]) fiber_yield();
  ++left[r];
  return 0;
}
static int32_t tl_gang_ok() { return !failing || entered[current_rank()] < failing; }
"""

VTCM = """
#pragma once
alignas(2048) static uint8_t shared_vtcm[2][1 << 21];
static uint8_t *tl_vtcm_arena() { return shared_vtcm[current_rank()]; }
static unsigned tl_vtcm_arena_bytes() { return sizeof shared_vtcm[0]; }
"""

# The decode simulator's queue, which copies at the wait that retires a group.
# EAGER copies at submission. Both log the copies of shared buffers.
LOG = """
struct Access { const char *begin; unsigned stride, bytes, rows; int rank; bool write; unsigned from, until; };
static Access accesses[1 << 18];
static unsigned n_accesses;
static bool is_shared(const char *p);
static int log_access(const char *p, unsigned stride, unsigned bytes, unsigned rows, bool write) {
  if (!is_shared(p)) return -1;
  assert(n_accesses < sizeof accesses / sizeof *accesses);
  int r = current_rank();
  accesses[n_accesses] = {p, stride, bytes, rows, r, write, left[r], ~0u};
  return n_accesses++;
}
// Whether a barrier other than `omitted` lies between a and b.
static bool ordered(const Access &a, const Access &b, unsigned omitted) {
  return a.until + (a.until < omitted && omitted <= b.from) < b.from;
}
static bool overlap(const Access &a, const Access &b) {
  if (b.rows < a.rows) return overlap(b, a);
  int last = (int)(b.rows - 1) * (int)b.stride + (int)b.bytes;
  for (unsigned i = 0; i < a.rows; ++i) {
    // Relative to b, whose row k is [k * stride, k * stride + bytes).
    int lo = a.begin + i * a.stride - b.begin, hi = lo + (int)a.bytes;
    if (hi <= 0 || lo >= last) continue;
    if (b.rows == 1) return true;
    int k = lo <= 0 ? 0 : lo / (int)b.stride;
    for (; k < (int)b.rows && k * (int)b.stride < hi; ++k)
      if (k * (int)b.stride + (int)b.bytes > lo) return true;
  }
  return false;
}
static bool unordered_accesses(unsigned omitted) {
  unsigned span = 0;
  for (unsigned i = 0; i < n_accesses; ++i) {
    assert(accesses[i].until != ~0u);
    if (accesses[i].until - accesses[i].from > span) span = accesses[i].until - accesses[i].from;
  }
  for (unsigned i = 0; i < n_accesses; ++i)
    for (unsigned j = i; j-- > 0;) {
      Access &a = accesses[i], &b = accesses[j];
      // The members' counts of barriers differ by one at most.
      if (b.from + span + 2 < a.from) break;
      if (a.rank != b.rank && (a.write || b.write) && !ordered(a, b, omitted) && !ordered(b, a, omitted) && overlap(a, b)) {
        if (!omitted) printf("unordered accesses at barriers %u-%u and %u-%u\\n", a.from, a.until, b.from, b.until);
        return true;
      }
    }
  return false;
}
// The first of the barriers up to `barriers` without which every access would
// still be ordered, or 0.
static unsigned needless_barrier(unsigned barriers) {
  for (unsigned i = 1; i <= barriers; ++i)
    if (!unordered_accesses(i)) return i;
  return 0;
}
"""

# HMX's accumulator for fp16 tiles, 32 rows of 32 qf32 sums. The GEMMs' own
# loops and epilogues (hmx_gemm.h) run on it.
HMX = """
#pragma once
#include <hexagon_protos.h>
#include <hexagon_types.h>
#define TL_HMX_INLINE static inline __attribute__((unused, always_inline))
#define TL_HMX_T 32
#define TL_HMX_TILE_ELMS 1024
#define TL_HMX_TILE_BYTES 2048
static HVX_Vector hmx_acc[32], hmx_cvt[16];
static void tl_hmx_unit_acquire() {}
static void tl_hmx_unit_release() {}
static void tl_hmx_set_scales(const void *) {}
static void tl_hmx_clear_acc() { for (auto &v : hmx_acc) v = Q6_V_vzero(); }
static __attribute__((noinline)) void tl_hmx_mac_tiles(const __fp16 *a, const __fp16 *w, size_t n, unsigned last = 32) {
  const uint16_t *bits = (const uint16_t *)a;
  for (int r = 0; r < 32; ++r)
    for (size_t t = 0; t < n; ++t)
      for (unsigned k = 0; k < (t + 1 == n ? last : 32); k += 2) {
        const uint16_t *pair = bits + t * 1024 + r / 2 * 64 + 2 * k + r % 2;
        HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(Q6_V_vsplat_R(pair[0] | pair[2] << 16), ((const HVX_Vector *)(w + t * 1024))[k / 2]);
        hmx_acc[r] = Q6_Vqf32_vadd_Vqf32Vqf32(hmx_acc[r], Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p)));
      }
}
static void tl_hmx_convert_acc(int) {
  for (int i = 0; i < 16; ++i) hmx_cvt[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hmx_acc[2 * i + 1], hmx_acc[2 * i]));
}
static void tl_hmx_store_cvt(__fp16 *o) { memcpy(o, hmx_cvt, sizeof hmx_cvt); }
"""

# The integer GEMM that the prefill calls, one row at a time in HVX.
HMX_INT = """
#pragma once
#include <tl_templates/hexagon/hmx_gemm.h>
template <bool Shared, bool Paired>
static __attribute__((noinline)) void tl_hexagon_hmx_gemm_int_requant(
    int M, int N, int K, int16_t *c, int ldc, const uint8_t *a, int a_row_tile_bytes, const int8_t *b,
    int panel_bytes, const int32_t *bias, const int32_t *shift, uint8_t *, uint32_t *) {
  constexpr int groups = Paired ? 2 : 1;
  assert(M % 64 == 0 && N % (32 * groups) == 0 && K % 32 == 0);
  for (int q = 0; q < M / 4; ++q) {
    // Register q % 16 of each tile holds four rows of 32 columns, interleaved.
    alignas(128) static uint8_t rows[256][128];
    assert(K / 32 <= 256);
    for (int k = 0; k < K / 32; ++k) {
      HVX_Vector v = ((const HVX_Vector *)(a + q / 16 * a_row_tile_bytes + k * 2048))[q % 16];
      *(HVX_Vector *)rows[k] = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(v));
    }
    for (int i = 0; i < 4; ++i) {
      for (int n = 0; n < N / 32; ++n) {
        const int8_t *w = b + n / groups * panel_bytes + n % groups * 1024;
        HVX_Vector sum = Q6_V_vzero();
        for (int k = 0; k < K / 32; ++k)
          for (int g = 0; g < 8; ++g)
            sum = Q6_Vw_vrmpyacc_VwVubVb(sum, Q6_V_vsplat_R(((const int32_t *)(rows[k] + i * 32))[g]),
                                         ((const HVX_Vector *)(w + k * groups * 1024))[g]);
        HVX_Vector by = Q6_Vw_vmin_VwVw(((const HVX_UVector *)(shift + n * 32))[0], Q6_V_vsplat_R(31));
        sum = Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(sum, ((const HVX_UVector *)(bias + n * 32))[0]), by);
        alignas(128) int16_t out[64];
        *(HVX_Vector *)out = Q6_Vh_vpacke_VwVw(sum, sum);
        memcpy(c + (4 * q + i) * ldc + n * 32, out, 64);
      }
    }
  }
}
"""


def _dma_stub() -> str:
    text = DMA.replace("#pragma once\n", "#pragma once\n" + LOG)
    for old, new in (
        ("rows, group; } q[D];", "rows, group; int log[2]; } q[D];"),
        # Pending copies may interleave columns of the same rows.
        (
            "assert(end <= other.dst || other_end <= (char*)dst);",
            "assert(!overlap({(char*)dst, ds, bytes, rows}, {other.dst, other.ds, other.bytes, other.rows}));",
        ),
        (
            "bytes, rows, dma.committed};",
            "bytes, rows, dma.committed,\n    {log_access((const char*)src, ss, bytes, rows, false),"
            " log_access((const char*)dst, ds, bytes, rows, true)}};\n"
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


CTYPES = {
    "int4": "int8_t",
    "int8": "int8_t",
    "uint8": "uint8_t",
    "int64": "int64_t",
    "int32": "int32_t",
    "float16": "half",
    "float32": "float",
}


class SimSession(HostSession):
    """HostSession's buffers with the real kernels. The first pipeline call
    of the decode, and of the prefill, builds one program for its stages,
    which every later call of it must repeat. A test can fail a call's gang
    barriers from one on, or check that its first `needed` are all needed."""

    directory = None
    eager = False
    needed = failing = 0

    def _free(self, bid, allocation):
        allocation.alive = False
        self.storage[bid] = bytearray()

    @classmethod
    def of_lowered(cls, lowered, **options):
        self = super().of_lowered(lowered, **options)
        self.sources = [(name, src) for name, src, _, _ in lowered]
        self.programs = {}
        return self

    def _build(self, calls):
        tmp = SimSession.directory / f"sim{len(list(SimSession.directory.iterdir()))}"
        headers = tmp / "tl_templates/hexagon"
        headers.mkdir(parents=True)
        for name, text in (
            ("worker", ""),
            ("vtcm", VTCM),
            ("dma", _dma_stub()),
            ("cooperative", WORKERS),
            ("hmx", HMX),
            ("hmx_gemm_int", HMX_INT),
        ):
            (headers / f"{name}.h").write_text(text)
        (tmp / "fibers.h").write_text(FIBERS)
        used = sorted({kernel.index for gang in calls for kernel, _, _ in gang})
        for k in used:
            name, source = self.sources[k]
            (tmp / f"kernel{k}.cc").write_text(f"#define {name} kernel{k}\n{source}\n#undef {name}\n")
        live = [i for i, data in enumerate(self.storage) if data]
        members, shared = [], set()
        for g, gang in enumerate(calls):
            for r, (kernel, _, args) in enumerate(gang):
                named = args[: len(kernel.plans) - 3 - (len(gang) == 2)]
                pointers = [f"({CTYPES[str(p.dtype)]}*)(b{b.id} + {b.offset})" for p, b in zip(kernel.params, named)]
                scalars = [str(r)] * (len(gang) == 2) + ["pos0", "forced", "first + t"]
                members.append(f"static void member{g}_{r}(void *) {{ status |= kernel{kernel.index}({', '.join(pointers + scalars)}); }}")
            if len(gang) == 2:
                ids = [{b.id for b in args if isinstance(b, runtime.DeviceBuffer)} for _, _, args in gang]
                shared |= ids[0] & ids[1]
        runs = []
        for g, gang in enumerate(calls):
            runs += [f"fiber_start({1 + r}, {r}, member{g}_{r}, 0);" for r in range(len(gang))]
            runs.append("while (fibers[1].live || fibers[2].live) fiber_yield();")
            runs.append("if (status || arrived[0] || arrived[1]) return 3;")
            runs.append("if (unordered_accesses(0)) return 4;")
            runs.append("if (needless_barrier(needed)) return 5;\n    n_accesses = 0;")
        nl = "\n"
        sizes = {i: len(self.storage[i]) for i in live}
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
static int pos0, forced, first, t, status, needed;
{nl.join(members)}
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  int head[6];
  if (!in || !out || !fread(head, sizeof head, 1, in)) return 1;
  pos0 = head[0], forced = head[1], first = head[2], needed = head[4], failing = head[5];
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
        return tmp, live

    def pipeline(self, calls, steps, *, control=None):
        _, groups, _ = self._pipeline_plan(calls)
        gangs = [stage if isinstance(stage, list) else [stage] for stage in calls]
        assert (control is not None) == (len(gangs[0]) == 2)
        layout = [[(k.index, [(b.id, b.offset) for b in args if isinstance(b, runtime.DeviceBuffer)]) for k, _, args in g] for g in gangs]
        key = gangs[0][0][0].index
        if key not in self.programs:
            self.programs[key] = (*self._build(gangs), layout)
        program, live, first_layout = self.programs[key]
        assert layout == first_layout
        pos0, forced, step = gangs[0][0][2][-3:]
        with (program / "in.bin").open("wb") as f:
            f.write(struct.pack("6i", pos0, forced, step.first, steps, self.needed, self.failing))
            for i in live:
                f.write(self.storage[i])
        sim = [_tool("hexagon-sim"), "-mv73", "--simulated_returnval", program / "sim", "--", "in.bin", "out.bin"]
        subprocess.run(sim, cwd=program, check=True, timeout=1800)
        with (program / "out.bin").open("rb") as f:
            for i in live:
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
    if "run" not in layer_split:
        layer_split["run"] = _run(path, processes=1)
    monkeypatch.setattr(SimSession, "eager", eager)
    values, tensors = _run(path, tensor_parallel=True, processes=processes)
    want, want_tensors = layer_split["run"]
    assert values == want
    assert all(torch.isfinite(t).all() for t in tensors)
    for a, b in zip(tensors, want_tensors, strict=True):
        assert torch.equal(a, b)


ROWS, SPLIT = 128, 168


def _prefill_prompt(c) -> list:
    return torch.randint(0, c.vocab, (SPLIT + 4,), generator=torch.Generator().manual_seed(9)).tolist()


def _check_emulation(c, path, tensors):
    """The stand-in's GEMMs compute: the layer split's last state is the
    host emulation's of the prefill, as the device's is."""
    host, prompt = BundleModel(path, token_batch=True, arch="v73", rows=ROWS), _prefill_prompt(c)
    state = host.new_state()
    with torch.no_grad():
        host.run(torch.tensor(prompt[:SPLIT]), state)
        host.run(torch.tensor(prompt[SPLIT:-1]), state)
    *cache, _ = tensors[-2 * len(c.attention_layers) - 1 :]
    want = [t for pair in zip(state.k, state.v) for t in pair]
    for got, t in zip(cache, want, strict=True):
        assert ((got - t).abs().amax(dim=(0, 2)) / t.abs().max()).median() <= HOST_MEDIAN_TOL
    conv = torch.stack(state.conv)
    assert (tensors[-2 * len(c.attention_layers) - 2] - conv).abs().max() <= HOST_TOL * conv.abs().max()


def _prefill_run(path, **options) -> tuple:
    """The prompt in two parts, the second from a position within a block:
    batches of 128, 40 and 3 rows. The states, the last batch's residual
    and the greedy tokens that follow."""
    d = Decoder(path, max_pos=512, max_tokens=320, prefill_rows=ROWS, **options)
    try:
        prompt = _prefill_prompt(d.c)
        n, tensors = len(prompt) - 1, []
        d.reset()
        for first, last in ((0, SPLIT), (SPLIT, n)):
            d.prefill(prompt[first:last], first)
            rows = (last - first - 1) % ROWS + 1
            residual = torch.frombuffer(bytearray(d.batch_x.read(rows * d.c.dim * 4)), dtype=torch.float32)
            tensors += [residual, d.conv_states(), *(t for k, v, _ in d.kv_positions(last) for t in (k, v))]
        if d.tensor_parallel:
            # Some experts had no rows in the last batch.
            args = dict(zip(moe_prefill.GANG_ARGS, d.stages[-1].prefill))
            m = d.c.moe
            words = torch.frombuffer(bytearray(args["routes"].read()), dtype=torch.int32).view(ROWS // 64, 2, -1)
            counts = words[..., 32 * (1 + 2 * m.top_k) :].reshape(-1, m.experts).sum(0)
            assert counts.sum() == 3 * m.top_k and (counts == 0).any()
        ids, logits = d.run(prompt[-1:], n, 3, 1)
        return ids, [*tensors, logits]
    finally:
        d.close()


@pytest.mark.parametrize("eager", [False, True], ids=["late_dma", "early_dma"])
@pytest.mark.parametrize("processes", [2, 4])
def test_prefill_gangs_match_the_layer_split(moe_bundle, sim_session, monkeypatch, layer_split, processes, eager):
    c, path = moe_bundle
    if "prefill" not in layer_split:
        layer_split["prefill"] = _prefill_run(path, processes=1)
        _check_emulation(c, path, layer_split["prefill"][1])
    monkeypatch.setattr(SimSession, "eager", eager)
    ids, tensors = _prefill_run(path, tensor_parallel=True, processes=processes)
    want, want_tensors = layer_split["prefill"]
    assert ids == want
    assert all(torch.isfinite(t).all() and t.any() for t in tensors)
    for i, (a, b) in enumerate(zip(tensors, want_tensors, strict=True)):
        assert torch.equal(a, b), i


def test_prefill_barriers(moe_bundle, sim_session, monkeypatch):
    """Without any one of its gang barriers a batch has unordered accesses,
    and after a failed one every worker still reaches the kernel's end."""
    _, path = moe_bundle
    d = Decoder(path, max_pos=512, max_tokens=320, prefill_rows=ROWS, tensor_parallel=True)
    try:
        # The embedding's, two dense layers' and three MoE layers'. The last
        # one is for the next batch.
        barriers = 1 + 2 * 4 + 3 * 5
        monkeypatch.setattr(SimSession, "needed", barriers - 1)
        d.prefill(_prefill_prompt(d.c)[:ROWS])
        monkeypatch.setattr(SimSession, "needed", 0)
        for barrier in (1, 12):
            monkeypatch.setattr(SimSession, "failing", barrier)
            d.prefill(_prefill_prompt(d.c)[:ROWS])
        monkeypatch.setattr(SimSession, "failing", 0)
        # One barrier more than the batch has cannot be needed.
        monkeypatch.setattr(SimSession, "needed", barriers + 1)
        with pytest.raises(subprocess.CalledProcessError) as error:
            d.prefill(_prefill_prompt(d.c)[:3])
        assert error.value.returncode == 5
    finally:
        d.close()
