"""The staged LFM2-MoE Q4 decode on the SDK's instruction simulator, against
the host decode reference (test_tilelang_hexagon_llm_lfm2_moe_decode.py).

Four standalone HVX threads and a barrier stand in for QuRT, and a DMA copy
happens at the first wait that retires it, so that a wrong wait count reads a
stale ring slot. The kernels' generated code is unchanged. One executable
runs every stage of a placement, a step after another, as a pipeline does.
"""

import os
import subprocess

import numpy as np
import pytest

from tilelang.hexagon.runtime.session import lower_kernels
from test_tilelang_hexagon_llm_lfm2_moe_decode import (
    LOGITS_TOL,
    MAX_POS,
    MAX_TOKENS,
    PROMPT,
    ROOT,
    SPLIT_IDS,
    SPLITS,
    STATE_TOL,
    STEPS,
    check_run,
    moe_bundle as moe_bundle,
    nbytes,
    stage_inputs,
    stage_kernel,
    stages,
)
from test_tilelang_hexagon_llm_lfm_decode_sim import _tool

from engine.weights import bundle

pytestmark = pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")

# The tokens and the residual are one buffer for every stage, as in a pipeline.
SHARED = ("tokens", "xs")

WORKERS = """
#pragma once
alignas(2048) static uint8_t arenas[4][1 << 20], stacks[4][1 << 18];
static unsigned arrived, epoch;
static unsigned tl_vtcm_worker_arenas(unsigned n, unsigned shared = 0) { assert(n <= sizeof arenas[0]); return n; }
template<class DMA> struct tl_cooperative_dma_scope {
  tl_cooperative_dma_scope(DMA&, int) {}
};
template<class DMA> int tl_cooperative_checkpoint(int, DMA&) {
  // Publish even the HVX stores before arrival, as in cooperative.h.
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  unsigned e = __atomic_load_n(&epoch, __ATOMIC_ACQUIRE);
  if (__atomic_add_fetch(&arrived, 1, __ATOMIC_ACQ_REL) == 4) {
    __atomic_store_n(&arrived, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&epoch, e + 1, __ATOMIC_RELEASE);
  }
  while (__atomic_load_n(&epoch, __ATOMIC_ACQUIRE) == e) asm volatile("pause(#32)");
  return TL_OK;
}
template<bool, class Body> int tl_cooperative_parallel_for(int n, int workers, unsigned, Body body) {
  assert(n == 4 && workers == 4);
  struct Job { Body *body; int i; } jobs[4];
  auto run = [](void *p) {
    Job &j = *(Job*)p;
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    int rc = (*j.body)(j.i, arenas[j.i]);
    assert(rc == TL_OK);
    SIM_RELEASE_HVX;
  };
  for (int i = 0; i < 4; ++i) {
    jobs[i] = {&body, i};
    if (i) thread_create(run, stacks[i] + sizeof stacks[i], i, &jobs[i]);
  }
  run(jobs);
  thread_join(14);
  return TL_OK;
}
"""

# The VTCM that the workers share: the layer's router.
VTCM = """
#pragma once
alignas(2048) static uint8_t shared_vtcm[1 << 16];
static uint8_t *tl_vtcm_arena() { return shared_vtcm; }
static unsigned tl_vtcm_arena_bytes() { return sizeof shared_vtcm; }
"""

# Each copy waits in its group until a wait retires the group. Fail on a
# slot that a pending copy still fills, and on an undrained exit.
DMA = """
#pragma once
template<unsigned D, unsigned G> struct tl_hexagon_dma_async_context {
  struct Copy { char *dst; const char *src; unsigned ds, ss, bytes, rows, group; } q[D];
  unsigned head = 0, tail = 0, committed = 0;
  int status = TL_OK;
  ~tl_hexagon_dma_async_context() { assert(head == tail); }
};
template<unsigned D, unsigned G>
int tl_hexagon_dma_async_submit(tl_hexagon_dma_async_context<D,G>& dma, void *dst, const void *src,
                                unsigned ds, unsigned ss, unsigned bytes, unsigned rows, int) {
  assert(dma.tail - dma.head < D && rows >= 1);
  char *end = (char*)dst + (rows - 1) * ds + bytes;
  for (unsigned i = dma.head; i < dma.tail; ++i) {
    auto &other = dma.q[i % D];
    char *other_end = other.dst + (other.rows - 1) * other.ds + other.bytes;
    assert(end <= other.dst || other_end <= (char*)dst);
  }
  dma.q[dma.tail++ % D] = {(char*)dst, (const char*)src, ds, ss, bytes, rows, dma.committed};
  return TL_OK;
}
template<class Q> int tl_hexagon_dma_async_commit(Q& dma) { ++dma.committed; return TL_OK; }
template<unsigned D, unsigned G>
int tl_hexagon_dma_async_wait(tl_hexagon_dma_async_context<D,G>& dma, unsigned pending) {
  while (dma.head != dma.tail && dma.q[dma.head % D].group + pending < dma.committed) {
    auto &c = dma.q[dma.head++ % D];
    for (unsigned r = 0; r < c.rows; ++r) memcpy(c.dst + r * c.ds, c.src + r * c.ss, c.bytes);
  }
  return TL_OK;
}
static int tl_hexagon_cache_writeback(const void *, uint32_t, uint32_t, uint32_t) { return TL_OK; }
#define tl_hexagon_dma_compact_load_context tl_hexagon_dma_async_context
#define tl_hexagon_dma_compact_submit tl_hexagon_dma_async_submit
#define tl_hexagon_dma_compact_commit tl_hexagon_dma_async_commit
#define tl_hexagon_dma_compact_wait tl_hexagon_dma_async_wait
"""

CTYPES = {"int4": "int8_t", "int8": "int8_t", "int32": "int32_t", "float16": "half", "float32": "float"}
# Written after each step, by stage (x, part) or once (the rest).
STEP_OUTPUTS = ("tokens", "xs", "logits", "scores")
STATE = ("kv_k", "kv_v", "conv_state")


def _array(i, name):
    return name if name in SHARED else f"s{i}_{name.replace('.', '_')}"


def run_in_simulator(tmp_path, arch, c, path, parts, steps=STEPS) -> dict:
    """Run the stage kernels of `parts` for `steps` steps: the run for check_run."""
    header = bundle.read_header(path)
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}
    target = {"kind": "hexagon", "mcpu": "hexagon" + arch}
    headers = tmp_path / "tl_templates/hexagon"
    headers.mkdir(parents=True)
    for name, text in (("worker", ""), ("vtcm", VTCM), ("dma", DMA), ("cooperative", WORKERS)):
        (headers / f"{name}.h").write_text(text)
    args, calls, decls, reads, inputs = [], [], [], [], []
    for i, layers in enumerate(parts):
        a = stage_kernel.stage_shapes(c, shapes, layers, MAX_POS, MAX_TOKENS)
        func = stage_kernel.make_decode(c, shapes, MAX_POS, MAX_TOKENS, layers).with_attr("global_symbol", f"stage{i}")
        ((name, src, _, _),) = lower_kernels([(func, [])], target=target)
        (tmp_path / f"stage{i}.cc").write_text(src)
        data = stage_inputs(c, header, path, layers, a)
        for arg, (shape, dtype) in a.items():
            if arg in SHARED and i:
                continue
            decls.append(f"alignas(128) static uint8_t {_array(i, arg)}[{nbytes((shape, dtype))}];")
            reads.append(f"if (!fread({_array(i, arg)}, sizeof {_array(i, arg)}, 1, in)) return 2;")
            inputs.append(data[arg])
        params = [f"({CTYPES[a[arg][1]]}*){_array(i, arg)}" for arg in stage_kernel.BUFFER_ARGS]
        calls.append(f"if ({name}({', '.join(params)}, 0, {len(PROMPT)}, t)) return 3;")
        args.append(a)
    last = len(parts) - 1
    writes = [f"fwrite({_array(last if k in ('logits', 'scores') else 0, k)}, 1, sizeof {_array(last, k)}, out);" for k in STEP_OUTPUTS]
    writes += [f"fwrite({_array(i, k)}, 1, sizeof {_array(i, k)}, out);" for i in range(len(parts)) for k in ("x", "part")]
    state = [f"fwrite({_array(i, k)}, 1, sizeof {_array(i, k)}, out);" for i in range(len(parts)) for k in STATE]
    includes = "".join(f'#include "stage{i}.cc"\n' for i in range(len(parts)))
    (tmp_path / "sim.cc").write_text(f"""
#include <assert.h>
#include <hexagon_standalone.h>
#include <stdio.h>
#include <string.h>
{includes}
{chr(10).join(decls)}
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 1;
  {chr(10).join(reads)}
  if (fgetc(in) != EOF) return 2;
  for (int t = 0; t < {steps}; ++t) {{
    {chr(10).join(calls)}
    {chr(10).join(writes)}
  }}
  {chr(10).join(state)}
  return fclose(out);
}}
""")
    with (tmp_path / "in.bin").open("wb") as f:
        for data in inputs:
            f.write(data.tobytes())
    exe = tmp_path / "sim"
    flags = [
        "-mhvx",
        "-mhvx-length=128B",
        "-O2",
        "-std=c++17",
        "-fno-exceptions",
        "-mllvm",
        "--disable-handle-qfp",
        "-mllvm",
        "-hexagon-insert=false",
    ]
    subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", tmp_path, "-I", ROOT / "src", tmp_path / "sim.cc", "-o", exe],
        check=True,
        timeout=600,
    )
    sim = [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", tmp_path / "in.bin", tmp_path / "out.bin"]
    subprocess.run(sim, cwd=tmp_path, check=True, timeout=1800)

    def read(f, arg):
        shape, dtype = arg
        return np.frombuffer(f.read(nbytes(arg)), np.int32 if dtype == "int32" else np.float32).copy()

    run = {"steps": [], "state": []}
    with (tmp_path / "out.bin").open("rb") as f:
        for _ in range(steps):
            step = {k: read(f, args[last if k in ("logits", "scores") else 0][k]) for k in STEP_OUTPUTS}
            outputs = [{k: read(f, a[k]) for k in ("x", "part")} for a in args]
            step["x"], step["part"] = [o["x"] for o in outputs], [o["part"] for o in outputs]
            run["steps"].append(step)
        run["state"] = [{k: read(f, a[k]) for k in STATE} for a in args]
        assert not f.read(1)
    return run


@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("cuts", SPLITS, ids=SPLIT_IDS)
def test_stages_match_the_reference(moe_bundle, arch, cuts, tmp_path):
    c, path = moe_bundle
    parts = stages(c, cuts)
    run = run_in_simulator(tmp_path, arch, c, path, parts)
    check_run(c, path, parts, run, logits_tol=LOGITS_TOL, state_tol=STATE_TOL, label=f"{arch}, {len(parts)} stage(s)")
