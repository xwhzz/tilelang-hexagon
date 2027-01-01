"""Run both four-worker LFM2 Q4 kernels on the standalone Hexagon simulator."""

from math import prod
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from tilelang.hexagon.runtime.session import lower_kernels

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/hexagon/llm"))
from engine.kernels.lfm.decode_q4 import make_decode, rope_tables  # noqa: E402
from engine.runtime.lfm_q4 import DECODE  # noqa: E402
from engine.weights import bundle  # noqa: E402
from llm_test_utils import gptq_bundle as gptq_bundle  # noqa: E402
from llm_test_utils import tiny_bundle as tiny_bundle  # noqa: E402
from test_tilelang_hexagon_llm_lfm_decode_sim import _tool  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")
OUTPUTS = ("tokens", "scores", "logits", "kv_k", "kv_v", "conv_state")

# Provide four standalone HVX threads and a barrier in place of QuRT. The
# generated kernels, HVX arithmetic, scheduler page and ring are unchanged.
WORKERS = """
#pragma once
alignas(2048) static uint8_t arenas[4][1<<20], stacks[4][1<<17];
static unsigned arrived, epoch;
static unsigned tl_vtcm_worker_arenas(unsigned n) { assert(n <= sizeof arenas[0]); return n; }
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

# The Q4 stream submits one contiguous copy per group. Defer each copy
# until a wait retires it. Fail on live slot reuse or an undrained exit.
DMA = """
#pragma once
template<unsigned D, unsigned G> struct tl_hexagon_dma_async_context {
  struct Copy { void *dst; const void *src; unsigned bytes; } q[D];
  unsigned head = 0, tail = 0;
  int status = TL_OK;
  ~tl_hexagon_dma_async_context() { assert(head == tail); }
};
template<unsigned D, unsigned G>
int tl_hexagon_dma_async_submit(tl_hexagon_dma_async_context<D,G>& dma, void *dst, const void *src,
                                unsigned, unsigned, unsigned bytes, unsigned rows, int) {
  assert(rows == 1 && dma.tail - dma.head < D);
  for (unsigned i = dma.head; i < dma.tail; ++i) {
    auto &other = dma.q[i % D];
    assert((uintptr_t)dst + bytes <= (uintptr_t)other.dst || (uintptr_t)other.dst + other.bytes <= (uintptr_t)dst);
  }
  dma.q[dma.tail++ % D] = {dst, src, bytes};
  return TL_OK;
}
template<class Q> int tl_hexagon_dma_async_commit(Q&) { return TL_OK; }
template<unsigned D, unsigned G>
int tl_hexagon_dma_async_wait(tl_hexagon_dma_async_context<D,G>& dma, unsigned pending) {
  while (dma.tail - dma.head > pending) {
    auto &copy = dma.q[dma.head++ % D];
    memcpy(copy.dst, copy.src, copy.bytes);
  }
  return TL_OK;
}
#define tl_hexagon_dma_compact_load_context tl_hexagon_dma_async_context
#define tl_hexagon_dma_compact_submit tl_hexagon_dma_async_submit
#define tl_hexagon_dma_compact_commit tl_hexagon_dma_async_commit
#define tl_hexagon_dma_compact_wait tl_hexagon_dma_async_wait
"""

DRIVER = """
#include <assert.h>
#include <hexagon_standalone.h>
#include <initializer_list>
#include <stdio.h>
#include <tl_templates/hexagon/schedule.h>
alignas(128) static uint32_t page[tl_sched::bytes / 4];
static bool cancel;
static int emit(int tag, int value) {
  int rc = tl_sched_emit(tag, value);
  if (cancel && tl_gang::load(tl_gang::line(page, tl_sched::writes)) == 2)
    tl_gang::publish(tl_gang::line(page, tl_sched::cancel), 1);
  return rc;
}
#define tl_sched_emit emit
#include "plain.cc"
#include "stream.cc"
DECLARATIONS
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 1;
  READS
  auto run = [&](bool stream, int n, float inv, int stop=-1, bool request=false) {
    memset(page, 0, sizeof page);
    tl_sched::active = {page};
    cancel = request;
    memset(kv_k, 0, sizeof kv_k);
    memset(kv_v, 0, sizeof kv_v);
    memset(conv_state, 0, sizeof conv_state);
    memset(tokens, 0xff, sizeof tokens);
    memset(scores, 0xa5, sizeof scores);
    memset(logits, 0xa5, sizeof logits);
    memset(stops, 0xff, sizeof stops);
    tokens[0] = 1; tokens[1] = 523;
    sampling[0] = inv; sampling[1] = 17;
    if (stop >= 0 || n == 1) stops[0] = tokens[1]; // forced, must not stop
    stops[7] = stop;
    int rc = stream ? STREAM_CALL : PLAIN_CALL;
    assert(!rc);
    WRITES
    unsigned count = tl_gang::load(tl_gang::line(page, tl_sched::writes));
    assert(count <= 8);
    fwrite(&count, 4, 1, out);
    fwrite(page + 32 * tl_sched::rings, 16, count, out);
  };
  for (bool stream : {false, true}) run(stream, 1, 0);
  for (bool stream : {false, true}) run(stream, 4, 0);
  for (bool stream : {false, true}) run(stream, 4, 1.25f);
  run(false, 3, 1.25f);
  run(true, 7, 1.25f, tokens[3]);
  run(true, 7, 1.25f, -1, true);
  return fclose(out);
}
"""


def _lower(tmp_path, kernel, func, arch="v79"):
    ((name, src, _, _),) = lower_kernels([(func, [])], target={"kind": "hexagon", "mcpu": "hexagon" + arch})
    (tmp_path / f"{kernel}.cc").write_text(src)
    return name, [func.buffer_map[p].name for p in func.params[:-3]]


def _build(tmp_path, source, func, inputs, arch="v79"):
    headers = tmp_path / "tl_templates/hexagon"
    headers.mkdir(parents=True)
    for name, text in (("worker", ""), ("vtcm", ""), ("dma", DMA), ("cooperative", WORKERS)):
        (headers / f"{name}.h").write_text(text)
    (tmp_path / "HAP_perf.h").write_text("static unsigned long long HAP_perf_get_qtimer_count() { return 0; }\n")
    (tmp_path / "qurt.h").write_text("#define QURT_TIMER_MIN_DURATION 1\nstatic void qurt_sleep(int) {}\n")
    types = {"int4": "int8_t", "int8": "int8_t", "int32": "int32_t", "float16": "half", "float32": "float"}
    sizes = {}
    decls = []
    for p in func.params[:-3]:
        buf = func.buffer_map[p]
        dtype = str(buf.dtype)
        size = prod(map(int, buf.shape)) // (2 if dtype == "int4" else 1)
        sizes[buf.name] = size
        decls.append(f"alignas(128) static {types[dtype]} {buf.name}[{size}];")
    driver, exe = tmp_path / "sim.cc", tmp_path / "sim"
    source = source.replace("DECLARATIONS", "\n".join(decls))
    source = source.replace("READS", "\n".join(f"if (!fread({a}, sizeof {a}, 1, in)) return 2;" for a in inputs))
    source = source.replace("WRITES", "\n".join(f"fwrite({a}, sizeof {a}, 1, out);" for a in OUTPUTS))
    driver.write_text(source)
    flags = [
        f"-m{arch}",
        "-mhvx",
        "-mhvx-length=128B",
        "-std=c++17",
        "-fno-exceptions",
        "-O2",
        "-mllvm",
        "--disable-handle-qfp",
        "-mllvm",
        "-hexagon-insert=false",
    ]
    subprocess.run([_tool("hexagon-clang++"), *flags, "-I", tmp_path, "-I", ROOT / "src", driver, "-o", exe], check=True, timeout=180)
    return sizes


def _simulate(tmp_path, arch="v79"):
    exe, inputs, output = (tmp_path / f for f in ("sim", "in.bin", "out.bin"))
    subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", inputs, output], cwd=tmp_path, check=True, timeout=300
    )
    return output


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_q4_loop_matches_exact_prefix(gptq_bundle, tmp_path, arch):
    c, path = gptq_bundle
    h = bundle.read_header(path)
    shapes = {k: tuple(v["shape"]) for k, v in h["tensors"].items()}
    plain = make_decode(c, shapes, 64, 8)
    stream = make_decode(c, shapes, 64, 8, stream=True).with_attr("global_symbol", "stream_decode")
    source = DRIVER
    for kernel, func in (("plain", plain), ("stream", stream)):
        name, args = _lower(tmp_path, kernel, func, arch)
        source = source.replace(kernel.upper() + "_CALL", f"{name}({', '.join(args)}, 0, n, 2)")
    sizes = _build(tmp_path, source, stream, args[: len(DECODE) + 2], arch)
    with (tmp_path / "in.bin").open("wb") as f:
        for key in DECODE:
            f.write(bundle.map_tensor(path, h, key).numpy().tobytes())
        for t in rope_tables(c, 64):
            f.write(t.numpy().tobytes())
    with _simulate(tmp_path, arch).open("rb") as f:

        def read(steps, streamed):
            data = {a: np.fromfile(f, np.int32, sizes[a]) for a in OUTPUTS}
            count = int(np.fromfile(f, np.uint32, 1)[0])
            assert count == (steps - 1 if streamed else 0)
            records = np.fromfile(f, np.int32, count * 4).reshape(count, 4)
            assert not records[:, :3].any()
            tokens = data["tokens"]
            np.testing.assert_array_equal(records[:, 3], tokens[2 : count + 2])
            assert tokens[:2].tolist() == [1, 523] and np.all(tokens[steps + 1 :] == -1)
            assert np.all((tokens[2 : steps + 1] >= 0) & (tokens[2 : steps + 1] < c.vocab))
            scores = data["scores"].view(np.uint32)
            assert scores[0] != 0xA5A5A5A5 and np.all(scores[1:] == 0xA5A5A5A5)
            return data

        for steps in (1, 4, 4, 3):
            reference = read(steps, False)
            for _ in range(2 if steps == 3 else 1):
                actual = read(steps, True)
                for name in OUTPUTS:
                    np.testing.assert_array_equal(actual[name], reference[name], err_msg=name)
        assert not f.read(1)


# Each Decoder has its own executable. Carry its buffers through successive
# calls, including across token windows. The host reads the ring after exit.
ONE_CALL = """
#include <assert.h>
#include <hexagon_standalone.h>
#include <stdio.h>
#include <tl_templates/hexagon/schedule.h>
#include "kernel.cc"
alignas(128) static uint32_t page[tl_sched::bytes / 4];
DECLARATIONS
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 1;
  READS
  int32_t params[3];
  if (!fread(params, sizeof params, 1, in) || fgetc(in) != EOF) return 3;
  tl_sched::active = {page};
  if (CALL) return 4;
  WRITES
  unsigned count = tl_gang::load(tl_gang::line(page, tl_sched::writes));
  assert(count < 8 && !*tl_gang::line(page, tl_sched::stops));
  fwrite(page + 32 * tl_sched::rings, 16, count, out);
  return fclose(out);
}
"""


def test_q4_decoder_simulator(tiny_bundle, tmp_path, monkeypatch):
    from tilelang.hexagon.runtime import session as runtime
    from engine.runtime.decoder import Decoder
    from test_tilelang_hexagon_llm_lfm_decoder_stream import Q4Session

    class SimSession(Q4Session):
        def __init__(self, kernels, *, target):
            super().__init__(kernels, target=target)
            ((func, _),) = kernels
            self.work = tmp_path / ("stream" if self.stream else "plain")
            self.work.mkdir()
            name, args = _lower(self.work, "kernel", func)
            call = f"{name}({', '.join(args)}, params[0], params[1], params[2])"
            _build(self.work, ONE_CALL.replace("CALL", call), func, args)
            self.outputs = [args.index(a) for a in OUTPUTS]

        def run_sequence(self, operations):
            for op in operations:
                op.dst.write(op.src.read(op.nbytes, op.src_offset), op.dst_offset)

        def _decode(self, args, on_event=None):
            with (self.work / "in.bin").open("wb") as f:
                for buf in args[:-3]:
                    f.write(buf.read())
                f.write(struct.pack("3i", *args[-3:]))
            with _simulate(self.work).open("rb") as f:
                for i in self.outputs:
                    buf = args[i]
                    data = f.read(buf.nbytes)
                    assert len(data) == buf.nbytes
                    buf.write(data)
                for step, stage, tag, value in struct.iter_unpack("4i", f.read()):
                    assert step == stage == tag == 0
                    assert not on_event(runtime.PipelineEvent(0, step, stage, tag, value))
            return runtime.PipelineResult(1, False)

    def state(d):
        return [buf.read() for buf in (d.kv_k, d.kv_v, d.conv_state, d.logits)]

    monkeypatch.setattr(runtime, "Session", SimSession)
    plain, stream = [Decoder(tiny_bundle[-1], max_pos=64, max_tokens=8, prefill_rows=None, stream_q4=s) for s in (False, True)]
    prompt = [1, 523]
    assert plain.score(prompt) == stream.score(prompt)
    assert state(plain) == state(stream)
    for d in (plain, stream):
        d.reset()
    assert plain.run(prompt, 0, 4, 2, 0.8, 17)[0] == stream.run(prompt, 0, 4, 2, 0.8, 17)[0]
    assert state(plain) == state(stream)
    expected = plain.generate(prompt, 2, 0.8, 17)
    timings = []
    assert list(stream.stream(prompt, 6, 0.8, 17, stop_tokens=[523, expected[-1]], timings=timings)) == [[x] for x in expected]
    assert state(plain) == state(stream) and [n for _, n, _ in timings] == [3]
    timings.clear()
    assert list(stream.stream(prompt, 7, timings=timings)) == [[x] for x in plain.generate(prompt, 7)]
    assert state(plain) == state(stream) and [n for _, n, _ in timings] == [7, 1]
    for _ in range(3):
        expected = plain.generate(prompt, 1, 0.8, 17)
        assert list(stream.stream(prompt, 3, 0.8, 17, reuse=True, stop_tokens=expected)) == [expected]
        assert stream._chat_tokens == prompt and state(plain) == state(stream)
        prompt = prompt + expected + [8]
    plain.close()
    stream.close()
