"""LFM2-MoE's Decoder with its kernels in the SDK's instruction simulator:
the planner's stages and buffers, each stage's bound arguments and the
Decoder's pipeline calls, unchanged, against the host decode reference.

The fake Session keeps its buffers in host memory. A pipeline call runs the
stage kernels' generated code in hexagon-sim on one array per allocation,
each argument a view of its array as the binding gave it, with the harness
of test_tilelang_hexagon_llm_lfm2_moe_decode_sim.py: four standalone HVX
threads and a barrier for QuRT, and DMA copies at the first wait that
retires them.
"""

import os
import struct
import subprocess

import pytest

from tilelang.hexagon.runtime import session as runtime
from test_tilelang_hexagon_llm_lfm2_moe_decode import ROOT
from test_tilelang_hexagon_llm_lfm2_moe_decode_sim import CTYPES, DMA, VTCM, WORKERS
from test_tilelang_hexagon_llm_lfm2_moe_stages import PROMPT, STEPS, HostSession, check_device_run, moe_bundle as moe_bundle
from test_tilelang_hexagon_llm_lfm_decode_sim import _tool

from engine.runtime.decoder import Decoder

pytestmark = pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")


class SimSession(HostSession):
    """HostSession's buffers, with pipeline calls run in hexagon-sim."""

    workdir = None  # set by the test

    def __init__(self, kernels, *, processes, domains, streamed_budget=0):
        super().__init__(kernels, processes=processes, domains=domains, streamed_budget=streamed_budget)
        self.sources = [src for _, src, _, _ in kernels]
        self.loaded = set()  # read-only: loaded from the bundle
        self.programs = {}

    def _load(self, bid, offset, nbytes, path, start):
        self.loaded.add(bid)
        return super()._load(bid, offset, nbytes, path, start)

    def _program(self, calls):
        """Build, once per binding, the executable that runs `calls` a step
        after another: argv[1] holds the steps, the first step, each call's
        pos0 and n_forced, then every allocation's bytes; argv[2] gets the
        bytes of the allocations the kernels may write."""
        key = tuple(
            (kernel.index, process, tuple((a.id, a.offset) for a in args if isinstance(a, runtime.DeviceBuffer)))
            for kernel, process, args in calls
        )
        if key in self.programs:
            return self.programs[key]
        work = self.workdir / f"program{len(self.programs)}"
        headers = work / "tl_templates/hexagon"
        headers.mkdir(parents=True)
        for name, text in (("worker", ""), ("vtcm", VTCM), ("dma", DMA), ("cooperative", WORKERS)):
            (headers / f"{name}.h").write_text(text)
        kernels = sorted({kernel.index for kernel, _, _ in calls})
        includes = []
        for k in kernels:
            (work / f"kernel{k}.cc").write_text(self.sources[k])
            includes.append(f'#define {self.kernels[k].name} stage{k}\n#include "kernel{k}.cc"\n#undef {self.kernels[k].name}')
        bids = sorted(self._allocations)
        decls = [f"alignas(2048) static uint8_t b{b}[{self._allocations[b].nbytes}];" for b in bids]
        reads = [f"if (!fread(b{b}, sizeof b{b}, 1, in)) return 2;" for b in bids]
        written = [b for b in bids if b not in self.loaded]
        writes = [f"fwrite(b{b}, 1, sizeof b{b}, out);" for b in written]
        body = []
        for i, (kernel, _, args) in enumerate(calls):
            params = []
            for param, arg in zip(kernel.params[:-3], args[:-3], strict=True):
                params.append(f"({CTYPES[str(param.dtype)]}*)(b{arg.id} + {arg.offset})")
            body.append(f"if (stage{kernel.index}({', '.join(params)}, head[2 + 2 * {i}], head[3 + 2 * {i}], head[1] + s)) return 3;")
        (work / "sim.cc").write_text(f"""
#include <assert.h>
#include <hexagon_standalone.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
{chr(10).join(includes)}
{chr(10).join(decls)}
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  int32_t head[{2 + 2 * len(calls)}];
  if (!in || !out || !fread(head, sizeof head, 1, in)) return 1;
  {chr(10).join(reads)}
  if (fgetc(in) != EOF) return 2;
  for (int s = 0; s < head[0]; ++s) {{
    {chr(10).join(body)}
  }}
  {chr(10).join(writes)}
  return fclose(out);
}}
""")
        flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-fno-exceptions"]
        flags += ["-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
        arch = os.environ.get("HEXAGON_DSP_ARCH", "v79")
        exe = work / "sim"
        subprocess.run(
            [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", work, "-I", ROOT / "src", work / "sim.cc", "-o", exe],
            check=True,
            timeout=900,
        )
        self.programs[key] = (work, exe, arch, written)
        return self.programs[key]

    def pipeline(self, calls, steps, *, dynamic=False, on_event=None, control=None):
        assert not dynamic and control is None
        _, groups, _ = self._pipeline_plan(calls)
        for p, local in groups.items():
            runtime._stage_schedule(p, local, steps, self.streamed_budget)
        work, exe, arch, written = self._program(calls)
        head = [steps, calls[0][2][-1].first]
        for _, _, args in calls:
            assert args[-1].first == head[1]
            head += [args[-3], args[-2]]
        with (work / "in.bin").open("wb") as f:
            f.write(struct.pack(f"<{len(head)}i", *head))
            for b in sorted(self._allocations):
                f.write(self.storage[b])
        sim = [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", work / "in.bin", work / "out.bin"]
        subprocess.run(sim, cwd=work, check=True, timeout=3600)
        with (work / "out.bin").open("rb") as f:
            for b in written:
                self.storage[b][:] = f.read(len(self.storage[b]))
            assert not f.read(1)
        self.calls.append((head[1], steps))


@pytest.mark.parametrize(
    ("options", "parts"),
    [
        ({"processes": 1}, [range(5)]),
        ({"processes": 2}, [range(3), range(3, 5)]),
        ({"streamed": True}, [range(1), range(1, 3), range(3, 5)]),
    ],
    ids=["one", "two", "streamed"],
)
def test_decoder_in_the_simulator(moe_bundle, monkeypatch, tmp_path, options, parts):
    """Forced prompt and greedy steps in one pipeline call, then scoring:
    the reference's greedy tokens, forced log-probabilities, final logits,
    KV caches and conv states."""
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    c, path = moe_bundle
    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: os.environ.get("HEXAGON_DSP_ARCH", "v79"))
    monkeypatch.setattr(runtime, "Session", SimSession)
    monkeypatch.setattr(SimSession, "workdir", tmp_path)
    # The decode alone: the W8A8 prefill, the default since #623, needs more
    # workers than the simulated Session runs.
    d = Decoder(path, max_pos=128, max_tokens=64, prefill_rows=None, **options)
    try:
        assert [st.layers for st in d.stages] == parts
        run = {"stages": parts}
        run["ids"], run["logits"] = d.run(PROMPT, 0, STEPS, len(PROMPT))
        run["kv"] = [t for k, v, _ in d.kv_positions(STEPS) for t in (k, v)]
        run["conv"] = d.conv_states()
        run["scores"] = d.score(run["ids"])
        assert d.session.calls == [(0, STEPS), (0, STEPS)]
    finally:
        d.close()
    check_device_run(c, path, run, f"simulator, {os.environ.get('HEXAGON_DSP_ARCH', 'v79')}, Decoder({options})")
