"""Packet and stack tracking, plus optional scans of real offline builds."""

import os
from pathlib import Path
import subprocess

import pytest

from maint.scripts.hexagon_qfloat_spills import find_spills, scan
from session_test_utils import ARCH, HEAVY, build_offline


def test_packet_forwarding_and_reused_stack_slot():
    spills = find_spills(
        """
00001000 <worker>:
src/k.cc:31
  1000: { r6 = add(r29,##0x200)
  1004:   v13:12.qf32 = vmpy(v1.hf,v2.hf) }
src/k.cc:32
  1008: { r6 = r2
  100c:   v13.sf = v13.qf32
  1010:   vmem(r6+#-0x1) = v13 } :endloop0
  1014: { v21.cur = vmem(r29+#0x3) }
  1018: { vmem(r29+#0x3) = v13 }
  101c: { v22 = vmem(r29+#0x3) }
src/k.cc:40
  1020: { vmem(r29+#0x3) = v12.new
  1024:   v12.qf16 = vadd(v2.hf,v1.hf) }
  1028: { r8 = add(r29,#384) }
  102c: { v7 = vmem(r8++#-1) }
  1030: { v12.hf = v12.qf16
  1034:   vmem(r29+#0x4) = v12.new }
  1038: { v5 = vmem(r8+#1) }
""".splitlines()
    )
    a, b = spills
    assert (a.function, a.kind, a.producer, a.register) == ("worker", "qf32", 0x1004, "v13")
    assert (a.address, a.source, a.offset, a.reloads) == (0x1010, "src/k.cc:32", 384, [(0x1014, "v21")])
    assert (b.kind, b.address, b.source, b.reloads) == ("qf16", 0x1020, "src/k.cc:40", [(0x102C, "v7"), (0x1038, "v5")])


def test_nonstack_kills_and_function_boundaries():
    spills = find_spills(
        """
00000000 <first>:
   0: { v5.qf32 = vmpy(v3.sf,v4.sf) }
   4: { vmem(r1+#0) = v5 }
   8: { v2 = v5 }
   c: { v5 = vmem(r1+#0) }
  10: { vmem(r29+#0) = v5 }
  14: { vmem(r29+#0) = v2 }
  18: { call 0x38 <external> }
  1c: { vmem(r29+#1) = v2 }
  20: { v3.qf16 = vmpy(v2.hf,v4.hf) }
00000024 <second>:
  24: { vmem(r29+#1) = v3 }
  28: { v4 = vmem(r29+#0) }
""".splitlines()
    )
    (spill,) = spills
    assert (spill.address, spill.producer, spill.source, spill.reloads) == (0x14, 0, "?", [])


def test_conditional_branch_and_unrelated_fallthrough():
    spills = find_spills(
        """
00000000 <branch>:
   0: { if (!p0) jump:nt 0x10 <branch+0x10> }
   4: { v5.qf32 = vmpy(v3.sf,v4.sf) }
   8: { vmem(r29+#0) = v5 }
   c: { jump 0x18 <branch+0x18> }
  10: { vmem(r29+#1) = v5 }
  14: { jumpr r31 }
  18: { jumpr r31 }
""".splitlines()
    )
    assert [s.address for s in spills] == [8]


@pytest.mark.skipif(not os.getenv("HEXAGON_TOOLS_ROOT"), reason="requires the Hexagon SDK")
def test_scan_object(tmp_path):
    source = tmp_path / "probe.c"
    obj = tmp_path / "probe.o"
    source.write_text(
        """
void probe(void) {
#line 7 "probe.c"
  asm volatile("{ v1.qf32 = vmpy(v4.sf,v5.sf) }");
#line 9 "probe.c"
  asm volatile("{ vmem(r29+#0) = v1 }");
  asm volatile("{ v8 = vmem(r29+#0) }");
  asm volatile("{ v2.qf16 = vadd(v4.hf,v5.hf) }");
#line 12 "probe.c"
  asm volatile("{ vmem(r29+#1) = v2 }");
  asm volatile("{ v9 = vmem(r29+#1) }");
  asm volatile("{ v3.hf = v2.qf16 }");
  asm volatile("{ vmem(r29+#2) = v3 }");
}
"""
    )
    compiler = Path(os.environ["HEXAGON_TOOLS_ROOT"]) / "Tools/bin/hexagon-clang"
    subprocess.run([compiler, "-mv79", "-mhvx", "-mhvx-length=128B", "-g", "-O2", "-c", source, "-o", obj], check=True)
    a, b = scan(obj)
    assert a.function == b.function == "probe"
    assert (a.kind, a.address, a.reloads) == ("qf32", 4, [(8, "v8")])
    assert (b.kind, b.address, b.reloads) == ("qf16", 16, [(20, "v9")])
    assert a.source.endswith("probe.c:9") and b.source.endswith("probe.c:12")


@HEAVY
@pytest.mark.skipif(ARCH not in ("v73", "v79"), reason="requires a v73 or v79 build environment")
def test_example_spills(tmp_path):
    from examples.hexagon.example_ffn import make_ffn
    from examples.hexagon.example_flash_attention import make_flash
    from examples.hexagon.example_gemm import make_gemm
    from examples.hexagon.example_gemv_w4a16 import make_gemv
    from examples.hexagon.example_rmsnorm import make_rmsnorm
    from tilelang.hexagon.runtime.session import lower_kernels

    kernels = [
        make_gemm(256, 256, 1024, 128, 128, 256),
        make_gemv(8192, 2048, 128, 128, 4, 3),
        make_rmsnorm(64, 256),
        make_ffn(64, 128, 256, 128),
        make_flash(64, 256, 64, 64, pipelined=True),
    ]
    target = {"kind": "hexagon", "mcpu": "hexagon" + ARCH}
    skel = build_offline(tmp_path, lower_kernels([(fn, []) for fn in kernels], target))
    spills = scan(skel)
    # SDK 19 can hoist the constant 0.0013333558f + 0 from exp on v73.
    # It survives the round trip. Allow one qf32 in flash attention only.
    if ARCH == "v73" and [(s.function, s.kind) for s in spills] == [("tl_session_kernel_4", "qf32")]:
        return
    assert not spills, "\n".join(map(str, spills))


@HEAVY
@pytest.mark.skipif(ARCH != "v79", reason="checks v79 register allocation")
@pytest.mark.parametrize("moe", [False, True])
def test_decode_and_prefill_spills(tmp_path, moe):
    from examples.hexagon.llm.engine.kernels.lfm import decode_moe_q4, decode_q4, prefill_moe_w8a8, prefill_w8a8
    from examples.hexagon.llm.engine.model.tiny import tiny_lfm2_moe_decode
    from examples.hexagon.llm.engine.weights.q4 import build_tensors
    from examples.hexagon.llm.engine.weights.tiny_q4 import tiny
    from tilelang.hexagon.runtime.session import lower_kernels

    target = {"kind": "hexagon", "mcpu": "hexagonv79"}
    if moe:
        c, weights = tiny_lfm2_moe_decode()
        tensors, _ = build_tensors(c, weights)
        shapes = {name: t[2] for name, t in tensors.items()}
        layers = range(c.layers)
        decode = decode_moe_q4.make_decode(c, shapes, 4096, 4096, layers)
        prefill = prefill_moe_w8a8.make_prefill(c, shapes, 128, 4096, 4096, layers, workers=6, target=target)
    else:
        c, weights, codes = tiny()
        tensors, _ = build_tensors(c, weights, codes)
        shapes = {name: t[2] for name, t in tensors.items()}
        decode = decode_q4.make_decode(c, shapes, 256, 64)
        prefill = prefill_w8a8.make_prefill(c, shapes, 512, 4096, 4096, workers=6, target=target)
    skel = build_offline(tmp_path, lower_kernels([(decode, []), (prefill, [])], target))
    spills = scan(skel)
    assert not spills, "\n".join(map(str, spills))
