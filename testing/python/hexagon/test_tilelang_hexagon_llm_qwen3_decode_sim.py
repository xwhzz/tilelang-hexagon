"""Run the Qwen3 decode macros on the SDK instruction simulator.

The driver supplies aligned storage and delays copies to the last group
wait that guarantees completion. The layout, arithmetic and reductions are the
generated code. Cross-worker visibility needs the one-process device test.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.panel import pack_panel
from tilelang.hexagon.runtime.session import lower_kernels
from test_tilelang_hexagon_dequant_sim import _tool

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/hexagon/llm"))
from engine.weights.panels import crouton_weight  # noqa: E402
from engine.kernels.common.q4 import DEPTH, residual_block  # noqa: E402
from engine.kernels.common.attention import attend, fetch_kv  # noqa: E402
from engine.kernels.common.kv import kv_layouts  # noqa: E402
from engine.kernels.qwen3.decode_q4 import LayerStream, fetch_layer, finish_head, gate_phase, glu_block, propose, quantize, store_block  # noqa: E402
from engine.kernels.common.stream import Phase, Projection, Stream  # noqa: E402
from llm_test_utils import check_rounding, rounding_rows  # noqa: E402

pytestmark = [
    pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator"),
    pytest.mark.parametrize("arch", ["v73", "v79"]),
]


def _sim_headers(tmp_path):
    headers = tmp_path / "tl_templates/hexagon"
    headers.mkdir(parents=True)
    (headers / "vtcm.h").write_text("""
#pragma once
alignas(2048) static uint8_t arena[2097152];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_arena_bytes() { return sizeof(arena); }
static unsigned tl_vtcm_shared_high_water;
""")
    (headers / "dma.h").write_text("""
#pragma once
template<unsigned D, unsigned G> struct tl_hexagon_dma_async_context {
  struct Copy { char *dst; const char *src; unsigned ds, ss, bytes, rows, group; };
  Copy copies[D];
  unsigned head = 0, tail = 0, committed = 0;
  int status = TL_OK;
};
template<unsigned D, unsigned G>
int tl_hexagon_dma_async_submit(tl_hexagon_dma_async_context<D,G>& q, void *dst, const void *src,
                                unsigned ds, unsigned ss, unsigned bytes, unsigned rows, int) {
  if (q.tail - q.head >= D) return -1;
  q.copies[q.tail++ % D] = {(char*)dst, (const char*)src, ds, ss, bytes, rows, q.committed};
  return TL_OK;
}
template<class Queue> int tl_hexagon_dma_async_commit(Queue& q) { ++q.committed; return TL_OK; }
template<unsigned D, unsigned G>
int tl_hexagon_dma_async_wait(tl_hexagon_dma_async_context<D,G>& q, unsigned pending) {
  while (q.head != q.tail) {
    auto &c = q.copies[q.head % D];
    if (c.group + pending >= q.committed) break;
    for (unsigned r = 0; r < c.rows; ++r) memcpy(c.dst + r*c.ds, c.src + r*c.ss, c.bytes);
    ++q.head;
  }
  return TL_OK;
}
#define tl_hexagon_dma_compact_load_context tl_hexagon_dma_async_context
#define tl_hexagon_dma_compact_submit tl_hexagon_dma_async_submit
#define tl_hexagon_dma_compact_commit tl_hexagon_dma_async_commit
#define tl_hexagon_dma_compact_wait tl_hexagon_dma_async_wait
""")
    return headers


def _simulate(tmp_path, arch, func, cases, outputs):
    """Each case is a list of tensor arguments, the last outputs of them read back."""
    ((name, src, _, _),) = lower_kernels([(func, [])], target={"kind": "hexagon", "mcpu": "hexagon" + arch})
    (tmp_path / "kernel.cc").write_text(src)
    _sim_headers(tmp_path)
    types = {torch.uint8: "int8_t", torch.int16: "int16_t", torch.float16: "half", torch.float32: "float", torch.int32: "int32_t"}
    args = [f"arg{i}" for i in range(len(cases[0]))]
    call = [f"{a}[0]" if t.ndim == 0 else a for a, t in zip(args, cases[0], strict=True)]
    decl = []
    for a, t, param in zip(args, cases[0], func.params, strict=True):
        dtype = "uint8_t" if t.ndim and func.buffer_map[param].dtype == "uint8" else types[t.dtype]
        decl.append(f"alignas(128) static {dtype} {a}[{t.numel()}];")
    reads = [f"if (!fread({a}, sizeof {a}, 1, in)) return 2;" for a in args]
    writes = [f"if (!fwrite({a}, sizeof {a}, 1, out)) return 4;" for a in args[-outputs:]]
    driver = tmp_path / "sim.cc"
    driver.write_text(f"""
#include <hexagon_standalone.h>
#include <stdio.h>
#include "kernel.cc"
{" ".join(decl)}
int main(int argc, char **argv) {{
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 1;
  for (int i = 0; i < {len(cases)}; ++i) {{
    {" ".join(reads)}
    if ({name}({", ".join(call)})) return 3;
    {" ".join(writes)}
  }}
  return fclose(out);
}}
""")
    inp, out, exe = (tmp_path / k for k in ("inputs", "outputs", "sim"))
    with inp.open("wb") as f:
        for case in cases:
            for t in case:
                f.write(t.contiguous().numpy().tobytes())
    flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
    subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", tmp_path, "-I", ROOT / "src", driver, "-o", exe], check=True, timeout=180
    )
    subprocess.run([_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", inp, out], cwd=tmp_path, check=True, timeout=180)
    with out.open("rb") as f:
        result = [[torch.frombuffer(bytearray(f.read(t.nbytes)), dtype=t.dtype).view_as(t) for t in case[-outputs:]] for case in cases]
        assert not f.read(1)
    return result


def test_sliced_q4_blocks(arch, tmp_path):
    @T.prim_func
    def sliced(
        xq: T.Tensor((1, 12288), "int16"),
        sa: T.Tensor((1,), "float32"),
        W: T.Tensor((1, 2, 1024, 2048), "int4"),
        S: T.Tensor((1, 2, 8, 32, 128), "float16"),
        Down: T.Tensor((1, 6, 128, 2048), "int4"),
        Sc: T.Tensor((1, 6, 1, 32, 128), "float16"),
        Q: T.Tensor((1, 256), "float32"),
        FF: T.Tensor((1, 512), "float32"),
        X: T.Tensor((1, 128), "float32"),
    ):
        with T.Kernel(1):
            acc = T.alloc_fragment((1, 128), "float32")
            gate = T.alloc_fragment((1, 128), "float32")
            p = Projection(W, S, 64, 128)
            down = Projection(Down, Sc, 64, 128)
            # The same slots span a pair of contiguous blocks, worker two's
            # interleaved gate and up, and six slices of the down projection.
            st = Stream([Phase.rows(p, 0, 0, 2), gate_phase(p, 0, 2, 512), Phase.rows(down, 0, 0, 1)], DEPTH)
            T.annotate_layout(st.layouts())
            st.prologue()
            st.run(0, lambda b, rw, rs, k: store_block(b, rw, rs, k, xq, sa, acc, 2048, 2, Q, 0))
            st.run(1, lambda b, rw, rs, k: glu_block(b, rw, rs, k, xq, sa, acc, 2048, 2, gate, FF, 256))
            st.run(2, lambda b, rw, rs, k: residual_block(b, rw, rs, k, xq, sa, acc, 2048, 6, X, 0))

    torch.manual_seed(35)
    x = torch.randint(-32767, 32768, (6, 2048), dtype=torch.int16)
    sa = torch.tensor([2.0**-15])

    def projection(slices, rows):
        w = torch.randint(-8, 8, (slices, rows, 2048), dtype=torch.int8)
        s = torch.randint(1, 5, (slices, rows, 32)).half() * 2.0**-9
        s[..., ::2].neg_()
        dots = (x[:slices, None, :].int() * w.int()).view(slices, rows, 32, 64).sum(-1)
        expected = (dots.float() * s.float()).sum((0, 2)) * sa
        return pack_panel(w, 4), s.reshape(slices, -1, 128, 32).transpose(2, 3), expected

    w, s, y = projection(2, 1024)
    down, sc, residual = projection(6, 128)
    args = [x, sa, w, s, down, sc, torch.zeros(256), torch.zeros(512), torch.ones(128)]
    ((q, ff, added),) = _simulate(tmp_path, arch, sliced, [args], 3)
    torch.testing.assert_close(q, y[:256], rtol=1e-5, atol=1e-5)
    expected = torch.zeros(512)
    expected[256:384] = torch.nn.functional.silu(y[256:384]) * y[768:896]
    torch.testing.assert_close(ff, expected, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(added, residual + 1, rtol=1e-5, atol=1e-5)


def test_layer_quantization_rounding(arch, tmp_path):
    @T.prim_func
    def convert(X: T.Tensor((1, 1024), "float32"), Q: T.Tensor((1, 1024), "int16"), S: T.Tensor((1,), "float32")):
        with T.Kernel(1):
            x = T.alloc_fragment((1, 1024), "float32")
            q = T.alloc_fragment((1, 1024), "int16")
            amax = T.alloc_fragment((1,), "float32")
            sa = T.alloc_fragment((1,), "float32")
            T.copy(X, x)
            quantize(x, q, sa, amax, 1024)
            T.copy(q, Q)
            S[0] = sa[0]

    # Ties and their neighbors, then tiny layer 1's first attention output:
    # at this scale the unrolled decode rounds -0.873046875 to -9877.
    rows = rounding_rows()
    cases = [[x[None], torch.zeros(1, 1024, dtype=torch.int16), torch.zeros(1)] for x in rows]
    codes, scales = zip(*_simulate(tmp_path, arch, convert, cases, 2))
    codes, scales = torch.cat(codes), torch.cat(scales)
    assert codes[2, 0] == 32767 and (codes[2, 1::2] == -9877).all() and (codes[2, 2::2] == 9877).all()
    check_rounding(rows, codes, scales)


def test_layer_stream(arch, tmp_path):
    # Four blocks per layer shift the depth-three ring at each boundary.
    # The final two phases are shorter than the prefetch distance.
    @T.prim_func
    def layers(
        W: T.Tensor((4, 1, 512, 64), "int4"),
        S: T.Tensor((4, 1, 4, 1, 128), "float16"),
        X: T.Tensor((1, 64), "int16"),
        Sa: T.Tensor((1,), "float32"),
        N: T.int32,
        Out: T.Tensor((1, 2048), "float32"),
    ):
        with T.Kernel(1):
            acc = T.alloc_fragment((1, 128), "float32")
            p = Projection(W, S, 64, 128)
            phases = [Phase.rows(p, 0, 0, 2), Phase.rows(p, 0, 256, 1), Phase.rows(p, 0, 384, 1)]
            count = T.max(1, T.min(N, 4))
            st = LayerStream(phases, count, None)
            T.annotate_layout(st.layouts())
            st.prologue()
            for i in T.serial(count):
                st.begin(i)
                for part, row in ((0, 0), (1, 256), (2, 384)):
                    st.run(part, lambda b, rw, rs, k, row=row, i=i: store_block(b, rw, rs, k, X, Sa, acc, 64, 1, Out, i * 512 + row))

    w = torch.arange(-8, 8, dtype=torch.int8).repeat_interleave(128).view(4, 512, 1).expand(-1, -1, 64)
    s = torch.arange(1, 17).half().repeat_interleave(128)
    inputs = [pack_panel(w, 4), s, torch.ones(64, dtype=torch.int16), torch.tensor([1 / 64])]
    cases = [[*inputs, torch.tensor(n, dtype=torch.int32), torch.full((2048,), 777.0)] for n in (1, 2, 3, 4)]
    for n, (out,) in enumerate(_simulate(tmp_path, arch, layers, cases, 1), 1):
        expected = w[:, :, 0].flatten().float() * s
        expected[n * 512 :] = 777
        assert torch.equal(out, expected)


@pytest.mark.parametrize("blocks", [1, 2, 3])
def test_w2_to_short_head(arch, tmp_path, blocks):
    # Four W2 blocks reuse slot zero. If a missing head submission counts
    # towards the final cyclic wait, that slot still holds the FIRST block.
    rows = blocks * 64

    @T.prim_func
    def tail(
        W: T.Tensor((1, 1, 512, 1024), "int4"),
        S: T.Tensor((1, 1, 4, 16, 128), "float16"),
        H: T.Tensor((1, 1, rows, 1024), "int8"),
        HS: T.Tensor((1, 1, blocks, 1, 64), "float16"),
        X: T.Tensor((1, 1024), "int16"),
        Sa: T.Tensor((1,), "float32"),
        Sample: T.Tensor((2,), "float32"),
        Out: T.Tensor((1, 512), "float32"),
        Logits: T.Tensor((1, rows), "float32"),
    ):
        with T.Kernel(1):
            acc = T.alloc_fragment((1, 128), "float32")
            cand = T.alloc_shared((4, 4), "float32")
            down = Phase.rows(Projection(W, S, 64, 128), 0, 0, 4)
            head = Phase.rows(Projection(H, HS, 1024, 64, bits=8), 0, 0, blocks)
            st = LayerStream([down], 1, head)
            T.annotate_layout(st.layouts())
            st.prologue()
            for i in T.serial(1):
                st.begin(i)
                st.run(0, lambda b, rw, rs, k: residual_block(b, rw, rs, k, X, Sa, acc, 1024, 1, Out, 0))
            propose(st.head, 0, 0, X, Sa, Logits, cand, 0, Sample, 1024, rows, rows, False)

    w = torch.arange(1, 5, dtype=torch.int8).repeat_interleave(128)
    h = torch.arange(1, blocks + 1, dtype=torch.int8).repeat_interleave(64)
    args = [
        pack_panel(w[:, None].expand(512, 1024), 4),
        torch.ones(4 * 16 * 128, dtype=torch.float16),
        pack_panel(h[:, None].expand(rows, 1024), 8),
        torch.ones(rows, dtype=torch.float16),
        torch.ones(1024, dtype=torch.int16),
        torch.tensor([1 / 1024]),
        torch.zeros(2),
        torch.zeros(512),
        torch.zeros(rows),
    ]
    ((out, logits),) = _simulate(tmp_path, arch, tail, [args], 2)
    assert torch.equal(out, w.float())
    assert torch.equal(logits, h.float())


def test_wide_padded_head(arch, tmp_path):
    # 325 real IDs in 512 rows. The third worker ends in a partial block
    # and the fourth has only padding. Exercise both signs of a 34-bit dot.
    @T.prim_func
    def head(
        X: T.Tensor((1, 4096), "int16"),
        Sa: T.Tensor((1,), "float32"),
        W: T.Tensor((1, 1, 512, 4096), "int8"),
        S: T.Tensor((1, 1, 8, 1, 64), "float16"),
        Sample: T.Tensor((2,), "float32"),
        Logits: T.Tensor((1, 325), "float32"),
        Tokens: T.Tensor((3,), "int32"),
        Scores: T.Tensor((3,), "float32"),
    ):
        with T.Kernel(1):
            cand = T.alloc_shared((4, 4), "float32")
            p = Projection(W, S, 4096, 64, bits=8)
            for w in T.serial(4):
                st = Stream([Phase.rows(p, 0, w * 128, 2)], DEPTH)
                T.annotate_layout(st.layouts())
                st.prologue()
                propose(st, 0, w, X, Sa, Logits, cand, 257, Sample, 4096, 325, 128, False)
            finish_head(cand, Tokens, Logits, Scores, 0, 2, 325, 3)
            finish_head(cand, Tokens, Logits, Scores, 1, 2, 325, 3)

    x = torch.full((4096,), 32767, dtype=torch.int16)
    s = torch.full((512,), 2.0**-12, dtype=torch.float16)
    cases, expected = [], []
    # Ties across workers, a winner in the partial block, then sampling.
    for peak, seed in ((-127, 0), (127, 0), (-127, 23), (-127, 23), (-127, 23 + 65536)):
        levels = torch.full((512,), -128, dtype=torch.int8)
        levels[65] = levels[129] = -127
        levels[324] = peak
        levels[325:] = 127
        w = pack_panel(levels[:, None].expand(512, 4096), 8)
        sample = torch.tensor([float(bool(seed)), float(seed)])
        cases.append(
            [
                x,
                torch.tensor([2.0**-15]),
                w,
                s,
                sample,
                torch.full((357,), 999.0),
                torch.tensor([0, 324, -1], dtype=torch.int32),
                torch.zeros(3),
            ]
        )
        expected.append(levels[:325].float() * (32767 / 32768))
    winners = []
    for (out, tokens, scores), ref in zip(_simulate(tmp_path, arch, head, cases, 3), expected, strict=True):
        torch.testing.assert_close(out[:325], ref, rtol=1e-6, atol=1e-6)
        assert (out[325:] == 999).all() and tokens[1] == 324
        torch.testing.assert_close(scores[0], ref.log_softmax(-1)[324], rtol=1e-4, atol=1e-4)
        winners.append(tokens[2].item())
    assert winners[:2] == [65, 324]
    assert 0 <= winners[2] == winners[3] < 325
    assert 0 <= winners[4] < 325 and winners[4] != winners[2]


@pytest.mark.parametrize("layered", [False, True])
def test_tiled_attention_ignores_poisoned_tail(arch, tmp_path, layered):
    # In a two-layer cache, read layer one past a poisoned layer zero.
    # K is one contiguous plane per layer. V has two planes per panel.
    keys_shape = (2 if layered else 1, 512, 128)
    values_shape = (8, 512, 32) if layered else keys_shape

    @T.prim_func
    def attention(
        Q: T.Tensor((1, 512), "float32"),
        N: T.Tensor((1,), "int32"),
        K: T.Tensor(keys_shape, "float16"),
        V: T.Tensor(values_shape, "float16"),
        Out: T.Tensor((1, 512), "float16"),
    ):
        with T.Kernel(1):
            qg = T.alloc_fragment((4, 128), "float16")
            kb = T.alloc_shared((2, 256, 128), "float16")
            vb = T.alloc_shared((2, 256, 128), "float16")
            sc = T.alloc_fragment((4, 256), "float32")
            p = T.alloc_fragment((4, 256), "float32")
            p16 = T.alloc_fragment((4, 256), "float16")
            o = T.alloc_fragment((4, 128), "float32")
            m = T.alloc_fragment((4,), "float32")
            mb = T.alloc_fragment((4,), "float32")
            ls = T.alloc_fragment((4,), "float32")
            lb = T.alloc_fragment((4,), "float32")
            alpha = T.alloc_fragment((4,), "float32")
            T.annotate_layout({**kv_layouts(K, V), **kv_layouts(kb, vb)})
            attend(
                Q,
                0,
                K,
                V,
                lambda b: b,
                2,
                [1, 1, 3, 5, 7] if layered else 0,
                N[0] - 1,
                0,
                Out,
                0,
                lambda g: T.float32(1),
                4,
                128,
                qg,
                kb,
                vb,
                sc,
                p,
                p16,
                o,
                m,
                mb,
                ls,
                lb,
                alpha,
                False,
                True,
                fetch_layer if layered else fetch_kv,
                5 if layered else 2,
            )

    torch.manual_seed(42)
    q = torch.randn(4, 128)
    k, v = torch.randn(2, 512, 128).half()
    cases = []
    for n in (255, 256, 257):
        for tail in (0.0, float("nan"), float("inf")):
            kk, vv = k.clone(), v.clone()
            kk[n:], vv[n:] = tail, tail
            if layered:
                poison = torch.full_like(kk, float("nan"))
                kk, vv = torch.cat([poison, kk]), torch.cat([poison, vv])
            cases.append(
                [
                    q,
                    torch.tensor([n], dtype=torch.int32),
                    crouton_weight(kk),
                    crouton_weight(vv.T),
                    torch.zeros(4, 128, dtype=torch.float16),
                ]
            )
    results = _simulate(tmp_path, arch, attention, cases, 3)
    for i, ((keys, values, out), case) in enumerate(zip(results, cases, strict=True)):
        n = case[1].item()
        assert torch.equal(keys.view(torch.int16), case[2].view(torch.int16))
        assert torch.equal(values.view(torch.int16), case[3].view(torch.int16))
        assert torch.equal(out, results[i - i % 3][2])
        ref = ((q @ k[:n].float().T) * 128**-0.5).softmax(-1) @ v[:n].float()
        torch.testing.assert_close(out.float(), ref, atol=5e-4, rtol=2e-3)
