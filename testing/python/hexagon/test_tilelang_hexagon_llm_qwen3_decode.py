"""Single-token, stage-local Qwen3 Q4 decode. Device tests bind one stage directly."""

import os
import re
import sys
from pathlib import Path

import pytest
import torch

from tilelang.hexagon.runtime.session import Session, lower_kernels

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.weights import bundle  # noqa: E402
from engine.kernels.common import rope as rotary  # noqa: E402
from engine.kernels.qwen3 import decode_q4 as qwen  # noqa: E402
from engine.runtime import stages  # noqa: E402
from engine.kernels import make_decode  # noqa: E402
from engine.weights.evaluate import StreamedBundleModel  # noqa: E402
from llm_test_utils import _header, _shapes, _wide, _write_model  # noqa: E402


def test_qwen3_decode_weight_slices_and_endpoints():
    c = _wide(36)
    shapes = _shapes(c)
    first, mid, last = [qwen.stage_shapes(c, shapes, r) for r in (range(11), range(11, 25), range(25, 36))]
    assert first["embed"] == (151936, 4096) and mid["embed"] == last["embed"] == (1, 128)
    assert last["head"] == (1, 1, 152064, 4096) and first["head"] == mid["head"] == (1, 1, 1, 128)
    assert mid["ffn.w2"] == (14, 6, 4096, 2048)
    assert mid["ffn.w2.scale"] == (14, 6, 32, 32, 128)
    for name, bad in (
        ("head", (1, 2, 152064, 2048)),
        ("head.scale", (1, 1, 2374, 1, 64)),
        ("out_proj.scale", ()),
        ("attn.qkv", (36, 1, 6144, 4096)),
    ):
        with pytest.raises(ValueError, match=name):
            make_decode(c, {**shapes, name: bad}, 512, 64)
    with pytest.raises(ValueError, match="invalid Qwen3 stage"):
        make_decode(c, shapes, 512, 64, range(1, 4, 2))
    with pytest.raises(ValueError, match="256-aligned"):
        make_decode(c, shapes, 128, 64)


@pytest.mark.parametrize(("capacity", "counts"), [(4096, [18, 18]), (32768, [11, 14, 11])])
def test_qwen3_resident_8b_plan(capacity, counts):
    c = _wide(36)
    header = _header(c)
    parts, plan = stages.plan_qwen3(c, header, capacity, "auto", capacity)
    assert [len(st.layers) for st in parts] == counts and plan.processes == len(counts)
    assert [i for st in parts for i in st.layers] == list(range(36))
    assert max(plan.check()) <= stages.PROCESS_BUDGET and plan.streamed_budget == 0
    assert plan.buffers["tokens"].processes == [0, len(counts) - 1]
    assert plan.buffers["embedding"].processes == [0] and plan.buffers["classifier"].processes == [len(counts) - 1]
    assert plan.buffers["xs"].processes is None
    for i, count in enumerate(counts):
        assert parts[i].process == i
        root = plan.buffers[i, "weights"]
        assert root.nbytes < 1 << 31 and root.processes == [i]
        end = 0
        for key in qwen.STACKS:
            parent, off, size = plan.views[i, key]
            assert parent == (i, "weights") and off % 128 == 0 and off >= end
            assert size == header["tensors"][key]["nbytes"] // 36 * count
            end = off + size
        assert end <= root.nbytes
        for name in ("kv_k", "kv_v"):
            assert plan.buffers[i, name].nbytes == count * capacity * 8 * 128 * 2
    with pytest.raises(ValueError, match="no Qwen3 placement fits"):
        stages.plan_qwen3(c, header, capacity, len(counts) - 1, capacity)


def test_qwen3_tensor_parallel_8b_plan():
    c = _wide(36)
    header = _header(c)
    parts, plan = stages.plan_qwen3(c, header, 4096, 2, 4096, domains=[3, 4], tensor_parallel=True)
    assert [(st.process, st.layers) for st in parts] == [(0, range(36)), (1, range(36))]
    assert plan.streamed_budget == 0 and plan.check()[0] == plan.check()[1] + plan.page_size <= stages.PROCESS_BUDGET
    assert plan.buffers["stops"].processes == [0]
    assert plan.buffers["control"].nbytes == Session.control_bytes(2)
    for rank in range(2):
        for name in (*qwen.PROJECTIONS, "head"):
            for key in (name, name + ".scale"):
                root, off, n = plan.views[rank, key]
                assert n == header["tensors"][key]["nbytes"] // 2 and off % 128 == 0
                assert plan.buffers[root].processes == [rank]
        for key in ("kv_k", "kv_v"):
            assert plan.buffers[rank, key].nbytes == 36 * 4096 * 4 * 128 * 2
    with pytest.raises(ValueError, match="budget"):
        stages.plan_qwen3(c, header, 32768, "auto", 32768, tensor_parallel=True)


@pytest.mark.parametrize("profile", [False, True])
def test_qwen3_tensor_parallel_8b_lowers(profile):
    c = _wide(36)
    func = qwen.make_decode(c, _shapes(c), 4096, 4096, tensor_parallel=True, profile=profile)
    _, src, params, _ = qwen.lower_stage(func, {"kind": "hexagon", "mcpu": "hexagonv73"})
    assert qwen.gang_workers(c) == 4 and len(params) == len(qwen.GANG_ARGS) + 5 + int(profile)
    assert ("HAP_perf_get_pcycles" in src) == profile
    assert ("times_w[" in src) == profile
    if profile:
        assert list(params[-6].shape) == [4096, 4, 7, 6]
    assert int(re.search(r"tl_vtcm_worker_arenas\((\d+)u\)", src)[1]) * 4 <= 8 << 20
    assert src.count("for (int32_t layer = 0;") == 1
    # Embedding broadcast, mix, O residual, SwiGLU, W2 residual, head.
    assert src.count("tl_gang_barrier(") == src.count("tl_gang_ok()") == 6
    for region in src.split("tl_gang_barrier(")[1:]:
        assert region.index("tl_cooperative_checkpoint(") < region.index("tl_gang_ok()")
    for name in ("x", "mix", "ff", "cand", "logits", "tokens"):
        copies = [line for line in src.splitlines() if "_submit(" in line and f"&({name}_w[" in line]
        for direction in (3, 4):
            assert any(f", {direction}))" in line for line in copies), name


def test_qwen3_streamed_8b_plan():
    c = _wide(36)
    header = _header(c)
    parts, plan = stages.plan_qwen3(c, header, 4096, "auto", 4096, streamed=True, target={"kind": "hexagon", "mcpu": "hexagonv79"})
    assert plan.budget == stages.PROCESS_BUDGET
    assert [len(st.layers) for st in parts] == [9] * 4 and {st.process for st in parts} == {0}
    assert [k for k, b in plan.buffers.items() if b.streamed] == [(i, "weights") for i in range(4)]
    assert plan.streamed_budget == 2 * plan.buffers[0, "weights"].nbytes
    resident = sum(-(-b.nbytes // 4096) * 4096 for b in plan.buffers.values() if not b.streamed)
    assert plan.schedule_bytes == 65536 and plan.check() == [plan.streamed_budget + resident + plan.schedule_bytes]
    assert len(plan.buffers) < 256 and sum(b.nbytes for b in plan.buffers.values()) > 4 << 30
    with pytest.raises(ValueError, match="one process"):
        stages.plan_qwen3(c, header, 4096, 2, 4096, streamed=True)
    with pytest.raises(ValueError, match="one domain per process"):
        stages.plan_qwen3(c, header, 4096, 3, 4096, domains=[3, 4])
    header["quant"]["head"]["group"] = 2048
    with pytest.raises(ValueError, match="quantization for head"):
        stages.plan_qwen3(c, header, 4096, 2, 4096)


@pytest.mark.parametrize(
    ("capacity", "rows", "lengths"),
    [(32768, None, [4] * 9), (32768, 512, [4] * 9), (33024, 512, [4] * 9), (40960, 1024, [3] * 12)],
)
def test_qwen3_long_streamed_plan(capacity, rows, lengths):
    c = _wide(36)
    header = _header(c)
    parts, plan = stages.plan_qwen3(
        c,
        header,
        capacity,
        1,
        capacity,
        streamed=True,
        rows=rows,
        workers=6 if rows == 512 else 4,
        target={"kind": "hexagon", "mcpu": "hexagonv79"},
    )
    assert plan.budget == 3072 << 20
    assert [len(st.layers) for st in parts] == lengths
    assert [i for st in parts for i in st.layers] == list(range(c.layers))
    assert plan.processes == 1 and {st.process for st in parts} == {0}
    assert sum(plan.buffers[i, "kv_k"].nbytes * 2 for i in range(len(parts))) > plan.budget
    assert {key for key, b in plan.buffers.items() if b.streamed} == {
        (st.index, name) for st in parts for name in ("weights", "kv_k", "kv_v")
    }
    sizes = []
    for st in parts:
        i = st.index
        weights = plan.buffers[i, "weights"]
        assert not weights.writable and weights.stream_stage == i
        size = weights.nbytes
        for key in ("kv_k", "kv_v"):
            b = plan.buffers[i, key]
            assert b.writable and b.stream_stage == i and b.processes == [0]
            assert b.nbytes == len(st.layers) * c.kv_heads * capacity * c.head_dim * 2
            size += b.nbytes
        sizes.append(size)
    assert plan.streamed_budget == max(size + sizes[i - 1] for i, size in enumerate(sizes))
    resident = sum(-(-b.nbytes // 4096) * 4096 for b in plan.buffers.values() if not b.streamed)
    assert plan.check() == [resident + plan.streamed_budget + plan.schedule_bytes]
    assert resident + plan.streamed_budget + plan.schedule_bytes <= plan.budget


@pytest.mark.parametrize(
    ("arch", "options", "rows", "last_fit"),
    [
        ("v73", {"domains": [3, 4]}, 512, 16896),
        ("v73", {"domains": [3, 3]}, 512, 16896),
        ("v73", {"overlap": True}, 512, 16640),
        ("v73", {"tensor_parallel": True}, None, 17152),
        ("v73", {"tensor_parallel": True}, 512, 16896),
        ("v79", {"domains": [3, 3]}, 512, 22016),
    ],
)
def test_8b_resident_mapping_boundary(arch, options, rows, last_fit):
    c = _wide(36)
    header = _header(c)
    target = {"kind": "hexagon", "mcpu": f"hexagon{arch}"}

    def plan(capacity):
        return stages.plan_qwen3(c, header, capacity, "auto", capacity, target=target, rows=rows, **options)[1]

    fits = plan(last_fit)
    assert fits.budget == (3584 if arch == "v73" else 3960) << 20
    assert max(fits.check()) <= fits.budget < sum(fits.check())
    assert fits.turn_bytes == (0 if options.get("tensor_parallel") else 4096)
    with pytest.raises(ValueError, match="v73 IOVA bank budget" if arch == "v73" else "process VA budget"):
        plan(last_fit + 256)


@pytest.mark.parametrize(("arch", "resident", "streamed"), [("v73", [11, 14, 11], [3] * 12), ("v79", [18, 18], [4, 5] * 4)])
def test_8b_budget_changes_cut_before_open(arch, resident, streamed):
    c = _wide(36)
    h = _header(c)
    target = {"kind": "hexagon", "mcpu": f"hexagon{arch}"}
    parts, plan = stages.plan_qwen3(c, h, 20480, "auto", 20480, target=target, rows=512)
    assert [len(s.layers) for s in parts] == resident
    parts, plan = stages.plan_qwen3(c, h, 12288, "auto", 12288, target=target, rows=512, streamed=True)
    assert [len(s.layers) for s in parts] == streamed
    assert not plan.buffers[0, "kv_k"].streamed  # try finer cuts before streaming KV
    assert plan.turn_bytes == (4096 if arch == "v73" else 0)
    pinned = sum(-(-b.nbytes // 4096) * 4096 for b in plan.buffers.values() if not b.streamed)
    assert plan.check() == [pinned + plan.streamed_budget + plan.turn_bytes + plan.schedule_bytes]


def test_qwen3_forced_streamed_kv_budget():
    c = _wide(36)
    header = _header(c)
    for arch, budget, split in (("v79", 3072 << 20, [4] * 9), ("v73", 3584 << 20, [4, 5] * 4)):
        parts, plan = stages.plan_qwen3(
            c, header, 33024, 1, 33024, streamed_kv=True, rows=512, workers=4, target={"kind": "hexagon", "mcpu": f"hexagon{arch}"}
        )
        assert plan.budget == budget
        assert [len(st.layers) for st in parts] == split
        assert plan.check()[0] <= budget


def test_streamed_kv_decode_ranges():
    """At 32K depth the tile index uses the absolute position, including pos0."""
    c = _wide(36)
    func = qwen.make_decode(c, _shapes(c), 33024, 33024, range(4, 8), streamed_kv=True)
    _, src, _, _ = qwen.lower_stage(func, target={"kind": "hexagon", "mcpu": "hexagonv79"})
    assert src.count("tl_stream_cache_range(") == 2
    for buf, width in (("kv_k", 128), ("kv_v", 32)):
        tile, stride = 32 * width * 2, 33024 * width * 2
        assert f"tl_stream_cache_range({buf}_w, (((pos0_w + t_w) >> 5) * {tile}), {tile}, {stride})" in src
        assert f"tl_hexagon_cache_writeback((&({buf}_w[" in src


@pytest.mark.parametrize(("arch", "stage"), [("v79", "single"), ("v73", "first"), ("v79", "middle"), ("v73", "last")])
def test_qwen3_decode_stage_lowers(arch, stage):
    c = _wide(1 if stage == "single" else 3)
    layers = {"single": range(1), "first": range(1), "middle": range(1, 2), "last": range(2, 3)}[stage]
    has_head = layers.stop == c.layers
    cooperative = stage != "middle"
    func = make_decode(c, _shapes(c), 32768, 64, layers, cooperative=cooperative)
    # Session keys its lowering cache by the script including metadata.
    # Changing the local length must reuse that entry even for a single layer.
    longer = _wide(14 if stage == "single" else 36)
    span = {"single": range(14), "first": range(11), "middle": range(11, 25), "last": range(25, 36)}[stage]
    other = make_decode(longer, _shapes(longer), 32768, 64, span, cooperative=cooperative)
    assert func.script(show_meta=True) == other.script(show_meta=True)
    ((_, src, _, _),) = lower_kernels([(func, [])], target={"kind": "hexagon", "mcpu": "hexagon" + arch})
    assert ("TL_HEXAGON_USES_COOPERATIVE" in src) == cooperative
    assert "tl_stream_cache_range" not in src
    assert "int32_t const count_w = count;" in src
    assert src.count("for (int32_t layer = 0;") == 1
    assert "tl_hvx_gemm_weight_row_pairs<256, 128>" in src
    assert "tl_hvx_gemm_weight_row_pairs<128, 256>" in src
    assert "tl_hvx_gemm_int_scaled<" in src
    assert ("tl_hvx_gemm_int_scaled<1, 64, 4096, 8" in src) == has_head
    # Only the endpoints read the embedding or publish the feedback token.
    # The DMA-only residual uses directions 3 (unwritten) and 4 (uncached).
    copies = [line for line in src.splitlines() if "_submit(" in line]
    assert any("embed_w[" in line for line in copies) == (layers.start == 0)
    assert ("tl_hexagon_cache_writeback((&(tokens_w[" in src) == has_head
    handoff = [line for line in copies if "xs_w[" in line]
    assert any(", 3))" in line for line in handoff) == (layers.start != 0)
    assert any(", 4))" in line for line in handoff) == (not has_head)
    assert int(re.search(r"tl_vtcm_worker_arenas\((\d+)u\)", src)[1]) * qwen.NW <= 8 << 20
    if not cooperative:
        assert src.count("tl_grid_sync(") == 4


def _reference(path, prompt, n):
    model = StreamedBundleModel(path)
    state = model.new_state()
    tokens, scores = list(prompt), []
    for i in range(n):
        logits = model.decode(tokens[i], state)
        if i + 1 < len(prompt):
            scores.append(logits.double().log_softmax(-1)[tokens[i + 1]].item())
        else:
            tokens.append(int(logits.argmax()))
    return tokens, logits, torch.tensor(scores)


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
@pytest.mark.parametrize("wide", [False, True], ids=["tiny", "exact-width"])
def test_qwen3_decode_one_process(tmp_path, wide):
    path = str(tmp_path / "qwen3.bundle")
    c, header = _write_model(path, wide)
    prompt = [7, c.vocab - 1, 11, 1053]
    n = len(prompt) + (1 if wide else 7)
    tokens, logits, scores = _reference(path, prompt, n)
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}
    capacity, slots = 256, 32
    func = make_decode(c, shapes, capacity, slots)
    with Session.of_lowered([qwen.lower_stage(func)]) as session:
        weights = bundle.load(session, path)
        tables = rotary.rope_tables(c, capacity)
        rope = [session.buffer(t.nbytes) for t in tables]
        for buf, table in zip(rope, tables, strict=True):
            buf.write(table)
        kv = [session.buffer(c.kv_heads * c.layers * capacity * c.head_dim * 2) for _ in range(2)]
        # Start with NaNs in every unused KV row. Later repeats also reuse
        # valid rows without clearing the cache.
        for buf in kv:
            buf.write(bytes.fromhex("007e") * (buf.nbytes // 2))
        x, mix, ff, cand, ids, out, logp, sampling, xs = [
            session.buffer(4 * count) for count in (c.dim, c.dim, c.ff, 4 * qwen.NW, slots, c.vocab, slots, 2, c.dim)
        ]
        args = [*(weights[k] for k in qwen.BUNDLE_ARGS), *rope, *kv, x, mix, ff, cand, ids, out, logp, sampling, xs, c.layers]

        def run(scale=0.0, seed=0, split=False):
            ids.write(torch.tensor(prompt, dtype=torch.int32))
            sampling.write(torch.tensor([scale, seed], dtype=torch.float32))
            for start, count in [(0, 3), (3, n - 3)] if split else [(0, n)]:
                session.pipeline([(session.kernels[0], 0, [*args, 0, len(prompt), Session.STEP + start])], count)
            generated = torch.frombuffer(bytearray(ids.read((n + 1) * 4)), dtype=torch.int32).tolist()
            assert all(0 <= t < c.vocab for t in generated)
            observed = torch.frombuffer(bytearray(logp.read((len(prompt) - 1) * 4)), dtype=torch.float32)
            torch.testing.assert_close(observed, scores, rtol=1e-3, atol=1e-3)
            return generated

        assert run() == tokens
        actual = torch.frombuffer(bytearray(out.read()), dtype=torch.float32)
        torch.testing.assert_close(actual, logits, rtol=1e-3, atol=1e-3 * logits.abs().max().item())
        assert run(split=True) == tokens
        sampled = run(1.0, 37)
        assert run(1.0, 37, split=True) == sampled
        assert run(1.0, 37 + (1 << 16)) != sampled
