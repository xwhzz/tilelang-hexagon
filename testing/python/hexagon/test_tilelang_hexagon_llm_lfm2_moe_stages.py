"""LFM2-MoE's placements (stages.plan_lfm2_moe): the layer split over DSP
processes, over both SA8650 cDSPs, and streamed weights on one process; their
buffers and argument binding against a fake Session; the Decoder, bench.py,
generate.py and ppl.py on LFM2-MoE bundles; and, on the device, the tiny model
through the Decoder against the host decode reference.
"""

import json
import os
import struct
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tilelang.engine.lower import extrac_params
from tilelang.hexagon.runtime import session as runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.kernels.lfm import decode_moe_q4 as moe, prefill_moe_w8a8 as moe_prefill  # noqa: E402
from engine.kernels.lfm.decode_q4 import rope_tables  # noqa: E402
from engine.model import windows  # noqa: E402
from engine.model.config import CONV, FULL, Config  # noqa: E402
from engine.model.tiny import tiny_lfm2_moe_decode  # noqa: E402
from engine.runtime import stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.runtime.placement import normalize_placement  # noqa: E402
from engine.weights import bundle  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from llm_test_utils import DEVICE, MULTI_PROCESS  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from test_tilelang_hexagon_llm_lfm2_moe_decode import LOGITS_TOL, MODEL_ROUTE_TIE, STATE_TOL, _margin, _real_config, _rel, _swaps, reference  # noqa: E402
from test_tilelang_hexagon_llm_qwen3_stages import HostSession as Qwen3HostSession  # noqa: E402

GiB = 1 << 30
V73, V79 = ({"kind": "hexagon", "mcpu": f"hexagon{arch}"} for arch in ("v73", "v79"))


@pytest.fixture(scope="module")
def moe_bundle(tmp_path_factory):
    """The tiny LFM2-MoE decode model (tiny_lfm2_moe_decode), rounded to nearest into a Q4 bundle."""
    c, w = tiny_lfm2_moe_decode()
    path = str(tmp_path_factory.mktemp("lfm2_moe_stages") / "tiny.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, w))
    return c, path


def _header(c: Config) -> dict:
    """The bundle header of config c, without the weights: LFM2-8B-A1B's
    for _real_config()."""
    D, HD, E = c.dim, c.head_dim, c.moe.experts
    weights = {"model.embedding_norm.weight": torch.ones(D)}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        weights[p + "operator_norm.weight"] = weights[p + "ffn_norm.weight"] = torch.ones(D)
        if c.is_attention(i):
            weights[p + "self_attn.q_layernorm.weight"] = weights[p + "self_attn.k_layernorm.weight"] = torch.ones(HD)
        else:
            weights[p + "conv.conv.weight"] = torch.ones(D, 1, 3)
        if c.is_moe_layer(i):
            weights[p + "feed_forward.gate.weight"] = torch.zeros(E, D)
            weights[p + "feed_forward.expert_bias"] = torch.zeros(E)
    tensors, quant = build_tensors(c, weights)
    entries = {}
    for name, (_, dtype, shape, layout) in tensors.items():
        entries[name] = dict(dtype=dtype, shape=list(shape), layout=layout, nbytes=int(np.prod(shape)) * bundle._BITS[dtype] // 8)
    return {"config": c.to_dict(), "tensors": entries, "quant": quant}


@pytest.fixture(scope="module")
def big():
    c = _real_config()
    return c, _header(c)


def _write_header(path, header) -> str:
    """A header-only bundle: all a host needs of a bundle on the device."""
    tensors, offset = {}, 0
    for name, t in header["tensors"].items():
        tensors[name] = {**t, "offset": offset}
        offset = bundle._pad(offset + t["nbytes"])
    raw = json.dumps({"config": header["config"], "quant": header["quant"], "tensors": tensors}).encode()
    Path(path).write_bytes(bundle.MAGIC + struct.pack("<Q", len(raw)) + raw)
    return str(path)


# ---------------------------------------------------------------- planner


@pytest.mark.parametrize("capacity", [4096, 16384, 32768])
@pytest.mark.parametrize("target", [V79, V73, "domains"], ids=["phone", "board", "domains_3_4"])
def test_8b_layer_split(big, target, capacity):
    """Two processes, cut at layer 13, where the larger of the two mappings is
    the smallest; each stage's experts in a buffer of their own, below 2 GiB."""
    c, h = big
    options = {"domains": [3, 4]} if target == "domains" else {"target": target}
    parts, plan = stages.plan_lfm2_moe(c, h, capacity, "auto", capacity, **options)
    assert [(st.layers, st.process, st.first, st.last) for st in parts] == [(range(13), 0, True, False), (range(13, 24), 1, False, True)]
    v73 = target != V79
    assert plan.budget == (3584 if v73 else 3960) << 20 and plan.turn_bytes == 4096 and plan.streamed_budget == 0
    totals = plan.check()
    assert max(totals) <= plan.budget
    cost = [stages.lfm2_moe_stage_bytes(c, h, capacity, r) for r in (range(13), range(13, 24))]
    for cut in (12, 14):
        assert max(stages.lfm2_moe_stage_bytes(c, h, capacity, r) for r in (range(cut), range(cut, 24))) > max(cost)
    # The bytes the cost counts are all mapped, and scratch adds little.
    assert all(0 < total - n < 4 << 20 for total, n in zip(totals, cost))
    b = plan.buffers
    assert b["tokens"].processes == [0, 1] and b["xs"].processes is None and b["stops"].processes == [1]
    assert b["embedding"].processes == [0] and b["classifier"].processes == [1] and b["logits"].processes == [1]
    assert b["cos"].processes == [0, 1] and plan.temporary == [18 * 2 * 2048 * 4, 0]
    entry = sum(h["tensors"][k]["nbytes"] // 704 for k in stages.MOE_EXPERTS)
    for i, moe_layers in enumerate((11, 11)):
        assert b[i, "experts"].nbytes == -(-moe_layers * 32 * entry // 4096) * 4096
        for key in ("experts", "weights", "kv_k", "kv_v", "scratch"):
            assert b[i, key].nbytes < 1 << 31 and b[i, key].processes == [i] and not b[i, key].streamed
        assert b[i, "kv_k"].nbytes == 3 * 8 * capacity * 64 * 4
        root, offset, size = plan.views[i, "moe.w2"]
        assert root == (i, "weights") and offset % 128 == 0 and size == h["tensors"]["moe.w2"]["nbytes"] // 704 * 32 * moe_layers
    # Each stage's absent arguments are 128-byte placeholders of its own.
    assert plan.views[0, "head"][2] == plan.views[1, "embed"][2] == plan.views[1, "ffn.w13"][2] == 128
    assert (0, "tokens") not in plan.views and (1, "tokens") not in plan.views


@pytest.mark.parametrize(
    ("target", "capacity", "counts"),
    [
        (V79, 4096, [8] * 3),
        (V79, 16384, [8] * 3),
        (V79, 32768, [6] * 4),
        (V73, 4096, [8] * 3),
        (V73, 16384, [6] * 4),
        (V73, 32768, [6] * 4),
    ],
)
def test_8b_streamed(big, target, capacity, counts):
    """The fewest equal stages from three whose largest pair of consecutive
    stages fits beside the resident KV, endpoints and scratch."""
    c, h = big
    parts, plan = stages.plan_lfm2_moe(c, h, capacity, "auto", capacity, target=target, streamed=True)
    assert [len(st.layers) for st in parts] == counts and {st.process for st in parts} == {0}
    assert [i for st in parts for i in st.layers] == list(range(24))
    streamed = [k for k, buf in plan.buffers.items() if buf.streamed]
    assert streamed == [(i, k) for i in range(len(counts)) for k in ("experts", "weights")]
    sizes = [plan.buffers[i, "experts"].nbytes + plan.buffers[i, "weights"].nbytes for i in range(len(counts))]
    assert plan.streamed_budget == max(a + b for a, b in zip(sizes, sizes[1:] + sizes[:1]))
    pinned = sum(-(-b.nbytes // 4096) * 4096 for b in plan.buffers.values() if not b.streamed)
    # The chat checkpoint's copy of the 18 conv states may join them.
    assert plan.temporary == [18 * 2 * 2048 * 4]
    assert plan.check() == [pinned + plan.temporary[0] + plan.streamed_budget + plan.turn_bytes + plan.schedule_bytes]
    assert plan.check()[0] <= plan.budget
    assert all(not plan.buffers[i, k].streamed for i in range(len(counts)) for k in ("kv_k", "kv_v", "scratch") if (i, k) in plan.buffers)
    if target == V73:
        assert plan.turn_bytes == 4096 and plan.streamed_budget <= plan.grant_limit
    # One stage fewer does not fit.
    fewer = [range(i * 24 // (len(counts) - 1), (i + 1) * 24 // (len(counts) - 1)) for i in range(len(counts) - 1)]
    if len(fewer) >= 3:
        stage_list = stages._stages(fewer, True)
        with pytest.raises(ValueError, match="budget"):
            stages._lfm2_moe_buffers(c, h, capacity, capacity, stage_list, True, arch=target["mcpu"][-3:]).check()


def test_8b_long_contexts(big):
    """Resident fp32 KV: the phone's layer split reaches the model's 128K;
    the board needs a third process, so both cDSPs alone do not fit."""
    c, h = big
    parts, plan = stages.plan_lfm2_moe(c, h, 131072, "auto", 131072, target=V79)
    assert [st.layers for st in parts] == [range(13), range(13, 24)] and max(plan.check()) <= plan.budget
    parts, _ = stages.plan_lfm2_moe(c, h, 131072, "auto", 131072, target=V73)
    assert len(parts) == 3
    with pytest.raises(ValueError, match="layers 0 to 12 need at least .* v73 IOVA bank budget"):
        stages.plan_lfm2_moe(c, h, 131072, "auto", 131072, domains=[3, 4])
    with pytest.raises(ValueError, match="process 0 needs .* v73 IOVA bank budget"):
        stages.plan_lfm2_moe(c, h, 131072, "auto", 131072, target=V73, streamed=True)
    # Streamed weights on the phone keep KV resident with more, smaller stages.
    parts, plan = stages.plan_lfm2_moe(c, h, 65536, "auto", 65536, target=V79, streamed=True)
    assert len(parts) == 5 and not plan.buffers[0, "kv_k"].streamed


def test_8b_limits(big):
    c, h = big
    with pytest.raises(ValueError, match="layers 0 to 23 need at least .* process VA budget"):
        stages.plan_lfm2_moe(c, h, 4096, 1, 4096, target=V79)
    # A stage of 18 MoE layers: its experts pass a buffer's 2 GiB.
    plan = stages._lfm2_moe_buffers(c, h, 4096, 4096, stages._stages([range(20), range(20, 24)]), False, arch="v79")
    with pytest.raises(ValueError, match=r"buffer \(0, 'experts'\) needs 2246049792 bytes, expected a positive size below 2 GiB"):
        plan.check()
    with pytest.raises(ValueError, match="64-aligned"):
        stages.plan_lfm2_moe(c, h, 4000, 2, 4000, target=V79)
    with pytest.raises(ValueError, match="--streamed uses one process"):
        stages.plan_lfm2_moe(c, h, 4096, 2, 4096, streamed=True)
    with pytest.raises(ValueError, match="one domain per process"):
        stages.plan_lfm2_moe(c, h, 4096, 3, 4096, domains=[3, 4])
    with pytest.raises(ValueError, match="LFM2-MoE --processes must be auto or 1 to 4, got 5"):
        stages.plan_lfm2_moe(c, h, 4096, 5, 4096)
    h = json.loads(json.dumps(h))
    h["quant"]["moe.w13"]["group"] = 128
    with pytest.raises(ValueError, match="quantization for moe.w13"):
        stages.plan_lfm2_moe(c, h, 4096, 2, 4096)
    h["quant"]["moe.w13"]["group"] = 64
    h["tensors"]["moe.router"]["dtype"] = "float16"
    with pytest.raises(ValueError, match="byte count for moe.router"):
        stages.plan_lfm2_moe(c, h, 4096, 2, 4096)


def _real_24b():
    """LFM2-24B-A2B: LFM2-8B-A1B's structure, 40 layers and 64 experts."""
    c = _real_config()
    attention = tuple(range(2, 40, 4))
    kinds = tuple(FULL if i in attention else CONV for i in range(40))
    return replace(c, ff=11776, layer_types=kinds, moe=replace(c.moe, experts=64, ff=1536))


@pytest.mark.parametrize("processes", ["auto", 2, 4])
def test_8b_tensor_parallel(big, processes):
    """One pair holds half of every projection on each cDSP. Two pairs cut
    the layers as well, where the larger process maps the least."""
    c, h = big
    parts, plan = stages.plan_lfm2_moe(c, h, 4096, processes, 4096, target=V73, tensor_parallel=True)
    ranges = [range(24)] if processes != 4 else [parts[0].layers, parts[2].layers]
    assert [(st.layers, st.process, st.rank) for st in parts] == [(r, 2 * g + i, i) for g, r in enumerate(ranges) for i in range(2)]
    assert [i for r in ranges for i in r] == list(range(24))
    totals = plan.check()
    assert plan.budget == 3584 << 20 and plan.turn_bytes == 0 and max(totals) <= plan.budget
    last = [st.process for st in parts[-2:]]
    b = plan.buffers
    assert b["stops"].processes == [last[0]] and b["cand"].processes == b["logits"].processes == last
    for key, size in (
        ("control", runtime.Session.control_bytes(len(ranges) + 1)),
        ("tokens", 16384),
        ("x", 8192),
        ("mix", 8192),
        ("ff", 28672),
    ):
        assert b[key].processes is None and b[key].nbytes == size
    for st in parts:
        i, sizes = st.index, {k: plan.views[st.index, k][2] for k in moe.projection_args(moe.PROJECTIONS)}
        for name, (_, count) in moe.stage_ranges(c, st.layers).items():
            if name in sizes:
                assert sizes[name] == (bundle.part_nbytes(h, name, count) // 2 if count else 128), name
        for key in ("experts", "weights", "scratch", "kv_k", "kv_v"):
            assert b[i, key].processes == [i] and b[i, key].nbytes < 1 << 31
        assert b[i, "kv_k"].nbytes == sum(map(c.is_attention, st.layers)) * 4 * 4096 * 64 * 4
        assert plan.views[i, "conv_state"][2] == sum(not c.is_attention(x) for x in st.layers) * 2 * 1024 * 4
        # One copy of the router, norms and taps for both ranks.
        assert plan.views[i - st.rank, "moe.router"][0] == (i - st.rank, "common")
        assert b[i - st.rank, "common"].processes == [i - st.rank, i - st.rank + 1]
    if processes == 4:
        cost = [stages.lfm2_moe_stage_bytes(c, h, 4096, r, 2) for r in ranges]
        assert all(0 < total - n < 40 << 20 for total, n in zip(totals[::2], cost))
        for cut in (ranges[0].stop - 1, ranges[0].stop + 1):
            assert max(stages.lfm2_moe_stage_bytes(c, h, 4096, r, 2) for r in (range(cut), range(cut, 24))) >= max(cost)


def test_tensor_parallel_adds_a_pair_for_space(big):
    c, h = big
    options = {"target": V73, "tensor_parallel": True}
    assert len(stages.plan_lfm2_moe(c, h, 65536, "auto", 65536, **options)[0]) == 2
    assert len(stages.plan_lfm2_moe(c, h, 131072, "auto", 131072, **options)[0]) == 4
    with pytest.raises(ValueError, match=r"no LFM2-MoE placement fits .* v73 IOVA bank .*Use --processes 4 or --domains 3,4,3,4"):
        stages.plan_lfm2_moe(c, h, 131072, 2, 131072, **options)
    with pytest.raises(ValueError, match="no LFM2-MoE placement fits") as error:
        stages.plan_lfm2_moe(c, h, 1 << 20, "auto", 4096, **options)
    assert "Use --processes" not in str(error.value)
    # LFM2-24B-A2B: a pair's half of the experts exceeds a process.
    c = _real_24b()
    parts, plan = stages.plan_lfm2_moe(c, _header(c), 4096, "auto", 4096, **options)
    assert len(parts) == 4 and max(plan.check()) <= plan.budget


@pytest.mark.parametrize("rows", [512, 1024])
@pytest.mark.parametrize("processes", [2, 4])
def test_tensor_parallel_prefill_plan(big, processes, rows):
    """The prefill adds the exchanges, which every process maps, and each
    process's scratch. The decode's buffers stay as they are."""
    c, h = big
    _, before = stages.plan_lfm2_moe(c, h, 4096, processes, 4096, target=V73, tensor_parallel=True)
    options = {"target": V73, "tensor_parallel": True, "prefill_rows": rows}
    parts, plan = stages.plan_lfm2_moe(c, h, 4096, processes, 4096, **options)
    E, Fe, D = c.moe.experts, c.moe.ff, c.dim
    added = {
        "batch_x": rows * D * 4,
        # The dense layers' hidden rows.
        "hid": rows * c.ff * 2,
        "codes": rows * D,
        "hidden": (4 * rows + 64) * Fe * 2,
        "routes": rows * (1 + 2 * 4) * 4 + rows // 8 * E * 4,
    }
    for key, size in added.items():
        assert plan.buffers[key].processes is None and plan.buffers[key].nbytes == size, key
    assert {k for k in plan.buffers if k not in before.buffers} == {*added, *((st.process, "prefill") for st in parts)}
    for key, buf in before.buffers.items():
        assert plan.buffers[key].nbytes == buf.nbytes and plan.buffers[key].processes == buf.processes, key
    for st in parts:
        assert plan.buffers[st.process, "prefill"].processes == [st.process]
        assert plan.views[st.process, "queries"][2] == 16 * rows * 64 * 2
        assert plan.views[st.process, "expert_out"][2] == (4 * rows + 512) * D // 2 * 4
    assert max(plan.check()) <= plan.budget
    # A profile a process.
    placement = normalize_placement(c, h, 4096, 4096, processes, offline=True, profile_prefill=True, **options)
    _, profiled = stages._plan_lfm2_moe(c, h, 4096, 4096, placement)
    for st in parts:
        shape = moe_prefill.profile_shape(c, st.layers, rows, 4096, 4, False)
        assert (
            profiled.views[st.index, "times"][0] == (st.process, "prefill") and profiled.views[st.index, "times"][2] == np.prod(shape) * 8
        )


def test_24b_tensor_parallel_prefill_fits():
    c = _real_24b()
    parts, plan = stages.plan_lfm2_moe(c, _header(c), 4096, "auto", 4096, target=V73, tensor_parallel=True, prefill_rows="auto")
    assert len(parts) == 4 and max(plan.check()) <= plan.budget


@pytest.fixture
def no_build(monkeypatch):
    """Fail if an invalid request reaches a kernel, its lowering or a Session."""

    def fail(*args, **kwargs):
        pytest.fail("invalid options reached kernel creation, lowering or session setup")

    monkeypatch.setattr(moe, "make_decode", fail)
    monkeypatch.setattr(runtime, "lower_kernels", fail)
    monkeypatch.setattr(runtime, "device_worker_capacity", fail)
    for entry in ("__init__", "of_lowered", "_open"):
        monkeypatch.setattr(runtime.Session, entry, fail)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"processes": 1}, "no LFM2-MoE placement fits at 4096 positions .* layers 0 to 23 need at least"),
        ({"tensor_parallel": True}, "requires cDSP 4 on SA8650 Linux"),
        ({"tensor_parallel": True, "profile_decode": True}, "--profile-decode reports only Qwen3's phases"),
        ({"tensor_parallel": True, "streamed": True}, "--tensor-parallel requires resident process pairs .* without --streamed"),
        ({"tensor_parallel": True, "domains": [4, 3]}, "--tensor-parallel requires resident process pairs on --domains 3,4 or 3,4,3,4"),
        ({"tensor_parallel": True, "processes": 3}, "Use --processes auto or 2 or 4"),
        ({"overlap": True}, "LFM2-MoE does not overlap prefill batches yet"),
        ({"streamed_kv": True}, "LFM2-MoE keeps its KV resident. Use --streamed"),
        ({"prefill_rows": 100}, "LFM2-MoE W8A8 must be a positive multiple of 128 rows, got 100. Use --prefill-rows none"),
        ({"w8a8": False, "prefill_rows": 512}, "--no-w8a8 uses forced decode on LFM2-MoE and conflicts with --prefill-rows 512"),
        ({"w8a8": True, "prefill_rows": None}, "--prefill-rows none conflicts with --w8a8"),
        ({"prefill_workers": 7}, "v79 supports 1 to 6 workers, got --workers 7"),
        ({"profile_prefill": True, "prefill_rows": None}, "--profile-prefill requires W8A8 prefill"),
        ({"profile_decode": True}, "--profile-decode requires --tensor-parallel"),
        ({"max_pos": 4000, "max_tokens": 4000}, "128-aligned"),
        ({"max_pos": 4000, "max_tokens": 4000, "prefill_rows": None}, "64-aligned"),
        ({"streamed": True, "processes": 2}, "--streamed uses one process"),
        ({"domains": [3, 4]}, "requires cDSP 4 on SA8650 Linux"),
    ],
)
def test_8b_rejected_before_any_kernel(big, no_build, monkeypatch, tmp_path, options, message):
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    # The phone.
    monkeypatch.setattr(config, "hlos", lambda: "android")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: "v79")
    path = _write_header(tmp_path / "8b.header", big[1])
    with pytest.raises(ValueError, match=message):
        Decoder(path, "/data/local/tmp/lfm2-8b-a1b-rtn.bundle", **options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"prefill_workers": 2}, "--tensor-parallel W8A8 prefill needs four workers per cDSP, got --workers 2"),
        ({"prefill_rows": 100}, "must be a positive multiple of 128 rows, got 100"),
        ({"prefill_rows": None, "w8a8": True}, "--prefill-rows none conflicts with --w8a8"),
        ({"prefill_rows": 512, "w8a8": False}, "--no-w8a8 uses forced decode on LFM2-MoE"),
        ({"prefill_rows": None, "profile_prefill": True}, "--profile-prefill requires W8A8 prefill"),
        ({"max_pos": 4160, "max_tokens": 4160}, "128-aligned"),
    ],
)
def test_tensor_parallel_prefill_rejected_before_any_kernel(big, no_build, monkeypatch, tmp_path, options, message):
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    # The board.
    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: "v73")
    path = _write_header(tmp_path / "8b.header", big[1])
    with pytest.raises(ValueError, match=message):
        Decoder(path, "/data/local/tmp/lfm2-8b-a1b-rtn.bundle", tensor_parallel=True, **options)


def test_config_allows_q4_only():
    c = _real_config()
    c.require_device_model(fp16=False)
    with pytest.raises(ValueError, match="LFM2-MoE device kernels require a Q4 bundle"):
        c.require_device_model(fp16=True)


# ---------------------------------------------------------------- binding


class HostSession(Qwen3HostSession):
    """The real parameter plans and buffer views, in host memory. A step adds
    pos0 + t and each stage's layer count to the token on its way through:
    tokens[t + 1] = (tokens[t] + pos0 + t + layers) % vocab, or
    scores[t] = -(...) while forced."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.copies, self.loads = [], []

    def _load(self, bid, offset, nbytes, path, start):
        self.loads.append(nbytes)
        return super()._load(bid, offset, nbytes, path, start)

    def _free(self, bid, allocation):
        allocation.alive = False
        self.storage[bid] = bytearray()

    def run_sequence(self, operations):
        # The chat checkpoint copies every stage's conv state.
        from tilelang.hexagon.runtime.sequence import Copy

        operations = list(operations)
        self.copies.append(len(operations))
        for op in operations:
            assert isinstance(op, Copy)
            op.dst.write(op.src.read(op.nbytes, op.src_offset), op.dst_offset)

    def pipeline(self, calls, steps, *, dynamic=False, on_event=None, control=None):
        _, groups, _ = self._pipeline_plan(calls)
        for p, local in groups.items():
            runtime._stage_schedule(p, local, steps, self.streamed_budget)
        assert control is None
        if len(calls[0][2]) - 3 in (len(moe_prefill.BUFFER_ARGS), len(moe_prefill.BUFFER_ARGS) + 1):
            # A prefill: a batch a step through every stage, which share the
            # batch's residual; profiled, each stage's profile follows.
            named = [dict(zip(moe_prefill.BUFFER_ARGS, args)) for _, _, args in calls]
            assert all(a["batch_x"] is named[0]["batch_x"] for a in named)
            pos0, n, step = calls[0][2][-3:]
            assert all(args[-3:-1] == [pos0, n] for _, _, args in calls)
            self.calls.append(("prefill", pos0, n, step.first, steps))
            return
        if dynamic:
            *calls, (kernel, process, args) = calls
            assert kernel is self.kernels[-1] and process == calls[-1][1]
            output, stops, offset, n_forced, n_new = args
            assert output is calls[-1][2][moe.BUFFER_ARGS.index("tokens")] and stops.processes == (process,) and offset.first == 0
            stop_ids = struct.unpack("8i", stops.read())
        named = [dict(zip(moe.BUFFER_ARGS, args)) for _, _, args in calls]
        assert named[0]["tokens"] is named[-1]["tokens"] and all(a["xs"] is named[0]["xs"] for a in named)
        self.calls.append((calls[0][2][-1].first, steps))
        vocab = named[-1]["logits"].nbytes // 4
        for s in range(steps):
            for i, ((kernel, _, args), a) in enumerate(zip(calls, named)):
                pos0, forced, step = args[-3:]
                t = step.first + s
                if i == 0:
                    value = struct.unpack("i", a["tokens"].read(4, 4 * t))[0] + pos0 + t
                else:
                    value = struct.unpack("i", a["xs"].read(4))[0]
                value += int(kernel.params[moe.BUFFER_ARGS.index("op_norm")].shape[0])
                if i + 1 < len(calls):
                    a["xs"].write(struct.pack("i", value))
                elif t + 1 < forced:
                    a["scores"].write(struct.pack("f", -value), 4 * t)
                elif t + 1 < a["tokens"].nbytes // 4:
                    a["tokens"].write(struct.pack("i", value % vocab), 4 * (t + 1))
            if dynamic and s + 1 >= n_forced:
                token = struct.unpack("i", output.read(4, 4 * (s + 1)))[0]
                on_event(runtime.PipelineEvent(process, s, len(calls), 0, token))
                if token in stop_ids or s + 2 == n_forced + n_new:
                    return runtime.PipelineResult(s + 1, True)


@pytest.fixture
def host_session(monkeypatch):
    # A Linux board with two cDSPs, even in a phone SDK environment.
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: "v73")
    monkeypatch.setattr(runtime, "Session", HostSession)
    monkeypatch.setattr(runtime, "lower_kernels", lambda kernels, target: [("decode", "", extrac_params(f), out) for f, out in kernels])


# The tiny model's placements: its layers (conv, attention, conv, attention,
# conv; the first two dense) in one process, cut at 3 over two processes or
# both cDSPs, and in three streamed stages, the first a single dense layer.
PLACEMENTS = [
    ({"processes": 1}, [range(5)]),
    ({"processes": 2}, [range(3), range(3, 5)]),
    ({"domains": [3, 4]}, [range(3), range(3, 5)]),
    ({"processes": 3}, [range(2), range(2, 4), range(4, 5)]),
    ({"streamed": True}, [range(1), range(1, 3), range(3, 5)]),
]


@pytest.mark.parametrize(("options", "parts"), PLACEMENTS, ids=["one", "two", "domains", "three", "streamed"])
def test_bindings_and_feedback(moe_bundle, host_session, tmp_path, options, parts):
    c, path = moe_bundle
    h = bundle.read_header(path)
    # The host needs only the header when the device loads the bundle.
    header = tmp_path / "tiny.header"
    header.write_bytes(Path(path).read_bytes()[: h["data_offset"]])
    # The decode's binding: prompts through forced decode.
    d = Decoder(str(header), path, 512, 300, prefill_rows=None, **options)
    try:
        streamed = bool(options.get("streamed"))
        assert d.moe and d.staged and d.prefill_rows is None and not d.w8a8
        assert [st.layers for st in d.stages] == parts
        assert d.session.domains == tuple(options.get("domains", [3] * (1 if streamed else len(parts))))
        assert [st.process for st in d.stages] == [0 if streamed else i for i in range(len(parts))]
        # One kernel per stage (no two have the same layer kinds), then the control stage.
        assert [st.kernel for st in d.stages] == list(range(len(parts))) and len(d.session.kernels) == len(parts) + 1
        sizes = list(map(len, d.session.storage))
        assert sizes == sorted(sizes, reverse=True)
        tables = [t.numpy().tobytes() for t in rope_tables(c, 512)]
        for st in d.stages:
            args = dict(zip(moe.BUFFER_ARGS, st.decode, strict=True))
            plans = d.session.kernels[st.kernel].plans
            assert [b.nbytes for b in st.decode] == [p.nbytes for p in plans[: len(moe.BUFFER_ARGS)]]
            assert st.kv == [args["kv_k"], args["kv_v"]] and st.conv_state is args["conv_state"]
            ranges = moe.stage_ranges(c, st.layers)
            with open(path, "rb") as f:
                for name in moe.BUNDLE_ARGS:
                    buf = args[name]
                    assert buf.streamed == (streamed and name in moe.STACKS)
                    start = h["data_offset"] + h["tensors"][name]["offset"]
                    if name in moe.STACKS:
                        first, count = ranges[name]
                        if not count:
                            assert buf.nbytes == 128
                            continue
                        start += bundle.part_nbytes(h, name, first)
                    elif not (st.first if name.startswith("embed") else st.last):
                        assert buf.nbytes == 128
                        continue
                    f.seek(start)
                    assert buf.read() == f.read(buf.nbytes), name
            attends = any(map(c.is_attention, st.layers))
            assert [args[k].read() == t for k, t in zip(("cos", "sin"), tables)] == [attends] * 2
            # The token, the residual and the endpoints' outputs cross processes; the rest is the stage's own.
            ends = sorted({d.stages[0].process, d.stages[-1].process})
            assert args["tokens"].processes == (tuple(ends) if st.first or st.last else (st.process,))
            assert args["xs"].processes == tuple(range(d.session.processes))
            for key in ("logits", "scores", "sampling", "head", "final_norm"):
                assert args[key].processes == (d.stages[-1].process if st.last else st.process,)
            for key in ("kv_k", "kv_v", "conv_state", "x", "part", "ff", "cand", "moe.w13", "conv"):
                assert args[key].processes == (st.process,) and not args[key]._allocation.writable
        assert d.stops.processes == (d.stages[-1].process,)

        ids = [1, 9, 23]
        actual, _ = d.run(ids, 11, 257, len(ids))
        for t in range(2, 257):
            ids.append((ids[t] + 11 + t + 5) % c.vocab)
        assert actual == ids
        assert d.session.calls == [(0, 128), (128, 128), (256, 1)]
        assert d.last_run_seconds() == 0.75
        assert d.score([5, 8, 1]) == [-10.0, -14.0]
        # A whole-capacity prompt through forced decode: the kernel suppresses the last prediction.
        d.session.calls.clear()
        d.prefill(ids + [0] * (300 - len(ids)))
        assert d.session.calls == [(0, 128), (128, 128), (256, 44)] and d.last_run_seconds() == 0.75
        # Token events through the control stage, a reused prefix, and a stop.
        answer = next(d.stream([5, 8, 1], 4, chunk=4, reuse=True))
        changed = [5, 8, 1, answer[0], 91]
        assert [t for part in d.stream(changed, 2, reuse=True) for t in part] == d.generate(changed, 2)
        expected = d.generate([5, 8, 1], 254)
        assert list(d.stream([5, 8, 1], 254)) == [[t] for t in expected]
        assert d.session.calls[-1] == (0, 256)
        timings = []
        assert list(d.stream([5, 8, 1], 254, stop_tokens=[8, 1, expected[0]], timings=timings)) == [[expected[0]]]
        assert timings == [("decode", 3, 0.25)]
        # The states the device keeps: KV of each attention layer, conv of each conv layer.
        for st in d.stages:
            for buf in st.kv:
                buf.write(torch.arange(buf.nbytes // 4, dtype=torch.float32))
            st.conv_state.write(torch.full((st.conv_state.nbytes // 4,), float(st.index)))
        cache = d.kv_positions(3)
        assert len(cache) == 2
        for k, v, positions in cache:
            assert k.shape == v.shape == (c.kv_heads, 3, c.head_dim) and positions.tolist() == [0, 1, 2]
            assert k[1, 2, 5].item() == 512 * 64 + 2 * 64 + 5 + k[0, 0, 0].item()
        conv = d.conv_states()
        assert conv.shape == (3, 2, c.dim)
        assert conv[:, 0, 0].tolist() == [float(i) for i, st in enumerate(d.stages) for layer in st.layers if not c.is_attention(layer)]
        d.reset()
        assert not d.conv_states().any()
        with pytest.raises(ValueError, match="forced token"):
            d.generate([c.vocab], 1)
    finally:
        d.close()


def _halves(raw, t, spans, rank) -> bytes:
    """Rank's half of every row range `spans` of a stack's (entry, slice) planes."""
    planes = np.frombuffer(raw, np.uint8).reshape(t["shape"][1] * (len(raw) * t["shape"][0] // t["nbytes"]), sum(spans), -1)
    ends = np.cumsum([0, *spans])
    return np.concatenate([planes[:, a + rank * (b - a) // 2 :][:, : (b - a) // 2] for a, b in zip(ends, ends[1:])], axis=1).tobytes()


@pytest.mark.parametrize("processes", [2, 4])
@pytest.mark.parametrize("device_file", [False, True])
def test_tensor_parallel_loading(moe_bundle, host_session, monkeypatch, processes, device_file):
    """Each rank's arguments against the whole tensors, loaded in batches of
    several experts whose copies share a request."""
    c, path = moe_bundle
    h = bundle.read_header(path)
    # Two K-slices of w1 and w3, or of a smaller projection more.
    monkeypatch.setattr(stages, "LOAD_BYTES", 1 << 20)
    d = Decoder(path, path if device_file else None, 128, 64, tensor_parallel=True, processes=processes, prefill_rows=None)
    try:
        assert d.prefill_rows is None and not d.w8a8 and d.session.domains == (3, 4) * (processes // 2)
        assert [st.rank for st in d.stages] == [0, 1] * (processes // 2)
        assert [st.kernel for st in d.stages] == [i // 2 for i in range(processes)] and len(d.session.kernels) == processes // 2 + 1
        blocks = {name: sum(rows) // 128 for name, rows in stages._moe_rows(c).items()}
        entries = 0
        with open(path, "rb") as f:
            for st in d.stages:
                assert st.decode[-1] == st.rank and len(st.decode) == len(moe.GANG_ARGS) + 1
                args = dict(zip(moe.GANG_ARGS, st.decode))
                plans = d.session.kernels[st.kernel].plans
                assert [b.nbytes for b in st.decode[:-1]] == [p.nbytes for p in plans[: len(moe.GANG_ARGS)]]
                assert st.control is args["control"] and st.conv_state is args["conv_state"] and st.kv == [args["kv_k"], args["kv_v"]]
                ranges = moe.stage_ranges(c, st.layers)
                for name in moe.BUNDLE_ARGS:
                    t, stem = h["tensors"][name], name.removesuffix(".scale")
                    start, count = ranges.get(name, (0, t["shape"][0]))
                    if (
                        not count
                        or (name.startswith("embed") and not st.first)
                        or (name in ("head", "head.scale", "final_norm") and not st.last)
                    ):
                        assert args[name].nbytes == 128
                        continue
                    f.seek(h["data_offset"] + t["offset"] + bundle.part_nbytes(h, name, start))
                    raw = f.read(bundle.part_nbytes(h, name, count))
                    if stem in blocks:
                        # In whole blocks, as codes and scales are cut alike.
                        raw = _halves(raw, t, [n // 128 for n in stages._moe_rows(c)[stem]], st.rank)
                        entries += count
                    elif stem in ("embed", "head"):
                        raw = raw[len(raw) // 2 * st.rank :][: len(raw) // 2]
                    else:
                        pair = (st.process - st.rank, st.process - st.rank + 1)
                        assert args[name].processes == pair, name
                    assert args[name].read() == raw, name
                for key in ("control", "tokens", "x", "mix", "ff", "cos", "sin"):
                    assert args[key].processes == tuple(range(processes)), key
                for key in ("kv_k", "kv_v", "conv_state", "part", *moe.projection_args(moe.PROJECTIONS)):
                    assert args[key].processes == (st.process,), key
                last = (processes - 2, processes - 1)
                for key in ("logits", "scores", "sampling", "cand"):
                    assert args[key].processes == (last if st.last else (st.process,)), key
        # Far fewer requests than rows ranges, and none past the buffer.
        assert len(d.session.copies) < entries / 4 and max(d.session.copies) > 16
        assert not device_file or max(d.session.loads) <= max(1 << 20, c.vocab // 2 * c.dim)
    finally:
        d.close()


def test_two_pairs_pipeline(moe_bundle, host_session):
    """Call grouping, the control stage's process, and the KV and conv state
    that the ranks' halves make up, over a chat checkpoint and a reset."""
    c, path = moe_bundle
    d = Decoder(path, max_pos=128, max_tokens=64, domains=[3, 4, 3, 4], tensor_parallel=True, prefill_rows=None)
    try:
        s, page, seen = d.session, d.stages[0].control, []
        assert page.nbytes == runtime.Session.control_bytes(3) and d.stops.processes == (2,)

        def pipeline(calls, steps, *, control, dynamic=False, on_event=None):
            records, groups, depths = s._pipeline_plan(calls)
            members = [(0, 0), (0, 1), (1, 2), (1, 3)]
            assert control is page and not any(depths)
            assert [(r.index, r.process) for r in records] == members + [(2, 2)] * dynamic
            for p, local in groups.items():
                runtime._stage_schedule(p, local, steps, 0)
            for g, gang in enumerate(calls[:2]):
                assert [args[-4] for _, _, args in gang] == [0, 1] and {k.index for k, _, _ in gang} == {g}
            seen.append((calls[0][0][2][-1].first, steps))
            if dynamic:
                assert calls[2][0] is s.kernels[-1] and calls[2][2][:2] == [d.tokens, d.stops]
                on_event(runtime.PipelineEvent(2, 0, 2, 0, 17))
                return runtime.PipelineResult(1, True)

        s.pipeline = pipeline
        d.CALL_STEPS = 4
        d.prefill([7] * 6)
        assert list(d.stream([7], 5, stop_tokens=[17])) == [[17]]
        assert seen == [(0, 4), (4, 2), (0, 5)]

        layers = [st.layers for st in d.stages[::2]]
        for p, st in enumerate(d.stages):
            for buf in st.kv:
                buf.write(torch.full((buf.nbytes // 4,), float(p)))
            st.conv_state.write(torch.full((st.conv_state.nbytes // 4,), p + 1.0))
        owner = [g for g, r in enumerate(layers) for i in r if c.is_attention(i)]
        for g, (k, v, positions) in zip(owner, d.kv_positions(3), strict=True):
            assert positions.tolist() == [0, 1, 2] and k.shape == v.shape == (8, 3, 64)
            assert k[:, 2, 63].tolist() == v[:, 0, 0].tolist() == [2.0 * g] * 4 + [2.0 * g + 1] * 4
        conv = d.conv_states()
        owner = [g for g, r in enumerate(layers) for i in r if not c.is_attention(i)]
        assert conv.shape == (3, 2, c.dim)
        for g, state in zip(owner, conv, strict=True):
            assert (state[:, : c.dim // 2] == 2 * g + 1).all() and (state[:, c.dim // 2 :] == 2 * g + 2).all()
        d._copy_chat_conv(restore=False)
        d.reset()
        assert not d.conv_states().any()
        d._copy_chat_conv(restore=True)
        assert torch.equal(d.conv_states(), conv)
    finally:
        d.close()


@pytest.mark.parametrize(("options", "parts"), PLACEMENTS, ids=["one", "two", "domains", "three", "streamed"])
def test_prefill_bindings_and_calls(moe_bundle, host_session, tmp_path, options, parts):
    """The W8A8 prefill's arguments: the decode's weights and state, the
    batch's residual on every process, and the scratch of the stage's
    process; a batch a pipeline step, and prompts of one or two tokens
    through forced decode."""
    c, path = moe_bundle
    d = Decoder(path, max_pos=512, max_tokens=300, prefill_rows=128, **options)
    try:
        assert d.w8a8 and d.prefill_rows == 128 and not d.adaptive_prefill and d.prefill_workers == 4
        kernels = len({st.kernel for st in d.stages})
        assert d.prefill_first == kernels and len(d.session.kernels) == kernels + len({st.prefill_kernel for st in d.stages}) + 1
        for st in d.stages:
            args = dict(zip(moe_prefill.BUFFER_ARGS, st.prefill, strict=True))
            plans = d.session.kernels[d.prefill_first + st.prefill_kernel].plans
            assert [b.nbytes for b in st.prefill] == [p.nbytes for p in plans[: len(moe_prefill.BUFFER_ARGS)]]
            decode = dict(zip(moe.BUFFER_ARGS, st.decode))
            for name in (*moe.STACKS, "embed", "embed.scale", "cos", "sin", "kv_k", "kv_v", "conv_state", "tokens"):
                assert args[name] is decode[name], name
            assert args["batch_x"] is d.batch_x and args["batch_x"].processes == tuple(range(d.session.processes))
            for name in stages.MOE_SCRATCH:
                assert args[name].processes == (st.process,)
        d.prefill(list(range(300)), 5)
        assert d.session.calls == [("prefill", 5, 300, 0, 3)] and d.last_run_seconds() == 0.25
        d.session.calls.clear()
        d.prefill([5, 8, 1])
        d.prefill([5, 8], 3)
        assert d.session.calls == [("prefill", 0, 3, 0, 1), (0, 2)]
    finally:
        d.close()


@pytest.mark.parametrize("processes", [2, 4])
@pytest.mark.parametrize("profile", [False, True], ids=["plain", "profile"])
def test_tensor_parallel_prefill_bindings_and_calls(moe_bundle, host_session, processes, profile):
    """Both ranks' prefill arguments: the decode's halves and state, one copy
    of each exchange, a scratch of their own; and a gang a batch and a pair."""
    from engine.kernels.common.profile_prefill import MOE_PHASES, moe_profile_words

    c, path = moe_bundle
    d = Decoder(path, max_pos=512, max_tokens=300, prefill_rows=128, tensor_parallel=True, processes=processes, profile_prefill=profile)
    try:
        pairs = processes // 2
        assert d.w8a8 and d.prefill_rows == 128 and d.prefill_workers == 4 and not d.adaptive_prefill
        assert [st.prefill_kernel for st in d.stages] == [i // 2 for i in range(processes)]
        assert d.prefill_first == pairs and len(d.session.kernels) == 2 * pairs + 1
        names = [*moe_prefill.GANG_ARGS[:-1], *(["times"] if profile else []), "control"]
        for st in d.stages:
            assert st.prefill[-1] == st.rank
            args = dict(zip(names, st.prefill[:-1], strict=True))
            plans = d.session.kernels[d.prefill_first + st.prefill_kernel].plans
            assert len(plans) == len(names) + 4 and [b.nbytes for b in st.prefill[:-1]] == [p.nbytes for p in plans[: len(names)]]
            decode = dict(zip(moe.GANG_ARGS, st.decode))
            for name in (*moe.STACKS, "embed", "embed.scale", "cos", "sin", "kv_k", "kv_v", "conv_state", "tokens", "control"):
                assert args[name] is decode[name], name
            for name in moe_prefill.SHARED:
                assert args[name].processes == tuple(range(processes)), name
            for name in ("queries", "expert_out", *(["times"] if profile else [])):
                assert args[name].processes == (st.process,), name
        for a, b in stages.gangs(d.stages):
            for name, x, y in zip(names, a.prefill, b.prefill):
                if name in moe_prefill.SHARED:
                    assert (x.id, x.offset, x.nbytes) == (y.id, y.offset, y.nbytes), name

        seen = []

        def pipeline(calls, steps, *, control):
            assert control is d.stages[0].control and len(calls) == pairs
            for gang in calls:
                assert [args[-4] for _, _, args in gang] == [0, 1]
                pos0, n, step = gang[0][2][-3:]
                kernels = {k.index for k, _, _ in gang}
                assert len(kernels) == 1
            seen.append(("prefill" if min(kernels) >= pairs else "decode", pos0, n, step.first, steps))

        d.session.pipeline = pipeline
        d.prefill(list(range(300)), 5)
        d.prefill([5, 8, 1])
        d.prefill([5, 8], 3)
        assert seen[:2] == [("prefill", 5, 300, 0, 3), ("prefill", 0, 3, 0, 1)]
        assert len(seen) == 3 and seen[2][0] == "decode" and seen[2][-1] == 2
        if profile:
            words = moe_profile_words(c.moe.experts)
            for st, times in zip(d.stages, d.phase_times, strict=True):
                assert times.nbytes == 3 * len(st.layers) * 4 * words * 8
                times.write(torch.full((times.nbytes // 8,), st.rank, dtype=torch.int64))
            phases, _ = d.prefill_profile(300, details=True)
            assert phases.shape == (3, c.layers, 8, len(MOE_PHASES))
            assert (phases[:, :, :4] == 0).all() and (phases[:, :, 4:] == 1).all()
            assert d.prefill_expert_profile(300)[0].shape == (3, c.layers, 8, c.moe.experts)
    finally:
        d.close()


def test_tensor_parallel_prefill_falls_back_to_512_rows(moe_bundle, host_session, monkeypatch):
    """When VTCM does not hold the adaptive kernel, the buffers of 512 rows
    in the tensor-parallel plan."""
    from tvm.error import InternalError

    c, path = moe_bundle
    lower = runtime.lower_kernels

    def short(kernels, target):
        # The residual's rows are the kernel's largest batch.
        for func, _ in kernels:
            if any(tuple(b.shape) == (1024, c.dim) for b in func.buffer_map.values()):
                raise InternalError("the kernel needs 9 MiB in simultaneous VTCM arenas")
        return lower(kernels, target)

    monkeypatch.setattr(runtime, "lower_kernels", short)
    d = Decoder(path, max_pos=2048, max_tokens=2048, tensor_parallel=True)
    try:
        assert d.tensor_parallel and d.prefill_rows == 512 and not d.adaptive_prefill
        assert d.batch_x.nbytes == 512 * c.dim * 4 and [st.rank for st in d.stages] == [0, 1]
        hidden = dict(zip(moe_prefill.GANG_ARGS, d.stages[1].prefill))["hidden"]
        assert hidden.nbytes == (512 * c.moe.top_k + 64) * c.moe.ff * 2
    finally:
        d.close()


def test_adaptive_prefill_batches(moe_bundle, host_session):
    """By default 1024-row kernels, which run 512-row batches below 1024 rows."""
    c, path = moe_bundle
    d = Decoder(path, max_pos=2048, max_tokens=2048, processes=2)
    try:
        assert d.w8a8 and d.adaptive_prefill and d.prefill_rows == 1024 and d.batch_x.nbytes == 1024 * c.dim * 4
        for n, batches in ((3, 1), (1000, 2), (1023, 2), (1024, 1), (1500, 2), (2048, 2)):
            d.session.calls.clear()
            d.prefill(list(range(n)))
            assert d.session.calls == [("prefill", 0, n, 0, batches)], n
    finally:
        d.close()


@pytest.mark.parametrize(
    ("options", "rows", "batches", "prompts"),
    [
        ({"processes": 2}, 128, 3, ((300, 3), (3, 1))),
        ({"streamed": True}, 128, 3, ((300, 3), (129, 2))),
        # 512-row batches below 1024 rows, else 1024.
        ({"processes": 1}, "auto", 2, ((1000, 2), (1500, 2), (3, 1))),
    ],
    ids=["two", "streamed", "adaptive"],
)
def test_prefill_profile(moe_bundle, host_session, options, rows, batches, prompts):
    """--profile-prefill: each stage's profile, after its prefill arguments and
    beside its process's scratch, for every batch of the token capacity; and
    the Decoder's reads of the last prefill's batches, by phase, counter and
    expert."""
    from engine.kernels.common.profile_prefill import MOE_COUNTERS, MOE_PHASES, moe_profile_words

    c, path = moe_bundle
    capacity = 2048 if rows == "auto" else 300
    d = Decoder(path, max_pos=2048 if rows == "auto" else 512, max_tokens=capacity, prefill_rows=rows, profile_prefill=True, **options)
    try:
        P, C, E, W = len(MOE_PHASES), len(MOE_COUNTERS), c.moe.experts, moe_profile_words(c.moe.experts)
        assert d.profile_prefill and d.adaptive_prefill == (rows == "auto")
        for st in d.stages:
            times = st.prefill[-1]
            plans = d.session.kernels[d.prefill_first + st.prefill_kernel].plans
            assert len(st.prefill) == len(moe_prefill.BUFFER_ARGS) + 1 and times is d.phase_times[st.index]
            assert times.nbytes == plans[len(moe_prefill.BUFFER_ARGS)].nbytes == batches * len(st.layers) * 4 * W * 8
            assert times.processes == (st.process,)
            # Each word names its batch, layer, worker and place.
            b, l, w, i = torch.meshgrid(*map(torch.arange, (batches, len(st.layers), 4, W)), indexing="ij")
            times.write((((b * 100 + st.layers.start + l) * 10 + w) * 1000 + i).flatten())

        def word(b, l, w, i):
            return ((b * 100 + l) * 10 + w) * 1000 + i

        for n, count in prompts:
            d.session.calls.clear()
            d.prefill(list(range(n)))
            assert d.session.calls == [("prefill", 0, n, 0, count)]
            phases, counters = d.prefill_profile(n, details=True)
            assert phases.shape == (count, c.layers, 4, P) and counters.shape == (*phases.shape, C)
            assert torch.equal(d.prefill_profile(n), phases)
            expert_rows, expert_cycles = d.prefill_expert_profile(n)
            assert expert_rows.shape == expert_cycles.shape == (count, c.layers, 4, E)
            for b, l, w in ((0, 0, 0), (count - 1, c.layers - 1, 3), (0, 3, 2)):
                assert phases[b, l, w].tolist() == [word(b, l, w, p) for p in range(P)]
                assert counters[b, l, w, 2].tolist() == [word(b, l, w, P + 2 * C + k) for k in range(C)]
                assert expert_rows[b, l, w].tolist() == [word(b, l, w, P * (1 + C) + e) for e in range(E)]
                assert expert_cycles[b, l, w].tolist() == [word(b, l, w, P * (1 + C) + E + e) for e in range(E)]
    finally:
        d.close()


def test_bench_prints_the_moe_profile(monkeypatch, capsys):
    """bench.py --profile-prefill on LFM2-MoE: each worker's phases that ran
    in a layer, with their counters, then each MoE layer's experts."""
    import bench
    from engine.kernels.common.profile_prefill import MOE_COUNTERS, MOE_PHASES

    gather, barrier = MOE_PHASES.index("gather"), MOE_COUNTERS.index("barrier")
    phases = torch.zeros((1, 3, 2, len(MOE_PHASES)), dtype=torch.int64)
    phases[0, :, :, 0] = 100
    phases[0, 2, :, gather] = torch.tensor([7, 9])
    counters = torch.zeros((*phases.shape, len(MOE_COUNTERS)), dtype=torch.int64)
    counters[0, 2, 1, gather, barrier] = 5
    rows = torch.zeros((1, 3, 2, 4), dtype=torch.int64)
    rows[0, 2, :, 3] = 17
    cycles = torch.zeros_like(rows)
    cycles[0, 2, :, 3] = torch.tensor([40, 41])
    d = Mock(qwen3=False, moe=True, w8a8=True, prefill_workers=2, prefill_rows=512, adaptive_prefill=False)
    d.profile_prefill, d.profile_decode = True, False
    d.c.bos, d.c.vocab, d.c.is_moe_layer = 1, 65536, lambda layer: layer >= 2
    d.stages, d.session.domains = [Mock(layers=range(3))], (3,)
    d.last_run_seconds.return_value = 0.03
    d.prefill_profile.return_value = (phases, counters)
    d.prefill_expert_profile.return_value = (rows, cycles)
    monkeypatch.setattr(bench, "Decoder", Mock(return_value=d))
    monkeypatch.setattr(sys, "argv", ["bench", "host", "device", "--pp", "500", "--tg", "0", "--runs", "1", "--profile-prefill"])
    bench.main()
    d.prefill_profile.assert_called_once_with(500, details=True)
    d.prefill_expert_profile.assert_called_once_with(500)
    lines = capsys.readouterr().out.splitlines()
    assert "LFM2-MoE pp500 last run 30.000 ms including embedding, handoffs and RPC" in lines
    zeros = [0] * len(MOE_COUNTERS)
    assert "0 2 gather 0 7 " + " ".join(map(str, zeros)) in lines
    assert "0 2 gather 1 9 " + " ".join(map(str, zeros[:barrier] + [5] + zeros[barrier + 1 :])) in lines
    # Only the phases that ran: no gather in the dense layers.
    assert sum(line.startswith("0 1 ") for line in lines) == 2 and sum(" gather " in line for line in lines) == 2
    experts = lines[lines.index("batch layer expert rows cycles_by_worker") + 1 :]
    assert experts == ["0 2 0 0 0 0", "0 2 1 0 0 0", "0 2 2 0 0 0", "0 2 3 17 40 41"]


def test_equal_stages_share_a_kernel(host_session, monkeypatch, tmp_path):
    """Stages of the same layer kinds in the same order, with the same ends,
    share a kernel: here two middle stages of one conv MoE layer each."""
    from engine.model.config import CONV, FULL
    from engine.model.tiny import random_weights

    c = replace(tiny_lfm2_moe_decode()[0], layer_types=(CONV, FULL, CONV, CONV, CONV))
    path = str(tmp_path / "convs.bundle")
    bundle.write(path, c.to_dict(), *build_tensors(c, random_weights(c)))
    parts = [range(2), range(2, 3), range(3, 4), range(4, 5)]

    def plan(c, header, max_pos, max_tokens, placement):
        chosen = stages._stages(parts)
        buffers = stages._lfm2_moe_buffers(c, header, max_pos, max_tokens, chosen, False, arch=placement.arch, rows=placement.rows)
        buffers.check()
        return chosen, buffers

    monkeypatch.setattr(stages, "_plan_lfm2_moe", plan)
    d = Decoder(path, max_pos=128, max_tokens=32, processes=4)
    try:
        assert [st.layers for st in d.stages] == parts
        assert [st.kernel for st in d.stages] == [0, 1, 1, 2]
        # The prefill writes no token: the last stage takes the middle ones' kernel.
        assert [st.prefill_kernel for st in d.stages] == [0, 1, 1, 1] and len(d.session.kernels) == 3 + 2 + 1
        assert d.generate([7], 3) == [12, 18, 25]
    finally:
        d.close()


def test_setup_closes_the_session_on_a_short_bundle(moe_bundle, host_session, monkeypatch, tmp_path):
    closed = []

    class ShortLoad(HostSession):
        def close(self):
            if not self._closed:
                closed.append(self.calls)
            super().close()

    monkeypatch.setattr(runtime, "Session", ShortLoad)
    empty = tmp_path / "empty"
    empty.touch()
    with pytest.raises(ValueError, match="ends inside"):
        Decoder(moe_bundle[1], str(empty), max_pos=128, max_tokens=32, streamed=True)
    assert closed == [[]]


def test_binding_checks_every_argument_size(moe_bundle, host_session, monkeypatch):
    allocate = stages.BufferPlan.allocate

    def shorten(plan, *args):
        bufs = allocate(plan, *args)
        bufs[1, "part"] = bufs[1, "part"].at(0, 128)
        return bufs

    monkeypatch.setattr(stages.BufferPlan, "allocate", shorten)
    with pytest.raises(ValueError, match="stage 1's part buffer has 128 bytes, its kernel takes 16384"):
        Decoder(moe_bundle[1], max_pos=128, max_tokens=32, processes=2)

    def shorten_prefill(plan, *args):
        bufs = allocate(plan, *args)
        bufs["batch_x"] = bufs["batch_x"].at(0, 128)
        return bufs

    monkeypatch.setattr(stages.BufferPlan, "allocate", shorten_prefill)
    with pytest.raises(ValueError, match="stage 0's batch_x buffer has 128 bytes, its kernel takes 524288"):
        Decoder(moe_bundle[1], max_pos=128, max_tokens=32, processes=2, prefill_rows=128)


# ---------------------------------------------------------------- command line


def test_cli(big, monkeypatch, tmp_path, capsys):
    import bench
    import generate
    import ppl

    path = _write_header(tmp_path / "8b.header", big[1])
    decoder = Mock(prefill_rows=None, w8a8=False, qwen3=False, moe=True, fp16=False, profile_decode=False, profile_prefill=False)
    decoder.c.bos, decoder.c.vocab = 1, 65536
    decoder.stages = [Mock(layers=range(13)), Mock(layers=range(13, 24))]
    decoder.session.domains = (3, 4)
    decoder.last_run_seconds.return_value = 0.25
    make = Mock(return_value=decoder)
    monkeypatch.setattr(bench, "Decoder", make)
    # A whole-capacity forced prompt needs no extra token slot, as on Qwen3.
    argv = ["bench", path, "device", "--domains", "3,4", "--max-pos", "4096", "--pp", "4096", "--tg", "128", "--prefill-rows", "none"]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    assert make.call_args.kwargs["domains"] == [3, 4] and make.call_args.kwargs["max_pos"] == 4096
    out = capsys.readouterr().out
    assert "prefill: none (the decode, a token a step)" in out
    assert "the layers' stages: [0, 13) [13, 24) on domains (3, 4)" in out
    assert len(decoder.prefill.call_args.args[0]) == 4096
    decoder.run.assert_called_with([1], 0, 128, 1, 0.0)

    text = Mock(eos=7, stop_tokens=(7,))
    text.chat.return_value = [1, 13, 27]
    text.decode.return_value = "answer"

    def stream(prompt, n, temperature, seed, *, chunk, timings, reuse, stop_tokens):
        assert chunk is None and stop_tokens == (7,)
        timings.append(("decode", 4, 0.25))
        yield [17]
        yield [7]

    decoder.stream.side_effect = stream
    monkeypatch.setattr(generate, "Decoder", make)
    monkeypatch.setattr(generate, "Text", lambda _: text)
    monkeypatch.setattr(sys, "argv", ["generate", path, "device", "ckpt", "--prompt", "hi", "--streamed", "--show-ids", "--max-new", "32"])
    generate.main()
    assert make.call_args.kwargs["streamed"] and make.call_args.kwargs["prefill_rows"] == "auto"
    assert "reply IDs [17]" in capsys.readouterr().out

    corpus = tmp_path / "text"
    corpus.write_text("two windows")
    monkeypatch.setattr(windows, "tokenize", lambda *_: torch.arange(2048))
    decoder.score.return_value = [-1.0] * 1023
    monkeypatch.setattr(ppl, "Decoder", make)
    monkeypatch.setattr(sys, "argv", ["ppl", path, "device", "ckpt", "--text", str(corpus), "--windows", "2", "--processes", "2"])
    ppl.main()
    assert make.call_args.kwargs == {"prefill_rows": None, "processes": 2}
    # The bundle's BOS starts each window.
    assert [call.args[0][:2] for call in decoder.score.call_args_list] == [[1, 0], [1, 1023]]


@pytest.mark.parametrize(
    ("script", "options", "message"),
    [
        ("bench", "--tensor-parallel --prefill-rows 100", "must be a positive multiple of 128 rows"),
        ("bench", "--tensor-parallel --overlap", "LFM2-MoE does not overlap prefill batches yet"),
        ("bench", "--tensor-parallel --profile-decode", "--profile-decode reports only Qwen3's phases"),
        ("bench", "--domains 3,4 --overlap", "LFM2-MoE does not overlap prefill batches yet"),
        ("bench", "--streamed-kv", "LFM2-MoE keeps its KV resident"),
        ("bench", "--prefill-rows 100", "must be a positive multiple of 128 rows"),
        ("bench", "--w8a8 --prefill-rows none", "conflicts with --w8a8"),
        ("bench", "--profile-prefill --prefill-rows none", "--profile-prefill requires W8A8 prefill"),
        ("generate", "--tensor-parallel --streamed", "--tensor-parallel requires resident process pairs"),
        ("ppl", "--streamed-kv", "LFM2-MoE keeps its KV resident"),
    ],
)
def test_cli_rejects_before_any_kernel(big, no_build, monkeypatch, tmp_path, capsys, script, options, message):
    import importlib

    module = importlib.import_module(script)
    path = _write_header(tmp_path / "8b.header", big[1])
    argv = [script, path, "device"]
    if script == "generate":
        monkeypatch.setattr(module, "Text", lambda _: Mock(chat=Mock(return_value=[1, 2])))
        argv += ["ckpt", "--prompt", "hi"]
    if script == "ppl":
        monkeypatch.setattr(windows, "tokenize", lambda *_: torch.arange(2048))
        corpus = tmp_path / "text"
        corpus.write_text("text")
        argv += ["ckpt", "--text", str(corpus)]
    monkeypatch.setattr(sys, "argv", argv + options.split())
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2 and message in capsys.readouterr().err


# ---------------------------------------------------------------- device

MAX_POS, MAX_TOKENS = 128, 64
PROMPT = [1, 523, 77, 3001]
STEPS = 9  # four forced steps, then six greedy ones


def _device_run(c, path, **options) -> dict:
    """The tiny model through the Decoder: greedy after a forced prompt, the
    caches, forced scores, and the same tokens by events and in host chunks.
    Prompts run through forced decode: the prefill has tests of its own
    (test_tilelang_hexagon_llm_lfm2_moe_prefill.py)."""
    d = Decoder(path, max_pos=MAX_POS, max_tokens=MAX_TOKENS, prefill_rows=None, **options)
    try:
        out = {"stages": [st.layers for st in d.stages]}
        out["ids"], out["logits"] = d.run(PROMPT, 0, STEPS, len(PROMPT))
        out["kv"] = [t for k, v, _ in d.kv_positions(STEPS) for t in (k, v)]
        out["conv"] = d.conv_states()
        out["scores"] = d.score(out["ids"])
        new = out["ids"][len(PROMPT) :]
        # Events through the control stage, stopping at a token.
        assert [t for part in d.stream(PROMPT, len(new)) for t in part] == new
        assert list(d.stream(PROMPT, len(new), stop_tokens=[new[1]])) == [[t] for t in new[: new.index(new[1]) + 1]]
        assert d.generate(PROMPT, len(new)) == new
        # Calls of three steps continue where the last stopped.
        d.CALL_STEPS = 3
        d.reset()
        ids, logits = d.run(PROMPT, 0, STEPS, len(PROMPT))
        assert ids == out["ids"] and torch.equal(logits, out["logits"])
        return out
    finally:
        d.close()


def _departure(run, ref, state) -> tuple:
    """The first way a Decoder run departs from the reference's arithmetic
    (`reference`'s steps and state), or None: a greedy token, a forced
    log-probability, the final logits or the state; and the largest
    differences of the last three."""
    ids, problem = run["ids"], None
    for t in range(len(PROMPT) - 1, STEPS):
        argmax = int(np.argmax(ref[t]["logits"]))
        if ids[t + 1] != argmax:
            problem = problem or f"step {t}: token {ids[t + 1]}, the reference's {argmax}"
    for t, r in enumerate(ref):
        logp = torch.log_softmax(torch.from_numpy(r["logits"]).double(), -1)[ids[t + 1]].item()
        if abs(run["scores"][t] - logp) > 1e-3 * max(1.0, abs(logp)):
            problem = problem or f"step {t}: forced log-probability {run['scores'][t]:.5f}, the reference's {logp:.5f}"
    kv = [t.numpy() for pair in zip(state.k, state.v) for t in pair]
    stats = {
        "logits": _rel(run["logits"], ref[-1]["logits"]),
        "kv": max(_rel(got.numpy(), want) for got, want in zip(run["kv"], kv, strict=True)),
        "conv": _rel(run["conv"].numpy(), torch.stack(state.conv).numpy()),
    }
    if stats["logits"] > LOGITS_TOL or stats["kv"] > STATE_TOL or stats["conv"] > STATE_TOL:
        problem = problem or f"differences {stats}"
    return problem, stats


def check_device_run(c, path, run, label):
    """Teacher-forced with the device's tokens: the reference's greedy token
    at every free step, its forced log-probabilities, the final logits and
    state.

    The kernels route with the HVX sigmoid, the reference with an fp64 one,
    each from its own residual, so a near tie may break apart, as the decode
    tests' check_run allows. Where the run departs from the reference, one of
    the reference's routes, teacher-forced to experts within MODEL_ROUTE_TIE
    of its own (_swaps), must explain the whole run."""
    model = BundleModel(path).decode_model
    ids = run["ids"]
    ref, state = reference(model, ids, STEPS)
    problem, stats = _departure(run, ref, state)
    flip = None
    if problem is not None:
        alternatives = []
        for u in range(STEPS):
            for layer in c.moe_layers:
                sel, _, score = ref[u]["routes"][layer]
                alternatives += [((u, layer), alt) for alt in _swaps(score, sel, MODEL_ROUTE_TIE)]
        for key, alt in alternatives:
            trial, trial_state = reference(model, ids, STEPS, {key: alt})
            explained, trial_stats = _departure(run, trial, trial_state)
            if explained is None:
                flip, stats = (key, alt), trial_stats
                break
        else:
            pytest.fail(f"{label}: {problem}, and no near-tie route explains it")
        print(f"\n{label}: step {flip[0][0]} layer {flip[0][1]} took experts {flip[1]}, a near tie; the reference is teacher-forced there")
    print(
        f"\n{label}: stages {[(r.start, r.stop) for r in run['stages']]}, ids {ids[len(PROMPT) :]}, "
        + ", ".join(f"{k} {v:.2e}" for k, v in stats.items())
        + f", near ties {int(flip is not None)}"
    )


def _reference_run(c, model, overrides) -> dict:
    """What the Decoder would report of kernels that take the routes
    `overrides` and otherwise compute as the reference: _device_run's run."""
    ids = list(PROMPT)
    for t in range(len(PROMPT) - 1, STEPS):
        ref, _ = reference(model, ids, t + 1, overrides)
        ids.append(int(np.argmax(ref[t]["logits"])))
    ref, state = reference(model, ids, STEPS, overrides)
    return {
        "stages": [range(c.layers)],
        "ids": ids,
        "logits": torch.from_numpy(ref[-1]["logits"]),
        "kv": [t for pair in zip(state.k, state.v) for t in pair],
        "conv": torch.stack(state.conv),
        "scores": [torch.log_softmax(torch.from_numpy(r["logits"]).double(), -1)[ids[t + 1]].item() for t, r in enumerate(ref)],
    }


def test_device_check_allows_only_near_ties(moe_bundle, monkeypatch):
    """A run that took other experts at the reference's closest call to
    route: check_device_run teacher-forces the reference there when the tie
    covers that call, and fails when it does not."""
    c, path = moe_bundle
    model = BundleModel(path).decode_model
    own = _reference_run(c, model, {})
    check_device_run(c, path, own, "the reference's own run")
    ref, state = reference(model, own["ids"], STEPS)
    calls = sorted(
        (_margin(score, sel), u, layer) for u in range(STEPS) for layer in c.moe_layers for sel, _, score in [ref[u]["routes"][layer]]
    )
    for margin, u, layer in calls:
        sel, _, score = ref[u]["routes"][layer]
        (alt,) = _swaps(score, sel, margin * 1.01)
        run = _reference_run(c, model, {(u, layer): alt})
        # The other experts must show for the check to see them.
        if _departure(run, ref, state)[0] is not None:
            break
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "MODEL_ROUTE_TIE", 2 * margin)
    check_device_run(c, path, run, f"took {alt} at step {u} layer {layer}")
    monkeypatch.setattr(module, "MODEL_ROUTE_TIE", margin / 2)
    with pytest.raises(pytest.fail.Exception, match="no near-tie route explains it"):
        check_device_run(c, path, run, "")


DEVICE_PLACEMENTS = [
    pytest.param({"processes": 1}, id="one"),
    pytest.param({"processes": 2}, id="two", marks=MULTI_PROCESS),
    pytest.param({"streamed": True}, id="streamed"),
]


@DEVICE
@pytest.mark.parametrize("options", DEVICE_PLACEMENTS)
def test_decoder_matches_the_reference_device(moe_bundle, options):
    c, path = moe_bundle
    run = _device_run(c, path, **options)
    check_device_run(c, path, run, f"Decoder({options})")


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_DOMAINS") != "3,4",
    reason="requires both SA8650 cDSPs",
)
def test_domains_match_the_reference_device(moe_bundle):
    """The layer split over both cDSPs, and the same kernels on one."""
    c, path = moe_bundle
    across = _device_run(c, path, domains=[3, 4])
    check_device_run(c, path, across, "Decoder(domains=[3, 4])")
    local = _device_run(c, path, domains=[3, 3])
    assert local["ids"] == across["ids"] and local["scores"] == across["scores"]
    for a, b in zip([local["logits"], *local["kv"], local["conv"]], [across["logits"], *across["kv"], across["conv"]], strict=True):
        assert torch.equal(a, b)


def _exact_run(path, **options) -> tuple:
    """Every way to generate, and the tensors that each leaves."""
    d = Decoder(path, max_pos=MAX_POS, max_tokens=MAX_TOKENS, prefill_rows=None, **options)
    try:
        ids, logits = d.run(PROMPT, 0, 40, len(PROMPT))
        tensors = [logits, d.conv_states(), *(t for k, v, _ in d.kv_positions(40) for t in (k, v))]
        scores = d.score(ids)
        d.reset()
        sampled, logits = d.run(PROMPT, 0, 20, len(PROMPT), 1.0, 37)
        tensors += [logits, d.conv_states()]
        new = ids[len(PROMPT) :]
        assert [t for part in d.stream(PROMPT, len(new)) for t in part] == new
        # The second turn continues the first. The third departs from the
        # second's reply, so it restores the conv state after its prompt.
        restores, copy = [], d._copy_chat_conv
        d._copy_chat_conv = lambda *, restore: (restores.append(restore), copy(restore=restore))
        prompts, turns = [PROMPT], []
        for extra in ([91, 7], [73, 81], []):
            turns.append([t for part in d.stream(prompts[-1], 6, reuse=True) for t in part])
            tensors += [d.conv_states(), *(t for k, v, _ in d.kv_positions(len(prompts[-1]) + 5) for t in (k, v))]
            if extra:
                prompts.append([*prompts[-1], *(turns[-1] if len(turns) == 1 else turns[-1][:1]), *extra])
        assert restores == [False, False, True, False]
        for prompt, turn in zip(prompts, turns):
            assert d.generate(prompt, 6) == turn
        return (ids, scores, sampled, turns), tensors
    finally:
        d.close()


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_DOMAINS") != "3,4",
    reason="requires both SA8650 cDSPs",
)
@pytest.mark.parametrize("processes", [2, 4])
def test_tensor_parallel_device(moe_bundle, processes):
    """One and two pairs against the layer split, bit for bit."""
    _, path = moe_bundle
    want, want_tensors = _exact_run(path, domains=[3, 4])
    got, tensors = _exact_run(path, tensor_parallel=True, processes=processes)
    assert got == want
    for i, (a, b) in enumerate(zip(tensors, want_tensors, strict=True)):
        assert torch.equal(a, b), i
