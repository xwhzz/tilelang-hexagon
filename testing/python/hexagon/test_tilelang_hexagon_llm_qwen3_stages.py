"""Qwen3 stage binding, feedback across calls and device placement parity."""

import os
import struct
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tilelang.engine.lower import extrac_params
from tilelang.hexagon.runtime import session as runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/hexagon/llm"))
from engine.model import windows  # noqa: E402
from engine.model.config import Config  # noqa: E402
from engine.weights import bundle  # noqa: E402
from engine.kernels.qwen3 import decode_q4 as qwen  # noqa: E402
from engine.runtime import stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from engine.weights.tiny_q4 import tiny_qwen3  # noqa: E402
from llm_test_utils import word_tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    c, w, q = tiny_qwen3(vocab=1409, layers=3)
    path = tmp_path_factory.mktemp("qwen") / "tiny.bundle"
    bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
    return str(path)


class HostSession(runtime.Session):
    """Use the real parameter plans and buffer views. Simulate one add per layer."""

    @classmethod
    def of_lowered(cls, lowered, *, dsp_arch, **options):
        return cls(lowered, **options)

    def __init__(self, kernels, *, processes, domains, streamed_budget=0):
        self.processes, self._domains = processes, tuple(domains or [3] * processes)
        self._multiple_domains = len(set(self._domains)) > 1
        self.streamed_budget = streamed_budget
        self._closed = False
        self._allocations, self.storage, self.calls = {}, [], []
        self.kernels = [runtime.SessionKernel(self, i, name, params, out) for i, (name, _, params, out) in enumerate(kernels)]

    @property
    def worker_capacities(self):
        return (4,) * self.processes

    def buffer(self, nbytes, processes=None, *, streamed=False, writable=False):
        bid = len(self.storage)
        procs = tuple(range(self.processes) if processes is None else processes)
        a = runtime._BufferAllocation(bid, nbytes, 1, processes=procs, streamed=streamed, writable=writable)
        self._allocations[bid] = a
        self.storage.append(bytearray(nbytes))
        return runtime.DeviceBuffer(self, bid, nbytes, processes=procs, _allocation=a)

    def _read(self, bid, offset, n):
        return self.storage[bid][offset : offset + n]

    def _write(self, bid, offset, raw):
        self.storage[bid][offset : offset + len(raw)] = raw

    def _load(self, bid, offset, nbytes, path, start):
        with open(path, "rb") as f:
            f.seek(start)
            return f.readinto(memoryview(self.storage[bid])[offset : offset + nbytes])

    def pipeline(self, calls, steps, *, dynamic=False, on_event=None, control=None):
        _, groups, _ = self._pipeline_plan(calls)
        for p, local in groups.items():
            runtime._stage_schedule(p, local, steps, self.streamed_budget)
        assert control is None
        if dynamic:
            *calls, (kernel, process, args) = calls
            assert kernel is self.kernels[-1] and process == calls[-1][1]
            output, stops, offset, n_forced, n_new = args
            assert output is calls[-1][2][-9] and stops.processes == (process,) and offset.first == 0
            stop_ids = struct.unpack("8i", stops.read())
        self.calls.append((calls[0][2][-1].first, steps))
        for s in range(steps):
            for i, (_, _, args) in enumerate(calls):
                tokens, _, scores, _, xs, layers, pos0, forced, step = args[-9:]
                t = step.first + s
                if i == 0:
                    value = struct.unpack("i", tokens.read(4, 4 * t))[0] + pos0 + t
                else:
                    value = struct.unpack("i", xs.read(4))[0]
                value += layers
                if i + 1 < len(calls):
                    xs.write(struct.pack("i", value))
                elif t + 1 < forced:
                    scores.write(struct.pack("f", -value), 4 * t)
                elif t + 1 < tokens.nbytes // 4:
                    tokens.write(struct.pack("i", value % 1409), 4 * (t + 1))
            if dynamic and s + 1 >= n_forced:
                token = struct.unpack("i", output.read(4, 4 * (s + 1)))[0]
                on_event(runtime.PipelineEvent(process, s, len(calls), 0, token))
                if token in stop_ids or s + 2 == n_forced + n_new:
                    return runtime.PipelineResult(s + 1, True)

    def last_run_seconds(self):
        return 0.25

    def close(self):
        self._closed = True
        self.storage.clear()


@pytest.fixture
def host_session(monkeypatch):
    # The fake agent models a Linux board with two cDSPs, even in a phone
    # SDK environment. The default-selection test overrides the architecture.
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: "v73")
    monkeypatch.setattr(runtime, "Session", HostSession)
    monkeypatch.setattr(runtime, "lower_kernels", lambda kernels, target: [("decode", "", extrac_params(f), out) for f, out in kernels])


@pytest.mark.parametrize("options", [{"processes": 1}, {"domains": [3, 4]}, {"processes": 3}, {"streamed": True}, {"streamed_kv": True}])
def test_qwen3_bindings_and_feedback(model, options, host_session, tmp_path):
    h = bundle.read_header(model)
    # Exercise both host writes and device file loads into nonzero offsets.
    header = tmp_path / "tiny.header"
    header.write_bytes(Path(model).read_bytes()[: h["data_offset"]])
    options = {**options, "prefill_rows": None}
    d = Decoder(str(header), model, 512, 300, **options) if "domains" in options else Decoder(model, max_pos=512, max_tokens=300, **options)
    try:
        assert d.prefill_rows is None and not d.w8a8
        assert d.session.domains == tuple(options.get("domains", [3] * options.get("processes", 1)))
        sizes = list(map(len, d.session.storage))
        assert sizes == sorted(sizes, reverse=True)
        for st in d.stages:
            *args, count = st.decode
            assert count == len(st.layers)
            sizes = [p.nbytes for p in d.session.kernels[st.kernel].plans[:-4]]
            for j in [*range(len(qwen.STACKS)), len(qwen.BUNDLE_ARGS) + 2, len(qwen.BUNDLE_ARGS) + 3]:
                sizes[j] *= count
            assert [b.nbytes for b in args] == sizes
            assert len({a.id for a in args[: len(qwen.STACKS)]}) == 1
            with open(model, "rb") as f:
                for k, buf in zip(qwen.BUNDLE_ARGS, args):
                    assert buf.streamed == (k in qwen.STACKS and bool(options.get("streamed") or options.get("streamed_kv")))
                    assert not buf._allocation.writable
                    start = h["data_offset"] + h["tensors"][k]["offset"]
                    if k in qwen.STACKS:
                        start += bundle.part_nbytes(h, k, st.layers.start)
                    elif not (st.first if k.startswith("embed") else st.last):
                        assert buf.nbytes == 128
                        continue
                    f.seek(start)
                    assert buf.read() == f.read(buf.nbytes)
        ids = [1, 9, 23]
        actual, _ = d.run(ids, 11, 257, len(ids))
        for t in range(2, 257):
            ids.append((ids[t] + 11 + t + 3) % d.c.vocab)
        assert actual == ids
        assert d.session.calls == [(0, 128), (128, 128), (256, 1)]
        assert d.last_run_seconds() == 0.75
        assert d.score([5, 8, 1]) == [-8.0, -12.0]
        d.prefill(ids + [0] * (300 - len(ids)))
        assert d.last_run_seconds() == 0.75
        answer = next(d.stream([5, 8, 1], 4, chunk=4, reuse=True))
        changed = [5, 8, 1, answer[0], 91]
        assert [t for part in d.stream(changed, 2, reuse=True) for t in part] == d.generate(changed, 2)
        expected = d.generate([5, 8, 1], 254)
        assert list(d.stream([5, 8, 1], 254)) == [[t] for t in expected]
        assert d.session.calls[-1] == (0, 256)
        timings = []
        assert list(d.stream([5, 8, 1], 254, stop_tokens=[8, 1, expected[0]], timings=timings)) == [[expected[0]]]
        assert timings == [("decode", 3, 0.25)]
        assert d._chat_backup is None and d.conv_states().numel() == 0
        with pytest.raises(ValueError, match="forced token"):
            d.generate([d.c.vocab], 1)
    finally:
        d.close()


@pytest.mark.parametrize("device_file", [False, True])
def test_qwen3_tensor_parallel_binding(model, host_session, device_file):
    h = bundle.read_header(model)
    d = Decoder(model, model if device_file else None, max_pos=512, max_tokens=300, tensor_parallel=True, prefill_rows=None)
    try:
        assert d.prefill_rows is None and not d.w8a8
        assert d.session.domains == (3, 4) and len(d.session.kernels) == 2
        assert d.logits.nbytes == d.c.vocab * 4
        control = d.stages[0].control
        assert control.offset == 0 and control.nbytes == runtime.Session.control_bytes(2)
        assert len(d.stages) == 2
        for rank, st in enumerate(d.stages):
            assert st.first and st.last and st.layers == range(3) and st.kernel == 0
            assert st.decode[-2:] == [rank, 3]
            args = dict(zip(qwen.GANG_ARGS, st.decode[:-2], strict=True))
            assert st.control is args["control"] is control
            for key, buf in args.items():
                private = key.startswith((*qwen.PROJECTIONS, "embed", "head", "kv_"))
                assert buf.processes == ((rank,) if private else (0, 1))
                assert not buf.streamed
            # Reconstruct the expected physical panels from the unsplit
            # bundle, keeping each half of Q, K, V, gate and up separately.
            with open(model, "rb") as f:
                for key in qwen.BUNDLE_ARGS:
                    t = h["tensors"][key]
                    f.seek(h["data_offset"] + t["offset"])
                    data = f.read(t["nbytes"])
                    if key.startswith("embed"):
                        size = args[key].nbytes
                        data = data[rank * size : (rank + 1) * size].ljust(size, b"\0")
                    elif key.startswith((*qwen.PROJECTIONS, "head")):
                        # Tiny has twice as many Q heads as K or V heads.
                        parts = {"attn.qkv": [4, 2, 2], "ffn.w13": [2, 2]}.get(key.removesuffix(".scale"), [2])
                        planes = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(*t["shape"][:2], sum(parts), -1)
                        halves = [part.chunk(2, dim=2)[rank] for part in planes.split(parts, dim=2)]
                        data = torch.cat(halves, dim=2).numpy().tobytes()
                    assert args[key].read() == data, key

        def gang(calls, steps, *, control, dynamic=False, on_event=None):
            records, groups, depths = d.session._pipeline_plan(calls)
            assert depths == ([0, 0] if dynamic else [0])
            assert [(r.index, r.process) for r in records] == [(0, 0), (0, 1)] + ([(1, 0)] if dynamic else [])
            assert control is d.stages[0].control
            for p, local in groups.items():
                runtime._stage_schedule(p, local, steps, 0)
            assert calls[0][0][2][-1].first == calls[0][1][2][-1].first
            d.session.calls.append((calls[0][0][2][-1].first, steps))
            if dynamic:
                assert calls[1][:2] == (d.session.kernels[-1], 0)
                assert calls[1][2][:2] == [d.tokens, d.stops]
                on_event(runtime.PipelineEvent(0, 0, 1, 0, 17))
                return runtime.PipelineResult(1, True)

        d.session.pipeline = gang
        d.prefill([7] * 257)
        assert d.session.calls == [(0, 128), (128, 128), (256, 1)]
        assert d.last_run_seconds() == 0.75
        assert list(d.stream([7], 257, stop_tokens=[17])) == [[17]]
        assert d.session.calls[-1] == (0, 257)
        for p, st in enumerate(d.stages):
            for buf in st.kv:
                buf.write(struct.pack("e", p) * (buf.nbytes // 2))
        cache = d.kv_positions(2)
        assert len(cache) == 3
        for k, v, positions in cache:
            assert positions.tolist() == [0, 1]
            for t in (k, v):
                assert torch.equal(t, torch.tensor([0, 0, 1, 1]).view(4, 1, 1).expand(4, 2, 128))
    finally:
        d.close()


@pytest.fixture(scope="module")
def pair_model(tmp_path_factory):
    c, w, q = tiny_qwen3(vocab=1409, layers=5)
    path = tmp_path_factory.mktemp("pairs") / "tiny.bundle"
    bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
    return str(path)


@pytest.mark.parametrize("device_file", [False, True])
def test_qwen3_two_pair_loading(pair_model, host_session, device_file):
    """Both ranks' panels of both layer ranges make up the whole tensors."""
    h = bundle.read_header(pair_model)
    d = Decoder(pair_model, pair_model if device_file else None, max_pos=512, max_tokens=300, tensor_parallel=True, processes=4)
    try:
        assert d.session.domains == (3, 4, 3, 4)
        ranges = [st.layers for st in d.stages]
        assert ranges[0] == ranges[1] and ranges[2] == ranges[3] and [*ranges[0], *ranges[2]] == list(range(5))
        args = [dict(zip(qwen.GANG_ARGS, st.decode[:-2], strict=True)) for st in d.stages]
        for st, a in zip(d.stages, args):
            params = d.session.kernels[st.kernel].plans[: len(qwen.GANG_ARGS)]
            for (key, buf), param in zip(a.items(), params, strict=True):
                assert buf.nbytes == param.nbytes * (len(st.layers) if key in qwen.LAYER_ARGS else 1), key
        with open(pair_model, "rb") as f:
            for key in qwen.BUNDLE_ARGS:
                t = h["tensors"][key]
                f.seek(h["data_offset"] + t["offset"])
                data = f.read(t["nbytes"])
                if key.startswith("embed"):
                    assert (args[0][key].read() + args[1][key].read())[: len(data)] == data
                elif key == "final_norm":
                    assert args[2][key].read() == args[3][key].read() == data
                elif not key.startswith((*qwen.PROJECTIONS, "head")):
                    for i in range(2):
                        assert args[i][key].read() + args[2 + i][key].read() == data, key
                else:
                    count, slices = t["shape"][:2]
                    parts = {"attn.qkv": [2, 1, 1], "ffn.w13": [1, 1]}.get(key.removesuffix(".scale"), [1])
                    pairs = [args[2:]] if key.startswith("head") else [args[:2], args[2:]]
                    joined = []
                    for pair in pairs:
                        ranks = [torch.frombuffer(a[key].read(), dtype=torch.uint8) for a in pair]
                        halves = [r.view(-1, slices, sum(parts), len(data) // (2 * count * slices * sum(parts))) for r in ranks]
                        spans = zip(*(half.split(parts, dim=2) for half in halves))
                        joined.append(torch.cat([part for span in spans for part in span], dim=2))
                    assert torch.cat(joined).contiguous().numpy().tobytes() == data, key
    finally:
        d.close()


def test_qwen3_two_pair_pipeline(pair_model, host_session, capsys):
    """Buffer mappings, gang grouping, the control stage and both profiles."""
    import bench
    from engine.kernels.common import profile_decode as prof
    from engine.kernels.common.profile_prefill import PHASES, PROFILE_WORDS

    d = Decoder(
        pair_model, max_pos=1536, max_tokens=1536, domains=[3, 4, 3, 4], tensor_parallel=True, profile_decode=True, profile_prefill=True
    )
    try:
        s, page = d.session, d.stages[0].control
        assert page.processes == (0, 1, 2, 3) and page.nbytes == runtime.Session.control_bytes(3)
        assert [(st.process, st.rank, st.first, st.last) for st in d.stages] == [
            (0, 0, True, False),
            (1, 1, True, False),
            (2, 0, False, True),
            (3, 1, False, True),
        ]
        # The ranks of a pair share kernels, the pairs do not.
        assert [st.kernel for st in d.stages] == [st.prefill_kernel for st in d.stages] == [0, 0, 1, 1]
        assert len(s.kernels) == 5 and d.prefill_first == 2
        for out in (d.logits, d.scores, d.sampling):
            assert out.processes == (2, 3)
        assert d.tokens.processes == (0, 1, 2, 3) and d.stops.processes == (2,)
        shared = {"control", "tokens", "x", "mix", "ff", "cos", "sin"}
        for st in d.stages:
            args = dict(zip((*qwen.GANG_ARGS, "times"), st.decode[:-2], strict=True))
            assert st.decode[-2:] == [st.rank, len(st.layers)] and args["control"] is page
            outputs = {"op_norm", "ffn_norm", "q_norm", "k_norm", "final_norm", "logits", "scores", "sampling", "cand"}
            for key, buf in args.items():
                procs = (0, 1, 2, 3) if key in shared else (2, 3) if st.last and key in outputs else (st.process,)
                assert buf.processes == procs, key
            assert st.prefill[-2:] == [page, st.rank] and st.prefill[-3] is d.tokens
            assert st.prefill[-8] is d.batch_x and st.prefill[-7] is d.stages[0].prefill[-7]
            assert all(b.processes == (st.process,) for b in st.prefill[-6:-3])
            assert [b.nbytes for b in st.prefill[:-1]] == [p.nbytes for p in s.kernels[2 + st.prefill_kernel].plans[:-4]]

        seen = []

        def pipeline(calls, steps, *, control, dynamic=False, on_event=None):
            records, groups, depths = s._pipeline_plan(calls)
            assert control is page and control.nbytes >= s.control_bytes(len(calls))
            members = [(0, 0), (0, 1), (1, 2), (1, 3)]
            assert [(r.index, r.process) for r in records] == members + [(2, 2)] * dynamic and not any(depths)
            for p, local in groups.items():
                runtime._stage_schedule(p, local, steps, 0)
            gangs = [m for gang in calls[:2] for m in gang]
            steps_at = {args[-1].first for _, _, args in gangs}
            assert len(steps_at) == 1
            seen.append((s.kernels.index(gangs[0][0]), s.kernels.index(gangs[2][0]), *steps_at, steps))
            if dynamic:
                assert calls[2][0] is s.kernels[-1] and calls[2][2][:2] == [d.tokens, d.stops]
                on_event(runtime.PipelineEvent(2, 0, 2, 0, 17))
                return runtime.PipelineResult(1, True)

        s.pipeline = pipeline
        d.CALL_STEPS = 2
        d.prefill([7] * 1026)
        d.run([7], 1026, 3, 1)
        assert list(d.stream([7], 4, stop_tokens=[17])) == [[17]]
        assert seen == [(2, 3, 0, 2), (2, 3, 2, 1), (0, 1, 0, 2), (0, 1, 2, 1), (0, 1, 0, 4)]

        for p, st in enumerate(d.stages):
            for buf in st.kv:
                buf.write(struct.pack("e", p) * (buf.nbytes // 2))
            ticks = torch.arange(PROFILE_WORDS, dtype=torch.int64) * (p + 1)
            d.phase_times[p].write(ticks.repeat(3 * len(st.layers) * 4))
            d.decode_times[p].write(torch.full((d.decode_times[p].nbytes // 8,), 10**p, dtype=torch.int64))
        split = len(d.stages[0].layers)
        cache = d.kv_positions(2)
        assert len(cache) == 5
        for i, (k, v, _) in enumerate(cache):
            for t in (k, v):
                assert t[:, 0, 0].tolist() == ([0, 0, 1, 1] if i < split else [2, 2, 3, 3])
        phases = d.prefill_profile(1026)
        assert phases.shape == (3, 5, 8, len(PHASES))
        for layers, workers, value in ((slice(split), slice(4), 1), (slice(split), slice(4, 8), 2), (slice(split, 5), slice(4, 8), 4)):
            assert (phases[:, layers, workers] == value).all()
        # Each rank's cycles add up over the pairs that run in turn.
        data = d.decode_profile(2)
        assert data.shape == (2, *prof.shape(2, 2)) and (data[0] == 101).all() and (data[1] == 1010).all()
        bench.print_qwen3_prefill_profile(d.stages, 512, 1026, 1.0, *d.prefill_profile(1026, details=True))
        summary = capsys.readouterr().out
        assert summary.count(f"layers [0,{split})") == summary.count(f"layers [{split},5)") == 3
        bench.print_decode_profile(d, 2)
        assert "1 4 head 1010" in capsys.readouterr().out
    finally:
        d.close()


def test_qwen3_tensor_parallel_prefill_binding(model, host_session, capsys):
    from bench import print_qwen3_prefill_profile
    from engine.kernels.common.profile_prefill import PHASES, PROFILE_WORDS

    d = Decoder(model, max_pos=1536, max_tokens=1536, tensor_parallel=True, profile_decode=True, profile_prefill=True)
    try:
        assert d.session.domains == (3, 4) and d.prefill_rows == 512 and d.prefill_workers == 4
        assert len(d.session.kernels) == 3 and d.prefill_first == 1
        shared = (*qwen.STACKS, "embed", "embed.scale", "cos", "sin", "kv_k", "kv_v")
        page = d.stages[0].control
        for rank, st in enumerate(d.stages):
            assert st.prefill_kernel == 0 and st.prefill[-1] == rank
            decode = dict(zip((*qwen.GANG_ARGS, "times"), st.decode[:-2], strict=True))
            assert all(st.prefill[i] is decode[k] for i, k in enumerate(shared))
            assert [b.nbytes for b in st.prefill[:-1]] == [p.nbytes for p in d.session.kernels[1].plans[:-4]]
            x, hid, partial, queries, times, tokens, control = st.prefill[-8:-1]
            assert control is page is decode["control"] and tokens is decode["tokens"]
            assert x is d.batch_x and hid is d.stages[0].prefill[-7]
            assert x.processes == hid.processes == (0, 1) and x.id != hid.id
            assert partial.processes == queries.processes == times.processes == (rank,)
            assert times is d.phase_times[rank] and times.id != decode["times"].id
            assert partial.nbytes == 512 * (d.c.dim // 2) * 4 and queries.nbytes == partial.nbytes // 2
            ticks = torch.arange(PROFILE_WORDS, dtype=torch.int64) * (rank + 1)
            times.write(ticks.repeat(3 * d.c.layers * 4))

        def record(calls, steps, *, control):
            records, groups, depths = d.session._pipeline_plan(calls)
            assert control is page and depths == [0]
            assert [(r.index, r.process) for r in records] == [(0, 0), (0, 1)]
            for p, local in groups.items():
                runtime._stage_schedule(p, local, steps, 0)
            first, second = calls[0]
            assert first[0] is second[0] and first[2][-1].first == second[2][-1].first
            d.session.calls.append((first[0] is d.session.kernels[1], first[2][-1].first, steps))

        d.session.pipeline = record
        d.CALL_STEPS = 2
        d.prefill([7, 1408] * 513, pos0=3)
        assert d.last_run_seconds() == 0.5
        phases = d.prefill_profile(1026)
        assert phases.shape == (3, d.c.layers, 8, len(PHASES))
        assert (phases[:, :, :4] == 1).all() and (phases[:, :, 4:] == 2).all()
        print_qwen3_prefill_profile(d.stages, 512, 1026, d.last_run_seconds(), *d.prefill_profile(1026, details=True))
        summary = capsys.readouterr().out
        assert summary.count(f"layers [0,{d.c.layers})") == 3  # One line per batch across both ranks.
        d.run([7], 1029, 2, 1)
        assert d.session.calls == [(True, 0, 2), (True, 2, 1), (False, 0, 2)]
    finally:
        d.close()


def test_qwen3_decode_profile(model, host_session, capsys):
    import bench
    from engine.kernels.common import profile_decode as prof

    header = bundle.read_header(model)
    c = Config.from_dict(header["config"])
    with pytest.raises(ValueError, match="--profile-decode requires --tensor-parallel"):
        Decoder(model, profile_decode=True)
    with pytest.raises(ValueError, match="--profile-decode requires --tensor-parallel"):
        stages.plan_qwen3(c, header, 256, 1, 32, profile_decode=True)
    with pytest.raises(ValueError, match="decode profiling requires tensor parallelism"):
        qwen.make_decode(c, {}, 256, 32, profile=True)
    d = Decoder(model, max_pos=256, max_tokens=32, tensor_parallel=True, profile_decode=True)
    try:
        # Each rank writes private token slots, including across split calls.
        shape = (4, 2, len(prof.PHASES), len(prof.FIELDS))
        calls = []

        def profile(callspec, steps, *, control):
            d.session._pipeline_plan(callspec)
            for _, rank, args in callspec[0]:
                assert args[-7] is control
                times, first = args[-6], args[-1].first
                assert times.processes == (rank,)
                for t in range(first, first + steps):
                    row = torch.zeros(shape[1:], dtype=torch.int64)
                    row[:, :, prof.TOTAL] = 1000 + rank * 100 + t
                    row[0, :, prof.BARRIER] = 7
                    row[1, :, prof.SYNC] = 11
                    times.write(row, t * row.numel() * 8)
            calls.append(steps)

        d.session.pipeline = profile
        d.CALL_STEPS = 3
        d.run([0], 0, 4, 1)
        assert calls == [3, 1]
        data = d.decode_profile(4)
        assert data.shape == (2, *shape)
        assert data[:, -1, 0, 0, 0].tolist() == [1003, 1103]
        bench.print_decode_profile(d, 4)
        output = capsys.readouterr().out
        assert "0 3 all 7010 0 0 0 49 0" in output and "1 4 head 1102" in output
        with pytest.raises(ValueError, match="profile length"):
            d.decode_profile(33)
    finally:
        d.close()


def test_qwen3_overlap_binding(model, host_session):
    d = Decoder(model, max_pos=1024, max_tokens=1024, prefill_rows=128, prefill_workers=4, overlap=True, profile_prefill=True)
    try:
        assert d.session.domains == (3, 4)
        page = d.stages[0].prefill_control
        assert page.processes == (0, 1) and page.nbytes == runtime.Session.control_bytes(2)
        size = 128 * d.c.dim * 4
        for st in d.stages:
            params = d.session.kernels[d.prefill_first + st.prefill_kernel].plans
            assert [b.nbytes for b in st.prefill] == [p.nbytes for p in params[:-3]]
        # Both stages share one double-size root. Workspaces and profile
        # counters have one writer each and must stay private.
        a, b = d.stages
        root = a.prefill[-6]
        assert root is b.prefill[-6] and root.nbytes == 2 * size and root.processes == (0, 1)
        assert page.id != root.id
        for st in d.stages:
            assert all(buf.processes == (st.process,) for buf in [*st.kv, *st.prefill[-5:-1]])

        seen = []

        def record(calls, steps, *, control=None):
            records, groups, depths = d.session._pipeline_plan(calls)
            assert [(r.index, r.process) for r in records] == [(0, 0), (1, 1)]
            for p, local in groups.items():
                runtime._stage_schedule(p, local, steps, 0)
            assert control is (page if depths[0] else None)
            producer = calls[0].members if depths[0] else calls[0]
            assert producer[2][-1].first == calls[1][2][-1].first
            seen.append((producer[2][-1].first, steps, depths))

        d.session.pipeline = record
        d.CALL_STEPS = 3
        # The second call starts in slot 1, even though its edge epochs reset.
        d.prefill([7] * 641, pos0=5)
        assert seen == [(0, 3, [2, 0]), (3, 3, [2, 0])]
        assert d.last_run_seconds() == 0.5
        assert d.batch_x.id == root.id and d.batch_x.offset == size and d.batch_x.nbytes == size
        # A one-step tail falls back to strict turns, still using slot 1.
        d.prefill([7] * 385)
        assert seen[-2:] == [(0, 3, [2, 0]), (3, 1, [0, 0])]
        assert d.batch_x.offset == size
        d.prefill([7] * 128)
        assert d.batch_x.offset == 0 and seen[-1] == (0, 1, [0, 0])
        d.run([7], 128, 3, 1)
        assert seen[-1] == (0, 3, [0, 0])

        # Generation keeps the ring for prefill only. Stop on the head's
        # process in a third, strict stage, even with two cDSPs.
        def schedule(calls, steps, *, control=None, dynamic=False, on_event=None):
            if not dynamic:
                return record(calls, steps, control=control)
            records, _, depths = d.session._pipeline_plan(calls)
            assert control is None and depths == [0, 0, 0]
            assert [(r.index, r.process) for r in records] == [(0, 0), (1, 1), (2, 1)]
            assert calls[-1][2][:2] == [d.tokens, d.stops]
            on_event(runtime.PipelineEvent(1, 0, 2, 0, 8))
            return runtime.PipelineResult(1, True)

        d.session.pipeline = schedule
        assert list(d.stream([7] * 257, 4, stop_tokens=[8])) == [[8]]
        assert seen[-1] == (0, 2, [2, 0])
    finally:
        d.close()


def test_qwen3_unequal_middle_stages_share_kernel(tmp_path, host_session):
    c, w, q = tiny_qwen3(vocab=1409, layers=5)
    path = tmp_path / "uneven.bundle"
    bundle.write(path, c.to_dict(), *build_tensors(c, w, q))
    d = Decoder(str(path), max_pos=256, max_tokens=32, processes=4, prefill_workers=4)
    try:
        assert [st.kernel for st in d.stages] == [0, 1, 1, 2]
        assert [st.decode[-1] for st in d.stages] == [1, 2, 1, 1]
        assert [st.prefill_kernel for st in d.stages] == [0, 1, 2, 3]
        assert d.prefill_first == 3
        for st in d.stages:
            params = d.session.kernels[d.prefill_first + st.prefill_kernel].plans
            assert [b.nbytes for b in st.prefill] == [p.nbytes for p in params[:-3]]
        assert d.generate([7], 2) == [12, 18]
    finally:
        d.close()


@pytest.mark.parametrize("key", ["attn.qkv.scale", "kv_v"])
def test_qwen3_rejects_short_layer_span(model, host_session, monkeypatch, key):
    allocate = stages.BufferPlan.allocate

    def shorten(plan, *args):
        bufs = allocate(plan, *args)
        buf = bufs[0, key]
        bufs[0, key] = buf.at(0, buf.nbytes // 3)
        return bufs

    monkeypatch.setattr(stages.BufferPlan, "allocate", shorten)
    with pytest.raises(ValueError, match=f"invalid {key} buffer for 3 layers"):
        Decoder(model, max_pos=256, max_tokens=32, processes=1, prefill_rows=None)


def test_qwen3_short_load_closes_before_dispatch(model, tmp_path, monkeypatch, host_session):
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
        Decoder(model, str(empty), max_pos=256, max_tokens=32, streamed=True, prefill_rows=None)
    assert closed == [[]]


def test_streamed_window_wrap_and_handle_limit():
    plan = stages.BufferPlan(1, budget=100)
    for i, size in enumerate((40, 10, 50)):
        plan.add(i, size, stream_stage=i)
    plan.add("resident", 10)
    assert plan.streamed_budget == 90 and plan.check() == [100]
    plan = stages.BufferPlan(1, budget=4096)
    for i in range(256):
        plan.add(i, 1)
    assert plan.check() == [256]
    plan.add(256, 1)
    with pytest.raises(ValueError, match="buffer limit"):
        plan.check()


def test_turn_and_recycler_pages_count_as_resident_mappings():
    for count, streamed in ((1, False), (2, False), (1, True)):
        plan = stages.BufferPlan.for_target(count, "v73", streamed=streamed)
        for i in range(255):
            plan.add(i, 1)
        turn = count == 2 or streamed
        assert plan.check() == [(255 + turn) * 4096] * count
        plan.add(255, 1)
        if turn:
            with pytest.raises(ValueError, match="resident mapping limit"):
                plan.check()
        else:
            assert plan.check() == [256 * 4096]


def test_v73_peak_charges_whole_pages_and_separate_grant_limit():
    plan = stages.BufferPlan.for_target(1, "v73", streamed=True)
    plan.temporary[0] = 1
    plan.add("pinned", (512 << 20) - 8192)
    for i in range(2):
        plan.add(i, (1536 << 20) - 1, stream_stage=i)
    assert plan.streamed_budget == plan.grant_limit == 3 << 30
    assert plan.check() == [3584 << 20]  # exactly including temporary and turn page
    plan.buffers["pinned"].nbytes += 1
    with pytest.raises(ValueError, match="IOVA bank budget"):
        plan.check()
    del plan.buffers["pinned"]
    plan.buffers[0].nbytes += 2
    with pytest.raises(ValueError, match="domain IOVA grant budget"):
        plan.check()


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_streamed_kv_schedules(model, host_session, monkeypatch, arch):
    from tilelang.hexagon import target

    monkeypatch.setattr(target, "hexagon_arch", lambda _: arch)
    factory = Mock(wraps=qwen.make_decode)
    monkeypatch.setattr(qwen, "make_decode", factory)
    d = Decoder(model, max_pos=1024, max_tokens=1024, prefill_workers=4, streamed_kv=True)
    try:
        assert [call.kwargs["streamed_kv"] for call in factory.call_args_list] == [arch == "v79"] * 3
        for st in d.stages:
            assert st.kv == st.decode[19:21] == st.prefill[16:18]
            assert all(kv.streamed and kv._allocation.writable for kv in st.kv)
            assert st.decode[0].streamed and not st.decode[0]._allocation.writable

        def check(calls, steps):
            records, _, _ = d.session._pipeline_plan(calls)
            for rec, st in zip(records, d.stages, strict=True):
                assert rec.streamed == {b.id: b._allocation.nbytes for b in (st.decode[0], *st.kv)}
            runtime._stage_schedule(0, records, steps, d.session.streamed_budget)
            with pytest.raises(ValueError, match="successor"):
                runtime._stage_schedule(0, records, steps, d.session.streamed_budget - 1)
            d.session.calls.append(steps)

        d.session.pipeline = check
        d.prefill([17] * 513)
        d.run([0], 513, 8, 1)
        assert d.session.calls == [2, 8]
    finally:
        d.close()


def test_streamed_roots_share_a_stage_budget():
    plan = stages.BufferPlan(1, budget=128, page_size=8)
    plan.add("resident", 1)
    with pytest.raises(ValueError, match="writable"):
        plan.add("bad", 1, writable=True)
    # With a single stage the wrap reuses all its allocations.
    plan.add((0, "weights"), 31, stream_stage=0)
    plan.add((0, "kv"), 15, stream_stage=0, writable=True)
    assert plan.streamed_budget == 48
    # Group by stage even when roots were declared out of order. The largest
    # adjacent pair wraps from stage 3 (72) back to stage 0 (48).
    for i, size in ((3, 55), (1, 7), (2, 17)):
        plan.add((i, "weights"), size, stream_stage=i)
    for i in (1, 2, 3):
        plan.add((i, "kv"), 9, stream_stage=i, writable=True)
    assert plan.streamed_budget == 120 and plan.check() == [128]
    plan.budget -= 1
    with pytest.raises(ValueError, match="including scratch"):
        plan.allocate(None, "", None)


@pytest.mark.parametrize(
    ("arch", "kwargs", "rows", "workers"),
    [
        ("v79", {}, 512, 6),
        ("v73", {}, 512, 4),
        ("v79", {"prefill_rows": 1024}, 1024, 4),
        ("v79", {"w8a8": False}, None, None),
        ("v73", {"tensor_parallel": True}, 512, 4),
        ("v73", {"tensor_parallel": True, "w8a8": True}, 512, 4),
        ("v73", {"tensor_parallel": True, "prefill_rows": 1024}, 1024, 4),
        ("v73", {"tensor_parallel": True, "w8a8": False}, None, None),
        ("v73", {"tensor_parallel": True, "prefill_rows": None}, None, None),
    ],
)
def test_qwen3_prefill_defaults(model, host_session, monkeypatch, arch, kwargs, rows, workers):
    from tilelang.hexagon import target

    monkeypatch.setattr(target, "hexagon_arch", lambda _: arch)
    monkeypatch.setattr(HostSession, "worker_capacities", (6 if arch == "v79" else 4,))
    d = Decoder(model, max_pos=1536, max_tokens=1536, **kwargs)
    try:
        assert (d.prefill_rows, d.prefill_workers) == (rows, workers)
        assert d.w8a8 == (rows is not None)
        assert not d.adaptive_prefill
        assert len(d.session.kernels) == (3 if rows else 2)
    finally:
        d.close()


@pytest.fixture
def no_build(monkeypatch):
    """Fail even if a constructor bypasses Session.__init__ via of_lowered."""
    from engine.kernels.qwen3 import prefill_w8a8 as prefill_qwen3

    def fail(*args, **kwargs):
        pytest.fail("invalid options reached kernel creation, lowering or session setup")

    monkeypatch.setattr(qwen, "make_decode", fail)
    monkeypatch.setattr(prefill_qwen3, "make_prefill", fail)
    monkeypatch.setattr(qwen, "lower_stage", fail)
    monkeypatch.setattr(runtime, "lower_kernels", fail)
    monkeypatch.setattr(runtime, "device_worker_capacity", fail)
    for entry in ("__init__", "of_lowered", "_open"):
        monkeypatch.setattr(runtime.Session, entry, fail)


@pytest.mark.parametrize(
    "options",
    [
        {"domains": [3, 4]},
        {"streamed": True},
        {"streamed_kv": True},
        {"overlap": True},
        {"tensor_parallel": True},
        {"tensor_parallel": True, "w8a8": False},
    ],
)
def test_bank_limit_rejects_every_placement_before_lowering(model, no_build, monkeypatch, options):
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: "v73")
    monkeypatch.setattr(stages, "V73_BANK_LIMIT", 4096)
    with pytest.raises(ValueError, match="v73 IOVA bank budget 4096 bytes"):
        Decoder(model, max_pos=512, max_tokens=512, **options)


def test_qwen3_rejects_invalid_prefill_and_bad_capacity_before_session(model, no_build):
    with pytest.raises(ValueError, match="four workers per cDSP"):
        Decoder(model, tensor_parallel=True, prefill_workers=6)
    with pytest.raises(ValueError, match="at most 512"):
        Decoder(model, prefill_rows=1024, prefill_workers=6)
    with pytest.raises(ValueError, match="W8A8 prefill is unavailable"):
        Decoder(model, prefill_rows=None, w8a8=True)
    with pytest.raises(ValueError, match="256-aligned"):
        Decoder(model, max_pos=384)
    with pytest.raises(ValueError, match="one process"):
        Decoder(model, processes=2, streamed_kv=True)
    for options in (
        {"domains": [3, 3]},
        {"domains": [4, 3]},
        {"domains": [3]},
        {"domains": [3, 4, 3]},
        {"domains": [3, 3, 4, 4]},
        {"domains": [3, 4, 4, 3]},
        {"domains": [3, 4] * 3},
        {"domains": [3, 4] * 4},
        {"domains": [3, 4], "processes": 4},
        {"domains": [3, 4, 3, 4], "processes": 2},
        {"processes": 1},
        {"processes": 3},
        {"processes": 6},
        {"processes": 4, "streamed": True},
        {"streamed": True},
        {"streamed_kv": True},
    ):
        with pytest.raises(
            ValueError, match="process pairs on --domains 3,4 or 3,4,3,4. Use --processes auto or 2 or 4 without --streamed"
        ):
            Decoder(model, tensor_parallel=True, **options)
    for options in (
        {"domains": [3, 3]},
        {"domains": [4, 3]},
        {"processes": 1},
        {"processes": 4},
        {"domains": [3, 4, 3, 4]},
        {"streamed": True},
        {"streamed_kv": True},
        {"tensor_parallel": True},
        {"tensor_parallel": True, "processes": 4},
        {"w8a8": False},
    ):
        with pytest.raises(ValueError, match="overlap requires"):
            Decoder(model, overlap=True, **options)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"domains": [2]}, "--domains"),
        ({"domains": [True]}, "--domains"),
        ({"domains": [3, 4], "processes": 1}, "--domains.*--processes"),
        ({"processes": True}, "--processes"),
        ({"processes": 0}, "--processes"),
        ({"streamed": True, "domains": [3, 4]}, "--streamed.*--domains"),
        ({"streamed_kv": True, "domains": [3, 4]}, "--streamed-kv.*--domains"),
        ({"streamed_kv": 1}, "streamed_kv must be a bool"),
        ({"streamed": True, "tensor_parallel": True}, "--tensor-parallel.*--streamed"),
        ({"overlap": True, "tensor_parallel": True}, "--overlap.*--tensor-parallel"),
        ({"w8a8": False, "prefill_rows": 128}, "--no-w8a8.*--prefill-rows"),
        ({"prefill_rows": 384}, "128/256/512/1024"),
        ({"prefill_rows": "none"}, "--prefill-rows"),
        ({"prefill_workers": True}, "--workers"),
        ({"profile_decode": True}, "--profile-decode.*--tensor-parallel"),
        ({"max_tokens": 1}, "max_tokens"),
    ],
)
def test_invalid_placement(model, no_build, kwargs, message):
    with pytest.raises(ValueError, match=message):
        Decoder(model, **kwargs)


def test_unsupported_target_before_lowering(monkeypatch, model, no_build):
    from tilelang.hexagon import target
    from tilelang.hexagon.runtime import config

    monkeypatch.setattr(config, "hlos", lambda: "android")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: "v79")
    for options in ({"domains": [4]}, {"domains": [3, 4]}, {"tensor_parallel": True}, {"overlap": True}):
        with pytest.raises(ValueError, match="SA8650 Linux"):
            Decoder(model, **options)
    monkeypatch.setattr(config, "hlos", lambda: "linux")
    monkeypatch.setattr(target, "hexagon_arch", lambda _: "v73")
    with pytest.raises(ValueError, match="v73.*--workers 6"):
        Decoder(model, prefill_workers=6)
    monkeypatch.setattr(config, "domain_id", lambda: 2)
    with pytest.raises(ValueError, match="TILELANG_HEXAGON_DOMAIN=2.*--domains 3 or 4"):
        Decoder(model)


def test_tied_qwen3_is_host_only(model, no_build, tmp_path):
    h = bundle.read_header(model)
    h["config"].pop("tied")
    for legacy in (False, True):
        if legacy:
            h["config"].pop("model_type")
        path = tmp_path / "tied.bundle"
        bundle.write(path, h["config"], {}, h["quant"])
        with pytest.raises(ValueError, match="tied Qwen3 is host-only"):
            Decoder(path)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("--processes bad", "--processes"),
        ("--domains 3,bad", "--domains"),
        ("--prefill-rows nope", "--prefill-rows"),
        ("--no-w8a8 --prefill-rows 256", "--no-w8a8"),
        ("--streamed --overlap", "--streamed"),
        ("--streamed-kv --overlap", "--streamed-kv"),
        ("--pp -1", "--pp"),
        ("--tg 4096", "--tg needs one extra token"),
        ("--depth 4096 --pp 1", "--depth"),
        ("--runs 0", "--runs"),
        ("--profile-prefill --pp 0", "--profile-prefill"),
        ("--profile-decode --tensor-parallel --tg 0", "--profile-decode"),
    ],
)
def test_invalid_bench_arguments(model, no_build, monkeypatch, capsys, options, message):
    import bench

    monkeypatch.setattr(sys, "argv", ["bench", model, "device", *options.split()])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_invalid_generate_arguments(model, no_build, monkeypatch, capsys):
    import generate

    text = Mock()
    text.chat.side_effect = [[1], [1, 2], [1]]
    monkeypatch.setattr(generate, "Text", lambda _: text)
    argv = ["generate", model, "device", "ckpt", "--max-pos", "256", "--max-new", "256", "--prompt", "hi"]
    for options, message in [(["--prompt", "longer"], "--max-new"), (["--overlap", "--no-w8a8"], "--overlap")]:
        monkeypatch.setattr(sys, "argv", [*argv, *options])
        with pytest.raises(SystemExit) as exc:
            generate.main()
        assert exc.value.code == 2 and message in capsys.readouterr().err


def test_ppl_rejects_unsupported_options(model, no_build, monkeypatch, tmp_path, capsys):
    import ppl

    # Without a BOS, 1023 text tokens are one short of a window.
    word_tokenizer(tmp_path, 8)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(["w1"] * 1023))
    for options, message in [(["--overlap"], "forced decode"), (["--max-pos", "512"], "--max-pos"), ([], "--text needs at least 1024")]:
        monkeypatch.setattr(sys, "argv", ["ppl", model, "device", str(tmp_path), "--text", str(corpus), *options])
        with pytest.raises(SystemExit) as exc:
            ppl.main()
        assert exc.value.code == 2 and message in capsys.readouterr().err


def test_qwen3_cli(model, monkeypatch, tmp_path, capsys):
    import bench
    import generate
    import ppl

    decoder = Mock(prefill_rows=None, stages=[], qwen3=True, moe=False, profile_decode=False, profile_prefill=False)
    decoder.c.bos, decoder.c.vocab = None, 1409
    decoder.last_run_seconds.return_value = 0.25
    make = Mock(return_value=decoder)
    text = Mock(eos=7, stop_tokens=(7, 19))
    text.chat.return_value = [13, 27]
    text.decode.return_value = "answer"

    def stream(prompt, n, temperature, seed, *, chunk, timings, reuse, stop_tokens):
        assert stop_tokens == (7, 19)
        timings.append(("decode", 3, 0.25))
        yield [17, 18, 19]

    decoder.stream.side_effect = stream
    monkeypatch.setattr(generate, "Decoder", make)
    monkeypatch.setattr(generate, "Text", lambda _: text)
    args = ["generate", "host", "device", "ckpt", "--prompt", "hi", "--no-think", "--show-ids", "--domains", "3,4"]
    monkeypatch.setattr(sys, "argv", [*args, "--tensor-parallel"])
    generate.main()
    assert make.call_args.kwargs["domains"] == [3, 4]
    assert make.call_args.kwargs["tensor_parallel"] and make.call_args.kwargs["w8a8"] is None
    text.chat.assert_called_once_with([{"role": "user", "content": "hi"}], enable_thinking=False)
    assert "reply IDs [17, 18]" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*args, "--overlap", "--prefill-rows", "256"])
    generate.main()
    assert make.call_args.kwargs["overlap"] and make.call_args.kwargs["domains"] == [3, 4]
    assert make.call_args.kwargs["prefill_rows"] == 256
    monkeypatch.setattr(sys, "argv", ["generate", "host", "device", "ckpt", "--prompt", "hi", "--streamed-kv"])
    generate.main()
    assert make.call_args.kwargs["streamed_kv"]

    monkeypatch.setattr(bench, "Decoder", make)
    tp_args = ["bench", "host", "device", "--tensor-parallel", "--pp", "512", "--tg", "0", "--runs", "1"]
    monkeypatch.setattr(sys, "argv", tp_args)
    decoder.prefill_rows, decoder.w8a8 = 512, True
    bench.main()
    assert make.call_args.kwargs["tensor_parallel"] and make.call_args.kwargs["w8a8"] is None
    decoder.prefill.assert_called_once()
    decoder.prefill_rows, decoder.w8a8 = None, False
    monkeypatch.setattr(sys, "argv", [*tp_args, "--no-w8a8"])
    bench.main()
    assert make.call_args.kwargs["tensor_parallel"] and make.call_args.kwargs["w8a8"] is False
    monkeypatch.setattr(sys, "argv", ["bench", "host", "device", "--streamed", "--pp", "0", "--tg", "128", "--runs", "1"])
    bench.main()
    assert make.call_args.kwargs["streamed"]
    decoder.run.assert_called_once_with([0], 0, 128, 1, 0.0)
    monkeypatch.setattr(sys, "argv", ["bench", "host", "device", "--streamed-kv", "--pp", "0", "--tg", "128", "--runs", "1"])
    bench.main()
    assert make.call_args.kwargs["streamed_kv"]

    corpus = tmp_path / "text"
    corpus.write_text("two windows")
    monkeypatch.setattr(windows, "tokenize", lambda *_: torch.arange(2048))
    decoder.score.return_value = [-1.0] * 1023
    monkeypatch.setattr(ppl, "Decoder", make)
    # The windows take the BOS of the host bundle's header: none for Qwen3.
    monkeypatch.setattr(sys, "argv", ["ppl", model, "device", "ckpt", "--text", str(corpus), "--processes", "2"])
    ppl.main()
    assert make.call_args.kwargs == {"prefill_rows": None, "processes": 2}
    assert [call.args[0] for call in decoder.score.call_args_list] == [list(range(1024)), list(range(1024, 2048))]
    monkeypatch.setattr(sys, "argv", ["ppl", model, "device", "ckpt", "--text", str(corpus), "--streamed-kv"])
    ppl.main()
    assert make.call_args.kwargs == {"prefill_rows": None, "streamed_kv": True}


def test_qwen3_prefill_summary(monkeypatch, capsys):
    import bench
    from engine.kernels.common.profile_prefill import PHASES, COUNTERS

    # Two batches, uneven stages, two workers. Phase maxima on different
    # workers must not count the same time twice. Waits can be nested.
    phases = torch.full((2, 3, 2, len(PHASES)), 1_000_000, dtype=torch.int64)
    phases[1, 2, :, :2] = torch.tensor([[3, 1], [1, 3]]) * 1_000_000
    counts = torch.zeros((*phases.shape, len(COUNTERS)), dtype=torch.int64)
    for key, cycles in (("epilogue", 800000), ("I/O wait", 400000)):
        counts[..., -1, COUNTERS.index(key)] = cycles
    counts[..., -2, COUNTERS.index("FP32 chunks")] = 10
    d = Mock(qwen3=True, moe=False, w8a8=True, prefill_workers=2, prefill_rows=512, profile_prefill=True)
    d.c.bos, d.c.vocab, d.c.attention_layers = None, 1409, range(3)
    d.stages = [Mock(layers=range(2)), Mock(layers=range(2, 3))]
    d.last_run_seconds.side_effect = [0.030, 0.032, 0.040]
    d.prefill_profile.return_value = (phases, counts)
    monkeypatch.setattr(bench, "Decoder", Mock(return_value=d))
    monkeypatch.setattr(sys, "argv", ["bench", "host", "device", "--pp", "513", "--tg", "0", "--runs", "3", "--profile-prefill"])
    bench.main()
    d.prefill_profile.assert_called_once_with(513, details=True)
    output = capsys.readouterr().out
    assert "| pp513 | 32.0 |" in output
    assert "pp513 last run 40.000 ms" in output
    assert "batch 1 rows 1 layers [2,3) 10.000" in output
    assert "all layers 50.000" in output
    assert "operator norm 7.000 14.00%" in output
    assert "down + residual 6.000 12.00%" in output
    assert "epilogue=4.800" in output and "I/O wait=2.400" in output
    assert "FP32 chunks=120" in output
    assert "phase_cycles" in output  # retain the raw worker rows


def _device_result(path, **options):
    d = Decoder(path, max_pos=256, max_tokens=32, prefill_rows=None, **options)
    try:
        prompt = [7, 1408, 11, 1053, 8]
        ids, logits = d.run(prompt, 0, 12, len(prompt))
        cache = [x for k, v, _ in d.kv_positions(12) for x in (k, v)]
        d.reset()
        d.prefill(prompt[:-1])
        rest, final = d.run(prompt[-1:], len(prompt) - 1, 8, 1)
        assert rest == ids[len(prompt) - 1 :] and torch.equal(final, logits)
        scores = d.score(prompt)
        sampled = d.generate(prompt, 8, 1.0, 37)
        d.CALL_STEPS = 3
        assert d.generate(prompt, 8, 1.0, 37) == sampled
        assert d.generate(prompt, 8) == ids[len(prompt) :]
        assert d.score(prompt) == scores
        chunk = next(d.stream(prompt, 4, chunk=4, reuse=True))
        followup = prompt + [chunk[0], 73, 81]
        assert [t for part in d.stream(followup, 3, reuse=True) for t in part] == d.generate(followup, 3)
        return ids, sampled, scores, [logits, *cache]
    finally:
        d.close()


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
def test_qwen3_placements_device(model):
    """Bitwise equality across resident processes and one streamed process."""
    ids, sampled, scores, tensors = _device_result(model, processes=1)
    for options in ({"processes": 2}, {"processes": 3}, {"streamed": True}, {"streamed_kv": True}):
        actual, sampled2, scores2, tensors2 = _device_result(model, **options)
        assert (actual, sampled2, scores2) == (ids, sampled, scores), options
        for a, b in zip(tensors, tensors2, strict=True):
            assert torch.equal(a, b), options


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_DOMAINS") != "3,4",
    reason="requires both SA8650 cDSPs",
)
def test_qwen3_domains_device(model):
    local = _device_result(model, domains=[3, 3])
    across = _device_result(model, domains=[3, 4])
    assert local[:3] == across[:3]
    for a, b in zip(local[-1], across[-1], strict=True):
        assert torch.equal(a, b)


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_DOMAINS") != "3,4",
    reason="requires both SA8650 cDSPs",
)
def test_qwen3_tensor_parallel_device(model):
    """Match one cDSP across forced, greedy and sampled steps, including KV."""
    single = _device_result(model, domains=[3])
    gang = _device_result(model, tensor_parallel=True)
    assert single[:3] == gang[:3]
    for a, b in zip(single[-1], gang[-1], strict=True):
        assert torch.equal(a, b)


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_DOMAINS") != "3,4",
    reason="requires both SA8650 cDSPs",
)
def test_qwen3_two_pairs_device(pair_model):
    """Two pairs match one, with sampled and streamed tokens and every KV entry."""
    results = []
    for processes in (2, 4):
        result = _device_result(pair_model, tensor_parallel=True, processes=processes)
        d = Decoder(pair_model, max_pos=1536, max_tokens=1536, tensor_parallel=True, processes=processes)
        try:
            assert d.w8a8 and d.session.domains == (3, 4) * (processes // 2)
            prompt = [(i * 37 + 11) % d.c.vocab for i in range(1030)]
            tokens = [t for part in d.stream(prompt, 12) for t in part]
            # The token stream and the host's chunks take different schedules.
            assert d.generate(prompt, 12) == tokens
            assert [t for part in d.stream(prompt, 12, stop_tokens=[tokens[4]]) for t in part] == tokens[: tokens.index(tokens[4]) + 1]
            d.reset()
            d.prefill(prompt)
            x = torch.frombuffer(bytearray(d.batch_x.read(6 * d.c.dim * 4)), dtype=torch.float32)
            cache = [t for k, v, _ in d.kv_positions(len(prompt)) for t in (k, v)]
        finally:
            d.close()
        results.append(([*result[:3], tokens], [*result[3], x, *cache]))
    (ids, tensors), (ids2, tensors2) = results
    assert ids == ids2
    for a, b in zip(tensors, tensors2, strict=True):
        assert torch.equal(a, b)


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("TL_HEXAGON_DOMAINS") != "3,4",
    reason="requires both SA8650 cDSPs",
)
@pytest.mark.parametrize("processes", [2, 4])
def test_qwen3_tensor_parallel_profile_device(model, processes):
    from engine.kernels.common import profile_decode as prof

    single = _device_result(model, domains=[3])
    d = Decoder(model, max_pos=256, max_tokens=32, tensor_parallel=True, processes=processes, profile_decode=True)
    try:
        d.CALL_STEPS = 3
        ids, logits = d.run([7, 1408, 11, 1053, 8], 0, 12, 5)
        assert ids == single[0] and torch.equal(logits, single[-1][0])
        data = d.decode_profile(12)
        assert (data[..., prof.TOTAL] >= data[..., 1:].sum(dim=-1)).all()
        assert (data[:, :, 0, :, prof.BARRIER].sum(dim=-1) > 0).all()
        assert not data[:, :, 1:, :, prof.BARRIER].any()
        assert (data[..., prof.GEMV].sum(dim=-1) > 0).all()
    finally:
        d.close()


@pytest.mark.parametrize(
    ("rows", "options"),
    [
        (512, {"processes": 1}),
        (512, {"domains": [3, 4]}),
        (512, {"processes": 3}),
        (1024, {"processes": 3}),
        (1024, {"streamed": True}),
        (512, {"streamed_kv": True}),
    ],
)
def test_qwen3_batch_pipeline(model, host_session, monkeypatch, rows, options):
    from engine.kernels.common.profile_prefill import PHASES, PROFILE_WORDS

    class BatchSession(HostSession):
        def pipeline(self, calls, steps):
            _, groups, _ = self._pipeline_plan(calls)
            for process, local in groups.items():
                runtime._stage_schedule(process, local, steps, self.streamed_budget)
            self.calls.append((calls[0][2][-1].first, steps))
            for s in range(steps):
                for i, (kernel, _, args) in enumerate(calls):
                    x, _, _, _, times, tokens, pos0, n, step = args[-9:]
                    assert [b.nbytes for b in args[:-3]] == [p.nbytes for p in kernel.plans[:-3]]
                    start = (step.first + s) * rows
                    count = min(rows, n - start)
                    length = int(kernel.params[0].shape[0])
                    assert x.id == calls[0][2][-9].id
                    if i == 0:
                        values = torch.frombuffer(bytearray(tokens.read(count * 4, start * 4)), dtype=torch.int32)
                        values += torch.arange(pos0 + start, pos0 + start + count)
                    else:
                        values = torch.frombuffer(bytearray(x.read(count * 4)), dtype=torch.int32)
                    x.write(values + length)
                    ticks = torch.arange(length * 4 * PROFILE_WORDS, dtype=torch.int64)
                    times.write(ticks, (step.first + s) * ticks.nbytes)

    monkeypatch.setattr(runtime, "Session", BatchSession)
    d = Decoder(model, max_pos=1536, max_tokens=1536, prefill_rows=rows, prefill_workers=4, profile_prefill=True, **options)
    try:
        assert d.w8a8 and d.prefill_rows == rows
        assert all(st.prefill[16:18] == st.kv for st in d.stages)
        for n in (1, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025):
            ids = (torch.arange(n) * 11 + 1) % d.c.vocab
            pos = 1536 - n
            d.CALL_STEPS = 1
            d.session.calls.clear()
            d.prefill(ids.tolist(), pos)
            count = -(-n // rows)
            assert d.session.calls == [(i, 1) for i in range(count)]
            assert d.last_run_seconds() == count * 0.25
            phases = d.prefill_profile(n)
            assert phases.shape == (count, 3, 4, len(PHASES)) and torch.all(phases == 1)
            last = (count - 1) * rows
            got = torch.frombuffer(bytearray(d.batch_x.read(4 * (n - last))), dtype=torch.int32)
            assert torch.equal(got, ids[last:] + torch.arange(pos + last, 1536) + 3)
            if count > 1 and d.session.processes == 3:
                d.CALL_STEPS = Decoder.CALL_STEPS
                d.session.calls.clear()
                d.batch_x.write(bytes(d.batch_x.nbytes))
                d.prefill(ids.tolist(), pos)
                assert d.session.calls == [(0, count)]
                assert d.batch_x.read(got.nbytes) == got.numpy().tobytes()
        for ids, pos in (([], 0), ([0], -1), ([0], 1536), ([d.c.vocab], 0)):
            with pytest.raises(ValueError):
                d.prefill(ids, pos)
    finally:
        d.close()
