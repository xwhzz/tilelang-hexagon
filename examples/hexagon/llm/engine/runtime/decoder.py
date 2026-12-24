"""Load a bundle and run its prefill and decode kernels in a Session."""

import math
from collections.abc import Iterable

import torch

from ..kernels.common import profile_decode as prof, kv
from ..kernels.common.control import MAX_STOPS
from ..kernels.common.profile_prefill import COUNTERS, MOE_COUNTERS, MOE_PHASES, PHASES, PROFILE_WORDS, moe_profile_words
from ..kernels.qwen3.decode_q4 import gang_workers
from ..model.config import Config
from ..weights import bundle
from . import lfm_q4, stages
from .placement import normalize_placement


class Decoder:
    """A model on the device, in one session: its decode and prefill kernels,
    with the bundle, the KV cache and the conv state kept across calls.
    A tied 4-bit bundle runs LFM2. Untied Qwen3 and LFM2-MoE Q4 bundles run
    one prompt batch or one decode token per pipeline step. The fp16
    kernels run LFM2 and LFM3.

    The bundle is read from `device_path` on the phone when given (push it there
    once), and the host needs only its header at `bundle_path`; else it is
    written from the host. `prefill_rows` is the prefill's chunk ("auto": 512
    or 1024 rows for W8A8 depending on request length and target VTCM
    capacity, 128 for the 4-bit prefill, 256 for fp16; None: prompts run
    through the decode, a token a step). Generation uses as many calls as needed to
    fit each call in the `max_tokens` scratch slots and the full request in
    the `max_pos` context positions.

    FP16, Qwen3 and LFM2-MoE run on `processes` DSP processes ("auto": the
    fewest that fit at max_pos). Each step goes through the stages in strict
    order. Qwen3 and LFM2-MoE can assign one FastRPC domain per process via
    `domains`, or map only the current and next stages' weights on one
    process via `streamed=True`. Qwen3's KV follows the weights if it cannot
    stay resident or `streamed_kv=True` forces both to stream; LFM2-MoE's
    stays resident. Embedding and head stay resident. With `overlap=True`,
    two resident Qwen3 stages on domains 3 and 4 pipeline successive W8A8
    batches and decode in strict turns. With `tensor_parallel=True` the two
    cDSPs run every Qwen3 or LFM2-MoE layer together. One process on each
    cDSP holds half of all layers. If they do not fit, or with
    `processes=4`, two such pairs each hold a contiguous layer range and run
    in strict turns. LFM2-MoE prompts then run through forced decode.

    LFM2-MoE prefills with its W8A8 kernel (prefill_moe_w8a8.py), on as
    many workers as the DSP runs (six on v79, four on v73), in 512-row
    batches, or in 1024-row batches for prompts of 1024 rows or more where
    the target's VTCM holds them ("auto"). Prompts of one or two tokens, and
    all of them with `prefill_rows=None` or `w8a8=False`, run through forced
    decode.

    For LFM2 Q4, `stream_q4=True` selects the token-emitting decode kernel
    for this session. The default plain kernel uses direct calls. Other
    models always support token events through their staged pipeline.

    An LFM2 bundle of group-64 Q4 projections prefills with the token-batch
    W8A8 kernel (prefill_w8a8.py) unless `w8a8` is False (select_w8a8); True
    requires it. Its `prefill_workers` default to the DSP's worker capacity
    (prefill_worker_count). Qwen3 defaults to 512 rows and six v79 or
    four v73 workers. Its 1024-row schedule uses four workers on either.
    Tensor-parallel Qwen3 uses four workers per cDSP. For any Qwen3
    placement, set w8a8=False or prefill_rows=None for decode only.
    Set profile_prefill to record phase cycles."""

    w8a8 = False
    qwen3 = False
    moe = False
    _q4_stream_buffers = None
    _streaming = False

    def __init__(
        self,
        bundle_path: str,
        device_path: str | None = None,
        max_pos: int = 4096,
        max_tokens: int = 4096,
        prefill_rows: int | str | None = "auto",
        processes: int | str = "auto",
        *,
        stream_q4: bool = False,
        streamed: bool = False,
        streamed_kv: bool = False,
        domains: list[int] | None = None,
        overlap: bool = False,
        tensor_parallel: bool = False,
        profile_decode: bool = False,
        w8a8: bool | None = None,
        prefill_workers: int | None = None,
        profile_prefill: bool = False,
    ):
        if type(stream_q4) is not bool:
            raise ValueError("stream_q4 must be a bool")
        header = bundle.read_header(bundle_path)
        c = Config.from_dict(header["config"])
        self.c, self.header, self.max_pos, self.max_tokens = c, header, max_pos, max_tokens
        placement = normalize_placement(
            c,
            header,
            max_pos,
            max_tokens,
            processes,
            domains=domains,
            streamed=streamed,
            streamed_kv=streamed_kv,
            overlap=overlap,
            tensor_parallel=tensor_parallel,
            prefill_rows=prefill_rows,
            prefill_workers=prefill_workers,
            w8a8=w8a8,
            profile_prefill=profile_prefill,
            profile_decode=profile_decode,
        )
        self.fp16 = not header["quant"]
        self.qwen3 = c.model_type == "qwen3"
        self.moe = c.is_moe
        args = c, header, bundle_path, device_path, max_pos, max_tokens
        if self.qwen3:
            self.session, self.stages, bufs = stages.open_qwen3(*args, placement)
            if placement.w8a8:
                self.prefill_first = len({st.kernel for st in self.stages})
                # Keep batch_x a view of the last batch for diagnostics.
                root = bufs["batch_x"]
                size = placement.rows * c.dim * 4
                self._batch_slots = [root.at(i, size) for i in range(0, root.nbytes, size)] if placement.overlap else [root]
                self.batch_x = self._batch_slots[0]
                key = "prefill_times" if placement.tensor_parallel else "times"
                self.phase_times = [bufs[st.index, key] for st in self.stages]
            if placement.profile_decode:
                self.decode_times = [bufs[st.index, "times"] for st in self.stages]
        elif self.moe:
            self.session, self.stages, bufs, placement = stages.open_lfm2_moe(*args, placement)
            if placement.rows:
                self.prefill_first = len({st.kernel for st in self.stages})
                # The residual of the last batch, for diagnostics.
                self.batch_x = bufs["batch_x"]
                if placement.profile_prefill:
                    self.phase_times = [bufs[st.index, "times"] for st in self.stages]
        elif self.fp16:
            self.session, self.stages, self.row_major_embedding, bufs = stages.open_fp16(*args, placement.rows, placement.processes)
            self.embedding = bufs["embed" if self.row_major_embedding else "head"]
        else:
            self.session, placement, bufs = lfm_q4.open_q4(*args, placement, stream=stream_q4)
            if stream_q4:
                self._q4_stream_buffers = bufs
            self._decode_args, self._prefill_args = bufs["decode"], bufs["prefill"]
            self.kv_k, self.kv_v, self.conv_state = bufs["kv_k"], bufs["kv_v"], bufs["conv_state"]
            if placement.w8a8:
                self.batch_x, self.phase_times = bufs["batch_x"], bufs["phase_times"]
                self.profile_shape = bufs["profile_shape"]

        self.tokens, self.logits, self.scores, self.sampling = (bufs[k] for k in ("tokens", "logits", "scores", "sampling"))
        if self.staged:
            self.stops = bufs["stops"]
        self.tensor_parallel, self.profile_decode = placement.tensor_parallel, placement.profile_decode
        self.w8a8, self.prefill_workers, self.profile_prefill = placement.w8a8, placement.workers, placement.profile_prefill
        self.adaptive_prefill, self.prefill_rows = placement.adaptive, placement.rows
        self._chat_backup = None
        self.reset()

    CALL_STEPS = stages.CALL_STEPS

    @property
    def staged(self) -> bool:
        """Whether the decode runs one token a pipeline step through stages,
        with a control stage for token events."""
        return self.fp16 or self.qwen3 or self.moe

    def _check_idle(self):
        if self._streaming:
            raise RuntimeError("finish or close the token stream before using the Decoder again")

    def _pipeline(self, first: int, args: list, steps: int) -> None:
        self.seconds = stages.run_pipeline(self.session, self.stages, first, args, steps, self.CALL_STEPS)

    def _staged_decode_steps(self, pos0: int, n: int, n_forced: int) -> None:
        self._pipeline(0, [[*st.decode, pos0, n_forced] for st in self.stages], n)

    def last_run_seconds(self) -> float:
        """How long the last run or prefill took on the DSP: its FastRPC
        calls, each timed by the agent on the device, without the host's
        round trips."""
        return self.seconds

    def kv_positions(self, n: int) -> list:
        """For tests: each attention layer's keys and values, in order, at the
        positions of [0, n) its cache holds (kv.kv_positions)."""

        self._check_idle()
        if self.tensor_parallel and not self.moe:
            # Both layouts put the KV head outside all layer and tile axes.
            out = []
            for pair in stages.gangs(self.stages):
                k, v = (b"".join(st.kv[j].read() for st in pair) for j in range(2))
                out += kv.kv_positions(self.c, self.max_pos, k, v, n, pair[0].layers)
            return out
        out = []
        for members in stages.gangs(self.stages) if self.tensor_parallel else [[st] for st in self.stages]:
            st = members[0]
            if any(self.c.is_attention(i) for i in st.layers):
                if self.moe:
                    # LFM2's fp32 caches [layer, KV head, position, head dim].
                    # Each rank of a pair holds half the KV heads.
                    shape = (-1, self.c.kv_heads // len(members), self.max_pos, self.c.head_dim)
                    k, v = (
                        torch.cat([torch.frombuffer(bytearray(m.kv[j].read()), dtype=torch.float32).view(shape) for m in members], dim=1)
                        for j in range(2)
                    )
                    out += [(k[a, :, :n], v[a, :, :n], torch.arange(n)) for a in range(len(k))]
                    continue
                k, v = (buf.read() for buf in st.kv)
                out += kv.kv_positions(self.c, self.max_pos, k, v, n, st.layers)
        return out

    def conv_states(self) -> torch.Tensor:
        """For tests: the conv layers' states [layers, taps - 1, dim], in order."""

        self._check_idle()
        if self.qwen3:
            return torch.empty((0, self.c.conv_taps - 1, self.c.dim))
        parts = []
        for st in self._conv_stages():
            count = stages.stack_range(self.c, "conv", st.layers)[1]
            state = torch.frombuffer(bytearray(st.conv_state.read()), dtype=torch.float32)
            # Each rank of a pair keeps its half of the channels.
            channels = self.c.dim // (2 if self.tensor_parallel else 1)
            parts.append(state.view(-1, self.c.conv_taps - 1, channels)[:count])
        if self.tensor_parallel:
            parts = [torch.cat(pair, dim=-1) for pair in stages.gangs(parts)]
        return torch.cat(parts)

    def _conv_stages(self):
        # An LFM2-MoE stage without conv layers has a placeholder.
        return [st for st in self.stages if not self.moe or stages.stack_range(self.c, "conv", st.layers)[1]]

    def _conv_buffers(self):
        if self.qwen3:
            return []
        return [st.conv_state for st in self._conv_stages()] if self.fp16 or self.moe else [self.conv_state]

    def _copy_chat_conv(self, *, restore: bool) -> None:
        from tilelang.hexagon.runtime.session import Copy

        states = self._conv_buffers()
        if not states:
            return
        if self._chat_backup is None:
            # The agent copies all stages' convolution states in one request.
            # Only the backup needs an extra mapping, on one process.
            self._chat_backup = self.session.buffer(sum(st.nbytes for st in states), processes=[0])
        operations, offset = [], 0
        for st in states:
            if restore:
                operations.append(Copy(self._chat_backup, st, st.nbytes, src_offset=offset))
            else:
                operations.append(Copy(st, self._chat_backup, st.nbytes, dst_offset=offset))
            offset += st.nbytes
        self.session.run_sequence(operations)

    def _chat_position(self, prompt: list) -> int:
        """The number of prompt inputs the retained KV and convolution state represent."""
        seen = self._chat_tokens
        self._chat_tokens = None
        if seen is not None:
            if len(seen) < len(prompt) and prompt[: len(seen)] == seen:
                return len(seen)
            # Re-rendering can change the reply, or a legacy chunk may have
            # run past EOS. Restore only if the prompt's window is intact.
            pos = self._chat_saved_pos
            if 0 < pos < len(prompt) and prompt[:pos] == seen[:pos]:
                if self.fp16 and self.c.window:
                    retained = len(seen) - pos <= kv.ring(self.c) - self.c.window
                else:
                    retained = True
                if retained:
                    self._copy_chat_conv(restore=True)
                    return pos
        self.reset()
        return 0

    def reset(self) -> None:
        """Forget the context: the conv state starts from zeros."""
        self._check_idle()
        self._chat_tokens = None
        for state in self._conv_buffers():
            state.write(bytes(state.nbytes))

    def _write_tokens(self, tokens, n_forced):
        ids = list(tokens[:n_forced])
        if len(ids) != n_forced or any(not 0 <= token < self.c.vocab for token in ids):
            raise ValueError("missing or invalid forced token ID")
        self._chat_tokens = None
        self.tokens.write(torch.tensor(ids, dtype=torch.int32))

    def _prepare_decode(self, tokens, pos0, n, n_forced, temperature, seed):
        self._check_idle()
        if pos0 < 0 or pos0 + n > self.max_pos or not 1 <= n_forced <= n + 1 <= self.max_tokens:
            raise ValueError("decode exceeds the context or token capacity")
        assert 0 <= seed < 1 << 24
        self._write_tokens(tokens, n_forced)
        self.sampling.write(torch.tensor([1 / temperature if temperature > 0 else 0, seed], dtype=torch.float32))

    def _decode(self, tokens: list, pos0: int, n: int, n_forced: int, temperature: float = 0.0, seed: int = 0) -> None:
        self._prepare_decode(tokens, pos0, n, n_forced, temperature, seed)
        if self.staged:
            self._staged_decode_steps(pos0, n, n_forced)
            return
        if self._q4_stream_buffers is not None:
            # Forced windows, score, run and fixed-length generation use
            # this session's only decode kernel, with all stops disabled.
            self._run_q4_stream(pos0, n, n_forced)
        else:
            self.session.kernels[0](*self._decode_args, pos0, n, n_forced)
        self.seconds = self.session.last_run_seconds()

    def _read_tokens(self, first: int, count: int) -> list:
        raw = self.tokens.read(count * 4, offset=first * 4)
        return torch.frombuffer(bytearray(raw), dtype=torch.int32).tolist()

    def run(self, tokens: list, pos0: int, n: int, n_forced: int, temperature: float = 0.0, seed: int = 0) -> tuple:
        """Steps pos0 .. pos0 + n - 1 from tokens[0 .. n_forced): the tokens of all
        n + 1 positions, and the last step's logits. Past the forced tokens,
        each step's token is the argmax of its logits, or at a temperature
        a sample of their softmax, which `seed` (below 2^24) makes
        reproducible."""
        self._decode(tokens, pos0, n, n_forced, temperature, seed)
        out = self._read_tokens(0, n + 1)
        logits = torch.frombuffer(bytearray(self.logits.read()), dtype=torch.float32)
        return out, logits

    def prefill(self, tokens: list, pos0: int = 0) -> None:
        """Positions pos0 .. pos0 + len(tokens) - 1 from `tokens`: their KV cache
        entries and the conv state they leave, in chunks of prefill_rows."""
        self._check_idle()
        n, R = len(tokens), self.prefill_rows
        if self.qwen3 or self.moe:
            # A forced prompt needs no extra output slot. The last prediction
            # is discarded, or suppressed by the kernel at capacity.
            if pos0 < 0 or pos0 + n > self.max_pos or not 1 <= n <= self.max_tokens:
                raise ValueError("prompt exceeds the context or token capacity")
            self._write_tokens(tokens, n)
            # LFM2-MoE's kernel converts every expert's weights a batch:
            # forced decode reads only the selected ones.
            if R and (self.qwen3 or n > 2):
                if self.adaptive_prefill:
                    # The kernel's batch for n rows.
                    R = 512 if n < 1024 else 1024
                batches = -(-n // R)
                self._pipeline(self.prefill_first, [[*st.prefill, pos0, n] for st in self.stages], batches)
                if self.qwen3:
                    self.batch_x = self._batch_slots[(batches - 1) % len(self._batch_slots)]
            else:
                self.sampling.write(bytes(8))
                self._staged_decode_steps(pos0, n, n)
            return
        assert R and pos0 >= 0 and 1 <= n <= self.max_tokens and pos0 + n <= self.max_pos
        chunks = -(-n // R)
        fits = pos0 + chunks * R <= self.max_pos
        assert self.fp16 or self.w8a8 or fits
        self._chat_tokens = None
        ids = torch.tensor(list(tokens), dtype=torch.int32)
        if self.fp16:
            # A prefill step accesses R physical KV rows, even for a short last
            # chunk. Finish a chunk that would cross the cache end one token at
            # a time, using the resident decode stages and their exact KV stores.
            batched = n if fits else (chunks - 1) * R
            if batched:
                self.tokens.write(ids[:batched])
                self._pipeline(len(self.stages), [[*st.prefill, pos0, batched] for st in self.stages], -(-batched // R))
            if batched < n:
                seconds = self.seconds if batched else 0.0
                # Match the prefill embedding's token clamp. Forced decode also
                # uses the next token as an index when computing its score.
                self.tokens.write(ids[batched:].clamp_(0, self.c.vocab - 1))
                self._staged_decode_steps(pos0 + batched, n - batched, n - batched)
                self.seconds += seconds
        else:
            self.tokens.write(ids)
            self.session.kernels[1](*self._prefill_args, pos0, n)
            self.seconds = self.session.last_run_seconds()

    def decode_profile(self, n):
        """Last n-step tensor-parallel run in pcycles [rank, token, worker, phase, field].
        Pairs run in turn, so their cycles add up on each rank."""

        self._check_idle()
        if not self.profile_decode:
            raise ValueError("decode profiling was disabled")
        if not 0 < n <= self.max_tokens:
            raise ValueError("invalid decode profile length")
        shape = prof.shape(n, gang_workers(self.c))
        size = 8 * math.prod(shape)
        ticks = [torch.frombuffer(bytearray(buf.read(size)), dtype=torch.int64).view(shape) for buf in self.decode_times]
        return sum(torch.stack(pair) for pair in stages.gangs(ticks))

    def prefill_profile(self, n, *, details=False):
        """Phase intervals and optionally their subcounters, by batch, layer and worker.
        LFM2-MoE's phases are profile_prefill.MOE_PHASES, its counters MOE_COUNTERS."""

        words = self._prefill_words(n)
        if self.moe:
            P, C = len(MOE_PHASES), len(MOE_COUNTERS)
            if details:
                return words[..., :P], words[..., P : P * (1 + C)].reshape(*words.shape[:-1], P, C)
            return words[..., :P]
        phases = words[..., : len(PHASES) + 1].diff(dim=-1)
        if details:
            totals = words[..., len(PHASES) + 1 :].reshape(*words.shape[:-1], len(PHASES), len(COUNTERS))
            return phases, totals
        return phases

    def prefill_expert_profile(self, n):
        """LFM2-MoE: each expert's rows and its cycles from its gather to its
        last barrier, by batch, layer (0 for dense layers), worker and expert."""
        if not self.moe:
            raise ValueError("only LFM2-MoE's prefill profiles its experts")
        words = self._prefill_words(n)
        E = self.c.moe.experts
        first = len(MOE_PHASES) * (1 + len(MOE_COUNTERS))
        return words[..., first : first + E], words[..., first + E : first + 2 * E]

    def _prefill_words(self, n):
        """The last prefill of n rows' profile words, by batch, layer and worker."""

        self._check_idle()
        if not self.profile_prefill:
            raise ValueError("phase profiling was disabled")
        rows = 512 if self.adaptive_prefill and n < 1024 else self.prefill_rows
        count = -(-n // rows)

        def read(buf, tail):
            shape = (count, *tail)
            ticks = torch.frombuffer(bytearray(buf.read(8 * math.prod(shape))), dtype=torch.int64)
            return ticks.view(shape)

        if self.moe:
            tail = (self.prefill_workers, moe_profile_words(self.c.moe.experts))
            return torch.cat([read(buf, (len(st.layers), *tail)) for buf, st in zip(self.phase_times, self.stages, strict=True)], dim=1)
        if self.qwen3:
            parts = [
                read(buf, (len(st.layers), self.prefill_workers, PROFILE_WORDS))
                for buf, st in zip(self.phase_times, self.stages, strict=True)
            ]
            if self.tensor_parallel:
                parts = [torch.cat(pair, dim=2) for pair in stages.gangs(parts)]
            words = torch.cat(parts, dim=1)
        else:
            words = read(self.phase_times, self.profile_shape[1:])
        return words

    def score(self, tokens: list) -> list:
        """From an empty context, log p(tokens[i + 1] | tokens[: i + 1]) for
        each i: the decode, every token forced."""
        self.reset()
        n = len(tokens) - 1
        self._decode(tokens, 0, n, n + 1)
        return torch.frombuffer(bytearray(self.scores.read(n * 4)), dtype=torch.float32).tolist()

    def _run_q4_stream(self, pos0, steps, n_forced, stops=(), on_token=None):
        from tilelang.hexagon.runtime.session import PipelineResult

        ids, consumed, result = lfm_q4.run_stream(
            self.session, self._q4_stream_buffers, pos0, steps, n_forced, stops=stops, on_token=on_token
        )
        # EOS breaks the inner token loop. The pipeline always completes
        # its single step, including when all inputs were forced.
        if result != PipelineResult(1, False) or (not stops and consumed != steps):
            raise RuntimeError(f"inconsistent decode result {result} for {consumed} of {steps} inputs")
        return ids, consumed

    def _run_staged_stream(self, pos0, steps, n_forced, stops, on_token):
        from tilelang.hexagon.runtime.session import PipelineResult

        n_new = steps - n_forced + 1
        self.stops.write(torch.tensor(list(stops) + [-1] * (MAX_STOPS - len(stops)), dtype=torch.int32))
        args = [[*st.decode, pos0, n_forced] for st in self.stages]
        calls = stages.members(self.session, self.stages, 0, args, 0)
        control = self.stages[0].control
        if control is not None:  # the gangs, then one member on the last one's rank zero
            calls = stages.gangs(calls)
        process = self.stops.processes[0]
        stage = len(calls)
        calls.append((self.session.kernels[-1], process, [self.tokens, self.stops, self.session.STEP, n_forced, n_new]))

        ids = []

        def emit(event):
            expected = n_forced - 1 + len(ids)
            if event[:4] != (process, expected, stage, 0):
                raise RuntimeError(f"unexpected decode event {event}")
            ids.append(event.value)
            return on_token(event.value)

        result = self.session.pipeline(calls, steps, control=control, dynamic=True, on_event=emit)
        if result != PipelineResult(n_forced - 1 + len(ids), stopped=True):
            raise RuntimeError(f"inconsistent decode result {result} for {len(ids)} predictions")
        return ids, result.steps

    def _stream_decode(self, forced, pos0, n_new, temperature, seed, stops):
        """One token-buffer window. Only the worker uses the Session during dispatch."""
        n_forced = len(forced)
        steps = n_forced - 1 + n_new
        self._prepare_decode(forced, pos0, steps, n_forced, temperature, seed)
        run = self._run_q4_stream if self._q4_stream_buffers is not None else self._run_staged_stream
        count, stopped = 0, False
        self._streaming = True
        try:
            with stages.stream_pipeline(lambda receive: run(pos0, steps, n_forced, stops, receive)) as events:
                while isinstance(item := events.get(), int):
                    if not 0 <= item < self.c.vocab:
                        raise RuntimeError(f"unexpected decode token {item}")
                    if count >= n_new or stopped:
                        raise RuntimeError("decode continued past the stopping token")
                    count += 1
                    stopped = item in stops
                    yield [item]
            if isinstance(item, BaseException):
                raise item
            ids, consumed = item
            if len(ids) != count or consumed != n_forced - 1 + count or (count < n_new and not stopped):
                raise RuntimeError(f"inconsistent decode result for {count} predictions and {consumed} inputs")
            self.seconds = self.session.last_run_seconds()
            return ids, consumed
        finally:
            self._streaming = False

    def stream(
        self,
        prompt: list,
        n_new: int,
        temperature: float = 0.0,
        seed: int = 0,
        chunk: int | None = None,
        timings: list | None = None,
        *,
        reuse: bool = False,
        stop_tokens: Iterable[int] | None = None,
    ):
        """Yield up to `n_new` tokens, including the first matching stop ID.
        Qwen3, LFM2-MoE, LFM fp16 and LFM2 Q4 with `stream_q4=True` yield
        singleton lists. An explicit `chunk` selects host chunks (also the default
        for plain LFM2 Q4, 16). Exhaust or close the generator before
        reusing the Decoder. Prefill leaves the last
        prompt token for the first decode step. `timings`, if given,
        gets (kernel, tokens, seconds on the DSP) for each call. With `reuse`,
        a matching prefix from the previous streamed turn is already on the
        device. By default every prompt starts from an empty context."""

        def timed(kernel: str, tokens: int) -> None:
            if timings is not None:
                timings.append((kernel, tokens, self.last_run_seconds()))

        if n_new < 0:
            raise ValueError("the number of new tokens must be nonnegative")
        if n_new == 0:
            return
        if len(prompt) == 0 or (chunk is not None and (type(chunk) is not int or chunk < 1)) or self.max_tokens < 2:
            raise ValueError("generation needs a prompt, a positive chunk, and token storage for an input and an output")
        if len(prompt) - 1 + n_new > self.max_pos:
            raise ValueError("the prompt and requested decode steps exceed the context")
        self._check_idle()
        stops = () if stop_tokens is None else tuple(stop_tokens)
        if len(stops) > MAX_STOPS or any(type(t) is not int or not 0 <= t < self.c.vocab for t in stops):
            raise ValueError(f"expected at most {MAX_STOPS} valid stop token IDs")
        if chunk is None and not self.staged and self._q4_stream_buffers is None:
            chunk = 16

        if reuse:
            pos = self._chat_position(prompt)
        else:
            self.reset()
            pos = 0
        end = len(prompt) - 1
        rows, capacity = self.prefill_rows, self.max_tokens
        while rows and pos < end:
            remaining = end - pos
            # Use whole prefill tiles between calls when the token buffer fits
            # them. A single call keeps its original chunk boundaries.
            n = remaining if remaining <= capacity else (capacity // rows * rows or capacity)
            if not (self.fp16 or self.w8a8) and pos + -(-n // rows) * rows > self.max_pos:
                # The quantized prefill stores full physical rows. Finish the
                # physical tail with the same forced decode path as below.
                n = (self.max_pos - pos) // rows * rows
                if not n:
                    break
            self.prefill(prompt[pos : pos + n], pos)
            timed("prefill", n)
            pos += n

        while len(prompt) - pos >= capacity:
            # The overlapping token is a forced output of this call and the
            # first input of the next. Every position advances KV exactly once.
            n = capacity - 1
            self._decode(prompt[pos : pos + capacity], pos, n, capacity, temperature, seed)
            timed("decode", n)
            pos += n

        if reuse:
            if pos < end:
                # Finish the forced suffix so the checkpoint is immediately
                # before the prompt's last token, even with no prefill kernel.
                self._decode(prompt[pos:], pos, end - pos, end - pos + 1, temperature, seed)
                timed("decode", end - pos)
            pos = end
            if pos:
                self._copy_chat_conv(restore=False)
            self._chat_saved_pos = pos
            self._chat_tokens = consumed = prompt[:pos]

        forced, done = prompt[pos:], 0
        while done < n_new:
            if reuse and self._chat_tokens is not consumed:
                raise RuntimeError("Decoder state changed between streamed chunks")
            k = min(n_new - done, capacity - len(forced))
            if chunk is None:
                # _write_tokens invalidates the prefix. Only a complete,
                # verified reply can make it reusable again after a yield.
                new, steps = yield from self._stream_decode(forced, pos, k, temperature, seed, stops)
            else:
                k = min(k, chunk)
                steps = len(forced) - 1 + k
                self._decode(forced, pos, steps, len(forced), temperature, seed)
                new = self._read_tokens(len(forced), k)
            if reuse:
                # Even on EOS, the final prediction has not advanced state.
                consumed.extend(forced)
                consumed.extend(new[:-1])
                self._chat_tokens = consumed
            timed("decode", steps)
            forced, pos, done = new[-1:], pos + steps, done + len(new)
            if chunk is not None:
                for i, token in enumerate(new):
                    if token in stops:
                        yield new[: i + 1]
                        return
                yield new
            elif new[-1] in stops:
                return

    def generate(self, prompt: list, n_new: int, temperature: float = 0.0, seed: int = 0) -> list:
        """The `n_new` tokens after `prompt`, from an empty context: greedy, or
        sampled at a temperature (``stream``)."""
        return [t for part in self.stream(prompt, n_new, temperature, seed, chunk=n_new) for t in part]

    def close(self) -> None:
        self._check_idle()
        self.session.close()
