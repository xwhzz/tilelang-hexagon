"""Load a bundle and run its prefill and decode kernels in a Session."""

import math

import torch

from .. import kernels as dispatch
from ..kernels import make_decode
from ..kernels.common import profile_decode as prof, kv
from ..kernels.common.profile_prefill import COUNTERS, PHASES, PROFILE_WORDS, profile_batches
from ..kernels.common.q4 import NW
from ..kernels.lfm.decode_q4 import rope_tables
from ..kernels.lfm.prefill_q4 import make_prefill
from ..kernels.qwen3.decode_q4 import gang_workers
from ..model.config import Config
from ..weights import bundle
from . import stages
from .placement import normalize_placement, prefill_worker_count

# The kernels' parameters from the bundle, in order.
PREFILL_ARGS = (
    "conv.in_proj", "conv.in_proj.scale", "attn.qkv", "attn.qkv.scale", "out_proj", "out_proj.scale",
    "ffn.w13", "ffn.w13.scale", "ffn.w2", "ffn.w2.scale", "embed", "embed.scale",
    "op_norm", "ffn_norm", "q_norm", "k_norm", "conv",
)  # fmt: skip
BUNDLE_ARGS = (
    "conv.in_proj", "conv.in_proj.scale", "attn.qkv", "attn.qkv.scale", "out_proj", "out_proj.scale",
    "ffn.w13", "ffn.w13.scale", "ffn.w2", "ffn.w2.scale", "head", "head.scale", "embed", "embed.scale",
    "op_norm", "ffn_norm", "q_norm", "k_norm", "conv", "final_norm",
)  # fmt: skip


class Decoder:
    """A model on the device, in one session: its decode and prefill kernels,
    with the bundle, the KV cache and the conv state kept across calls.
    A tied 4-bit bundle runs LFM2. An untied Qwen3 Q4 bundle runs one
    prompt batch or one decode token per pipeline step. The fp16 kernels run
    LFM2 and LFM3.

    The bundle is read from `device_path` on the phone when given (push it there
    once), and the host needs only its header at `bundle_path`; else it is
    written from the host. `prefill_rows` is the prefill's chunk ("auto": 512
    or 1024 rows for W8A8 depending on request length and target VTCM
    capacity, 128 for the 4-bit prefill, 256 for fp16; None: prompts run
    through the decode, a token a step). Generation uses as many calls as needed to
    fit each call in the `max_tokens` scratch slots and the full request in
    the `max_pos` context positions.

    FP16 and Qwen3 run on `processes` DSP processes ("auto": the fewest
    that fit at max_pos). Each step goes through the stages in strict
    order. Qwen3 can assign one FastRPC domain per process via `domains`,
    or map only the current and next stages' weights on one process via
    `streamed=True`. KV follows the weights if it cannot stay resident or
    `streamed_kv=True` forces both to stream. Embedding and head stay
    resident. With `overlap=True`, two resident stages on domains 3 and 4
    pipeline successive W8A8 batches and decode in strict turns. With
    `tensor_parallel=True` the two cDSPs run every layer
    together on domains 3 and 4.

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

    def __init__(
        self,
        bundle_path: str,
        device_path: str | None = None,
        max_pos: int = 4096,
        max_tokens: int = 4096,
        prefill_rows: int | str | None = "auto",
        processes: int | str = "auto",
        *,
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
        self.fp16 = fp16 = not header["quant"]
        self.qwen3 = c.model_type == "qwen3"
        self.tensor_parallel, self.profile_decode = tensor_parallel, profile_decode
        self.w8a8 = w8a8 = placement.w8a8
        self.prefill_workers, self.profile_prefill = placement.workers, profile_prefill
        self.adaptive_prefill, self.prefill_rows = placement.adaptive, placement.rows
        if self.qwen3:
            self.session, self.stages, bufs = stages.open_qwen3(c, header, bundle_path, device_path, max_pos, max_tokens, placement)
            if w8a8:
                self.prefill_first = len({st.kernel for st in self.stages})
                # Keep batch_x a view of the last batch for diagnostics.
                root = bufs["batch_x"]
                size = self.prefill_rows * c.dim * 4
                self._batch_slots = [root.at(i, size) for i in range(0, root.nbytes, size)] if overlap else [root]
                self.batch_x = self._batch_slots[0]
                self.phase_times = [bufs[st.index, "prefill_times" if tensor_parallel else "times"] for st in self.stages]
            if profile_decode:
                self.decode_times = [bufs[st.index, "times"] for st in self.stages]
            self.tokens, self.logits, self.scores, self.sampling = (bufs[k] for k in ("tokens", "logits", "scores", "sampling"))
        elif fp16:
            self._open_fp16(bundle_path, device_path, placement.processes)
        else:
            self._open_4bit(bundle_path, device_path)
        self._chat_backup = None
        self.reset()

    def _open_4bit(self, bundle_path: str, device_path: str | None) -> None:
        """The 4-bit bundle's session, on one DSP process: LFM2's decode and
        prefill kernels, and their buffers."""
        from tilelang.backend.target import determine_target
        from tilelang.hexagon.runtime.session import Session

        target = determine_target("hexagon", return_object=True)

        c, header, max_pos, max_tokens = self.c, self.header, self.max_pos, self.max_tokens
        shapes = {k: tuple(v["shape"]) for k, v in header["tensors"].items()}
        if self.w8a8:
            from tilelang.hexagon.runtime.session import device_worker_capacity

            # The grid's size is the kernel's: ask the DSP before compiling it.
            self.prefill_workers = prefill_worker_count(self.prefill_workers, device_worker_capacity(target))
        kernels = [(make_decode(c, shapes, max_pos, max_tokens), [])]
        if self.w8a8:
            from tvm.error import InternalError

            adaptive = self.adaptive_prefill and int(target.attrs.get("vtcm-capacity", 0)) > 0
            for tb in (1024, 512) if adaptive else (self.prefill_rows,):
                self.adaptive_prefill = adaptive and tb == 1024
                kernel = dispatch.make_prefill(
                    c,
                    shapes,
                    tb,
                    max_pos,
                    max_tokens,
                    workers=self.prefill_workers,
                    profile=self.profile_prefill,
                    adaptive=self.adaptive_prefill,
                )
                try:
                    self.session = Session([*kernels, (kernel, [])], target=target)
                except InternalError as error:
                    # Only the compiler's static capacity check can select the
                    # smaller automatic schedule. Surface every other failure.
                    if self.adaptive_prefill and any(
                        msg in str(error)
                        for msg in ("simultaneous VTCM arenas", "bytes of VTCM, more than the target's", "A worker's VTCM arena takes")
                    ):
                        continue
                    raise
                self.prefill_rows = tb
                break
        else:
            if self.prefill_rows:
                kernel = make_prefill(
                    c, shapes, self.prefill_rows, max_pos, max_tokens, bundle.has_normal_scales(bundle_path, header), target=target
                )
                kernels.append((kernel, []))
            self.session = Session(kernels, target=target)
        self.weights = bundle.load(self.session, bundle_path, device_path)
        La, Lc = len(c.attention_layers), c.layers - len(c.attention_layers)
        D, F, HD = c.dim, c.ff, c.head_dim

        def resident(data=None, nbytes=None):
            # Session buffers start zeroed.
            buf = self.session.buffer(nbytes if data is None else data.numel() * data.element_size())
            if data is not None:
                buf.write(data)
            return buf

        # A step writes its position of the KV cache before it attends, and the
        # positions past it are masked: zeros, never NaNs, before the first.
        self.args = [self.weights[n] for n in BUNDLE_ARGS]
        self.prefill_args = [self.weights[n] for n in PREFILL_ARGS]
        cos, sin = rope_tables(c, max_pos)
        kv = La * c.kv_heads * max_pos * HD * 4
        self.conv_state = resident(nbytes=Lc * 2 * D * 4)
        sizes = (D * 4, D * 4, F * 4, NW * 4 * 4)
        self.rope = [resident(cos), resident(sin)]
        self.kv_k, self.kv_v = resident(nbytes=kv), resident(nbytes=kv)
        self.scratch = [resident(nbytes=n) for n in sizes]
        self.tokens = resident(nbytes=max_tokens * 4)
        # The prefill's table of layers: whether each is attention, and its
        # index among the layers of its kind.
        attn = [int(c.is_attention(i)) for i in range(c.layers)]
        kinds = [[a, sum(attn[:i]) if a else i - sum(attn[:i])] for i, a in enumerate(attn)]
        self.kinds = resident(torch.tensor(kinds, dtype=torch.int32))
        self.batch_scratch = []
        if self.w8a8:
            tb = self.prefill_rows
            self.batch_x = resident(nbytes=tb * D * 4)
            self.profile_shape = (profile_batches(max_tokens, tb, self.adaptive_prefill), c.layers, self.prefill_workers, PROFILE_WORDS)
            self.phase_times = resident(nbytes=8 * (math.prod(self.profile_shape) if self.profile_prefill else 1))
            self.batch_scratch = [
                self.batch_x,
                resident(nbytes=tb * max(D, F) * 2),
                resident(nbytes=tb * c.heads * HD * 2),
                self.phase_times,
            ]
        self.logits = resident(nbytes=c.vocab * 4)
        self.scores = resident(nbytes=max_tokens * 4)
        self.sampling = resident(nbytes=2 * 4)

    def _open_fp16(self, bundle_path: str, device_path: str | None, processes) -> None:
        self.session, self.stages, self.row_major_embedding, bufs = stages.open_fp16(
            self.c, self.header, bundle_path, device_path, self.max_pos, self.max_tokens, self.prefill_rows, processes
        )
        self.embedding = bufs["embed" if self.row_major_embedding else "head"]
        self.tokens, self.logits, self.scores, self.sampling = (bufs[k] for k in ("tokens", "logits", "scores", "sampling"))

    CALL_STEPS = stages.CALL_STEPS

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

        if self.tensor_parallel:
            # Both layouts put the KV head outside all layer and tile axes.
            k, v = (b"".join(st.kv[j].read() for st in self.stages) for j in range(2))
            return kv.kv_positions(self.c, self.max_pos, k, v, n)
        out = []
        for st in self.stages:
            if any(self.c.is_attention(i) for i in st.layers):
                k, v = (buf.read() for buf in st.kv)
                out += kv.kv_positions(self.c, self.max_pos, k, v, n, st.layers)
        return out

    def conv_states(self) -> torch.Tensor:
        """For tests: the conv layers' states [layers, taps - 1, dim], in order."""

        if self.qwen3:
            return torch.empty((0, self.c.conv_taps - 1, self.c.dim))
        parts = []
        for st in self.stages:
            count = stages.stack_range(self.c, "conv", st.layers)[1]
            state = torch.frombuffer(bytearray(st.conv_state.read()), dtype=torch.float32)
            parts.append(state.view(-1, self.c.conv_taps - 1, self.c.dim)[:count])
        return torch.cat(parts)

    def _conv_buffers(self):
        if self.qwen3:
            return []
        return [st.conv_state for st in self.stages] if self.fp16 else [self.conv_state]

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
            # A decode chunk can consume more than the answer displayed before
            # EOS. The prompt checkpoint precedes all of that turn's decode
            # writes. Full attention retains its KV. A ring retains its whole
            # visible window until enough new positions wrap onto that window.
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
        self._chat_tokens = None
        for state in self._conv_buffers():
            state.write(bytes(state.nbytes))

    def _write_tokens(self, tokens, n_forced):
        ids = list(tokens[:n_forced])
        if len(ids) != n_forced or any(not 0 <= token < self.c.vocab for token in ids):
            raise ValueError("missing or invalid forced token ID")
        self._chat_tokens = None
        self.tokens.write(torch.tensor(ids, dtype=torch.int32))

    def _decode(self, tokens: list, pos0: int, n: int, n_forced: int, temperature: float = 0.0, seed: int = 0) -> None:
        if pos0 < 0 or pos0 + n > self.max_pos or not 1 <= n_forced <= n + 1 <= self.max_tokens:
            raise ValueError("decode exceeds the context or token capacity")
        assert 0 <= seed < 1 << 24
        self._write_tokens(tokens, n_forced)
        self.sampling.write(torch.tensor([1 / temperature if temperature > 0 else 0, seed], dtype=torch.float32))
        if self.fp16 or self.qwen3:
            self._staged_decode_steps(pos0, n, n_forced)
        else:
            args = [
                *self.args,
                *self.rope,
                self.kv_k,
                self.kv_v,
                self.conv_state,
                *self.scratch,
                self.tokens,
                self.logits,
                self.scores,
                self.sampling,
            ]
            self.session.kernels[0](*args, pos0, n, n_forced)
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
        n, R = len(tokens), self.prefill_rows
        if self.qwen3:
            # A forced prompt needs no extra output slot. The last prediction
            # is discarded, or suppressed by the kernel at capacity.
            if pos0 < 0 or pos0 + n > self.max_pos or not 1 <= n <= self.max_tokens:
                raise ValueError("prompt exceeds the context or token capacity")
            self._write_tokens(tokens, n)
            if R:
                batches = -(-n // R)
                self._pipeline(self.prefill_first, [[*st.prefill, pos0, n] for st in self.stages], batches)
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
            state = (*self.rope, self.kv_k, self.kv_v, self.conv_state, self.kinds)
            self.session.kernels[1](*self.prefill_args, *state, *self.batch_scratch, self.tokens, pos0, n)
            self.seconds = self.session.last_run_seconds()

    def decode_profile(self, n):
        """Last n-step P4 run in pcycles [rank, token, worker, phase, field]."""

        if not self.profile_decode:
            raise ValueError("decode profiling was disabled")
        if not 0 < n <= self.max_tokens:
            raise ValueError("invalid decode profile length")
        shape = (n, gang_workers(self.c), len(prof.PHASES), len(prof.FIELDS))
        size = 8 * math.prod(shape)
        return torch.stack([torch.frombuffer(bytearray(buf.read(size)), dtype=torch.int64).view(shape) for buf in self.decode_times])

    def prefill_profile(self, n, *, details=False):
        """Phase intervals and optionally their subcounters, by batch, layer and worker."""

        if not self.profile_prefill:
            raise ValueError("phase profiling was disabled")
        rows = 512 if self.adaptive_prefill and n < 1024 else self.prefill_rows
        count = -(-n // rows)

        def read(buf, tail):
            shape = (count, *tail)
            ticks = torch.frombuffer(bytearray(buf.read(8 * math.prod(shape))), dtype=torch.int64)
            return ticks.view(shape)

        if self.qwen3:
            words = torch.cat(
                [
                    read(buf, (len(st.layers), self.prefill_workers, PROFILE_WORDS))
                    for buf, st in zip(self.phase_times, self.stages, strict=True)
                ],
                dim=2 if self.tensor_parallel else 1,
            )
        else:
            words = read(self.phase_times, self.profile_shape[1:])
        phases = words[..., : len(PHASES) + 1].diff(dim=-1)
        if details:
            totals = words[..., len(PHASES) + 1 :].reshape(*words.shape[:-1], len(PHASES), len(COUNTERS))
            return phases, totals
        return phases

    def score(self, tokens: list) -> list:
        """From an empty context, log p(tokens[i + 1] | tokens[: i + 1]) for
        each i: the decode, every token forced."""
        self.reset()
        n = len(tokens) - 1
        self._decode(tokens, 0, n, n + 1)
        return torch.frombuffer(bytearray(self.scores.read(n * 4)), dtype=torch.float32).tolist()

    def stream(
        self,
        prompt: list,
        n_new: int,
        temperature: float = 0.0,
        seed: int = 0,
        chunk: int = 16,
        timings: list | None = None,
        *,
        reuse: bool = False,
    ):
        """The `n_new` tokens after `prompt`, in lists of
        up to `chunk`: a decode call each, so that a caller can show them as
        they come. The prefill runs the prompt but its last token, which the
        decode's first step runs and the LM head reads. `timings`, if given,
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
        if len(prompt) == 0 or chunk < 1 or self.max_tokens < 2:
            raise ValueError("generation needs a prompt, a positive chunk, and token storage for an input and an output")
        if len(prompt) - 1 + n_new > self.max_pos:
            raise ValueError("the prompt and requested decode steps exceed the context")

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
            k = min(chunk, n_new - done, capacity - len(forced))
            steps = len(forced) - 1 + k
            self._decode(forced, pos, steps, len(forced), temperature, seed)
            new = self._read_tokens(len(forced), k)
            if reuse:
                # The returned chunk's final prediction has not advanced state.
                consumed.extend(forced)
                consumed.extend(new[:-1])
                self._chat_tokens = consumed
            timed("decode", steps)
            forced, pos, done = new[-1:], pos + steps, done + k
            yield new

    def generate(self, prompt: list, n_new: int, temperature: float = 0.0, seed: int = 0) -> list:
        """The `n_new` tokens after `prompt`, from an empty context: greedy, or
        sampled at a temperature (``stream``)."""
        return [t for part in self.stream(prompt, n_new, temperature, seed, chunk=n_new) for t in part]

    def close(self) -> None:
        self.session.close()
