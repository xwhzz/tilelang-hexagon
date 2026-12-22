"""The single-process LFM2 Q4 session and its persistent kernel arguments."""

from dataclasses import replace
from math import prod

import torch

from .. import kernels
from ..kernels import make_decode
from ..kernels.common.profile_prefill import PROFILE_WORDS, profile_batches
from ..kernels.common.q4 import NW
from ..kernels.lfm import decode_q4
from ..kernels.lfm.prefill_q4 import make_prefill
from ..weights import bundle
from ..weights.q4_layout import LFM_PROJECTIONS, projection_args
from .placement import Placement, prefill_worker_count

# Both signatures start with these projections. Only decode reads the head.
PROJECTIONS = projection_args(LFM_PROJECTIONS)
COMMON = ("embed", "embed.scale", "op_norm", "ffn_norm", "q_norm", "k_norm", "conv")
DECODE = (*PROJECTIONS, "head", "head.scale", *COMMON, "final_norm")
PREFILL = (*PROJECTIONS, *COMMON)


def _compile(c, header, path, max_pos, max_tokens, placement: Placement, *, stream=False):
    from tilelang.backend.target import determine_target
    from tilelang.hexagon.runtime.session import Session, device_worker_capacity

    target = determine_target("hexagon", return_object=True)
    shapes = {k: tuple(v["shape"]) for k, v in header["tensors"].items()}
    if placement.w8a8:
        # Ask the DSP for the grid size before compiling either kernel.
        workers = prefill_worker_count(placement.workers, device_worker_capacity(target))
    if stream:
        c.require_device_model(fp16=False)
        decode = (decode_q4.make_decode(c, shapes, max_pos, max_tokens, stream=True), [])
    else:
        decode = (make_decode(c, shapes, max_pos, max_tokens), [])
    if not placement.w8a8:
        entries = [decode]
        if placement.rows:
            prefill = make_prefill(c, shapes, placement.rows, max_pos, max_tokens, bundle.has_normal_scales(path, header), target=target)
            entries.append((prefill, []))
        return Session(entries, target=target), placement

    from tvm.error import InternalError

    adaptive = placement.adaptive and int(target.attrs.get("vtcm-capacity", 0)) > 0
    for rows in (1024, 512) if adaptive else (placement.rows,):
        candidate = replace(placement, workers=workers, rows=rows, adaptive=adaptive and rows == 1024)
        prefill = kernels.make_prefill(
            c, shapes, rows, max_pos, max_tokens, workers=workers, profile=placement.profile_prefill, adaptive=candidate.adaptive
        )
        try:
            return Session([decode, (prefill, [])], target=target), candidate
        except InternalError as error:
            # Only static VTCM capacity errors justify trying the smaller grid.
            if not candidate.adaptive or not any(
                msg in str(error)
                for msg in ("simultaneous VTCM arenas", "bytes of VTCM, more than the target's", "A worker's VTCM arena takes")
            ):
                raise


def _bind(session, weights, c, max_pos, max_tokens, placement, *, stream=False):
    """Allocate once, in kernel argument order. Session buffers start zeroed."""
    D, F, HD = c.dim, c.ff, c.head_dim
    La = len(c.attention_layers)
    alloc = session.buffer

    def upload(data):
        buf = alloc(data.nbytes)
        buf.write(data)
        return buf

    kv = La * c.kv_heads * max_pos * HD * 4
    bufs = {"conv_state": alloc((c.layers - La) * 2 * D * 4)}
    rope = [upload(table) for table in decode_q4.rope_tables(c, max_pos)]
    bufs["kv_k"], bufs["kv_v"] = alloc(kv), alloc(kv)
    state = [*rope, bufs["kv_k"], bufs["kv_v"], bufs["conv_state"]]
    scratch = [alloc(n) for n in (D * 4, D * 4, F * 4, NW * 4 * 4)]
    bufs["tokens"] = alloc(max_tokens * 4)
    kinds = upload(torch.tensor(c.layer_indices(range(c.layers)), dtype=torch.int32))
    batch = []
    if placement.w8a8:
        tb = placement.rows
        bufs["batch_x"] = alloc(tb * D * 4)
        shape = (profile_batches(max_tokens, tb, placement.adaptive), c.layers, placement.workers, PROFILE_WORDS)
        bufs["profile_shape"] = shape
        bufs["phase_times"] = alloc(8 * (prod(shape) if placement.profile_prefill else 1))
        batch = [bufs["batch_x"], alloc(tb * max(D, F) * 2), alloc(tb * c.heads * HD * 2), bufs["phase_times"]]
    bufs["logits"] = alloc(c.vocab * 4)
    bufs["scores"] = alloc(max_tokens * 4)
    bufs["sampling"] = alloc(8)
    bufs["decode"] = [*(weights[n] for n in DECODE), *state, *scratch, bufs["tokens"], bufs["logits"], bufs["scores"], bufs["sampling"]]
    if stream:
        bufs["max_pos"] = max_pos
        bufs["stops"] = alloc(decode_q4.MAX_STOPS * 4)
        bufs["decode"].append(bufs["stops"])
    bufs["prefill"] = [*(weights[n] for n in PREFILL), *state, kinds, *batch, bufs["tokens"]]
    return bufs


def open_q4(c, header, path, device_path, max_pos, max_tokens, placement, *, stream=False):
    """Open one LFM2 Q4 session. With stream=True, use run_stream for decode."""
    session, placement = _compile(c, header, path, max_pos, max_tokens, placement, stream=stream)
    try:
        weights = bundle.load(session, path, device_path)
        bufs = _bind(session, weights, c, max_pos, max_tokens, placement, stream=stream)
    except BaseException:
        session.close()
        raise
    return session, placement, bufs


def run_stream(session, bufs, pos0: int, n: int, n_forced: int, *, stops=(), on_token=None):
    """Decode up to n steps with the tokens and sampling settings already written.

    Return (sampled IDs including any stop, consumed input count, PipelineResult).
    The pipeline has one step. on_token(id) may request cancellation with a
    truthy return. Later in-flight IDs are still delivered and counted.
    """
    if "stops" not in bufs:
        raise ValueError("run_stream requires open_q4(..., stream=True)")
    if on_token is not None and not callable(on_token):
        raise TypeError("on_token must be callable")
    if pos0 < 0 or pos0 + n > bufs["max_pos"] or not 1 <= n_forced <= n + 1 <= bufs["tokens"].nbytes // 4:
        raise ValueError("decode exceeds the context or token capacity")
    stops = list(stops)
    capacity = decode_q4.MAX_STOPS
    if len(stops) > capacity or any(type(token) is not int or not 0 <= token < bufs["logits"].nbytes // 4 for token in stops):
        raise ValueError(f"expected at most {capacity} valid stop token IDs")
    bufs["stops"].write(torch.tensor(stops + [-1] * (capacity - len(stops)), dtype=torch.int32))
    generated = []

    def emit(event):
        generated.append(event.value)
        if on_token is not None:
            return on_token(event.value)

    args = [*bufs["decode"], pos0, n, n_forced]
    result = session.pipeline([(session.kernels[0], 0, args)], 1, on_event=emit)
    return generated, n_forced - 1 + len(generated), result
