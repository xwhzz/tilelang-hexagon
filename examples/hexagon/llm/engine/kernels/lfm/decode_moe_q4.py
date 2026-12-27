"""LFM2-MoE Q4 decode: one token through a stage, a contiguous range of the
layers, a call.

LFM2-8B-A1B is larger than one DSP process maps, so its decode is cut into
stages, which the runtime calls in turn for each token, on one process or
several, as Qwen3's staged decode (qwen3/decode_q4.py) runs:

- the first stage reads the step's token by DMA, since the last stage may
  have written it on another process, and embeds it (the tied int8 rows);
- each stage hands the fp32 residual on to the next by DMA, in ``xs``;
- the last stage runs the final norm and the tied int8 head block by block,
  and writes the next token, or scores the forced one (``propose``,
  ``finish_head``).

A stage's tensors are its layers' slices of the bundle's stacks
(``stage_ranges``), and its KV cache and conv state are its own. Its layers
are unrolled: each is a conv or an attention layer (lfm/decode_q4.py), then
a dense FFN (LFM2-8B-A1B's first two layers) or the experts
(common/moe.py). One ``Stream`` brings the weights of every phase but the
experts', so that each phase's first blocks arrive while the one before ends.

The NW workers own LFM2's shares of a layer. In a MoE layer every worker
routes the token, and worker w runs the expert of selection slot w, so top_k
is NW. The experts have streams of their own: out_proj submits the next
layer's first blocks before them, and DMA stays busy while the workers
route.

A MoE layer meets three times: after the operator, after out_proj and after
the experts. Then each worker adds the weighted expert outputs to the whole
residual, in its own copy (xf), and the next out_proj writes its rows of x
from that copy. x in DDR is thus written only after the next operator's
meeting, when every worker has read it. A dense FFN adds its rows to x and
meets a fourth time, as in LFM2.

In a two-cDSP gang (``tensor_parallel``) both members run every layer of the
stage. Each holds half of every projection's and expert's output rows, half
the KV heads and its own channels' conv state. The arithmetic of a row does
not change, so the results equal the layer split's bit for bit. The members
exchange complete vectors by DMA, at four gang barriers a layer:

- the operator's output, in mix;
- the residual after out_proj, in x. Both members then route the same bits;
- the FFN's hidden units, in ff: a dense layer's, or the four experts' one
  after another. A hidden vector's int16 scale needs its complete maximum;
- the residual after the FFN, in x.

A buffer is written again only after another exchange, whose barrier the
peer enters once it has read the buffer. The last exchange of a stage leaves
the residual in x for the next gang.

A worker owns 1 / (2 NW) of the rows. That is one 64-wide KV head of the
LFM2-MoE models, half a weight block: the four workers of a member each load
one block of its K or V rows into VTCM that they share, meet, and take their
own heads' rows from there.

A barrier waits for the worker's own writes, and the DMA queue completes in
order. So each phase queues its results before its last prefetch, which
stays in flight while the members meet.
"""

from math import prod

from tilelang.hexagon import language as T

from ...model.config import CONV, FULL, Config
from ...weights.q4_layout import BLOCK, GROUP, HEAD_BLOCK, SLICE, head_shape, projection_args, projection_shape, scale_shape
from ..common.gang import gang_barrier, gather
from ..common.moe import Experts, combine
from ..common.norm import rms_norm
from ..common.q4 import DEPTH, NW, residual_block
from ..common.stream import Phase, Projection, Stream, gemv_block, quantize
from ..qwen3.decode_q4 import finish_head, propose
from .decode_q4 import POS_BLOCK, attend, attention, conv_block, glu_block, norm_rope, operator_phases, store_block, worker_heads

PROJECTIONS = ("conv.in_proj", "attn.qkv", "out_proj", "ffn.w13", "ffn.w2", "moe.w13", "moe.w2")
STACKS = (*projection_args(PROJECTIONS), "moe.router", "moe.bias", "op_norm", "ffn_norm", "q_norm", "k_norm", "conv")
BUNDLE_ARGS = (*STACKS, "embed", "embed.scale", "head", "head.scale", "final_norm")
# The kernel's buffer arguments, in order. The scalars pos0, n_forced and t,
# the pipeline step, follow.
BUFFER_ARGS = (
    *BUNDLE_ARGS,
    *("cos", "sin", "kv_k", "kv_v", "conv_state"),
    *("x", "mix", "ff", "part", "cand"),
    *("tokens", "logits", "scores", "sampling", "xs"),
)
# A gang hands the residual on in x, and its members meet at the control page.
# The scalar rank follows.
GANG_ARGS = (*BUFFER_ARGS[:-1], "control")
MEMBERS = 2
# Projections whose rows the members halve, all along axis 2.
_HALVED = (*projection_args(PROJECTIONS), "head", "head.scale")

# The layers whose entries each stack holds, in layer order. The experts
# stack holds `experts` entries for each MoE layer.
KINDS = {
    "conv.in_proj": "conv",
    "conv": "conv",
    "attn.qkv": "attention",
    "q_norm": "attention",
    "k_norm": "attention",
    "out_proj": "layer",
    "op_norm": "layer",
    "ffn_norm": "layer",
    "ffn.w13": "dense",
    "ffn.w2": "dense",
    "moe.router": "moe",
    "moe.bias": "moe",
    "moe.w13": "experts",
    "moe.w2": "experts",
}
_BITS = {"int4": 4, "int8": 8, "int32": 32, "float16": 16, "float32": 32}


def _holds(c: Config, kind: str, layer: int) -> bool:
    if kind in ("conv", "attention"):
        return c.is_attention(layer) == (kind == "attention")
    if kind in ("moe", "experts"):
        return c.is_moe_layer(layer)
    return kind == "layer" or not c.is_moe_layer(layer)


def stage_ranges(c: Config, layers: range) -> dict:
    """The stage's slice of each stack, as its first entry and its count:
    entries [start, start + count) of the stack's first axis."""
    ranges = {}
    for name in STACKS:
        kind = KINDS[name.removesuffix(".scale")]
        per = c.moe.experts if kind == "experts" else 1
        start = sum(_holds(c, kind, i) for i in range(layers.start))
        ranges[name] = (start * per, sum(_holds(c, kind, i) for i in layers) * per)
    return ranges


def _placeholder(rank: int, dtype: str) -> tuple:
    """128 bytes: an argument that the stage never reads."""
    return (1,) * (rank - 1) + (1024 // _BITS[dtype],), dtype


def dense_blocks(c: Config) -> int:
    """A gang worker's blocks of the dense FFN's hidden units: a quarter of
    its member's half, rounded up."""
    return -(-c.ff // (MEMBERS * BLOCK) // NW)


def _halve(c: Config, out: dict, stage: dict, layers: range):
    """Turn a stage's arguments into those of one gang member, in place."""

    def halve(name, axis):
        shape, dtype = out[name]
        out[name] = (*shape[:axis], shape[axis] // MEMBERS, *shape[axis + 1 :]), dtype

    last = layers.stop == c.layers
    for name in _HALVED:
        if stage[name][1] if name in stage else last:
            halve(name, 2)
    if layers.start == 0:
        halve("embed", 0)
        halve("embed.scale", 0)
    if stage["q_norm"][1]:
        halve("kv_k", 1)
        halve("kv_v", 1)
    if stage["conv"][1]:
        halve("conv_state", 2)
    if stage["moe.router"][1]:
        halve("part", 1)
    # One buffer for every stage: a dense layer's hidden units or the experts'.
    out["ff"] = ((1, max(c.ff, c.moe.top_k * c.moe.ff)), "float32")
    out["cand"] = ((MEMBERS * NW, 4), "float32")
    del out["xs"]
    out["control"] = ((1024,), "int32")


def stage_shapes(c: Config, shapes: dict, layers: range, max_pos: int, max_tokens: int, *, tensor_parallel: bool = False) -> dict:
    """Check the bundle's tensor `shapes` and the stage, and return the shape
    and dtype of each of the stage kernel's buffer arguments (BUFFER_ARGS).
    With `tensor_parallel`, those of one member of its gang (GANG_ARGS).

    The weights are the stage's slices of the stacks (stage_ranges). The KV
    cache [attention layer, KV head, position, 64] and the conv state [conv
    layer, 2, dim] are the stage's, in fp32. An argument that the stage never
    reads is a 128-byte placeholder: a stack of layers it has none of, the
    embedding past the first stage, the head and its outputs before the last,
    and the scratch of a kind of layer it lacks."""
    if c.model_type != "lfm2_moe" or c.moe is None:
        raise ValueError(f"the LFM2-MoE decode runs lfm2_moe models, not {c.model_type}")
    D, F, V, HD = c.dim, c.ff, c.vocab, c.head_dim
    H, KVH, m = c.heads, c.kv_heads, c.moe
    if not (c.tied and c.conv_taps == 3 and set(c.layer_types) <= {CONV, FULL} and c.rope[FULL][1] == 1.0):
        raise ValueError("the LFM2-MoE decode needs a tied head, 3-tap convs and whole-head RoPE")
    if c.sandwich_norm or c.head_gate:
        raise ValueError("the LFM2-MoE decode has no sandwich norms or head gates")
    # Each worker owns whole row blocks of every projection and whole KV
    # heads, and runs one selected expert.
    if (
        HD != 64
        or H * HD != D
        or D % (NW * BLOCK)
        or F % (NW * BLOCK)
        or V % (NW * HEAD_BLOCK)
        or H % KVH
        or KVH % NW
        or KVH // NW * HD % BLOCK
        or m.top_k != NW
        or m.experts % NW
        or m.ff % BLOCK
    ):
        raise ValueError(f"the LFM2-MoE decode's {NW} workers need whole blocks, KV heads and one selected expert each")
    if tensor_parallel and (
        D % (MEMBERS * NW * BLOCK)
        or V % (MEMBERS * NW * HEAD_BLOCK)
        or KVH % (MEMBERS * NW)
        or F % (MEMBERS * BLOCK)
        or m.ff % (MEMBERS * BLOCK)
    ):
        raise ValueError(
            f"tensor-parallel LFM2-MoE needs whole blocks and KV heads for {MEMBERS * NW} workers, and whole blocks of each half FFN"
        )
    if not m.norm_topk or m.scaling != 1.0:
        raise ValueError("the LFM2-MoE decode normalizes the selected experts' weights and scales them by 1")
    if layers.step != 1 or not 0 <= layers.start < layers.stop <= c.layers:
        raise ValueError(f"invalid LFM2-MoE stage {layers}")
    if max_pos <= 0 or max_pos % POS_BLOCK or max_tokens <= 0:
        raise ValueError(f"the LFM2-MoE decode needs a positive token capacity and a context of whole {POS_BLOCK}-position blocks")

    every = range(c.layers)
    total = {kind: sum(_holds(c, kind, i) for i in every) for kind in set(KINDS.values())}
    total["experts"] *= m.experts
    stage = stage_ranges(c, layers)

    def check(name, expected):
        if tuple(shapes.get(name, ())) != tuple(expected):
            raise ValueError(f"{name} shape {shapes.get(name)} should be {tuple(expected)}")

    # Rows and columns of each projection. All but the w2s are one slice.
    Fe, KV = m.ff, KVH * HD
    sizes = {
        "conv.in_proj": (3 * D, D),
        "attn.qkv": (D + 2 * KV, D),
        "out_proj": (D, D),
        "ffn.w13": (2 * F, D),
        "ffn.w2": (D, F),
        "moe.w13": (2 * Fe, D),
        "moe.w2": (D, Fe),
    }
    for name, (rows, cols) in sizes.items():
        count = total[KINDS[name]]
        if not count:
            continue
        shape = tuple(shapes.get(name, ()))
        # The w2s stream K-slices, which the dense and expert ones share.
        width = shape[3] if name.endswith(".w2") and len(shape) == 4 else cols
        if not 0 < width <= SLICE or width % GROUP or cols % width:
            raise ValueError(f"{name} needs whole group-{GROUP} K-slices of at most {SLICE} columns")
        check(name, projection_shape(count, rows, cols, width))
        check(name + ".scale", scale_shape(projection_shape(count, rows, cols, width)))
    norms = {"op_norm": (D,), "ffn_norm": (D,), "q_norm": (HD,), "k_norm": (HD,), "conv": (3, D)}
    norms |= {"moe.router": (m.experts, D), "moe.bias": (m.experts,)}
    for name, rest in norms.items():
        if total[KINDS[name]]:
            check(name, (total[KINDS[name]], *rest))
    check("head", head_shape(c))
    check("head.scale", scale_shape(head_shape(c), HEAD_BLOCK, D))
    check("embed", (V, D))
    check("embed.scale", (V,))
    check("final_norm", (D,))

    dtypes = {name: "int4" for name in PROJECTIONS} | {name + ".scale": "float16" for name in PROJECTIONS}
    dtypes |= {"head": "int8", "head.scale": "float16", "embed": "int8"}
    out = {}
    for name in BUNDLE_ARGS:
        shape, dtype = tuple(shapes[name]) if name in shapes else (), dtypes.get(name, "float32")
        if name in STACKS:
            count = stage[name][1]
            out[name] = ((count, *shape[1:]), dtype) if count else _placeholder(len(shape) or 2, dtype)
        else:
            out[name] = (shape, dtype)
    if layers.start:
        out["embed"], out["embed.scale"] = _placeholder(2, "int8"), _placeholder(1, "float32")
    last = layers.stop == c.layers
    if not last:
        out["head"], out["head.scale"], out["final_norm"] = _placeholder(4, "int8"), _placeholder(5, "float16"), _placeholder(1, "float32")
    La, Lc = stage["q_norm"][1], stage["conv"][1]
    out["cos"] = out["sin"] = ((max_pos, HD // 2), "float32") if La else _placeholder(2, "float32")
    out["kv_k"] = out["kv_v"] = ((La, KVH, max_pos, HD), "float32") if La else _placeholder(4, "float32")
    out["conv_state"] = ((Lc, 2, D), "float32") if Lc else _placeholder(3, "float32")
    out["x"] = out["mix"] = ((1, D), "float32")
    out["ff"] = ((1, F), "float32") if stage["ffn.w13"][1] else _placeholder(2, "float32")
    out["part"] = ((m.top_k, D), "float32") if stage["moe.router"][1] else _placeholder(2, "float32")
    out["cand"] = ((NW, 4), "float32")
    out["tokens"] = ((max_tokens,), "int32")
    out["logits"] = ((1, V), "float32") if last else _placeholder(2, "float32")
    out["scores"] = ((max_tokens,), "float32") if last else _placeholder(1, "float32")
    out["sampling"] = ((2,), "float32")
    out["xs"] = ((1, D), "float32")
    if tensor_parallel:
        _halve(c, out, stage, layers)
    for name, (shape, dtype) in out.items():
        if prod(shape) * _BITS[dtype] // 8 >= 1 << 31:
            raise ValueError(f"the stage's {name} takes {prod(shape) * _BITS[dtype] // 8} bytes, more than a buffer's 2 GiB")
    return out


@T.macro
def out_block(b, rw, rs, k, xq, sa, acc, D: int, src, x, row0):
    """out_proj block b: rows row0 + b * BLOCK of the residual x, from the
    worker's own copy of the residual before the operator, src."""
    gemv_block(xq, sa, rw, rs, k, acc, 0, D, GROUP, True)
    for j in T.Parallel(BLOCK):
        x[0, row0 + b * BLOCK + j] = src[0, row0 + b * BLOCK + j] + acc[0, j]


@T.macro
def publish_row(row, shared, start, width: int):
    T.dma_copy(row[:, start : start + width], shared[:, start : start + width])


@T.macro
def gang_attention(
    st, phase: int, xq, sa, acc, qkv, kv_rows, ai: int, q_norm, k_norm, rope_cos, rope_sin, pos, t64, sq64, s1, kv_k, kv_v, heads,
    kv0, block0, out, out0, qg, kb, vb, sc, pr, o, m, mb, ls, lb, alpha, D: int, H: int, KVH: int, eps: float, cooperative: bool,
):  # fmt: skip
    """decode_q4.attention for a gang worker: its q blocks, then its share of
    the member's k and v blocks, from block block0, into kv_rows [1, KVH *
    64], K before V, which the member's workers share. Its KV heads are
    `heads` of the member's, whose rows start at kv0 of either."""
    HD = 64
    KH, group = KVH // (MEMBERS * NW), H // KVH
    QW, KW, KV = KH * group * HD, KH * HD, KVH // MEMBERS * HD
    st.run(phase, lambda b, rw, rs, k: store_block(b, rw, rs, k, xq, sa, acc, D, qkv, 0))
    st.run(phase + 1, lambda b, rw, rs, k: store_block(b, rw, rs, k, xq, sa, acc, D, kv_rows, block0 * BLOCK))
    T.sync_grid()
    for d in T.Parallel(KW):
        qkv[0, QW + d] = kv_rows[0, kv0 + d]
    for d in T.Parallel(KW):
        qkv[0, QW + KW + d] = kv_rows[0, KV + kv0 + d]
    for h in list(range(KH * group)):
        norm_rope(qkv, h * HD, lambda d: q_norm[ai, d], rope_cos, rope_sin, pos, t64, sq64, s1, eps)
    for h in list(range(KH)):
        norm_rope(qkv, QW + h * HD, lambda d: k_norm[ai, d], rope_cos, rope_sin, pos, t64, sq64, s1, eps)
        for d in T.Parallel(HD):
            kv_k[ai, heads[h], pos, d] = qkv[0, QW + h * HD + d]
            kv_v[ai, heads[h], pos, d] = qkv[0, QW + KW + h * HD + d]
    for h in list(range(KH)):
        attend(
            qkv, h * group * HD, kv_k, kv_v, ai, heads[h], pos, out, out0 + h * group * HD, group,
            qg, kb, vb, sc, pr, o, m, mb, ls, lb, alpha, cooperative,
        )  # fmt: skip


@T.macro
def _score_block(acc, run_m, run_s, bm, bs, ex):
    """Add 64 logits to a running log-sum-exp as qwen3.decode_q4.head_block does."""
    T.reduce_max(acc, bm, dim=1)
    for i, j in T.Parallel(1, HEAD_BLOCK):
        ex[i, j] = T.exp(acc[i, j] - T.max(run_m[0], bm[0]))
    T.reduce_sum(ex, bs, dim=1)
    run_s[0] = run_s[0] * T.exp(run_m[0] - T.max(run_m[0], bm[0])) + bs[0]
    run_m[0] = T.max(run_m[0], bm[0])


@T.macro
def finish_gang_head(raw, logits, cand, proposals, merged, w, rank, tokens, scores, t, n_forced, V: int, max_tokens: int):
    """Rank zero turns the eight proposals into the layer split's four, in
    merged [NW, 4], which its workers share, and worker zero finishes them.

    A forced token's score depends on the order of the softmax's fp32 sum. So
    each worker sums its quarter of the vocabulary again, from the exchanged
    logits, as the layer split's worker does."""
    VW = V // (MEMBERS * NW)
    acc = T.alloc_fragment((1, HEAD_BLOCK), "float32")
    ex = T.alloc_fragment((1, HEAD_BLOCK), "float32")
    bm = T.alloc_fragment((1,), "float32")
    bs = T.alloc_fragment((1,), "float32")
    run_m = T.alloc_fragment((1,), "float32")
    run_s = T.alloc_fragment((1,), "float32")
    if rank == 0 and T.call_extern("int32", "tl_gang_ok") != 0:
        T.dma_copy(cand, proposals)
        T.dma_wait()
        run_m[0] = -T.infinity("float32")
        run_s[0] = T.float32(0)
        if t + 1 < n_forced:
            for half in T.serial(2):
                T.dma_copy(logits[:, (2 * w + half) * VW : (2 * w + half + 1) * VW], raw)
                T.dma_wait()
                for b in T.serial(VW // HEAD_BLOCK):
                    for j in T.Parallel(HEAD_BLOCK):
                        acc[0, j] = raw[0, b * HEAD_BLOCK + j]
                    _score_block(acc, run_m, run_s, bm, bs, ex)
        # The lower half keeps a tie, as the first of equal logits does.
        upper = proposals[2 * w + 1, 0] > proposals[2 * w, 0]
        merged[w, 0] = T.if_then_else(upper, proposals[2 * w + 1, 0], proposals[2 * w, 0])
        merged[w, 1] = T.if_then_else(upper, proposals[2 * w + 1, 1], proposals[2 * w, 1])
        merged[w, 2] = run_m[0]
        merged[w, 3] = run_s[0]
    T.sync_grid()
    if w == 0 and rank == 0 and T.call_extern("int32", "tl_gang_ok") != 0:
        finish_head(merged, tokens, logits, scores, t, n_forced, V, max_tokens, NW, True)


def _share_ring(experts: Experts, st: Stream, proj: Projection):
    """Let the experts' w2 blocks use the dense w2's ring, when they have its
    shape. The dense layers come before the MoE layers: by the first expert
    phase the stream has consumed its last w2 block and submits none after,
    so no dense w2 block is in flight while an expert runs."""
    key = proj.key()
    experts.rings[key] = st.rings[key]


def make_decode(
    c: Config,
    shapes: dict,
    max_pos: int,
    max_tokens: int,
    layers: range | None = None,
    *,
    cooperative: bool = True,
    tensor_parallel: bool = False,
):
    """The decode kernel of stage `layers` (all of them by default) of config
    c, for the bundle's tensor `shapes`: step t of a generation, at position
    pos0 + t, a call, with stage_shapes' arguments.

    tokens[t] holds the step's token, forced while t < n_forced. The last
    stage writes the next token, tokens[t + 1], from step n_forced - 1 on,
    and before that the log-probability of the forced next token, scores[t].
    At an inverse temperature sampling[0] > 0 it samples, with Gumbel noise
    seeded by sampling[1]. Cooperative checkpoints preserve VTCM across
    resource yields, inside attention scans and the head too.

    With `tensor_parallel`, the kernel of both members of the stage's gang,
    which takes GANG_ARGS and the member's rank before pos0.
    """
    layers = range(c.layers) if layers is None else layers
    tp = tensor_parallel
    a = stage_shapes(c, shapes, layers, max_pos, max_tokens, tensor_parallel=tp)
    first, last = layers.start == 0, layers.stop == c.layers
    D, F, V, HD = c.dim, c.ff, c.vocab, c.head_dim
    H, KVH, K = c.heads, c.kv_heads, c.moe.top_k
    workers = MEMBERS * NW if tp else NW
    DW, FW, VW = D // workers, F // NW, V // workers  # a worker's share
    QW, KW = H // workers * HD, KVH // workers * HD  # its query and key rows
    LD, LF, KH = D // MEMBERS, F // MEMBERS, KVH // (MEMBERS * NW)  # a gang member's rows, its worker's KV heads
    FB = dense_blocks(c)
    group = H // KVH
    La = sum(c.is_attention(i) for i in layers)
    Lm = sum(c.is_moe_layer(i) for i in layers)
    Lc, Ld = len(layers) - La, len(layers) - Lm
    eps = c.eps
    l0 = layers.start

    @T.prim_func
    def decode(
        in_w: T.Tensor(*a["conv.in_proj"]),
        in_s: T.Tensor(*a["conv.in_proj.scale"]),
        qkv_w: T.Tensor(*a["attn.qkv"]),
        qkv_s: T.Tensor(*a["attn.qkv.scale"]),
        out_w: T.Tensor(*a["out_proj"]),
        out_s: T.Tensor(*a["out_proj.scale"]),
        w13_w: T.Tensor(*a["ffn.w13"]),
        w13_s: T.Tensor(*a["ffn.w13.scale"]),
        w2_w: T.Tensor(*a["ffn.w2"]),
        w2_s: T.Tensor(*a["ffn.w2.scale"]),
        e13_w: T.Tensor(*a["moe.w13"]),
        e13_s: T.Tensor(*a["moe.w13.scale"]),
        e2_w: T.Tensor(*a["moe.w2"]),
        e2_s: T.Tensor(*a["moe.w2.scale"]),
        router: T.Tensor(*a["moe.router"]),
        bias: T.Tensor(*a["moe.bias"]),
        op_norm: T.Tensor(*a["op_norm"]),
        ffn_norm: T.Tensor(*a["ffn_norm"]),
        q_norm: T.Tensor(*a["q_norm"]),
        k_norm: T.Tensor(*a["k_norm"]),
        conv_w: T.Tensor(*a["conv"]),
        embed: T.Tensor(*a["embed"]),
        embed_s: T.Tensor(*a["embed.scale"]),
        head_w: T.Tensor(*a["head"]),
        head_s: T.Tensor(*a["head.scale"]),
        final_norm: T.Tensor(*a["final_norm"]),
        rope_cos: T.Tensor(*a["cos"]),
        rope_sin: T.Tensor(*a["sin"]),
        kv_k: T.Tensor(*a["kv_k"]),
        kv_v: T.Tensor(*a["kv_v"]),
        conv_state: T.Tensor(*a["conv_state"]),
        x: T.Tensor(*a["x"]),
        mix: T.Tensor(*a["mix"]),
        ff: T.Tensor(*a["ff"]),
        part: T.Tensor(*a["part"]),
        cand: T.Tensor(*a["cand"]),
        tokens: T.Tensor(*a["tokens"]),
        logits: T.Tensor(*a["logits"]),
        scores: T.Tensor(*a["scores"]),
        sampling: T.Tensor(*a["sampling"]),
        # The gang's control page, in its place.
        xs: T.Tensor(*a["control" if tp else "xs"]),
        rank: T.int32,
        pos0: T.int32,
        n_forced: T.int32,
        t: T.int32,
    ):
        with T.Kernel(NW, num_workers=NW, cooperative=cooperative) as w:
            if tp:
                # The member and its worker's place among the gang's eight,
                # within bounds that DMA lowering can prove.
                member = T.max(0, T.min(rank, 1))
                bx = member * NW + w
                # Uneven shares overlap: two workers compute the same rows.
                f0 = w * FB * BLOCK if FB * NW * BLOCK == LF else T.min(w * FB * BLOCK, LF - FB * BLOCK)
            p_in = Projection(in_w, in_s) if Lc else None
            p_qkv = Projection(qkv_w, qkv_s) if La else None
            p_out = Projection(out_w, out_s)
            p_13 = Projection(w13_w, w13_s) if Ld else None
            p_2 = Projection(w2_w, w2_s) if Ld else None
            p_head = Projection.head(head_w, head_s) if last else None

            # In a gang, DMA moves the vectors that the members exchange.
            xf = T.alloc_shared((1, D), "float32") if tp else T.alloc_fragment((1, D), "float32")
            hf = T.alloc_shared((1, D), "float32") if tp else T.alloc_fragment((1, D), "float32")
            sq = T.alloc_fragment((1, D), "float32")
            xq = T.alloc_fragment((1, D), "int16")
            s1 = T.alloc_fragment((1,), "float32")
            sa = T.alloc_fragment((1,), "float32")
            amax = T.alloc_fragment((1,), "float32")
            acc = T.alloc_fragment((1, BLOCK), "float32")
            if first:
                tv = T.alloc_shared((32,), "int32")
                erow = T.alloc_shared((1, D), "int8") if tp else T.alloc_fragment((1, D), "int8")
            if not (tp or (first and last)):
                xv = T.alloc_shared((1, D), "float32")
            if Ld:
                ffx = T.alloc_shared((1, F), "float32") if tp else T.alloc_fragment((1, F), "float32")
                ffq = T.alloc_fragment((1, F), "int16")
                ga = T.alloc_fragment((1, BLOCK), "float32")
            if Lc:
                bcx = T.alloc_shared((3, BLOCK), "float32")
            if La:
                qkv = T.alloc_shared((1, QW + 2 * KW), "float32")
                if tp:
                    kv_rows = T.alloc_global((1, KVH * HD), "float32", scope="global.vtcm")
                t64 = T.alloc_shared((1, HD), "float32")
                sq64 = T.alloc_fragment((1, HD), "float32")
                qg = T.alloc_fragment((group, HD), "float32")
                kb = T.alloc_fragment((POS_BLOCK, HD), "float32")
                vb = T.alloc_fragment((POS_BLOCK, HD), "float32")
                sc = T.alloc_fragment((group, POS_BLOCK), "float32")
                pr = T.alloc_fragment((group, POS_BLOCK), "float32")
                o = T.alloc_fragment((group, HD), "float32")
                m = T.alloc_fragment((group,), "float32")
                mb = T.alloc_fragment((group,), "float32")
                ls = T.alloc_fragment((group,), "float32")
                lb = T.alloc_fragment((group,), "float32")
                alpha = T.alloc_fragment((group,), "float32")

            # The stage's dense phases, worker w's blocks of each, in order.
            phases = []
            ai = ci = di = 0
            for layer in list(layers):
                if tp and c.is_attention(layer):
                    phases.append(Phase.rows(p_qkv, ai, w * DW, DW // BLOCK))
                    phases.append(Phase.rows(p_qkv, ai, LD + w * KH * BLOCK, KH))
                    ai += 1
                elif tp:
                    phases.append(Phase(p_in, ci, 3 * DW // BLOCK, lambda b: b % 3 * LD + w * DW + b // 3 * BLOCK))
                    ci += 1
                elif c.is_attention(layer):
                    phases += operator_phases(c, w, layer, ai, p_in, p_qkv)
                    ai += 1
                else:
                    phases += operator_phases(c, w, layer, ci, p_in, p_qkv)
                    ci += 1
                phases.append(Phase.rows(p_out, layer - l0, w * DW, DW // BLOCK))
                if not c.is_moe_layer(layer):
                    if tp:
                        phases.append(Phase(p_13, di, 2 * FB, lambda b: b % 2 * LF + f0 + b // 2 * BLOCK))
                    else:
                        phases.append(Phase(p_13, di, 2 * FW // BLOCK, lambda b: b % 2 * F + w * FW + b // 2 * BLOCK))
                    phases.append(Phase.rows(p_2, di, w * DW, DW // BLOCK))
                    di += 1
            if last:
                phases.append(Phase.rows(p_head, 0, w * VW, VW // HEAD_BLOCK))
            st = Stream(phases, DEPTH)
            layouts = st.layouts()
            if Lm:
                if tp:
                    experts = Experts(e13_w, e13_s, e2_w, e2_s, router, bias, K, MEMBERS, member)
                else:
                    experts = Experts(e13_w, e13_s, e2_w, e2_s, router, bias, K)
                if Ld:
                    _share_ring(experts, st, p_2)
                # The expert of worker w's slot in each MoE layer.
                streams = [experts.stream(i, w) for i in range(Lm)]
                layouts = {**layouts, **experts.layouts()}
            T.annotate_layout(layouts)
            # The residual crosses processes by DMA alone. So does the
            # token, which the last stage writes through to DDR.
            if tp:
                T.annotate_dma_only(x, mix, ff, tokens, cand, logits)
            else:
                T.annotate_dma_only(xs)
            if last and not tp:
                T.annotate_write_through(tokens)

            pos = pos0 + t
            if first:
                at = T.max(T.min(t, max_tokens - 1), 0)
                T.dma_copy(tokens[at : at + 1], tv[0:1])
                T.dma_wait()
                if tp:
                    token = T.max(T.min(tv[0], V - 1), 0)
                    if w == 0 and token // (V // MEMBERS) == rank:
                        row = token % (V // MEMBERS)
                        T.dma_copy(embed[row : row + 1, :], erow)
                        T.dma_wait()
                        for i, k in T.Parallel(1, D):
                            xf[i, k] = T.Cast("float32", erow[i, k]) * embed_s[row]
                        T.dma_copy(xf, x)
                    st.prologue()
                    gather(x, 0, D, xf, xs, w, st.prologue_groups)
                else:
                    st.prologue()
                    token = T.max(T.min(tv[0], V - 1), 0)
                    T.copy(embed[token : token + 1, :], erow)
                    for i, k in T.Parallel(1, D):
                        xf[i, k] = T.Cast("float32", erow[i, k]) * embed_s[token]
            elif tp:
                # The preceding gang joined after its last exchange.
                T.dma_copy(x, xf)
                st.prologue()
                T.dma_wait(st.prologue_groups)
            else:
                T.dma_copy(xs, xv)
                T.dma_wait()
                st.prologue()
                T.copy(xv, xf)

            # Each worker's xf holds the residual, except after a dense FFN,
            # whose workers add their rows to x.
            in_x = False
            router_loaded = False
            i_ph = 0
            ai = ci = di = mi = 0
            for layer in list(layers):
                li = layer - l0
                if in_x:
                    T.copy(x, xf)
                rms_norm(xf, lambda k, li=li: op_norm[li, k], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                if c.is_moe_layer(layer) and not router_loaded:
                    # The operator's waits complete this older group, and
                    # the meeting after out_proj publishes every worker's rows.
                    experts.load_router(mi, w, NW)
                if tp:
                    if c.is_attention(layer):
                        heads = [w * KH + h for h in range(KH)]
                        gang_attention(
                            st, i_ph, xq, sa, acc, qkv, kv_rows, ai, q_norm, k_norm, rope_cos, rope_sin, pos, t64, sq64, s1, kv_k, kv_v, heads,
                            w * KW, w * KH, hf, bx * DW, qg, kb, vb, sc, pr, o, m, mb, ls, lb, alpha, D, H, KVH, eps, cooperative,
                        )  # fmt: skip
                        i_ph += 2
                        ai += 1
                        publish_row(hf, mix, bx * DW, DW)
                        gather(mix, 0, D, hf, xs, w)
                    else:
                        st.run(
                            i_ph,
                            lambda b, rw, rs, k, ci=ci: conv_block(
                                b, rw, rs, k, xq, sa, acc, D, bcx, conv_w, conv_state, hf, ci, bx * DW, w * DW
                            ),
                            publish=lambda: publish_row(hf, mix, bx * DW, DW),
                        )
                        gather(mix, 0, D, hf, xs, w, st.newer(i_ph))
                        i_ph += 1
                        ci += 1
                    quantize(hf, xq, sa, amax, D)
                    st.run(
                        i_ph,
                        lambda b, rw, rs, k: residual_block(b, rw, rs, k, xq, sa, acc, D, 1, xf, bx * DW),
                        publish=lambda: publish_row(xf, x, bx * DW, DW),
                    )
                    gather(x, 0, D, xf, xs, w, st.newer(i_ph))
                    i_ph += 1
                    rms_norm(xf, lambda k, li=li: ffn_norm[li, k], hf, sq, s1, D, eps)
                    quantize(hf, xq, sa, amax, D)
                    if c.is_moe_layer(layer):
                        experts.route(mi, hf)
                        experts.run(streams[mi], w, xq, sa, part, gang=(ff, xs, w))
                        T.sync_grid()
                        combine(xf, part, xf, bx * DW, DW, K, w * DW)
                        publish_row(xf, x, bx * DW, DW)
                        mi += 1
                        # Every worker has routed. The next layer's router
                        # keeps DMA busy while the members meet.
                        router_loaded = mi < Lm
                        if router_loaded:
                            experts.load_router(mi, w, NW)
                        gather(x, 0, D, xf, xs, w, int(router_loaded))
                    else:
                        st.run(
                            i_ph,
                            lambda b, rw, rs, k: glu_block(b, rw, rs, k, xq, sa, acc, D, ga, ffx, member * LF + f0),
                            publish=lambda: publish_row(ffx, ff, member * LF + f0, FB * BLOCK),
                        )
                        gather(ff, 0, F, ffx, xs, w, st.newer(i_ph))
                        i_ph += 1
                        quantize(ffx, ffq, sa, amax, F)
                        st.run(
                            i_ph,
                            lambda b, rw, rs, k: residual_block(b, rw, rs, k, ffq, sa, acc, p_2.cols, p_2.slices, xf, bx * DW),
                            publish=lambda: publish_row(xf, x, bx * DW, DW),
                        )
                        gather(x, 0, D, xf, xs, w, st.newer(i_ph))
                        i_ph += 1
                        di += 1
                else:
                    if c.is_attention(layer):
                        attention(
                            st, i_ph, xq, sa, acc, qkv, ai, q_norm, k_norm, rope_cos, rope_sin, pos, t64, sq64, s1, kv_k, kv_v,
                            *worker_heads(c, w), mix, qg, kb, vb, sc, pr, o, m, mb, ls, lb, alpha, D, H, KVH, eps, cooperative,
                        )  # fmt: skip
                        i_ph += 3
                        ai += 1
                    else:
                        st.run(
                            i_ph,
                            lambda b, rw, rs, k, ci=ci: conv_block(b, rw, rs, k, xq, sa, acc, D, bcx, conv_w, conv_state, mix, ci, w * DW),
                        )
                        i_ph += 1
                        ci += 1
                    T.sync_grid()
                    T.copy(mix, hf)
                    # Four casts can spill a qfloat product before rounding on v79.
                    quantize(hf, xq, sa, amax, D, groups=2)
                    st.run(i_ph, lambda b, rw, rs, k: out_block(b, rw, rs, k, xq, sa, acc, D, xf, x, w * DW))
                    i_ph += 1
                    T.sync_grid()
                    T.copy(x, xf)
                    rms_norm(xf, lambda k, li=li: ffn_norm[li, k], hf, sq, s1, D, eps)
                    quantize(hf, xq, sa, amax, D)
                    if c.is_moe_layer(layer):
                        experts.route(mi, hf)
                        experts.run(streams[mi], w, xq, sa, part)
                        T.sync_grid()
                        combine(x, part, xf, 0, D, K)
                        in_x = False
                        mi += 1
                    else:
                        st.run(i_ph, lambda b, rw, rs, k: glu_block(b, rw, rs, k, xq, sa, acc, D, ga, ff, w * FW))
                        i_ph += 1
                        T.sync_grid()
                        T.copy(ff, ffx)
                        quantize(ffx, ffq, sa, amax, F)
                        st.run(i_ph, lambda b, rw, rs, k: residual_block(b, rw, rs, k, ffq, sa, acc, p_2.cols, p_2.slices, x, w * DW))
                        i_ph += 1
                        T.sync_grid()
                        in_x = True
                        di += 1

            if last:
                if in_x:
                    T.copy(x, xf)
                rms_norm(xf, lambda k: final_norm[k], hf, sq, s1, D, eps)
                quantize(hf, xq, sa, amax, D)
                if tp:
                    raw = T.alloc_shared((1, VW), "float32")
                    proposals = T.alloc_shared((MEMBERS * NW, 4), "float32")
                    merged = T.alloc_global((NW, 4), "float32", scope="global.vtcm")
                    propose(st, i_ph, bx, xq, sa, raw, proposals, pos, sampling, D, V, VW, cooperative, True)
                    T.dma_copy(raw, logits[:, bx * VW : (bx + 1) * VW])
                    T.dma_copy(proposals[bx, :], cand[bx, :])
                    gang_barrier(xs, w, None)
                    finish_gang_head(raw, logits, cand, proposals, merged, w, rank, tokens, scores, t, n_forced, V, max_tokens)
                else:
                    propose(st, i_ph, w, xq, sa, logits, cand, pos, sampling, D, V, VW, cooperative)
                    T.sync_grid()
                    if w == 0:
                        finish_head(cand, tokens, logits, scores, t, n_forced, V, max_tokens)
            elif not tp:
                if w == 0:
                    if in_x:
                        T.copy(x, xv)
                    else:
                        T.copy(xf, xv)
                    T.dma_copy(xv, xs)
                    T.dma_wait()

    if tp:
        return decode
    # The layer split's kernels have no rank.
    params = list(decode.params)
    params.pop(len(BUFFER_ARGS))
    return type(decode)(params, decode.body, decode.ret_type, decode.buffer_map, decode.attrs)
