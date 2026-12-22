"""LFM Q4, FP16 and W8A8 prefill kernels, cache state and continuations."""

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon.runtime.session import lower_kernels

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from engine.weights import bundle  # noqa: E402
from engine.weights import fp16 as convert  # noqa: E402
from engine.kernels.common import kv  # noqa: E402
from engine.kernels.lfm import decode_fp16  # noqa: E402
from engine.kernels.lfm import prefill_fp16  # noqa: E402
from engine.runtime import stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.model.config import CONV, FULL, Config  # noqa: E402
from engine.model.reference import Model  # noqa: E402
from engine.kernels.lfm.prefill_q4 import make_prefill  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from engine.weights.q4 import build_tensors  # noqa: E402
from llm_test_utils import ARCH_COOPERATIVE, DEVICE, FP16_ARCH_COOPERATIVE, FP16_SOURCE_TARGET, STAGES  # noqa: E402
from llm_test_utils import fp16_bundle as fp16_bundle  # noqa: E402
from llm_test_utils import tiny_bundle as tiny_bundle  # noqa: E402


def _assert_prefill_norm_path(source, direct=False):
    if not direct:
        assert re.search(r"\bvoid\* rows =", source)
        assert "tl_crouton_copy" in source
        return
    # Both paths scale FP32 values, round once to FP16 and store a whole
    # physical register into a, with no intermediate row-major buffer.
    assert not re.search(r"\bvoid\* rows =", source)
    stores = [line for line in source.splitlines() if re.search(r"\*\(half(?:32|64)\*\)\(a_w \+", line)]
    # A stored value or row scale may be bound to a register first.
    defined = dict(re.findall(r"^\s*\w+ (\w+) = (.*);$", source, re.M))

    def expanded(line):
        for _ in range(3):
            line = re.sub(r"\b(value\w*|scalar\w*)\b", lambda m: "(" + defined.get(m.group(1), m.group(1)) + ")", line)
        return line

    assert stores and all("nw" in expanded(line) and "ss" in expanded(line) for line in stores), stores
    assert not re.search(r"a_w\[[^\]]*\] =", source)


@pytest.mark.parametrize(("model", "arch", "cooperative"), FP16_ARCH_COOPERATIVE)
def test_fp16_prefill_is_one_loop_over_the_layers(model, arch, cooperative, fp16_bundle):
    c = Config.from_dict(bundle.read_header(fp16_bundle(model))["config"])
    target = {"kind": "hexagon", "mcpu": f"hexagon{arch}"}
    options = {} if cooperative else {"cooperative": False}
    ((_, source, _, _),) = lower_kernels([(prefill_fp16.make_prefill(c, 128, 256, 64, **options), [])], target=target)
    # A loop at run time, whatever the depth; the projections are calls of
    # the HMX GEMM.
    assert source.count(f"for (int32_t layer = 0; layer < {c.layers}; ++layer)") == 1
    assert "tl_hexagon_hmx_gemm<" in source
    assert ("#define TL_HEXAGON_USES_COOPERATIVE 1" in source) is cooperative
    if cooperative:
        assert "tl_cooperative_parallel_for<true>" in source
        assert re.search(r"tl_cooperative_checkpoint\(\w+, tl_dma_async\)", source)
        assert "tl_grid_sync(" not in source
    _assert_prefill_norm_path(source)


@pytest.mark.parametrize("model", ["lfm2", "lfm3"])
@pytest.mark.parametrize("phase", ["decode", "prefill"])
@pytest.mark.parametrize("row_major", [True, False])
def test_fp16_kernels_lower_v73_dma_descriptors(model, phase, row_major, fp16_bundle):
    c = Config.from_dict(bundle.read_header(fp16_bundle(model))["config"])
    options = {"row_major_embedding": row_major}
    kernel = decode_fp16.make_decode(c, 256, 64, **options) if phase == "decode" else prefill_fp16.make_prefill(c, 128, 256, 64, **options)
    ((_, source, _, _),) = lower_kernels([(kernel, [])], target={"kind": "hexagon", "mcpu": "hexagonv73"})
    calls = [line for line in source.splitlines() if "tl_hexagon_dma_async_submit(" in line]
    geometry = [
        tuple(map(int, match.groups()))
        for line in calls
        if (match := re.search(r"\(uint32_t\)(\d+), \(uint32_t\)(\d+), \(uint32_t\)(\d+), \(uint32_t\)(\d+), \d+\)\)", line))
    ]
    assert len(geometry) == len(calls) and calls
    # The embedding is a row of the row-major copy (make_embedding), D fp16,
    # or D / 2 rows of a token's pair from the head's tiles.
    if row_major:
        assert (2 * c.dim, 2 * c.dim, 2 * c.dim, 1) in geometry
    else:
        assert (4, 128, 4, c.dim // 2) in geometry
    for dst_stride, src_stride, width, rows in geometry:
        if rows > 1:
            assert 0 < width <= min(dst_stride, src_stride) <= max(dst_stride, src_stride) <= 65535
            assert rows <= 65535
        else:
            assert rows == 1 and dst_stride == src_stride == width
    assert "tl_hexagon_dma_async_wait(" in source


def _kv_errors(decoder, state, n, rel) -> list:
    """The relative errors of each attention layer's keys and values in the
    device's caches against the reference's, at the positions of [0, n) the
    caches hold: all of them, or a sliding window's ring's."""
    errors = []
    for ai, (k, v, positions) in enumerate(decoder.kv_positions(n)):
        errors += [rel(k, state.k[ai][:, positions]), rel(v, state.v[ai][:, positions])]
    return errors


# The prefill tests' Decoders (512 positions and tokens, 128-row prefill), by
# (model, processes, row-major embedding): one built per configuration and
# shared by the tests that use it. The value of the module-scoped parameter
# groups those tests together, and pytest closes a Decoder before it builds
# the next, so one is open at a time.
PREFILL_DECODERS = [
    pytest.param((*stage.values, row_major), marks=stage.marks, id=f"{row_major}-{stage.values[0]}-{stage.values[1]}")
    for row_major in (True, False)
    for stage in (entry if hasattr(entry, "marks") else pytest.param(*entry) for entry in STAGES)
]
# The Decoder's own choice for the first three stage plans is the row-major
# copy (checked by the test that takes the default).
DEFAULT_PREFILL_DECODERS = [pytest.param(*p.values, marks=p.marks, id=p.id.split("-", 1)[1]) for p in PREFILL_DECODERS[:3]]


@pytest.fixture(scope="module")
def prefill_decoder(request, fp16_bundle):
    model, processes, row_major = request.param
    path = fp16_bundle(model)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stages, "row_major_embedding", lambda *args: row_major)
        decoder = Decoder(path, max_pos=512, max_tokens=512, prefill_rows=128, processes=processes)
    assert decoder.row_major_embedding is row_major
    try:
        yield SimpleNamespace(decoder=decoder, model=model, processes=processes, row_major=row_major, path=path)
    finally:
        decoder.close()


@DEVICE
@pytest.mark.parametrize("prefill_decoder", PREFILL_DECODERS, indirect=True)
def test_fp16_prefill_matches_the_reference(prefill_decoder):
    """The prefill, then the decode, against the reference: the first stage
    embeds from the row-major copy, or from the head's tiles where the copy
    would take a process more (stages.row_major_embedding)."""
    decoder, model, path = prefill_decoder.decoder, prefill_decoder.model, prefill_decoder.path
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    torch.manual_seed(1)
    # The tiny LFM2 ends in a convolution. A final chunk of one token keeps
    # one token from its previous state. The LFM3 runs past its sliding window.
    n = 129 if model == "lfm2" else 200
    prompt = torch.randint(0, c.vocab, (n,))
    assert decoder.row_major_embedding is prefill_decoder.row_major
    decoder.reset()
    decoder.prefill(prompt.tolist())
    state = ref.new_state()
    with torch.no_grad():
        ref.run(prompt, state)

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max()).item()

    errors = _kv_errors(decoder, state, n, rel)
    conv = decoder.conv_states()
    errors += [rel(conv[ci], state.conv[ci]) for ci in range(conv.shape[0])]
    assert max(errors) < 1e-2, errors
    # The decode goes on from the prefilled context.
    with torch.no_grad():
        want = ref.generate(prompt, 8)
    assert decoder.generate(prompt.tolist(), 8) == want


@pytest.mark.parametrize(
    ("pos0", "n", "capacity", "calls"),
    [
        (128, 65, 65, [(1, 128, 65, 1)]),
        (255, 1, 1, [(0, 255, 1, 1)]),
        (120, 136, 136, [(1, 120, 128, 1), (0, 248, 8, 8)]),
    ],
)
def test_fp16_prefill_only_decodes_chunks_that_cross_the_cache_end(pos0, n, capacity, calls):
    from types import SimpleNamespace

    decoder = Decoder.__new__(Decoder)
    decoder.fp16, decoder.max_pos, decoder.max_tokens, decoder.prefill_rows = True, 256, capacity, 128
    decoder.c = SimpleNamespace(vocab=4096)
    writes, actual = [], []
    decoder.tokens = SimpleNamespace(write=lambda ids: writes.extend(ids.tolist()))
    decoder.stages = [SimpleNamespace(prefill=[], decode=[])]
    decoder.seconds = 99.0

    def pipeline(first, args, steps):
        actual.append((first, *args[0], steps))
        decoder.seconds = 1.0

    decoder._pipeline = pipeline
    ids = list(range(n))
    decoder.prefill(ids, pos0)
    assert writes == ids and actual == calls
    assert decoder.last_run_seconds() == len(calls)
    with pytest.raises(AssertionError):
        decoder.prefill([1], decoder.max_pos)
    assert writes == ids and actual == calls


@DEVICE
def test_fp16_incremental_prefill_at_context_end(fp16_bundle):
    path = fp16_bundle("lfm3")
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    seq = torch.randint(c.vocab, (256,), generator=torch.Generator().manual_seed(3))
    # The suffix ends inside the cache but its last physical 128-row chunk
    # would extend beyond it. The final decode consumes the last legal slot.
    with torch.no_grad():
        want, state = ref.prefill(seq)
    decoder = Decoder(path, max_pos=256, max_tokens=256, prefill_rows=128, processes=1)
    try:
        decoder.prefill(seq[:120].tolist())
        decoder.prefill(seq[120:-1].tolist(), 120)
        _, logits = decoder.run(seq[-1:].tolist(), 255, 1, 1)

        def relative(a, b):
            return ((a - b).abs().max() / b.abs().max()).item()

        errors = _kv_errors(decoder, state, len(seq), relative)
        states = decoder.conv_states()
        errors.extend(relative(got, expected) for got, expected in zip(states, state.conv))
        errors.append(relative(logits, want))
        assert all(error < 1e-2 for error in errors), errors
    finally:
        decoder.close()


@DEVICE
@pytest.mark.parametrize("prefill_decoder", DEFAULT_PREFILL_DECODERS, indirect=True)
def test_fp16_prefill_after_decode_steps(prefill_decoder):
    """A chat's second turn: a prefill, decode steps, then a prefill from where
    they stopped. The second prefill's attention reads by DMA the keys and
    values the decode wrote with scalar stores, which the write-through cache
    wrote back as they were written."""
    decoder, path = prefill_decoder.decoder, prefill_decoder.path
    c, w = convert.read_weights(path)
    header = bundle.read_header(path)
    # The configuration a Decoder chooses itself.
    ranges = stages.plan_stages(c, header, decoder.max_pos, prefill_decoder.processes)
    assert stages.row_major_embedding(c, header, decoder.max_pos, ranges) is decoder.row_major_embedding
    ref = convert.DeviceModel(c, w)
    torch.manual_seed(3)
    seq = torch.randint(0, c.vocab, (150,))
    first, steps = 60, 20
    decoder.reset()
    decoder.prefill(seq[:first].tolist())
    decoder.run(seq[first : first + steps].tolist(), first, steps, steps)
    decoder.prefill(seq[first + steps :].tolist(), first + steps)
    state = ref.new_state()
    with torch.no_grad():
        ref.run(seq, state)

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max()).item()

    n = len(seq)
    errors = _kv_errors(decoder, state, n, rel)
    conv = decoder.conv_states()
    errors += [rel(conv[ci], state.conv[ci]) for ci in range(conv.shape[0])]
    assert max(errors) < 1e-2, errors


@DEVICE
def test_fp16_prefill_and_decode_run_past_the_ring(fp16_bundle):
    """The sliding-window layers' caches are rings of 1024 positions
    (kv.ring): a prompt past one, and decode steps after it, read
    the window from the ring."""
    path = fp16_bundle("lfm3")
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    assert kv.ring(c) == 1024
    torch.manual_seed(5)
    n, max_pos = 1300, 2048
    prompt = torch.randint(0, c.vocab, (n,))
    decoder = Decoder(path, max_pos=max_pos, max_tokens=max_pos, prefill_rows=128)
    try:
        decoder.reset()
        decoder.prefill(prompt.tolist())
        state = ref.new_state()
        with torch.no_grad():
            ref.run(prompt, state)

        def rel(a, b):
            return ((a - b).abs().max() / b.abs().max()).item()

        errors = _kv_errors(decoder, state, n, rel)
        assert max(errors) < 1e-2, errors
        with torch.no_grad():
            want = ref.generate(prompt, 8)
        assert decoder.generate(prompt.tolist(), 8) == want
    finally:
        decoder.close()


@DEVICE
def test_fp16_prefill_from_decode_steps_wraps_the_ring(fp16_bundle):
    """A prefill that starts where decode steps stopped, at a position no
    chunk boundary: its first chunk's rows run past the ring's end, and its
    write goes again from the ring's start (prefill_fp16.store_kv)."""
    path = fp16_bundle("lfm3")
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    torch.manual_seed(6)
    seq = torch.randint(0, c.vocab, (1310,))
    first, steps, max_pos = 1000, 10, 2048
    assert (first + steps) % kv.ring(c) + 128 > kv.ring(c)
    decoder = Decoder(path, max_pos=max_pos, max_tokens=max_pos, prefill_rows=128)
    try:
        decoder.reset()
        decoder.prefill(seq[:first].tolist())
        decoder.run(seq[first : first + steps].tolist(), first, steps, steps)
        decoder.prefill(seq[first + steps :].tolist(), first + steps)
        state = ref.new_state()
        with torch.no_grad():
            ref.run(seq, state)

        def rel(a, b):
            return ((a - b).abs().max() / b.abs().max()).item()

        errors = _kv_errors(decoder, state, len(seq), rel)
        assert max(errors) < 1e-2, errors
    finally:
        decoder.close()


@pytest.mark.parametrize(("arch", "cooperative"), ARCH_COOPERATIVE)
def test_prefill_is_one_loop_over_the_layers(tiny_bundle, arch, cooperative):
    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)
    shapes = {k: tuple(v["shape"]) for k, v in header["tensors"].items()}
    target = determine_target({"kind": "hexagon", "mcpu": f"hexagon{arch}"}, return_object=True)
    options = {} if cooperative else {"cooperative": False}
    ((_, source, _, _),) = lower_kernels([(make_prefill(c, shapes, 128, 256, 64, target=target, **options), [])], target=target)
    # A loop at run time, whatever the depth; the projections are calls of
    # the HMX GEMM, and the kernel's own pass configs give it fast math.
    assert source.count(f"for (int32_t layer = 0; layer < {c.layers}; ++layer)") == 1
    assert "tl_hexagon_hmx_gemm_blockscaled<" in source
    assert "tl_hvx_exp2_fast(" in source and "tl_hvx_exp2(" not in source
    assert ("#define TL_HEXAGON_USES_COOPERATIVE 1" in source) is cooperative
    _assert_prefill_norm_path(source)


@DEVICE
def test_prefill_matches_the_reference(tiny_bundle):
    c, _, _, path = tiny_bundle
    ref = BundleModel(path)
    plain = Model(ref.c, ref.w)  # the bundle's weights, fp32 activations
    torch.manual_seed(1)
    n, max_pos = 200, 512  # a chunk of 128 rows and part of another
    prompt = torch.randint(0, c.vocab, (n,))
    La, KVH, HD = len(c.attention_layers), c.kv_heads, c.head_dim
    decoder = Decoder(path, max_pos=max_pos, max_tokens=max_pos, prefill_rows=128, w8a8=False)
    try:
        decoder.reset()
        decoder.prefill(prompt.tolist())
        state = plain.new_state()
        with torch.no_grad():
            plain.run(prompt, state)

        def rel(a, b):
            return ((a - b).abs().max() / b.abs().max()).item()

        k = torch.frombuffer(bytearray(decoder.kv_k.read()), dtype=torch.float32).view(La, KVH, max_pos, HD)
        v = torch.frombuffer(bytearray(decoder.kv_v.read()), dtype=torch.float32).view(La, KVH, max_pos, HD)
        conv = torch.frombuffer(bytearray(decoder.conv_state.read()), dtype=torch.float32).view(-1, 2, c.dim)
        for ai in range(La):
            assert rel(k[ai, :, :n], state.k[ai]) < 5e-3 and rel(v[ai, :, :n], state.v[ai]) < 5e-3
        for ci in range(conv.shape[0]):
            assert rel(conv[ci], state.conv[ci]) < 5e-3
        # The decode goes on from the prefilled context.
        with torch.no_grad():
            want = ref.generate(prompt, 8)
        assert decoder.generate(prompt.tolist(), 8) == want
    finally:
        decoder.close()


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("arch,dim", [(None, 2048), (73, 2048), (75, 2048), (79, 2048), (81, 2048), (79, 1024)])
def test_prefill_normalization_uses_explicit_target_and_qualified_width(fp16, arch, dim, monkeypatch):
    # Factory defaults never derive optimization eligibility from the process
    # environment. Only the explicit compilation target enables the large map.
    monkeypatch.setenv("HEXAGON_DSP_ARCH", "v79")
    c = Config(vocab=4096, dim=dim, ff=2048, heads=dim // 64, kv_heads=8, head_dim=64, layer_types=(CONV, FULL, CONV))
    target = None if arch is None else determine_target({"kind": "hexagon", "mcpu": f"hexagonv{arch}"}, return_object=True)
    if fp16:
        kernel = prefill_fp16.make_prefill(c, 128, 256, 64, target=target)
    else:
        shapes = {
            "conv.in_proj": (2, 1, 3 * dim, dim),
            "attn.qkv": (1, 1, dim + 1024, dim),
            "out_proj": (3, 1, dim, dim),
            "ffn.w13": (3, 1, 4096, dim),
            "ffn.w2": (3, 1, dim, 2048),
        }
        kernel = make_prefill(c, shapes, 128, 256, 64, target=target)
    compile_target = target if target is not None else FP16_SOURCE_TARGET
    ((_, source, _, _),) = lower_kernels([(kernel, [])], target=compile_target)
    _assert_prefill_norm_path(source, direct=arch == 79 and dim >= 2048)


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("capability", ["width", "aligned_only"])
def test_prefill_factory_keeps_staging_for_unqualified_vector_capability(fp16, capability):
    c = Config(vocab=4096, dim=2048, ff=2048, heads=32, kv_heads=8, head_dim=64, layer_types=(CONV, FULL, CONV))
    attrs = {"kind": "hexagon", "mcpu": "hexagonv79"}
    if capability == "width":
        attrs.update(min_vector_bits=512, max_vector_bits=512)
    else:
        attrs["supports_unaligned_vector_access"] = False
    target = tvm.target.Target(attrs)
    if fp16:
        original = prefill_fp16.make_prefill(c, 128, 256, 64)
        candidate = prefill_fp16.make_prefill(c, 128, 256, 64, target=target)
    else:
        shapes = {
            "conv.in_proj": (2, 1, 6144, 2048),
            "attn.qkv": (1, 1, 3072, 2048),
            "out_proj": (3, 1, 2048, 2048),
            "ffn.w13": (3, 1, 4096, 2048),
            "ffn.w2": (3, 1, 2048, 2048),
        }
        original = make_prefill(c, shapes, 128, 256, 64)
        candidate = make_prefill(c, shapes, 128, 256, 64, target=target)
    tvm.ir.assert_structural_equal(original, candidate)


def test_token_batch_projection_integer_rounding():
    import numpy as np
    from engine.weights.evaluate import PrefillProjection
    from engine.weights.w8a8 import quantize_rows

    # Positive and negative half-ties, a zero row and a different scale in part two.
    a = torch.tensor([[127.0, 0.5, -0.5, -127.0], [0.0] * 4])
    q, scale = quantize_rows(a.numpy())
    np.testing.assert_array_equal(q, [[255, 129, 127, 1], [128] * 4])
    weights = torch.tensor([[[127, 1, 2, -128], [-127, 1, -1, 0]]] * 2, dtype=torch.int8)
    shifts = torch.tensor([[1, 3], [3, 0]])
    sw = torch.tensor([[0.5, 0.25], [2.0, 1.0]])
    proj = PrefillProjection(weights, sw, "ffn.w2", packed_q4=(None, None), shifts=shifts)
    residual = torch.full((2, 2), 3.0)
    got = proj.linear(torch.cat((a, 2 * a), -1), residual=residual)
    dot = (torch.from_numpy(q).long() - 128) @ weights[0].long().T
    want = torch.zeros_like(residual)
    for i in range(2):
        step = 2 ** shifts[i]
        codes = torch.div(dot + step // 2, step, rounding_mode="floor").short()
        want = want + codes.float() * torch.from_numpy(scale) * (i + 1) * (sw[i] * step)
    torch.testing.assert_close(got, residual + want, rtol=0, atol=0)

    # Adding these two half-ulp contributions separately would lose both.
    ones = torch.ones((2, 1, 1), dtype=torch.int8)
    split = PrefillProjection(ones, torch.ones(2, 1), "ffn.w2", packed_q4=(None, None), shifts=torch.zeros(2, 1, dtype=torch.int32))
    large = torch.tensor([[2**24]], dtype=torch.float32)
    torch.testing.assert_close(split.linear(torch.ones(1, 2), residual=large), large + 2, rtol=0, atol=0)


@pytest.mark.parametrize("n,count", [(511, 1), (512, 1), (513, 2), (1023, 2), (1024, 1), (1025, 2), (2049, 3)])
def test_token_batch_adaptive_profile(n, count):
    from types import SimpleNamespace

    from engine.kernels.common.profile_prefill import COUNTERS, PHASES, PROFILE_WORDS, profile_batches

    decoder = Decoder.__new__(Decoder)
    decoder.adaptive_prefill = decoder.profile_prefill = True
    decoder.prefill_rows = 1024
    decoder.profile_shape = (profile_batches(n, 1024, True), 2, 3, PROFILE_WORDS)
    words = torch.arange(math.prod(decoder.profile_shape), dtype=torch.int64).view(decoder.profile_shape)
    decoder.phase_times = SimpleNamespace(read=lambda size: words.numpy().tobytes()[:size])
    phases, totals = decoder.prefill_profile(n, details=True)
    assert decoder.profile_shape[0] >= count and phases.shape == (count, 2, 3, len(PHASES))
    assert torch.all(phases == 1)
    torch.testing.assert_close(totals.flatten(-2), words[:count, ..., len(PHASES) + 1 :])
    assert totals.shape[-1] == len(COUNTERS)


def _inline_outlined(src):
    """The kernel source with each outlined function's body in place of its call."""
    pattern = re.compile(
        r"^static __attribute__\(\(noinline\)\) (?:TL_HEXAGON_IEEE_ARITHMETIC )?void (\w+)\(.*?\) \{\n(.*?)^\}\n", re.M | re.S
    )
    bodies = {m.group(1): m.group(2) for m in pattern.finditer(src)}
    src = pattern.sub("", src)
    for name, body in bodies.items():
        src, count = re.subn(rf"\b{name}\([^;]*\);", lambda _, body=body: body, src)
        assert count == 1, name
    return src


@pytest.mark.parametrize("rows,workers,profile", [(128, 6, False), (128, 6, True), (1024, 1, True)])
def test_token_batch_prefill_lowering(tiny_bundle, rows, workers, profile):
    from engine.kernels import make_prefill as token_batch

    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)
    shapes = {k: tuple(t["shape"]) for k, t in header["tensors"].items()}
    capacity = max(rows, 256)
    kernel = token_batch(c, shapes, rows, capacity, capacity, workers=workers, adaptive=rows == 1024, profile=profile)
    ((_, src, _, _),) = lower_kernels([(kernel, [])], target=FP16_SOURCE_TARGET)
    # The order checks below read the program in order: the outlined nests
    # (hexagon.outline) in place of their calls.
    src = _inline_outlined(src)
    # The second weight panel and residual DMA use one independent grid root.
    assert "tl_exclusive(shared_projection)" in src
    for buf in ("up_weight", "xcol"):
        assert re.search(rf"void\* {buf} = [^;]*projection", src)
    for buf in ("staging", "up", "codes"):
        assert f"void* {buf} = tl_exclusive(" in src
    assert src.count("tl_hexagon_hmx_gemm_int_requant<") == 6
    assert re.search(r"tl_hexagon_hmx_gemm_int_requant<[^;]+;\s+tl_hexagon_hmx_gemm_int_requant<", src)
    assert "tl_hexagon_hmx_gemm_int<" not in src
    assert "tl_hvx_sigmoid_fast(" in src
    assert "tl_hexagon_dma_async_wait(tl_dma_async, 1)" in src
    # In the FFN, each hidden write collects two 64-row maps.
    ffn = src.rsplit("tl_hvx_sigmoid_fast(", 1)[1]
    assert f"(uint32_t){max(c.ff, c.dim) * 2}, (uint32_t)128, (uint32_t)128, (uint32_t)128, 4)" in ffn
    # Whole-column strided reads and writes at each supported batch span.
    width = 64 * 4
    for dst_stride, src_stride, direction in [(width, c.dim * 4, 3), (c.dim * 4, width, 4)]:
        for extent in (128, 512, 1024) if rows == 1024 else (128,):
            descriptor = f"(uint32_t){dst_stride}, (uint32_t){src_stride}, (uint32_t){width}, (uint32_t){extent}, {direction})"
            assert descriptor in src
            if extent <= 512:
                assert descriptor in ffn
    if rows == 1024:
        # The next panel and scales may stay pending in both schedules. A
        # second residual input can stay pending when two short columns fit.
        for pending in (2, 3):
            assert f"tl_hexagon_dma_async_wait(tl_dma_async, {pending})" in src
    # A worker fetches its first down panel while its last gate/up tiles run.
    assert "(int8_t*)w2_w_w + " in src.rsplit("tl_hvx_sigmoid_fast(", 1)[0]
    # Down leaves each residual writeback in flight behind the next column;
    # only the barrier after the last column drains it.
    store = f"(uint32_t){c.dim * 4}, (uint32_t){width}, (uint32_t){width}, "
    after = ffn.rsplit(store, 1)[1]
    after = after[: after.index("tl_cooperative_checkpoint(")]
    assert after.count("tl_hexagon_dma_async_wait(") == 1
    assert "}" not in after.split("tl_hexagon_dma_async_wait(tl_dma_async, 0)")[1]
    assert "double" not in src
    if profile:
        assert src.count("HAP_perf_get_pcycles()") > 9
    else:
        assert "HAP_perf_get_pcycles()" not in src


@DEVICE
@pytest.mark.parametrize("rows", [128, 1024])
def test_token_batch_prefill_state_and_continuation(tiny_bundle, rows, tmp_path, monkeypatch):
    from engine.weights import q4 as quantize
    from engine.kernels.common.profile_prefill import COUNTERS, PHASES
    from tilelang.hexagon.target import hexagon_arch

    c, weights, codes, path = tiny_bundle
    capacity = rows + 128
    if rows == 1024:
        # Both down row slabs must consume all K slices before the residual write.
        monkeypatch.setattr(quantize, "SLICE", c.dim)
        tensors, meta = build_tensors(c, weights, codes)
        path = str(tmp_path / "sliced.bundle")
        bundle.write(path, c.to_dict(), tensors, meta)
    arch = hexagon_arch(determine_target("hexagon", return_object=True))
    ref = BundleModel(path, token_batch=True, arch=arch)
    rng = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, c.vocab, (rows + 1,), generator=rng)
    # Enter prefill from decode with a non-aligned cache prefix. One row of
    # batch two must advance the three-tap convolution by exactly one.
    prefix = [11, 23, 19]
    state = ref.new_state()
    for token in prefix:
        ref.decode(token, state)
    h0 = ref.run(prompt[:rows], state)
    h1 = ref.run(prompt[rows:], state)
    pos = state.pos
    k = torch.stack(state.k)
    v = torch.stack(state.v)
    conv = torch.stack(state.conv)
    continuation = [333]
    for _ in range(4):
        continuation.append(int(ref.decode(continuation[-1], state).argmax()))

    def compare(got, want, tolerance):
        error = (got - want).abs().amax()
        assert error <= tolerance * want.abs().amax().clamp_min(1e-8), float(error)

    decoder = Decoder(path, max_pos=capacity, max_tokens=capacity, prefill_rows=rows, profile_prefill=True)
    try:
        assert decoder.w8a8 and decoder.prefill_workers == decoder.session.worker_capacity

        def hidden(rows):
            return torch.frombuffer(bytearray(decoder.batch_x.read(rows * c.dim * 4)), dtype=torch.float32).reshape(rows, c.dim)

        for split in (False, True):
            decoder.reset()
            decoder.run(prefix, 0, len(prefix), len(prefix))
            previous = [buf.read() for buf in (decoder.kv_k, decoder.kv_v)]
            if split:
                decoder.prefill(prompt[:rows].tolist(), len(prefix))
                compare(hidden(rows), h0, 0.06)
                decoder.prefill(prompt[rows:].tolist(), len(prefix) + rows)
            else:
                decoder.prefill(prompt.tolist(), len(prefix))
            phases, counters = decoder.prefill_profile(1 if split else len(prompt), details=True)
            assert phases.shape[:3] == (1 if split else 2, c.layers, decoder.prefill_workers)
            assert (phases > 0).all()
            for phase, counter in (("operator norm", "quantize"), ("gate/up", "GEMM"), ("down + residual", "prepare")):
                assert (counters[..., PHASES.index(phase), COUNTERS.index(counter)].sum(dim=2) > 0).all()
            gate = counters[:, :, :, PHASES.index("gate/up")].sum(dim=2)
            for i, valid in enumerate([1] if split else [rows, 1]):
                chunks = gate[i, :, COUNTERS.index("FP16 chunks")] + gate[i, :, COUNTERS.index("FP32 chunks")]
                assert (chunks == ((valid + 127) // 128) * 2 * (c.ff // 64)).all()
                if valid == 1:
                    assert (gate[i, :, COUNTERS.index("FP16 chunks")] == 0).all()
            assert (gate[..., COUNTERS.index("hidden submit")] > 0).all()
            assert (gate[..., COUNTERS.index("hidden peak")] == 0).all()
            down = counters[..., PHASES.index("down + residual"), COUNTERS.index("hidden peak")].sum(dim=2)
            assert (down > 0).all()
            flash = counters[:, list(c.attention_layers), :, PHASES.index("attention")].sum(dim=2)
            for name in ("QK GEMM", "softmax", "PV GEMM", "attention wait"):
                assert (flash[..., COUNTERS.index(name)] > 0).all()
            compare(hidden(1), h1, 0.06)
            for buf, expected, before in zip((decoder.kv_k, decoder.kv_v), (k, v), previous):
                actual = torch.frombuffer(bytearray(buf.read()), dtype=torch.float32).view(
                    len(c.attention_layers), c.kv_heads, capacity, 64
                )
                original = torch.frombuffer(bytearray(before), dtype=torch.float32).view_as(actual)
                assert torch.equal(actual[:, :, : len(prefix)], original[:, :, : len(prefix)])
                assert torch.equal(actual[:, :, pos:], original[:, :, pos:])
                compare(actual[:, :, :pos], expected, 0.035)
            actual = torch.frombuffer(bytearray(decoder.conv_state.read()), dtype=torch.float32).view_as(conv)
            for got, want in zip(actual, conv):
                compare(got, want, 0.04)
            got, _ = decoder.run(continuation[:1], pos, 4, 1)
            assert got == continuation
    finally:
        decoder.close()
