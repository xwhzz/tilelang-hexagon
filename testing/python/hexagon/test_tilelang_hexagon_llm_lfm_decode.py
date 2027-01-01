"""LFM2 and LFM3 decode, sampling and generation on tiny models."""

import os
import sys
from pathlib import Path

import pytest
import torch

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.config import device_serial, hlos, remote_dir
from tilelang.hexagon.runtime.device import AdbConnection
from tilelang.hexagon.runtime.linux_runtime import LinuxConnection

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from engine.weights import bundle  # noqa: E402
from engine.weights import fp16 as convert  # noqa: E402
from engine.kernels.lfm import decode_fp16  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.kernels.common.sampling import add_gumbel  # noqa: E402
from engine.kernels import make_decode  # noqa: E402
from engine.model.config import Config  # noqa: E402
from engine.weights.evaluate import BundleModel  # noqa: E402
from llm_test_utils import ARCH_COOPERATIVE, DEVICE, FP16_ARCH_COOPERATIVE, MULTI_PROCESS, STAGES  # noqa: E402
from llm_test_utils import fp16_bundle as fp16_bundle  # noqa: E402
from llm_test_utils import gptq_bundle as gptq_bundle  # noqa: E402
from llm_test_utils import tiny_bundle as tiny_bundle  # noqa: E402


@pytest.mark.parametrize(("arch", "cooperative"), ARCH_COOPERATIVE)
def test_decode_is_one_cycle_of_phases(tiny_bundle, arch, cooperative):
    c, _, _, path = tiny_bundle
    header = bundle.read_header(path)
    shapes = {k: tuple(v["shape"]) for k, v in header["tensors"].items()}
    target = determine_target({"kind": "hexagon", "mcpu": f"hexagon{arch}"}, return_object=True)
    # Exercise the production default as well as the explicit ordinary opt-out.
    options = {} if cooperative else {"cooperative": False}
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
        art = tilelang.lower(
            make_decode(c, shapes, 256, 64, **options), target=target, enable_host_codegen=False, enable_device_compile=False
        )
    source = art.kernel_source
    if cooperative:
        assert "#define TL_HEXAGON_USES_COOPERATIVE 1" in source
        assert "tl_cooperative_parallel_for<false>" in source
        assert source.count("tl_cooperative_checkpoint(") > 4 * c.layers + 1
        assert "tl_cooperative_dma_scope<decltype(tl_dma_async)>" in source
    else:
        # Four barriers a layer and one after the head; the GEMVs are calls.
        assert source.count("tl_grid_sync(") == 4 * c.layers + 1
        assert "TL_HEXAGON_USES_COOPERATIVE" not in source
    assert "tl_hvx_gemm_int_scaled<" in source


def _reference(model, tokens, n, n_forced):
    """The tokens of n greedy steps from tokens[:n_forced], the last step's
    logits, and the log-probabilities of the forced next tokens."""
    state = model.new_state()
    out, logits, scores = list(tokens[:n_forced]), None, []
    for t in range(n):
        logits = model.logits(model.run(torch.tensor([out[t]]), state)[-1])
        if t + 1 >= n_forced:
            out.append(int(logits.argmax()))
        else:
            scores.append(torch.log_softmax(logits.double(), -1)[out[t + 1]].item())
    return out, logits, scores


@DEVICE
def test_decode_matches_the_reference(tiny_bundle):
    _check_decode(tiny_bundle[-1], [1, 523, 77, 1999, 3001, 12, 8, 4000], 8)


@DEVICE
def test_gptq_decode_matches_the_reference(gptq_bundle):
    _check_decode(gptq_bundle[-1], [1, 523], 1, prefill_rows=None)


def _check_decode(path, prompt, new_tokens, *, prefill_rows="auto"):
    n_forced, n = len(prompt), len(prompt) + new_tokens - 1
    with torch.no_grad():
        ref_tokens, ref_logits, ref_scores = _reference(BundleModel(path), prompt, n, n_forced)
    decoder = Decoder(path, max_pos=256, max_tokens=64, prefill_rows=prefill_rows, w8a8=False)
    try:
        for _ in range(2):  # the second call starts over from reset state
            decoder.reset()
            tokens, logits = decoder.run(prompt, 0, n, n_forced)
            assert tokens == ref_tokens
            torch.testing.assert_close(logits, ref_logits, rtol=1e-3, atol=1e-3 * ref_logits.abs().max().item())
        # The log-probabilities of the prompt's tokens, every one forced.
        scores = decoder.score(prompt)
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(ref_scores), rtol=1e-3, atol=1e-3)
    finally:
        decoder.close()


@DEVICE
@pytest.mark.parametrize("model", ["quantized", "lfm3"])
def test_generation_with_short_token_buffer_matches_single_steps(model, tiny_bundle, fp16_bundle):
    path = tiny_bundle[-1] if model == "quantized" else fp16_bundle(model)
    decoder = Decoder(path, max_pos=256, max_tokens=8, prefill_rows=None)
    prompt = [1, 523, 77, 1999, 3001, 12, 8, 4000, 5, 93, 78]
    try:
        for temperature in (0, 0.8):
            decoder.reset()
            for pos, token in enumerate(prompt[:-1]):
                decoder.run([token, prompt[pos + 1]], pos, 1, 2, temperature, 17)
            expected, token = [], prompt[-1]
            for pos in range(len(prompt) - 1, len(prompt) - 1 + 15):
                out, _ = decoder.run([token], pos, 1, 1, temperature, 17)
                token = out[-1]
                expected.append(token)
            assert decoder.generate(prompt, 15, temperature, 17) == expected

        # Stop inside the first chunk, then append a turn longer than scratch.
        # The saved convolution state precedes prompt[-1]. The reused suffix
        # and sampled continuation must agree with a seeded full replay.
        first = next(decoder.stream(prompt, 10, 0.8, 17, chunk=5, reuse=True))
        second = prompt + [first[0], (first[1] + 1) % decoder.c.vocab] + prompt[:8]
        timings = []
        actual = [t for part in decoder.stream(second, 15, 0.8, 17, timings=timings, reuse=True) for t in part]
        assert sum(steps for _, steps, _ in timings) == len(second) - len(prompt) + 15
        assert actual == decoder.generate(second, 15, 0.8, 17)
    finally:
        decoder.close()


@DEVICE
def test_sampling_seed_bits_and_highest_bin():
    # At seed 26, position 0, the hash of vocabulary index 118408 ends
    # in the highest bin. Its fp32 midpoint rounds to 1 before clamping.
    @T.prim_func
    def sample(scores: T.Tensor((1, 32), "float32"), seed: T.int32):
        with T.Kernel(1):
            hx = T.alloc_shared((1, 32), "uint32")
            hy = T.alloc_shared((1, 32), "uint32")
            add_gumbel(scores, T.float32(1), seed, 0, 118400, hx, hy)

    kernel = tilelang.compile(sample, target="hexagon")
    try:

        def noise(seed):
            scores = torch.zeros((1, 32))
            kernel(scores, seed)
            return scores

        scores = noise(26)
        assert scores.isfinite().all()
        expected = -torch.log(-torch.log(torch.tensor(1.0 - 2.0**-24)))
        torch.testing.assert_close(scores[0, 8], expected)
        for bit in range(16, 24):
            assert not torch.equal(noise(26 | (1 << bit)), scores)
        maximum = (1 << 24) - 1
        assert torch.equal(noise(maximum), noise(maximum))
    finally:
        kernel.adapter.close()


@DEVICE
def test_decode_samples_at_a_temperature(tiny_bundle):
    _, _, _, path = tiny_bundle
    prompt = [1, 523, 77, 1999, 3001, 12, 8, 4000]
    decoder = Decoder(path, max_pos=256, max_tokens=64, w8a8=False)
    try:
        greedy = decoder.generate(prompt, 12)
        # Near zero, the noise cannot move the argmax.
        assert decoder.generate(prompt, 12, temperature=1e-6, seed=5) == greedy
        a = decoder.generate(prompt, 12, temperature=1.0, seed=1)
        assert decoder.generate(prompt, 12, temperature=1.0, seed=1) == a
        assert decoder.generate(prompt, 12, temperature=1.0, seed=2) != a
        assert decoder.generate(prompt, 12, temperature=1.0, seed=1 + (1 << 16)) != a
        # A stream of decode calls gives the tokens of one call.
        assert [t for part in decoder.stream(prompt, 12, temperature=1.0, seed=1, chunk=5) for t in part] == a
    finally:
        decoder.close()


@DEVICE
def test_a_decoder_reads_its_bundle_on_the_device(tiny_bundle, tmp_path):
    """Header-only metadata selects normal-scale prefill before device decode."""
    _, _, _, path = tiny_bundle
    head = tmp_path / "head.bundle"
    with open(path, "rb") as f:
        head.write_bytes(f.read(bundle.read_header(path)["data_offset"]))
    assert bundle.has_normal_scales(str(head), bundle.read_header(str(head)))
    connection_cls = LinuxConnection if hlos() == "linux" else AdbConnection
    connection = connection_cls(serial=device_serial(), workdir=f"{remote_dir(hlos())}/test_lfm_{os.getpid()}_{tmp_path.name}")
    prompt = [1, 523, 77, 1999, 3001, 12, 8, 4000]
    with torch.no_grad():
        want = BundleModel(path).generate(torch.tensor(prompt), 8)
    try:
        on_device = connection.push(path, "weights.bundle")
        on_device_head = connection.push(str(head), "header.bundle")
        decoder = Decoder(str(head), on_device, max_pos=256, max_tokens=256, prefill_rows=128, w8a8=False)
        try:
            assert decoder.generate(prompt, 8) == want
            with pytest.raises(ValueError, match="ends inside"):
                bundle.load(decoder.session, str(head), on_device_head)
        finally:
            decoder.close()
    finally:
        connection.cleanup()


@pytest.mark.parametrize(("model", "arch", "cooperative"), FP16_ARCH_COOPERATIVE)
def test_fp16_decode_is_one_step_of_phases(model, arch, cooperative, fp16_bundle):
    c = Config.from_dict(bundle.read_header(fp16_bundle(model))["config"])
    target = determine_target({"kind": "hexagon", "mcpu": f"hexagon{arch}"}, return_object=True)
    options = {} if cooperative else {"cooperative": False}
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
        art = tilelang.lower(
            decode_fp16.make_decode(c, 256, 64, **options), target=target, enable_host_codegen=False, enable_device_compile=False
        )
    source = art.kernel_source
    if cooperative:
        assert "tl_cooperative_parallel_for<false>" in source
        assert source.count("tl_cooperative_checkpoint(") > 4 * c.layers + 1
        assert "tl_cooperative_dma_scope<decltype(tl_dma_async)>" in source
        assert "tl_grid_sync(" not in source
    else:
        assert source.count("tl_grid_sync(") == 4 * c.layers + 1
        assert "TL_HEXAGON_USES_COOPERATIVE" not in source
    assert "tl_hvx_gemm_weight<" in source


@DEVICE
@pytest.mark.parametrize(("model", "processes"), STAGES)
def test_fp16_decode_matches_the_reference(model, processes, fp16_bundle):
    path = fp16_bundle(model)
    c, w = convert.read_weights(path)
    ref = convert.DeviceModel(c, w)
    torch.manual_seed(2)
    # Past the tiny LFM3's sliding window of 48 positions.
    prompt = torch.randint(0, c.vocab, (60,)).tolist()
    n_forced, n = len(prompt), len(prompt) + 8 - 1
    with torch.no_grad():
        ref_tokens, ref_logits, ref_scores = _reference(ref, prompt, n, n_forced)
    decoder = Decoder(path, max_pos=256, max_tokens=128, processes=processes)
    assert len(decoder.stages) == processes
    try:
        tokens, logits = decoder.run(prompt, 0, n, n_forced)
        assert tokens == ref_tokens
        torch.testing.assert_close(logits, ref_logits, rtol=0, atol=2e-3 * ref_logits.abs().max().item())
        # The log-probabilities of the prompt's tokens, every one forced.
        scores = decoder.score(prompt)
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(ref_scores), rtol=2e-3, atol=2e-3)
    finally:
        decoder.close()


@DEVICE
@pytest.mark.parametrize(
    ("processes", "blocks"), [(1, None), (1, 32), pytest.param(2, None, marks=MULTI_PROCESS), pytest.param(2, 32, marks=MULTI_PROCESS)]
)
def test_fp16_embedding_is_the_head_row_major(processes, blocks, fp16_bundle, monkeypatch):
    """The Decoder writes the embedding row-major from the head's tiles
    (decode_fp16.make_embedding): from the head the first process maps, or
    from the bundle a part at a time; in one call, or (`blocks`) several."""
    if blocks is not None:
        monkeypatch.setattr(decode_fp16, "embedding_blocks", lambda c: blocks)
    path = fp16_bundle("lfm3")
    c, w = convert.read_weights(path)
    decoder = Decoder(path, max_pos=256, max_tokens=128, prefill_rows=None, processes=processes)
    try:
        assert len(decoder.stages) == processes
        rows = torch.frombuffer(bytearray(decoder.embedding.read()), dtype=torch.float16).view(c.vocab, c.dim)
        assert torch.equal(rows, w["model.embed_tokens.weight"].half())
    finally:
        decoder.close()


@DEVICE
@pytest.mark.parametrize("model,processes", [("quantized", 1), ("default", 1), ("lfm2", 1), pytest.param("lfm3", 2, marks=MULTI_PROCESS)])
def test_chat_continuation_matches_full_replay(model, processes, tiny_bundle, fp16_bundle):
    # "quantized" opts the Q4 bundle out of W8A8 for the 4-bit prefill;
    # "default" runs its default, the W8A8 prefill on the device's workers.
    path = tiny_bundle[-1] if model in ("quantized", "default") else fp16_bundle(model)
    w8a8 = None if model == "default" else False
    decoder = Decoder(path, max_pos=512, max_tokens=256, prefill_rows=128, processes=processes, w8a8=w8a8)
    first = list(range(24, 84))
    try:
        assert decoder.w8a8 == (model == "default")
        predictions = next(decoder.stream(first, 16, chunk=8, reuse=True))
        # Treat the second returned ID as EOS. The remaining IDs in the
        # result still advanced the resident state despite the caller's break.
        second = first + predictions[:1] + [(predictions[1] + 1) % decoder.c.vocab, 53, 77]
        timings = []
        (actual,) = decoder.stream(second, 1, reuse=True, timings=timings)
        logits = torch.frombuffer(bytearray(decoder.logits.read()), dtype=torch.float32)
        assert timings[0][:2] == ("prefill", len(second) - len(first))
        # At a chunk boundary the whole consumed prefix matches. Only the
        # prediction and the next user input still need to run.
        third = second + actual + [55, 79]
        timings.clear()
        (third_token,) = decoder.stream(third, 1, reuse=True, timings=timings)
        third_logits = torch.frombuffer(bytearray(decoder.logits.read()), dtype=torch.float32)
        assert timings[0][:2] == ("prefill", 2)
        for prompt, token, actual_logits in ((second, actual, logits), (third, third_token, third_logits)):
            (expected,) = decoder.stream(prompt, 1)
            reference = torch.frombuffer(bytearray(decoder.logits.read()), dtype=torch.float32)
            assert token == expected
            # Resumed, the predictions' state comes from the decode; replayed,
            # from the prefill. The 4-bit prefill matches the decode to 4.3e-3,
            # W8A8 only to its activation quantization (3.2% of the largest
            # logit measured on v79; the token-batch test allows 6%).
            tolerance = 0.06 if decoder.w8a8 else 0.01
            torch.testing.assert_close(actual_logits, reference, rtol=0, atol=tolerance * reference.abs().max().item())
    finally:
        decoder.close()
