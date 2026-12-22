"""FP16 LFM stage planning, embedding placement and multi-process execution."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon.runtime.session import lower_kernels

LFM = Path(__file__).resolve().parents[3] / "examples/hexagon/llm"
sys.path.insert(0, str(LFM))
from engine.weights import bundle  # noqa: E402
from engine.kernels.common import kv, rope as rotary  # noqa: E402
from engine.kernels.lfm import decode_fp16  # noqa: E402
from engine.kernels.lfm import prefill_fp16  # noqa: E402
from engine.runtime import stages  # noqa: E402
from engine.runtime.decoder import Decoder  # noqa: E402
from engine.model.config import Config  # noqa: E402
from llm_test_utils import DEVICE, FP16_SOURCE_TARGET, MULTI_PROCESS  # noqa: E402
from llm_test_utils import fp16_bundle as fp16_bundle  # noqa: E402


def test_fp16_stage_plan_includes_placeholders_scratch_and_embedding_part(fp16_bundle, monkeypatch):
    header = bundle.read_header(fp16_bundle("lfm2"))
    c = Config.from_dict(header["config"])
    parts, plan, row_major = stages.plan_fp16(c, header, 512, 3, 64, 128)
    assert row_major
    assert [(s.layers, s.process, s.first, s.last) for s in parts] == [
        (range(1), 0, True, False),
        (range(1, 2), 1, False, False),
        (range(2, 3), 2, False, True),
    ]
    b = plan.buffers
    assert b["stops"].processes == [2] and b["stops"].nbytes == 32
    assert plan.schedule_bytes == 65536
    assert b["embed"].processes == [0] and b["head"].processes == [2]
    assert b["cos"].processes == b["sin"].processes == [1]
    assert b["xs"].processes is b["x"].processes is None
    assert b[0, "head"].nbytes == 4096 and b[1, "embed"].nbytes == 64
    assert b[0, "kv_k"].nbytes == c.kv_heads * kv.EMPTY_ROWS * c.head_dim * 2
    assert b[1, "qs"].nbytes == 128 * c.heads * c.head_dim * 2
    assert b[1, "conv"].fill is None and b[0, "conv"].fill is not None
    assert b[1, "conv"].nbytes == bundle.part_nbytes(header, "conv", 1)
    assert plan.temporary == [decode_fp16.embedding_blocks(c) * 32 * c.dim * 2, 0, 0]
    assert all(b[i, "scratch", j].processes == [i] for i in range(3) for j in range(5))

    # Only real stack slices get initializers. A conv index counts conv layers.
    session = Mock()
    session.buffer.side_effect = lambda n, procs: Mock(nbytes=n)
    load = Mock()
    monkeypatch.setattr(bundle, "load_part", load)
    bufs = plan.allocate(session, "local", "remote")
    assert [buf.nbytes for buf in bufs.values()] == sorted((buf.nbytes for buf in b.values()), reverse=True)
    load.assert_any_call(bufs[2, "conv"], "local", header, "conv", 1, 1, "remote")
    load.assert_any_call(bufs[1, "attn.qkv"], "local", header, "attn.qkv", 0, 1, "remote")
    assert all(call.args[0] is not bufs[1, "conv"] for call in load.call_args_list)
    assert bufs[1, "kinds"].write.call_args.args[0].tolist() == prefill_fp16.kinds_table(c, 512, range(1, 2))


@pytest.mark.parametrize(("arch", "budget"), [("v73", 3584), ("v79", 3960)])
def test_fp16_target_mapping_limit(fp16_bundle, arch, budget):
    header = bundle.read_header(fp16_bundle("lfm3"))
    c = Config.from_dict(header["config"])
    _, plan, _ = stages.plan_fp16(c, header, 512, 2, 64, 128, target={"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    assert plan.budget == budget << 20
    assert plan.turn_bytes == plan.page_size == 4096


def test_fp16_planning_falls_back_before_opening_a_session(fp16_bundle, monkeypatch):
    from tilelang.hexagon.runtime.session import Session

    path = fp16_bundle("lfm3")
    header = bundle.read_header(path)
    c = Config.from_dict(header["config"])
    _, plan, row_major = stages.plan_fp16(c, header, 512, 1, 64, 128)
    assert row_major
    # A process can drop the copy, then split only if the tiled head also fails.
    minimum = plan.check()[0] - stages.embedding_nbytes(c)
    assert minimum > stages.stage_bytes(c, header, 512, range(c.layers))
    monkeypatch.setattr(stages, "PROCESS_BUDGET", minimum)
    parts, plan, row_major = stages.plan_fp16(c, header, 512, "auto", 64, 128)
    assert len(parts) == 1 and not row_major and "embed" not in plan.buffers
    monkeypatch.setattr(stages, "PROCESS_BUDGET", minimum - 1)
    assert len(stages.plan_fp16(c, header, 512, "auto", 64, 128)[0]) == 2

    def unexpected(*args, **kwargs):
        pytest.fail("over-budget placement reached session startup or table creation")

    monkeypatch.setattr(Session, "__init__", unexpected)
    monkeypatch.setattr(rotary, "rope_tables", unexpected)
    with pytest.raises(ValueError, match="process 0 needs .* including scratch"):
        Decoder(path, max_pos=512, max_tokens=64, prefill_rows=128, processes=1)


def test_fp16_stage_setup_closes_the_session_on_mapping_failure(fp16_bundle, monkeypatch):
    import tilelang.hexagon.runtime.session as runtime

    session = Mock()
    session.buffer.side_effect = [Mock(), RuntimeError("map failed")]
    monkeypatch.setattr(runtime, "Session", Mock(MAX_PROCESSES=runtime.Session.MAX_PROCESSES, return_value=session))
    monkeypatch.setattr(decode_fp16, "make_decode", Mock())
    monkeypatch.setattr(decode_fp16, "make_embedding", Mock())
    monkeypatch.setattr(bundle, "load_part", Mock())
    with pytest.raises(RuntimeError, match="map failed"):
        Decoder(fp16_bundle("lfm3"), max_pos=512, max_tokens=64, prefill_rows=None, processes=2)
    session.close.assert_called_once_with()
    session.pipeline.assert_not_called()


def test_fp16_embeds_row_major_where_it_takes_no_process_more(fp16_bundle, monkeypatch):
    """The copy maps in the first of several stages instead of the head, and
    in one stage beside the head only if both fit a process."""
    header = bundle.read_header(fp16_bundle("lfm3"))
    c = Config.from_dict(header["config"])
    one, two = [range(4)], [range(2), range(2, 4)]
    head = header["tensors"]["head"]["nbytes"]
    alone = stages.stage_bytes(c, header, 256, range(4))
    assert stages.stage_bytes(c, header, 256, range(4), True) == alone + stages.embedding_nbytes(c)
    assert stages.stage_bytes(c, header, 256, range(2)) == stages.stage_bytes(c, header, 256, range(2), True)
    assert stages.embedding_nbytes(c) == head
    for budget, rows in ((alone + head, True), (alone + head - 1, False)):
        monkeypatch.setattr(stages, "PROCESS_BUDGET", budget)
        assert stages.row_major_embedding(c, header, 256, one) is rows
        assert stages.row_major_embedding(c, header, 256, two)


@pytest.mark.parametrize("cooperative", [False, True])
def test_fp16_stages_split_the_layers(cooperative, fp16_bundle):
    """A model over several DSP processes: each stage a run of the layers, the
    largest as small as can be; the embedding in the first, the head in the
    last, and the residual handed on between."""
    path = fp16_bundle("lfm3")
    header = bundle.read_header(path)
    c = Config.from_dict(header["config"])
    assert stages.plan_stages(c, header, 256) == [range(4)]
    assert stages.plan_stages(c, header, 256, 2) == [range(2), range(2, 4)]
    assert stages.plan_stages(c, header, 256, 4) == [range(i, i + 1) for i in range(4)]
    target = determine_target(FP16_SOURCE_TARGET, return_object=True)
    options = {} if cooperative else {"cooperative": False}
    for layers in (range(2), range(1, 3), range(2, 4), range(1), range(1, 2), range(3, 4)):
        with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3):
            art = tilelang.lower(
                decode_fp16.make_decode(c, 256, 64, layers, **options),
                target=target,
                enable_host_codegen=False,
                enable_device_compile=False,
            )
        barrier = "tl_cooperative_checkpoint(" if cooperative else "tl_grid_sync("
        minimum = 4 * len(layers) + (layers.stop == c.layers)
        assert art.kernel_source.count(barrier) >= minimum
        # Conv-only, full-only and sliding-only stages must all retain uniform
        # checkpoints, including stages without the embedding or the LM head.
        ((_, stage_source, _, _),) = lower_kernels(
            [(prefill_fp16.make_prefill(c, 128, 256, 64, layers, **options), [])], target=FP16_SOURCE_TARGET
        )
        assert ("TL_HEXAGON_USES_COOPERATIVE" in stage_source) is cooperative
    ((_, source, _, _),) = lower_kernels(
        [(prefill_fp16.make_prefill(c, 128, 256, 64, range(1, 3), **options), [])], target=FP16_SOURCE_TARGET
    )
    assert source.count("for (int32_t layer = 0; layer < 2; ++layer)") == 1


@DEVICE
@MULTI_PROCESS
def test_fp16_stages_compute_what_one_process_does(fp16_bundle):
    """The tiny LFM3 over two DSP processes against one, after a prefill and
    greedy decode steps, and through forced decode steps: the same tokens,
    and caches and logits within about an fp16 step of each other, where a
    residual or a token that crossed wrong would move them by its whole size.
    Distinct stage kernels may round differently. In #220, adding a barrier
    exposed spilled qfloat temporaries in a Crouton reduction; changing
    worker order inside the same binary did not reproduce that difference."""
    path = fp16_bundle("lfm3")
    c = Config.from_dict(bundle.read_header(path)["config"])
    torch.manual_seed(7)
    prompt = torch.randint(0, c.vocab, (200,)).tolist()
    steps = 8
    runs = []
    for processes in (1, 2):
        decoder = Decoder(path, max_pos=512, max_tokens=512, prefill_rows=128, processes=processes)
        try:
            decoder.prefill(prompt[:-1])
            tokens, _ = decoder.run(prompt[-1:], len(prompt) - 1, steps, 1)
            caches = [t for k, v, _ in decoder.kv_positions(len(prompt) + steps - 1) for t in (k, v)]
            caches.append(decoder.conv_states())
            decoder.reset()
            _, logits = decoder.run(prompt[:41], 0, 40, 41)
            runs.append((tokens, caches, logits))
        finally:
            decoder.close()
    (tokens, caches, logits), (tokens2, caches2, logits2) = runs
    assert tokens == tokens2

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max()).item()

    errors = [rel(a, b) for a, b in zip(caches2, caches)] + [rel(logits2, logits)]
    assert len(caches) == 2 * len(c.attention_layers) + 1 and max(errors) < 2e-3, errors
