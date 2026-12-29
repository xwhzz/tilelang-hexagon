"""Joined static lists on the two cDSPs of a Linux board."""

import os

import numpy as np
import pytest

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.config import hlos
from tilelang.hexagon.runtime.session import Session


@T.prim_func
def transform(x: T.Tensor((32,), "int32"), y: T.Tensor((32,), "int32"), add: T.int32):
    with T.Kernel(1):
        for i in T.Parallel(32):
            y[i] = x[i] * 2 + add


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("HEXAGON_DSP_ARCH") != "v73" or hlos() != "linux",
    reason="requires an authorized dual-cDSP Linux board",
)
@pytest.mark.parametrize("split", [False, True])
def test_two_lists_and_cached_handoff(split):
    with Session([(transform, [1])], processes=2, domains=[3, 4]) as s:
        k = s.kernels[0]
        x, y, tmp, left, right, a, b = [s.buffer(128) for _ in range(7)]
        values = np.arange(32, dtype=np.int32)
        x.write(values)
        y.write(values + 7)
        control = s.buffer(s.control_bytes(1))
        # Prime the opposite processes with old values before each exchange.
        prime = [(k, 0, (right, a, 0)), (k, 1, (left, b, 0))]
        pair = s.Independent([(k, 0, (x, tmp, 1)), (k, 0, (tmp, left, 3))], [(k, 1, (y, right, 5))])
        consume = s.Independent([(k, 1, (left, b, 7))], [(k, 0, (right, a, 9))])
        independent = [pair]
        if split:
            independent = [s.Independent(pair.left[:1], pair.right, join=False), s.Independent(pair.left[1:], pair.right)]
        items = [[prime], *independent, s.Publish(left), s.Publish(right), consume]
        for i in range(11):
            x.write(values + i)
            result = s.pipeline_batch(items, call_limit_ms=40, control=control)
            assert result.board_wall_ns >= sum(result.item_ns)
            assert len(result.item_ns) == len(items) and all(0 < v < 40_000_000 for v in result.item_ns)
            np.testing.assert_array_equal(np.frombuffer(a.read(), np.int32), 4 * (values + 7) + 19)
            np.testing.assert_array_equal(np.frombuffer(b.read(), np.int32), 8 * (values + i) + 17)
            print("batch ns", result.board_wall_ns, *result.item_ns)


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("HEXAGON_DSP_ARCH") != "v73" or hlos() != "linux",
    reason="requires an authorized dual-cDSP Linux board",
)
def test_joined_pairs_one_call_per_lane():
    from session_test_utils import N, dma_step

    with Session([(dma_step, [1])], processes=2, domains=[3, 4]) as s:
        x, y, a, b = (s.buffer(4 * N, dma_only=True) for _ in range(4))
        k = s.kernels[0]
        steps = [
            s.Independent([(k, 0, [x, a])], [(k, 1, [y, b])], group=s.ListGroup(3, 8, 8)),
            s.Independent([(k, 0, [b, x])], [(k, 1, [a, y])]),
            s.Independent([(k, 0, [x, a])], [(k, 1, [y, b])]),
        ]
        for i in range(8):
            v = np.arange(N, dtype=np.float32) + i
            x.write(v)
            y.write(-v)
            result = s.pipeline_batch(steps, call_limit_ms=16)
            assert len(result.item_ns) == 3 and min(result.item_ns) > 0
            assert sum(result.item_ns) <= result.board_wall_ns
            np.testing.assert_array_equal(np.frombuffer(a.read(), np.float32), 3 - v)
            np.testing.assert_array_equal(np.frombuffer(b.read(), np.float32), 3 + v)


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or os.environ.get("HEXAGON_DSP_ARCH") != "v73" or hlos() != "linux",
    reason="requires an authorized dual-cDSP Linux board",
)
def test_dma_only_resident_handoff():
    @T.prim_func
    def bounce(x: T.Tensor((131072,), "uint8"), y: T.Tensor((131072,), "uint8")):
        with T.Kernel(2, num_workers=2) as worker:
            T.annotate_dma_only(x, y)
            temp = T.alloc_shared((65536,), "uint8", align=128)
            T.dma_copy(x[worker * 65536 : worker * 65536 + 65536], temp)
            T.dma_wait(0)
            T.dma_copy(temp, y[worker * 65536 : worker * 65536 + 65536])
            T.dma_wait(0)

    rng = np.random.default_rng(42)
    with Session([(bounce, [])], processes=2, domains=[3, 4]) as s:
        x, y = [s.buffer(131072, dma_only=True) for _ in range(2)]
        for i in range(16):
            data = bytearray(rng.bytes(131072))
            x.write(bytes(data))
            # Keep both neighbours across an unaligned, partial write.
            data[127:129] = rng.bytes(2)
            x.write(bytes(data[127:129]), offset=127)
            y.write(bytes(131072))
            assert y.read() == bytes(131072)
            result = s.pipeline_batch([[(s.kernels[0], i % 2, [x, y])]], call_limit_ms=25)
            assert 0 < result.item_ns[0] < 25_000_000
            assert y.read() == data
            x, y = y, x
