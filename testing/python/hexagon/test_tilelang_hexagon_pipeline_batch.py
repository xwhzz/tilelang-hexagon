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
