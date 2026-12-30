"""Accuracy of the HVX math functions on the device, against torch in float64.

Vector min and max, which are exact, are checked here as well.
"""

import functools
import os

import pytest

import tilelang
from tilelang.hexagon import language as T

pytestmark = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")

LANES = 4096

# Function: torch reference, fp32 relative error bound, and input ranges for
# fp32 and fp16 (geometric if positive). The fp16 ranges keep inputs and
# results normal fp16 numbers.
CASES = {
    "exp": ("exp", 1e-5, (-20.0, 20.0), (-9.0, 10.0)),
    "exp2": ("exp2", 1e-5, (-30.0, 30.0), (-13.0, 15.0)),
    "log": ("log", 1e-6, (1e-6, 1e6), (1e-4, 6e4)),
    "log2": ("log2", 1e-6, (1e-6, 1e6), (1e-4, 6e4)),
    "sqrt": ("sqrt", 1e-6, (1e-6, 1e6), (1e-4, 6e4)),
    "rsqrt": ("rsqrt", 1e-6, (1e-6, 1e6), (1e-4, 6e4)),
    "tanh": ("tanh", 1e-5, (-8.0, 8.0), (-8.0, 8.0)),
    "sigmoid": ("sigmoid", 1e-5, (-16.0, 16.0), (-8.0, 8.0)),
    "erf": ("erf", 1e-5, (-4.0, 4.0), (-4.0, 4.0)),
    "abs": ("abs", 0.0, (-8.0, 8.0), (-8.0, 8.0)),
}


def _inputs(torch, lo, hi):
    if lo > 0:
        return torch.logspace(torch.log10(torch.tensor(lo)), torch.log10(torch.tensor(hi)), LANES, dtype=torch.float64)
    return torch.linspace(lo, hi, LANES, dtype=torch.float64)


@functools.lru_cache(maxsize=None)
def _math_results(dtype, fast):
    """Every function of CASES (or, `fast`, of FAST) at once: one kernel, one
    row of the input and output each, built and run once per (dtype, fast).
    Return the DSP architecture and the input and output rows by function."""
    import torch

    fns = sorted(FAST if fast else CASES)
    ops = [getattr(T, fn) for fn in fns]
    rows = len(fns)

    @T.prim_func
    def math(A: T.Tensor((rows, LANES), dtype), B: T.Tensor((rows, LANES), dtype)):
        with T.Kernel(1):
            for i, op in enumerate(ops):
                for j in T.Parallel(LANES):
                    B[i, j] = op(A[i, j])

    x = torch.stack([_inputs(torch, *(CASES[fn][2] if dtype == "float32" else CASES[fn][3])).to(getattr(torch, dtype)) for fn in fns])
    kernel = tilelang.compile(math, out_idx=[1], target="hexagon", pass_configs={"tl.enable_fast_math": True} if fast else None)
    try:
        result = kernel(x)
    finally:
        kernel.adapter.close()
    return kernel.adapter.dsp_arch, {fn: (x[i], result[i]) for i, fn in enumerate(fns)}


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("fn", sorted(CASES))
def test_math_matches_torch(fn, dtype):
    import torch

    ref, fp32_bound, _, _ = CASES[fn]
    _, results = _math_results(dtype, False)
    x, result = results[fn]
    expected = getattr(torch, ref)(x.double())
    absolute = (result.double() - expected).abs()
    # Near a zero of the function relative error is ill-conditioned, so
    # bound the absolute error there.
    near_zero = expected.abs() < 1e-3
    relative = absolute[~near_zero] / expected[~near_zero].abs()
    # fp16 results round once: half an fp16 ulp on top of the fp32 error.
    bound = fp32_bound if dtype == "float32" else 2.0**-11 + fp32_bound
    print(
        f"{fn:8s} {dtype}: max rel {relative.max().item():.3g}, max abs near 0 {absolute[near_zero].max().item() if near_zero.any() else 0:.3g}"
    )
    assert relative.max().item() <= bound
    assert not near_zero.any() or absolute[near_zero].max().item() <= 1e-5


@pytest.mark.parametrize("lanes", [1, 64])
def test_fp16_exp_rounds_at_each_call(lanes):
    import torch

    @T.prim_func
    def evaluate(x: T.Tensor((lanes,), "float16"), y: T.Tensor((4, lanes), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(lanes):
                y[0, i] = T.Cast("float32", T.exp(x[i]))
                y[1, i] = T.Cast("float32", T.exp(x[i]) - T.float16(1))
                y[2, i] = T.Cast("float32", T.exp(T.exp(x[i])))
                y[3, i] = T.Cast("float32", T.exp(x[i] + T.float16(2**-10)))

    kernel = tilelang.compile(evaluate, out_idx=1, target="hexagon")
    try:
        for value in (0.0, 2**-12, 1.0, 2.75, 11.5):
            x = torch.full((lanes,), value, dtype=torch.float16)
            exp = x.exp()
            expected = torch.stack([exp, exp - 1, exp.exp(), (x + 2**-10).exp()]).float()
            torch.testing.assert_close(kernel(x), expected, atol=0, rtol=0)
    finally:
        kernel.adapter.close()


@pytest.mark.parametrize("fn", ["exp", "exp2"])
@pytest.mark.parametrize("lanes", [1, 32])
def test_fp32_exponent_upper_range(fn, lanes):
    import torch

    op = getattr(T, fn)

    @T.prim_func
    def exponent(A: T.Tensor((lanes,), "float32"), B: T.Tensor((lanes,), "float32")):
        with T.Kernel(1):
            for j in T.Parallel(lanes):
                B[j] = op(A[j])

    # Test both sides of the last finite input, and the transition where
    # round(log2(result)) is 128 but the result is still finite.
    cutoff = torch.tensor(128.0 if fn == "exp2" else 88.72283935546875)
    points = [126.0, 126.5, 127.0, 127.5, 127.75] if fn == "exp2" else [87.0, 87.5, 88.0, 88.5, 88.7]
    x = torch.cat(
        [
            torch.tensor(points),
            torch.nextafter(cutoff, torch.tensor(0.0))[None],
            cutoff[None],
            torch.tensor([130.0, -0.0, 0.0, float("nan")]),
        ]
    )
    if lanes > 1:
        x = x.repeat((lanes + x.numel() - 1) // x.numel())[:lanes]
    kernel = tilelang.compile(exponent, out_idx=[1], target="hexagon")
    try:
        result = torch.cat([kernel(chunk) for chunk in x.split(lanes)])
        expected = getattr(torch, fn)(x.double()).float()
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=0, equal_nan=True)
        assert (result[x == 0] == 1).all()
        if fn == "exp2":
            assert (result[x == 127.0] == 2.0**127).all()
    finally:
        kernel.adapter.close()


# The fast variants (tl.enable_fast_math): fp16-grade bounds, relative or, for
# the bounded functions, absolute, over the fp32 ranges above.
FAST = {
    "exp": ("rel", 1.2e-4),
    "exp2": ("rel", 1.2e-4),
    "log": ("rel", 3e-5),
    "log2": ("rel", 3e-5),
    "sqrt": ("rel", 2e-5),
    "rsqrt": ("rel", 2e-5),
    "tanh": ("abs", 2e-4),
    "sigmoid": ("rel", 2e-4),
    "erf": ("abs", 2e-4),
}
# Where fast math uses native fp16 lanes (hvx_math.h): bounds of the fp16 results,
# their rounding included.
FAST_FP16 = {
    "exp": ("rel", 8e-4),
    "exp2": ("rel", 8e-4),
    "sigmoid": ("abs", 1.2e-3),
}


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("fn", sorted(FAST))
def test_fast_math_matches_torch(fn, dtype):
    import torch

    ref = CASES[fn][0]
    kind, bound = FAST[fn]
    qf16 = dtype == "float16" and fn in FAST_FP16
    arch, results = _math_results(dtype, True)
    if qf16:
        kind, bound = FAST_FP16[fn]
        if fn == "exp2" and arch == "v73":
            bound = 1.2e-3
    x, result = results[fn]
    expected = getattr(torch, ref)(x.double())
    absolute = (result.double() - expected).abs()
    # fp16 results computed in fp32 round once: half an fp16 ulp more.
    rounding = 0.0 if dtype == "float32" or qf16 else 2.0**-11
    if kind == "abs":
        error = absolute.max().item()
        limit = bound + rounding
    else:
        near_zero = expected.abs() < 1e-3
        error = (absolute[~near_zero] / expected[~near_zero].abs()).max().item()
        limit = bound + rounding
        assert not near_zero.any() or absolute[near_zero].max().item() <= 1e-4
    print(f"{fn:8s} {dtype} fast: max {kind} {error:.3g}")
    assert error <= limit


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_division_matches_torch(dtype, fast):
    import torch

    @T.prim_func
    def div(A: T.Tensor((LANES,), dtype), B: T.Tensor((LANES,), dtype), C: T.Tensor((LANES,), dtype)):
        with T.Kernel(1):
            for j in T.Parallel(LANES):
                C[j] = A[j] / B[j]

    kernel = tilelang.compile(div, out_idx=[2], target="hexagon", pass_configs={"tl.enable_fast_math": fast})
    try:
        g = torch.Generator().manual_seed(5)
        a = (torch.rand(LANES, generator=g, dtype=torch.float64) * 20 - 10).to(getattr(torch, dtype))
        b = (_inputs(torch, 1e-2, 1e2) * torch.where(torch.rand(LANES, generator=g) < 0.5, -1.0, 1.0)).to(getattr(torch, dtype))
        expected = a.double() / b.double()
        absolute = (kernel(a, b).double() - expected).abs()
        # Quotients below fp16's normal range round to its subnormal spacing.
        subnormal = expected.abs() < (2.0**-14 if dtype == "float16" else 0.0)
        relative = (absolute[~subnormal] / expected[~subnormal].abs()).max().item()
        bound = (2e-5 if fast else 1e-6) + (0.0 if dtype == "float32" else 2.0**-11)
        print(f"div {dtype} {'fast' if fast else 'accurate'}: max rel {relative:.3g}")
        assert relative <= bound
        assert not subnormal.any() or absolute[subnormal].max().item() <= 2.0**-25
    finally:
        kernel.adapter.close()


def _fp32_division_rounding_boundaries(torch):
    # Both generations preserve a finite result just below overflow and
    # round the halfway case between zero and the smallest subnormal to zero.
    for numerator, denominator in ((0x7A7C0FDA, 0x3A7C0FDB), (0x1F3CE3E9, 0x6A3CE3E9)):
        x = torch.tensor(numerator, dtype=torch.int32).view(torch.float32)
        a = torch.stack([x, -x]).repeat(16)
        b = torch.tensor(denominator, dtype=torch.int32).view(torch.float32)
        yield a, b, (a.double() / b.double()).float()


def _check_fp32_division_boundary(torch, result, expected):
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=0)
    assert torch.equal(result.signbit(), expected.signbit())


def test_default_float32_division_at_exponent_limits():
    import torch

    @T.prim_func
    def divide(a: T.Tensor((32,), "float32"), b: T.Tensor((32,), "float32"), out: T.Tensor((32,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(32):
                out[i] = a[i] / b[i]

    kernel = tilelang.compile(divide, out_idx=2, target="hexagon")
    try:
        # Cover every normal exponent and both signs, with normal and special
        # denominators in the same register.
        denom = torch.tensor([sign * 2.0**e for e in range(-126, 128) for sign in (1, -1)])
        denom = torch.cat([denom, torch.tensor([torch.finfo(torch.float32).max, -(2.0**127), 2.0**-149, -(2.0**-149)])])
        for b in denom.split(32):
            torch.testing.assert_close(kernel(b.abs(), b), b.sign(), rtol=1e-6, atol=0)
        a = torch.tensor([1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 3.0]).repeat(4)
        b = torch.tensor([0.0, 0.0, -0.0, float("inf"), -float("inf"), 2.0**127, float("nan"), 2.0]).repeat(4)
        result = kernel(a, b)
        expected = a / b
        torch.testing.assert_close(result, expected, equal_nan=True, rtol=1e-6, atol=0)
        assert torch.equal(result[expected == 0].signbit(), expected[expected == 0].signbit())
        # Keeping the Newton steps in qf32 changes this normal-denominator
        # quotient on v73, where qf32 has different range and precision.
        a = torch.tensor([0x005AE722], dtype=torch.int32).view(torch.float32).expand(32).contiguous()
        b = torch.tensor([0x00EBC153], dtype=torch.int32).view(torch.float32).expand(32).contiguous()
        torch.testing.assert_close(kernel(a, b), a / b, rtol=1e-6, atol=0)
        for a, b, expected in _fp32_division_rounding_boundaries(torch):
            _check_fp32_division_boundary(torch, kernel(a, b.expand_as(a).contiguous()), expected)
        if kernel.adapter.dsp_arch in ("v73", "v75"):
            # The IEEE multiply needs direct division on these lanes.
            x = torch.tensor([0x77EC21D5, 0x331B2689], dtype=torch.int32).view(torch.float32)
            y = torch.tensor([0x37EC21D6, 0x7E1B2689], dtype=torch.int32).view(torch.float32)
            a = torch.cat([x, -x]).repeat(8)
            b = y.repeat(16)
            assert torch.equal(kernel(a, b).view(torch.int32), (a.double() / b.double()).float().view(torch.int32))
    finally:
        kernel.adapter.close()


def test_wide_float32_division_repairs_each_register():
    import torch

    lanes = 128

    @T.prim_func
    def divide(a: T.Tensor((lanes,), "float32"), b: T.Tensor((lanes,), "float32"), out: T.Tensor((lanes,), "float32")):
        with T.Kernel(1):
            for i in T.Parallel(lanes):
                out[i] = a[i] / b[i]

    kernel = tilelang.compile(divide, out_idx=2, target="hexagon")
    try:
        for base in range(0, lanes, 32):
            a = torch.full((lanes,), 6.5)
            b = torch.full((lanes,), 3.25)
            a[base], b[base] = 2.0**127, -(2.0**127)
            a[base + 31], b[base + 31] = 2.0**-149, 2.0**-149
            torch.testing.assert_close(kernel(a, b), a / b, rtol=1e-6, atol=0)
    finally:
        kernel.adapter.close()


def test_float32_division_with_broadcast_denominator():
    import torch

    @T.prim_func
    def divide(a: T.Tensor((32,), "float32"), out: T.Tensor((32,), "float32"), b: T.float32):
        with T.Kernel(1):
            for i in T.Parallel(32):
                out[i] = a[i] / b

    kernel = tilelang.compile(divide, out_idx=1, target="hexagon")
    try:
        x = torch.tensor([0.0, -0.0, 1.0, -1.0, 2.0**-149, -(2.0**127), float("inf"), float("nan")]).repeat(4)
        for b in (3.25, -3.25, 2.0**-149, -(2.0**127), 0.0, -0.0, float("inf"), float("nan")):
            expected = x / b
            result = kernel(x, b)
            torch.testing.assert_close(result, expected, rtol=1e-6, atol=0, equal_nan=True)
            assert torch.equal(result[expected == 0].signbit(), expected[expected == 0].signbit())
        for a, b, expected in _fp32_division_rounding_boundaries(torch):
            _check_fp32_division_boundary(torch, kernel(a, b.item()), expected)
    finally:
        kernel.adapter.close()


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_min_and_max_match_torch(dtype):
    import torch

    @T.prim_func
    def clamp(A: T.Tensor((LANES,), dtype), B: T.Tensor((LANES,), dtype), Lo: T.Tensor((LANES,), dtype), Hi: T.Tensor((LANES,), dtype)):
        with T.Kernel(1):
            for j in T.Parallel(LANES):
                Lo[j] = T.min(A[j], B[j])
                Hi[j] = T.max(A[j], B[j])

    kernel = tilelang.compile(clamp, out_idx=[2, 3], target="hexagon")
    try:
        torch.manual_seed(0)
        if dtype == "int8":
            a, b = (torch.randint(-128, 128, (LANES,), dtype=torch.int8) for _ in range(2))
        else:
            a, b = (torch.randn(LANES).to(getattr(torch, dtype)) for _ in range(2))
        lo, hi = kernel(a, b)
        torch.testing.assert_close(lo, torch.minimum(a, b), rtol=0, atol=0)
        torch.testing.assert_close(hi, torch.maximum(a, b), rtol=0, atol=0)
    finally:
        kernel.adapter.close()


@pytest.mark.parametrize("src", ["lane", "uint8", "int16", "int32"])
def test_integer_lanes_convert_to_fp32(src):
    import torch

    # LLVM converts lanes it proves non-negative (a lane index, a zero
    # extension) as unsigned, which hexagon-clang 19 lowers to IEEE fp adds:
    # the lanes read 0, or the backend fails on the select.
    dtype = "int32" if src == "lane" else src

    @T.prim_func
    def convert(A: T.Tensor((LANES,), dtype), Out: T.Tensor((2, LANES), "float32")):
        with T.Kernel(1):
            f = T.alloc_fragment((LANES,), "float32")
            for j in T.Parallel(LANES):
                f[j] = T.Cast("float32", j) if src == "lane" else T.Cast("float32", A[j])
            for j in T.Parallel(LANES):
                Out[0, j] = f[j]
                Out[1, j] = T.if_then_else(A[j] == A[0], T.Cast("float32", j), T.float32(-1))

    kernel = tilelang.compile(convert, out_idx=[1], target="hexagon")
    try:
        torch.manual_seed(0)
        top = {"int32": 1 << 30, "uint8": 256, "int16": 1 << 15}[dtype]
        a = torch.randint(0, top, (LANES,), dtype=torch.int64)
        a[::7] = a[0]
        a = a.to(getattr(torch, dtype))
        out = kernel(a)
        lanes = torch.arange(LANES, dtype=torch.float32)
        torch.testing.assert_close(out[0], lanes if src == "lane" else a.to(torch.float64).float(), rtol=0, atol=0)
        torch.testing.assert_close(out[1], torch.where(a == a[0], lanes, torch.tensor(-1.0)), rtol=0, atol=0)
    finally:
        kernel.adapter.close()
