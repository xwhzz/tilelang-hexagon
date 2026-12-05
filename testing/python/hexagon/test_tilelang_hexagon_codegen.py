"""Hexagon codegen on CodeGenTileLangCBase: source assembly and line directives."""

import os
from pathlib import Path
import re
import subprocess

import pytest

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.hexagon import language as T

N = 128


def _source(func, **config) -> str:
    target = determine_target("hexagon", return_object=True)
    with tvm.target.Target(target), tvm.transform.PassContext(opt_level=3, config=config):
        artifact = tilelang.lower(func, target=target, enable_host_codegen=False, enable_device_compile=False)
    return str(artifact.kernel_source)


def _copy_kernel(prelude=None, imported=None, dma=False):
    @T.prim_func
    def kernel(A: T.Tensor((N,), "float16"), B: T.Tensor((N,), "float16")):
        with T.Kernel(1, prelude=prelude):
            if imported is not None:
                T.import_source(imported)
            A_s = T.alloc_shared((N,), "float16")
            if dma:
                T.dma_copy(A, A_s)
                T.dma_wait()
            else:
                T.copy(A, A_s)
            T.copy(A_s, B)  # line_marker_copy_out

    return kernel


def test_fp32_literals_preserve_their_bits():
    @T.prim_func
    def literals(A: T.Tensor((6,), "float32")):
        with T.Kernel(1):
            A[0] = T.float32(1.0 + 2.0**-23)
            A[1] = T.float32(2.0**-24)
            A[2] = T.float32(-0.0)
            A[3] = T.float32(2.0**-149)
            A[4] = T.float32(-(2.0 - 2.0**-23) * 2.0**127)
            A[5] = T.float32(1.0 + 2.0**-24)  # halfway, rounds to even

    source = _source(literals)
    for literal in ("0x1.000002p+0f", "0x1p-24f", "-0x0p+0f", "0x1p-149f", "-0x1.fffffep+127f", "0x1p+0f"):
        assert literal in source


@pytest.mark.parametrize("value", ["1e39", "-1e39"])
def test_deserialized_fp32_literal_out_of_range(value):
    @T.prim_func
    def literal(A: T.Tensor((1,), "float32")):
        with T.Kernel(1):
            A[0] = T.float32(1.25)

    serialized = tvm.ir.save_json(literal)
    assert serialized.count("1.25") == 1
    invalid = tvm.ir.load_json(serialized.replace("1.25", value))
    with pytest.raises(ValueError, match="exceeds the float32 range"):
        _source(invalid)


@pytest.mark.parametrize("imports", [{"prelude": "// imported source"}, {"imported": "// imported source"}])
def test_headers_then_imports_then_kernel(imports):
    source = _source(_copy_kernel(dma=True, **imports))
    order = [
        source.index("#include <tl_templates/hexagon/common.h>"),
        source.index("#include <tl_templates/hexagon/dma.h>"),
        source.index("// imported source"),
        source.index("kernel_kernel("),
    ]
    assert order == sorted(order), source


def test_dma_header_only_when_used():
    assert "tl_templates/hexagon/dma.h" not in _source(_copy_kernel())


def test_line_directives_follow_the_pass_config():
    assert "#line" not in _source(_copy_kernel())
    source = _source(_copy_kernel(), **{tilelang.PassConfigKey.TL_EMIT_LINE_DIRECTIVES: True})
    files = set(re.findall(r'^#line \d+ "(.*)"$', source, re.M))
    assert __file__ in files, source


def test_kernels_include_what_they_call_and_declare_what_they_use():
    @T.prim_func
    def gemm(A: T.Tensor((64, 64), "float16"), B: T.Tensor((64, 64), "float16"), C: T.Tensor((64, 64), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64, 64), "float16")
            b = T.alloc_shared((64, 64), "float16")
            c = T.alloc_shared((64, 64), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, clear_accum=True)
            T.copy(c, C)

    source = _source(gemm)
    assert "#define TL_HEXAGON_USES_HMX 1" in source and "#define TL_HEXAGON_USES_VTCM 1" in source
    for header in ("crouton.h", "hmx_gemm.h", "vtcm.h"):
        assert f"#include <tl_templates/hexagon/{header}>" in source
    # A kernel of VTCM buffers and copies alone: no HMX, no HMX headers.
    source = _source(_copy_kernel(dma=False))
    assert "#define TL_HEXAGON_USES_VTCM 1" in source and "TL_HEXAGON_USES_HMX" not in source
    assert "hmx" not in "".join(line for line in source.splitlines() if line.startswith("#include"))


def test_variables_do_not_shadow_the_type_names():
    # Variables named after a type the kernel prints (`half`, `half64`) or a
    # C++ keyword get a suffix: a variable `half` would shadow the type, and
    # the next `half x = ...` in its scope would not parse.
    @T.prim_func
    def kernel(A: T.Tensor((4, 64), "float16"), B: T.Tensor((4, 64), "float16"), C: T.Tensor((4, 64), "float16")):
        with T.Kernel(1):
            for half in T.serial(2):
                for half64 in T.serial(2):
                    for new in T.serial(1):
                        x = T.alloc_local((64,), "float16")
                        for i in T.serial(64):
                            x[i] = A[half * 2 + half64 + new, i] * T.float16(2)
                        for i in T.serial(64):
                            B[half * 2 + half64, 63 - i] = x[i]
                        for i in T.Parallel(64):
                            C[half * 2 + half64, i] = A[half * 2 + half64, i] * T.float16(3)

    arch = "v79"
    target = tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    with target, tvm.transform.PassContext(opt_level=3):
        source = str(tilelang.lower(kernel, target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)
    for name in ("half", "half64", "new"):
        assert not re.search(rf"\b{name}\s*(=|<|\+\+)", source), source
    assert "half x[64]" in source and "(half64)" in source
    if os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1":
        return
    from test_tilelang_hexagon_convert_sim import _tool

    root = Path(__file__).resolve().parents[3]
    sdk = Path(os.environ["HEXAGON_SDK_ROOT"])
    includes = [root / "src", sdk / "incs", sdk / "incs/stddef", sdk / "rtos/qurt"]
    includes.extend(sdk / f"rtos/qurt/compute{arch}/include" / subdir for subdir in ("", "qurt", "posix"))
    compiled = subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", "-mhvx", "-mhvx-length=128B", "-std=c++17", "-fsyntax-only", "-x", "c++", "-"]
        + [argument for directory in includes for argument in ("-I", str(directory))],
        input=source,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
