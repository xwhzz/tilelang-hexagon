"""Invariant vector row pointers preserve offsets, scope and access semantics."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import tilelang
from tilelang import tvm
from tilelang.hexagon import language as T
from tvm import tirx

DEVICE = pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires an authorized Hexagon device and SDK")
ROW_POINTER = re.compile(r"float\* (\w+) = \(\(float\*\)(\w+)\) \+ ([^;]+);")
BASE_POINTER = re.compile(r"\w+\* (\w+_base\w*) = \(\(\w+\*\)(\w+)\) \+ ([^;]+);")


def _target(arch):
    return tvm.target.Target({"kind": "hexagon", "mcpu": f"hexagon{arch}"})


def _emit(functions, arch):
    return tvm.get_global_func("target.build.tilelang_hexagon")(tvm.IRModule(functions), _target(arch)).inspect_source()


def _body(source, start):
    """The complete C block, without relying on generated temporary names."""
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[opening + 1 : end - 1], end


def _slot_update(workers):
    # A small row-scaled residual map: broadcast lowering creates a serial
    # column loop, whereas an ordinary 1-D map carries an unrolled-kind loop.
    @T.prim_func
    def kernel(
        X: T.Tensor((workers, 2, 4, 512), "float32"),
        F: T.Tensor((workers, 3, 4, 512), "float32"),
        U: T.Tensor((workers, 3, 4), "float32"),
        O: T.Tensor((workers, 2, 4, 512), "float32"),
        S: T.Tensor((workers, 2, 4, 512), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as w:
            x = T.alloc_shared((2, 4, 512), "float32")
            f = T.alloc_shared((3, 4, 512), "float32")
            u = T.alloc_shared((3, 4), "float32")
            squared = T.alloc_shared((2, 4, 512), "float32")
            T.copy(X[w, :, :, :], x)
            T.copy(F[w, :, :, :], f)
            T.copy(U[w, :, :], u)
            for batch in T.serial(3):
                for i, j in T.Parallel(4, 512):
                    value = x[batch % 2, i, j] + f[batch, i, j] * u[batch, i]
                    x[batch % 2, i, j] = value
                    squared[batch % 2, i, j] = value * value
            T.copy(x, O[w, :, :, :])
            T.copy(squared, S[w, :, :, :])

    return kernel


@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("workers", [1, 4])
def test_dynamic_slot_rows_are_bound_inside_each_outer_iteration(arch, workers):
    target = _target(arch)
    with target, tvm.transform.PassContext(opt_level=3):
        source = str(
            tilelang.lower(_slot_update(workers), target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source
        )
    (outer,) = list(re.finditer(r"for \(int32_t (batch\w*) = 0;", source))
    body, _ = _body(source, outer.start())
    found = list(ROW_POINTER.finditer(body))
    # A nest (v79 splits the rows for the lane broadcast) first binds the
    # slot's base before the nest, then forms its rows from that base.
    bases = {p.group(1): p.group(3) for p in found if p.group(1).endswith("_base")}
    pointers = [p for p in found if not p.group(1).endswith("_base")]
    assert len(pointers) == 3 and len(bases) in (0, 3), source
    inner = body.index("for (", pointers[-1].end())
    inner_body, _ = _body(body, inner)
    for pointer in pointers:
        name, origin, offset = pointer.groups()
        assert outer.group(1) in bases.get(origin, offset)
        assert re.search(rf"\b{re.escape(name)}\b", inner_body), source
    assert not re.search(rf"\b{outer.group(1)}\b", inner_body), source
    assert "tl_exclusive(" not in body, "Derived row pointers must not acquire a new allocation identity"


def _direct(mode="plain", loops=1):
    buffer = tirx.decl_buffer((2048,), "float32", name="data")
    slot = tirx.Var("slot", "int32")
    length = tirx.Var("length", "int32")
    indices = tirx.decl_buffer((1,), "int32", name="indices")
    statements = []
    for number in range(loops):
        column = tirx.Var(f"column{number}", "int32")
        origin = slot * 256 + number * 256
        binding = None
        if mode == "load_offset":
            origin = indices[0] * 256
        elif mode == "local_offset":
            local = tirx.Var("local", "int32")
            binding = tirx.Bind(local, origin)
            origin = local
        elif mode == "unaligned":
            origin = slot * 257
        stride = 64 if mode == "strided" else 32
        ramp = tirx.Ramp(origin + column * stride, 1, 32)
        value = tirx.BufferLoad(buffer, [ramp]) + tirx.Broadcast(tirx.FloatImm("float32", 1), 32)
        if mode == "different_offsets":
            value = value + tirx.BufferLoad(buffer, [tirx.Ramp(origin + column * 32 + 32, 1, 32)])
        if mode == "conditional_expr":
            value = tirx.if_then_else(slot >= 0, value, tirx.Broadcast(tirx.FloatImm("float32", 0), 32))
        body = tirx.BufferStore(buffer, value, [ramp])
        if mode == "conditional_stmt":
            body = tirx.IfThenElse(slot >= 0, body, None)
        if binding is not None:
            body = tirx.SeqStmt([binding, body])
        extent = length if mode == "dynamic" else (0 if mode == "zero" else 4)
        kind = tirx.ForKind.UNROLLED if mode == "unrolled" else tirx.ForKind.SERIAL
        loop = tirx.For(column, 1 if mode == "nonzero_min" else 0, extent, kind, body, step=2 if mode == "step" else None)
        statements.append(loop)
    # An access after the loops must still use the original buffer and offset.
    statements.append(tirx.BufferStore(buffer, tirx.BufferLoad(buffer, [tirx.Ramp(slot * 256, 1, 32)]), [tirx.Ramp(1024, 1, 32)]))
    params = [buffer.data, slot, length, indices.data]
    if mode == "volatile":
        # This tests exclusion from row binding, not new volatile-vector support.
        statements.insert(0, tirx.AllocBuffer(buffer, annotations={"tirx.volatile": 1}))
        params = [slot, length, indices.data]
    return tirx.PrimFunc(params, tirx.SeqStmt(statements)).with_attr("global_symbol", "rows")


@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize(
    "mode",
    [
        "zero",
        "dynamic",
        "step",
        "conditional_stmt",
        "conditional_expr",
        "load_offset",
        "local_offset",
        "volatile",
        "different_offsets",
        "unaligned",
        "strided",
        "nonzero_min",
        "unrolled",
    ],
)
def test_unsafe_or_unsupported_rows_keep_the_original_addressing(arch, mode):
    source = _emit({"main": _direct(mode)}, arch)
    assert not ROW_POINTER.search(source), source
    if mode == "unaligned":
        assert "tl_hvx_vec_loadu<float32>" in source and "tl_hvx_vec_storeu(" in source


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_row_bindings_do_not_leak_between_loops_or_functions(arch):
    functions = {name: _direct(loops=4).with_attr("global_symbol", name) for name in ["first", "second"]}
    source = _emit(functions, arch)
    for name in functions:
        function, _ = _body(source, source.index(f"int32_t {name}("))
        pointers = list(ROW_POINTER.finditer(function))
        assert len(pointers) == 4 and len({p.group(1) for p in pointers}) == 4, function
        previous_end = 0
        for index, pointer in enumerate(pointers):
            loop = function.index(f"for (int32_t column{index} = ", pointer.end())
            body, end = _body(function, loop)
            assert previous_end <= pointer.start() < loop
            assert re.search(rf"\b{pointer.group(1)}\b", body), body
            assert "slot" not in body
            assert not any(re.search(rf"\b{other.group(1)}\b", body) for other in pointers if other is not pointer)
            previous_end = end
        assert all(not re.search(rf"\b{p.group(1)}\b", function[previous_end:]) for p in pointers)
        assert "slot * 256" in function[previous_end:]
    assert "tl_exclusive(" not in source and "__restrict" not in source


R, B, CHUNKS = 16, 64, 3
SIMULATOR = pytest.mark.skipif(os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="requires the Hexagon SDK simulator")


def _chunked():
    # Rows chunk*R + i of a sliding 3-row window, one int16 operand scaled per
    # row and a two-slot output ring, like the LFM conv epilogue: the row
    # scale's lane broadcast and the two-register rows make the row loop a
    # nest of vector-chunk loops.
    @T.prim_func
    def kernel(
        X: T.Tensor((CHUNKS * R + 2, B), "float32"),
        Q: T.Tensor((CHUNKS * R, B), "int16"),
        S: T.Tensor((CHUNKS * R,), "float32"),
        Y: T.Tensor((2 * R, B), "float32"),
        Z: T.Tensor((CHUNKS * R, B), "float32"),
    ):
        with T.Kernel(1):
            x = T.alloc_shared((CHUNKS * R + 2, B), "float32")
            q = T.alloc_shared((CHUNKS * R, B), "int16")
            y = T.alloc_shared((2 * R, B), "float32")
            z = T.alloc_shared((CHUNKS * R, B), "float32")
            T.copy(X, x)
            T.copy(Q, q)
            s = T.alloc_shared((CHUNKS * R,), "float32")
            T.copy(S, s)
            for chunk in T.serial(CHUNKS):
                for i in T.serial(R, annotations={"hexagon.unroll_count": 2}):
                    for j in T.Parallel(B):
                        v = x[chunk * R + i, j] + x[chunk * R + i + 1, j] * T.float32(2) + x[chunk * R + i + 2, j]
                        y[chunk % 2 * R + i, j] = v + T.Cast("float32", q[chunk * R + i, j]) * s[chunk * R + i]
                        z[chunk * R + i, j] = y[chunk % 2 * R + i, j] * x[chunk * R + i, j]
            T.copy(y, Y)
            T.copy(z, Z)

    return kernel


def _chunked_source(arch):
    target = _target(arch)
    with target, tvm.transform.PassContext(opt_level=3):
        return str(tilelang.lower(_chunked(), target=target, enable_host_codegen=False, enable_device_compile=False).kernel_source)


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_nest_bases_hold_the_invariant_part_of_its_addresses(arch):
    source = _chunked_source(arch)
    (outer,) = list(re.finditer(r"for \(int32_t (chunk\w*) = 0;", source))
    body, _ = _body(source, outer.start())
    rows = body.index("#pragma clang loop unroll_count(2)")
    nest, _ = _body(body, body.index("for (", rows))
    bases = {m.group(1): m.group(3) for m in BASE_POINTER.finditer(body[:rows])}
    # Only the three-row window gets a base, holding the chunk's part; the
    # single rows of the ring and the output keep their addressing.
    assert {re.sub(r"_base.*", "", name) for name in bases} == {"x"}, body
    assert all(outer.group(1) in offset for offset in bases.values()), body
    # The nest forms every window row from the base and its own indices.
    assert "((float*)x)" not in nest and not re.search(rf"\b{outer.group(1)}\b", nest), nest
    assert all(re.search(rf"\b{name}\b", nest) for name in bases), nest
    assert "tl_exclusive(" not in body


def _nest(mode):
    data = tirx.decl_buffer((4096,), "float32", name="data")
    slot = tirx.Var("slot", "int32")
    indices = tirx.decl_buffer((1,), "int32", name="indices")
    row, column = tirx.Var("row", "int32"), tirx.Var("column", "int32")
    origin = slot * 1024
    if mode == "load_offset":
        origin = indices[0] * 1024
    index = origin + row * 64 + column * 32
    if mode == "nonlinear":
        index = origin + tirx.truncmod(row, 2) * 64 + column * 32
    ramp = tirx.Ramp(index, 1, 32)
    # Two rows of a window: the row and the next one.
    other = ramp if mode == "single_row" else tirx.Ramp(index + 64, 1, 32)
    body = tirx.BufferStore(data, tirx.BufferLoad(data, [other]) + tirx.Broadcast(tirx.FloatImm("float32", 1), 32), [ramp])
    if mode == "conditional_stmt":
        body = tirx.IfThenElse(row >= 1, body, None)
    inner = tirx.For(column, 0, 2, tirx.ForKind.SERIAL, body)
    if mode == "sibling_offsets":
        second = tirx.Var("second", "int32")
        other = tirx.Ramp(slot * 512 + row * 64 + second * 32 + 128, 1, 32)
        inner = tirx.SeqStmt(
            [
                inner,
                tirx.For(
                    second, 0, 2, tirx.ForKind.SERIAL, tirx.BufferStore(data, tirx.Broadcast(tirx.FloatImm("float32", 0), 32), [other])
                ),
            ]
        )
    loop = tirx.For(row, 0, 3, tirx.ForKind.SERIAL, inner)
    return tirx.PrimFunc([data.data, slot, indices.data], loop).with_attr("global_symbol", "nest")


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_window_nest_binds_one_base(arch):
    source = _emit({"main": _nest("plain")}, arch)
    (base,) = list(BASE_POINTER.finditer(source))
    assert base.group(2) == "data" and base.group(3) == "(slot * 1024)", source
    loop = source.index("for (int32_t row", base.end())
    nest, _ = _body(source, loop)
    assert "slot" not in nest and base.group(1) in nest, source


@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("mode", ["single_row", "conditional_stmt", "load_offset", "nonlinear", "sibling_offsets"])
def test_unsafe_or_unsupported_nests_keep_the_original_addressing(arch, mode):
    source = _emit({"main": _nest(mode)}, arch)
    assert not BASE_POINTER.search(source), source


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_chunked_nest_matches_numpy_on_simulator(arch, tmp_path):
    from test_tilelang_hexagon_convert_sim import _tool

    source = _chunked_source(arch).replace("#include <tl_templates/hexagon/vtcm.h>", "")
    assert BASE_POINTER.search(source), source
    prelude = """
#include <stdio.h>
#include <hexagon_standalone.h>
alignas(2048) static uint8_t arena[65536];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_shared_high_water;
"""
    main = f"""
alignas(128) static float X[{(CHUNKS * R + 2) * B}], S[{CHUNKS * R}], Y[{2 * R * B}], Z[{CHUNKS * R * B}];
alignas(128) static int16_t Q[{CHUNKS * R * B}];
int main(int argc, char **argv) {{
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out) return 2;
  if (fread(X, sizeof(X), 1, in) != 1 || fread(Q, sizeof(Q), 1, in) != 1 || fread(S, sizeof(S), 1, in) != 1) return 3;
  if (kernel_kernel(X, Q, S, Y, Z)) return 4;
  if (fwrite(Y, sizeof(Y), 1, out) != 1 || fwrite(Z, sizeof(Z), 1, out) != 1) return 5;
  fclose(in); return fclose(out);
}}
"""
    program, executable, inputs, output = (tmp_path / n for n in ("nest.cc", "nest", "input.bin", "output.bin"))
    program.write_text(prelude + source + main)
    rng = np.random.default_rng(14)
    # Small integers: every sum and product is exact in fp32 and in qf32.
    x = rng.integers(-64, 64, (CHUNKS * R + 2, B)).astype(np.float32)
    q = rng.integers(-1000, 1000, (CHUNKS * R, B), dtype=np.int16)
    # Powers of two: the row scale stays exact.
    s = np.ldexp(np.ones(CHUNKS * R, np.float32), rng.integers(-3, 3, CHUNKS * R))
    inputs.write_bytes(x.tobytes() + q.tobytes() + s.tobytes())
    root = Path(__file__).resolve().parents[3]
    flags = ["-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
    compiled = subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", "-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", *flags]
        + ["-I", str(root / "src"), str(program), "-o", str(executable)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    simulated = subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", str(executable), "--", str(inputs), str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert simulated.returncode == 0, simulated.stdout + simulated.stderr
    window = x[:-2] + x[1:-1] * 2 + x[2:]
    y = window + q.astype(np.float32) * s[:, None]
    z = y * x[:-2]
    result = np.frombuffer(output.read_bytes(), np.float32)
    # Ring slot c % 2 holds the last chunk c written to it.
    ring = np.concatenate([y[c * R : (c + 1) * R] for c in sorted(range(CHUNKS - 2, CHUNKS), key=lambda c: c % 2)])
    np.testing.assert_array_equal(result[: 2 * R * B].reshape(2 * R, B), ring)
    np.testing.assert_array_equal(result[2 * R * B :].reshape(CHUNKS * R, B), z)


@DEVICE
@pytest.mark.parametrize("workers", [1, 4])
def test_dynamic_slots_preserve_updates_and_guards(workers):
    from tilelang.hexagon.runtime.session import Session

    x = ((np.arange(workers * 2 * 4 * 512) % 61 - 30) / 16).astype(np.float32).reshape(workers, 2, 4, 512)
    f = ((np.arange(workers * 3 * 4 * 512) % 13 - 6) / 64).astype(np.float32).reshape(workers, 3, 4, 512)
    u = np.ldexp(np.ones((workers, 3, 4), dtype=np.float32), (np.arange(workers * 3 * 4) % 3 - 1).reshape(workers, 3, 4))
    expected = x.copy()
    squared = np.empty_like(x)
    # Slots 0 and 1 receive different inputs and respectively two and one updates.
    for batch in range(3):
        slot = batch % 2
        expected[:, slot] += f[:, batch] * u[:, batch, :, None]
        squared[:, slot] = expected[:, slot] * expected[:, slot]
    guard = b"\xa5" * 128
    with Session([(_slot_update(workers), [])], target="hexagon") as session:
        payloads = [x.tobytes(), f.tobytes(), u.tobytes(), bytes(x.nbytes), bytes(x.nbytes)]
        allocations = [session.buffer(len(payload) + 256) for payload in payloads]
        views = [allocation.at(128, len(payload)) for allocation, payload in zip(allocations, payloads)]
        for allocation, payload in zip(allocations, payloads):
            allocation.write(guard + payload + guard)
        session.kernels[0](*views)
        for allocation, expected_bytes in zip(allocations, [x.tobytes(), f.tobytes(), u.tobytes(), expected.tobytes(), squared.tobytes()]):
            assert allocation.read() == guard + expected_bytes + guard
