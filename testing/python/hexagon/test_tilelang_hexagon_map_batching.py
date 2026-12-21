"""Loop-invariant broadcast scalars and load-first batches of vector maps.

The maps here read and write views of one workspace, at a runtime ring slot,
as the LFM quantizers do: LLVM cannot tell their stores from their loads.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tilelang import tvm
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import lower_kernels

ROOT = Path(__file__).resolve().parents[3]
SIMULATOR = pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_SIMULATOR_TEST") != "1", reason="set TL_HEXAGON_SIMULATOR_TEST=1 to run the Hexagon SDK simulator"
)
ROWS, K = 4, 1024


def view(storage, shape, dtype, offset):
    addr = T.handle_add_byte_offset(T.address_of(storage[0]), offset)
    return T.make_tensor_from_addr(addr, shape, dtype, storage_scope="shared.dyn")


def _kernel(mode):
    """mode: 'codes' (per-row fp16 scale, the hidden quantizer), 'scale'
    (int16 row scale into another view), 'inplace', or 'overlap' (the output
    view overlaps the input ring)."""

    @T.prim_func
    def kernel(
        X: T.Tensor((2, ROWS, K), "int16"),
        S: T.Tensor((ROWS,), "float32"),
        Q: T.Tensor((ROWS, K), "int16"),
        slot: T.int32,
    ):
        with T.Kernel(1):
            # A worker's workspace in a grid-wide VTCM buffer, as the LFM
            # prefill lays it out: LLVM sees all views as one object.
            grid = T.alloc_global((3 * 65536,), "uint8", scope="global.vtcm")
            work = T.make_tensor_from_addr(
                T.handle_add_byte_offset(T.address_of(grid[0]), slot * 65536), (65536,), "uint8", storage_scope="shared.dyn"
            )
            ring = view(work, (2, ROWS, K), "int16", 0)
            out_offset = 8192 if mode == "overlap" else 2 * 2 * ROWS * K
            out = view(work, (ROWS, K), "int16", out_offset)
            rec = T.alloc_shared((ROWS,), "float32")
            T.copy(X, ring)
            T.copy(S, rec)
            if mode == "codes":
                for i in T.serial(ROWS):
                    for k in T.Parallel(K):
                        v = T.Cast("float16", ring[slot, i, k]) * T.Cast("float16", rec[i])
                        out[i, k] = T.Cast("int16", T.min(T.max(v, T.float16(-127)), T.float16(127)))
            elif mode == "inplace":
                for i, k in T.Parallel(ROWS, K):
                    ring[slot, i, k] = ring[slot, i, k] * T.int16(3) + T.int16(1)
                for i, k in T.Parallel(ROWS, K):
                    out[i, k] = ring[slot, i, k]
            elif mode == "chained":
                # The second statement reads what the first stored.
                for i, k in T.Parallel(ROWS, K):
                    ring[slot, i, k] = ring[slot, i, k] * T.int16(3) + T.int16(1)
                    out[i, k] = ring[slot, i, k] * T.int16(2)
            else:
                for i in T.serial(ROWS):
                    for k in T.Parallel(K):
                        out[i, k] = ring[slot, i, k] * T.Cast("int16", rec[i]) + T.int16(1)
            T.copy(out, Q)

    return kernel


def _source(mode, arch="v79"):
    ((_, source, _, _),) = lower_kernels([(_kernel(mode), [])], target={"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    return str(source)


def _loops(source):
    """The bodies of the innermost loops of the generated C."""
    bodies, stack = [], []
    for line in source.splitlines():
        if re.match(r"\s*for \(", line):
            stack.append([])
        elif stack and line.strip() == "}":
            body = stack.pop()
            if not any(re.match(r"\s*for \(", b) for b in body):
                bodies.append(body)
            if stack:
                stack[-1] += body
        elif stack:
            stack[-1].append(line)
    return bodies


def _out_batches(source):
    """Innermost loops that store several vectors of the output view, and
    whether each loads all of its ring vectors before its first such store."""
    found = []
    for body in _loops(source):
        stores = [n for n, line in enumerate(body) if line.lstrip().startswith("*(int16_t64*)(((int16_t*)out)")]
        loads = [n for n, line in enumerate(body) if "((int16_t*)ring)" in line.split(" = ", 1)[-1]]
        if len(stores) >= 2:
            found.append(bool(loads) and max(loads) < min(stores))
    return found


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_row_scale_is_converted_once_per_row(arch):
    source = _source("codes", arch)
    # The half scale is bound before the loop over the row's vectors.
    match = re.search(r"half (scalar\w*) = \(\(half\)(?:\(\(float\*\)rec\)|rec)\[\w+\]\);\n\s*for \(", source)
    assert match, source
    assert f"((half64)({match.group(1)}))" in source


@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("mode", ["codes", "scale", "inplace"])
def test_independent_maps_load_before_they_store(mode, arch):
    source = _source(mode, arch)
    if mode == "inplace":
        # The in-place map loads and stores the same ring elements.
        found = False
        for body in _loops(source):
            stores = [n for n, l in enumerate(body) if l.lstrip().startswith("*(int16_t64*)(((int16_t*)ring)") and "slot" in l]
            loads = [n for n, l in enumerate(body) if "((int16_t*)ring)" in l.split(" = ", 1)[-1] and "value" in l.split(" = ", 1)[0]]
            found |= len(stores) >= 2 and bool(loads) and max(loads) < min(stores)
        assert found, source
    else:
        batches = _out_batches(source)
        assert batches and all(batches), source


@pytest.mark.parametrize("arch", ["v73", "v79"])
def test_overlapping_views_keep_their_order(arch):
    # The output view starts inside the ring: its map keeps one vector an
    # iteration, in order.
    assert not _out_batches(_source("overlap", arch))


def test_buffer_regions_follow_views():
    from tvm import tirx

    from tilelang.hexagon.transform.buffer_regions import BufferRegions

    storage = tirx.decl_buffer((4096,), "uint8", "storage")
    other = tirx.decl_buffer((256,), "uint8", "other")
    slot = tirx.Var("slot", "int32")

    def at(name, offset, n, dtype="float32"):
        data = tirx.Var(name, tvm.ir.PointerType(tvm.ir.PrimType(dtype), "shared.dyn"))
        buffer = tirx.decl_buffer((n,), dtype, name, data=data, scope="shared.dyn")
        bind = tirx.Bind(data, tirx.call_intrin("handle", "tirx.handle_add_byte_offset", tirx.address_of(storage[0]), offset))
        return buffer, bind

    a, bind_a = at("a", 0, 256)  # bytes [0, 1024)
    b, bind_b = at("b", 1024, 256)  # [1024, 2048)
    c, bind_c = at("c", 960, 16)  # [960, 1024): inside a
    d, bind_d = at("d", slot * 2048, 128)  # [2048 slot, + 512): unknown slot
    body = tirx.SeqStmt([tirx.AllocBuffer(storage), tirx.AllocBuffer(other), bind_a, bind_b, bind_c, bind_d, tirx.Evaluate(0)])
    regions = BufferRegions(tirx.PrimFunc([slot], body))
    assert regions.disjoint(a, b) and regions.disjoint(b, a)
    assert not regions.disjoint(a, c) and regions.disjoint(b, c)
    assert regions.disjoint(other, a)
    assert not regions.disjoint(d, a)


@pytest.fixture(scope="module")
def map_binary(tmp_path_factory):
    """The simulator binary of a (arch, mode), built once for the module. The
    ring slot is its third argument, so the kernel sees it only at run time
    and one build serves both slots."""
    built = {}

    def get(arch, mode):
        if (arch, mode) not in built:
            built[arch, mode] = _build(tmp_path_factory.mktemp(f"map_{arch}_{mode}"), arch, mode)
        return built[arch, mode]

    return get


def _build(tmp_path, arch, mode):
    from test_tilelang_hexagon_dequant_sim import _tool

    ((_, src, _, _),) = lower_kernels([(_kernel(mode), [])], target={"kind": "hexagon", "mcpu": f"hexagon{arch}"})
    header = tmp_path / "tl_templates/hexagon/vtcm.h"
    header.parent.mkdir(parents=True)
    header.write_text("#pragma once\n")
    driver = tmp_path / "map.cc"
    driver.write_text(
        """
#include <cstdio>
#include <cstdlib>
#include <tl_templates/hexagon/common.h>
alignas(2048) static uint8_t arena[131072];
static uint8_t *tl_vtcm_arena() { return arena; }
static unsigned tl_vtcm_arena_bytes() { return sizeof(arena); }
static unsigned tl_vtcm_shared_high_water;
"""
        + src
        + f"""
alignas(128) static int16_t x[{2 * ROWS * K}], q[{ROWS * K}];
alignas(128) static float s[{ROWS}];
int main(int argc, char **argv) {{
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (argc != 4 || !in || !out || fread(x, sizeof x, 1, in) != 1 || fread(s, sizeof s, 1, in) != 1) return 1;
  if (kernel_kernel(x, s, q, atoi(argv[3])) || fwrite(q, sizeof q, 1, out) != 1) return 2;
  return fclose(out);
}}
"""
    )
    exe = tmp_path / "map"
    flags = ["-mhvx", "-mhvx-length=128B", "-O2", "-std=c++17", "-mllvm", "--disable-handle-qfp", "-mllvm", "-hexagon-insert=false"]
    subprocess.run(
        [_tool("hexagon-clang++"), f"-m{arch}", *flags, "-I", tmp_path, "-I", ROOT / "src", driver, "-o", exe], check=True, timeout=180
    )
    return exe


def _run(tmp_path, exe, arch, x, s, slot):
    from test_tilelang_hexagon_dequant_sim import _tool

    (tmp_path / "inputs").write_bytes(x.tobytes() + s.tobytes())
    subprocess.run(
        [_tool("hexagon-sim"), f"-m{arch}", "--simulated_returnval", exe, "--", "inputs", "outputs", str(slot)],
        cwd=tmp_path,
        check=True,
        timeout=180,
    )
    return np.frombuffer((tmp_path / "outputs").read_bytes(), np.int16).reshape(ROWS, K)


@SIMULATOR
@pytest.mark.parametrize("arch", ["v73", "v79"])
@pytest.mark.parametrize("mode", ["scale", "inplace", "chained", "overlap"])
@pytest.mark.parametrize("slot", [0, 1])
def test_batched_maps_compute_the_same_values(tmp_path, map_binary, arch, mode, slot):
    rng = np.random.default_rng(5)
    x = rng.integers(-1000, 1000, (2, ROWS, K), dtype=np.int16)
    s = np.array([3, -2, 0, 7], np.float32)
    got = _run(tmp_path, map_binary(arch, mode), arch, x, s, slot)
    if mode == "inplace":
        expected = x[slot] * np.int16(3) + np.int16(1)
    elif mode == "chained":
        expected = (x[slot] * np.int16(3) + np.int16(1)) * np.int16(2)
    else:
        rows = x[slot]
        if mode == "overlap":
            # The output view starts 8192 bytes into the ring: row 1 of slot 0.
            # Rows are computed in order, each from the ring as it is then.
            ring = x.copy().reshape(-1)
            out = ring[4096 : 4096 + ROWS * K]
            for i in range(ROWS):
                src = ring[slot * ROWS * K + i * K : slot * ROWS * K + (i + 1) * K].copy()
                out[i * K : (i + 1) * K] = src * np.int16(s[i]) + np.int16(1)
            expected = out.reshape(ROWS, K)
        else:
            expected = rows * s.astype(np.int16)[:, None] + np.int16(1)
    np.testing.assert_array_equal(got, expected.astype(np.int16))


@pytest.mark.parametrize("dynamic", [False, True])
def test_scalar_in_a_maybe_empty_loop_stays_there(dynamic):
    from tvm import tirx

    from tilelang.hexagon.transform import HoistBroadcastScalars

    n = tirx.Var("n", "int32")
    rec = tirx.decl_buffer((4,), "float32", "rec", scope="shared.dyn")
    out = tirx.decl_buffer((4096,), "float32", "out", scope="shared.dyn")
    i, k = tirx.Var("i", "int32"), tirx.Var("k", "int32")
    value = tirx.Broadcast(rec[0] * tirx.const(2, "float32"), 32)
    store = tirx.BufferStore(out, value, [tirx.Ramp(i * 1024 + k * 32, 1, 32)])
    inner = tirx.For(k, 0, n if dynamic else 8, tirx.ForKind.SERIAL, store)
    outer = tirx.For(i, 0, 4, tirx.ForKind.SERIAL, inner)
    body = tirx.SeqStmt([tirx.AllocBuffer(rec), tirx.AllocBuffer(out), outer])
    func = tirx.PrimFunc([n], body).with_attr("target", tvm.target.Target({"kind": "hexagon", "mcpu": "hexagonv79"}))
    result = HoistBroadcastScalars()(tvm.IRModule({"main": func}))["main"]
    binds = []
    tirx.stmt_functor.post_order_visit(result.body, lambda x: binds.append(x) if isinstance(x, tirx.Bind) else None)
    # A loop of n iterations may run none: rec[0] is not read before it.
    assert len(binds) == (0 if dynamic else 1), result


def test_each_broadcast_scalar_gets_its_own_variable():
    from tvm import tirx

    from tilelang.hexagon.transform import HoistBroadcastScalars

    rec = tirx.decl_buffer((4,), "float32", "rec", scope="shared.dyn")
    out = tirx.decl_buffer((4096,), "float32", "out", scope="shared.dyn")
    k = tirx.Var("k", "int32")
    # Neither scalar is a widening cast; the second does not match the first.
    scaled = tirx.Broadcast(rec[0] * tirx.const(2, "float32"), 32) * tirx.Broadcast(rec[1], 32)
    store = tirx.BufferStore(out, scaled, [tirx.Ramp(k * 32, 1, 32)])
    body = tirx.SeqStmt([tirx.AllocBuffer(rec), tirx.AllocBuffer(out), tirx.For(k, 0, 8, tirx.ForKind.SERIAL, store)])
    func = tirx.PrimFunc([], body).with_attr("target", tvm.target.Target({"kind": "hexagon", "mcpu": "hexagonv79"}))
    result = HoistBroadcastScalars()(tvm.IRModule({"main": func}))["main"]
    binds = []
    tirx.stmt_functor.post_order_visit(result.body, lambda x: binds.append(x) if isinstance(x, tirx.Bind) else None)
    assert len(binds) == 2, result


@pytest.mark.parametrize("offset,enabled,batched", [(65536, False, False), (65536, True, True), (65408, True, False), (0, True, False)])
def test_packed_panel_loads_require_disjoint_views(offset, enabled, batched):
    from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

    @T.prim_func
    def panel(Q: T.Tensor((64, 2048), "int4"), Scale: T.Tensor((32, 64), "int16"), Y: T.Tensor((64, 2048), "int8")):
        with T.Kernel(1):
            work = T.alloc_shared((3 * 65536,), "uint8", align=2048)
            raw = view(work, (64, 2048), "int4", 0)
            out = view(work, (64, 2048), "int8", offset)
            factor = T.alloc_shared((32, 64), "int16")
            T.annotate_layout(
                {
                    Q: make_hvx_panel_layout(Q),
                    raw: make_hvx_panel_layout(raw),
                    out: make_hvx_panel_layout(out, paired=True),
                    Y: make_hvx_panel_layout(Y, paired=True),
                }
            )
            T.copy(Q, raw)
            T.copy(Scale, factor)
            for j, k in T.Parallel(64, 2048):
                out[j, k] = T.Cast("int8", (T.Cast("int16", raw[j, k]) * factor[k // 64, j] + T.int16(128)) >> 8)
            T.copy(out, Y)

    if enabled:
        panel = panel.with_attr("hexagon.batch_panel_loads", 1)
    ((_, source, _, _),) = lower_kernels([(panel, [])], target={"kind": "hexagon", "mcpu": "hexagonv79"})
    assert "tl_hvx_load_widened_nibbles(" in source
    assert ("panel_group[" in source) == batched
