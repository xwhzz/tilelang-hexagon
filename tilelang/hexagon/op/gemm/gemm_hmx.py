"""Hexagon HMX implementation of ``T.gemm`` and ``T.gemm_blockscaled``.

Layout inference gives A and B the HMX activation and weight layouts, Crouton
tiles in VTCM that the surrounding copies fill. A call is one function of its
own (``hmx_gemm.h``): each 32x32 output tile reduces the call's K in the HMX
accumulator, in deep packets of at most 32 K tiles, and converts to fp16. HMX
accumulates within a call, and HVX across calls.

An fp16 C keeps the HMX output layout, and a call that overwrites it stores
its tiles there directly. Every other C takes them through a staging tile,
which an HVX epilogue writes or adds into C (``tl_crouton_tile_store``): an
fp32 or fp16 C, row-major, or an fp16 C in the output layout that the call
accumulates into. Each tile's epilogue runs while HMX multiplies the next one.
A C of another layout takes the product from a row-major matrix of its own,
element by element.

A uint8 A and int8 B in the panel layout multiply into a row-major int32 C
(:class:`GemmHMXInt`). An exact 64x32 output tile leaves HMX as four byte
planes. A fused column-bias and shift map takes two planes into int16 rows
when the shifts allow it.

In a worker pool, whose workers share HMX (``LowerKernelLaunch`` marks such
calls), workers normally release HMX between output tiles to overlap vector
epilogues. A bounded direct product has no such epilogue and can hold HMX
across all its tiles.

M, N and K need not be multiples of 32. A and B then fill the tiles that
cover them, their buffers padded (``PadHMXOperands``); the call stops HMX at the
last group of eight channels and masks a partial group in private staging. It writes only
C's own rows and columns of its last tiles, or
whole tiles when C is padded too (``hexagon.padded_c``, which
``PadHMXOperands`` sets when the call writes all of C). A C of fp16 that is not
whole tiles stays row-major.

A call may multiply only the first rows of A at run time
(``annotations={"hexagon.rows": rows}``, a multiple of 32 up to M): HMX then
neither reads A's other rows nor writes C's, which keep what they held. A
prefill's last chunk, shorter than the chunk, multiplies its own rows only.

``T.gemm_blockscaled`` of an fp16 A runs here too (:class:`GemmHMXBlockScaled`):
HVX dequantizes its 4-bit B into fp16 weight tiles, a column of output tiles
at a time, for HMX to multiply every row of A by.
"""

from __future__ import annotations

import tvm_ffi
from tvm import arith, tirx

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import (
    TILE,
    TILE_ELEMS,
    CroutonLayout,
    make_hmx_activation_layout,
    make_hmx_output_layout,
    make_hmx_weight_layout,
)
from tilelang.hexagon.intrinsics.panel import PanelLayout, make_hvx_panel_layout
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.tileop.gemm_blockscaled.gemm_blockscaled_base import GemmBlockScaledMixin

from .gemm_hvx import _strides, group_major_sfb, scale_group

GEMM_INST_HMX = "hexagon.hmx"
GEMM_INST_HMX_INT = "hexagon.hmx.int"
GEMM_INST_HMX_BLOCK_SCALED = "hexagon.hmx.blockscaled"

# The worker count LowerKernelLaunch puts on the gemms of a worker pool.
_NUM_WORKERS = "hexagon.num_workers"
# The rows a call multiplies at run time, when fewer than M.
_ROWS = "hexagon.rows"
# C is padded to whole tiles, which the call may write (PadHMXOperands).
_PADDED_C = "hexagon.padded_c"
# The conversion config HMX reads: 32 scale words, then 32 bias words.
CONFIG_WORDS = 64

_row_major = tvm_ffi.get_global_func("tl.hexagon.RowMajor")


def _flag(value: bool) -> str:
    return "true" if value else "false"


def _origin(region) -> tuple:
    """The first index of a buffer region, constants as Python ints."""
    return tuple(int(r.min) if isinstance(r.min, tirx.IntImm) else r.min for r in region.region)


def _first(region):
    """The first element of a buffer region."""
    return region.buffer[_origin(region)]


def _tiles(extent) -> int:
    """The tiles that cover a static extent."""
    return -(-int(extent) // TILE)


def _whole(*extents) -> bool:
    """Whether static extents are whole tiles."""
    return all(int(e) % TILE == 0 for e in extents)


class GemmHMX(GemmBase):
    """``T.gemm`` of fp16 operands on HMX: one ``tl_hexagon_hmx_gemm`` call."""

    def _check_shape(self, name: str, whole: bool = True) -> None:
        for dim, extent in (("M", self.M), ("N", self.N), ("K", self.K)):
            if extent <= 0 or (whole and extent % TILE):
                raise ValueError(f"{name}: {dim} = {extent} is not a positive multiple of {TILE}")

    def infer_layout(self, target, thread_nums: int):
        layouts = {
            self.A: make_hmx_activation_layout(self.A, self.trans_A),
            self.B: make_hmx_weight_layout(self.B, self.trans_B),
        }
        # An fp32 C stays row-major, where each register of the epilogue is
        # one row of a tile, and so does an fp16 one that is not whole tiles.
        if str(self.C.dtype) == "float16" and _whole(*self.C.shape[-2:]):
            layouts[self.C] = make_hmx_output_layout(self.C)
        return layouts

    def _check_operand_layouts(self, layout_map) -> None:
        """A and B must have the HMX layouts: another layout given first
        (T.annotate_layout, or another operator) stays on the buffer."""

        for name, buffer, column_tiles, transposed in (
            ("A", self.A, False, self.trans_A),
            ("B", self.B, True, self.trans_B),
        ):
            layout = layout_map.get(buffer, None)
            if not (
                isinstance(layout, CroutonLayout)
                and layout.bits == 16
                and bool(layout.column_tiles) == column_tiles
                and bool(layout.transposed) == bool(transposed)
            ):
                role = "weight" if column_tiles else "activation"
                raise ValueError(
                    f"T.gemm on HMX reads {name} ({buffer.name}) in the HMX {role} layout"
                    f"{' (transposed)' if transposed else ''}, but it has another layout: {layout}"
                )

    def _c_kind(self, layout_map) -> str:
        """How the tiles reach C: "crouton" (C's own tiles), "rows"
        (row-major) or "elements" (through a row-major matrix)."""

        layout = layout_map.get(self.C, None)
        if (
            str(self.C.dtype) == "float16"
            and isinstance(layout, CroutonLayout)
            and layout.bits == 16
            and not layout.column_tiles
            and not layout.transposed
        ):
            return "crouton"
        if _row_major(self.C, layout_map):
            return "rows"
        return "elements"

    def _rows(self):
        """The rows the call multiplies: M, or the run-time count its
        annotations give, a multiple of 32 up to M."""
        rows = self.gemm_node.annotations.get(_ROWS, None)
        return self.M if rows is None else rows

    def _shared(self) -> bool:
        """Whether the workers of a pool take turns at HMX for this call."""
        workers = self.gemm_node.annotations.get(_NUM_WORKERS, None)
        return workers is not None and int(workers) > 1

    def _whole_call_lock(self) -> bool:
        """Bound a worker's time on HMX when a direct store has no vector epilogue."""
        if self.gemm_node.annotations.get(_ROWS, None) is not None or not _whole(self.M, self.N, self.K):
            return False
        m, n, k = int(self.M), int(self.N), int(self.K)
        # Amortize lock and conversion setup across a wide panel. Cap both
        # conversions and MACs so a deep reduction cannot monopolize HMX.
        tiles = m * n // TILE_ELEMS
        return n >= 512 and 32 <= tiles <= 64 and m * n * k <= 1 << 24

    def _a(self):
        """A's first tile, and the elements between its row tiles: the K
        tiles of a row tile are contiguous, along the buffer's K extent."""
        A_buf = self.ARegion.buffer
        row_tile = _tiles(A_buf.shape[-2] if self.trans_A else A_buf.shape[-1]) * TILE_ELEMS
        extent = (_tiles(self.M) - 1) * row_tile + _tiles(self.K) * TILE_ELEMS
        return T.access_ptr(_first(self.ARegion), "r", extent), row_tile

    def _c(self, kind: str, M: int, N: int):
        """C's first element, its leading dimension (elements, or tiles of
        Crouton rows), whether its rows are aligned, and how the call
        accesses it."""
        C_buf = self.CRegion.buffer
        clear = self.clear_accum
        mode = "w" if isinstance(clear, tirx.IntImm) and bool(clear.value) else "rw"
        if kind == "rows":
            ldc = C_buf.shape[-1]
            # Rows of a tile on register (fp32) or half-register (fp16)
            # boundaries: the region starts on a tile, and VTCM buffers on
            # registers.
            aligned = isinstance(ldc, tirx.IntImm) and ldc.value % TILE == 0
            extent = (M - 1) * ldc + N
        else:
            ldc = _tiles(C_buf.shape[-1])
            aligned = True
            extent = ((_tiles(M) - 1) * ldc + _tiles(N)) * TILE_ELEMS
        return T.access_ptr(_first(self.CRegion), mode, extent), ldc, aligned

    def lower(self, layout_map, target, thread_bounds, thread_var, mbar_phase_expr=None):
        name = f"T.gemm({self.A.name}, {self.B.name}, {self.C.name}) on HMX"
        self._check_shape(name, whole=False)
        if str(self.a_dtype) != "float16" or str(self.b_dtype) != "float16":
            raise ValueError(f"{name} multiplies fp16 operands, not {self.a_dtype} by {self.b_dtype}")
        self._check_operand_layouts(layout_map)
        kind = self._c_kind(layout_map)
        clear = self.clear_accum
        static_clear = bool(clear.value) if isinstance(clear, tirx.IntImm) else None
        # C's rows and columns that the call writes: whole tiles when C is
        # padded to them.
        padded_c = bool(self.gemm_node.annotations.get(_PADDED_C, False))
        M_c, N_c = (_tiles(self.M) * TILE, _tiles(self.N) * TILE) if padded_c else (self.M, self.N)
        # An overwritten Crouton C takes HMX's tiles as they are, when they
        # are all its own.
        direct = kind == "crouton" and static_clear is True and _whole(M_c, N_c)
        a, a_row_tile = self._a()
        B_buf = self.BRegion.buffer
        b_column_tile = _tiles(B_buf.shape[-1] if self.trans_B else B_buf.shape[-2]) * TILE_ELEMS
        b = T.access_ptr(_first(self.BRegion), "r", (_tiles(self.N) - 1) * b_column_tile + _tiles(self.K) * TILE_ELEMS)
        gemm = tirx.op.Op.get("tl.hexagon_hmx_gemm")
        shared = _flag(self._shared() and not (direct and self._whole_call_lock()))
        M, N, K = M_c, N_c, self.K
        # The rows HMX multiplies; the accesses above cover all M.
        rows = M if self.gemm_node.annotations.get(_ROWS, None) is None else self._rows()
        if self.gemm_node.annotations.get(_ROWS, None) is not None and not _whole(M):
            raise ValueError(f"{name}: run-time rows need M a multiple of {TILE}, not {M}")

        # A sub-eight-channel tail needs one masked tile per operand. Direct output leaves
        # the two existing staging slots free for these operands.
        stage_elems = (2 if K % 8 == 0 or direct else 4) * TILE_ELEMS

        def call(c, ldc, rows_major: bool, aligned: bool, clear, stage, config):
            flags = [_flag(rows_major), _flag(aligned), shared, _flag(direct)]
            args = [rows, N, K, c, ldc, a, a_row_tile, b, b_column_tile, T.Cast("bool", clear)]
            args += [T.access_ptr(stage[0], "rw", stage_elems), T.access_ptr(config[0], "rw", CONFIG_WORDS)]
            return tirx.call_intrin("void", gemm, *flags, *args)

        if kind != "elements":
            c, ldc, aligned = self._c(kind, M, N)

            @T.prim_func
            def _gemm_hmx() -> None:
                # Two staging tiles, HMX storing one while the epilogue reads
                # the other, and the conversion config.
                config = T.alloc_shared((CONFIG_WORDS,), "uint32", align=256)
                stage = T.alloc_shared((stage_elems,), "float16", align=2048)
                T.evaluate(call(c, ldc, kind == "rows", aligned, clear, stage, config))

            return _gemm_hmx

        if self.gemm_node.annotations.get(_ROWS, None) is not None:
            raise ValueError(f"{name}: run-time rows need a row-major or Crouton C, not {layout_map.get(self.C, None)}")
        C_buf = self.CRegion.buffer
        c_origin = _origin(self.CRegion)

        def at(i, j):
            return c_origin[:-2] + (c_origin[-2] + i, c_origin[-1] + j)

        @T.macro
        def write(product, accumulate: bool):
            for i, j in T.grid(M, N):
                if accumulate:
                    C_buf[at(i, j)] = C_buf[at(i, j)] + product[i, j]
                else:
                    C_buf[at(i, j)] = product[i, j]

        @T.prim_func
        def _gemm_hmx_elements() -> None:
            config = T.alloc_shared((CONFIG_WORDS,), "uint32", align=256)
            stage = T.alloc_shared((stage_elems,), "float16", align=2048)
            # The product, row-major, which C's elements then take.
            product = T.alloc_shared((M, N), C_buf.dtype)
            T.evaluate(call(T.access_ptr(product[0, 0], "w", M * N), N, True, True, True, stage, config))
            if static_clear is None:
                if clear:
                    write(product, False)
                else:
                    write(product, True)
            else:
                write(product, not static_clear)

        return _gemm_hmx_elements


class GemmHMXInt(GemmHMX):
    """An exact uint8 by int8 product from activation tiles and weight panels."""

    def __post_init__(self) -> None:
        # HMX's two integer ports have different signedness.
        if (str(self.A.dtype), str(self.B.dtype), str(self.C.dtype)) != ("uint8", "int8", "int32"):
            raise ValueError("integer HMX requires uint8 A, int8 B and int32 C")
        if _ROWS in self.gemm_node.annotations:
            raise ValueError("integer HMX does not support hexagon.rows")

    def _whole_pairs(self):
        analyzer = arith.Analyzer()
        return (
            self.N % 64 == 0
            and analyzer.can_prove_equal(self.B.shape[-2] % 64, 0)
            and analyzer.can_prove_equal(self.B.shape[-1] % 32, 0)
            and analyzer.can_prove_equal(self.BRegion.region[-2].min % 64, 0)
        )

    def infer_layout(self, target, thread_nums: int):
        return {self.A: make_hmx_activation_layout(self.A), self.B: make_hvx_panel_layout(self.B, paired=self._whole_pairs())}

    def lower(self, layout_map, target, thread_bounds, thread_var, mbar_phase_expr=None):
        a_layout = layout_map.get(self.A, None)
        if not (isinstance(a_layout, CroutonLayout) and a_layout.bits == 8 and not a_layout.column_tiles and not a_layout.transposed):
            raise ValueError(f"integer HMX reads {self.A.name} in the 8-bit activation layout, got {a_layout}")
        b_layout = layout_map.get(self.B, None)
        if not (isinstance(b_layout, PanelLayout) and b_layout.lane == 4):
            raise ValueError(f"integer HMX reads {self.B.name} in the 8-bit panel layout, got {b_layout}")
        if b_layout.paired and not self._whole_pairs():
            raise ValueError("paired integer HMX needs whole 64-row pairs of B starting on a pair boundary")
        strides = _strides(self.C, compact=self.C in layout_map)
        if not _row_major(self.C, layout_map) or not arith.Analyzer().can_prove_equal(strides[-1], 1):
            raise ValueError(f"integer HMX requires a row-major int32 C with contiguous columns, got {self.C.name}")
        M, N, K = self.M, self.N, self.K
        a_row_tile = 64 * self.A.shape[-1]
        width = 64 if b_layout.paired else 32
        panel_bytes = width * self.B.shape[-1]
        tile_bytes = (width // 32) * 4 * 2048
        a = T.access_ptr(_first(self.ARegion), "r", (M // 64 - 1) * a_row_tile + 64 * K)
        b = T.access_ptr(_first(self.BRegion), "r", (N // width - 1) * panel_bytes + width * K)
        shared, paired = _flag(self._shared()), _flag(b_layout.paired)
        byte = self.gemm_node.annotations.get("hexagon.requant_byte", None)
        summed = self.gemm_node.annotations.get("hexagon.requant_sum", None)
        if byte is not None or summed is not None:
            window = self.gemm_node.annotations.get("hexagon.hmx_window", None)
            options = {}
            if window is not None:
                origin, starts = window
                rows, channels = origin.buffer.shape
                a = T.access_ptr(origin, "r", rows * channels)
                a_row_tile = 64 * channels
                options["hexagon.hmx_window"] = [channels, *starts]
            has_addend = summed is not None
            if has_addend:
                dst, column, bias, shift, gain, factor, tile = summed
                packed = 1
                other = T.access_ptr(tile, "r", M * N)
            else:
                dst, column, bias, shift, gain, packed = byte
                other = factor = None
            ldc = 0 if int(packed) else _strides(dst.buffer, compact=dst.buffer in layout_map)[-2]
            c8 = T.access_ptr(dst, "w", M * N if int(packed) else (M - 1) * ldc + N)
            # Keep at most four panels in flight. The residual runs on
            # HVX after releasing HMX, even for wide products.
            groups = min(4, int(N) // width) if has_addend else 1
            scratch_bytes = groups * tile_bytes
            words = (4 if has_addend else 1) * N
            size = N * (2 if has_addend else 1)
            pitch_or_tile = other if has_addend else ldc
            requant = tirx.op.Op.get("tl.hexagon_hmx_gemm_int_requant")
            analyzer = arith.Analyzer()

            def at(expr, j):
                return analyzer.simplify(tirx.stmt_functor.substitute(expr, {column: j}))

            @T.prim_func
            def _gemm_hmx_byte() -> None:
                config = T.alloc_shared((4 * CONFIG_WORDS,), "uint32", align=256)
                stage = T.alloc_shared((scratch_bytes,), "uint8", align=2048)
                biases = T.alloc_shared((words,), "int32", align=256 if has_addend else 128)
                scales = T.alloc_shared((size,), "int32")
                for group in T.serial(N // 32):
                    for lane in T.vectorized(32):
                        if has_addend:
                            s = at(shift, group * 32 + lane)
                            v = at(bias, group * 32 + lane)
                            biases[group * 128 + lane] = (24 - s) << 10
                            biases[group * 128 + 32 + lane] = v
                            biases[group * 128 + 64 + lane] = (16 - s) << 10
                            biases[group * 128 + 96 + lane] = v
                            scales[group * 32 + lane] = at(gain, group * 32 + lane) * 65537
                            scales[N + group * 32 + lane] = at(factor, group * 32 + lane) * 65537
                        else:
                            biases[group * 32 + lane] = at(bias, group * 32 + lane)
                            scales[group * 32 + lane] = ((24 - at(shift, group * 32 + lane)) << 10) + at(gain, group * 32 + lane) - 1024
                T.evaluate(
                    tirx.call_intrin(
                        "void",
                        requant,
                        shared,
                        paired,
                        M,
                        N,
                        K,
                        c8,
                        pitch_or_tile,
                        a,
                        a_row_tile,
                        b,
                        panel_bytes,
                        T.access_ptr(biases[0], "r", words),
                        T.access_ptr(scales[0], "r", size),
                        T.access_ptr(stage[0], "rw", scratch_bytes),
                        T.access_ptr(config[0], "rw", 4 * CONFIG_WORDS),
                        annotations=options,
                    )
                )

            return _gemm_hmx_byte

        output = self.gemm_node.annotations.get("hexagon.requant_output", None)
        if output is not None:
            dst, bias, shift = output
            ldc = _strides(dst.buffer, compact=dst.buffer in layout_map)[-2]
            c16 = T.access_ptr(dst, "w", (M - 1) * ldc + N)
            biases = T.access_ptr(bias, "r", N)
            shifts = T.access_ptr(shift, "r", N)
            requant = tirx.op.Op.get("tl.hexagon_hmx_gemm_int_requant")
            # Four planes also hold two ping-pong slots on the two-byte path.

            @T.prim_func
            def _gemm_hmx_requant() -> None:
                config = T.alloc_shared((4 * CONFIG_WORDS,), "uint32", align=256)
                stage = T.alloc_shared((tile_bytes,), "uint8", align=2048)
                T.evaluate(
                    tirx.call_intrin(
                        "void",
                        requant,
                        shared,
                        paired,
                        M,
                        N,
                        K,
                        c16,
                        ldc,
                        a,
                        a_row_tile,
                        b,
                        panel_bytes,
                        biases,
                        shifts,
                        T.access_ptr(stage[0], "rw", tile_bytes),
                        T.access_ptr(config[0], "rw", 4 * CONFIG_WORDS),
                    )
                )

            return _gemm_hmx_requant

        ldc = strides[-2]
        clear = self.clear_accum
        mode = "w" if isinstance(clear, tirx.IntImm) and bool(clear.value) else "rw"
        c = T.access_ptr(_first(self.CRegion), mode, (M - 1) * ldc + N)
        gemm = tirx.op.Op.get("tl.hexagon_hmx_gemm_int")
        stage_bytes = 2 * tile_bytes

        @T.prim_func
        def _gemm_hmx_int() -> None:
            config = T.alloc_shared((4 * CONFIG_WORDS,), "uint32", align=256)
            stage = T.alloc_shared((stage_bytes,), "uint8", align=2048)
            T.evaluate(
                tirx.call_intrin(
                    "void",
                    gemm,
                    shared,
                    paired,
                    M,
                    N,
                    K,
                    c,
                    ldc,
                    a,
                    a_row_tile,
                    b,
                    panel_bytes,
                    T.Cast("bool", clear),
                    T.access_ptr(stage[0], "rw", stage_bytes),
                    T.access_ptr(config[0], "rw", 4 * CONFIG_WORDS),
                )
            )

        return _gemm_hmx_int


class GemmHMXBlockScaled(GemmBlockScaledMixin, GemmHMX):
    """``T.gemm_blockscaled`` of an fp16 A on HMX: ``C (+)= (A * SFA) @ (B *
    SFB)^T`` for a 4-bit B in the panel layout, its rows along K
    (``transpose_B``), the decode GEMV's operand.

    A has the HMX activation layout; SFA is fp32, one factor per row across
    the call's K, ``[M, K / ga]`` with ga >= K; SFB is fp16 and group-major,
    ``[K / gb, N]``, gb a multiple of 8. C is an fp32 row-major or fp16
    Crouton matrix.

    The call is one ``tl_hexagon_hmx_gemm_blockscaled`` (``hmx_gemm.h``):
    HVX dequantizes B 32 rows at a time, one column of output tiles, into
    fp16 weight tiles (``tl_crouton_dequant4``), and HMX multiplies every row
    tile of A by them, so each weight serves all of A's rows. In one program a
    slice of the next column dequantizes while HMX multiplies each tile; in a
    worker pool each tile is a critical section, and the slice and the tile's
    epilogue run while other workers multiply.
    """

    def __post_init__(self) -> None:
        # B dequantizes to fp16 before HMX multiplies: an fp16 A by a 4-bit B
        # is not a mixed-dtype GEMM, whose operands the common rule checks.
        pass

    def infer_layout(self, target, thread_nums: int):
        layouts = {self.A: make_hmx_activation_layout(self.A, self.trans_A), self.B: make_hvx_panel_layout(self.B)}
        if str(self.C.dtype) == "float16":
            layouts[self.C] = make_hmx_output_layout(self.C)
        return layouts

    def lower(self, layout_map, target, thread_bounds, thread_var, mbar_phase_expr=None):
        name = f"T.gemm_blockscaled({self.A.name}, {self.B.name}, {self.C.name}) on HMX"
        self._check_shape(name)
        if self.trans_A:
            raise ValueError(f"{name} reads A as [M, K], not transposed")
        layout = layout_map.get(self.A, None)
        if not (isinstance(layout, CroutonLayout) and layout.bits == 16 and not layout.column_tiles and not layout.transposed):
            raise ValueError(f"{name} reads A in the HMX activation layout, but it has {layout}")
        b_layout = layout_map.get(self.B, None)
        if not isinstance(b_layout, PanelLayout) or b_layout.paired or b_layout.lane != 8:
            raise ValueError(f"{name} reads B in the unpaired 4-bit panel layout, but it has {b_layout}")
        kind = self._c_kind(layout_map)
        if kind == "elements":
            raise ValueError(f"{name} writes C row-major or in Crouton tiles, not {layout_map.get(self.C, None)}")
        M, N, K = self.M, self.N, self.K
        ga, first_a = scale_group(self, "A", self.sf_a_granularity_k)
        gb, first_b = scale_group(self, "B", self.sf_b_granularity_k)
        if ga != K:
            raise ValueError(f"{name} scales whole rows of A: one factor across the call's {K} columns, not one per {ga}")
        if gb % 8:
            raise ValueError(f"{name} dequantizes B in groups of 8 columns of K: its scale groups are a multiple of 8, not {gb}")

        a, a_row_tile = self._a()
        # B's region starts on a panel: a pointer at its logical start, which
        # LowerTileOp moves through the layout to the panel's bytes.
        b = T.access_ptr(_first(self.BRegion), "r", N * K)
        panel_bytes = TILE * int(self.B.shape[-1]) * 4 // 8
        signed = str(self.B.dtype).startswith("int")

        read_sfb, ld_sfb = group_major_sfb(self.SFBRegion, layout_map, first_b, K // gb, N)

        sfa_region = self.SFARegion
        sfa_origin = _origin(sfa_region)
        if len(sfa_origin) < 2:
            raise ValueError(f"{name}: SFA {sfa_region.buffer.name} is [M, K / {ga}], a factor per row of A")
        ld_sfa = int(_strides(sfa_region.buffer)[-2])
        sfa_first = sfa_origin[:-1] + (sfa_origin[-1] + first_a,)
        sfa = T.access_ptr(sfa_region.buffer[sfa_first], "r", (M - 1) * ld_sfa + 1)

        c, ldc, aligned = self._c(kind, M, N)
        clear = self.clear_accum
        gemm = tirx.op.Op.get("tl.hexagon_hmx_gemm_blockscaled")
        normal = self.gemm_node.annotations.get("hexagon.normal_scales", False)
        if not isinstance(normal, (bool, int, tirx.IntImm)) or int(normal) not in (0, 1):
            raise ValueError("hexagon.normal_scales must be a compile-time boolean")
        flags = [_flag(signed), _flag(kind == "rows"), _flag(aligned), _flag(True), _flag(self._shared()), _flag(bool(normal))]

        @T.prim_func
        def _gemm_hmx_blockscaled() -> None:
            # Two columns of weight tiles, two staging tiles and the conversion
            # config: HMX reads one column while HVX fills the other.
            config = T.alloc_shared((CONFIG_WORDS,), "uint32", align=256)
            stage = T.alloc_shared((2 * TILE_ELEMS,), "float16", align=2048)
            w = T.alloc_shared((2 * K * TILE,), "float16", align=2048)
            T.evaluate(
                tirx.call_intrin(
                    "void",
                    gemm,
                    *flags,
                    M,
                    N,
                    K,
                    c,
                    ldc,
                    a,
                    a_row_tile,
                    b,
                    panel_bytes,
                    read_sfb(),
                    ld_sfb,
                    gb,
                    sfa,
                    ld_sfa,
                    T.Cast("bool", clear),
                    T.access_ptr(w[0], "rw", 2 * K * TILE),
                    T.access_ptr(stage[0], "rw", 2 * TILE_ELEMS),
                    T.access_ptr(config[0], "rw", CONFIG_WORDS),
                )
            )

        return _gemm_hmx_blockscaled
