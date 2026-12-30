# Integer HMX

This note records what the HMX of v73 and v79 offers beyond fp16, what was
measured on the devices, and how TileLang maps it: `T.gemm` of a `uint8` A by
an `int8` B into an exact `int32` C (#30).

## What the SDK exposes

`hmx_hexagon_protos.h` (Hexagon Tools 19.0.07) lists these operand types:

| port | types |
|---|---|
| activation | `hf` (fp16), `ub` (unsigned 8-bit), `f8` |
| weight | `hf`, `b` (signed 8-bit), `n` (4-bit, also `:2x`), `c`, `sc`, `sm`, `sbit`, `ubit`, `f8` |
| conversion | `cvt.hf`, `cvt.ub` (one byte of the accumulator), `cvt.uh` (`:2x1`, `:2x2`), `cvt.f8` |

The activation port is unsigned for integers: a signed operand goes through a
zero point. fp8 is not pursued here (it compiles for v79 but not for v73).
4-bit weights (`weight.n`) multiply 4-bit codes directly, but one accumulation
has one scale per output column, so they suit per-channel 4-bit weights, not
the per-group scales of the LFM2 bundle.

## Measured rates

A probe of the bare instructions: single thread, operands in VTCM, a
64-tile-deep (K = 2048) accumulation per output block, cycles per 32 x 32 x 32
multiply-accumulate. "With output" includes the conversions and stores of each
block (one for fp16, two bytes for int8).

| | v79 (phone) | v73 (SA8650) |
|---|---:|---:|
| fp16, MACs | 7.79 | 15.60 |
| fp16, with output | 8.00 | 15.87 |
| int8, 32 columns (`weight.b`), MACs | 3.34 | 2.90 |
| int8, 32 columns, with output | 3.42 | 3.16 |
| int8, 64 columns (`weight.b:deep`), MACs | 2.07 | 1.96 |
| int8, 64 columns, with output | 2.17 | 2.13 |

Int8 runs 2.3x (32 columns) to 3.7x (64 columns) as fast as fp16 on v79, and
5x to 7.5x on v73, whose fp16 rate is half v79's.

## Layouts and conversion (verified bit-exact on both devices)

- **Activation tile**: 64 rows x 32 K of `uint8`, 2048 bytes; element
  `(r, k)` at `(r // 4) * 128 + k * 4 + r % 4`: one HVX register holds four
  rows. A deep load reads consecutive tiles along K (range `2048 n - 1`).
- **Weight tile** (`weight.b`): 32 K x 32 columns of `int8`, 1024 bytes;
  element `(k, n)` at `(k // 4) * 128 + n * 4 + k % 4`. This is the 8-bit
  **panel layout** that HVX's `vrmpy` already reads (`tilelang/hexagon/intrinsics/panel.py`):
  a panel's 32 rows of B are consecutive weight tiles along K.
- **64 columns** (`weight.b:deep`): each K step reads 2048 bytes, the tiles of
  two consecutive 32-row panels of B at the same K position. Their products
  go to two accumulators. Convert bytes 0, 1, 2 and 3 with retain bits
  1, 1, 1 and 0 for each accumulator in turn. The final conversion clears
  the active accumulator and selects the other one.
- **Output**: `cvt.ub` takes one byte of each accumulator, after adding a
  per-column bias and shifting by a per-column amount, both from a bias bank
  (`bias = mxmem2`, 256 bytes: 32 exponent words, then 32 int32 biases). v79
  holds four banks and selects one in the conversion's control word; v73 has
  one, reloaded before each conversion. Exponent `e` selects bits
  `[24 - e, 32 - e)`: 24, 16, 8 and 0 give the four bytes. With control bit 1
  set, the byte wraps instead of saturating, and the four bytes are the exact
  two's-complement int32 (checked at K = 2048 with full-range operands). The
  output tile is stored spatially, in the activation tile layout, with store
  range `0xF00` (the fp16 range `0x700` writes only its first 32 rows).
- llama.cpp (ggml-hexagon) keeps 16 bits instead: two bytes of
  `(acc + bias) >> p`, with `p` from each column's bound and the bias folding
  in its activation zero point. That is also bit-exact as specified, but drops
  `p` low bits.

## `T.gemm` on integer HMX

`T.gemm(A, B, C, transpose_B=True)` runs on HMX when:

- A is `uint8` `[M, K]` in VTCM, in the 8-bit activation layout (an 8-bit
  `CroutonLayout`: 64 x 32 tiles, four rows a register);
- B is `int8` `[N, K]` in VTCM, in ordinary or paired 8-bit panels;
- C is `int32`, row-major, in VTCM;
- M is a multiple of 64, and N and K of 32, and each region starts on a tile.

C is exact: `C (+)= A @ B^T` in int32 (each call wraps like int32 arithmetic,
which a K below 2^31 / (255 * 128) = 65793 never reaches). It is the same
result as the HVX path (`tl_hvx_gemm_int`); other integer GEMMs stay there,
under its own rules (whole panels of B).

With whole 64-row pairs of B and whole 32-column K tiles, layout inference
prefers paired panels for an unconstrained B. This lets HMX compute 64 output
columns per weight load. An explicit ordinary panel layout keeps the
32-column path, including when N is divisible by 64. An N of 32 modulo 64,
or a region starting halfway through a pair, uses ordinary panels. A buffer
annotated as paired must be used on whole pairs.

A byte `T.copy` can also pack overlapping matrix rows. For instance, a
32-column view with strides `(8, 1)` advances eight bytes per row. The
four rows that share a register span only 56 input bytes. For a complete
32-column group and a row stride below 32, one load of that span supplies
all four rows. In the other direction, unpacking to aligned rows with a
pitch divisible by 128 writes complete groups of 128 columns with four
vector stores. Partial groups still preserve surrounding columns.

For DDR weights, annotate B with `make_hvx_panel_layout(B, paired=True)`
and pass `pack_panel(weights, 8, paired=True)` at the call site, viewed as
`torch.int8` (`.view(torch.int8)`) for a signed `int8` B. Use the
default `paired=False` in both helpers for ordinary HMX or HVX panels.
A copy from annotated DDR weights carries that layout into unannotated
VTCM staging. DMA moves one or more complete pairs and can slice K on
32-column boundaries. Pairing changes the byte order at each K step and
preserves the number of bytes in the buffer.

A call accumulates each 64 x 32 or 64 x 64 output tile over its whole K.
It converts each 32-column half into four byte planes. Double buffering
lets HVX join the previous tile's planes into rows of C while HMX multiplies
the next tile. In a worker pool one tile occupies the HMX unit per turn,
and HVX runs the epilogue after releasing it.

The following device measurements used ordinary **32-column int8** weights.
The figures are cycles per 32 x 32 x 32 over 50 `T.gemm` calls with operands
in VTCM (fp16 into fp32 C, int8 into int32 C).

| M x N x K | v79 fp16 | v79 int8 | v73 fp16 | v73 int8 |
|---|---:|---:|---:|---:|
| 128 x 256 x 2048 | 8.35 | 3.76 | 16.34 | 3.77 |
| 256 x 256 x 2048 | 8.29 | 3.65 | 16.30 | 3.65 |
| 128 x 256 x 8192 | 8.12 | 3.56 | 16.08 | 3.20 |

Why A is unsigned: HMX has no signed activation. A signed A would need its
buffer to hold `a ^ 0x80` instead of `a`, a value encoding that TileLang's
layouts (index maps) do not express. Quantized activations usually carry a
zero point anyway. For `A = q + 128`, `A @ B^T = q @ B^T + 128 * colsum(B)`;
the caller subtracts the column sums, which are constants for weights.

For whole ordinary or paired byte panels in VTCM, `T.reduce_sum(B, sums, dim=1)`
and `T.reduce_abssum(B, l1, dim=1)` accumulate into one row-major int32 value
per output channel. The absolute sum reads the same packed weights directly
and counts signed byte `-128` as magnitude 128.

## A per-column shift into int16

An overwritten integer accumulator can feed an ordinary parallel map:

```python
ci = T.alloc_fragment((M, N), "int32")
T.gemm(a, b, ci, transpose_B=True, clear_accum=True)
for i, j in T.Parallel(M, N):
    y[i, j] = T.Cast("int16", (ci[i, j] + bias[j]) >> shift[j])
```

Use int32 column vectors in VTCM and an int16 destination with contiguous columns.
The map must immediately follow the GEMM, cover its entire output region and be
the sole reader of the private accumulator. A shared accumulator also qualifies.
A local used only by this pair can take fragment ownership. Accumulating into an
existing C, reading C elsewhere or using row-dependent metadata keeps the
ordinary GEMM and map. Stored int16 rows use the destination's leading dimension.

For a shift `p` from 0 through 16, the exponents `24 - p` and `16 - p`
select consecutive bytes of the biased sum. Both conversions use wrap mode,
so int32 addition wraps and narrowing keeps the low 16 shifted bits. The
caller can include a zero-point correction or a rounding offset in the bias.
The compiler adds only the bias supplied by the map.

Use shift counts from 0 through 31 for int32. The kernel checks them once
per 32- or 64-column band. If any lane falls
outside that range, HMX emits the four exact bytes for that band. HVX performs
the original word add, arithmetic right shift and truncation in registers.
For example, a shift of 31 preserves the sign of the wrapped sum. Both paths
write the int16 destination directly and need at most one tile of four-plane
scratch, independent of M and N.

On v73, each byte conversion reloads the unit's single bank. On v79,
ordinary panels use two banks for the two-byte path and paired panels use
four. Workers reload their banks after acquiring the shared HMX unit and
join the planes after releasing it. An exclusive caller can join one
two-byte result while HMX multiplies its next row tile.

## Saturating per-column scales into uint8

An integer scale can be supplied as a normalized multiplier and shift.
For example, for scales from `2**-18` up to (but excluding) two, choose
`gain / 1024 * 2**(-shift)` with `gain` in 1024 through 2047 and `shift`
in 0 through 18. Bias is in accumulator units. This map keeps four
fractional bits **before** multiplying. Moving that truncation after
the multiply changes the result.

```python
acc = T.alloc_shared((M, N), "int32")
q = T.alloc_shared((M, N), "uint8")
T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
for i, j in T.Parallel(M, N):
    x = T.clamp(acc[i, j] + bias[j], 0, 1 << 26)
    s = T.clamp(shift[j], 0, 18)
    g = T.clamp(gain[j], 1024, 2047)
    fixed = (x << 4) >> s
    q[i, j] = T.Cast("uint8", T.min(255, (T.min(4096, fixed) * g) >> 14))
T.copy(q, dst)
```

The two input caps prevent signed overflow. Even at the smallest scale
a sum of `2**26` saturates, and even at the smallest gain a fixed-point
value of 4096 saturates. The int32 addition itself wraps. When a column's
bias plus the worst possible dot product could overflow, that column band
takes the four exact byte planes and applies the map in vector registers.

Use aligned int32 column vectors in VTCM, a private accumulator with no
other reader and a full, contiguous output map. When the sole use of
`q` is a whole copy to a separate VTCM matrix with
`make_hmx_activation_layout(dst)`, HMX can store straight into its
2048-byte aligned tiles. Otherwise it converts through tile scratch.
The lowering also accepts column expressions with provably equivalent
ranges, for example a multiplier of `1024 + (fraction[j] & 1023)`.
It leaves partial maps, wrapping byte casts and row-dependent parameters
on the ordinary GEMM path.

### A second byte input

A residual sum can keep five fractional bits until the final addition.
Use two whole, row-ordered Crouton tiles or matrices for `skip` and
`dst`. They can be the same buffer. Use private row-major temporaries
`other` and `q` for the two layout copies. The product has a wrapping
low byte and a saturating high byte. Subtracting 32768 recenters that
pair of bytes into the signed halfword range.

```python
T.copy(skip, other)
T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
for i, j in T.Parallel(M, N):
    v = (acc[i, j] + bias[j]) >> T.clamp(shift[j], 0, 12)
    x = (v & 255) + (T.clamp(v >> 8, 0, 255) << 8) - 32768
    g = T.clamp(gain[j], 0, 32767)
    f = T.clamp(factor[j], 0, 32767)
    first = (x * g + 16384) >> 15
    second = (T.Cast("int32", other[i, j]) * f + 128) >> 8
    q[i, j] = T.Cast("uint8", T.clamp((first + second + 16) >> 5, 0, 255))
T.copy(q, dst)
```

The factors are int32 column vectors. A single `factor[0]` can also
scale the entire second input. The lowering keeps the two rounding
steps independent. It leaves the copies in place if either row-major
temporary is observable elsewhere or if the bounds cannot be proved.

## Using it for a quantized prefill

LFM2's prefill GEMMs keep fp16 activations today and dequantize the 4-bit
weights to fp16 tiles on HVX (`tl_crouton_dequant4`). An integer prefill
quantizes each activation row to uint8 and requantizes each 4-bit weight group
into int8 per output channel (the group scales do not fit one accumulation).
Both are lossy; the model-level study and the measured prefill are in the LFM2
example's documentation.

## Maxima of neighboring rows in byte Crouton layout

Use ordinary loops between two layout copies for the maximum of two or
three consecutive rows at stride one or two. This example takes three
rows at stride two. The left edge repeats row zero. With unsigned bytes
this gives the same maximum as padding with zero.

```python
# x and y have the HMX activation layout. a and b are private row-major tiles.
T.copy(x[: 2 * rows, :], a)
for i in T.serial(rows):
    for j in T.Parallel(cols):
        b[i, j] = T.max(a[T.max(2 * i - 1, 0), j], T.max(a[2 * i, j], a[2 * i + 1, j]))
T.copy(b, y[start : start + rows, :])
```

For a forward window, use rows `i * stride`, `i * stride + 1` and optionally
`i * stride + 2`. The window can also start one row earlier as above.
Include any extra rows in the input copy or clamp taps to its last row.
The input copy must cover at least `rows * stride` rows.

When `rows` and `start` are multiples of four and `cols` spans whole
32-column tiles, HVX can compute the selected maxima directly in
the packed layout. The source and destination must be disjoint. A
different window or an extra use of a staging buffer keeps the copies.

## Shifted rows of byte tiles on v73

The saturating byte path can read a sequence of contiguous 64-row slices
directly from tiled activations. For example, these three slices start at
rows 1, 64 and 127 in a 192-row input with 64 channels.

```python
a = T.alloc_shared((64, 192), "uint8")
for i, j in T.Parallel(64, 192):
    a[i, j] = x[i + 1 + (j // 64) * 63, j % 64]
T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
```

Use the saturating per-column map above immediately after the product.
The source `x` has the byte activation layout in grid VTCM and starts on
a 2 KiB tile boundary. The compiler checks a whole-row extent for each
slice, private storage, a single use of `a`, and paired weights. This
path supports up to 16 slices, each 64 channels wide, with one output row
tile. Other patterns keep the explicit gather.

An aligned slice uses a deep read. A shifted slice takes one
`activation.ub:single` read per 32 channels. Each read joins the suffix
of one tile to the prefix of the next tile in the same channel panel.
The weight panels follow the same order as in the materialized product.
The byte addressing here is based on v73 experiments. The compiler does
not synthesize padding or extend the available input region.
