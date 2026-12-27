#pragma once
// Copies between Crouton matrices in VTCM and strided matrices (T.copy),
// reductions of Crouton matrices along rows or columns (T.reduce_*), the
// stores of HMX output tiles into a gemm's C (T.gemm), and HMX weight tiles
// dequantized from 4-bit panels (T.gemm_blockscaled).
//
// A Crouton tile is 32x32 fp16 stored as interleaved row pairs: element (r, c)
// of a tile sits at (r / 2) * 64 + c * 2 + r % 2, so one HVX register holds a
// row pair. A Crouton matrix orders its tiles by rows or by columns
// (src/hexagon/layout/crouton.h). The copies work in matrix coordinates: the
// region [r0, r0 + rows) x [c0, c0 + cols) of the Crouton matrix, and the
// strided matrix element (r0 + i, c0 + j) at m[i * rs + j * cs], which may be
// in DDR or VTCM, fp16 or fp32 (converted on the way).
#include <hexagon_types.h>
#include <stdint.h>
#include <tl_templates/hexagon/common.h>
#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_reduce.h>

#include <type_traits>

#ifndef TL_DEVICE
#define TL_DEVICE static inline __attribute__((always_inline))
#endif

// The offset of matrix element (r, c) in a Crouton matrix with `row_tiles` x
// `col_tiles` tiles.
template <bool ColumnTiles>
TL_DEVICE int tl_crouton_offset(int r, int c, int row_tiles, int col_tiles) {
  int tile = ColumnTiles ? (c >> 5) * row_tiles + (r >> 5)
                         : (r >> 5) * col_tiles + (c >> 5);
  return (tile << 10) + ((r & 31) >> 1) * 64 + (c & 31) * 2 + (r & 1);
}

// Exact half narrowing on older HVX; keep v79's existing packing arithmetic.
TL_DEVICE HVX_Vector tl_crouton_narrow(HVX_Vector even, HVX_Vector odd) {
#if __HVX_ARCH__ < 79
  return tl_hvx_convert_sf_to_hf(even, odd);
#else
  HVX_Vector zero = Q6_V_vzero();
  return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
      Q6_Vqf32_vadd_VsfVsf(odd, zero), Q6_Vqf32_vadd_VsfVsf(even, zero)));
#endif
}

// The first `n` (<= 32) elements of two rows, interleaved into one register:
// lanes 2j and 2j + 1 are row0[j] and row1[j], as fp16.
template <typename M>
TL_DEVICE HVX_Vector tl_crouton_interleave(const M *row0, const M *row1,
                                           int n) {
  constexpr int B = static_cast<int>(sizeof(M));
  HVX_Vector lo = tl_hvx_load_bytes(row0, n * B);
  HVX_Vector hi = tl_hvx_load_bytes(row1, n * B);
  if constexpr (std::is_same_v<M, half>) {
    return Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -2));
  } else {
    static_assert(std::is_same_v<M, float>, "fp16 or fp32 matrices");
    return tl_crouton_narrow(lo, hi);
  }
}

// The inverse: the first `n` lanes of each row of the row pair in `v` to two
// rows.
template <typename M>
TL_DEVICE void tl_crouton_deinterleave(HVX_Vector v, M *row0, M *row1, int n) {
  constexpr int B = static_cast<int>(sizeof(M));
  if constexpr (std::is_same_v<M, half>) {
    HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -2);
    tl_hvx_store_bytes(row0, Q6_V_lo_W(d), n * B);
    tl_hvx_store_bytes(row1, Q6_V_hi_W(d), n * B);
  } else {
    static_assert(std::is_same_v<M, float>, "fp16 or fp32 matrices");
#if __HVX_ARCH__ < 79
    HVX_VectorPair w = tl_hvx_convert_hf_to_sf(v);
    tl_hvx_store_bytes(row0, Q6_V_lo_W(w), n * B);
    tl_hvx_store_bytes(row1, Q6_V_hi_W(w), n * B);
#else
    // Preserve v79's conversion at each store: combining the converted
    // vectors into a pair changes qfloat code generation in copy loops.
    HVX_VectorPair w = Q6_Wqf32_vmpy_VhfVhf(v, Q6_Vh_vsplat_R(0x3c00));
    tl_hvx_store_bytes(row0, Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w)), n * B);
    tl_hvx_store_bytes(row1, Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w)), n * B);
#endif
  }
}

// One element at a time, through the Crouton offsets.
template <bool Pack, bool ColumnTiles, typename M>
TL_DEVICE void tl_crouton_copy_elements(half *crouton, int row_tiles,
                                        int col_tiles, int r0, int c0, int i0,
                                        int i1, int cols, M *m, int rs,
                                        int cs) {
  for (int i = i0; i < i1; ++i)
    for (int j = 0; j < cols; ++j) {
      half &x = crouton[tl_crouton_offset<ColumnTiles>(r0 + i, c0 + j,
                                                       row_tiles, col_tiles)];
      M &y = m[i * rs + j * cs];
      if constexpr (Pack)
        x = static_cast<half>(y);
      else
        y = static_cast<M>(x);
    }
}

// Row pairs [i0, i1) (even r0 + i0) over whole tiles, columns [0, cols) with
// c0 on a tile boundary and cols a multiple of the step: two fp16 tiles per
// shuffle, or one tile of fp32 rows per conversion. Counted loops, so that
// clang unrolls and pipelines them.
template <bool Pack, bool ColumnTiles, bool Aligned, typename M>
TL_DEVICE void tl_crouton_copy_tiles(half *crouton, int row_tiles,
                                     int col_tiles, int r0, int c0, int i0,
                                     int i1, int cols, M *m, int rs) {
  constexpr bool fp16 = std::is_same_v<M, half>;
  constexpr int step = fp16 ? 64 : 32;
  for (int i = i0; i < i1; i += 2) {
    int r = r0 + i;
    M *row0 = m + i * rs;
    M *row1 = row0 + rs;
    for (int j = 0; j < cols; j += step) {
      half *pair = crouton + tl_crouton_offset<ColumnTiles>(
                                 r, c0 + j, row_tiles, col_tiles);
      if constexpr (fp16) {
        half *next = crouton + tl_crouton_offset<ColumnTiles>(
                                   r, c0 + j + 32, row_tiles, col_tiles);
        if constexpr (Pack) {
          HVX_VectorPair s =
              Q6_W_vshuff_VVR(tl_hvx_load<Aligned>(row1 + j),
                              tl_hvx_load<Aligned>(row0 + j), -2);
          *reinterpret_cast<HVX_Vector *>(pair) = Q6_V_lo_W(s);
          *reinterpret_cast<HVX_Vector *>(next) = Q6_V_hi_W(s);
        } else {
          HVX_VectorPair d =
              Q6_W_vdeal_VVR(*reinterpret_cast<const HVX_Vector *>(next),
                             *reinterpret_cast<const HVX_Vector *>(pair), -2);
          tl_hvx_store<Aligned>(row0 + j, Q6_V_lo_W(d));
          tl_hvx_store<Aligned>(row1 + j, Q6_V_hi_W(d));
        }
      } else if constexpr (Pack) {
        *reinterpret_cast<HVX_Vector *>(pair) = tl_crouton_narrow(
            tl_hvx_load<Aligned>(row0 + j), tl_hvx_load<Aligned>(row1 + j));
      } else {
#if __HVX_ARCH__ < 79
        HVX_VectorPair w = tl_hvx_convert_hf_to_sf(
            *reinterpret_cast<const HVX_Vector *>(pair));
        tl_hvx_store<Aligned>(row0 + j, Q6_V_lo_W(w));
        tl_hvx_store<Aligned>(row1 + j, Q6_V_hi_W(w));
#else
        HVX_VectorPair w =
            Q6_Wqf32_vmpy_VhfVhf(*reinterpret_cast<const HVX_Vector *>(pair),
                                 Q6_Vh_vsplat_R(0x3c00));
        tl_hvx_store<Aligned>(row0 + j, Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w)));
        tl_hvx_store<Aligned>(row1 + j, Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w)));
#endif
      }
    }
  }
}

// Matrix rows contiguous (cs == 1): one register per row pair and tile.
template <bool Pack, bool ColumnTiles, typename M>
TL_DEVICE void tl_crouton_copy_rows(half *crouton, int row_tiles, int col_tiles,
                                    int r0, int c0, int rows, int cols, M *m,
                                    int rs) {
  // Rows outside whole row pairs: a leading odd row and a trailing one.
  int first = r0 & 1;
  int last = first + ((rows - first) & ~1);
  tl_crouton_copy_elements<Pack, ColumnTiles>(crouton, row_tiles, col_tiles, r0,
                                              c0, 0, first, cols, m, rs, 1);
  tl_crouton_copy_elements<Pack, ColumnTiles>(crouton, row_tiles, col_tiles, r0,
                                              c0, last, rows, cols, m, rs, 1);
  constexpr int step = std::is_same_v<M, half> ? 64 : 32;
  if ((c0 & 31) == 0 && cols % step == 0) {
    if ((reinterpret_cast<uintptr_t>(m) & 127) == 0 &&
        (rs * static_cast<int>(sizeof(M))) % 128 == 0)
      tl_crouton_copy_tiles<Pack, ColumnTiles, true>(
          crouton, row_tiles, col_tiles, r0, c0, first, last, cols, m, rs);
    else
      tl_crouton_copy_tiles<Pack, ColumnTiles, false>(
          crouton, row_tiles, col_tiles, r0, c0, first, last, cols, m, rs);
    return;
  }
  for (int i = first; i < last; i += 2) {
    int r = r0 + i;
    M *row0 = m + i * rs;
    M *row1 = row0 + rs;
    for (int j = 0; j < cols;) {
      int c = c0 + j;
      int lane = c & 31;
      int n = 32 - lane < cols - j ? 32 - lane : cols - j;
      // The row pair's register, at lane 0 of its tile.
      half *pair = crouton + tl_crouton_offset<ColumnTiles>(
                                 r, c - lane, row_tiles, col_tiles);
      if constexpr (std::is_same_v<M, half>) {
        if (lane == 0 && cols - j >= 64) {
          // fp16 rows of 64 columns fill two tiles' registers in one shuffle.
          half *next = crouton + tl_crouton_offset<ColumnTiles>(
                                     r, c + 32, row_tiles, col_tiles);
          if constexpr (Pack) {
            HVX_VectorPair s = Q6_W_vshuff_VVR(tl_hvx_loadu(row1 + j),
                                               tl_hvx_loadu(row0 + j), -2);
            *reinterpret_cast<HVX_Vector *>(pair) = Q6_V_lo_W(s);
            *reinterpret_cast<HVX_Vector *>(next) = Q6_V_hi_W(s);
          } else {
            HVX_VectorPair d =
                Q6_W_vdeal_VVR(*reinterpret_cast<const HVX_Vector *>(next),
                               *reinterpret_cast<const HVX_Vector *>(pair), -2);
            tl_hvx_storeu(row0 + j, Q6_V_lo_W(d));
            tl_hvx_storeu(row1 + j, Q6_V_hi_W(d));
          }
          j += 64;
          continue;
        }
      }
      if constexpr (Pack) {
        tl_hvx_store_bytes(pair + 2 * lane,
                           tl_crouton_interleave(row0 + j, row1 + j, n), 4 * n);
      } else {
        HVX_Vector v = *reinterpret_cast<const HVX_Vector *>(pair);
        tl_crouton_deinterleave(Q6_V_vror_VR(v, 4 * lane), row0 + j, row1 + j,
                                n);
      }
      j += n;
    }
  }
}

// One butterfly stage of a 32x32 transpose of 32-bit words.
template <int Step>
TL_DEVICE void tl_crouton_transpose_stage(HVX_Vector (&v)[32]) {
#pragma clang loop unroll(full)
  for (int base = 0; base < 32; base += 2 * Step) {
#pragma clang loop unroll(full)
    for (int j = 0; j < Step; ++j) {
      HVX_VectorPair p =
          Q6_W_vshuff_VVR(v[base + j + Step], v[base + j], -4 * Step);
      v[base + j] = Q6_V_lo_W(p);
      v[base + j + Step] = Q6_V_hi_W(p);
    }
  }
}

TL_DEVICE void tl_crouton_transpose(HVX_Vector (&v)[32]) {
  tl_crouton_transpose_stage<1>(v);
  tl_crouton_transpose_stage<2>(v);
  tl_crouton_transpose_stage<4>(v);
  tl_crouton_transpose_stage<8>(v);
  tl_crouton_transpose_stage<16>(v);
}

// The butterfly leaves row pair p in register bitreverse5(p).
TL_DEVICE int tl_crouton_pair_register(int p) {
  return ((p & 1) << 4) | ((p & 2) << 2) | (p & 4) | ((p & 8) >> 2) |
         ((p & 16) >> 4);
}

// 64 rows of a matrix column that is contiguous, as the 64 fp16 halves of a
// register in row order. fp32 rows deal into the even rows and the odd rows,
// which the conversion to fp16 interleaves back.
template <bool Aligned, typename M>
TL_DEVICE HVX_Vector tl_crouton_load_column(const M *m) {
  if constexpr (std::is_same_v<M, half>) {
    return tl_hvx_load<Aligned>(m);
  } else {
    HVX_VectorPair d = Q6_W_vdeal_VVR(tl_hvx_load<Aligned>(m + 32),
                                      tl_hvx_load<Aligned>(m), -4);
    return tl_crouton_narrow(Q6_V_lo_W(d), Q6_V_hi_W(d));
  }
}

// Packs 64 matrix rows x 32 columns of a column-contiguous fp16 or fp32
// matrix (rs == 1): the 32 columns, 64 halves each, are 32 registers of
// row-pair words, whose word transpose is the 32 row-pair registers of two
// tiles. `second` is the offset from the first tile to the second, 32 rows
// down.
template <bool Aligned, typename M>
TL_DEVICE void tl_crouton_pack_transposed_block(half *tile, int second,
                                                const M *m, int cs) {
  HVX_Vector v[32];
#pragma clang loop unroll(full)
  for (int c = 0; c < 32; ++c)
    v[c] = tl_crouton_load_column<Aligned>(m + c * cs);
  tl_crouton_transpose(v);
#pragma clang loop unroll(full)
  for (int p = 0; p < 32; ++p) {
    int at = tl_crouton_pair_register(p);
    *reinterpret_cast<HVX_Vector *>(tile + (p >> 4) * second + (p & 15) * 64) =
        v[at];
  }
}

// Packs the blocks of 64 rows x 32 columns in [0, rows) x [0, cols) of a
// column-contiguous matrix, r0 and c0 on tile boundaries. One block at a time:
// its 32 registers fill the register file.
template <bool ColumnTiles, bool Aligned, typename M>
TL_DEVICE void
tl_crouton_pack_transposed(half *crouton, int row_tiles, int col_tiles, int r0,
                           int c0, int rows, int cols, const M *m, int cs) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < rows; i += 64)
#pragma clang loop unroll(disable)
    for (int j = 0; j < cols; j += 32) {
      int at =
          tl_crouton_offset<ColumnTiles>(r0 + i, c0 + j, row_tiles, col_tiles);
      int second = tl_crouton_offset<ColumnTiles>(r0 + i + 32, c0 + j,
                                                  row_tiles, col_tiles) -
                   at;
      tl_crouton_pack_transposed_block<Aligned>(crouton + at, second,
                                                m + i + j * cs, cs);
    }
}

// Transpose complete row pairs inside one tile. A column of at most
// 32 rows fits in the low half of a register after narrowing. The unused
// columns and upper words never reach the destination.
template <typename M>
TL_DEVICE void tl_crouton_pack_transposed_tile(half *dst, int rows, int cols,
                                               const M *m, int cs) {
  HVX_Vector v[32] = {};
  for (int j = 0; j < cols; ++j) {
    HVX_Vector x = tl_hvx_load_bytes(m + j * cs, rows * sizeof(M));
    if constexpr (std::is_same_v<M, half>) {
      v[j] = x;
    } else {
      // Match the scalar casts this path replaces, including signed zero
      // and NaN payloads, also on targets whose native vcvt changes them.
      HVX_Vector h =
          tl_hvx_as_vector(tl_hvx_narrow_float_bits(tl_hvx_as_u32(x)));
      v[j] = Q6_Vh_vpacke_VwVw(h, h);
    }
  }
  tl_crouton_transpose(v);
#pragma clang loop unroll(full)
  for (int p = 0; p < 16; ++p) {
    if (2 * p < rows) {
      HVX_Vector pair = v[tl_crouton_pair_register(p)];
      if (cols == 32)
        *reinterpret_cast<HVX_Vector *>(dst + p * 64) = pair;
      else
        tl_hvx_store_bytes(dst + p * 64, pair, 4 * cols);
    }
  }
}

template <bool ColumnTiles, typename M>
TL_DEVICE void tl_crouton_pack_transposed_edges(half *crouton, int row_tiles,
                                                int col_tiles, int r0, int c0,
                                                int rows, int cols, M *m,
                                                int cs) {
  if (!rows || !cols)
    return;
  int first = r0 & 1;
  int last = first + ((rows - first) & ~1);
  tl_crouton_copy_elements<true, ColumnTiles>(crouton, row_tiles, col_tiles, r0,
                                              c0, 0, first, cols, m, 1, cs);
  tl_crouton_copy_elements<true, ColumnTiles>(crouton, row_tiles, col_tiles, r0,
                                              c0, last, rows, cols, m, 1, cs);
  for (int i = first; i < last;) {
    int r = r0 + i;
    int nr = 32 - (r & 31);
    if (nr > last - i)
      nr = last - i;
    for (int j = 0; j < cols;) {
      int c = c0 + j;
      int nc = 32 - (c & 31);
      if (nc > cols - j)
        nc = cols - j;
      int at = tl_crouton_offset<ColumnTiles>(r, c, row_tiles, col_tiles);
      tl_crouton_pack_transposed_tile(crouton + at, nr, nc, m + i + j * cs, cs);
      j += nc;
    }
    i += nr;
  }
}

// Copies the region [r0, r0 + rows) x [c0, c0 + cols) between a Crouton
// matrix and the strided matrix m (see the top of this file).
template <bool Pack, bool ColumnTiles, typename M>
TL_DEVICE void tl_crouton_copy(half *crouton, int row_tiles, int col_tiles,
                               int r0, int c0, int rows, int cols, M *m, int rs,
                               int cs) {
  if (cs == 1) {
    tl_crouton_copy_rows<Pack, ColumnTiles>(crouton, row_tiles, col_tiles, r0,
                                            c0, rows, cols, m, rs);
    return;
  }
  if constexpr (Pack) {
    if (rs == 1) {
      // Keep the two-tile path for aligned regions. Split the rest at
      // tile boundaries so each masked store stays in a single row pair.
      bool aligned = (r0 & 31) == 0 && (c0 & 31) == 0;
      int block_rows = aligned ? rows & ~63 : 0, block_cols = cols & ~31;
      if ((reinterpret_cast<uintptr_t>(m) & 127) == 0 &&
          (cs * static_cast<int>(sizeof(M))) % 128 == 0)
        tl_crouton_pack_transposed<ColumnTiles, true>(
            crouton, row_tiles, col_tiles, r0, c0, block_rows, block_cols, m,
            cs);
      else
        tl_crouton_pack_transposed<ColumnTiles, false>(
            crouton, row_tiles, col_tiles, r0, c0, block_rows, block_cols, m,
            cs);
      if (block_rows < rows)
        tl_crouton_pack_transposed_edges<ColumnTiles>(
            crouton, row_tiles, col_tiles, r0 + block_rows, c0,
            rows - block_rows, cols, m + block_rows, cs);
      if (block_rows && block_cols < cols)
        tl_crouton_pack_transposed_edges<ColumnTiles>(
            crouton, row_tiles, col_tiles, r0, c0 + block_cols, block_rows,
            cols - block_cols, m + block_cols * cs, cs);
      return;
    }
  }
  tl_crouton_copy_elements<Pack, ColumnTiles>(crouton, row_tiles, col_tiles, r0,
                                              c0, 0, rows, cols, m, rs, cs);
}

// Four complete byte rows of 128 columns, row stride rs, fill the registers of
// four adjacent Crouton tiles from `group` on.
template <bool Aligned, typename Byte>
TL_DEVICE void tl_crouton_pack_four_rows(Byte *group, const Byte *row, int rs,
                                         int count) {
  for (int g = 0; g < count; ++g, group += 4 * 2048, row += 128) {
    HVX_VectorPair a = Q6_W_vshuff_VVR(tl_hvx_load<Aligned>(row + rs),
                                       tl_hvx_load<Aligned>(row), -1);
    HVX_VectorPair b = Q6_W_vshuff_VVR(tl_hvx_load<Aligned>(row + 3 * rs),
                                       tl_hvx_load<Aligned>(row + 2 * rs), -1);
    HVX_VectorPair lo = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -2);
    HVX_VectorPair hi = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -2);
    *reinterpret_cast<HVX_Vector *>(group) = Q6_V_lo_W(lo);
    *reinterpret_cast<HVX_Vector *>(group + 2048) = Q6_V_hi_W(lo);
    *reinterpret_cast<HVX_Vector *>(group + 4096) = Q6_V_lo_W(hi);
    *reinterpret_cast<HVX_Vector *>(group + 6144) = Q6_V_hi_W(hi);
  }
}

// A byte Crouton word holds four rows of one column. Shift across word
// boundaries using the adjacent groups in that column. For an unsigned
// maximum, zeros outside the matrix act like a repeated endpoint.
TL_DEVICE HVX_Vector tl_crouton_window4(HVX_Vector prev, HVX_Vector x,
                                        HVX_Vector next, int stride, int left,
                                        int right) {
  HVX_Vector result = x;
  if (right) {
    HVX_Vector v = Q6_Vuw_vlsr_VuwR(x, 8);
    // At stride two lane three is discarded by the even-lane pack.
    if (stride == 1)
      v = Q6_V_vor_VV(v, Q6_Vw_vasl_VwR(next, 24));
    result = Q6_Vub_vmax_VubVub(result, v);
  }
  if (left) {
    HVX_Vector v =
        Q6_V_vor_VV(Q6_Vw_vasl_VwR(x, 8), Q6_Vuw_vlsr_VuwR(prev, 24));
    result = Q6_Vub_vmax_VubVub(result, v);
  }
  if (right == 2) {
    HVX_Vector v =
        Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(x, 16), Q6_Vw_vasl_VwR(next, 16));
    result = Q6_Vub_vmax_VubVub(result, v);
  }
  return result;
}

TL_DEVICE void tl_crouton_window_max(uint8_t *dst, const uint8_t *src, int r0,
                                     int rows, int col_tiles, int stride,
                                     int left, int right, int extra) {
  for (int j = 0; j < col_tiles; ++j) {
    auto offset = [=](int group) {
      return ((group / 16) * col_tiles + j) * 2048 + (group % 16) * 128;
    };
    HVX_Vector prev = Q6_V_vzero();
    for (int q = 0; q < rows / 4; ++q) {
      int i = q * stride;
      HVX_Vector a = tl_hvx_loadu(src + offset(i));
      HVX_Vector next = Q6_V_vzero();
      // At stride two only even lanes survive, so a one-row lookahead
      // stays in the current register. Never read a missing final group.
      if (right >= stride && (q + 1 < rows / 4 || extra)) {
        next = tl_hvx_loadu(src + offset(i + stride));
        if (stride == 1 && right == 2 && extra == 1 && q + 1 == rows / 4)
          next = Q6_V_vand_VV(next, Q6_V_vsplat_R(255));
      }
      HVX_Vector result;
      if (stride == 1) {
        result = tl_crouton_window4(prev, a, next, stride, left, right);
        prev = a;
      } else {
        HVX_Vector b = tl_hvx_loadu(src + offset(i + 1));
        HVX_Vector first = tl_crouton_window4(prev, a, b, stride, left, right);
        HVX_Vector last = tl_crouton_window4(a, b, next, stride, left, right);
        result = Q6_Vh_vshuff_Vh(Q6_Vb_vpacke_VhVh(last, first));
        prev = b;
      }
      tl_hvx_storeu(dst + offset(r0 / 4 + q), result);
    }
  }
}

// Four byte rows per register. Split each row at tile boundaries so the
// masked stores also preserve columns outside a copied region.
template <bool Pack, bool ColumnTiles, typename Byte,
          std::enable_if_t<sizeof(Byte) == 1, int> = 0>
TL_DEVICE void tl_crouton_copy(Byte *tiles, int, int col_tiles, int r0, int c0,
                               int rows, int cols, Byte *m, int rs, int cs) {
  static_assert(!ColumnTiles, "8-bit Crouton tiles are ordered by rows");
  for (int i = 0; i < rows;) {
    int r = r0 + i;
    bool four = cs == 1 && !(r & 3) && rows - i >= 4;
    int j = 0;
    if constexpr (Pack) {
      if (four && !(c0 & 31)) {
        // Four complete input registers fill four adjacent Crouton tiles.
        // Rows of whole registers load aligned: an unaligned load costs two
        // loads and an align, and its address arithmetic, per register.
        Byte *group = tiles + ((r / 64) * col_tiles + c0 / 32) * 2048 +
                      ((r & 63) / 4) * 128;
        Byte *row = m + i * rs;
        int count = cols / 128;
        if (!(reinterpret_cast<uintptr_t>(row) & 127) && !(rs & 127))
          tl_crouton_pack_four_rows<true>(group, row, rs, count);
        else
          tl_crouton_pack_four_rows<false>(group, row, rs, count);
        j = count * 128;
      }
    } else if (four && rs >= cols && !(c0 & 31) && !(rs & 127) &&
               !(reinterpret_cast<uintptr_t>(m) & 127)) {
      // Invert the four-row pack, writing a full vector per row.
      for (; j + 128 <= cols; j += 128) {
        auto *src = reinterpret_cast<HVX_Vector *>(
            tiles + ((r / 64) * col_tiles + (c0 + j) / 32) * 2048 +
            ((r & 63) / 4) * 128);
        auto *row = m + i * rs + j;
        HVX_VectorPair a = Q6_W_vdeal_VVR(src[16], src[0], -2);
        HVX_VectorPair b = Q6_W_vdeal_VVR(src[48], src[32], -2);
        HVX_VectorPair lo = Q6_W_vdeal_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -1);
        HVX_VectorPair hi = Q6_W_vdeal_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -1);
        *reinterpret_cast<HVX_Vector *>(row) = Q6_V_lo_W(lo);
        *reinterpret_cast<HVX_Vector *>(row + rs) = Q6_V_hi_W(lo);
        *reinterpret_cast<HVX_Vector *>(row + 2 * rs) = Q6_V_lo_W(hi);
        *reinterpret_cast<HVX_Vector *>(row + 3 * rs) = Q6_V_hi_W(hi);
      }
    }
    for (; j < cols;) {
      int c = c0 + j;
      int n = 32 - (c & 31);
      if (n > cols - j)
        n = cols - j;
      Byte *group =
          tiles + ((r / 64) * col_tiles + c / 32) * 2048 + ((r & 63) / 4) * 128;
      Byte *p = group + (c & 31) * 4;
      Byte *row = m + i * rs + j * cs;
      if (!four) {
        for (int k = 0; k < n; ++k) {
          if constexpr (Pack)
            p[k * 4 + (r & 3)] = row[k * cs];
          else
            row[k * cs] = p[k * 4 + (r & 3)];
        }
      } else if constexpr (Pack) {
        // Adjacent rows can overlap. If all four fit in a single register,
        // make the pairs (0, 2) and (1, 3) from one window and interleave.
        if (rs >= 0 && rs < 32 && n == 32) {
          HVX_Vector x = tl_hvx_load_bytes(row, 32 + 3 * rs);
          HVX_Vector pair =
              Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(x, 2 * rs), x, -1));
          HVX_Vector v =
              Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(pair, 2 * rs), pair, -1));
          *reinterpret_cast<HVX_Vector *>(group) = v;
          j += n;
          continue;
        }
        HVX_Vector v01 = Q6_V_lo_W(Q6_W_vshuff_VVR(
            tl_hvx_load_bytes(row + rs, n), tl_hvx_load_bytes(row, n), -1));
        HVX_Vector v23 =
            Q6_V_lo_W(Q6_W_vshuff_VVR(tl_hvx_load_bytes(row + 3 * rs, n),
                                      tl_hvx_load_bytes(row + 2 * rs, n), -1));
        HVX_Vector v = Q6_V_lo_W(Q6_W_vshuff_VVR(v23, v01, -2));
        if (n == 32)
          *reinterpret_cast<HVX_Vector *>(group) = v;
        else
          tl_hvx_store_bytes(p, v, 4 * n);
      } else {
        HVX_Vector v = Q6_V_vror_VR(
            *reinterpret_cast<const HVX_Vector *>(group), (c & 31) * 4);
        HVX_VectorPair pairs = Q6_W_vdeal_VVR(v, v, -2);
        HVX_VectorPair r01 =
            Q6_W_vdeal_VVR(Q6_V_lo_W(pairs), Q6_V_lo_W(pairs), -1);
        HVX_VectorPair r23 =
            Q6_W_vdeal_VVR(Q6_V_hi_W(pairs), Q6_V_hi_W(pairs), -1);
        tl_hvx_store_bytes(row, Q6_V_lo_W(r01), n);
        tl_hvx_store_bytes(row + rs, Q6_V_hi_W(r01), n);
        tl_hvx_store_bytes(row + 2 * rs, Q6_V_lo_W(r23), n);
        tl_hvx_store_bytes(row + 3 * rs, Q6_V_hi_W(r23), n);
      }
      j += n;
    }
    i += four ? 4 : 1;
  }
}

// Add one fp32 bias per column to both rows in the register.
TL_DEVICE HVX_Vector tl_crouton_add_bias(HVX_Vector pair, HVX_Vector bias) {
  HVX_VectorPair rows = tl_hvx_convert_hf_to_sf(pair);
  using F = typename vec_type<float, 32>::nat_t;
  return tl_crouton_narrow((HVX_Vector)((F)Q6_V_lo_W(rows) + (F)bias),
                           (HVX_Vector)((F)Q6_V_hi_W(rows) + (F)bias));
}

// Rows and columns must cover complete tiles. The transposed path
// turns 32 pairs of rows into 32 column vectors in registers, then
// interleaves adjacent columns for the two destination tiles.
template <bool SrcColumnTiles, bool DstColumnTiles, bool Transpose>
TL_DEVICE void tl_crouton_bias_tiles(half *dst, int dst_row_tiles,
                                     int dst_col_tiles, int dr, int dc,
                                     const half *src, int src_row_tiles,
                                     int src_col_tiles, int sr, int sc,
                                     int rows, int cols, const float *bias) {
  for (int c = 0; c < cols; c += 32) {
    const HVX_Vector b = tl_hvx_loadu(bias + c);
    for (int r = 0; r < rows; r += Transpose ? 64 : 32) {
      auto *in = reinterpret_cast<const HVX_Vector *>(
          src + tl_crouton_offset<SrcColumnTiles>(sr + r, sc + c, src_row_tiles,
                                                  src_col_tiles));
      auto *out = reinterpret_cast<HVX_Vector *>(
          dst + tl_crouton_offset<DstColumnTiles>(
                    dr + (Transpose ? c : r), dc + (Transpose ? r : c),
                    dst_row_tiles, dst_col_tiles));
      if constexpr (Transpose) {
        HVX_Vector tile[32];
#pragma clang loop unroll(full)
        for (int i = 0; i < 32; ++i)
          tile[i] = tl_crouton_add_bias(
              in[(i >> 4) * (SrcColumnTiles ? 1 : src_col_tiles) * 16 +
                 (i & 15)],
              b);
        tl_crouton_transpose(tile);
#pragma clang loop unroll(full)
        for (int p = 0; p < 16; ++p) {
          HVX_VectorPair shuffled =
              Q6_W_vshuff_VVR(tile[tl_crouton_pair_register(2 * p + 1)],
                              tile[tl_crouton_pair_register(2 * p)], -2);
          out[p] = Q6_V_lo_W(shuffled);
          out[(DstColumnTiles ? dst_row_tiles : 1) * 16 + p] =
              Q6_V_hi_W(shuffled);
        }
      } else {
#pragma clang loop unroll(full)
        for (int p = 0; p < 16; ++p)
          out[p] = tl_crouton_add_bias(in[p], b);
      }
    }
  }
}

// Copies the region [sr0, sr0 + rows) x [sc0, sc0 + cols) of the Crouton
// matrix src to dst from (dr0, dc0): matrices of the same tile order, and a
// region of whole tiles in both, which move a register at a time.
template <bool ColumnTiles>
TL_DEVICE void tl_crouton_move_tiles(half *__restrict__ dst, int dst_row_tiles,
                                     int dst_col_tiles, int dr0, int dc0,
                                     const half *__restrict__ src,
                                     int src_row_tiles, int src_col_tiles,
                                     int sr0, int sc0, int rows, int cols) {
  for (int r = 0; r < rows; r += 32)
    for (int c = 0; c < cols; c += 32) {
      HVX_Vector *d = reinterpret_cast<HVX_Vector *>(
          dst + tl_crouton_offset<ColumnTiles>(dr0 + r, dc0 + c, dst_row_tiles,
                                               dst_col_tiles));
      const HVX_Vector *s = reinterpret_cast<const HVX_Vector *>(
          src + tl_crouton_offset<ColumnTiles>(sr0 + r, sc0 + c, src_row_tiles,
                                               src_col_tiles));
#pragma clang loop unroll(full)
      for (int q = 0; q < 16; ++q)
        d[q] = s[q];
    }
}

// ---------------------------------------------------------------------------
// Reductions (hvx_reduce.h's kinds and transpose tree).
// ---------------------------------------------------------------------------

// Row pair q of tile (r, c), one register.
template <bool ColumnTiles>
TL_DEVICE HVX_Vector tl_crouton_pair(const half *crouton, int row_tiles,
                                     int col_tiles, int r, int c, int q) {
  int tile = ColumnTiles ? c * row_tiles + r : r * col_tiles + c;
  return *reinterpret_cast<const HVX_Vector *>(crouton + tile * 1024 + q * 64);
}

// The two rows of a row pair register as registers of A: fp32 widening splits
// the even lanes (row 2q) from the odd ones (row 2q + 1).
template <int K, typename A>
TL_DEVICE void tl_crouton_rows_of(HVX_Vector pair, tl_hvx_reg<A> *even,
                                  tl_hvx_reg<A> *odd) {
  static_assert(std::is_same_v<A, float>, "fp32 rows");
  HVX_VectorPair w = tl_hvx_convert_hf_to_sf(pair);
  *even = tl_reduce_operand<K, A>(tl_hvx_bitcast<tl_hvx_reg<A>>(Q6_V_lo_W(w)));
  *odd = tl_reduce_operand<K, A>(tl_hvx_bitcast<tl_hvx_reg<A>>(Q6_V_hi_W(w)));
}

#if __HVX_ARCH__ == 73
// A map that also sums its stored values keeps the even and odd rows
// in a pair of fp32 registers. Multiplication by fp16 one (0x3c00) is
// exact, so this widens and adds in the same order as the row tree below.
TL_HEXAGON_IEEE_ARITHMETIC static inline vec_type<float, 64>
tl_crouton_sum_accumulate(const vec_type<float, 64> &sum,
                          const vec_type<half, 64> &input) {
  HVX_VectorPair w = tl_hvx_bitcast<HVX_VectorPair>(sum.v);
  HVX_Vector v = tl_hvx_bitcast<HVX_Vector>(input.v);
  w = Q6_Wsf_vmpyacc_WsfVhfVhf(w, v, Q6_Vh_vsplat_R(0x3c00));
  vec_type<float, 64> out;
  out.v = tl_hvx_bitcast<decltype(out.v)>(w);
  return out;
}

TL_DEVICE vec_type<float, 32>
tl_crouton_sum_pair(const vec_type<float, 64> &sum) {
  HVX_VectorPair w = tl_hvx_bitcast<HVX_VectorPair>(sum.v);
  vec_type<float, 32> out;
  out.v = tl_reduce_merge<TL_REDUCE_SUM, float>(
      tl_hvx_bitcast<tl_hvx_reg<float>>(Q6_V_lo_W(w)),
      tl_hvx_bitcast<tl_hvx_reg<float>>(Q6_V_hi_W(w)));
  return out;
}

// The first level of the tree has already merged each pair. Combine
// adjacent registers in the same tree order, reusing the local scratch.
TL_DEVICE void tl_crouton_sum_finish(float *dst, float *pairs) {
  auto *parts = reinterpret_cast<tl_hvx_reg<float> *>(pairs);
#pragma clang loop unroll(full)
  for (int n = 8; n > 0; n /= 2)
    for (int i = 0; i < n; ++i)
      parts[i] =
          tl_reduce_merge<TL_REDUCE_SUM, float>(parts[2 * i], parts[2 * i + 1]);
  tl_reduce_store<TL_REDUCE_SUM, float>(dst, 1, parts[0], 32, true);
}
#endif

// Rows [2 q0, 2 q0 + 2N) of row tile r, every column tile combined, as one
// register of A in the transpose tree's form: rows in runs of lanes, in order.
template <int K, typename A, bool ColumnTiles, int N>
TL_DEVICE tl_hvx_reg<A> tl_crouton_row_tree(const half *crouton, int row_tiles,
                                            int col_tiles, int r, int q0) {
  if constexpr (N == 1) {
    if constexpr (std::is_same_v<A, half>) {
      // Lane 2c + e holds row 2 q0 + e, column c; dealing the halfwords puts
      // the two rows in runs of 32 lanes.
      tl_hvx_reg<A> acc = tl_reduce_identity<K, A>();
      for (int c = 0; c < col_tiles; ++c)
        acc = tl_reduce_combine<K>(
            acc, tl_reduce_operand<K, A>(
                     tl_hvx_bitcast<tl_hvx_reg<A>>(tl_crouton_pair<ColumnTiles>(
                         crouton, row_tiles, col_tiles, r, c, q0))));
      return tl_hvx_bitcast<tl_hvx_reg<A>>(
          Q6_Vh_vdeal_Vh(tl_hvx_bitcast<HVX_Vector>(acc)));
    } else {
      tl_hvx_reg<A> even = tl_reduce_identity<K, A>(), odd = even;
      for (int c = 0; c < col_tiles; ++c) {
        tl_hvx_reg<A> e, o;
        tl_crouton_rows_of<K, A>(tl_crouton_pair<ColumnTiles>(
                                     crouton, row_tiles, col_tiles, r, c, q0),
                                 &e, &o);
#if __HVX_ARCH__ == 79
        tl_reduce_combine_pair<K>(&even, &odd, e, o);
#else
        even = tl_reduce_combine<K>(even, e);
        odd = tl_reduce_combine<K>(odd, o);
#endif
      }
      return tl_reduce_merge<K, A>(even, odd);
    }
  } else {
    return tl_reduce_merge<K, A>(
        tl_crouton_row_tree<K, A, ColumnTiles, N / 2>(crouton, row_tiles,
                                                      col_tiles, r, q0),
        tl_crouton_row_tree<K, A, ColumnTiles, N / 2>(
            crouton, row_tiles, col_tiles, r, q0 + N / 2));
  }
}

// The columns of column tile c, every row combined: lanes [0, 32) of a
// register of A.
template <int K, typename A, bool ColumnTiles>
TL_DEVICE tl_hvx_reg<A> tl_crouton_columns(const half *crouton, int row_tiles,
                                           int col_tiles, int c) {
  // Two accumulators: even and odd rows, or two chains of row pairs.
  tl_hvx_reg<A> a0 = tl_reduce_identity<K, A>(), a1 = a0;
  for (int r = 0; r < row_tiles; ++r) {
#pragma clang loop unroll_count(2)
    for (int q = 0; q < 16; ++q) {
      HVX_Vector pair =
          tl_crouton_pair<ColumnTiles>(crouton, row_tiles, col_tiles, r, c, q);
      if constexpr (std::is_same_v<A, half>) {
        tl_hvx_reg<A> x =
            tl_reduce_operand<K, A>(tl_hvx_bitcast<tl_hvx_reg<A>>(pair));
        if (q & 1)
          a1 = tl_reduce_combine<K>(a1, x);
        else
          a0 = tl_reduce_combine<K>(a0, x);
      } else {
        tl_hvx_reg<A> e, o;
        tl_crouton_rows_of<K, A>(pair, &e, &o);
#if __HVX_ARCH__ == 79
        tl_reduce_combine_pair<K>(&a0, &a1, e, o);
#else
        a0 = tl_reduce_combine<K>(a0, e);
        a1 = tl_reduce_combine<K>(a1, o);
#endif
      }
    }
  }
  tl_hvx_reg<A> v = tl_reduce_combine<K>(a0, a1);
  if constexpr (std::is_same_v<A, half>) {
    // Lane 2c + e: the two rows of each column, dealt apart and combined.
    HVX_Vector d = Q6_Vh_vdeal_Vh(tl_hvx_bitcast<HVX_Vector>(v));
    v = tl_reduce_combine<K>(
        tl_hvx_bitcast<tl_hvx_reg<A>>(d),
        tl_hvx_bitcast<tl_hvx_reg<A>>(Q6_V_vror_VR(d, 64)));
  }
  return v;
}

#if defined(__HVX__) && __HVX_ARCH__ == 79 && __HVX_LENGTH__ == 128
// The fp32 row sums of a Crouton row tile on v79, as tl_crouton_row_tree's
// sums, value for value: each row pair's even and odd rows chain the column
// tiles in order, and the same transpose tree merges the row pairs. Its
// spelled-out combines (tl_reduce_combine and _pair) are one asm block each,
// so no two of them share a packet and none is software pipelined: about six
// packets a register. Here a block of asm runs three stages of a pipeline over
// the row tile's column steps, four row pairs a step: it adds the previous
// step's widened registers into the chains, widens this step's and loads the
// next step's. Only IEEE values (fp16 loads, fp32 sums) cross between blocks.
//
// A chain starts at its first widened register rather than at 0 + it. The two
// differ only for -0 (0 + -0 is +0), so a row of -0 alone would end in -0:
// the row's final 0 + v makes it +0 again and leaves every other value as it
// is. (Exhaustive over the widened halves and sampled over every fp32
// exponent in the simulator: 0 + x and -0 + x are x for every non-zero x.)

// acc += w (the previous step), w = widen(x), x = the next step's registers.
// A v79 packet holds a vmpy and two conversions, two adds or two conversions;
// a load joins the last two. An HVX result read by the next packet stalls it
// for a packet's time (2 cycles on one thread): every result here is read two
// packets on or later, also across consecutive steps.
#define TL_CROUTON_SUM_STEP_ASM                                                \
  "{ %[e0].qf32 = vadd(%[e0].sf, %[we0].sf);"                                  \
  "  %[o0].qf32 = vadd(%[o0].sf, %[wo0].sf) }\n\t"                             \
  "{ %[e1].qf32 = vadd(%[e1].sf, %[we1].sf);"                                  \
  "  %[o1].qf32 = vadd(%[o1].sf, %[wo1].sf) }\n\t"                             \
  "{ v31:30.qf32 = vmpy(%[x0].hf, %[one].hf);"                                 \
  "  %[e0].sf = %[e0].qf32; %[o0].sf = %[o0].qf32 }\n\t"                       \
  "{ v29:28.qf32 = vmpy(%[x1].hf, %[one].hf);"                                 \
  "  %[e1].sf = %[e1].qf32; %[o1].sf = %[o1].qf32 }\n\t"                       \
  "{ %[e2].qf32 = vadd(%[e2].sf, %[we2].sf);"                                  \
  "  %[o2].qf32 = vadd(%[o2].sf, %[wo2].sf); %[x0] = vmem(%[p]+#0) }\n\t"      \
  "{ %[e3].qf32 = vadd(%[e3].sf, %[we3].sf);"                                  \
  "  %[o3].qf32 = vadd(%[o3].sf, %[wo3].sf); %[x1] = vmem(%[p]+#1) }\n\t"      \
  "{ v27:26.qf32 = vmpy(%[x2].hf, %[one].hf);"                                 \
  "  %[e2].sf = %[e2].qf32; %[o2].sf = %[o2].qf32 }\n\t"                       \
  "{ v25:24.qf32 = vmpy(%[x3].hf, %[one].hf);"                                 \
  "  %[e3].sf = %[e3].qf32; %[o3].sf = %[o3].qf32 }\n\t"                       \
  "{ %[we0].sf = v30.qf32; %[wo0].sf = v31.qf32; %[x2] = vmem(%[p]+#2) }\n\t"  \
  "{ %[we1].sf = v28.qf32; %[wo1].sf = v29.qf32; %[x3] = vmem(%[p]+#3) }\n\t"  \
  "{ %[we2].sf = v26.qf32; %[wo2].sf = v27.qf32 }\n\t"                         \
  "{ %[we3].sf = v24.qf32; %[wo3].sf = v25.qf32 }"

// w = widen(x), x = the next step's registers; the chains are untouched.
#define TL_CROUTON_WIDEN_STEP_ASM                                              \
  "{ v31:30.qf32 = vmpy(%[x0].hf, %[one].hf); %[x0] = vmem(%[p]+#0) }\n\t"     \
  "{ v29:28.qf32 = vmpy(%[x1].hf, %[one].hf); %[x1] = vmem(%[p]+#1) }\n\t"     \
  "{ v27:26.qf32 = vmpy(%[x2].hf, %[one].hf);"                                 \
  "  %[we0].sf = v30.qf32; %[wo0].sf = v31.qf32 }\n\t"                         \
  "{ v25:24.qf32 = vmpy(%[x3].hf, %[one].hf);"                                 \
  "  %[we1].sf = v28.qf32; %[wo1].sf = v29.qf32 }\n\t"                         \
  "{ %[we2].sf = v26.qf32; %[wo2].sf = v27.qf32; %[x2] = vmem(%[p]+#2) }\n\t"  \
  "{ %[we3].sf = v24.qf32; %[wo3].sf = v25.qf32; %[x3] = vmem(%[p]+#3) }"

// Four row pairs' even and odd chains (e, o), their widened step (we, wo) and
// the loaded step after it (x).
struct tl_crouton_sum4 {
  HVX_Vector x[4], we[4], wo[4], e[4], o[4];
};

template <bool Add>
TL_DEVICE void tl_crouton_sum_step(tl_crouton_sum4 &s, const half *next) {
  const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
  if constexpr (Add)
    asm(TL_CROUTON_SUM_STEP_ASM
        : [x0] "+v"(s.x[0]), [x1] "+v"(s.x[1]), [x2] "+v"(s.x[2]),
          [x3] "+v"(s.x[3]), [we0] "+v"(s.we[0]), [we1] "+v"(s.we[1]),
          [we2] "+v"(s.we[2]), [we3] "+v"(s.we[3]), [wo0] "+v"(s.wo[0]),
          [wo1] "+v"(s.wo[1]), [wo2] "+v"(s.wo[2]), [wo3] "+v"(s.wo[3]),
          [e0] "+v"(s.e[0]), [e1] "+v"(s.e[1]), [e2] "+v"(s.e[2]),
          [e3] "+v"(s.e[3]), [o0] "+v"(s.o[0]), [o1] "+v"(s.o[1]),
          [o2] "+v"(s.o[2]), [o3] "+v"(s.o[3])
        : [one] "v"(one), [p] "r"(next)
        : "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
  else
    asm(TL_CROUTON_WIDEN_STEP_ASM
        : [x0] "+v"(s.x[0]), [x1] "+v"(s.x[1]), [x2] "+v"(s.x[2]),
          [x3] "+v"(s.x[3]), [we0] "+v"(s.we[0]), [we1] "+v"(s.we[1]),
          [we2] "+v"(s.we[2]), [we3] "+v"(s.we[3]), [wo0] "+v"(s.wo[0]),
          [wo1] "+v"(s.wo[1]), [wo2] "+v"(s.wo[2]), [wo3] "+v"(s.wo[3])
        : [one] "v"(one), [p] "r"(next)
        : "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}

// tl_reduce_merge(lo[i], hi[i]) of four independent pairs, in one block.
TL_DEVICE void tl_crouton_merge4(HVX_Vector *out, const HVX_Vector *lo,
                                 const HVX_Vector *hi) {
  HVX_Vector r0, r1, r2, r3;
  // A vdeal of two registers takes a packet alone.
  asm("{ v31:30 = vdeal(%[h0], %[l0], %[m]) }\n\t"
      "{ v29:28 = vdeal(%[h1], %[l1], %[m]) }\n\t"
      "{ v27:26 = vdeal(%[h2], %[l2], %[m]) }\n\t"
      "{ v25:24 = vdeal(%[h3], %[l3], %[m]) }\n\t"
      "{ %[r0].qf32 = vadd(v30.sf, v31.sf); %[r1].qf32 = vadd(v28.sf, v29.sf) "
      "}\n\t"
      "{ %[r2].qf32 = vadd(v26.sf, v27.sf); %[r3].qf32 = vadd(v24.sf, v25.sf) "
      "}\n\t"
      "{ %[r0].sf = %[r0].qf32; %[r1].sf = %[r1].qf32 }\n\t"
      "{ %[r2].sf = %[r2].qf32; %[r3].sf = %[r3].qf32 }"
      : [r0] "=&v"(r0), [r1] "=&v"(r1), [r2] "=&v"(r2), [r3] "=&v"(r3)
      : [l0] "v"(lo[0]), [h0] "v"(hi[0]), [l1] "v"(lo[1]), [h1] "v"(hi[1]),
        [l2] "v"(lo[2]), [h2] "v"(hi[2]), [l3] "v"(lo[3]), [h3] "v"(hi[3]),
        [m] "r"(-4)
      : "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
  out[0] = r0;
  out[1] = r1;
  out[2] = r2;
  out[3] = r3;
}

// tl_reduce_merge(l0, h0) and tl_reduce_merge(l1, h1), in one block.
TL_DEVICE void tl_crouton_merge2(HVX_Vector *out, HVX_Vector l0, HVX_Vector h0,
                                 HVX_Vector l1, HVX_Vector h1) {
  HVX_Vector r0, r1;
  asm("{ v31:30 = vdeal(%[h0], %[l0], %[m]) }\n\t"
      "{ v29:28 = vdeal(%[h1], %[l1], %[m]) }\n\t"
      "{ %[r0].qf32 = vadd(v30.sf, v31.sf); %[r1].qf32 = vadd(v28.sf, v29.sf) "
      "}\n\t"
      "{ %[r0].sf = %[r0].qf32; %[r1].sf = %[r1].qf32 }"
      : [r0] "=&v"(r0), [r1] "=&v"(r1)
      : [l0] "v"(l0), [h0] "v"(h0), [l1] "v"(l1), [h1] "v"(h1), [m] "r"(-4)
      : "v28", "v29", "v30", "v31");
  out[0] = r0;
  out[1] = r1;
}

// Rows [8 g, 8 g + 8) of the chains' four row pairs, in the transpose tree's
// form: tl_crouton_row_tree<..., 4>.
TL_DEVICE HVX_Vector tl_crouton_sum4_tree(const tl_crouton_sum4 &s) {
  HVX_Vector pairs[4], two[2];
  tl_crouton_merge4(pairs, s.e, s.o);
  tl_crouton_merge2(two, pairs[0], pairs[1], pairs[2], pairs[3]);
  return tl_hvx_bitcast<HVX_Vector>(tl_reduce_merge<TL_REDUCE_SUM, float>(
      tl_hvx_bitcast<tl_hvx_reg<float>>(two[0]),
      tl_hvx_bitcast<tl_hvx_reg<float>>(two[1])));
}

// tl_crouton_row_tree<TL_REDUCE_SUM, float, ColumnTiles, 16> of row tile r,
// for col_tiles >= 2.
template <bool ColumnTiles>
TL_DEVICE HVX_Vector tl_crouton_row_sum(const half *crouton, int row_tiles,
                                        int col_tiles, int r) {
  // Step (g, c): row pairs [4 g, 4 g + 4) of column tile c. Past the last
  // step, the loads read step (0, 0) again and go unused.
  auto at = [&](int g, int c) TL_HEXAGON_VECTOR_INLINE {
    if (g == 4)
      g = c = 0;
    int tile = ColumnTiles ? c * row_tiles + r : r * col_tiles + c;
    return crouton + tile * 1024 + g * 256;
  };
  // The step after (g, c).
  auto next = [&](int g, int c) TL_HEXAGON_VECTOR_INLINE {
    return c + 1 < col_tiles ? at(g, c + 1) : at(g + 1, 0);
  };
  tl_crouton_sum4 s;
  const HVX_Vector *first = reinterpret_cast<const HVX_Vector *>(at(0, 0));
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i)
    s.x[i] = first[i];
  HVX_Vector quarter[4];
#pragma clang loop unroll(full)
  for (int g = 0; g < 4; ++g) {
    // Widen column 0, load column 1; and complete the previous row pairs'
    // chains with their last column.
    if (g == 0) {
      tl_crouton_sum_step<false>(s, next(g, 0));
    } else {
      tl_crouton_sum_step<true>(s, next(g, 0));
      quarter[g - 1] = tl_crouton_sum4_tree(s);
    }
    // The chains start at column 0's registers.
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      s.e[i] = s.we[i];
      s.o[i] = s.wo[i];
    }
    tl_crouton_sum_step<false>(s, next(g, 1));
    for (int c = 2; c < col_tiles; ++c)
      tl_crouton_sum_step<true>(s, next(g, c));
  }
  // Add the last column (loads of step (0, 0) again, unused).
  tl_crouton_sum_step<true>(s, at(0, 0));
  quarter[3] = tl_crouton_sum4_tree(s);
  HVX_Vector half_[2];
  tl_crouton_merge2(half_, quarter[0], quarter[1], quarter[2], quarter[3]);
  HVX_Vector v =
      tl_hvx_bitcast<HVX_Vector>(tl_reduce_merge<TL_REDUCE_SUM, float>(
          tl_hvx_bitcast<tl_hvx_reg<float>>(half_[0]),
          tl_hvx_bitcast<tl_hvx_reg<float>>(half_[1])));
  // A row of -0 alone: +0, as 0 + its first register makes it.
  return tl_hvx_bitcast<HVX_Vector>(tl_reduce_combine<TL_REDUCE_SUM>(
      tl_hvx_bitcast<tl_hvx_reg<float>>(Q6_V_vzero()),
      tl_hvx_bitcast<tl_hvx_reg<float>>(v)));
}
#endif

// Reduces a Crouton matrix with row_tiles x col_tiles tiles along its rows
// (Rows: one result per row, the columns combined) or its columns, into
// dst[i * dst_stride], accumulating in A. Combines with dst unless `clear`.
template <int K, typename A, bool Rows, bool ColumnTiles, typename D>
TL_DEVICE void tl_crouton_reduce(D *dst, const half *crouton, int row_tiles,
                                 int col_tiles, int dst_stride, bool clear) {
  if constexpr (Rows) {
#if defined(__HVX__) && __HVX_ARCH__ == 79 && __HVX_LENGTH__ == 128
    if constexpr (K == TL_REDUCE_SUM && std::is_same_v<A, float>) {
      if (col_tiles >= 2) {
        for (int r = 0; r < row_tiles; ++r)
          tl_reduce_store<K, A>(
              dst + r * 32 * dst_stride, dst_stride,
              tl_hvx_bitcast<tl_hvx_reg<A>>(tl_crouton_row_sum<ColumnTiles>(
                  crouton, row_tiles, col_tiles, r)),
              32, clear);
        return;
      }
    }
#endif
    for (int r = 0; r < row_tiles; ++r) {
      tl_hvx_reg<A> v = tl_crouton_row_tree<K, A, ColumnTiles, 16>(
          crouton, row_tiles, col_tiles, r, 0);
      // fp16 rows end in runs of two lanes.
      if constexpr (std::is_same_v<A, half>)
        v = tl_reduce_merge<K, A>(v, v);
      tl_reduce_store<K, A>(dst + r * 32 * dst_stride, dst_stride, v, 32,
                            clear);
    }
  } else {
    for (int c = 0; c < col_tiles; ++c)
      tl_reduce_store<K, A>(dst + c * 32 * dst_stride, dst_stride,
                            tl_crouton_columns<K, A, ColumnTiles>(
                                crouton, row_tiles, col_tiles, c),
                            32, clear);
  }
}

// ---------------------------------------------------------------------------
// HMX output tiles (T.gemm): an HMX tile, stored fp16 to a Crouton staging
// tile, written or added into the gemm's C.
// ---------------------------------------------------------------------------

// Writes, or adds (Accumulate), a 64-byte fp16 row at `row` from a register
// that holds the row in both halves. Aligned: the row starts on a
// half-register boundary, so it is the masked half of one aligned block.
template <bool Accumulate, bool Aligned>
TL_DEVICE void tl_crouton_half_row(half *row, HVX_Vector v) {
  if constexpr (Aligned) {
    int off = tl_hvx_block_offset(row);
    HVX_Vector *block = const_cast<HVX_Vector *>(tl_hvx_block_of(row));
    if constexpr (Accumulate)
      v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(*block, v));
    HVX_VectorPred half_at =
        Q6_Q_and_QQn(Q6_Q_vsetq2_R(off + 64), Q6_Q_vsetq_R(off));
    Q6_vmem_QRIV(half_at, block, v);
  } else {
    if constexpr (Accumulate)
      v = Q6_Vhf_equals_Vqf16(
          Q6_Vqf16_vadd_VhfVhf(tl_hvx_load_bytes(row, 64), v));
    tl_hvx_store_bytes(row, v, 64);
  }
}

// The fp16 factors of a tile's 32 rows, scale[i * ld] for row i, one HVX
// conversion for all of them: factor i lands in halfwords 2i and 2i + 1 of
// `h`, so word q of `pairs` below holds row pair q's two.
TL_DEVICE void tl_crouton_row_factors(uint16_t *__restrict__ h,
                                      const float *__restrict__ scale, int ld) {
  HVX_Vector v;
  if (ld == 1) {
    v = tl_hvx_load_bytes(scale, 128);
  } else {
    alignas(128) float f[32];
    for (int i = 0; i < 32; ++i)
      f[i] = scale[i * ld];
    v = *reinterpret_cast<const HVX_Vector *>(f);
  }
  HVX_Vector q = Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vzero());
  *reinterpret_cast<HVX_Vector *>(h) =
      Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q, q));
}

// Row pair q's factors, that of row 2q in the even lanes and that of row
// 2q + 1 in the odd ones, from tl_crouton_row_factors' `h`.
TL_DEVICE HVX_Vector tl_crouton_pair_factors(const uint16_t *h, int q) {
  return Q6_V_vsplat_R(
      static_cast<int>(h[4 * q] | (uint32_t(h[4 * q + 2]) << 16)));
}

#if defined(__HVX__) && (__HVX_ARCH__ == 73 || __HVX_ARCH__ == 75) &&          \
    __HVX_LENGTH__ == 128
// HMX output tiles reach fp32 rows of C through native IEEE operations on
// v73/v75, whose Qfloat is not fp32: converting a qf32 product or sum to IEEE
// sets the low significand bit of most results. The product of two fp16
// values is exact in fp32, and the IEEE add rounds C's sum once. Those
// stores run in IEEE leaves, one call per tile from a default-feature caller
// (an HMX GEMM).
#define TL_CROUTON_SF_IEEE 1
#endif

// a + b of two IEEE fp32 registers, as IEEE fp32.
TL_DEVICE HVX_Vector tl_crouton_add_sf(HVX_Vector a, HVX_Vector b) {
#if defined(TL_CROUTON_SF_IEEE)
  return tl_hvx_add_sf_ieee(a, b);
#else
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

// Writes the fp16 Crouton tile `tile` into the 32 x 32 block at `dst`, or adds
// it (Accumulate); Scaled multiplies row i by scale[i * ld], in fp16. Rows: the
// block is row-major, element (i, j) at dst[i * ldc + j], fp16 or fp32;
// Aligned when its rows start on register boundaries (fp32) or half-register
// ones (fp16). Otherwise dst is a Crouton tile, fp16.
template <bool Accumulate, bool Rows, bool Aligned, bool Scaled, typename D>
TL_DEVICE void tl_crouton_tile_store_impl(D *__restrict__ dst, int ldc,
                                          const half *__restrict__ tile,
                                          const float *__restrict__ scale = 0,
                                          int ld = 1) {
  const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(tile);
  alignas(128) uint16_t h[64];
  if constexpr (Scaled)
    tl_crouton_row_factors(h, scale, ld);
  // Row pair q's factors (1.0 unscaled), and the pair scaled.
  auto factors = [&](int q) TL_HEXAGON_VECTOR_INLINE {
    if constexpr (Scaled)
      return tl_crouton_pair_factors(h, q);
    else
      return Q6_Vh_vsplat_R(0x3c00);
  };
  auto pair = [&](int q) TL_HEXAGON_VECTOR_INLINE {
    if constexpr (Scaled)
      return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(t[q], factors(q)));
    else
      return t[q];
  };
  if constexpr (!Rows) {
    static_assert(std::is_same_v<D, half>, "Crouton tiles are fp16");
    HVX_Vector *d = reinterpret_cast<HVX_Vector *>(dst);
#pragma clang loop unroll(full)
    for (int q = 0; q < 16; ++q)
      d[q] = Accumulate
                 ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(d[q], pair(q)))
                 : pair(q);
  } else if constexpr (std::is_same_v<D, float>) {
    // Widening by the pair's factors (1.0 unscaled) splits row pair q into
    // its even lanes, row 2q, and its odd ones, row 2q + 1: one fp32 register
    // each. Two row pairs per iteration, their rows loaded first: on v79 the
    // fastest of the schedules measured, a full unroll and software
    // pipelining included.
#pragma clang loop unroll(disable)
    for (int q = 0; q < 16; q += 2) {
      float *r = dst + 2 * q * ldc;
      HVX_Vector x[4];
      if constexpr (Accumulate) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
          x[i] = tl_hvx_load<Aligned>(r + i * ldc);
      }
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {
#if defined(TL_CROUTON_SF_IEEE)
        HVX_VectorPair w = Q6_Wsf_vmpy_VhfVhf(t[q + i], factors(q + i));
        HVX_Vector even = Q6_V_lo_W(w), odd = Q6_V_hi_W(w);
        if constexpr (Accumulate) {
          even = tl_crouton_add_sf(even, x[2 * i]);
          odd = tl_crouton_add_sf(odd, x[2 * i + 1]);
        }
        tl_hvx_store<Aligned>(r + 2 * i * ldc, even);
        tl_hvx_store<Aligned>(r + (2 * i + 1) * ldc, odd);
#else
#if __HVX_ARCH__ < 79
        if constexpr (!Scaled) {
          HVX_VectorPair w = tl_hvx_convert_hf_to_sf(t[q + i]);
          HVX_Vector even = Q6_V_lo_W(w), odd = Q6_V_hi_W(w);
          if constexpr (Accumulate) {
            even = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(even, x[2 * i]));
            odd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(odd, x[2 * i + 1]));
          }
          tl_hvx_store<Aligned>(r + 2 * i * ldc, even);
          tl_hvx_store<Aligned>(r + (2 * i + 1) * ldc, odd);
          continue;
        }
#endif
        HVX_VectorPair w = Q6_Wqf32_vmpy_VhfVhf(t[q + i], factors(q + i));
        HVX_Vector even = Q6_V_lo_W(w), odd = Q6_V_hi_W(w);
        if constexpr (Accumulate) {
          even = Q6_Vqf32_vadd_Vqf32Vsf(even, x[2 * i]);
          odd = Q6_Vqf32_vadd_Vqf32Vsf(odd, x[2 * i + 1]);
        }
        tl_hvx_store<Aligned>(r + 2 * i * ldc, Q6_Vsf_equals_Vqf32(even));
        tl_hvx_store<Aligned>(r + (2 * i + 1) * ldc, Q6_Vsf_equals_Vqf32(odd));
#endif
      }
    }
  } else {
    static_assert(std::is_same_v<D, half>, "fp16 or fp32 matrices");
#pragma clang loop unroll(full)
    for (int q = 0; q < 16; ++q) {
      // Dealing a row pair with itself puts row 2q in both halves of the low
      // register and row 2q + 1 in both halves of the high one.
      HVX_Vector v = pair(q);
      HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -2);
      half *r0 = dst + 2 * q * ldc;
      tl_crouton_half_row<Accumulate, Aligned>(r0, Q6_V_lo_W(d));
      tl_crouton_half_row<Accumulate, Aligned>(r0 + ldc, Q6_V_hi_W(d));
    }
  }
}

// tl_crouton_tile_store for a tile at the edge of C: only its first `rows`
// rows and `cols` columns (1..32 each) are C's. Rows: the block is row-major,
// fp16 or fp32; otherwise a Crouton tile, fp16, whose other elements keep
// what they hold. Aligned as for tl_crouton_tile_store: whole rows (cols of
// 32) then store whole registers or half registers.
template <bool Accumulate, bool Rows, bool Aligned, typename D>
TL_DEVICE void tl_crouton_tile_store_part_impl(D *__restrict__ dst, int ldc,
                                               const half *__restrict__ tile,
                                               int rows, int cols) {
  const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(tile);
  if constexpr (!Rows) {
    static_assert(std::is_same_v<D, half>, "Crouton tiles are fp16");
    HVX_Vector *d = reinterpret_cast<HVX_Vector *>(dst);
    // Lane 2c + (r & 1) of row pair q holds (2q + (r & 1), c).
    HVX_VectorPred in_cols = Q6_Q_vsetq2_R(cols * 4);
    HVX_VectorPred even = Q6_Q_vand_VR(Q6_V_vsplat_R(0x0000FFFF), -1);
    for (int q = 0; 2 * q < rows; ++q) {
      HVX_VectorPred keep =
          2 * q + 1 < rows ? in_cols : Q6_Q_and_QQ(in_cols, even);
      HVX_Vector v = Accumulate
                         ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(d[q], t[q]))
                         : t[q];
      d[q] = Q6_V_vmux_QVV(keep, v, d[q]);
    }
  } else {
    for (int q = 0; 2 * q < rows; ++q) {
      // Row 2q in the low register, row 2q + 1 in the high one: fp32 from
      // the even and odd lanes, fp16 each in both halves
      // (tl_crouton_tile_store).
      HVX_VectorPair d = std::is_same_v<D, float>
                             ? tl_hvx_convert_hf_to_sf(t[q])
                             : Q6_W_vdeal_VVR(t[q], t[q], -2);
      HVX_Vector row[2] = {Q6_V_lo_W(d), Q6_V_hi_W(d)};
      for (int i = 0; i < 2 && 2 * q + i < rows; ++i) {
        D *r = dst + (2 * q + i) * ldc;
        if constexpr (std::is_same_v<D, float>) {
          HVX_Vector w = row[i];
          if (cols == 32) {
            if constexpr (Accumulate)
              w = tl_crouton_add_sf(w, tl_hvx_load<Aligned>(r));
            tl_hvx_store<Aligned>(r, w);
            continue;
          }
          if constexpr (Accumulate)
            w = tl_crouton_add_sf(w, tl_hvx_load_bytes(r, cols * 4));
          tl_hvx_store_bytes(r, w, cols * 4);
        } else {
          static_assert(std::is_same_v<D, half>, "fp16 or fp32 matrices");
          HVX_Vector v = row[i];
          if (cols == 32) {
            tl_crouton_half_row<Accumulate, Aligned>(r, v);
            continue;
          }
          if constexpr (Accumulate)
            v = Q6_Vhf_equals_Vqf16(
                Q6_Vqf16_vadd_VhfVhf(tl_hvx_load_bytes(r, cols * 2), v));
          tl_hvx_store_bytes(r, v, cols * 2);
        }
      }
    }
  }
}

#if defined(TL_CROUTON_SF_IEEE)
template <bool Accumulate, bool Aligned, bool Scaled>
static inline __attribute__((target("hvx-ieee-fp"))) void
tl_crouton_tile_store_sf(float *__restrict__ dst, int ldc,
                         const half *__restrict__ tile, const float *scale,
                         int ld) {
  tl_crouton_tile_store_impl<Accumulate, true, Aligned, Scaled>(dst, ldc, tile,
                                                                scale, ld);
}

template <bool Accumulate, bool Aligned>
static inline __attribute__((target("hvx-ieee-fp"))) void
tl_crouton_tile_store_part_sf(float *__restrict__ dst, int ldc,
                              const half *__restrict__ tile, int rows,
                              int cols) {
  tl_crouton_tile_store_part_impl<Accumulate, true, Aligned>(dst, ldc, tile,
                                                             rows, cols);
}
#endif

template <bool Accumulate, bool Rows, bool Aligned, bool Scaled, typename D>
TL_DEVICE void tl_crouton_tile_store(D *__restrict__ dst, int ldc,
                                     const half *__restrict__ tile,
                                     const float *__restrict__ scale = 0,
                                     int ld = 1) {
#if defined(TL_CROUTON_SF_IEEE)
  if constexpr (Rows && std::is_same_v<D, float>) {
    tl_crouton_tile_store_sf<Accumulate, Aligned, Scaled>(dst, ldc, tile, scale,
                                                          ld);
    return;
  }
#endif
  tl_crouton_tile_store_impl<Accumulate, Rows, Aligned, Scaled>(dst, ldc, tile,
                                                                scale, ld);
}

template <bool Accumulate, bool Rows, bool Aligned, typename D>
TL_DEVICE void tl_crouton_tile_store_part(D *__restrict__ dst, int ldc,
                                          const half *__restrict__ tile,
                                          int rows, int cols) {
#if defined(TL_CROUTON_SF_IEEE)
  if constexpr (Rows && std::is_same_v<D, float>) {
    tl_crouton_tile_store_part_sf<Accumulate, Aligned>(dst, ldc, tile, rows,
                                                       cols);
    return;
  }
#endif
  tl_crouton_tile_store_part_impl<Accumulate, Rows, Aligned>(dst, ldc, tile,
                                                             rows, cols);
}

// Copy the active K lanes of one Crouton tile into private HMX staging.
// The lanes beyond the region can belong to another use of the same buffer.
TL_DEVICE void tl_crouton_copy_columns(half *dst, const half *src, int cols) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  HVX_VectorPred keep = Q6_Q_vsetq2_R(cols * 4);
  for (int q = 0; q < 16; ++q)
    out[q] = Q6_V_vand_QV(keep, in[q]);
}

TL_DEVICE void tl_crouton_copy_rows(half *dst, const half *src, int rows,
                                    int channels) {
  auto *out = reinterpret_cast<HVX_Vector *>(dst);
  auto *in = reinterpret_cast<const HVX_Vector *>(src);
  for (int q = 0; q < rows / 2; ++q)
    out[q] = in[q];
  if (rows & 1)
    out[rows / 2] = Q6_V_vand_VV(in[rows / 2], Q6_V_vsplat_R(0x0000FFFF));
  for (int q = (rows + 1) / 2; q < channels / 2; ++q)
    out[q] = Q6_V_vzero();
}

// ---------------------------------------------------------------------------
// HMX weight tiles from 4-bit panels (T.gemm_blockscaled on HMX): 32 rows of
// a 4-bit B [N, K] in the panel layout (tilelang.hexagon.intrinsics.panel)
// become the K / 32 fp16 weight tiles of 32 output columns.
// ---------------------------------------------------------------------------

// IEEE arithmetic is device-qualified only on v73. Other targets must not
// enable the feature through a function attribute (v79 cDSP returns zeros).
#if __HVX_ARCH__ == 73
#define TL_CROUTON_IEEE __attribute__((target("hvx-ieee-fp")))
#else
#define TL_CROUTON_IEEE
#endif

// The fp16 values of the nibble codes where vlut16 reads them: on v79 entry i
// of table 0 is halfword 2i, so halfwords 2i and 2i + 1 both hold code i.
alignas(128) static const uint16_t tl_crouton_nibble_tables[2][64] = {
    // Unsigned: 0..15.
    {0x0000, 0x0000, 0x3C00, 0x3C00, 0x4000, 0x4000, 0x4200, 0x4200,
     0x4400, 0x4400, 0x4500, 0x4500, 0x4600, 0x4600, 0x4700, 0x4700,
     0x4800, 0x4800, 0x4880, 0x4880, 0x4900, 0x4900, 0x4980, 0x4980,
     0x4A00, 0x4A00, 0x4A80, 0x4A80, 0x4B00, 0x4B00, 0x4B80, 0x4B80},
    // Signed: 0..7, then -8..-1.
    {0x0000, 0x0000, 0x3C00, 0x3C00, 0x4000, 0x4000, 0x4200, 0x4200,
     0x4400, 0x4400, 0x4500, 0x4500, 0x4600, 0x4600, 0x4700, 0x4700,
     0xC800, 0xC800, 0xC700, 0xC700, 0xC600, 0xC600, 0xC500, 0xC500,
     0xC400, 0xC400, 0xC200, 0xC200, 0xC000, 0xC000, 0xBC00, 0xBC00},
};

#if __HVX_ARCH__ < 79 && __HVX_ARCH__ != 73
// Qfloat half multiplication on older architectures perturbs ties. Form the
// exact integer significand product instead; it has at most 15 bits, so the
// integer-to-float conversion and exponent adjustment are both exact. Finish
// with the shared integer RNE narrowing, without enabling IEEE arithmetic.
TL_DEVICE tl_hvx_u32 tl_crouton_q4_half_bits(tl_hvx_u32 code,
                                             tl_hvx_u32 scale) {
  tl_hvx_u32 magnitude =
      ((code & 0x3ffu) | 0x400u) >> (25u - ((code >> 10) & 31u));
  tl_hvx_u32 exponent = (scale >> 10) & 31u;
  tl_hvx_u32 significand =
      (scale & 0x3ffu) | (exponent == 0u ? tl_hvx_u32{} : tl_hvx_u32(0x400u));
  tl_hvx_u32 product = magnitude * significand;
  tl_hvx_u32 bits = tl_hvx_as_u32(Q6_Vsf_equals_Vw(tl_hvx_as_vector(product)));
  exponent = exponent == 0u ? tl_hvx_u32(1u) : exponent;
  bits += (exponent - 25u) << 23;
  bits = product == 0u ? tl_hvx_u32{} : bits;
  bits |= ((code ^ scale) & 0x8000u) << 16;
  return tl_hvx_narrow_float_bits(bits);
}

TL_DEVICE HVX_Vector tl_crouton_q4_half_product(HVX_Vector code,
                                                HVX_Vector scale) {
  tl_hvx_u32 k = tl_hvx_as_u32(code), s = tl_hvx_as_u32(scale);
  return tl_hvx_as_vector(tl_crouton_q4_half_bits(k & 0xffffu, s & 0xffffu) |
                          (tl_crouton_q4_half_bits(k >> 16, s >> 16) << 16));
}
#endif

// Panel registers src[0, R) to the weight-tile registers dst[0, 4R), scaled by
// the row pairs' factors in `scale`. A panel register holds 32 rows (output
// columns) by 8 columns of K, a row's 8 nibbles in one 32-bit lane; its four
// weight-tile registers each hold two columns of K by the 32 rows, interleaved.
// vlut16 looks up the low nibbles of the even bytes into one register and of
// the odd bytes into another, the high nibbles after a shift; vshuffe and
// vshuffo pair the two nibbles of each byte.
template <int R, bool Normal = false>
TL_CROUTON_IEEE TL_DEVICE void
tl_crouton_dequant4_block_impl(HVX_Vector *__restrict__ dst,
                               const HVX_Vector *__restrict__ src,
                               HVX_Vector table, HVX_Vector scale) {
  HVX_Vector v[R];
  // All loads first, so the stores of one register do not wait behind the
  // loads of the next.
#pragma clang loop unroll(full)
  for (int i = 0; i < R; ++i)
    v[i] = src[i];
#pragma clang loop unroll(full)
  for (int i = 0; i < R; ++i) {
    HVX_VectorPair lo = Q6_Wh_vlut16_VbVhR_nomatch(v[i], table, 0);
    HVX_VectorPair hi =
        Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vuh_vlsr_VuhR(v[i], 4), table, 0);
    const HVX_Vector k[4] = {
        Q6_Vh_vshuffe_VhVh(Q6_V_lo_W(hi), Q6_V_lo_W(lo)), // columns 0, 1
        Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(hi), Q6_V_hi_W(lo)), // 2, 3
        Q6_Vh_vshuffo_VhVh(Q6_V_lo_W(hi), Q6_V_lo_W(lo)), // 4, 5
        Q6_Vh_vshuffo_VhVh(Q6_V_hi_W(hi), Q6_V_hi_W(lo)), // 6, 7
    };
#if __HVX_ARCH__ == 73
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j)
      dst[4 * i + j] = Q6_Vhf_vmpy_VhfVhf(k[j], scale);
#elif __HVX_ARCH__ < 79
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j)
      dst[4 * i + j] = tl_crouton_q4_half_product(k[j], scale);
#else
    if constexpr (Normal) {
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        // The non-widening v79 operation is exact for finite normal scales.
        dst[4 * i + j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(k[j], scale));
      }
    } else {
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j)
        dst[4 * i + j] = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(k[j], scale));
    }
#endif
  }
}

#if __HVX_ARCH__ >= 79
// Keep the precise path out of the scale-group loop: with qfloat rewriting
// disabled, its register pressure can spill qf32 products and corrupt zeros
// and ties. This noinline leaf bounds live registers. The simulator oracle
// covers both R8 and remainder calls with --disable-handle-qfp.
template <int R>
static __attribute__((noinline)) void
tl_crouton_dequant4_general_block(HVX_Vector *__restrict__ dst,
                                  const HVX_Vector *__restrict__ src,
                                  HVX_Vector table, HVX_Vector scale) {
  tl_crouton_dequant4_block_impl<R, false>(dst, src, table, scale);
}
#endif

template <int R, bool Normal = false>
TL_CROUTON_IEEE TL_DEVICE void
tl_crouton_dequant4_block(HVX_Vector *__restrict__ dst,
                          const HVX_Vector *__restrict__ src, HVX_Vector table,
                          HVX_Vector scale) {
#if __HVX_ARCH__ >= 79
  if constexpr (!Normal) {
    tl_crouton_dequant4_general_block<R>(dst, src, table, scale);
    return;
  }
#endif
  tl_crouton_dequant4_block_impl<R, Normal>(dst, src, table, scale);
}

// Inline the selected arithmetic through the group and remainder loops.
template <bool Normal>
TL_CROUTON_IEEE TL_DEVICE void
tl_crouton_dequant4_groups(HVX_Vector *dst, const HVX_Vector *src,
                           const half *sfb, HVX_Vector table, int ld_sfb,
                           int per_group, int v0, int n, int g) {
  for (int v = v0, end = v0 + n; v < end; ++g) {
    const int stop = end < (g + 1) * per_group ? end : (g + 1) * per_group;
    HVX_Vector s = tl_hvx_load_bytes(sfb + g * ld_sfb, 64);
    s = Q6_V_lo_W(Q6_W_vshuff_VVR(s, s, -2));
    for (; v + 8 <= stop; v += 8)
      tl_crouton_dequant4_block<8, Normal>(dst + 4 * v, src + v, table, s);
    for (; v < stop; ++v)
      tl_crouton_dequant4_block<1, Normal>(dst + 4 * v, src + v, table, s);
  }
}

// Dequantizes panel registers [v0, v0 + n) of one 32-row panel of a 4-bit B
// into `w`, its weight tiles: register v covers columns [8v, 8v + 8) of K and
// becomes registers 4v..4v + 3 of the tiles, tile kt at w + kt * 1024.
// Normal promises every scale is finite and normal, established by the caller
// before executing the kernel. Otherwise use the exact general path, with no
// scale classification inside the dequantizer.
// `sfb` holds the panel's finite fp16 scales, factor (g, i) for group g of gb
// columns of K and row i at sfb[g * ld_sfb + i]; gb is a multiple of 8. A
// function of its own, as the GEMMs are (TL_GEMM): inlined into a kernel's
// loop it competes for registers and spills its lookup table.
template <bool Signed, bool Normal = false>
TL_CROUTON_IEEE static __attribute__((noinline)) void
tl_crouton_dequant4(half *__restrict__ w, const void *__restrict__ panel,
                    const half *__restrict__ sfb, int ld_sfb, int gb, int v0,
                    int n) {
  const HVX_Vector table =
      *reinterpret_cast<const HVX_Vector *>(tl_crouton_nibble_tables[Signed]);
  const HVX_Vector *src = reinterpret_cast<const HVX_Vector *>(panel);
  HVX_Vector *dst = reinterpret_cast<HVX_Vector *>(w);
  const int per_group = gb >> 3;
  const int first_group = v0 / per_group;
  tl_crouton_dequant4_groups<Normal>(dst, src, sfb, table, ld_sfb, per_group,
                                     v0, n, first_group);
}

#undef TL_CROUTON_IEEE
