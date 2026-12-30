#pragma once

#include <tl_templates/hexagon/hmx_gemm.h>

// Register j in each byte plane holds four rows, interleaved by column.
// Gather even and odd rows while joining bytes, then join halfwords to
// leave one row of 32 accumulator words in each register.
TL_HMX_INLINE void tl_hmx_int_rows(const HVX_Vector *planes,
                                   HVX_Vector (&rows)[4]) {
  HVX_Vector p0 = planes[0], p1 = planes[16];
  HVX_Vector p2 = planes[32], p3 = planes[48];
  HVX_Vector even_lo = Q6_Vb_vshuffe_VbVb(p1, p0);
  HVX_Vector odd_lo = Q6_Vb_vshuffo_VbVb(p1, p0);
  HVX_Vector even_hi = Q6_Vb_vshuffe_VbVb(p3, p2);
  HVX_Vector odd_hi = Q6_Vb_vshuffo_VbVb(p3, p2);
  rows[0] = Q6_Vh_vshuffe_VhVh(even_hi, even_lo);
  rows[1] = Q6_Vh_vshuffe_VhVh(odd_hi, odd_lo);
  rows[2] = Q6_Vh_vshuffo_VhVh(even_hi, even_lo);
  rows[3] = Q6_Vh_vshuffo_VhVh(odd_hi, odd_lo);
}

TL_HMX_INLINE void tl_hmx_int_store(int32_t *c, int ldc,
                                    const HVX_Vector *planes, bool clear) {
  for (int j = 0; j < 16; ++j) {
    HVX_Vector rows[4];
    tl_hmx_int_rows(planes + j, rows);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      int32_t *dst = c + (4 * j + r) * ldc;
      HVX_Vector v = rows[r];
      if (!clear)
        v = Q6_Vw_vadd_VwVw(v, tl_hvx_loadu(dst));
      tl_hvx_storeu(dst, v);
    }
  }
}

TL_HMX_INLINE void tl_hmx_int_bias(const HVX_Vector *config, int plane,
                                   int bank) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(config + 2 * plane) | bank;
  asm volatile("bias = mxmem2(%0)" ::"r"(addr) : "memory");
}

template <bool Paired>
TL_HMX_INLINE void tl_hmx_int_mac(int K, const uint8_t *a, const int8_t *b) {
  constexpr int weight_tile_bytes = Paired ? 2048 : 1024;
  asm volatile("mxclracc" ::: "memory");
  for (int k = 0; k < K / 32; k += 32) {
    int n = K / 32 - k < 32 ? K / 32 - k : 32;
    const uint8_t *ap = a + k * 2048;
    const int8_t *bp = b + k * weight_tile_bytes;
    unsigned ar = n * 2048u - 1;
    unsigned wr = ((n * weight_tile_bytes - 128u) & ~127u) | 0x7f;
    if constexpr (Paired)
      asm volatile("{ activation.ub = mxmem(%0, %1):deep\n"
                   "  weight.b = mxmem(%2, %3):deep }" ::"r"(ap),
                   "r"(ar), "r"(bp), "r"(wr)
                   : "memory");
    else
      asm volatile("{ activation.ub = mxmem(%0, %1):deep\n"
                   "  weight.b = mxmem(%2, %3) }" ::"r"(ap),
                   "r"(ar), "r"(bp), "r"(wr)
                   : "memory");
  }
}

TL_HMX_INLINE void tl_hmx_int_convert(HVX_Vector *out, int bank, bool retain) {
  int control = (1 << 15) | (bank << 12) | 2 | retain;
  asm volatile("cvt.ub = acc(%0)\n mxmem(%1, %2) = cvt" ::"r"(control),
               "r"(out), "r"(0xf00)
               : "memory");
}

TL_HMX_INLINE void tl_hmx_int_exact_config(HVX_Vector *banks) {
  for (int i = 0; i < 4; ++i) {
    banks[2 * i] = Q6_V_vsplat_R((24 - 8 * i) << 10);
    banks[2 * i + 1] = Q6_V_vzero();
  }
}

template <bool Shared, bool Paired = false>
TL_HMX_GEMM void
tl_hexagon_hmx_gemm_int(int M, int N, int K, int32_t *c, int ldc,
                        const uint8_t *a, int a_row_tile_bytes, const int8_t *b,
                        int panel_bytes, bool clear, uint8_t *stage,
                        uint32_t *config, bool reload_banks = false) {
  auto *banks = reinterpret_cast<HVX_Vector *>(config);
  tl_hmx_int_exact_config(banks);
  int32_t *previous = nullptr;
  auto acquire = [&]() {
    tl_hmx_unit_acquire();
#if __HVX_ARCH__ >= 79
    // Banks belong to the unit. Another worker may run a different conversion
    // between this worker's tiles and replace the scales and biases.
    if (!previous || reload_banks)
      for (int i = 0; i < 4; ++i)
        tl_hmx_int_bias(banks, i, i);
#endif
  };
  if constexpr (!Shared)
    acquire();

  auto *planes = reinterpret_cast<HVX_Vector *>(stage);
  constexpr int groups = Paired ? 2 : 1;
  constexpr int width = groups * 32;
  int slot = 0;
  auto store_previous = [&]() {
    for (int group = 0; group < groups; ++group)
      tl_hmx_int_store(previous + group * 32, ldc,
                       planes + ((slot ^ 1) * groups + group) * 64, clear);
  };
  for (int mt = 0; mt < M / 64; ++mt) {
    for (int nt = 0; nt < N / width; ++nt, slot ^= 1) {
      if constexpr (Shared)
        acquire();
      tl_hmx_int_mac<Paired>(K, a + mt * a_row_tile_bytes,
                             b + nt * panel_bytes);
      if constexpr (!Shared)
        if (previous)
          store_previous();
      // Releasing the fourth byte clears this accumulator and selects the next.
      for (int group = 0; group < groups; ++group) {
        for (int i = 0; i < 4; ++i) {
#if __HVX_ARCH__ >= 79
          int bank = i;
#else
          int bank = 0;
          tl_hmx_int_bias(banks, i, bank);
#endif
          auto *out = planes + (slot * groups + group) * 64 + i * 16;
          tl_hmx_int_convert(out, bank, i < 3);
        }
      }
      if constexpr (Shared) {
        tl_hmx_unit_release();
        if (previous)
          store_previous();
      }
      previous = c + mt * 64 * ldc + nt * width;
    }
  }
  if constexpr (!Shared)
    tl_hmx_unit_release();
  store_previous();
}

// Two planes per group. vdeal joins the two column groups into full rows.
// With a single group, only the first 32 halfwords of each row are stored.
// Aligned: c and the row pitch are whole registers, for plain vmem stores.
template <bool Paired, bool Aligned>
TL_HMX_INLINE void tl_hmx_requant_store(int16_t *__restrict c, int ldc,
                                        const HVX_Vector *__restrict planes) {
#pragma clang loop unroll_count(4)
  for (int q = 0; q < 16; ++q) {
    const HVX_Vector *l = planes + q, *r = Paired ? l + 32 : l;
    if constexpr (!Paired) {
      if (ldc == 32) {
        // Four half-register rows fill two registers when the rows abut.
        HVX_VectorPair pairs =
            Q6_W_vdeal_VVR(Q6_Vb_vshuffo_VbVb(l[16], l[0]),
                           Q6_Vb_vshuffe_VbVb(l[16], l[0]), -2);
        tl_hvx_store<Aligned>(c + 128 * q, Q6_V_lo_W(pairs));
        tl_hvx_store<Aligned>(c + 128 * q + 64, Q6_V_hi_W(pairs));
        continue;
      }
    }
    HVX_VectorPair even = Q6_W_vdeal_VVR(Q6_Vb_vshuffe_VbVb(r[16], r[0]),
                                         Q6_Vb_vshuffe_VbVb(l[16], l[0]), -2);
    HVX_VectorPair odd = Q6_W_vdeal_VVR(Q6_Vb_vshuffo_VbVb(r[16], r[0]),
                                        Q6_Vb_vshuffo_VbVb(l[16], l[0]), -2);
    HVX_Vector rows[] = {Q6_V_lo_W(even), Q6_V_lo_W(odd), Q6_V_hi_W(even),
                         Q6_V_hi_W(odd)};
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      auto *dst = c + (4 * q + i) * ldc;
      if constexpr (Paired)
        tl_hvx_store<Aligned>(dst, rows[i]);
      else
        tl_hvx_store_bytes(dst, rows[i], 64);
    }
  }
}

TL_HMX_INLINE void tl_hmx_requant_exact_store(int16_t *c, int ldc,
                                              const HVX_Vector *planes,
                                              HVX_Vector bias,
                                              HVX_Vector shift) {
  for (int q = 0; q < 16; ++q) {
    HVX_Vector rows[4];
    tl_hmx_int_rows(planes + q, rows);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      HVX_Vector x = Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(rows[i], bias), shift);
      tl_hvx_store_bytes(c + (4 * q + i) * ldc, Q6_Vh_vpacke_VwVw(x, x), 64);
    }
  }
}

// Prepare both bytes of each column from the same bias. Out-of-range shifts
// use the four exact word bytes and the logical map in HVX registers.
template <int Groups>
TL_HMX_INLINE bool
tl_hmx_requant_config(const int32_t *bias, const int32_t *shift,
                      HVX_Vector (&biases)[Groups],
                      HVX_Vector (&shifts)[Groups], HVX_Vector *banks) {
  for (int g = 0; g < Groups; ++g) {
    biases[g] = tl_hvx_loadu(bias + 32 * g);
    shifts[g] = tl_hvx_loadu(shift + 32 * g);
  }
  HVX_Vector limit = Q6_V_vsplat_R(16);
  HVX_VectorPred outside = Q6_Q_vcmp_gt_VuwVuw(shifts[0], limit);
  if constexpr (Groups == 2)
    outside = Q6_Q_or_QQ(outside, Q6_Q_vcmp_gt_VuwVuw(shifts[1], limit));
  bool exact = Q6_R_vextract_VR(Q6_Vw_prefixsum_Q(outside), 124) != 0;
  if (exact) {
    tl_hmx_int_exact_config(banks);
  } else {
    for (int i = 0; i < 2 * Groups; ++i) {
      HVX_Vector exponent =
          Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24 - 8 * (i % 2)), shifts[i / 2]);
      banks[2 * i] = Q6_Vw_vasl_VwR(exponent, 10);
      banks[2 * i + 1] = biases[i / 2];
    }
  }
  return exact;
}

template <bool Shared, bool Paired>
TL_HMX_GEMM void tl_hexagon_hmx_gemm_int_requant(
    int M, int N, int K, int16_t *c, int ldc, const uint8_t *a,
    int a_row_tile_bytes, const int8_t *b, int panel_bytes, const int32_t *bias,
    const int32_t *shift, uint8_t *stage, uint32_t *config) {
  constexpr int groups = Paired ? 2 : 1, width = groups * 32;
  auto *banks = reinterpret_cast<HVX_Vector *>(config);
  auto *planes = reinterpret_cast<HVX_Vector *>(stage);
  // Four planes of scratch also hold two ordinary two-byte results, so HVX
  // joins each tile while HMX multiplies the next one.
  int16_t *pending = nullptr;
  const HVX_Vector *pending_planes = nullptr;
  const bool aligned =
      !((reinterpret_cast<uintptr_t>(c) | (ldc * sizeof(int16_t))) % 128);
  auto join_pending = [&] {
    if (pending && aligned)
      tl_hmx_requant_store<Paired, true>(pending, ldc, pending_planes);
    else if (pending)
      tl_hmx_requant_store<Paired, false>(pending, ldc, pending_planes);
    pending = nullptr;
  };
  if constexpr (!Shared)
    tl_hmx_unit_acquire();
  int slot = 0;
  for (int nt = 0; nt < N / width; ++nt) {
    HVX_Vector biases[groups], shifts[groups];
    bool exact = false;
    for (int mt = 0; mt < M / 64; ++mt) {
      if constexpr (Shared)
        tl_hmx_unit_acquire();
      tl_hmx_int_mac<Paired>(K, a + mt * a_row_tile_bytes,
                             b + nt * panel_bytes);
      // HVX prepares the conversion while HMX multiplies: banks only act at
      // conversion. A new column's banks replace the ones the pending tile's
      // conversion read, so that tile is joined first.
      if (mt == 0) {
        join_pending();
        exact = tl_hmx_requant_config(bias + nt * width, shift + nt * width,
                                      biases, shifts, banks);
      }
#if __HVX_ARCH__ >= 79
      // All banks belong to the unit, including between workers of this GEMM.
      if (Shared || mt == 0)
        for (int i = 0; i < (exact ? 4 : 2 * groups); ++i)
          tl_hmx_int_bias(banks, i, i);
#endif
      HVX_Vector *tile = planes + (exact ? 0 : slot * groups * 32);
      int bytes = exact ? 4 : 2;
      for (int g = 0; g < groups; ++g)
        for (int i = 0; i < bytes; ++i) {
          int index = exact ? i : 2 * g + i;
#if __HVX_ARCH__ >= 79
          int bank = index;
#else
          int bank = 0;
          tl_hmx_int_bias(banks, index, bank);
#endif
          tl_hmx_int_convert(tile + (bytes * g + i) * 16, bank, i + 1 < bytes);
        }
      if constexpr (Shared)
        tl_hmx_unit_release();
      int16_t *dst = c + mt * 64 * ldc + nt * width;
      if (exact) {
        // All four planes: no tile is pending (joined at mt == 0).
        for (int g = 0; g < groups; ++g)
          tl_hmx_requant_exact_store(dst + 32 * g, ldc, planes + 64 * g,
                                     biases[g], shifts[g]);
      } else {
        join_pending();
        pending = dst;
        pending_planes = tile;
        slot ^= 1;
      }
    }
  }
  if constexpr (!Shared)
    tl_hmx_unit_release();
  join_pending();
}

TL_HMX_INLINE bool tl_hmx_bias_may_wrap(int K, HVX_Vector bound) {
  int limit = K > INT32_MAX / (255 * 128) ? -1 : INT32_MAX - 255 * 128 * K;
  auto outside = Q6_Q_vcmp_gt_VwVw(bound, Q6_V_vsplat_R(limit));
  return Q6_R_vextract_VR(Q6_Vw_prefixsum_Q(outside), 124) != 0;
}

TL_HMX_INLINE HVX_Vector tl_hmx_pack_bytes(const HVX_Vector (&rows)[4]) {
  return Q6_Vb_vshuffe_VbVb(Q6_Vh_vshuffe_VhVh(rows[3], rows[1]),
                            Q6_Vh_vshuffe_VhVh(rows[2], rows[0]));
}

// The saturating converter does not wrap a biased sum at int32 overflow.
// When the column bound permits overflow, add to the four exact bytes in
// HVX instead. Replace each group of four planes by a single byte plane.
TL_HMX_GEMM void tl_hmx_byte_exact(HVX_Vector *out, const HVX_Vector *planes,
                                   HVX_Vector bias, HVX_Vector scale) {
  HVX_Vector shift =
      Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), Q6_Vw_vasr_VwR(scale, 10));
  HVX_Vector gain = Q6_V_vor_VV(Q6_V_vand_VV(scale, Q6_V_vsplat_R(1023)),
                                Q6_V_vsplat_R(1024));
  for (int q = 0; q < 16; ++q) {
    HVX_Vector rows[4];
    tl_hmx_int_rows(planes + q, rows);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      HVX_Vector x = Q6_Vw_vadd_VwVw(rows[i], bias);
      x = Q6_Vw_vmax_VwVw(x, Q6_V_vzero());
      x = Q6_Vw_vmin_VwVw(x, Q6_V_vsplat_R(1 << 26));
      x = Q6_Vw_vasr_VwVw(Q6_Vw_vasl_VwR(x, 4), shift);
      x = Q6_Vw_vmin_VwVw(x, Q6_V_vsplat_R(4096));
      x = Q6_Vw_vasr_VwR(Q6_Vw_vmpyie_VwVuh(x, gain), 14);
      rows[i] = Q6_Vw_vmin_VwVw(x, Q6_V_vsplat_R(255));
    }
    out[q] = tl_hmx_pack_bytes(rows);
  }
}

// Accumulate one contiguous 64-row slice from a tiled activation. A
// shifted panel draws the suffix of one tile and prefix of the next
// in the same channel panel. The high field of Rt is their byte stride.
template <int Channels, int Start>
TL_HMX_INLINE void tl_hmx_int_slice(const uint8_t *a, const int8_t *b) {
  constexpr int row = Start % 64;
  constexpr int stride = Channels * 64;
  a += (Start / 64) * stride;
  if constexpr (row == 0) {
    asm volatile("{ activation.ub = mxmem(%0, %1):deep\n"
                 "  weight.b = mxmem(%2, %1):deep }" ::"r"(a),
                 "r"(stride - 1), "r"(b)
                 : "memory");
  } else {
    constexpr int offset = ((row >> 2) << 7) | (row & 3);
#pragma clang loop unroll(full)
    for (int panel = 0; panel < Channels / 32; ++panel) {
      auto rs = reinterpret_cast<uintptr_t>(a + panel * 2048) | offset;
      asm volatile("{ activation.ub = mxmem(%0, %1):single\n"
                   "  weight.b = mxmem(%2, %3):deep }" ::"r"(rs),
                   "r"(stride + 2047), "r"(b + panel * 2048), "r"(2047)
                   : "memory");
    }
  }
}

// A zero row pitch denotes whole native byte tiles. Unaligned tile views
// and ordinary rows go through one aligned tile, never an int32 matrix.
template <bool Shared, bool Paired, int Channels = 0, int... Starts>
TL_HMX_INLINE void tl_hexagon_hmx_gemm_int_requant(
    int M, int N, int K, uint8_t *c, int ldc, const uint8_t *a,
    int a_row_tile_bytes, const int8_t *b, int panel_bytes, const int32_t *bias,
    const int32_t *scale, uint8_t *stage, uint32_t *config) {
  constexpr int groups = Paired ? 2 : 1, width = groups * 32;
  auto *banks = reinterpret_cast<HVX_Vector *>(config);
  bool direct = !ldc && !(reinterpret_cast<uintptr_t>(c) % 2048);
  if constexpr (!Shared)
    tl_hmx_unit_acquire();
  for (int nt = 0; nt < N / width; ++nt) {
    HVX_Vector bound = Q6_V_vzero();
    for (int g = 0; g < groups; ++g) {
      int col = nt * width + g * 32;
      banks[2 * g] = tl_hvx_loadu(scale + col);
      banks[2 * g + 1] = tl_hvx_loadu(bias + col);
      bound = Q6_Vw_vmax_VwVw(bound, Q6_Vw_vabs_Vw_sat(banks[2 * g + 1]));
    }
    bool exact = tl_hmx_bias_may_wrap(K, bound);
    if (exact)
      tl_hmx_int_exact_config(banks);
    for (int mt = 0; mt < M / 64; ++mt) {
      auto *dst = c + (mt * N + nt * width) * 64;
      auto *tile = direct ? dst : stage;
      if constexpr (Shared)
        tl_hmx_unit_acquire();
      if constexpr (sizeof...(Starts)) {
        static_assert(Paired && Channels == 64);
        asm volatile("mxclracc" ::: "memory");
        int tap = 0;
        (tl_hmx_int_slice<Channels, Starts>(a, b + nt * panel_bytes +
                                                   tap++ * Channels * 64),
         ...);
      } else {
        tl_hmx_int_mac<Paired>(K, a + mt * a_row_tile_bytes,
                               b + nt * panel_bytes);
      }
      for (int g = 0; g < groups; ++g) {
        if (exact) {
          auto *planes = reinterpret_cast<HVX_Vector *>(stage) + g * 64;
          for (int i = 0; i < 4; ++i) {
            tl_hmx_int_bias(banks, i, 0);
            tl_hmx_int_convert(planes + i * 16, 0, i < 3);
          }
        } else {
          tl_hmx_int_bias(banks, g, 0);
          Q6_mxmem_AR_after_sat_ub(tile + g * 2048, 0xf00);
        }
      }
      if constexpr (Shared)
        tl_hmx_unit_release();
      if (exact) {
        for (int g = 0; g < groups; ++g) {
          int col = nt * width + g * 32;
          tl_hmx_byte_exact(reinterpret_cast<HVX_Vector *>(tile) + g * 16,
                            reinterpret_cast<HVX_Vector *>(stage) + g * 64,
                            tl_hvx_loadu(bias + col),
                            tl_hvx_loadu(scale + col));
        }
      }
      if (ldc)
        tl_crouton_copy<false, false>(tile, 1, groups, 0, 0, 64, width,
                                      c + mt * 64 * ldc + nt * width, ldc, 1);
      else if (!direct)
        memcpy(dst, tile, width * 64);
    }
  }
  if constexpr (!Shared)
    tl_hmx_unit_release();
}

// Restore the wrapping low byte and saturated high byte in place when
// the addition can overflow before the shift.
TL_HMX_GEMM void tl_hmx_sum_exact(HVX_Vector *planes, HVX_Vector bias,
                                  HVX_Vector shift) {
  for (int q = 0; q < 16; ++q) {
    HVX_Vector lo[4], hi[4];
    tl_hmx_int_rows(planes + q, lo);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      lo[i] = Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(lo[i], bias), shift);
      HVX_Vector h = Q6_Vw_vmax_VwVw(Q6_Vw_vasr_VwR(lo[i], 8), Q6_V_vzero());
      hi[i] = Q6_Vw_vmin_VwVw(h, Q6_V_vsplat_R(255));
    }
    planes[q] = tl_hmx_pack_bytes(lo);
    planes[q + 16] = tl_hmx_pack_bytes(hi);
  }
}

TL_HMX_INLINE HVX_Vector tl_hmx_sum_half(HVX_Vector term, HVX_Vector gain,
                                         HVX_Vector byte, HVX_Vector factor) {
  HVX_Vector addend =
      Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vasl_VhR(byte, 7), factor);
  // Rounding with five fractional bits and saturating to uint8 makes
  // saturation of the intermediate sum to int16 unobservable.
  return Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(term, gain), addend);
}

template <bool Aligned>
TL_HMX_INLINE void tl_hmx_sum_store(uint8_t *dst, const uint8_t *add,
                                    const HVX_Vector *tile, HVX_Vector gain,
                                    HVX_Vector factor) {
  for (int q = 0; q < 16; ++q) {
    HVX_Vector bytes = tl_hvx_load<Aligned>(add + q * 128);
    HVX_Vector lo = tile[q];
    HVX_Vector hi = Q6_V_vxor_VV(tile[q + 16], Q6_Vb_vsplat_R(128));
    HVX_Vector even =
        tl_hmx_sum_half(Q6_Vb_vshuffe_VbVb(hi, lo), gain,
                        Q6_V_vand_VV(bytes, Q6_Vh_vsplat_R(255)), factor);
    HVX_Vector odd = tl_hmx_sum_half(Q6_Vb_vshuffo_VbVb(hi, lo), gain,
                                     Q6_Vuh_vlsr_VuhR(bytes, 8), factor);
    tl_hvx_store<Aligned>(dst + q * 128,
                          Q6_Vub_vasr_VhVhR_rnd_sat(odd, even, 5));
  }
}

// Both inputs of the sum use four-row tiles. Hold HMX for a short band,
// then release it before applying the two rounded multiplies on HVX.
template <bool Shared, bool Paired>
TL_HMX_INLINE void tl_hexagon_hmx_gemm_int_requant(
    int M, int N, int K, uint8_t *c, const uint8_t *other, const uint8_t *a,
    int a_row_tile_bytes, const int8_t *b, int panel_bytes, const int32_t *bias,
    const int32_t *params, uint8_t *stage, uint32_t *config) {
  constexpr int groups = Paired ? 2 : 1, width = groups * 32;
  const auto *settings = reinterpret_cast<const HVX_Vector *>(bias);
  auto *banks = reinterpret_cast<HVX_Vector *>(config);
  auto *planes = reinterpret_cast<HVX_Vector *>(stage);
  bool aligned =
      !((reinterpret_cast<uintptr_t>(other) | reinterpret_cast<uintptr_t>(c)) &
        127);
  if constexpr (!Shared)
    tl_hmx_unit_acquire();
  for (int nt = 0; nt < N / width; nt += 4) {
    int count = N / width - nt;
    if (count > 4)
      count = 4;
    const auto *first = settings + nt * groups * 4;
    HVX_Vector bound = Q6_V_vzero();
    for (int g = 0; g < count * groups; ++g)
      bound = Q6_Vw_vmax_VwVw(bound, Q6_Vw_vabs_Vw_sat(first[g * 4 + 1]));
    bool exact = tl_hmx_bias_may_wrap(K, bound);
    if (exact)
      tl_hmx_int_exact_config(banks);
    for (int mt = 0; mt < M / 64; ++mt) {
      if constexpr (Shared)
        tl_hmx_unit_acquire();
      for (int panel = 0; panel < count; ++panel) {
        tl_hmx_int_mac<Paired>(K, a + mt * a_row_tile_bytes,
                               b + (nt + panel) * panel_bytes);
        for (int j = 0; j < groups; ++j) {
          int g = panel * groups + j;
          auto *tile = planes + g * 64;
          if (exact) {
            for (int i = 0; i < 4; ++i) {
              tl_hmx_int_bias(banks, i, 0);
              tl_hmx_int_convert(tile + i * 16, 0, i < 3);
            }
          } else {
            tl_hmx_int_bias(first, 2 * g, 0);
            tl_hmx_int_convert(tile, 0, true);
            tl_hmx_int_bias(first, 2 * g + 1, 0);
            Q6_mxmem_AR_after_sat_ub(tile + 16, 0xf00);
          }
        }
      }
      if constexpr (Shared)
        tl_hmx_unit_release();
      for (int g = 0; g < count * groups; ++g) {
        auto *tile = planes + g * 64;
        if (exact) {
          HVX_Vector shift = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24),
                                             Q6_Vw_vasr_VwR(first[4 * g], 10));
          tl_hmx_sum_exact(tile, first[4 * g + 1], shift);
        }
        int col = nt * width + g * 32;
        int offset = (mt * N + col) * 64;
        HVX_Vector gain = tl_hvx_loadu(params + col);
        HVX_Vector factor = tl_hvx_loadu(params + N + col);
        if (aligned)
          tl_hmx_sum_store<true>(c + offset, other + offset, tile, gain,
                                 factor);
        else
          tl_hmx_sum_store<false>(c + offset, other + offset, tile, gain,
                                  factor);
      }
    }
  }
  if constexpr (!Shared)
    tl_hmx_unit_release();
}
