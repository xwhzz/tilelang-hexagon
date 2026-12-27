#pragma once
#include <hexagon_types.h>
#include <stdint.h>
#include <type_traits>

#ifndef TL_DEVICE
#define TL_DEVICE static inline __attribute__((always_inline))
#endif

// Truncate the magnitude of a finite IEEE half in each lane. The 11-bit
// significand is positive, so a negative shift count discards the fraction.
TL_DEVICE HVX_Vector tl_hvx_trunc_half_magnitude(HVX_Vector bits) {
  HVX_Vector sig = Q6_V_vor_VV(Q6_V_vand_VV(bits, Q6_Vh_vsplat_R(1023)),
                               Q6_Vh_vsplat_R(1024));
  HVX_Vector exponent =
      Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(bits, 10), Q6_Vh_vsplat_R(31));
  // The instruction uses a signed five-bit shift. Smaller exponents
  // represent magnitudes below one, all of which truncate to zero.
  HVX_Vector shift = Q6_Vh_vsub_VhVh(exponent, Q6_Vh_vsplat_R(25));
  return Q6_Vh_vasl_VhVh(sig, Q6_Vh_vmax_VhVh(shift, Q6_Vh_vsplat_R(-15)));
}

// v73/v75 Qfloat conversions do not implement IEEE casts: multiplying a half
// by 1.0 changes finite values and treats Inf/NaN as finite. Scoped native
// IEEE operations widen exactly and narrow with round-to-nearest, ties-to-even,
// preserving signed zeros and infinities. NaN payload/quieting is not a
// cross-architecture contract. v79 retains native vcvt behavior (including
// narrowing exact -0.0f to +0.0h). These helpers keep the even/odd lane
// convention.

#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
// Keep native IEEE conversions on feature-specific leaves. Default-feature
// callers retain their arithmetic policy; IEEE callers can inline the leaves.
// Widening is exact; narrowing uses round-to-nearest, ties-to-even. Signed
// zeros and infinities are preserved. NaN payload and exception flags are not
// a cast contract; the multiply can quiet signaling NaNs.
// The multiply returns the positive default NaN for every NaN input, while
// v79's native conversion and scalar casts keep the sign. That suffices for
// sums and products, whose NaN results have no defined sign either.
static inline __attribute__((target("hvx-ieee-fp"))) HVX_VectorPair
tl_hvx_widen_half_ieee_arith(HVX_Vector h) {
  return Q6_Wsf_vmpy_VhfVhf(h, Q6_Vh_vsplat_R(0x3c00));
}

// HVX vmax/vmin order NaNs by sign, so a conversion restores each half's
// sign bit. It is already correct in every non-NaN result, so an OR suffices;
// one shuffle moves the even and odd signs to bit 31 of their words, in the
// multiply's even/odd layout.
static inline __attribute__((target("hvx-ieee-fp"))) HVX_VectorPair
tl_hvx_widen_half_ieee(HVX_Vector h) {
  HVX_VectorPair w = tl_hvx_widen_half_ieee_arith(h);
  HVX_VectorPair sign = Q6_Wh_vshuffoe_VhVh(
      Q6_V_vand_VV(h, Q6_V_vsplat_R(0x80008000)), Q6_V_vzero());
  return Q6_W_vcombine_VV(Q6_V_vor_VV(Q6_V_hi_W(w), Q6_V_hi_W(sign)),
                          Q6_V_vor_VV(Q6_V_lo_W(w), Q6_V_lo_W(sign)));
}

static inline __attribute__((target("hvx-ieee-fp"))) HVX_Vector
tl_hvx_narrow_float_ieee(HVX_Vector even, HVX_Vector odd) {
  return Q6_Vhf_vcvt_VsfVsf(even, odd);
}

// An fp32 sum rounded to nearest even. Qfloat is not one here: converting a
// qf32 sum to IEEE sets the low significand bit of most results (100 + 0.25
// reads 100.250008), and a qf32 sum of two qf32 zeros reads as the smallest
// denormal.
static inline __attribute__((target("hvx-ieee-fp"))) HVX_Vector
tl_hvx_add_sf_ieee(HVX_Vector a, HVX_Vector b) {
  return Q6_Vsf_vadd_VsfVsf(a, b);
}
#endif

typedef uint32_t tl_hvx_u32 __attribute__((ext_vector_type(32)));
TL_DEVICE tl_hvx_u32 tl_hvx_as_u32(HVX_Vector v) {
  tl_hvx_u32 r;
  __builtin_memcpy(&r, &v, 128);
  return r;
}
TL_DEVICE HVX_Vector tl_hvx_as_vector(tl_hvx_u32 v) {
  HVX_Vector r;
  __builtin_memcpy(&r, &v, 128);
  return r;
}
#if __HVX_ARCH__ < 79
TL_DEVICE tl_hvx_u32 tl_hvx_widen_half_bits(tl_hvx_u32 h) {
  tl_hvx_u32 sign = (h & 0x8000u) << 16;
  tl_hvx_u32 mag = h & 0x7fffu;
  tl_hvx_u32 m = h & 0x3ffu;
  tl_hvx_u32 lz = tl_hvx_as_u32(Q6_Vuw_vcl0_Vuw(tl_hvx_as_vector(m)));
  tl_hvx_u32 sub = ((134u - lz) << 23) | ((m << (lz - 8u)) & 0x7fffffu);
  tl_hvx_u32 normal = (mag << 13) + 0x38000000u;
  tl_hvx_u32 out = mag < 0x400u ? sub : normal;
  out = mag == 0 ? tl_hvx_u32{} : out;
  out = mag >= 0x7c00u ? ((m << 13) | 0x7f800000u) : out;
  return out | sign;
}
#endif
TL_DEVICE tl_hvx_u32 tl_hvx_narrow_float_bits(tl_hvx_u32 bits) {
  tl_hvx_u32 sign = (bits >> 16) & 0x8000u;
  tl_hvx_u32 mag = bits & 0x7fffffffu;
  tl_hvx_u32 m = (mag & 0x7fffffu) | 0x800000u;
  tl_hvx_u32 shift = 126u - (mag >> 23);
  shift = shift < 14u ? tl_hvx_u32(14u) : shift;
  shift = shift > 24u ? tl_hvx_u32(24u) : shift;
  tl_hvx_u32 bias = (tl_hvx_u32(1u) << (shift - 1u)) - 1u + ((m >> shift) & 1u);
  tl_hvx_u32 sub = (m + bias) >> shift;
  tl_hvx_u32 norm = (mag + 0xfffu + ((mag >> 13) & 1u) - 0x38000000u) >> 13;
  tl_hvx_u32 out = mag < 0x38800000u ? sub : norm;
  out = mag <= 0x33000000u ? tl_hvx_u32{} : out;
  out = mag >= 0x477ff000u ? tl_hvx_u32(0x7c00u) : out;
  out = mag > 0x7f800000u ? ((mag >> 13) & 0x3ffu) | 0x7e00u : out;
  return out | sign;
}

#if __HVX_ARCH__ < 79
// Generic vector casts keep their lanes in logical order. The HVX conversion
// entry points below instead return even/odd lanes for Crouton and math users.
template <typename To, typename From>
constexpr bool tl_hvx_ieee_half_cast =
    (std::is_same_v<To, float> && std::is_same_v<From, __fp16>) ||
    (std::is_same_v<To, __fp16> && std::is_same_v<From, float>);

template <typename To, typename From, int N>
TL_DEVICE void tl_hvx_convert_vector(void *dst, const void *src) {
  static_assert(tl_hvx_ieee_half_cast<To, From>, "half/float vector cast");
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
  // Capture the complete input before any output store, including overlapping
  // source/destination ranges. Copies use N's logical size, not padded vectors.
  alignas(128) uint8_t captured[N * sizeof(From)];
  __builtin_memcpy(captured, src, sizeof(captured));
#pragma clang loop unroll(full)
  for (int i = 0; i < N; i += 64) {
    const int lanes = N - i < 64 ? N - i : 64;
    if constexpr (sizeof(From) == 2) {
      HVX_Vector input{};
      __builtin_memcpy(&input, captured + i * 2, lanes * 2);
      HVX_VectorPair split = tl_hvx_widen_half_ieee(input);
      HVX_VectorPair ordered =
          Q6_W_vshuff_VVR(Q6_V_hi_W(split), Q6_V_lo_W(split), -4);
      __builtin_memcpy(static_cast<char *>(dst) + i * 4, &ordered, lanes * 4);
    } else {
      HVX_VectorPair input{};
      __builtin_memcpy(&input, captured + i * 4, lanes * 4);
      HVX_VectorPair split =
          Q6_W_vdeal_VVR(Q6_V_hi_W(input), Q6_V_lo_W(input), -4);
      HVX_Vector ordered =
          tl_hvx_narrow_float_ieee(Q6_V_lo_W(split), Q6_V_hi_W(split));
      __builtin_memcpy(static_cast<char *>(dst) + i * 2, &ordered, lanes * 2);
    }
  }
#else
  using input_word = std::conditional_t<sizeof(From) == 2, uint16_t, uint32_t>;
  using output_word = std::conditional_t<sizeof(To) == 2, uint16_t, uint32_t>;
  typedef input_word input_vec __attribute__((ext_vector_type(N)));
  typedef output_word output_vec __attribute__((ext_vector_type(N)));
  typedef uint32_t wide_vec __attribute__((ext_vector_type(N)));
  input_vec input;
  __builtin_memcpy(&input, src, sizeof(input));
  wide_vec bits = __builtin_convertvector(input, wide_vec);
#pragma clang loop unroll(full)
  for (int i = 0; i < N; i += 32) {
    const int lanes = N - i < 32 ? N - i : 32;
    tl_hvx_u32 part{};
    __builtin_memcpy(&part, reinterpret_cast<const char *>(&bits) + i * 4,
                     lanes * 4);
    if constexpr (sizeof(From) == 2)
      part = tl_hvx_widen_half_bits(part);
    else
      part = tl_hvx_narrow_float_bits(part);
    __builtin_memcpy(reinterpret_cast<char *>(&bits) + i * 4, &part, lanes * 4);
  }
  output_vec output = __builtin_convertvector(bits, output_vec);
  __builtin_memcpy(dst, &output, sizeof(output));
#endif
}
#endif

#if __HVX_ARCH__ == 79
// QFloat extended state cannot be spilled or shuffled. Keep the pair
// inside one asm block until both halves hold ordinary IEEE values.
TL_DEVICE HVX_VectorPair tl_hvx_multiply_hf_to_sf(HVX_Vector x, HVX_Vector y) {
  HVX_Vector even, odd;
  asm("v31:30.qf32 = vmpy(%2.hf, %3.hf)\n\t"
      "{ %0.sf = v30.qf32; %1.sf = v31.qf32 }"
      : "=v"(even), "=v"(odd)
      : "v"(x), "v"(y)
      : "v30", "v31");
  return Q6_W_vcombine_VV(odd, even);
}
#endif

TL_DEVICE HVX_VectorPair tl_hvx_convert_hf_to_sf(HVX_Vector h) {
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
  return tl_hvx_widen_half_ieee(h);
#elif __HVX_ARCH__ == 79
  return tl_hvx_multiply_hf_to_sf(h, Q6_Vh_vsplat_R(0x3c00));
#elif __HVX_ARCH__ > 79
  return Q6_Wsf_vcvt_Vhf(h);
#else
  tl_hvx_u32 bits = tl_hvx_as_u32(h);
  return Q6_W_vcombine_VV(
      tl_hvx_as_vector(tl_hvx_widen_half_bits(bits >> 16)),
      tl_hvx_as_vector(tl_hvx_widen_half_bits(bits & 0xffffu)));
#endif
}

// The same widening for sums and products only: a NaN lane stays a NaN, but
// on v73/v75 not necessarily with its sign.
TL_DEVICE HVX_VectorPair tl_hvx_convert_hf_to_sf_arith(HVX_Vector h) {
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
  return tl_hvx_widen_half_ieee_arith(h);
#else
  return tl_hvx_convert_hf_to_sf(h);
#endif
}

TL_DEVICE HVX_Vector tl_hvx_convert_sf_to_hf(HVX_Vector even, HVX_Vector odd) {
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
  return tl_hvx_narrow_float_ieee(even, odd);
#elif __HVX_ARCH__ >= 79
  return Q6_Vhf_vcvt_VsfVsf(even, odd);
#else
  return tl_hvx_as_vector(tl_hvx_narrow_float_bits(tl_hvx_as_u32(even)) |
                          (tl_hvx_narrow_float_bits(tl_hvx_as_u32(odd)) << 16));
#endif
}
