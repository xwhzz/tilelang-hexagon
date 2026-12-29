#pragma once
// Widening arithmetic for a whole number of native vectors. Included
// after the vec_type definitions in common.h.
#if __HVX_ARCH__ == 79
#include <tl_templates/hexagon/hvx_convert.h>
#endif

// Byte products produce even lanes in one register and odd lanes in
// another. Keep this order until every term of the sum has been added.
template <typename T, int N>
TL_DEVICE HVX_Vector tl_hvx_operand(const vec_type<T, N> &src, int index = 0) {
  HVX_Vector v;
  __builtin_memcpy(&v, reinterpret_cast<const char *>(&src.v) + 128 * index,
                   128);
  return v;
}

TL_DEVICE HVX_VectorPair tl_hvx_byte_terms(HVX_VectorPair sum) { return sum; }

template <typename U, typename K, typename... Rest>
TL_DEVICE HVX_VectorPair tl_hvx_byte_terms(HVX_VectorPair sum,
                                           const vec_type<U, 128> &src, K scale,
                                           const Rest &...rest) {
  static_assert(sizeof(U) == 1 && sizeof(K) == 1);
  auto x = tl_hvx_operand(src);
  unsigned k = static_cast<uint8_t>(scale) * 0x01010101u;
  if constexpr (std::is_unsigned_v<U> && std::is_unsigned_v<K>)
    sum = Q6_Wuh_vmpyacc_WuhVubRub(sum, x, k);
  else if constexpr (std::is_unsigned_v<U>)
    sum = Q6_Wh_vmpyacc_WhVubRb(sum, x, k);
  else if constexpr (std::is_unsigned_v<K>)
    sum = Q6_Wh_vmpyacc_WhVubVb(sum, Q6_V_vsplat_R(k), x);
  else
    sum = Q6_Wh_vmpyacc_WhVbVb(sum, x, Q6_V_vsplat_R(k));
  return tl_hvx_byte_terms(sum, rest...);
}

// A word sum must not wrap through 16 bits. Unpack just the data,
// combine the coefficient with the multiply, and accumulate in words.
template <int Part>
TL_DEVICE HVX_VectorPair tl_hvx_word_terms(HVX_VectorPair sum) {
  return sum;
}

template <int Part, typename U, typename K, typename... Rest>
TL_DEVICE HVX_VectorPair tl_hvx_word_terms(HVX_VectorPair sum,
                                           const vec_type<U, 128> &src, K scale,
                                           const Rest &...rest) {
  static_assert(sizeof(U) == 1 && sizeof(K) == 1);
  HVX_Vector x = tl_hvx_operand(src);
  auto halves =
      std::is_signed_v<U> ? Q6_Wh_vunpack_Vb(x) : Q6_Wuh_vunpack_Vub(x);
  unsigned k = static_cast<uint16_t>(scale) * 0x10001u;
  sum = Q6_Ww_vmpyacc_WwVhRh(sum, Part ? Q6_V_hi_W(halves) : Q6_V_lo_W(halves),
                             k);
  return tl_hvx_word_terms<Part>(sum, rest...);
}

template <typename T, typename... Args>
TL_DEVICE vec_type<T, 128> tl_hvx_byte_sum(const vec_type<T, 128> &seed,
                                           const Args &...terms) {
  static_assert(sizeof(T) == 2 || sizeof(T) == 4);
  vec_type<T, 128> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < sizeof(T) / 2; i++) {
    auto s = Q6_W_vdeal_VVR(tl_hvx_operand(seed, 2 * i + 1),
                            tl_hvx_operand(seed, 2 * i),
                            -static_cast<int>(sizeof(T)));
    if constexpr (sizeof(T) == 2)
      s = tl_hvx_byte_terms(s, terms...);
    else
      s = i ? tl_hvx_word_terms<1>(s, terms...)
            : tl_hvx_word_terms<0>(s, terms...);
    auto ordered = Q6_W_vshuff_VVR(Q6_V_hi_W(s), Q6_V_lo_W(s),
                                   -static_cast<int>(sizeof(T)));
    __builtin_memcpy(reinterpret_cast<char *>(&out.v) + 256 * i, &ordered, 256);
  }
  return out;
}

// Each vmpa multiplies the low vector by the even byte of a scalar
// halfword and the high vector by the odd byte. Keep the even and odd
// halfword results separate until the last pair has accumulated.
TL_DEVICE vec_type<uint16_t, 128>
tl_hvx_four_byte_sum(const vec_type<uint8_t, 128> &a, uint8_t ka,
                     const vec_type<uint8_t, 128> &b, uint8_t kb,
                     const vec_type<uint8_t, 128> &c, uint8_t kc,
                     const vec_type<uint8_t, 128> &d, uint8_t kd) {
  auto ab = Q6_W_vcombine_VV(tl_hvx_operand(b), tl_hvx_operand(a));
  auto cd = Q6_W_vcombine_VV(tl_hvx_operand(d), tl_hvx_operand(c));
  unsigned x = (ka | (kb << 8)) * 0x10001u;
  unsigned y = (kc | (kd << 8)) * 0x10001u;
  auto s = Q6_Wh_vmpaacc_WhWubRub(Q6_Wh_vmpa_WubRub(ab, x), cd, y);
  auto v = Q6_W_vshuff_VVR(Q6_V_hi_W(s), Q6_V_lo_W(s), -2);
  vec_type<uint16_t, 128> out;
  __builtin_memcpy(&out.v, &v, 256);
  return out;
}

// Start an unseeded unsigned sum directly with the first product.
// A multiply into a zero pair otherwise occupies two extra registers.
template <typename... Rest>
TL_DEVICE vec_type<uint16_t, 128>
tl_hvx_byte_sum(const vec_type<uint8_t, 128> &src, uint8_t k,
                const Rest &...rest) {
  auto s = Q6_Wuh_vmpy_VubRub(tl_hvx_operand(src), k * 0x01010101u);
  s = tl_hvx_byte_terms(s, rest...);
  auto v = Q6_W_vshuff_VVR(Q6_V_hi_W(s), Q6_V_lo_W(s), -2);
  vec_type<uint16_t, 128> out;
  __builtin_memcpy(&out.v, &v, 256);
  return out;
}

// (x >> 1) + (x & 1) computes ceil(x / 2) even at UINT16_MAX.
template <int N>
TL_DEVICE vec_type<uint16_t, N> tl_hvx_ceil_half(vec_type<uint16_t, N> in) {
  static_assert(N % 64 == 0);
  vec_type<uint16_t, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < N / 64; ++i) {
    auto x = Q6_Vuh_vavg_VuhVuh_rnd(tl_hvx_operand(in, i), Q6_V_vzero());
    __builtin_memcpy(reinterpret_cast<char *>(&out.v) + i * 128, &x, 128);
  }
  return out;
}

// A proven aligned window fits in a single register. Rotate its first
// halfword to lane zero. The product lookup ignores the remaining lanes.
TL_DEVICE vec_type<half, 64> tl_hvx_aligned_half_window(const half *p) {
  int off = static_cast<int>(reinterpret_cast<uintptr_t>(p) & 127);
  auto block = reinterpret_cast<const HVX_Vector *>(
      reinterpret_cast<const char *>(p) - off);
  auto v = Q6_V_vror_VR(*block, off);
  vec_type<half, 64> out;
  __builtin_memcpy(&out.v, &v, sizeof(v));
  return out;
}

// A lookup in duplicated halfword entries repeats each product K
// times. Even and odd index bytes select the first and second vector.
template <int K, int N>
TL_DEVICE vec_type<half, N>
tl_hvx_repeat_product(const vec_type<half, 64> &product, int offset = 0) {
  static_assert((N == 64 || N == 128) && K >= 8 && N % K == 0 && N / K <= 16);
  auto x = Q6_V_vror_VR(tl_hvx_operand(product), offset * 2);
  auto lut = Q6_V_lo_W(Q6_W_vshuff_VVR(x, x, -2));
  struct Index {
    uint8_t order[128]{};
    constexpr Index() {
      for (int i = 0; i < 64; i++) {
        order[2 * i] = i / K;
        order[2 * i + 1] = ((64 + i) % N) / K;
      }
    }
  };
  alignas(128) static constexpr Index ctrl{};
  auto idx = *reinterpret_cast<const HVX_Vector *>(&ctrl);
  auto pair = Q6_Wh_vlut16_VbVhR_nomatch(idx, lut, 0);
  vec_type<half, N> out;
  __builtin_memcpy(&out.v, &pair, sizeof(out.v));
  return out;
}

// The low half of each pair holds the even words, the high half the
// odd words. Convert only where the layout becomes observable.
template <bool ToPairs, int N>
TL_DEVICE vec_type<float, N> tl_hvx_pair_order(vec_type<float, N> x) {
  static_assert(N % 64 == 0);
  vec_type<float, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < N / 64; ++i) {
    auto lo = tl_hvx_operand(x, 2 * i);
    auto hi = tl_hvx_operand(x, 2 * i + 1);
    auto v = ToPairs ? Q6_W_vdeal_VVR(hi, lo, -4) : Q6_W_vshuff_VVR(hi, lo, -4);
    __builtin_memcpy(reinterpret_cast<char *>(&out.v) + 256 * i, &v, 256);
  }
  return out;
}

TL_DEVICE vec_type<float, 32> tl_hvx_unpair(vec_type<float, 32> lo,
                                            vec_type<float, 32> hi, int side) {
  auto pair = Q6_W_vshuff_VVR(tl_hvx_operand(hi), tl_hvx_operand(lo), -4);
  auto v = side ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair);
  vec_type<float, 32> out;
  __builtin_memcpy(&out.v, &v, 128);
  return out;
}

#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
// Two finite half significands multiply exactly in a float. Account
// for the even/odd lane order of the widening multiply-accumulate.
// Pass acc by value to preserve the native vector load. With a reference
// the SDK can split its register copies into overlapping unaligned loads.
template <bool Paired = false, int N>
TL_DEVICE TL_HEXAGON_IEEE_ARITHMETIC vec_type<float, N>
tl_hvx_half_madd(vec_type<float, N> acc, const vec_type<half, N> &x,
                 const vec_type<half, N> &y) {
  static_assert(N % 64 == 0);
  vec_type<float, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < N / 64; ++i) {
    auto hi = tl_hvx_operand(acc, 2 * i + 1);
    auto lo = tl_hvx_operand(acc, 2 * i);
    auto s = Paired ? Q6_W_vcombine_VV(hi, lo) : Q6_W_vdeal_VVR(hi, lo, -4);
    s = Q6_Wsf_vmpyacc_WsfVhfVhf(s, tl_hvx_operand(x, i), tl_hvx_operand(y, i));
    auto ordered = Paired ? s : Q6_W_vshuff_VVR(Q6_V_hi_W(s), Q6_V_lo_W(s), -4);
    __builtin_memcpy(reinterpret_cast<char *>(&out.v) + i * 256, &ordered, 256);
  }
  return out;
}
#elif __HVX_ARCH__ == 79
// QFloat state belongs to the register that produced it. Clang 19
// shuffles a folded product before reading that state, so that even
// an exact zero can become nonzero. Convert first, then interleave.
template <bool Paired = false, int N>
TL_DEVICE vec_type<float, N> tl_hvx_half_product(const vec_type<half, N> &x,
                                                 const vec_type<half, N> &y) {
  static_assert(N % 64 == 0);
  vec_type<float, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < N / 64; i++) {
    auto p =
        tl_hvx_multiply_hf_to_sf(tl_hvx_operand(x, i), tl_hvx_operand(y, i));
    auto lo = Q6_V_lo_W(p);
    auto hi = Q6_V_hi_W(p);
    auto q = Paired ? p : Q6_W_vshuff_VVR(hi, lo, -4);
    __builtin_memcpy(reinterpret_cast<char *>(&out.v) + i * 256, &q, 256);
  }
  return out;
}
#endif
