#pragma once
// Widening arithmetic for a whole number of native vectors. Included
// after the vec_type definitions in common.h.
#if __HVX_ARCH__ == 79
#include <tl_templates/hexagon/hvx_convert.h>
#endif

template <typename T, int N>
TL_DEVICE HVX_Vector tl_hvx_operand(const vec_type<T, N> &src, int index = 0) {
  HVX_Vector v;
  __builtin_memcpy(&v, reinterpret_cast<const char *>(&src.v) + 128 * index,
                   128);
  return v;
}

#if __HVX_ARCH__ == 79
// QFloat state belongs to the register that produced it. Clang 19
// shuffles a folded product before reading that state, so that even
// an exact zero can become nonzero. Convert first, then interleave.
template <int N>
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
    auto q = Q6_W_vshuff_VVR(hi, lo, -4);
    __builtin_memcpy(reinterpret_cast<char *>(&out.v) + i * 256, &q, 256);
  }
  return out;
}
#endif
