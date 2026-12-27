#pragma once
// HVX math for tilelang-generated Hexagon kernels.
//
// The codegen prints the fp16/fp32 math builtins (LowerMath) as the
// tl_hvx_<fn> functions here, for scalars and for the codegen's vectors
// (vec_type, common.h), and a float vector division as tl_hvx_div. Each
// transcendental is one 32-lane fp32 register kernel (tl_hvx_<fn>_vsf) built
// from exp2, recip and rsqrt; standard fp16 computes in fp32 and rounds once.
// The row reductions of the reduce tile op are in hvx_reduce.h.
//
// Pulled in on demand by runtime/fastrpc.py when a kernel references `tl_hvx`.
#include <hexagon_types.h> // HVX_Vector / HVX_VectorPair + Q6_* intrinsics (needs -mhvx)
#include <stdint.h>
#include <tl_templates/hexagon/common.h> // vec_type, the codegen's vectors
#include <tl_templates/hexagon/hvx_lanes.h>
#include <tl_templates/hexagon/hvx_reduce.h>

#ifndef TL_DEVICE
#define TL_DEVICE static inline __attribute__((always_inline))
#endif

// HVX vector geometry: 1024-bit register = 32 fp32 lanes = 64 fp16 lanes.
#define TL_HVX_F32_LANES 32
#define TL_HVX_F16_LANES 64

// ---------------------------------------------------------------------------
// fp32 (IEEE "sf") arithmetic.  HVX accumulates in the internal "qf32" format;
// these thin wrappers keep callers in IEEE sf and hide the qf32 round-trip.
// ---------------------------------------------------------------------------
TL_DEVICE HVX_Vector tl_hvx_splat_f(float c) {
  int b;
  __builtin_memcpy(&b, &c, 4);
  return Q6_V_vsplat_R(b);
}
TL_DEVICE HVX_Vector tl_hvx_add_sf(HVX_Vector a, HVX_Vector b) {
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}
TL_DEVICE HVX_Vector tl_hvx_sub_sf(HVX_Vector a, HVX_Vector b) {
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}
TL_DEVICE HVX_Vector tl_hvx_mul_sf(HVX_Vector a, HVX_Vector b) {
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

// ---------------------------------------------------------------------------
// Accurate exp/exp2 over 32 fp32 lanes. Reduce the base-two exponent to
// k + f, k = round(x), f in [-0.5, 0.5], and evaluate 2^f in qf32.
template <bool Base2, bool Bounded = false>
TL_HEXAGON_IEEE_ARITHMETIC static inline HVX_Vector
tl_hvx_exp_impl(HVX_Vector input) {
  // On v73/v75, qf32 can lose an input ulp near the top of the fp32 range.
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
  constexpr bool IEEE = !Bounded;
#else
  constexpr bool IEEE = false;
#endif
  HVX_Vector x = input;
  if constexpr (!Base2) {
    HVX_Vector log2e = tl_hvx_splat_f(1.4426950408889634f);
    x = IEEE ? Q6_Vsf_vmpy_VsfVsf(x, log2e) : tl_hvx_mul_sf(x, log2e);
  }
  x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, tl_hvx_splat_f(-126.0f)),
                         tl_hvx_splat_f(Bounded ? 126.0f : 128.0f));
  HVX_Vector ki, f;
  if constexpr (Bounded) {
    HVX_Vector half_signed = Q6_V_vor_VV(
        Q6_V_vand_VV(x, Q6_V_vsplat_R((int)0x80000000)), tl_hvx_splat_f(0.5f));
    ki = Q6_Vw_equals_Vsf(tl_hvx_add_sf(x, half_signed));
    f = tl_hvx_sub_sf(x, Q6_Vsf_equals_Vw(ki));
  } else {
    // At this bias the fp32 ULP is one. The rounded exponent is in the
    // low mantissa bits; only those bits are used when scaling the result.
    // Take k from those bits as an integer and f from that same k. Without
    // IEEE arithmetic (v79) the compiler forms ki in qf32 and, subtracting
    // the bias again in qf32, leaves k and f to separate qf32 values that
    // can be spilled; the kernels build with --disable-handle-qfp, so a
    // spilled qf32 register reloads changed and f lost one against k.
    HVX_Vector bias = tl_hvx_splat_f(0x1.8p23f);
    ki = Q6_Vsf_vadd_VsfVsf(x, bias);
    HVX_Vector k = Q6_Vw_vsub_VwVw(ki, bias); // the bias spans one binade
    f = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_equals_Vw(k));
  }
  // 2^f via Horner in qf32:  ((((C5 f + C4) f + C3) f + C2) f + C1) f + C0
  HVX_Vector fq = Q6_Vqf32_vadd_VsfVsf(f, Q6_V_vzero()); // f as qf32
  HVX_Vector acc =
      Q6_Vqf32_vadd_VsfVsf(tl_hvx_splat_f(0.0013333558f), Q6_V_vzero());
  acc = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(acc, fq),
                               tl_hvx_splat_f(0.0096181291f));
  acc = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(acc, fq),
                               tl_hvx_splat_f(0.0555041087f));
  acc = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(acc, fq),
                               tl_hvx_splat_f(0.2402265069f));
  acc = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(acc, fq),
                               tl_hvx_splat_f(0.6931471806f));
  HVX_Vector product = Q6_Vqf32_vmpy_Vqf32Vqf32(acc, fq);
  if constexpr (Bounded) {
    HVX_Vector p = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(product, tl_hvx_splat_f(1.0f)));
    // Reciprocal-based sigmoid/tanh need a finite exponent, including at
    // their saturated ends.
    HVX_Vector e = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ki, Q6_V_vsplat_R(127)), 23);
    return tl_hvx_mul_sf(p, e);
  }
  // Add the constant in fp32 so an integral exponent has exactly 2^f = 1.
  HVX_Vector p =
      Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vqf32(product), tl_hvx_splat_f(1.0f));

  // Add k directly to the biased exponent. For k == 128 and f < 0 the
  // scaled polynomial still fits in fp32, although 2^k would overflow.
  // For exp the first overflowing fp32 input times log2(e) rounds to 128.
  HVX_Vector r = Q6_Vw_vadd_VwVw(p, Q6_Vw_vasl_VwR(ki, 23));
  // min/max with a NaN can select the clamp bound. Keep NaNs distinct from
  // numerical overflow, including when the input was a signaling NaN.
  HVX_Vector magnitude = Q6_Vw_vasl_VwR(input, 1);
  return Q6_V_vmux_QVV(
      Q6_Q_vcmp_gt_VuwVuw(magnitude, Q6_V_vsplat_R(0xff000000)),
      Q6_V_vsplat_R(0x7fc00000), r);
}

// ---------------------------------------------------------------------------
// fp16 <-> fp32 lane conversions.
//   widen : 64 fp16 -> a pair of 32-lane fp32 vectors (lo = even lanes)
//   narrow: the even/odd pair -> 64 fp16 in the original lane order
// ---------------------------------------------------------------------------
TL_DEVICE void tl_hvx_widen_hf(HVX_Vector h, HVX_Vector *lo, HVX_Vector *hi) {
  HVX_VectorPair w = tl_hvx_convert_hf_to_sf(h);
  *lo = Q6_V_lo_W(w);
  *hi = Q6_V_hi_W(w);
}
TL_DEVICE HVX_Vector tl_hvx_narrow_hf(HVX_Vector lo, HVX_Vector hi) {
  // vcvt.hf.sf / vcvt.sf.hf interleave even/odd lanes; pairing (lo, hi) here is
  // the exact inverse of the Q6_Wsf_vcvt_Vhf split above (device-verified — the
  // swapped order produces adjacent-lane transposition).
  return tl_hvx_convert_sf_to_hf(lo, hi);
}

// ---------------------------------------------------------------------------
// recip / rsqrt over 32 fp32 lanes.  HVX has no hardware seed, so we start from
// the classic bit-pattern approximation and refine with Newton-Raphson (3 steps
// → ~fp32 accuracy, far more than fp16 output needs).
// ---------------------------------------------------------------------------
TL_DEVICE HVX_Vector tl_hvx_recip_vsf(HVX_Vector x) {
  HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF127EA), x); // seed ≈ 1/x
  HVX_Vector two = tl_hvx_splat_f(2.0f);
  for (int it = 0; it < 3; ++it) // y = y·(2 − x·y)
    y = tl_hvx_mul_sf(y, tl_hvx_sub_sf(two, tl_hvx_mul_sf(x, y)));
  return y;
}
TL_DEVICE HVX_Vector tl_hvx_rsqrt_vsf(HVX_Vector x) {
  HVX_Vector xhalf = tl_hvx_mul_sf(x, tl_hvx_splat_f(0.5f));
  HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5F3759DF),
                                 Q6_Vw_vasr_VwR(x, 1)); // fast inv-sqrt seed
  HVX_Vector c15 = tl_hvx_splat_f(1.5f);
  for (int it = 0; it < 3; ++it) // y = y·(1.5 − x/2·y²)
    y = tl_hvx_mul_sf(
        y, tl_hvx_sub_sf(c15, tl_hvx_mul_sf(xhalf, tl_hvx_mul_sf(y, y))));
  return y;
}

// ---------------------------------------------------------------------------
// Math functions of the codegen's scalars and vectors (LowerMath prints
// tl.hexagon_<fn> as tl_hvx_<fn>). Each has one 32-lane fp32 register kernel,
// tl_hvx_<fn>_vsf, built from the polynomials above; fp16 computes in fp32 and
// rounds once, and a scalar runs the same kernel on a splat, so a result does
// not depend on whether its loop vectorized.
// ---------------------------------------------------------------------------
TL_DEVICE HVX_Vector tl_hvx_bits(int b) { return Q6_V_vsplat_R(b); }

// x where q, else y.
TL_DEVICE HVX_Vector tl_hvx_select(HVX_VectorPred q, HVX_Vector x,
                                   HVX_Vector y) {
  return Q6_V_vmux_QVV(q, x, y);
}

TL_DEVICE HVX_Vector tl_hvx_exp2_vsf(HVX_Vector x) {
  return tl_hvx_exp_impl<true>(x);
}
TL_DEVICE HVX_Vector tl_hvx_exp_vsf(HVX_Vector x) {
  return tl_hvx_exp_impl<false>(x);
}
TL_DEVICE HVX_Vector tl_hvx_exp_bounded_vsf(HVX_Vector x) {
  return tl_hvx_exp_impl<false, true>(x);
}

// For m in [sqrt(1/2), sqrt(2)), subtract the mantissas exactly before
// scaling on older HVX. Its sf->qf subtraction loses an input ulp near 1,
// which becomes a large relative error in log(m).
TL_DEVICE HVX_Vector tl_hvx_log_m_minus_one(HVX_Vector m) {
#if __HVX_ARCH__ < 79
  HVX_Vector one = tl_hvx_bits(0x3f800000);
  HVX_Vector delta = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(m, one));
  HVX_Vector scale =
      tl_hvx_select(Q6_Q_vcmp_gt_VwVw(one, m), tl_hvx_splat_f(0x1p-24f),
                    tl_hvx_splat_f(0x1p-23f));
  return tl_hvx_mul_sf(delta, scale);
#else
  return tl_hvx_sub_sf(m, tl_hvx_splat_f(1.0f));
#endif
}

// x = m·2^e with m in [sqrt(1/2), sqrt(2)); ln m = 2·atanh(s) with
// s = (m - 1)/(m + 1), |s| <= 0.172, so five series terms are below 1e-9.
TL_DEVICE HVX_Vector tl_hvx_log2_vsf(HVX_Vector x) {
  // Scale subnormals into the normal range first.
  HVX_VectorPred subnormal = Q6_Q_vcmp_gt_VwVw(tl_hvx_bits(0x00800000), x);
  HVX_Vector scaled = tl_hvx_mul_sf(x, tl_hvx_splat_f(8388608.0f)); // 2^23
  HVX_Vector v = tl_hvx_select(subnormal, scaled, x);
  HVX_Vector e = Q6_Vw_vsub_VwVw(
      Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v, 23), tl_hvx_bits(0xff)),
      tl_hvx_select(subnormal, tl_hvx_bits(127 + 23), tl_hvx_bits(127)));
  HVX_Vector m = Q6_V_vor_VV(Q6_V_vand_VV(v, tl_hvx_bits(0x007fffff)),
                             tl_hvx_bits(0x3f800000));
  HVX_VectorPred big = Q6_Q_vcmp_gt_VwVw(m, tl_hvx_bits(0x3fb504f3)); // sqrt 2
  m = tl_hvx_select(big, Q6_Vw_vsub_VwVw(m, tl_hvx_bits(0x00800000)), m);
  e = tl_hvx_select(big, Q6_Vw_vadd_VwVw(e, tl_hvx_bits(1)), e);
  HVX_Vector one = tl_hvx_splat_f(1.0f);
  HVX_Vector s = tl_hvx_mul_sf(tl_hvx_log_m_minus_one(m),
                               tl_hvx_recip_vsf(tl_hvx_add_sf(m, one)));
  HVX_Vector s2 = tl_hvx_mul_sf(s, s);
  HVX_Vector p = tl_hvx_splat_f(1.0f / 9.0f);
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, s2), tl_hvx_splat_f(1.0f / 7.0f));
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, s2), tl_hvx_splat_f(1.0f / 5.0f));
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, s2), tl_hvx_splat_f(1.0f / 3.0f));
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, s2), one);
  // log2 x = e + 2·s·p·log2(e)
  HVX_Vector r = tl_hvx_add_sf(
      Q6_Vsf_equals_Vw(e),
      tl_hvx_mul_sf(tl_hvx_mul_sf(s, p), tl_hvx_splat_f(2.8853900817779268f)));
  // 0 -> -inf; negative or NaN -> NaN; +inf -> +inf.
  HVX_Vector magnitude = Q6_V_vand_VV(x, tl_hvx_bits(0x7fffffff));
  r = tl_hvx_select(Q6_Q_vcmp_gt_VwVw(magnitude, tl_hvx_bits(0x7f7fffff)), x,
                    r);
  r = tl_hvx_select(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x), tl_hvx_bits(0x7fc00000),
                    r);
  return tl_hvx_select(Q6_Q_vcmp_eq_VwVw(magnitude, Q6_V_vzero()),
                       tl_hvx_bits((int)0xff800000), r);
}

TL_DEVICE HVX_Vector tl_hvx_log_vsf(HVX_Vector x) {
  HVX_Vector r = tl_hvx_log2_vsf(x);
#if __HVX_ARCH__ < 79
  HVX_Vector magnitude = Q6_V_vand_VV(r, tl_hvx_bits(0x7fffffff));
  HVX_VectorPred nonfinite =
      Q6_Q_vcmp_gt_VwVw(magnitude, tl_hvx_bits(0x7f7fffff));
  // Older qfloat arithmetic treats Inf/NaN bit patterns as finite numbers.
  // Keep log2's classification and only scale finite lanes by ln(2).
  HVX_Vector finite = tl_hvx_select(nonfinite, Q6_V_vzero(), r);
  return tl_hvx_select(
      nonfinite, r, tl_hvx_mul_sf(finite, tl_hvx_splat_f(0.6931471805599453f)));
#else
  return tl_hvx_mul_sf(r, tl_hvx_splat_f(0.6931471805599453f));
#endif
}

// The Newton-Raphson seed overflows for subnormals, so those are scaled by
// 2^24 first, and the result by 2^12 (rsqrt) or 2^-12 (sqrt).
TL_DEVICE HVX_VectorPred tl_hvx_is_subnormal(HVX_Vector x) {
  HVX_Vector magnitude = Q6_V_vand_VV(x, tl_hvx_bits(0x7fffffff));
  return Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(tl_hvx_bits(0x00800000), magnitude),
                     Q6_Q_vcmp_gt_VwVw(magnitude, Q6_V_vzero()));
}

TL_DEVICE HVX_Vector tl_hvx_rsqrt_scaled_vsf(HVX_Vector x) {
  HVX_VectorPred subnormal = tl_hvx_is_subnormal(x);
  HVX_Vector v = tl_hvx_select(
      subnormal, tl_hvx_mul_sf(x, tl_hvx_splat_f(16777216.0f)), x); // 2^24
  HVX_Vector r = tl_hvx_rsqrt_vsf(v);
  return tl_hvx_select(subnormal, tl_hvx_mul_sf(r, tl_hvx_splat_f(4096.0f)),
                       r); // 2^12
}

// rsqrt with IEEE special values: 0 -> inf, +inf -> 0, negative -> NaN.
TL_DEVICE HVX_Vector tl_hvx_rsqrt_ieee_vsf(HVX_Vector x) {
  HVX_Vector r = tl_hvx_rsqrt_scaled_vsf(x);
  HVX_Vector magnitude = Q6_V_vand_VV(x, tl_hvx_bits(0x7fffffff));
  r = tl_hvx_select(Q6_Q_vcmp_eq_VwVw(x, tl_hvx_bits(0x7f800000)), Q6_V_vzero(),
                    r);
  r = tl_hvx_select(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x), tl_hvx_bits(0x7fc00000),
                    r);
  return tl_hvx_select(
      Q6_Q_vcmp_eq_VwVw(magnitude, Q6_V_vzero()),
      Q6_V_vor_VV(tl_hvx_bits(0x7f800000),
                  Q6_V_vand_VV(x, tl_hvx_bits((int)0x80000000))),
      r);
}

// sqrt(x) = x·rsqrt(x); +-0 and +inf map to themselves, negative to NaN.
TL_DEVICE HVX_Vector tl_hvx_sqrt_vsf(HVX_Vector x) {
  HVX_Vector r = tl_hvx_mul_sf(x, tl_hvx_rsqrt_scaled_vsf(x));
  HVX_Vector magnitude = Q6_V_vand_VV(x, tl_hvx_bits(0x7fffffff));
  r = tl_hvx_select(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x), tl_hvx_bits(0x7fc00000),
                    r);
  HVX_VectorPred same = Q6_Q_vcmp_eq_VwVw(magnitude, Q6_V_vzero());
  same = Q6_Q_or_QQ(same, Q6_Q_vcmp_eq_VwVw(x, tl_hvx_bits(0x7f800000)));
  return tl_hvx_select(same, x, r);
}

// sigmoid(x) = 1/(1 + e^-x); exp2's clamp keeps it finite at both ends.
TL_DEVICE HVX_Vector tl_hvx_sigmoid_vsf(HVX_Vector x) {
  HVX_Vector e =
      tl_hvx_exp_bounded_vsf(Q6_V_vxor_VV(x, tl_hvx_bits((int)0x80000000)));
  return tl_hvx_recip_vsf(tl_hvx_add_sf(tl_hvx_splat_f(1.0f), e));
}

// tanh(x) = 1 - 2/(e^2x + 1), which saturates to +-1. Below |x| = 1/4 that
// form loses digits to cancellation, so an odd Taylor polynomial takes over.
TL_DEVICE HVX_Vector tl_hvx_tanh_vsf(HVX_Vector x) {
  HVX_Vector one = tl_hvx_splat_f(1.0f);
  HVX_Vector e = tl_hvx_exp_bounded_vsf(tl_hvx_add_sf(x, x));
  HVX_Vector q = tl_hvx_recip_vsf(tl_hvx_add_sf(e, one));
  HVX_Vector large = tl_hvx_sub_sf(one, tl_hvx_add_sf(q, q));
  HVX_Vector x2 = tl_hvx_mul_sf(x, x);
  HVX_Vector p = tl_hvx_splat_f(-17.0f / 315.0f);
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, x2), tl_hvx_splat_f(2.0f / 15.0f));
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, x2), tl_hvx_splat_f(-1.0f / 3.0f));
  HVX_Vector small = tl_hvx_add_sf(x, tl_hvx_mul_sf(tl_hvx_mul_sf(p, x2), x));
  HVX_Vector magnitude = Q6_V_vand_VV(x, tl_hvx_bits(0x7fffffff));
  return tl_hvx_select(Q6_Q_vcmp_gt_VwVw(tl_hvx_bits(0x3e800000), magnitude),
                       small, large);
}

// erf by Abramowitz-Stegun 7.1.26 (absolute error below 1.5e-7):
// erf(x) = sign(x)·(1 - t·(a1 + t·(a2 + ...))·e^(-x^2)), t = 1/(1 + p|x|).
// Below |x| = 1/2 its relative error grows, and the Taylor series
// (2/sqrt(pi))·x·(1 - x^2/3 + x^4/10 - x^6/42 + x^8/216 - x^10/1320) takes
// over.
TL_DEVICE HVX_Vector tl_hvx_erf_vsf(HVX_Vector x) {
  HVX_Vector sign = Q6_V_vand_VV(x, tl_hvx_bits((int)0x80000000));
  HVX_Vector a = Q6_V_vand_VV(x, tl_hvx_bits(0x7fffffff));
  HVX_Vector one = tl_hvx_splat_f(1.0f);
  HVX_Vector t = tl_hvx_recip_vsf(
      tl_hvx_add_sf(one, tl_hvx_mul_sf(a, tl_hvx_splat_f(0.3275911f))));
  HVX_Vector p = tl_hvx_splat_f(1.061405429f);
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, t), tl_hvx_splat_f(-1.453152027f));
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, t), tl_hvx_splat_f(1.421413741f));
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, t), tl_hvx_splat_f(-0.284496736f));
  p = tl_hvx_add_sf(tl_hvx_mul_sf(p, t), tl_hvx_splat_f(0.254829592f));
  p = tl_hvx_mul_sf(p, t);
  HVX_Vector g = tl_hvx_exp_bounded_vsf(
      Q6_V_vxor_VV(tl_hvx_mul_sf(a, a), tl_hvx_bits((int)0x80000000)));
  HVX_Vector y = Q6_V_vor_VV(tl_hvx_sub_sf(one, tl_hvx_mul_sf(p, g)), sign);
  HVX_Vector x2 = tl_hvx_mul_sf(x, x);
  HVX_Vector s = tl_hvx_splat_f(-1.0f / 1320.0f);
  s = tl_hvx_add_sf(tl_hvx_mul_sf(s, x2), tl_hvx_splat_f(1.0f / 216.0f));
  s = tl_hvx_add_sf(tl_hvx_mul_sf(s, x2), tl_hvx_splat_f(-1.0f / 42.0f));
  s = tl_hvx_add_sf(tl_hvx_mul_sf(s, x2), tl_hvx_splat_f(1.0f / 10.0f));
  s = tl_hvx_add_sf(tl_hvx_mul_sf(s, x2), tl_hvx_splat_f(-1.0f / 3.0f));
  s = tl_hvx_add_sf(tl_hvx_mul_sf(s, x2), one);
  HVX_Vector small =
      tl_hvx_mul_sf(tl_hvx_mul_sf(s, x), tl_hvx_splat_f(1.1283791670955126f));
  return tl_hvx_select(Q6_Q_vcmp_gt_VwVw(tl_hvx_bits(0x3f000000), a), small, y);
}

// ---------------------------------------------------------------------------
// Fast variants (tl.enable_fast_math): fp16-grade accuracy, about 1e-4
// relative (1e-4 absolute for tanh, sigmoid and erf), for finite inputs in the
// functions' domains. Chains stay in qf32 between operations instead of
// rounding to IEEE after each; Newton-Raphson takes two steps; polynomials
// have lower degrees; special values and subnormals get no fixups. v79 has no
// qf32 negation, nor c − qf32 for an IEEE c, so the steps keep their signs
// with the forms it has: qf32 − c, qf32 + c, and products by a scalar.
// ---------------------------------------------------------------------------
TL_DEVICE HVX_Vector tl_hvx_qf(HVX_Vector sf) {
  return Q6_Vqf32_vadd_VsfVsf(sf, Q6_V_vzero());
}
TL_DEVICE int tl_hvx_float_bits(float c) {
  int b;
  __builtin_memcpy(&b, &c, 4);
  return b;
}

// The vector/scalar form was added in v79; older targets splat the scalar.
TL_DEVICE HVX_Vector tl_hvx_mul_scalar_qf32(HVX_Vector x, int scalar_bits) {
#if __HVX_ARCH__ >= 79
  return Q6_Vqf32_vmpy_VsfRsf(x, scalar_bits);
#else
  return Q6_Vqf32_vmpy_VsfVsf(x, Q6_V_vsplat_R(scalar_bits));
#endif
}

// 1/x: y = y·(2 + (−x)·y) twice from the bit-pattern seed, about 1e-5.
TL_DEVICE HVX_Vector tl_hvx_recip_fast_vsf(HVX_Vector x) {
  HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF127EA), x);
  HVX_Vector neg_x = Q6_V_vxor_VV(x, tl_hvx_bits((int)0x80000000));
  HVX_Vector two = tl_hvx_splat_f(2.0f);
  HVX_Vector yq = Q6_Vqf32_vmpy_Vqf32Vqf32(
      tl_hvx_qf(y),
      Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(neg_x, y), two));
  yq = Q6_Vqf32_vmpy_Vqf32Vqf32(
      yq, Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(tl_hvx_qf(neg_x), yq),
                                 two));
  return Q6_Vsf_equals_Vqf32(yq);
}

// 1/sqrt(x): w = w·(x/2·w² − 1.5) twice from the bit-pattern seed, about 5e-6.
// Each step is the Newton step y·(1.5 − x/2·y²) negated, so two of them keep
// the sign.
TL_DEVICE HVX_Vector tl_hvx_rsqrt_fast_vsf(HVX_Vector x) {
  HVX_Vector y =
      Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5F3759DF), Q6_Vw_vasr_VwR(x, 1));
  HVX_Vector half_x = tl_hvx_mul_scalar_qf32(x, tl_hvx_float_bits(0.5f));
  HVX_Vector c15 = tl_hvx_splat_f(1.5f);
  HVX_Vector wq = tl_hvx_qf(y);
#pragma clang loop unroll(full)
  for (int it = 0; it < 2; ++it) {
    HVX_Vector t =
        Q6_Vqf32_vmpy_Vqf32Vqf32(half_x, Q6_Vqf32_vmpy_Vqf32Vqf32(wq, wq));
    wq = Q6_Vqf32_vmpy_Vqf32Vqf32(wq, Q6_Vqf32_vsub_Vqf32Vsf(t, c15));
  }
  return Q6_Vsf_equals_Vqf32(wq);
}

// x·rsqrt(x); 0 stays 0, since the seed of 0 is finite.
TL_DEVICE HVX_Vector tl_hvx_sqrt_fast_vsf(HVX_Vector x) {
  return tl_hvx_mul_sf(x, tl_hvx_rsqrt_fast_vsf(x));
}

// 2^x = 2^k·2^f for x in [-126, 126]: k = round(x) from the truncation of
// x + 128.5, f = x − k in [-0.5, 0.5], 2^f by a degree-3 minimax polynomial
// (7.5e-5 relative), and k added to the exponent field.
TL_DEVICE HVX_Vector tl_hvx_exp2_fast_vsf(HVX_Vector x) {
  x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, tl_hvx_splat_f(-126.0f)),
                         tl_hvx_splat_f(126.0f));
  HVX_Vector biased =
      Q6_Vw_equals_Vsf(tl_hvx_add_sf(x, tl_hvx_splat_f(128.5f)));
  HVX_Vector k = Q6_Vw_vsub_VwVw(biased, Q6_V_vsplat_R(128));
  HVX_Vector fq = Q6_Vqf32_vsub_VsfVsf(x, Q6_Vsf_equals_Vw(k));
  HVX_Vector f = Q6_Vsf_equals_Vqf32(fq);
  HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(
      tl_hvx_mul_scalar_qf32(f, tl_hvx_float_bits(0.0551716045f)),
      tl_hvx_splat_f(0.2426111173f));
  p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq),
                             tl_hvx_splat_f(0.6932609974f));
  p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq),
                             tl_hvx_splat_f(0.9999280741f));
  return Q6_Vw_vadd_VwVw(Q6_Vsf_equals_Vqf32(p), Q6_Vw_vasl_VwR(k, 23));
}

TL_DEVICE HVX_Vector tl_hvx_exp_fast_vsf(HVX_Vector x) {
  return tl_hvx_exp2_fast_vsf(Q6_Vsf_equals_Vqf32(
      tl_hvx_mul_scalar_qf32(x, tl_hvx_float_bits(1.4426950408889634f))));
}

// log2 of a positive normal x = m·2^e, m in [sqrt(1/2), sqrt(2)): three terms
// of 2·atanh(s)/ln 2, s = (m − 1)/(m + 1), |s| <= 0.172, about 2e-6.
TL_DEVICE HVX_Vector tl_hvx_log2_fast_vsf(HVX_Vector x) {
  HVX_Vector e =
      Q6_Vw_vsub_VwVw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x, 23), tl_hvx_bits(0xff)),
                      tl_hvx_bits(127));
  HVX_Vector m = Q6_V_vor_VV(Q6_V_vand_VV(x, tl_hvx_bits(0x007fffff)),
                             tl_hvx_bits(0x3f800000));
  HVX_VectorPred big = Q6_Q_vcmp_gt_VwVw(m, tl_hvx_bits(0x3fb504f3)); // sqrt 2
  m = tl_hvx_select(big, Q6_Vw_vsub_VwVw(m, tl_hvx_bits(0x00800000)), m);
  e = tl_hvx_select(big, Q6_Vw_vadd_VwVw(e, tl_hvx_bits(1)), e);
  HVX_Vector one = tl_hvx_splat_f(1.0f);
  // Normalize before multiplying: on v79 too, the raw qfloat subtraction
  // exceeds the fast-log error bound near one (covered by the simulator).
  HVX_Vector sq = Q6_Vqf32_vmpy_Vqf32Vqf32(
      tl_hvx_qf(tl_hvx_log_m_minus_one(m)),
      tl_hvx_qf(tl_hvx_recip_fast_vsf(tl_hvx_add_sf(m, one))));
  HVX_Vector s2 = Q6_Vqf32_vmpy_Vqf32Vqf32(sq, sq);
  HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(
      tl_hvx_mul_scalar_qf32(Q6_Vsf_equals_Vqf32(s2), tl_hvx_float_bits(0.2f)),
      tl_hvx_splat_f(1.0f / 3.0f));
  p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, s2), one);
  HVX_Vector r = tl_hvx_mul_scalar_qf32(
      Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(sq, p)),
      tl_hvx_float_bits(2.8853900817779268f));
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(r, Q6_Vsf_equals_Vw(e)));
}

TL_DEVICE HVX_Vector tl_hvx_log_fast_vsf(HVX_Vector x) {
  return Q6_Vsf_equals_Vqf32(tl_hvx_mul_scalar_qf32(
      tl_hvx_log2_fast_vsf(x), tl_hvx_float_bits(0.6931471805599453f)));
}

TL_DEVICE HVX_Vector tl_hvx_sigmoid_fast_vsf(HVX_Vector x) {
  HVX_Vector e =
      tl_hvx_exp_fast_vsf(Q6_V_vxor_VV(x, tl_hvx_bits((int)0x80000000)));
  return tl_hvx_recip_fast_vsf(tl_hvx_add_sf(tl_hvx_splat_f(1.0f), e));
}

// 1 − 2/(e^2x + 1), with no small-|x| branch: its absolute error stays small.
TL_DEVICE HVX_Vector tl_hvx_tanh_fast_vsf(HVX_Vector x) {
  HVX_Vector one = tl_hvx_splat_f(1.0f);
  HVX_Vector e = tl_hvx_exp_fast_vsf(tl_hvx_add_sf(x, x));
  HVX_Vector q = tl_hvx_recip_fast_vsf(tl_hvx_add_sf(e, one));
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
      tl_hvx_mul_scalar_qf32(q, tl_hvx_float_bits(-2.0f)), one));
}

// Abramowitz-Stegun 7.1.26 alone (absolute error below 1.5e-7 in exact
// arithmetic), with the fast exp and reciprocal.
TL_DEVICE HVX_Vector tl_hvx_erf_fast_vsf(HVX_Vector x) {
  HVX_Vector sign = Q6_V_vand_VV(x, tl_hvx_bits((int)0x80000000));
  HVX_Vector a = Q6_V_vand_VV(x, tl_hvx_bits(0x7fffffff));
  HVX_Vector one = tl_hvx_splat_f(1.0f);
  HVX_Vector t =
      tl_hvx_recip_fast_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
          tl_hvx_mul_scalar_qf32(a, tl_hvx_float_bits(0.3275911f)), one)));
  HVX_Vector tq = tl_hvx_qf(t);
  HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(
      tl_hvx_mul_scalar_qf32(t, tl_hvx_float_bits(1.061405429f)),
      tl_hvx_splat_f(-1.453152027f));
  p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, tq),
                             tl_hvx_splat_f(1.421413741f));
  p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, tq),
                             tl_hvx_splat_f(-0.284496736f));
  p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, tq),
                             tl_hvx_splat_f(0.254829592f));
  p = Q6_Vqf32_vmpy_Vqf32Vqf32(p, tq);
  HVX_Vector neg_a = Q6_V_vxor_VV(a, tl_hvx_bits((int)0x80000000));
  HVX_Vector neg_g = Q6_V_vxor_VV(
      tl_hvx_exp_fast_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, neg_a))),
      tl_hvx_bits((int)0x80000000));
  HVX_Vector y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
      Q6_Vqf32_vmpy_Vqf32Vqf32(p, tl_hvx_qf(neg_g)), one));
  return Q6_V_vor_VV(y, sign);
}

// ---------------------------------------------------------------------------
// Fast variants on 64 fp16 lanes: exp, exp2 and sigmoid, which the
// fp16 fast functions take (the others compute in fp32). About 1.5 fp16 ulps
// relative for exp and exp2 and 2 ulps absolute for sigmoid, at a third to a
// half of the cycles of two fp32 registers.
// ---------------------------------------------------------------------------
TL_DEVICE HVX_Vector tl_hvx_splat_hf(float c) {
  __fp16 h = static_cast<__fp16>(c);
  short bits;
  __builtin_memcpy(&bits, &h, 2);
  return Q6_Vh_vsplat_R(bits);
}

#if __HVX_ARCH__ == 73
// 64 independent exp2s. In an fp16 encoding, adding 1024 multiplies a
// normal value by two. Thus for x = k + r and t = r mod 1 the code is
//   1024 * (15 + k + r + d(t)),  d(t) = 2^t - 1 - t.
// Truncation gives an exact half residual of either sign. For r < 0 the
// negative Q15 residual supplies the borrow into the exponent, and its low
// 15 bits index the same periodic correction as for r >= 0.
TL_HEXAGON_IEEE_ARITHMETIC static inline HVX_Vector
tl_hvx_exp2_fast_vhf(HVX_Vector x) {
  x = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(x, tl_hvx_splat_hf(-25.0f)),
                         tl_hvx_splat_hf(16.0f));
  HVX_Vector k = Q6_Vh_equals_Vhf(x);
  HVX_Vector r = Q6_Vhf_vsub_VhfVhf(x, Q6_Vhf_equals_Vh(k));
  HVX_Vector q =
      Q6_Vh_equals_Vhf(Q6_Vhf_vmpy_VhfVhf(r, tl_hvx_splat_hf(32768.0f)));

  // Q15 samples at t = j/32 in the even slots of vlut16. Include rounding
  // to Q10 (15.5) and subtract the mean interpolation error from curvature:
  // round(32768 * (d(t) - 2^t * ln(2)^2 / (12 * 32^2)) + 15.5).
  alignas(128) static constexpr int16_t table[64] = {
      14,    0, -292,  0, -583,  0, -858,  0, -1116, 0, -1358, 0, -1582, 0,
      -1789, 0, -1978, 0, -2149, 0, -2301, 0, -2434, 0, -2547, 0, -2641, 0,
      -2714, 0, -2766, 0, -2797, 0, -2807, 0, -2794, 0, -2758, 0, -2699, 0,
      -2617, 0, -2510, 0, -2378, 0, -2222, 0, -2039, 0, -1830, 0, -1594, 0,
      -1330, 0, -1038, 0, -717,  0, -367,  0};
  HVX_Vector bin = Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(q, Q6_Vh_vsplat_R(32767)), 10);
  HVX_Vector indices =
      Q6_Vh_vadd_VhVh(Q6_Vb_vshuffe_VbVb(bin, bin), Q6_Vh_vsplat_R(256));
  // Look up j and j+1 together. The last endpoint wraps to the first.
  indices = Q6_V_vand_VV(indices, Q6_Vh_vsplat_R(0x1f1f));
  HVX_Vector lut = *reinterpret_cast<const HVX_Vector *>(table);
  HVX_VectorPair pair = Q6_Wh_vlut16_VbVhR(indices, lut, 0);
  pair = Q6_Wh_vlut16or_WhVbVhR(pair, indices, lut, 1);
  HVX_Vector f =
      Q6_Vh_vmpyi_VhRb(Q6_V_vand_VV(q, Q6_Vh_vsplat_R(1023)), 0x20202020);
  HVX_Vector diff = Q6_Vh_vsub_VhVh(Q6_V_hi_W(pair), Q6_V_lo_W(pair));
  HVX_Vector corr =
      Q6_Vh_vadd_VhVh(Q6_V_lo_W(pair), Q6_Vh_vmpy_VhVh_s1_rnd_sat(f, diff));
  HVX_Vector m = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(q, corr), 5);
  HVX_Vector code = Q6_Vh_vadd_VhVh(
      m, Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(k, Q6_Vh_vsplat_R(15)), 10));
  // Form tiny results ten exponents higher, then round to subnormals.
  // The clamped endpoints -25 and 16 encode +0 and +infinity.
  HVX_Vector tail =
      Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vadd_VhVh(code, Q6_Vh_vsplat_R(10 << 10)),
                         tl_hvx_splat_hf(1.0f / 1024));
  return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(1024), code), tail,
                       code);
}
#elif __HVX_ARCH__ >= 79
// 2^x for x clamped to [-14, 15], and 0 below -14 (softmax masks with -inf):
// k = round(x) from the truncation of x + 16.5, f = x - k in [-0.5, 0.5], 2^f
// a degree-3 polynomial, and k added to the exponent field.
TL_DEVICE HVX_Vector tl_hvx_exp2_fast_vhf(HVX_Vector x) {
  HVX_VectorPred under = Q6_Q_vcmp_gt_VhfVhf(tl_hvx_splat_hf(-14.0f), x);
  x = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(x, tl_hvx_splat_hf(-14.0f)),
                         tl_hvx_splat_hf(15.0f));
  HVX_Vector k =
      Q6_Vh_vsub_VhVh(Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(
                          Q6_Vqf16_vadd_VhfVhf(x, tl_hvx_splat_hf(16.5f)))),
                      Q6_Vh_vsplat_R(16));
  HVX_Vector f =
      Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x, Q6_Vhf_equals_Vh(k)));
  HVX_Vector p = Q6_Vqf16_vadd_Vqf16Vhf(
      Q6_Vqf16_vmpy_VhfVhf(f, tl_hvx_splat_hf(0.0551716045f)),
      tl_hvx_splat_hf(0.2426111173f));
  p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, f),
                             tl_hvx_splat_hf(0.6932609974f));
  p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, f),
                             tl_hvx_splat_hf(0.9999280741f));
  return Q6_V_vmux_QVV(
      under, Q6_V_vzero(),
      Q6_Vh_vadd_VhVh(Q6_Vhf_equals_Vqf16(p), Q6_Vh_vasl_VhR(k, 10)));
}

// e^x for x clamped to [-9.7, 11], and 0 below -9.7: k = round(x / ln 2),
// and r = x - k ln 2 in two parts, 0.6875 (k times it is exact) and the rest,
// so that rounding x / ln 2 to fp16 costs nothing; e^r for |r| <= 0.35 a
// degree-4 polynomial.
TL_DEVICE HVX_Vector tl_hvx_exp_fast_vhf(HVX_Vector x) {
  HVX_VectorPred under = Q6_Q_vcmp_gt_VhfVhf(tl_hvx_splat_hf(-9.7f), x);
  x = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(x, tl_hvx_splat_hf(-9.7f)),
                         tl_hvx_splat_hf(11.0f));
  HVX_Vector t = Q6_Vhf_equals_Vqf16(
      Q6_Vqf16_vmpy_VhfVhf(x, tl_hvx_splat_hf(1.4426950408889634f)));
  HVX_Vector k =
      Q6_Vh_vsub_VhVh(Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(
                          Q6_Vqf16_vadd_VhfVhf(t, tl_hvx_splat_hf(16.5f)))),
                      Q6_Vh_vsplat_R(16));
  HVX_Vector kf = Q6_Vhf_equals_Vh(k);
  HVX_Vector r = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(
      x,
      Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(kf, tl_hvx_splat_hf(0.6875f)))));
  r = Q6_Vhf_equals_Vqf16(
      Q6_Vqf16_vsub_VhfVhf(r, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
                                  kf, tl_hvx_splat_hf(0.0056471805599453f)))));
  HVX_Vector one = tl_hvx_splat_hf(1.0f);
  HVX_Vector p = Q6_Vqf16_vadd_Vqf16Vhf(
      Q6_Vqf16_vmpy_VhfVhf(r, tl_hvx_splat_hf(1.0f / 24)),
      tl_hvx_splat_hf(1.0f / 6));
  p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, r),
                             tl_hvx_splat_hf(0.5f));
  p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, r), one);
  p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, r), one);
  return Q6_V_vmux_QVV(
      under, Q6_V_vzero(),
      Q6_Vh_vadd_VhVh(Q6_Vhf_equals_Vqf16(p), Q6_Vh_vasl_VhR(k, 10)));
}
#endif

#if __HVX_ARCH__ >= 73
// The sigmoid's table lookup is half-bit and integer arithmetic only (no
// qf16 multiply, whose rounding is what keeps exp and exp2 above off older
// targets), and every instruction it takes exists from v73 on. It serves the
// fp16 fast sigmoid there too; the fp32 fallback costs the W8A8 gate map a
// measured 2.9x in simulator cycles.
// Interpolate sigmoid(-|x|) between quarter-unit knots. A pair of byte
// indices selects consecutive Q15 endpoints. For f=1/(1+exp(j/4)), each
// endpoint is round(32768*(f - f*(1-f)*(1-2*f)/192)), correcting the mean
// interpolation error on the neighboring intervals. A missing endpoint at
// x=8 contributes zero. The maximum absolute error is tested over binary16.
// Below -9.703125, where the exact value is under the smallest normal
// binary16 (2^-14), the result is +0; elsewhere it is at least 2^-14. SiLU
// scales this tail by the gate, so a floor there would leak g * 2^-14.
TL_DEVICE HVX_Vector tl_hvx_sigmoid_fast_vhf(HVX_Vector x) {
  alignas(128) static constexpr int16_t table[64] = {
      16384, 0, 14341, 0, 12361, 0, 10499, 0, 8797, 0, 7281, 0, 5962, 0,
      4836,  0, 3892,  0, 3112,  0, 2476,  0, 1960, 0, 1547, 0, 1217, 0,
      956,   0, 749,   0, 586,   0, 459,   0, 358,  0, 280,  0, 218,  0,
      170,   0, 133,   0, 103,   0, 81,    0, 63,   0, 49,   0, 38,   0,
      30,    0, 23,    0, 18,    0, 14,    0};
  HVX_Vector mag = Q6_V_vand_VV(x, Q6_Vh_vsplat_R(0x7fff));
  // Multiplying a normal binary16 magnitude by 4096 adds 12 to its
  // exponent. Subnormals and the smallest normals both truncate to zero.
  HVX_Vector clipped = Q6_Vuh_vmin_VuhVuh(mag, Q6_Vh_vsplat_R(0x47ff));
  HVX_Vector q =
      Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(clipped, Q6_Vh_vsplat_R(12 << 10)));
  // q is in [0, 32752]. The shift and the scale below run as multiplies,
  // (q * 32 * 2) >> 16 and (q & 1023) * 32, exact in that range: the two
  // shift resources of a packet also take every qfloat rounding and the two
  // lookups, while a map such as SwiGLU leaves multiply resources free. On v79
  // that took SwiGLU from 14.5 to 12.5 packets for 64 lanes.
  HVX_Vector bin = Q6_Vh_vmpy_VhRh_s1_sat(q, 0x00200020);
  HVX_Vector indices =
      Q6_Vh_vadd_VhVh(Q6_Vb_vshuffe_VbVb(bin, bin), Q6_Vh_vsplat_R(0x100));
  HVX_Vector lut = *reinterpret_cast<const HVX_Vector *>(table);
  HVX_VectorPair pair = Q6_Wh_vlut16_VbVhR(indices, lut, 0);
  pair = Q6_Wh_vlut16or_WhVbVhR(pair, indices, lut, 1);
  HVX_Vector fraction =
      Q6_Vh_vmpyi_VhRb(Q6_V_vand_VV(q, Q6_Vh_vsplat_R(1023)), 0x20202020);
  HVX_Vector neg = Q6_Vh_vadd_VhVh(
      Q6_V_lo_W(pair),
      Q6_Vh_vmpy_VhVh_s1_rnd_sat(
          fraction, Q6_Vh_vsub_VhVh(Q6_V_hi_W(pair), Q6_V_lo_W(pair))));
  // From about -7.98 the interpolation falls below two Q15 units, the
  // smallest normal binary16. Hold it there down to the tail.
  neg = Q6_Vh_vmax_VhVh(neg, Q6_Vh_vsplat_R(2));
  HVX_Vector pos = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(32767), neg);
  HVX_Vector code = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vzero(), x), neg, pos);
  // As unsigned bits, the inputs below -9.703125 (0xc8da) are those above
  // it, -inf and negative NaNs included.
  code = Q6_V_vand_QnV(Q6_Q_vcmp_gt_VuhVuh(x, Q6_Vh_vsplat_R(0xc8da)), code);
  return Q6_Vuh_vsub_VuhVuh_sat(Q6_Vhf_equals_Vh(code),
                                Q6_Vh_vsplat_R(15 << 10));
}
#endif

// Applies a register kernel to every register of a vector. This loop and the
// division's unroll in full: rolled, they pass every register through the stack
// and run the registers' dependency chains one after another, which made exp
// over 64 fp16 lanes 2.5x slower than two interleaved chains.
template <HVX_Vector (*F)(HVX_Vector), int N>
TL_DEVICE vec_type<float, N> tl_hvx_apply(const vec_type<float, N> &x) {
  static_assert(N % TL_HVX_F32_LANES == 0, "HVX math needs whole registers");
  vec_type<float, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < N / TL_HVX_F32_LANES; ++i) {
    HVX_Vector v;
    __builtin_memcpy(&v, (const char *)&x.v + 128 * i, 128);
    v = F(v);
    __builtin_memcpy((char *)&out.v + 128 * i, &v, 128);
  }
  return out;
}

// Within an FP32 map a half temporary occupies only the low 32
// lanes. Define the padding for the math instruction and copy back only
// the live bytes. All wider maps use complete registers.
template <HVX_Vector (*F)(HVX_Vector), int N>
TL_DEVICE vec_type<half, N> tl_hvx_apply(const vec_type<half, N> &x) {
  static_assert(N == 32 || N % TL_HVX_F16_LANES == 0,
                "expected 32 half lanes or whole registers");
  constexpr int bytes = N == 32 ? 64 : 128;
  vec_type<half, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < (N == 32 ? 1 : N / TL_HVX_F16_LANES); ++i) {
    HVX_Vector v{}, lo, hi;
    __builtin_memcpy(&v, (const char *)&x.v + 128 * i, bytes);
    tl_hvx_widen_hf(v, &lo, &hi);
    v = tl_hvx_narrow_hf(F(lo), F(hi));
    __builtin_memcpy((char *)&out.v + 128 * i, &v, bytes);
  }
  return out;
}

template <HVX_Vector (*F)(HVX_Vector)> TL_DEVICE float tl_hvx_apply(float x) {
  HVX_Vector v = F(tl_hvx_splat_f(x));
  float r;
  __builtin_memcpy(&r, &v, 4);
  return r;
}

// A half result in the scalar float interface. Ordinary binary16 results
// keep ten fraction bits, rounded to nearest with ties to even.
TL_DEVICE float tl_hvx_round_half(float x) {
  uint32_t bits = __builtin_bit_cast(uint32_t, x);
  uint32_t magnitude = bits & 0x7fffffffu;
  constexpr uint32_t min_normal = 0x38800000u; // 2^-14 in float32
  constexpr uint32_t overflow = 0x477ff000u;   // 65520, the overflow midpoint
  if (magnitude - min_normal < overflow - min_normal) {
    return __builtin_bit_cast(float,
                              (bits + 0xfffu + ((bits >> 13) & 1u)) & ~0x1fffu);
  }
  uint32_t sign = bits & 0x80000000u;
  if (magnitude < min_normal) {
    // At 0.5 the fp32 spacing equals the binary16 subnormal spacing, 2^-24.
    float value = __builtin_bit_cast(float, magnitude);
    float rounded = (0.5f + value) - 0.5f;
    return __builtin_bit_cast(float,
                              sign | __builtin_bit_cast(uint32_t, rounded));
  }
  uint32_t upper = magnitude > 0x7f800000u ? (magnitude & ~0x1fffu) | 0x400000u
                                           : 0x7f800000u;
  return __builtin_bit_cast(float, sign | upper);
}

template <HVX_Vector (*F)(HVX_Vector)>
TL_DEVICE float tl_hvx_apply(const half &x) {
  if constexpr (F == tl_hvx_exp_vsf) {
    // Splat the stored half before widening it. Both outputs of the lane
    // conversion are identical, so only one register runs the exponential.
    uint16_t bits = __builtin_bit_cast(uint16_t, x);
    HVX_Vector in = Q6_V_lo_W(tl_hvx_convert_hf_to_sf(Q6_Vh_vsplat_R(bits)));
    return __builtin_bit_cast(float, Q6_R_vextract_VR(F(in), 0));
  }
  return tl_hvx_apply<F>(static_cast<float>(x));
}

// An fp16 register kernel on every register of an fp16 vector, and on a
// splat of an fp16 scalar, so that a scalar's result is a lane's.
template <HVX_Vector (*F)(HVX_Vector), int N>
TL_DEVICE vec_type<half, N> tl_hvx_apply_hf(const vec_type<half, N> &x) {
  static_assert(N == 32 || N % TL_HVX_F16_LANES == 0,
                "expected 32 half lanes or whole registers");
  constexpr int bytes = N == 32 ? 64 : 128;
  vec_type<half, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < (N == 32 ? 1 : N / TL_HVX_F16_LANES); ++i) {
    HVX_Vector v{};
    __builtin_memcpy(&v, (const char *)&x.v + 128 * i, bytes);
    v = F(v);
    __builtin_memcpy((char *)&out.v + 128 * i, &v, bytes);
  }
  return out;
}
template <HVX_Vector (*F)(HVX_Vector)>
TL_DEVICE float tl_hvx_apply_hf(const half &x) {
  short bits;
  __builtin_memcpy(&bits, &x, 2);
  HVX_Vector v = F(Q6_Vh_vsplat_R(bits));
  half r;
  __builtin_memcpy(&r, &v, 2);
  return static_cast<float>(r);
}

#define TL_HVX_MATH(name, kernel)                                              \
  template <int N>                                                             \
  TL_DEVICE vec_type<float, N> tl_hvx_##name(const vec_type<float, N> &x) {    \
    return tl_hvx_apply<kernel>(x);                                            \
  }                                                                            \
  template <int N>                                                             \
  TL_DEVICE vec_type<half, N> tl_hvx_##name(const vec_type<half, N> &x) {      \
    return tl_hvx_apply<kernel>(x);                                            \
  }                                                                            \
  TL_DEVICE float tl_hvx_##name(float x) { return tl_hvx_apply<kernel>(x); }   \
  TL_DEVICE float tl_hvx_##name(const half &x) {                               \
    return tl_hvx_apply<kernel>(x);                                            \
  }

TL_HVX_MATH(exp, tl_hvx_exp_vsf)
TL_HVX_MATH(exp2, tl_hvx_exp2_vsf)
TL_HVX_MATH(log, tl_hvx_log_vsf)
TL_HVX_MATH(log2, tl_hvx_log2_vsf)
TL_HVX_MATH(sqrt, tl_hvx_sqrt_vsf)
TL_HVX_MATH(rsqrt, tl_hvx_rsqrt_ieee_vsf)
TL_HVX_MATH(tanh, tl_hvx_tanh_vsf)
TL_HVX_MATH(sigmoid, tl_hvx_sigmoid_vsf)
TL_HVX_MATH(erf, tl_hvx_erf_vsf)
// fp32 lanes by the first kernel, fp16 lanes by the second (in qf16).
#define TL_HVX_MATH_HF(name, kernel, kernel16)                                 \
  template <int N>                                                             \
  TL_DEVICE vec_type<float, N> tl_hvx_##name(const vec_type<float, N> &x) {    \
    return tl_hvx_apply<kernel>(x);                                            \
  }                                                                            \
  template <int N>                                                             \
  TL_DEVICE vec_type<half, N> tl_hvx_##name(const vec_type<half, N> &x) {      \
    return tl_hvx_apply_hf<kernel16>(x);                                       \
  }                                                                            \
  TL_DEVICE float tl_hvx_##name(float x) { return tl_hvx_apply<kernel>(x); }   \
  TL_DEVICE float tl_hvx_##name(const half &x) {                               \
    return tl_hvx_apply_hf<kernel16>(x);                                       \
  }

#if __HVX_ARCH__ >= 79
TL_HVX_MATH_HF(exp_fast, tl_hvx_exp_fast_vsf, tl_hvx_exp_fast_vhf)
TL_HVX_MATH_HF(exp2_fast, tl_hvx_exp2_fast_vsf, tl_hvx_exp2_fast_vhf)
#elif __HVX_ARCH__ == 73
TL_HVX_MATH(exp_fast, tl_hvx_exp_fast_vsf)
TL_HVX_MATH_HF(exp2_fast, tl_hvx_exp2_fast_vsf, tl_hvx_exp2_fast_vhf)
#else
TL_HVX_MATH(exp_fast, tl_hvx_exp_fast_vsf)
TL_HVX_MATH(exp2_fast, tl_hvx_exp2_fast_vsf)
#endif
#if __HVX_ARCH__ >= 73
TL_HVX_MATH_HF(sigmoid_fast, tl_hvx_sigmoid_fast_vsf, tl_hvx_sigmoid_fast_vhf)
#else
TL_HVX_MATH(sigmoid_fast, tl_hvx_sigmoid_fast_vsf)
#endif
TL_HVX_MATH(log_fast, tl_hvx_log_fast_vsf)
TL_HVX_MATH(log2_fast, tl_hvx_log2_fast_vsf)
TL_HVX_MATH(sqrt_fast, tl_hvx_sqrt_fast_vsf)
TL_HVX_MATH(rsqrt_fast, tl_hvx_rsqrt_fast_vsf)
TL_HVX_MATH(tanh_fast, tl_hvx_tanh_fast_vsf)
TL_HVX_MATH(erf_fast, tl_hvx_erf_fast_vsf)
#undef TL_HVX_MATH
#undef TL_HVX_MATH_HF

// |x| is one vector and that clears the sign bit; clang scalarizes a float
// vector fabs on HVX.
template <int N>
TL_DEVICE vec_type<float, N> tl_hvx_fabs(const vec_type<float, N> &x) {
  typedef int32_t bits_t __attribute__((ext_vector_type(N)));
  return (typename vec_type<float, N>::nat_t)((bits_t)x.v & 0x7fffffff);
}
template <int N>
TL_DEVICE vec_type<half, N> tl_hvx_fabs(const vec_type<half, N> &x) {
  typedef int16_t bits_t __attribute__((ext_vector_type(N)));
  return (typename vec_type<half, N>::nat_t)((bits_t)x.v & (int16_t)0x7fff);
}
TL_DEVICE float tl_hvx_fabs(float x) { return __builtin_fabsf(x); }
TL_DEVICE float tl_hvx_fabs(const half &x) { return __builtin_fabsf((float)x); }

// ---------------------------------------------------------------------------
// Division of the codegen's float vectors (vec_type<float|half, N>, N whole
// registers). HVX has no divide and clang scalarizes a vector `/`, so the
// codegen prints a / b as tl_hvx_div(a, b): a times the reciprocal of b. fp16
// divides in fp32, so the quotient is rounded once.
// ---------------------------------------------------------------------------
#if __HVX_ARCH__ == 79
// Keep the Newton products in qf32 until the reciprocal is rounded. This
// shortens the common dependency chain before checking exceptional lanes.
TL_DEVICE HVX_Vector tl_hvx_div_recip_vsf(HVX_Vector x) {
  HVX_Vector seed = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef127ea), x);
  HVX_Vector neg_x = Q6_V_vxor_VV(x, Q6_V_vsplat_R((int)0x80000000));
  HVX_Vector two = tl_hvx_splat_f(2.0f);
  HVX_Vector neg_q = tl_hvx_qf(neg_x);
  HVX_Vector y = Q6_Vqf32_vmpy_Vqf32Vqf32(
      tl_hvx_qf(seed),
      Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(neg_x, seed), two));
  for (int i = 0; i < 2; ++i)
    y = Q6_Vqf32_vmpy_Vqf32Vqf32(
        y, Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(neg_q, y), two));
  return Q6_Vsf_equals_Vqf32(y);
}
#endif

// The integer seed needs a normal denominator whose inverse stays normal.
// In the top two exponent bins the seed can cross zero.
TL_DEVICE bool tl_hvx_div_needs_scalar(uint32_t bits) {
  uint32_t magnitude = bits & 0x7fffffffU;
  return (magnitude - 0x00800000U) >= (0x7e800000U - 0x00800000U);
}

TL_HEXAGON_IEEE_ARITHMETIC static inline HVX_Vector
tl_hvx_div_approx(HVX_Vector x, HVX_Vector y) {
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
  HVX_Vector seed = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef127ea), y);
  HVX_Vector two = tl_hvx_splat_f(2.0f);
  // IEEE products keep the range of ordinary quotients, including subnormals.
  for (int i = 0; i < 3; ++i)
    seed = Q6_Vsf_vmpy_VsfVsf(
        seed, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(y, seed)));
  return Q6_Vsf_vmpy_VsfVsf(x, seed);
#elif __HVX_ARCH__ == 79
  return tl_hvx_mul_sf(x, tl_hvx_div_recip_vsf(y));
#else
  return tl_hvx_mul_sf(x, tl_hvx_recip_vsf(y));
#endif
}

TL_DEVICE HVX_VectorPred tl_hvx_div_exceptional(HVX_Vector x, HVX_Vector y) {
  HVX_Vector magnitude = Q6_V_vsplat_R(0x7fffffff);
  HVX_Vector by = Q6_V_vand_VV(y, magnitude);
  HVX_Vector den_range = Q6_Vw_vsub_VwVw(by, Q6_V_vsplat_R(0x00800000));
  HVX_VectorPred flags = Q6_Q_vcmp_gt_VuwVuw(
      den_range, Q6_V_vsplat_R(0x7e800000 - 0x00800000 - 1));
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
  // The IEEE reciprocal still rounds before the final multiply. Repair
  // subnormal inputs and ratios that can round across underflow or overflow.
  // For normal operands, one exponent bin in the encoding is a factor of two.
  HVX_Vector ax = Q6_V_vand_VV(x, magnitude);
  HVX_Vector delta =
      Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(ax, by), Q6_V_vsplat_R(0x3f000000));
  HVX_VectorPred extreme =
      Q6_Q_vcmp_gt_VuwVuw(delta, Q6_V_vsplat_R(0x7e7fffff));
  HVX_VectorPred subnormal = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(0x00800000), ax);
  flags = Q6_Q_or_QQ(flags, Q6_Q_and_QQn(Q6_Q_or_QQ(extreme, subnormal),
                                         Q6_Q_vcmp_eq_VwVw(ax, Q6_V_vzero())));
#endif
  return flags;
}

TL_DEVICE bool tl_hvx_div_has_exception(HVX_VectorPred flags) {
  // The final word counts all active predicate bytes in the register.
  return Q6_R_vextract_VR(Q6_Vw_prefixsum_Q(flags), 124) != 0;
}

TL_DEVICE HVX_Vector tl_hvx_div_repair(HVX_Vector x, HVX_Vector y, HVX_Vector q,
                                       HVX_VectorPred flags) {
  using Words = vec_type<uint32_t, 32>::nat_t;
  using Floats = vec_type<float, 32>::nat_t;
  Words exceptional = __builtin_bit_cast(Words, Q6_V_vand_QR(flags, -1));
  Floats a = __builtin_bit_cast(Floats, x), b = __builtin_bit_cast(Floats, y);
  Floats result = __builtin_bit_cast(Floats, q);
  for (int i = 0; i < TL_HVX_F32_LANES; ++i)
    if (exceptional[i])
      result[i] = a[i] / b[i];
  return __builtin_bit_cast(HVX_Vector, result);
}

template <int N>
TL_DEVICE vec_type<float, N> tl_hvx_div(const vec_type<float, N> &a, float b) {
  static_assert(N % TL_HVX_F32_LANES == 0, "tl_hvx_div needs whole registers");
  // Preserve the vector reciprocal's rounding for ordinary broadcasts. Keep
  // it outside the exceptional branch so loop-invariant denominators can hoist.
  HVX_Vector reciprocal = tl_hvx_recip_vsf(tl_hvx_splat_f(b));
  vec_type<float, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < N / TL_HVX_F32_LANES; ++i) {
    HVX_Vector x;
    __builtin_memcpy(&x, (const char *)&a.v + 128 * i, 128);
    HVX_Vector q = tl_hvx_mul_sf(x, reciprocal);
#if __HVX_ARCH__ == 73 || __HVX_ARCH__ == 75
    // Qfloat does not propagate non-finite numerators through the multiply.
    // For a normal denominator, preserve infinity's sign and quiet NaNs.
    HVX_Vector magnitude = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff));
    HVX_VectorPred special =
        Q6_Q_vcmp_gt_VuwVuw(magnitude, Q6_V_vsplat_R(0x7f7fffff));
    HVX_VectorPred nan =
        Q6_Q_vcmp_gt_VuwVuw(magnitude, Q6_V_vsplat_R(0x7f800000));
    HVX_Vector sign =
        Q6_V_vsplat_R(__builtin_bit_cast(uint32_t, b) & 0x80000000U);
    HVX_Vector exact =
        Q6_V_vor_VV(Q6_V_vxor_VV(x, sign), Q6_V_vand_QR(nan, 0x00400000));
    q = Q6_V_vmux_QVV(special, exact, q);
#endif
    __builtin_memcpy((char *)&out.v + 128 * i, &q, 128);
  }
  using Floats = typename vec_type<float, N>::nat_t;
  if (__builtin_expect(tl_hvx_div_needs_scalar(__builtin_bit_cast(uint32_t, b)),
                       0))
    return vec_type<float, N>(a.v / (Floats)b);
  return out;
}

template <int N>
TL_DEVICE vec_type<float, N> tl_hvx_div(const vec_type<float, N> &a,
                                        const vec_type<float, N> &b) {
  static_assert(N % TL_HVX_F32_LANES == 0, "tl_hvx_div needs whole registers");
  constexpr int count = N / TL_HVX_F32_LANES;
  // Clang rounds the storage size of a vector such as float96 up to a power
  // of two. Only copy the registers that contain lanes.
  HVX_Vector x[count], y[count], q[count];
  __builtin_memcpy(x, &a.v, sizeof(x));
  __builtin_memcpy(y, &b.v, sizeof(y));
  HVX_VectorPred flags[count], combined{};
#pragma clang loop unroll(full)
  for (int i = 0; i < count; ++i) {
    q[i] = tl_hvx_div_approx(x[i], y[i]);
    flags[i] = tl_hvx_div_exceptional(x[i], y[i]);
    combined = i == 0 ? flags[i] : Q6_Q_or_QQ(combined, flags[i]);
  }
  // Independent reciprocals can overlap while a wide vector shares one
  // branch. A sparse exception still repairs only its own register.
  if (__builtin_expect(tl_hvx_div_has_exception(combined), 0)) {
#pragma clang loop unroll(full)
    for (int i = 0; i < count; ++i)
      if (count == 1 || tl_hvx_div_has_exception(flags[i]))
        q[i] = tl_hvx_div_repair(x[i], y[i], q[i], flags[i]);
  }
  vec_type<float, N> out;
  __builtin_memcpy(&out.v, q, sizeof(q));
  return out;
}

// A forward overlap shorter than four registers needs the original 32-lane
// store order. Exact aliases, backward overlaps and more distant dependences
// are safe: each group finishes storing before the next group reads.
TL_DEVICE bool tl_hvx_try_div_map(float *dst, const float *a, const float *b,
                                  int registers) {
  constexpr uintptr_t bytes = 4 * sizeof(HVX_Vector);
  auto safe = [&](const float *src) {
    uintptr_t distance =
        reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(src);
    return distance == 0 || distance >= bytes;
  };
  if (registers < 4 || registers > INT32_MAX / 32 || registers % 4 ||
      !safe(a) || !safe(b))
    return false;
  for (int i = 0; i < registers; i += 4) {
    vec_type<float, 128> x, y;
    // The runtime guarantees register alignment; float128 itself needs 512 B.
    __builtin_memcpy(&x.v, __builtin_assume_aligned(a + i * 32, 128), bytes);
    __builtin_memcpy(&y.v, __builtin_assume_aligned(b + i * 32, 128), bytes);
    auto q = tl_hvx_div(x, y);
    __builtin_memcpy(__builtin_assume_aligned(dst + i * 32, 128), &q.v, bytes);
  }
  return true;
}

template <int N>
TL_DEVICE vec_type<half, N> tl_hvx_div(const vec_type<half, N> &a,
                                       const vec_type<half, N> &b) {
  static_assert(N == 32 || N % TL_HVX_F16_LANES == 0,
                "expected 32 half lanes or whole registers");
  constexpr int bytes = N == 32 ? 64 : 128;
  vec_type<half, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < (N == 32 ? 1 : N / TL_HVX_F16_LANES); ++i) {
    HVX_Vector x{}, y{}, xlo, xhi, ylo, yhi;
    __builtin_memcpy(&x, (const char *)&a.v + 128 * i, bytes);
    __builtin_memcpy(&y, (const char *)&b.v + 128 * i, bytes);
    tl_hvx_widen_hf(x, &xlo, &xhi);
    tl_hvx_widen_hf(y, &ylo, &yhi);
    HVX_Vector q = tl_hvx_narrow_hf(tl_hvx_mul_sf(xlo, tl_hvx_recip_vsf(ylo)),
                                    tl_hvx_mul_sf(xhi, tl_hvx_recip_vsf(yhi)));
    __builtin_memcpy((char *)&out.v + 128 * i, &q, bytes);
  }
  return out;
}

// a / b as a times the fast reciprocal of b (tl.enable_fast_math): LowerMath
// rewrites a float division into hexagon_div_fast, which prints as this for
// scalars and vectors alike.
TL_DEVICE HVX_Vector tl_hvx_div_fast_vsf(HVX_Vector a, HVX_Vector b) {
  return tl_hvx_mul_sf(a, tl_hvx_recip_fast_vsf(b));
}

template <int N>
TL_DEVICE vec_type<float, N> tl_hvx_div_fast(const vec_type<float, N> &a,
                                             const vec_type<float, N> &b) {
  static_assert(N % TL_HVX_F32_LANES == 0, "HVX math needs whole registers");
  vec_type<float, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < N / TL_HVX_F32_LANES; ++i) {
    HVX_Vector x, y;
    __builtin_memcpy(&x, (const char *)&a.v + 128 * i, 128);
    __builtin_memcpy(&y, (const char *)&b.v + 128 * i, 128);
    HVX_Vector q = tl_hvx_div_fast_vsf(x, y);
    __builtin_memcpy((char *)&out.v + 128 * i, &q, 128);
  }
  return out;
}

template <int N>
TL_DEVICE vec_type<half, N> tl_hvx_div_fast(const vec_type<half, N> &a,
                                            const vec_type<half, N> &b) {
  static_assert(N == 32 || N % TL_HVX_F16_LANES == 0,
                "expected 32 half lanes or whole registers");
  constexpr int bytes = N == 32 ? 64 : 128;
  vec_type<half, N> out;
#pragma clang loop unroll(full)
  for (int i = 0; i < (N == 32 ? 1 : N / TL_HVX_F16_LANES); ++i) {
    HVX_Vector x{}, y{}, xlo, xhi, ylo, yhi;
    __builtin_memcpy(&x, (const char *)&a.v + 128 * i, bytes);
    __builtin_memcpy(&y, (const char *)&b.v + 128 * i, bytes);
    tl_hvx_widen_hf(x, &xlo, &xhi);
    tl_hvx_widen_hf(y, &ylo, &yhi);
    HVX_Vector q = tl_hvx_narrow_hf(tl_hvx_div_fast_vsf(xlo, ylo),
                                    tl_hvx_div_fast_vsf(xhi, yhi));
    __builtin_memcpy((char *)&out.v + 128 * i, &q, bytes);
  }
  return out;
}

TL_DEVICE float tl_hvx_div_fast(float a, float b) {
  HVX_Vector v = tl_hvx_div_fast_vsf(tl_hvx_splat_f(a), tl_hvx_splat_f(b));
  float r;
  __builtin_memcpy(&r, &v, 4);
  return r;
}
TL_DEVICE float tl_hvx_div_fast(const half &a, const half &b) {
  return tl_hvx_div_fast((float)a, (float)b);
}
