#pragma once
// Row reductions of the reduce tile op (T.reduce_* along the innermost axis).
//
// Each output row first accumulates its source registers into one register of
// the accumulator type A. A transpose tree then combines the registers of a
// block of rows: vdeal at A's lane size followed by the combine halves the
// columns of two registers and keeps their rows apart, so after log2(lanes)
// levels lane i of the result holds row i. HVX stores the result block; no
// value passes through a scalar register.
//
// Included by hvx_math.h.
#include <hexagon_types.h>
#include <stdint.h>
#include <tl_templates/hexagon/common.h>
#include <tl_templates/hexagon/hvx_convert.h>
#include <tl_templates/hexagon/hvx_lanes.h>

#include <limits>
#include <type_traits>

#ifndef TL_DEVICE
#define TL_DEVICE static inline __attribute__((always_inline))
#endif

// The reduce kinds of the lowering (src/hexagon/op/reduce.cc).
enum {
  TL_REDUCE_SUM = 0,
  TL_REDUCE_MAX = 1,
  TL_REDUCE_MIN = 2,
  TL_REDUCE_ABSSUM = 3,
  TL_REDUCE_ABSMAX = 4,
  TL_REDUCE_AND = 5,
  TL_REDUCE_OR = 6,
  TL_REDUCE_XOR = 7,
};

template <typename T>
constexpr int tl_hvx_lanes = 128 / static_cast<int>(sizeof(T));

// N lanes of T, as a clang vector whose arithmetic lowers to HVX.
template <typename T, int N> struct tl_hvx_lanes_of {
  typedef T type __attribute__((ext_vector_type(N)));
};
template <typename T, int N>
using tl_hvx_vec = typename tl_hvx_lanes_of<T, N>::type;
// One HVX register of T.
template <typename T> using tl_hvx_reg = tl_hvx_vec<T, tl_hvx_lanes<T>>;

template <typename To, typename From>
TL_DEVICE To tl_hvx_bitcast(const From &x) {
  static_assert(sizeof(To) == sizeof(From), "bitcast between equal sizes");
  To y;
  __builtin_memcpy(&y, &x, sizeof(To));
  return y;
}

// ---------------------------------------------------------------------------
// The reduce operations.
// ---------------------------------------------------------------------------
template <int K>
constexpr bool tl_reduce_is_abs =
    K == TL_REDUCE_ABSSUM || K == TL_REDUCE_ABSMAX;

template <typename T>
constexpr bool tl_reduce_is_float =
    std::is_floating_point_v<T> || std::is_same_v<T, half>;

// v73/v75 fp32 sums take the native IEEE add (tl_hvx_add_sf_ieee): legacy
// Qfloat is not an fp32 sum, while the IEEE add makes a sum that fp32
// represents exact. The reduce call sites are generated IEEE scopes
// (codegen_hexagon.cc), where the add inlines.
#if defined(__HVX__) && (__HVX_ARCH__ == 73 || __HVX_ARCH__ == 75) &&          \
    __HVX_LENGTH__ == 128
#define TL_REDUCE_IEEE_SUM 1
#endif

// The combine of two registers, or of two scalars. An fp32 register sum is
// spelled out as an explicit HVX add, as hvx_math.h's adds are: hexagon-clang
// 19 miscompiled long chains of generic fp32 vector adds (a Crouton row lost
// one tile's sum), and of qf32 values kept across permutes and spills.
template <int K, typename V> TL_DEVICE V tl_reduce_combine(V a, V b) {
  if constexpr ((K == TL_REDUCE_SUM || K == TL_REDUCE_ABSSUM) &&
                std::is_same_v<V, tl_hvx_reg<float>>) {
#if defined(TL_REDUCE_IEEE_SUM)
    return tl_hvx_bitcast<V>(tl_hvx_add_sf_ieee(tl_hvx_bitcast<HVX_Vector>(a),
                                                tl_hvx_bitcast<HVX_Vector>(b)));
#else
    // v79 Qfloat state cannot survive a spill. Keep its producer and
    // conversion in one block so register allocation only sees IEEE values.
    HVX_Vector sum;
    asm("%0.qf32 = vadd(%1.sf, %2.sf)\n\t"
        "%0.sf = %0.qf32"
        : "=v"(sum)
        : "v"(tl_hvx_bitcast<HVX_Vector>(a)),
          "v"(tl_hvx_bitcast<HVX_Vector>(b)));
    return tl_hvx_bitcast<V>(sum);
#endif
  } else if constexpr (K == TL_REDUCE_SUM || K == TL_REDUCE_ABSSUM)
    return a + b;
  else if constexpr (K == TL_REDUCE_MAX || K == TL_REDUCE_ABSMAX)
    return __builtin_elementwise_max(a, b);
  else if constexpr (K == TL_REDUCE_MIN)
    return __builtin_elementwise_min(a, b);
  else if constexpr (K == TL_REDUCE_AND)
    return a & b;
  else if constexpr (K == TL_REDUCE_OR)
    return a | b;
  else
    return a ^ b;
}

// Pair independent row sums while keeping Qfloat state inside one asm block.
template <int K, typename V>
TL_DEVICE void tl_reduce_combine_pair(V *a0, V *a1, V b0, V b1) {
#if __HVX_ARCH__ == 79
  if constexpr (K == TL_REDUCE_SUM && std::is_same_v<V, tl_hvx_reg<float>>) {
    HVX_Vector s0, s1;
    asm("{ %0.qf32 = vadd(%2.sf, %3.sf); %1.qf32 = vadd(%4.sf, %5.sf) }\n\t"
        "{ %0.sf = %0.qf32; %1.sf = %1.qf32 }"
        : "=v"(s0), "=v"(s1)
        : "v"(tl_hvx_bitcast<HVX_Vector>(*a0)),
          "v"(tl_hvx_bitcast<HVX_Vector>(b0)),
          "v"(tl_hvx_bitcast<HVX_Vector>(*a1)),
          "v"(tl_hvx_bitcast<HVX_Vector>(b1)));
    *a0 = tl_hvx_bitcast<V>(s0);
    *a1 = tl_hvx_bitcast<V>(s1);
    return;
  }
#endif
  *a0 = tl_reduce_combine<K>(*a0, b0);
  *a1 = tl_reduce_combine<K>(*a1, b1);
}

// A register of the identity of the combine in T. (Registers, since __fp16 is
// not a valid return type.)
template <int K, typename T> TL_DEVICE tl_hvx_reg<T> tl_reduce_identity() {
  tl_hvx_reg<T> v;
  if constexpr (K == TL_REDUCE_MAX) {
    if constexpr (tl_reduce_is_float<T>)
      v = static_cast<T>(-INFINITY);
    else
      v = std::numeric_limits<T>::lowest();
  } else if constexpr (K == TL_REDUCE_MIN) {
    if constexpr (tl_reduce_is_float<T>)
      v = static_cast<T>(INFINITY);
    else
      v = std::numeric_limits<T>::max();
  } else if constexpr (K == TL_REDUCE_AND) {
    v = static_cast<T>(~T(0));
  } else {
    // Sums, or and xor; and the abs reductions, whose operands are >= 0.
    v = static_cast<T>(0);
  }
  return v;
}

// A register of source values as operands: absolute values in the abs
// reductions.
template <int K, typename A>
TL_DEVICE tl_hvx_reg<A> tl_reduce_operand(tl_hvx_reg<A> x) {
  if constexpr (!tl_reduce_is_abs<K> || std::is_unsigned_v<A>) {
    return x;
  } else if constexpr (tl_reduce_is_float<A>) {
    // Clear the sign bits.
    const int mask = sizeof(A) == 4 ? 0x7fffffff : 0x7fff7fff;
    return tl_hvx_bitcast<tl_hvx_reg<A>>(
        Q6_V_vand_VV(tl_hvx_bitcast<HVX_Vector>(x), Q6_V_vsplat_R(mask)));
  } else {
    return __builtin_elementwise_abs(x);
  }
}

// ---------------------------------------------------------------------------
// One row: its elements accumulated into one register of A.
// ---------------------------------------------------------------------------

// Source elements per step: one register of S, or as many as fill one
// register of A when S is wider.
template <typename A, typename S>
constexpr int tl_reduce_step =
    tl_hvx_lanes<S> > tl_hvx_lanes<A> ? tl_hvx_lanes<S> : tl_hvx_lanes<A>;
// Source registers per step.
template <typename A, typename S>
constexpr int tl_reduce_step_regs = sizeof(S) > sizeof(A)
                                        ? static_cast<int>(sizeof(S) /
                                                           sizeof(A))
                                        : 1;

// One step of source registers combined into one register of A. A step
// converts to tl_reduce_step<A, S> lanes of A, one or more registers; the
// combine ignores lane order, so fp16 widens with vcvt alone.
template <int K, typename A, typename S>
TL_DEVICE tl_hvx_reg<A>
tl_reduce_step_value(const HVX_Vector (&src)[tl_reduce_step_regs<A, S>]) {
  constexpr int E = tl_reduce_step<A, S>;
  if constexpr (std::is_same_v<A, S>) {
    return tl_reduce_operand<K, A>(tl_hvx_bitcast<tl_hvx_reg<A>>(src[0]));
  } else if constexpr (std::is_same_v<A, float> && std::is_same_v<S, half>) {
    // Only max/min see a NaN's sign.
    HVX_VectorPair w = K == TL_REDUCE_SUM || K == TL_REDUCE_ABSSUM
                           ? tl_hvx_convert_hf_to_sf_arith(src[0])
                           : tl_hvx_convert_hf_to_sf(src[0]);
    return tl_reduce_combine<K>(
        tl_reduce_operand<K, A>(tl_hvx_bitcast<tl_hvx_reg<A>>(Q6_V_lo_W(w))),
        tl_reduce_operand<K, A>(tl_hvx_bitcast<tl_hvx_reg<A>>(Q6_V_hi_W(w))));
  } else {
    // Any other pair: a lane-wise conversion of E lanes.
    tl_hvx_vec<S, E> x;
    __builtin_memcpy(&x, src, sizeof(x));
    tl_hvx_vec<A, E> y;
    if constexpr (sizeof(S) == 1 && std::is_same_v<A, float>) {
      // Widen bytes to words and convert one HVX register at a time. A
      // 128-lane byte-to-float cast is costly for Hexagon instruction
      // selection.
      y = vec_type<A, E>(vec_type<S, E>(x)).v;
    } else {
      y = __builtin_convertvector(x, tl_hvx_vec<A, E>);
    }
    tl_hvx_reg<A> acc;
    __builtin_memcpy(&acc, &y, 128);
    acc = tl_reduce_operand<K, A>(acc);
#pragma clang loop unroll(full)
    for (int i = 1; i < E / tl_hvx_lanes<A>; ++i) {
      tl_hvx_reg<A> part;
      __builtin_memcpy(&part, reinterpret_cast<const char *>(&y) + 128 * i,
                       128);
      acc = tl_reduce_combine<K>(acc, tl_reduce_operand<K, A>(part));
    }
    return acc;
  }
}

template <int K, typename A, typename S, bool Aligned>
TL_DEVICE tl_hvx_reg<A> tl_reduce_load_step(const S *p) {
  HVX_Vector x[tl_reduce_step_regs<A, S>];
#pragma clang loop unroll(full)
  for (int r = 0; r < tl_reduce_step_regs<A, S>; ++r)
    x[r] = tl_hvx_load<Aligned>(p + r * tl_hvx_lanes<S>);
  return tl_reduce_step_value<K, A, S>(x);
}

// The last `rem` elements of a row, short of a step; the lanes past the row
// take a value that leaves the result unchanged.
template <int K, typename A, typename S>
TL_DEVICE tl_hvx_reg<A> tl_reduce_load_tail(const S *p, int rem) {
  // In the abs reductions, 0 (whose absolute value is the identity).
  tl_hvx_reg<S> pad = tl_reduce_identity<K, S>();
  if constexpr (tl_reduce_is_abs<K>)
    pad = static_cast<S>(0);
  HVX_Vector x[tl_reduce_step_regs<A, S>];
#pragma clang loop unroll(full)
  for (int r = 0; r < tl_reduce_step_regs<A, S>; ++r) {
    int valid = rem - r * tl_hvx_lanes<S>;
    x[r] = tl_hvx_bitcast<HVX_Vector>(pad);
    if (valid > 0) {
      int n = valid < tl_hvx_lanes<S> ? valid : tl_hvx_lanes<S>;
      HVX_Vector v = tl_hvx_load_bytes(p + r * tl_hvx_lanes<S>,
                                       n * static_cast<int>(sizeof(S)));
      x[r] = Q6_V_vmux_QVV(Q6_Q_vsetq2_R(n * static_cast<int>(sizeof(S))), v,
                           x[r]);
    }
  }
  return tl_reduce_step_value<K, A, S>(x);
}

// An fp32 sum of a long row keeps its accumulators in qf32, one qf32 + sf add
// per step, and converts once: the spelled-out sf + sf of tl_reduce_combine
// is two instructions. The qf32 values live in the row's loop only, across
// no permutes or spills. v73/v75 add in IEEE fp32 instead, one instruction a
// step too (tl_hvx_add_sf_ieee).
template <int K, typename A, typename S>
constexpr bool tl_reduce_qf32_row =
    std::is_same_v<A, float> &&
    (std::is_same_v<S, float> || std::is_same_v<S, half>) &&
    (K == TL_REDUCE_SUM || K == TL_REDUCE_ABSSUM);

template <int K, typename A, typename S, bool Aligned>
TL_DEVICE tl_hvx_reg<A> tl_reduce_qf32_sum(const S *row, int steps) {
  static_assert(std::is_same_v<S, float> || std::is_same_v<S, half>,
                "fp32 sums of fp16 or fp32 rows");
  constexpr int E = tl_reduce_step<A, S>;
  // Out of the intrinsic macros: a template argument's comma splits theirs.
  constexpr int sign_off = std::is_same_v<S, half> ? 0x7fff7fff : 0x7fffffff;
  auto load = [&](int s) TL_HEXAGON_VECTOR_INLINE {
    HVX_Vector x = tl_hvx_load<Aligned>(row + s * E);
    if constexpr (tl_reduce_is_abs<K>)
      x = Q6_V_vand_VV(x, Q6_V_vsplat_R(sign_off));
    return x;
  };
  // An accumulator's first step as qf32, then each next step added to it: an
  // fp32 register, or the two fp32 halves of a widened fp16 register.
  auto first = [&](int s) TL_HEXAGON_VECTOR_INLINE {
    HVX_Vector x = load(s);
#if defined(TL_REDUCE_IEEE_SUM)
    if constexpr (std::is_same_v<S, float>) {
      return x;
    } else {
      HVX_VectorPair w = tl_hvx_convert_hf_to_sf_arith(x);
      return tl_hvx_add_sf_ieee(Q6_V_lo_W(w), Q6_V_hi_W(w));
    }
#else
    if constexpr (std::is_same_v<S, float>) {
      return Q6_Vqf32_vadd_VsfVsf(x, Q6_V_vzero());
    } else {
      HVX_VectorPair w = tl_hvx_convert_hf_to_sf(x);
      return Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w));
    }
#endif
  };
  auto next = [&](HVX_Vector acc, int s) TL_HEXAGON_VECTOR_INLINE {
    HVX_Vector x = load(s);
#if defined(TL_REDUCE_IEEE_SUM)
    if constexpr (std::is_same_v<S, float>) {
      return tl_hvx_add_sf_ieee(acc, x);
    } else {
      HVX_VectorPair w = tl_hvx_convert_hf_to_sf_arith(x);
      return tl_hvx_add_sf_ieee(acc,
                                tl_hvx_add_sf_ieee(Q6_V_lo_W(w), Q6_V_hi_W(w)));
    }
#else
    if constexpr (std::is_same_v<S, float>) {
      return Q6_Vqf32_vadd_Vqf32Vsf(acc, x);
    } else {
      // The halves first, off the accumulator's chain of adds.
      HVX_VectorPair w = tl_hvx_convert_hf_to_sf(x);
      return Q6_Vqf32_vadd_Vqf32Vqf32(
          acc, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w)));
    }
#endif
  };
  HVX_Vector a0 = first(0), a1 = first(1), a2 = first(2), a3 = first(3);
  int s = 4;
  for (; s + 4 <= steps; s += 4) {
    a0 = next(a0, s);
    a1 = next(a1, s + 1);
    a2 = next(a2, s + 2);
    a3 = next(a3, s + 3);
  }
  for (; s < steps; ++s)
    a0 = next(a0, s);
#if defined(TL_REDUCE_IEEE_SUM)
  return tl_hvx_bitcast<tl_hvx_reg<A>>(tl_hvx_add_sf_ieee(
      tl_hvx_add_sf_ieee(a0, a1), tl_hvx_add_sf_ieee(a2, a3)));
#else
  return tl_hvx_bitcast<tl_hvx_reg<A>>(
      Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
          Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1), Q6_Vqf32_vadd_Vqf32Vqf32(a2, a3))));
#endif
}

#if defined(__HVX__) && (__HVX_ARCH__ == 73 || __HVX_ARCH__ == 75) &&          \
    __HVX_LENGTH__ == 128
// Keep half widening and the row's loop of IEEE adds in one leaf. This avoids
// spilling the caller's live vectors around individual widening steps without
// changing the FP32-source reduction path.
template <int K, typename A, bool Aligned>
TL_HEXAGON_IEEE_ARITHMETIC static __attribute__((noinline)) tl_hvx_reg<A>
tl_reduce_qf32_half_sum(const half *row, int steps) {
  return tl_reduce_qf32_sum<K, A, half, Aligned>(row, steps);
}
#endif

// Reduces the `cols` elements at `row` into one register of A. Long rows keep
// four accumulators, so four combine chains overlap.
template <int K, typename A, typename S, bool Aligned>
TL_DEVICE tl_hvx_reg<A> tl_reduce_row(const S *row, int cols) {
  constexpr int E = tl_reduce_step<A, S>;
  int steps = cols / E;
  int rem = cols - steps * E;
  tl_hvx_reg<A> acc;
  if (steps >= 4) {
    if constexpr (tl_reduce_qf32_row<K, A, S>) {
#if defined(__HVX__) && (__HVX_ARCH__ == 73 || __HVX_ARCH__ == 75) &&          \
    __HVX_LENGTH__ == 128
      if constexpr (std::is_same_v<S, half>)
        acc = tl_reduce_qf32_half_sum<K, A, Aligned>(row, steps);
      else
#endif
        acc = tl_reduce_qf32_sum<K, A, S, Aligned>(row, steps);
    } else {
      tl_hvx_reg<A> a0 = tl_reduce_load_step<K, A, S, Aligned>(row);
      tl_hvx_reg<A> a1 = tl_reduce_load_step<K, A, S, Aligned>(row + E);
      tl_hvx_reg<A> a2 = tl_reduce_load_step<K, A, S, Aligned>(row + 2 * E);
      tl_hvx_reg<A> a3 = tl_reduce_load_step<K, A, S, Aligned>(row + 3 * E);
      int s = 4;
      for (; s + 4 <= steps; s += 4) {
        a0 = tl_reduce_combine<K>(
            a0, tl_reduce_load_step<K, A, S, Aligned>(row + s * E));
        a1 = tl_reduce_combine<K>(
            a1, tl_reduce_load_step<K, A, S, Aligned>(row + (s + 1) * E));
        a2 = tl_reduce_combine<K>(
            a2, tl_reduce_load_step<K, A, S, Aligned>(row + (s + 2) * E));
        a3 = tl_reduce_combine<K>(
            a3, tl_reduce_load_step<K, A, S, Aligned>(row + (s + 3) * E));
      }
      for (; s < steps; ++s)
        a0 = tl_reduce_combine<K>(
            a0, tl_reduce_load_step<K, A, S, Aligned>(row + s * E));
      acc = tl_reduce_combine<K>(tl_reduce_combine<K>(a0, a1),
                                 tl_reduce_combine<K>(a2, a3));
    }
  } else if (steps > 0) {
    acc = tl_reduce_load_step<K, A, S, Aligned>(row);
    for (int s = 1; s < steps; ++s)
      acc = tl_reduce_combine<K>(
          acc, tl_reduce_load_step<K, A, S, Aligned>(row + s * E));
  } else {
    return tl_reduce_load_tail<K, A, S>(row, rem);
  }
  if (rem > 0)
    acc = tl_reduce_combine<K>(
        acc, tl_reduce_load_tail<K, A, S>(row + steps * E, rem));
  return acc;
}

// ---------------------------------------------------------------------------
// The transpose tree.
// ---------------------------------------------------------------------------

// Registers holding rows [0, n) and [n, 2n), each row in a run of g lanes,
// into one register holding rows [0, 2n) in runs of g / 2 lanes.
template <int K, typename A>
TL_DEVICE tl_hvx_reg<A> tl_reduce_merge(tl_hvx_reg<A> lo, tl_hvx_reg<A> hi) {
  HVX_VectorPair d = Q6_W_vdeal_VVR(tl_hvx_bitcast<HVX_Vector>(hi),
                                    tl_hvx_bitcast<HVX_Vector>(lo),
                                    -static_cast<int>(sizeof(A)));
  return tl_reduce_combine<K>(tl_hvx_bitcast<tl_hvx_reg<A>>(Q6_V_lo_W(d)),
                              tl_hvx_bitcast<tl_hvx_reg<A>>(Q6_V_hi_W(d)));
}

// Rows [i0, i0 + N) of a block, N a power of two; rows from n on are padding.
template <int K, typename A, typename S, bool Aligned, int N>
TL_DEVICE tl_hvx_reg<A> tl_reduce_tree(const S *src, int src_stride, int cols,
                                       int i0, int n) {
  if constexpr (N == 1) {
    if (i0 >= n)
      return tl_reduce_identity<K, A>();
    return tl_reduce_row<K, A, S, Aligned>(src + i0 * src_stride, cols);
  } else {
    return tl_reduce_merge<K, A>(
        tl_reduce_tree<K, A, S, Aligned, N / 2>(src, src_stride, cols, i0, n),
        tl_reduce_tree<K, A, S, Aligned, N / 2>(src, src_stride, cols,
                                                i0 + N / 2, n));
  }
}

// A tree over the registers part[i0, i0 + M), M a power of two.
template <int K, typename A, int M>
TL_DEVICE tl_hvx_reg<A> tl_reduce_merge_all(const tl_hvx_reg<A> *part, int i0) {
  if constexpr (M == 1)
    return part[i0];
  else
    return tl_reduce_merge<K, A>(
        tl_reduce_merge_all<K, A, M / 2>(part, i0),
        tl_reduce_merge_all<K, A, M / 2>(part, i0 + M / 2));
}

// Rows [0, N) of a block, N a power of two, rows from n on padding. Rows of
// one or two whole steps all inline into one tree. Other rows run in a loop
// over groups of four, whose trees meet in a tree of the groups, so the code
// holds four row bodies whatever N is: 64 inlined rows with tails spill to a
// 17 KB stack frame, past what a FastRPC thread's stack holds.
template <int K, typename A, typename S, bool Aligned, int N>
TL_DEVICE tl_hvx_reg<A> tl_reduce_rows_of(const S *src, int src_stride,
                                          int cols, int n) {
  constexpr int G = 4;
  constexpr int E = tl_reduce_step<A, S>;
  if constexpr (N > G) {
    if (cols % E != 0 || cols > 2 * E) {
      tl_hvx_reg<A> part[N / G];
#pragma clang loop unroll(disable)
      for (int g = 0; g < N / G; ++g)
        part[g] = tl_reduce_tree<K, A, S, Aligned, G>(
            src + g * G * src_stride, src_stride, cols, 0, n - g * G);
      return tl_reduce_merge_all<K, A, N / G>(part, 0);
    }
  }
  return tl_reduce_tree<K, A, S, Aligned, N>(src, src_stride, cols, 0, n);
}

// The results of rows [0, n), 0 < n <= N, in lanes [0, n): a tree over the
// smallest power of two that holds n rows, then folds of each row's run.
template <int K, typename A, typename S, bool Aligned, int N>
TL_DEVICE tl_hvx_reg<A> tl_reduce_block(const S *src, int src_stride, int cols,
                                        int n) {
  if constexpr (N > 1) {
    if (n <= N / 2)
      return tl_reduce_block<K, A, S, Aligned, N / 2>(src, src_stride, cols, n);
  }
  tl_hvx_reg<A> v =
      tl_reduce_rows_of<K, A, S, Aligned, N>(src, src_stride, cols, n);
#pragma clang loop unroll(full)
  for (int g = tl_hvx_lanes<A> / N; g > 1; g /= 2)
    v = tl_reduce_merge<K, A>(v, v);
  return v;
}

// Writes the results of n rows, lanes [0, n) of `v`, to dst[i * dst_stride],
// combined with the values already there unless `clear`.
template <int K, typename A, typename D>
TL_DEVICE void tl_reduce_store(D *dst, int dst_stride, tl_hvx_reg<A> v, int n,
                               bool clear) {
  constexpr int L = tl_hvx_lanes<A>;
  if (dst_stride != 1) {
    // Scalars combine in fp32 when A is fp16 (exact for max and min).
    using C = std::conditional_t<std::is_same_v<A, half>, float, A>;
    A lanes[L] __attribute__((aligned(128)));
    __builtin_memcpy(lanes, &v, 128);
    for (int i = 0; i < n; ++i) {
      C x = static_cast<C>(lanes[i]);
      if (!clear)
        x = tl_reduce_combine<K>(static_cast<C>(dst[i * dst_stride]), x);
      dst[i * dst_stride] = static_cast<D>(x);
    }
    return;
  }
  // L lanes of D: one register, half of one, or two.
  typedef tl_hvx_vec<D, L> out_t;
  constexpr int out_bytes = static_cast<int>(sizeof(out_t));
  const int bytes = n * static_cast<int>(sizeof(D));
  if (!clear) {
    out_t old{};
#pragma clang loop unroll(full)
    for (int b = 0; b < out_bytes; b += 128) {
      if (bytes > b) {
        HVX_Vector part =
            tl_hvx_load_bytes(reinterpret_cast<const char *>(dst) + b,
                              bytes - b < 128 ? bytes - b : 128);
        __builtin_memcpy(reinterpret_cast<char *>(&old) + b, &part,
                         out_bytes - b < 128 ? out_bytes - b : 128);
      }
    }
    const vec_type<D, L> previous(old);
    v = tl_reduce_combine<K>(v, vec_type<A, L>(previous).v);
  }
  const vec_type<A, L> value(v);
  out_t out = vec_type<D, L>(value).v;
#pragma clang loop unroll(full)
  for (int b = 0; b < out_bytes; b += 128) {
    if (bytes > b) {
      HVX_Vector part;
      __builtin_memcpy(&part, reinterpret_cast<const char *>(&out) + b,
                       out_bytes - b < 128 ? out_bytes - b : 128);
      tl_hvx_store_bytes(reinterpret_cast<char *>(dst) + b, part,
                         bytes - b < 128 ? bytes - b : 128);
    }
  }
}

// Reduces `rows` rows of `cols` elements, src[r * src_stride + c], into
// dst[r * dst_stride], accumulating in A. Combines with dst unless `clear`.
// Aligned: every row starts on a 128-byte boundary.
template <int K, typename A, bool Aligned, typename D, typename S>
TL_DEVICE void tl_hvx_reduce_rows(D *dst, const S *src, int rows, int cols,
                                  int src_stride, int dst_stride, bool clear) {
  constexpr int L = tl_hvx_lanes<A>;
  int blocks = rows / L;
  for (int b = 0; b < blocks; ++b) {
    tl_hvx_reg<A> v = tl_reduce_rows_of<K, A, S, Aligned, L>(
        src + b * L * src_stride, src_stride, cols, L);
    tl_reduce_store<K, A>(dst + b * L * dst_stride, dst_stride, v, L, clear);
  }
  int n = rows - blocks * L;
  if (n > 0) {
    tl_hvx_reg<A> v = tl_reduce_block<K, A, S, Aligned, L>(
        src + blocks * L * src_stride, src_stride, cols, n);
    tl_reduce_store<K, A>(dst + blocks * L * dst_stride, dst_stride, v, n,
                          clear);
  }
}

// A panel register holds four K bytes per row. vrmpy accumulates them into
// 32 independent row sums. Paired panels alternate at 32-column boundaries.
//
// Every sum multiplies unsigned bytes by the scalar 0x01010101: on v79 the
// simulator issues vrmpy(Vb,Vb) at half the rate of vrmpy(Vub,Rub). A signed
// byte x enters as the unsigned byte x ^ 0x80 = x + 128, and the sum drops the
// 128 * cols extra at the end (tl_panel_sum_bias). The non-saturating
// magnitude of -128 is the unsigned byte 0x80.
template <typename T>
TL_DEVICE HVX_Vector tl_panel_sum_accumulate(HVX_Vector sum, HVX_Vector bytes,
                                             bool absolute) {
  if constexpr (std::is_signed_v<T>)
    bytes = absolute ? Q6_Vb_vabs_Vb(bytes)
                     : Q6_V_vxor_VV(bytes, Q6_Vb_vsplat_R(0x80));
  return Q6_Vuw_vrmpyacc_VuwVubRub(sum, bytes, 0x01010101);
}

// One register of a map's stored panel, accumulated as it is produced
// (FusePanelSumsIntoMaps): the int32 row sums of its 32 rows.
template <typename T>
TL_DEVICE vec_type<int32_t, 32>
tl_panel_sum_accumulate(const vec_type<int32_t, 32> &sum,
                        const vec_type<T, 128> &bytes, bool absolute) {
  static_assert(sizeof(T) == 1);
  HVX_Vector s, b;
  __builtin_memcpy(&s, &sum, 128);
  __builtin_memcpy(&b, &bytes, 128);
  s = tl_panel_sum_accumulate<T>(s, b, absolute);
  vec_type<int32_t, 32> out;
  __builtin_memcpy(&out, &s, 128);
  return out;
}

template <typename T>
TL_DEVICE HVX_Vector tl_panel_sum_bias(HVX_Vector sum, int cols,
                                       bool absolute) {
  if constexpr (std::is_signed_v<T>)
    if (!absolute)
      return Q6_Vw_vsub_VwVw(sum, Q6_V_vsplat_R(128 * cols));
  return sum;
}

// Up to two sums of one matrix in a single pass over it (Count = 1 or 2):
// each register is loaded once for both accumulator chains.
template <bool Paired, int Count, typename T>
TL_DEVICE void tl_panel_sums(int32_t *const dst[Count], const T *src, int rows,
                             int cols, const bool clear[Count],
                             const bool absolute[Count]) {
  for (int panel = 0; panel < rows / 32; ++panel) {
    int registers = cols / 4;
    int offset = Paired ? (panel / 2) * (2 * registers) + (panel % 2) * 8
                        : panel * registers;
    const auto *v = reinterpret_cast<const HVX_Vector *>(src) + offset;
    // Separate accumulator chains: four for one sum, two each for two.
    constexpr int C = 4 / Count;
    HVX_Vector acc[Count][C];
#pragma clang loop unroll(full)
    for (int s = 0; s < Count; ++s) {
#pragma clang loop unroll(full)
      for (int c = 0; c < C; ++c)
        acc[s][c] = Q6_V_vzero();
      if (!clear[s])
        acc[s][0] = tl_hvx_loadu(dst[s] + panel * 32);
    }
    // Eight consecutive registers form one 32-column tile. Skip the other
    // panel's tile in paired storage.
    int block = 0;
    for (; block + 8 <= registers; block += 8) {
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; ++j) {
        HVX_Vector x = v[(Paired ? 2 * block : block) + j];
#pragma clang loop unroll(full)
        for (int s = 0; s < Count; ++s)
          acc[s][j % C] =
              tl_panel_sum_accumulate<T>(acc[s][j % C], x, absolute[s]);
      }
    }
    if constexpr (!Paired) {
      for (; block < registers; ++block)
#pragma clang loop unroll(full)
        for (int s = 0; s < Count; ++s)
          acc[s][0] =
              tl_panel_sum_accumulate<T>(acc[s][0], v[block], absolute[s]);
    }
#pragma clang loop unroll(full)
    for (int s = 0; s < Count; ++s) {
      HVX_Vector sum = acc[s][0];
#pragma clang loop unroll(full)
      for (int c = 1; c < C; ++c)
        sum = Q6_Vw_vadd_VwVw(sum, acc[s][c]);
      tl_hvx_storeu(dst[s] + panel * 32,
                    tl_panel_sum_bias<T>(sum, cols, absolute[s]));
    }
  }
}

template <bool Paired, typename T>
TL_DEVICE void tl_panel_sum(int32_t *dst, const T *src, int rows, int cols,
                            bool clear, bool absolute = false) {
  int32_t *const d[1] = {dst};
  const bool c[1] = {clear}, a[1] = {absolute};
  tl_panel_sums<Paired, 1>(d, src, rows, cols, c, a);
}

// Two reductions of the same matrix (FusePanelSums): dst then dst2.
template <bool Paired, typename T>
TL_DEVICE void tl_panel_sum(int32_t *dst, const T *src, int rows, int cols,
                            bool clear, bool absolute, int32_t *dst2,
                            bool clear2, bool absolute2) {
  int32_t *const d[2] = {dst, dst2};
  const bool c[2] = {clear, clear2}, a[2] = {absolute, absolute2};
  tl_panel_sums<Paired, 2>(d, src, rows, cols, c, a);
}
