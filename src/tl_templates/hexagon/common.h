#pragma once
// Common header for tilelang-generated Hexagon cDSP kernels.
//
// Generated kernels are compiled as C++ by hexagon-clang++ from the Hexagon
// SDK.  This header is kept SDK-light: it only provides the scalar/vector type
// vocabulary the codegen emits.  HMX/HVX/VTCM helpers (which pull in SDK and
// intrinsic headers) live in sibling headers included on demand by kernels that
// use those features.
#ifdef __HVX__
#include <hexagon_types.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

// Hexagon has a native IEEE half type; back the codegen's `half` with it so no
// software emulation is needed on device.
using half = __fp16;

// Kernel status ABI.  A tilelang Hexagon kernel entry returns int32_t — 0 on
// success, nonzero on an unrecoverable device condition.  The FastRPC skel maps
// nonzero to an error status (tl_hexagon_run_kernel in
// runtime/fastrpc.py), so the host's run() raises instead of silently returning
// unwritten/partial output.  The codegen emits these codes into the
// kernel/worker source.
#define TL_OK 0
#define TL_ERR_VTCM                                                            \
  1 // VTCM region unavailable / no worker region fits the grant
#define TL_ERR_HMX 2 // HMX could not be enabled for a worker thread
#define TL_ERR_DMA 3 // User-DMA submission or completion failed
#define TL_ERR_GRID                                                            \
  4 // T.sync_grid: fewer worker threads started than the grid has programs
#define TL_ERR_RESOURCE 5 // Compute resource ownership or lifecycle failed

#ifndef TL_DEVICE
#define TL_DEVICE static inline __attribute__((always_inline))
#endif

// Generic v73/v75 arithmetic must not round through Qfloat. Apply the feature
// only to generated function scopes that evaluate floating operations;
// pure transfer/HMX scopes keep their helper policy.
// The tested SM8750 v79 cDSP does not execute these instructions correctly.
// Vector wrappers must inline across this feature boundary rather than become
// Qfloat callees.
#if defined(__HVX__) && (__HVX_ARCH__ == 73 || __HVX_ARCH__ == 75) &&          \
    __HVX_LENGTH__ == 128
#define TL_HEXAGON_IEEE_ARITHMETIC __attribute__((target("hvx-ieee-fp")))
#define TL_HEXAGON_VECTOR_INLINE __attribute__((always_inline))
#else
#define TL_HEXAGON_IEEE_ARITHMETIC
#define TL_HEXAGON_VECTOR_INLINE
#endif

#if defined(__HVX__) && __HVX_ARCH__ >= 73 && __HVX_ARCH__ <= 79 &&            \
    __HVX_LENGTH__ == 128
#include <tl_templates/hexagon/hvx_convert.h>
#endif

// Fixed-width vector vocabulary backing the `floatN`/`halfN`/`intN` spellings
// the C codegen emits (e.g. `*(float4*)(ptr + off)`, `(half4)(x)`, `a * b`).
//
// Backed by a NATIVE clang ext_vector so element-wise ARITHMETIC lowers to real
// HVX ops (vand/vlsr/vmpy/…) instead of scalar loops — a DSL dequant like
// `(int16)(q & 0xF) - 8) * s` becomes native vector `&`/`-`/`*` that
// hexagon-clang++ maps onto HVX.
//
// A vec_type keeps the ext_vector's natural alignment, 128 bytes for a whole
// HVX register, so the codegen's reinterpret loads and stores
// (`*(halfN*)(ptr + off)`) compile to aligned vmem, which ignores the low
// address bits. The codegen prints them only for offsets it proves multiples
// of that alignment, from 128-byte-aligned bases: the VTCM arena's buffers,
// DDR tensors and the stack arrays the codegen aligns. Other vector accesses
// print as tl_hvx_vec_loadu / tl_hvx_vec_storeu (hvx_lanes.h), vmemu.
// `may_alias` makes those accesses legal next to scalar ones on the same array:
// a loop the vectorizer leaves scalar writes `a[i]`, and the next statement may
// read `*(half64*)a`, which strict aliasing would let the compiler reorder.
// The lane type of a comparison of T lanes: a signed integer of T's width,
// all ones where the comparison holds. The codegen prints vector bools as such
// masks (e.g. `a < b`, `!m`, `m && n`) and selects on them (tl_vec_select).
template <int Bytes> struct tl_mask_lane;
template <> struct tl_mask_lane<1> {
  using type = int8_t;
};
template <> struct tl_mask_lane<2> {
  using type = int16_t;
};
template <> struct tl_mask_lane<4> {
  using type = int32_t;
};
template <> struct tl_mask_lane<8> {
  using type = int64_t;
};

// The pointer of a buffer that shares no memory with the others a function
// reaches (MarkExclusiveBuffers, and a worker's kernel arguments), which LLVM
// then treats as its own allocation: noalias by `malloc`, and opaque, as the
// asm hides that it returns its argument. Two such objects never alias, however
// their pointers are used, so that loops that read one buffer and write another
// can overlap their iterations in the software pipeliner.
__attribute__((noinline, malloc)) static void *tl_exclusive(void *p) {
  asm volatile("" : "+r"(p));
  return p;
}

// Lets `p` escape: LLVM then assumes that any call reads and writes through it,
// so that a program's syncs, DMA and HMX calls order the accesses to a buffer
// that other workers or the caller also reach.
TL_DEVICE void tl_escape(const void *p) {
  asm volatile("" : : "r"(p) : "memory");
}

// Hides a register or register pair of lanes from the optimizer at no cost.
// LLVM folds a symmetric range check of float lanes (x > -c && x < c), or a
// select that negates the negative ones, into llvm.fabs, which hexagon-clang
// 19 scalarizes for HVX vectors: 128 libcalls for 64 fp16 lanes. A comparison
// of hidden lanes matches neither pattern.
template <typename V> TL_DEVICE V tl_vec_opaque(V v) {
  // "v" is an HVX register, or a register pair for 256 bytes.
  if constexpr (sizeof(V) == 128 || sizeof(V) == 256)
    __asm__("" : "+v"(v));
  return v;
}

// fp32 lanes from integer lanes by the signed conversion instruction, a
// register at a time. LLVM turns the conversion of lanes it proves non-negative
// (a loop index, a zero-extension) into an unsigned one, which hexagon-clang 19
// lowers to IEEE fp adds although -mhvx-ieee-fp is off: the backend fails
// ("V6_vadd_sf_sf"), or the lanes read 0 on the cDSP. Integers of at most 32
// bits but uint32 widen exactly to int32 first.
#if defined(__HVX__) && __HVX_ARCH__ >= 73 && __HVX_LENGTH__ == 128
template <typename T, typename U, int N>
constexpr bool tl_vec_converts_by_vconv =
    std::is_same_v<T, float> && std::is_integral_v<U> && sizeof(U) <= 4 &&
    !std::is_same_v<U, uint32_t> && N % 32 == 0;

template <int N>
inline __attribute__((always_inline)) void tl_vec_vconv_sf_w(void *out,
                                                             const void *in) {
  typedef int words __attribute__((__vector_size__(128)));
#pragma clang loop unroll(full)
  for (int i = 0; i < N / 32; ++i) {
    words x;
    __builtin_memcpy(&x, static_cast<const char *>(in) + 128 * i, 128);
    x = __builtin_HEXAGON_V6_vconv_sf_w_128B(x);
    __builtin_memcpy(static_cast<char *>(out) + 128 * i, &x, 128);
  }
}
#else
template <typename T, typename U, int N>
constexpr bool tl_vec_converts_by_vconv = false;

template <int N> inline void tl_vec_vconv_sf_w(void *, const void *) {}
#endif

template <typename T, int N> struct __attribute__((may_alias)) vec_type {
  typedef T nat_t __attribute__((ext_vector_type(N)));
  using mask_t = vec_type<typename tl_mask_lane<sizeof(T)>::type, N>;
  static constexpr bool is_float =
      std::is_same_v<T, half> || std::is_floating_point_v<T>;
  nat_t v;
  vec_type() = default;
  // Express copies as native vector loads/stores. The implicit aggregate copy
  // becomes llvm.memcpy (and an out-of-line 128-byte memcpy on Hexagon), even
  // for a full-register T.copy between VTCM and DDR.
  TL_HEXAGON_VECTOR_INLINE vec_type(const vec_type &o) : v(o.v) {}
  TL_HEXAGON_VECTOR_INLINE vec_type &operator=(const vec_type &o) {
    v = o.v;
    return *this;
  }
  TL_HEXAGON_VECTOR_INLINE vec_type(nat_t n) : v(n) {}
  // Broadcast ctor.  const-ref because __fp16 is not a valid by-value parameter
  // type on Hexagon.  `(nat_t)scalar` is clang's ext_vector splat.
  TL_HEXAGON_VECTOR_INLINE explicit vec_type(const T &s) { v = (nat_t)s; }
  // Converting ctor for vector casts, e.g. (half4)float4_value when storing an
  // fp32 accumulator back as fp16 — a lane-wise numeric convert.
  // Keep wide conversions in the caller: an outlined aggregate constructor
  // makes clang copy each input and result through out-of-line memcpy calls.
  template <typename U>
  __attribute__((always_inline)) explicit vec_type(const vec_type<U, N> &o) {
    if constexpr (tl_vec_converts_by_vconv<T, U, N>) {
      typedef int32_t wide_t __attribute__((ext_vector_type(N)));
      wide_t w = __builtin_convertvector(o.v, wide_t);
      tl_vec_vconv_sf_w<N>(&v, &w);
#if defined(__HVX__) && __HVX_ARCH__ >= 73 && __HVX_LENGTH__ == 128
    } else if constexpr (std::is_same_v<T, float> &&
                         std::is_same_v<U, uint32_t> &&
                         (N == 16 || N % 32 == 0)) {
      // Clang 19 rounds twice or hangs. Halve high-bit words with a
      // sticky bit to preserve ties, then double exactly via the exponent.
      auto high = o.v >> 31;
      auto scaled = (o.v >> high) | (o.v & high);
      constexpr int lanes = N == 16 ? 32 : N;
      typedef int32_t words __attribute__((ext_vector_type(lanes)));
      words w{};
      __builtin_memcpy(&w, &scaled, sizeof(scaled));
      tl_vec_vconv_sf_w<lanes>(&w, &w);
      __builtin_memcpy(&scaled, &w, sizeof(scaled));
      v = __builtin_bit_cast(nat_t, scaled + (high << 23));
    } else if constexpr (std::is_same_v<T, half> && std::is_integral_v<U> &&
                         sizeof(U) == 1 && N % 128 == 0) {
      // Clang 19 interleaves byte lanes. All byte values fit in int16.
      v = vec_type<half, N>(vec_type<int16_t, N>(o)).v;
    } else if constexpr (std::is_same_v<T, half> &&
                         ((std::is_integral_v<U> && sizeof(U) == 4 &&
                           N % 32 == 0) ||
                          (std::is_same_v<U, uint16_t> && N % 128 == 0))) {
      // Clang 19 swaps registers or hangs. Float represents every
      // integer up to the half overflow threshold exactly.
      v = vec_type<half, N>(vec_type<float, N>(o)).v;
    } else if constexpr (((std::is_same_v<U, float> &&
                           std::is_same_v<T, int32_t>) ||
                          (std::is_same_v<U, half> &&
                           std::is_same_v<T, int16_t>) ||
                          (std::is_same_v<U, int16_t> &&
                           std::is_same_v<T, half>)) &&
                         N * sizeof(T) % 128 == 0) {
      // Signed floating-to-integer vconv truncates toward zero. The reverse
      // halfword conversion rounds to nearest even.
#pragma clang loop unroll(full)
      for (int i = 0; i < N * sizeof(T) / 128; ++i) {
        HVX_Vector in;
        __builtin_memcpy(&in, reinterpret_cast<const char *>(&o.v) + 128 * i,
                         128);
        HVX_Vector out;
        if constexpr (std::is_same_v<U, float>)
          out = Q6_Vw_equals_Vsf(in);
        else if constexpr (std::is_same_v<T, int16_t>)
          out = Q6_Vh_equals_Vhf(in);
        else
          out = Q6_Vhf_equals_Vh(in);
        __builtin_memcpy(reinterpret_cast<char *>(&v) + 128 * i, &out, 128);
      }
    } else if constexpr (std::is_same_v<U, float> &&
                         std::is_same_v<T, int16_t> && N % 64 == 0) {
      // Truncate two registers of fp32 to int32 words and keep their low
      // halfwords: the value of every fp32 whose truncation fits int16.
#pragma clang loop unroll(full)
      for (int i = 0; i < N / 64; ++i) {
        HVX_Vector in[2];
        __builtin_memcpy(in, reinterpret_cast<const char *>(&o.v) + 256 * i,
                         256);
        HVX_Vector out =
            Q6_Vh_vpacke_VwVw(Q6_Vw_equals_Vsf(in[1]), Q6_Vw_equals_Vsf(in[0]));
        __builtin_memcpy(reinterpret_cast<char *>(&v) + 128 * i, &out, 128);
      }
#endif
#if defined(__HVX__) && (__HVX_ARCH__ == 73 || __HVX_ARCH__ == 75) &&          \
    __HVX_LENGTH__ == 128
    } else if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool> &&
                         std::is_same_v<U, half>) {
      // For other integer types and widths the generic IEEE conversion can
      // round. Decode the half magnitude in 16-bit lanes and widen the integer
      // result. The defined domain is finite values whose truncation fits T.
      typedef uint16_t words __attribute__((ext_vector_type(N)));
      words bits;
      __builtin_memcpy(&bits, &o.v, sizeof(bits));
      words magnitude;
      if constexpr (N % 64 == 0) {
#pragma clang loop unroll(full)
        for (int i = 0; i < N / 64; ++i) {
          HVX_Vector part;
          __builtin_memcpy(
              &part, reinterpret_cast<const char *>(&bits) + i * 128, 128);
          part = tl_hvx_trunc_half_magnitude(part);
          __builtin_memcpy(reinterpret_cast<char *>(&magnitude) + i * 128,
                           &part, 128);
        }
      } else {
        words exponent = (bits >> 10) & words(31);
        words shift = words(30) - exponent;
        shift = shift > words(15) ? words(15) : shift;
        // (1024 + fraction) * 2^(exponent - 25), with a fixed left shift
        // keeping all finite half magnitudes in one unsigned 16-bit lane.
        magnitude = (((bits & words(1023)) << 5) | words(0x8000)) >> shift;
        magnitude = exponent < words(15) ? words(0) : magnitude;
      }
      words sign = bits >> 15;
      if constexpr (sizeof(T) <= 2) {
        words value = (magnitude ^ (words(0) - sign)) + sign;
        if constexpr (std::is_signed_v<T>) {
          typedef int16_t signed_words __attribute__((ext_vector_type(N)));
          signed_words signed_value;
          __builtin_memcpy(&signed_value, &value, sizeof(value));
          v = __builtin_convertvector(signed_value, nat_t);
        } else {
          v = __builtin_convertvector(value, nat_t);
        }
      } else {
        typedef int32_t wide_words __attribute__((ext_vector_type(N)));
        wide_words value = __builtin_convertvector(magnitude, wide_words);
        wide_words negative = __builtin_convertvector(sign, wide_words);
        value = (value ^ -negative) + negative;
        v = __builtin_convertvector(value, nat_t);
      }
#endif
#if defined(__HVX__) && __HVX_ARCH__ >= 73 && __HVX_ARCH__ < 79 &&             \
    __HVX_LENGTH__ == 128
    } else if constexpr (N >= 32 && tl_hvx_ieee_half_cast<T, U>) {
      // Smaller vectors use exact scalar casts. HVX qfloat casts need the
      // integer IEEE conversion even when native IEEE arithmetic is enabled.
      tl_hvx_convert_vector<T, U, N>(&v, &o.v);
#elif defined(__HVX__) && __HVX_ARCH__ == 79 && __HVX_LENGTH__ == 128
    } else if constexpr (N == 32 && std::is_same_v<T, float> &&
                         std::is_same_v<U, half>) {
      // A half register has only 32 live lanes here. Clang 19 can fold the
      // widening into a following multiply and select the unused half of
      // the shuffled product. Put the live lanes in the even positions and
      // convert before any arithmetic on the result.
      HVX_Vector h{};
      __builtin_memcpy(&h, &o.v, sizeof(o.v));
      HVX_Vector even = Q6_Vh_vshuff_Vh(h);
      HVX_Vector result = Q6_V_lo_W(tl_hvx_convert_hf_to_sf(even));
      __builtin_memcpy(&v, &result, sizeof(v));
#endif
    } else {
      v = __builtin_convertvector(o.v, nat_t);
    }
  }
  // Element-wise operators -> native (HVX) vector ops.  Members are
  // instantiated lazily, so bit-ops on float aggregates (never emitted) never
  // get type-checked.
#define TL_VEC_BINOP(op)                                                       \
  TL_HEXAGON_VECTOR_INLINE vec_type operator op(const vec_type &o) const {     \
    return vec_type(v op o.v);                                                 \
  }
  TL_VEC_BINOP(+)
  TL_VEC_BINOP(-)
  TL_HEXAGON_VECTOR_INLINE vec_type operator*(const vec_type &o) const {
#if defined(__HVX__) && __HVX_LENGTH__ == 128
    // Lane-wise 16-bit products retain the low half. The native vector
    // operator widens to words and shuffles the halves back into order.
    if constexpr (std::is_integral_v<T> && sizeof(T) == 2 && N % 64 == 0) {
      vec_type out;
#pragma clang loop unroll(full)
      for (int i = 0; i < N / 64; ++i) {
        HVX_Vector a, b;
        __builtin_memcpy(&a, reinterpret_cast<const char *>(&v) + i * 128, 128);
        __builtin_memcpy(&b, reinterpret_cast<const char *>(&o.v) + i * 128,
                         128);
        HVX_Vector product = Q6_Vh_vmpyi_VhVh(a, b);
        __builtin_memcpy(reinterpret_cast<char *>(&out.v) + i * 128, &product,
                         128);
      }
      return out;
    }
#endif
    return vec_type(v * o.v);
  }
  TL_VEC_BINOP(/)
  TL_VEC_BINOP(%)
  TL_VEC_BINOP(&)
  TL_VEC_BINOP(|)
  TL_VEC_BINOP(^)
  TL_VEC_BINOP(<<)
  TL_HEXAGON_VECTOR_INLINE vec_type operator>>(const vec_type &o) const {
#if defined(__HVX__) && __HVX_LENGTH__ == 128
    // Hexagon Clang 19 folds (x + y) >> 1 to a signed vavg even for
    // unsigned lanes. Keep the wrapping add and logical shift separate.
    if constexpr (std::is_unsigned_v<T> && sizeof(T) <= 4 &&
                  N * sizeof(T) % 128 == 0) {
      bool by_one = __builtin_reduce_and(o.v == (nat_t)1);
      if (__builtin_constant_p(by_one) && by_one) {
        vec_type out;
#pragma clang loop unroll(full)
        for (int i = 0; i < N * sizeof(T) / 128; ++i) {
          HVX_Vector x;
          __builtin_memcpy(&x, reinterpret_cast<const char *>(&v) + i * 128,
                           128);
          if constexpr (sizeof(T) == 1)
            x = Q6_Vub_vlsr_VubR(x, 1);
          else if constexpr (sizeof(T) == 2)
            x = Q6_Vuh_vlsr_VuhR(x, 1);
          else
            x = Q6_Vuw_vlsr_VuwR(x, 1);
          __builtin_memcpy(reinterpret_cast<char *>(&out.v) + i * 128, &x, 128);
        }
        return out;
      }
    }
#endif
    return vec_type(v >> o.v);
  }
#undef TL_VEC_BINOP
  TL_HEXAGON_VECTOR_INLINE vec_type operator-() const { return vec_type(-v); }
  TL_HEXAGON_VECTOR_INLINE vec_type operator~() const { return vec_type(~v); }
  // Comparisons and logical operators give lane masks. Masks of different
  // widths combine (`m && n` of fp32 and fp16 lanes) at the left one's width.
#define TL_VEC_CMPOP(op)                                                       \
  TL_HEXAGON_VECTOR_INLINE mask_t operator op(const vec_type &o) const {       \
    nat_t a = v;                                                               \
    if constexpr (is_float)                                                    \
      a = tl_vec_opaque(a);                                                    \
    return mask_t(__builtin_convertvector(a op o.v, typename mask_t::nat_t));  \
  }
  TL_VEC_CMPOP(==)
  TL_VEC_CMPOP(!=)
  TL_VEC_CMPOP(<)
  TL_VEC_CMPOP(<=)
  TL_VEC_CMPOP(>)
  TL_VEC_CMPOP(>=)
#undef TL_VEC_CMPOP
  TL_HEXAGON_VECTOR_INLINE mask_t operator!() const {
    return mask_t(__builtin_convertvector(!v, typename mask_t::nat_t));
  }
  template <typename U>
  TL_HEXAGON_VECTOR_INLINE mask_t operator&&(const vec_type<U, N> &o) const {
    using lanes_t = typename mask_t::nat_t;
    return mask_t(__builtin_convertvector(v != 0, lanes_t) &
                  __builtin_convertvector(o.v != 0, lanes_t));
  }
  template <typename U>
  TL_HEXAGON_VECTOR_INLINE mask_t operator||(const vec_type<U, N> &o) const {
    using lanes_t = typename mask_t::nat_t;
    return mask_t(__builtin_convertvector(v != 0, lanes_t) |
                  __builtin_convertvector(o.v != 0, lanes_t));
  }
};

// Widths up to 128 lanes: HVX is a 1024-bit vector, so one register holds 128
// int8 / 64 fp16 / 32 fp32.  The codegen's Hexagon vectorizer plans up to that.
#define TL_DEFINE_VEC(T)                                                       \
  using T##2 = vec_type<T, 2>;                                                 \
  using T##4 = vec_type<T, 4>;                                                 \
  using T##8 = vec_type<T, 8>;                                                 \
  using T##16 = vec_type<T, 16>;                                               \
  using T##32 = vec_type<T, 32>;                                               \
  using T##64 = vec_type<T, 64>;                                               \
  using T##128 = vec_type<T, 128>;

TL_DEFINE_VEC(float)
TL_DEFINE_VEC(half)
TL_DEFINE_VEC(double)
TL_DEFINE_VEC(int8_t)
TL_DEFINE_VEC(int16_t)
TL_DEFINE_VEC(int32_t)
TL_DEFINE_VEC(int64_t)
TL_DEFINE_VEC(uint8_t)
TL_DEFINE_VEC(uint16_t)
TL_DEFINE_VEC(uint32_t)
TL_DEFINE_VEC(uint64_t)

// Lane-wise select, which the codegen prints for a vector Select: a where
// `mask` (lanes of any integer width) is set, b elsewhere. One vcmp and one
// vmux on HVX.
template <typename M, typename T, int N>
TL_DEVICE vec_type<T, N> tl_vec_select(const vec_type<M, N> &mask,
                                       const vec_type<T, N> &a,
                                       const vec_type<T, N> &b) {
  using lanes_t = typename vec_type<T, N>::mask_t::nat_t;
  return vec_type<T, N>(__builtin_convertvector(mask.v, lanes_t) ? a.v : b.v);
}

// The lane indices 0, 1, ..., N - 1: a constant vector.
template <typename V, int... I>
TL_DEVICE V tl_vec_iota(std::integer_sequence<int, I...>) {
  return V{I...};
}

// Lanes base, base + stride, ..., which the codegen prints for a Ramp: a
// splat multiply-add of the constant lane indices.
template <typename T, int N>
TL_DEVICE vec_type<T, N> tl_vec_ramp(const T &base, const T &stride) {
  using nat_t = typename vec_type<T, N>::nat_t;
  return (nat_t)base +
         (nat_t)stride *
             tl_vec_iota<nat_t>(std::make_integer_sequence<int, N>());
}

// Vector min and max, which the codegen prints for vector Min/Max: one HVX
// vmin/vmax for every fp32, fp16 and integer lane type.
template <typename T, int N>
TL_DEVICE vec_type<T, N> tl_vec_min(const vec_type<T, N> &a,
                                    const vec_type<T, N> &b) {
  return __builtin_elementwise_min(a.v, b.v);
}
template <typename T, int N>
TL_DEVICE vec_type<T, N> tl_vec_max(const vec_type<T, N> &a,
                                    const vec_type<T, N> &b) {
  return __builtin_elementwise_max(a.v, b.v);
}

// Vector arithmetic generated even in kernels without math or memory helpers.
#if defined(__HVX__) && __HVX_LENGTH__ == 128
#include <tl_templates/hexagon/hvx_products.h>
#endif
