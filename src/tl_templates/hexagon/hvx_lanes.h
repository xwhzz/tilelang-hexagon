#pragma once
// Whole HVX registers at any address, parts of registers, and lane broadcasts.
//
// Included by hvx_math.h and hvx_reduce.h.
#include <hexagon_types.h>
#include <stdint.h>
#include <tl_templates/hexagon/common.h>

#ifndef TL_DEVICE
#define TL_DEVICE static inline __attribute__((always_inline))
#endif

// A whole register at any address: `aligned(1)` makes hexagon-clang emit the
// unaligned vmemu form, where a plain HVX_Vector access is an aligned vmem,
// which ignores the low address bits.
typedef HVX_Vector tl_hvx_uvector __attribute__((aligned(1)));
TL_DEVICE HVX_Vector tl_hvx_loadu(const void *p) {
  return *(const tl_hvx_uvector *)p;
}
TL_DEVICE void tl_hvx_storeu(void *p, HVX_Vector v) {
  *(tl_hvx_uvector *)p = v;
}

// A vector (vec_type) at any address, for the vector accesses the codegen
// cannot prove aligned: vmemu register by register, and for a part of a
// register only the aligned blocks that hold its bytes (defined below).
template <typename V> TL_DEVICE V tl_hvx_vec_loadu(const void *p);
template <typename V> TL_DEVICE void tl_hvx_vec_storeu(void *p, const V &v);

// A whole register at `p`: aligned vmem when the caller knows `p` is on a
// register boundary, else vmemu.
template <bool Aligned> TL_DEVICE HVX_Vector tl_hvx_load(const void *p) {
  if constexpr (Aligned)
    return *(const HVX_Vector *)p;
  else
    return tl_hvx_loadu(p);
}
template <bool Aligned> TL_DEVICE void tl_hvx_store(void *p, HVX_Vector v) {
  if constexpr (Aligned)
    *(HVX_Vector *)p = v;
  else
    tl_hvx_storeu(p, v);
}

// The register-aligned block that holds `p`, and p's offset in it. The block
// address is `p` minus the offset, not `p` with its low bits masked: LLVM then
// keeps the pointer's provenance, so it can tell the block from the stores of
// other buffers, reorder around them and hoist invariant loads.
TL_DEVICE int tl_hvx_block_offset(const void *p) {
  return static_cast<int>(reinterpret_cast<uintptr_t>(p) & 127);
}
TL_DEVICE const HVX_Vector *tl_hvx_block_of(const void *p) {
  return reinterpret_cast<const HVX_Vector *>(static_cast<const char *>(p) -
                                              tl_hvx_block_offset(p));
}

// The `nbytes` (1..128) bytes at `p` in the low bytes of a register; the other
// bytes are undefined. Reads only the aligned blocks that hold those bytes, so
// it never touches memory past them.
TL_DEVICE HVX_Vector tl_hvx_load_bytes(const void *p, int nbytes) {
  int off = tl_hvx_block_offset(p);
  const HVX_Vector *block = tl_hvx_block_of(p);
  HVX_Vector lo = block[0];
  HVX_Vector hi = off + nbytes > 128 ? block[1] : lo;
  return Q6_V_valign_VVR(hi, lo, off);
}

// Stores the low `nbytes` (1..128) bytes of `v` at `p`, leaving the bytes
// around them unchanged.
TL_DEVICE void tl_hvx_store_bytes(void *p, HVX_Vector v, int nbytes) {
  int off = tl_hvx_block_offset(p);
  HVX_Vector *block = const_cast<HVX_Vector *>(tl_hvx_block_of(p));
  // Byte i of v goes to byte off + i of the two blocks.
  HVX_Vector rotated = Q6_V_vror_VR(v, (128 - off) & 127);
  int end = off + nbytes;
  HVX_VectorPred first =
      Q6_Q_and_QQn(Q6_Q_vsetq2_R(end < 128 ? end : 128), Q6_Q_vsetq_R(off));
  Q6_vmem_QRIV(first, block, rotated);
  if (end > 128)
    Q6_vmem_QRIV(Q6_Q_vsetq_R(end - 128), block + 1, rotated);
}

template <typename V> TL_DEVICE V tl_hvx_vec_loadu(const void *p) {
  constexpr int S = static_cast<int>(sizeof(V));
  const char *src = static_cast<const char *>(p);
  V out;
#pragma clang loop unroll(full)
  for (int b = 0; b < S; b += 128) {
    int n = S - b < 128 ? S - b : 128;
    HVX_Vector v =
        n == 128 ? tl_hvx_loadu(src + b) : tl_hvx_load_bytes(src + b, n);
    __builtin_memcpy(reinterpret_cast<char *>(&out) + b, &v, n);
  }
  return out;
}

template <typename V> TL_DEVICE void tl_hvx_vec_storeu(void *p, const V &v) {
  constexpr int S = static_cast<int>(sizeof(V));
  char *dst = static_cast<char *>(p);
#pragma clang loop unroll(full)
  for (int b = 0; b < S; b += 128) {
    int n = S - b < 128 ? S - b : 128;
    HVX_Vector r = Q6_V_vzero();
    __builtin_memcpy(&r, reinterpret_cast<const char *>(&v) + b, n);
    if (n == 128)
      tl_hvx_storeu(dst + b, r);
    else
      tl_hvx_store_bytes(dst + b, r, n);
  }
}

// The `count` (0..N) elements at `p` in the low lanes of an N-lane vector of
// at most one register; the other lanes are undefined.
template <int N, typename T>
TL_DEVICE vec_type<T, N> tl_hvx_load_lanes(const T *p, int count) {
  static_assert(N * sizeof(T) <= 128, "one register at most");
  HVX_Vector v = count > 0
                     ? tl_hvx_load_bytes(p, count * static_cast<int>(sizeof(T)))
                     : Q6_V_vzero();
  vec_type<T, N> out;
  __builtin_memcpy(&out, &v, sizeof(out));
  return out;
}

// Write only the live prefix of a register. In particular, a short group
// need not own the bytes on either side of its last store.
template <typename T, int N>
TL_DEVICE void tl_hvx_store_lanes(T *p, const vec_type<T, N> &v, int count) {
  static_assert(N * sizeof(T) == 128, "one full register");
  HVX_Vector value;
  __builtin_memcpy(&value, &v.v, sizeof(value));
  tl_hvx_store_bytes(p, value, count * static_cast<int>(sizeof(T)));
}

// Duplicate adjacent lanes in the low part of a register twice or four
// times. The compiler can miscompile repeated indices in a Clang shuffle.
template <typename T, int N>
TL_DEVICE vec_type<T, N> tl_hvx_duplicate_lanes(const vec_type<T, N> &v,
                                                int copies) {
  static_assert(N * sizeof(T) == 128, "one full register");
  HVX_Vector value;
  __builtin_memcpy(&value, &v.v, sizeof(value));
  constexpr int lane = -static_cast<int>(sizeof(T));
  value = Q6_V_lo_W(Q6_W_vshuff_VVR(value, value, lane));
  if (copies == 4)
    value = Q6_V_lo_W(Q6_W_vshuff_VVR(value, value, lane));
  vec_type<T, N> out;
  __builtin_memcpy(&out.v, &value, sizeof(value));
  return out;
}

// Keep a permutation separate from the next one. Hexagon Clang 19 can
// drop live lanes when combining two partial interleaves.
template <typename T, int N>
TL_DEVICE vec_type<T, N> tl_hvx_keep_lanes(vec_type<T, N> value) {
  value.v = tl_vec_opaque(value.v);
  return value;
}
// The delta-network control that copies the low B bytes of a register over
// all of it: stage k of vdelta takes byte j from byte j ^ 2^k where bit k of
// control byte j is set, so clearing the bits below B copies byte j % B.
template <int B> TL_DEVICE HVX_Vector tl_hvx_replicate_control() {
  alignas(128) static const uint8_t control[128] = {
#define TL_C4(k)                                                               \
  (uint8_t)((k) & ~(B - 1) & 0x7f), (uint8_t)((k + 1) & ~(B - 1) & 0x7f),      \
      (uint8_t)((k + 2) & ~(B - 1) & 0x7f),                                    \
      (uint8_t)((k + 3) & ~(B - 1) & 0x7f)
#define TL_C16(k) TL_C4(k), TL_C4(k + 4), TL_C4(k + 8), TL_C4(k + 12)
#define TL_C64(k) TL_C16(k), TL_C16(k + 16), TL_C16(k + 32), TL_C16(k + 48)
      TL_C64(0), TL_C64(64)
#undef TL_C64
#undef TL_C16
#undef TL_C4
  };
  return *reinterpret_cast<const HVX_Vector *>(control);
}

// Lane group i of `x` (at most one register), the G lanes from lane i * G,
// repeated over an N-lane vector: a rotate brings the group to lane 0, and the
// delta network copies it over the register. G = 1 broadcasts lane i. The
// rotate is modulo the register: i past its last group wraps around.
template <int N, int G, typename T, int M>
TL_DEVICE vec_type<T, N> tl_hvx_broadcast_lane(const vec_type<T, M> &x, int i) {
  static_assert(M * sizeof(T) <= 128, "one register at most");
  constexpr int B = G * static_cast<int>(sizeof(T));
  constexpr int bytes = N * static_cast<int>(sizeof(T));
  HVX_Vector v;
  __builtin_memcpy(&v, &x, sizeof(x));
  v = Q6_V_vdelta_VV(Q6_V_vror_VR(v, i * B), tl_hvx_replicate_control<B>());
  vec_type<T, N> out;
#pragma clang loop unroll(full)
  for (int b = 0; b < bytes; b += 128)
    __builtin_memcpy(reinterpret_cast<char *>(&out) + b, &v,
                     bytes - b < 128 ? bytes - b : 128);
  return out;
}

// The B bytes at p (a power of two of at most one register) in the low bytes
// of a register. Aligned: p is a multiple of B, so the window lies in one
// aligned block, which one load and a rotate bring down without a branch.
template <int B, bool Aligned>
TL_DEVICE HVX_Vector tl_hvx_load_window(const void *p) {
  static_assert((B & (B - 1)) == 0 && B <= 128, "at most one register");
  if constexpr (Aligned) {
    return Q6_V_vror_VR(*tl_hvx_block_of(p), tl_hvx_block_offset(p));
  } else {
    return tl_hvx_load_bytes(p, B);
  }
}

// An N-lane vector (at most two registers) of the P elements at p, repeated:
// lane l is p[l % P]. The window, P * sizeof(T) bytes, is a power of two of at
// most one register.
template <int P, int N, bool Aligned, typename T>
TL_DEVICE vec_type<T, N> tl_hvx_load_replicate(const T *p) {
  constexpr int B = P * static_cast<int>(sizeof(T));
  constexpr int bytes = N * static_cast<int>(sizeof(T));
  static_assert(bytes <= 256, "two registers at most");
  // Not inside the intrinsic: it is a macro, and the template arguments'
  // comma would split its arguments.
  HVX_Vector window = tl_hvx_load_window<B, Aligned>(p);
  HVX_Vector v = Q6_V_vdelta_VV(window, tl_hvx_replicate_control<B>());
  vec_type<T, N> out;
#pragma clang loop unroll(full)
  for (int b = 0; b < bytes; b += 128)
    __builtin_memcpy(reinterpret_cast<char *>(&out) + b, &v,
                     bytes - b < 128 ? bytes - b : 128);
  return out;
}

// 128 halfword lanes, each element repeated an even number of times: the
// even and the odd lanes hold the same 64 values, `dealt`, the register before
// the last shuffle. The dealt-order operations (tl_hvx_dealt_h128) use it for
// both halves; everything else sees the logical vec_type.
struct tl_hvx_repeat_h128 : vec_type<int16_t, 128> {
  HVX_Vector dealt;
};

template <int K, int N, typename T> struct tl_hvx_repeat_type {
  using type = vec_type<T, N>;
};
template <int K> struct tl_hvx_repeat_type<K, 128, int16_t> {
  using type = std::conditional_t<K % 2 == 0, tl_hvx_repeat_h128,
                                  vec_type<int16_t, 128>>;
};

// An N-lane vector of the N / K elements at p, each
// repeated K times: lane l is p[l / K]. Shuffling a register with itself
// repeats each of its chunks twice, so log2(K) shuffles repeat each element
// K times.
template <int K, int N, bool Aligned, typename T>
TL_DEVICE typename tl_hvx_repeat_type<K, N, T>::type
tl_hvx_load_repeat(const T *p) {
  constexpr int B = static_cast<int>(sizeof(T));
  static_assert(K >= 2 && (K & (K - 1)) == 0 && N % K == 0 &&
                    (N * B <= 256 || (N * B == 512 && K == 4)),
                "the repeated window must fit its register shuffles");
  HVX_Vector v = tl_hvx_load_window<N / K * B, Aligned>(p);
  if constexpr (N * B == 512) {
    HVX_VectorPair twice = Q6_W_vshuff_VVR(v, v, -B);
    HVX_Vector low = Q6_V_lo_W(twice), high = Q6_V_hi_W(twice);
    HVX_VectorPair parts[2] = {Q6_W_vshuff_VVR(low, low, -2 * B),
                               Q6_W_vshuff_VVR(high, high, -2 * B)};
    vec_type<T, N> out;
    __builtin_memcpy(&out, parts, sizeof(out));
    return out;
  } else {
    HVX_VectorPair w;
    HVX_Vector last = v;
#pragma clang loop unroll(full)
    for (int chunk = B; chunk < K * B; chunk *= 2) {
      last = v;
      w = Q6_W_vshuff_VVR(v, v, -chunk);
      v = Q6_V_lo_W(w);
    }
    typename tl_hvx_repeat_type<K, N, T>::type out;
    __builtin_memcpy(&out, &w, N * B);
    if constexpr (std::is_same_v<decltype(out), tl_hvx_repeat_h128>)
      out.dealt = last;
    return out;
  }
}

// Scalar reads also handle the high nibble of an odd logical index.
template <typename T, typename Index>
TL_DEVICE T tl_load_nibble(const T *data, Index i) {
  int n = (static_cast<uint8_t>(data[i / 2]) >> (4 * (i & 1))) & 15;
  if constexpr (std::is_signed_v<T>)
    n = (n ^ 8) - 8;
  return static_cast<T>(n);
}

template <int N, typename T>
TL_DEVICE vec_type<T, N> tl_hvx_unpack4(const vec_type<T, N / 2> &packed) {
  HVX_Vector x = Q6_V_vzero();
  __builtin_memcpy(&x, &packed, N / 2);
  HVX_Vector mask = Q6_Vb_vsplat_R(15);
  HVX_Vector lo = Q6_V_vand_VV(x, mask);
  HVX_Vector hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 4), mask);
  HVX_VectorPair halves = Q6_W_vshuff_VVR(hi, lo, -1);
  if constexpr (std::is_signed_v<T>) {
    HVX_Vector sign = Q6_Vb_vsplat_R(8);
    auto extend = [&](HVX_Vector v) {
      return Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v, sign), sign);
    };
    halves =
        Q6_W_vcombine_VV(extend(Q6_V_hi_W(halves)), extend(Q6_V_lo_W(halves)));
  }
  vec_type<T, N> out;
  __builtin_memcpy(&out, &halves, N);
  return out;
}

// 128 halfword lanes held as their even lanes and their odd lanes, one
// register each: the order in which vlut16 and the byte multiplies produce
// halfwords, and from which vshuffo takes high bytes back to logical order.
// Lane-wise arithmetic keeps this order, so a map that widens nibbles,
// computes in 16 bits and narrows to bytes needs no shuffle between them. Any
// other use converts to a logical-order vec_type (one vshuff); a logical
// operand converts the other way (one vdeal, hoisted out of loops when it is
// invariant, such as a splat or a repeated window).
struct tl_hvx_dealt_h128 {
  using vec = vec_type<int16_t, 128>;
  HVX_Vector even, odd;

  static __attribute__((always_inline)) tl_hvx_dealt_h128 from(const vec &x) {
    HVX_VectorPair pair;
    __builtin_memcpy(&pair, &x, sizeof(pair));
    HVX_VectorPair dealt = Q6_W_vdeal_VVR(Q6_V_hi_W(pair), Q6_V_lo_W(pair), -2);
    return {Q6_V_lo_W(dealt), Q6_V_hi_W(dealt)};
  }
  static __attribute__((always_inline)) tl_hvx_dealt_h128
  from(const tl_hvx_repeat_h128 &x) {
    return {x.dealt, x.dealt};
  }
  __attribute__((always_inline)) vec logical() const {
    HVX_VectorPair pair = Q6_W_vshuff_VVR(odd, even, -2);
    vec out;
    __builtin_memcpy(&out, &pair, sizeof(out));
    return out;
  }
  __attribute__((always_inline)) operator vec() const { return logical(); }
  template <typename U>
  __attribute__((always_inline)) explicit operator vec_type<U, 128>() const {
    return vec_type<U, 128>(logical());
  }
};

// A logical-order operand: vec_type<int16_t, 128>, or a type derived from it
// that knows its dealt registers (tl_hvx_repeat_h128).
template <typename V>
using tl_if_h128 =
    std::enable_if_t<std::is_base_of_v<vec_type<int16_t, 128>, V>, int>;

// Each half is a whole register of 64 lanes: the vec_type operators apply.
#define TL_DEALT_BINOP(op)                                                     \
  TL_DEVICE tl_hvx_dealt_h128 operator op(const tl_hvx_dealt_h128 &a,          \
                                          const tl_hvx_dealt_h128 &b) {        \
    using h = vec_type<int16_t, 64>;                                           \
    h ae, ao, be, bo;                                                          \
    __builtin_memcpy(&ae, &a.even, 128);                                       \
    __builtin_memcpy(&ao, &a.odd, 128);                                        \
    __builtin_memcpy(&be, &b.even, 128);                                       \
    __builtin_memcpy(&bo, &b.odd, 128);                                        \
    h e = ae op be, o = ao op bo;                                              \
    tl_hvx_dealt_h128 out;                                                     \
    __builtin_memcpy(&out.even, &e, 128);                                      \
    __builtin_memcpy(&out.odd, &o, 128);                                       \
    return out;                                                                \
  }                                                                            \
  template <typename V, tl_if_h128<V> = 0>                                     \
  TL_DEVICE tl_hvx_dealt_h128 operator op(const tl_hvx_dealt_h128 &a,          \
                                          const V &b) {                        \
    return a op tl_hvx_dealt_h128::from(b);                                    \
  }                                                                            \
  template <typename V, tl_if_h128<V> = 0>                                     \
  TL_DEVICE tl_hvx_dealt_h128 operator op(const V &a,                          \
                                          const tl_hvx_dealt_h128 &b) {        \
    return tl_hvx_dealt_h128::from(a) op b;                                    \
  }
TL_DEALT_BINOP(+)
TL_DEALT_BINOP(-)
TL_DEALT_BINOP(*)
TL_DEALT_BINOP(&)
TL_DEALT_BINOP(|)
TL_DEALT_BINOP(^)
TL_DEALT_BINOP(<<)
TL_DEALT_BINOP(>>)
#undef TL_DEALT_BINOP

// Other lane-wise functions take the logical order.
TL_DEVICE vec_type<int16_t, 128> tl_vec_min(const tl_hvx_dealt_h128 &a,
                                            const vec_type<int16_t, 128> &b) {
  return tl_vec_min(a.logical(), b);
}
TL_DEVICE vec_type<int16_t, 128> tl_vec_min(const vec_type<int16_t, 128> &a,
                                            const tl_hvx_dealt_h128 &b) {
  return tl_vec_min(a, b.logical());
}
TL_DEVICE vec_type<int16_t, 128> tl_vec_max(const tl_hvx_dealt_h128 &a,
                                            const vec_type<int16_t, 128> &b) {
  return tl_vec_max(a.logical(), b);
}
TL_DEVICE vec_type<int16_t, 128> tl_vec_max(const vec_type<int16_t, 128> &a,
                                            const tl_hvx_dealt_h128 &b) {
  return tl_vec_max(a, b.logical());
}

// Each word of a panel register holds eight nibbles from one row: columns
// 2b and 2b + 1 in byte b. Interleave the low and high nibbles of each byte
// into the logical byte order of the first (high = 0) or second group of four
// columns of each row, then look up their signed or unsigned halfword values:
// vlut16 returns the even and the odd lanes (tl_hvx_dealt_h128). The selector
// is separate so that adjacent windows share the register and its shuffles.
// A nonzero `shift` looks up the values shifted left by it, for free.
template <typename T>
TL_DEVICE tl_hvx_dealt_h128 tl_hvx_load_widened_nibbles(const T *base, int high,
                                                        int shift = 0) {
  struct Table {
    int16_t values[64]{};
    constexpr Table() {
      for (int i = 0; i < 64; ++i) {
        int code = (i / 2) & 15;
        values[i] = std::is_signed_v<T> ? (code ^ 8) - 8 : code;
      }
    }
  };
  alignas(128) static constexpr Table table{};
  HVX_Vector lut = *reinterpret_cast<const HVX_Vector *>(&table);
  if (shift)
    lut = Q6_Vh_vasl_VhR(lut, shift);
  // vlut16 reads the low four bits of each index byte.
  HVX_Vector low = *reinterpret_cast<const HVX_Vector *>(base);
  HVX_Vector top = Q6_Vuh_vlsr_VuhR(low, 4);
  // Columns 0, 1, 4, 5 and 2, 3, 6, 7 of each row, then 0-3 or 4-7.
  HVX_Vector even = Q6_Vb_vshuffe_VbVb(top, low);
  HVX_Vector odd = Q6_Vb_vshuffo_VbVb(top, low);
  HVX_Vector index =
      high ? Q6_Vh_vshuffo_VhVh(odd, even) : Q6_Vh_vshuffe_VhVh(odd, even);
  HVX_VectorPair lanes = Q6_Wh_vlut16_VbVhR_nomatch(index, lut, 0);
  return {Q6_V_lo_W(lanes), Q6_V_hi_W(lanes)};
}

// The high bytes of even and odd lanes, interleaved back into lane order.
template <typename Byte>
TL_DEVICE vec_type<Byte, 128> tl_hvx_high_bytes(const tl_hvx_dealt_h128 &x) {
  static_assert(sizeof(Byte) == 1);
  HVX_Vector packed = Q6_Vb_vshuffo_VbVb(x.odd, x.even);
  vec_type<Byte, 128> out;
  __builtin_memcpy(&out, &packed, sizeof(out));
  return out;
}

// The bytes of (a * b + 128) >> 8, from a128 = a * 128 (a a value of at most
// eight bits, in [-128, 255]) and any int16 b. vmpy:<<1:rnd:sat rounds the high
// halfword of 2 * a128 * b = 256 * a * b: (256ab + 2^15) >> 16 equals
// (ab + 128) >> 8 and never saturates (|256ab| <= 2^31 - 2^23). Its low byte is
// the byte of the int16 arithmetic, which wraps the same value modulo 2^16.
// One multiply per register and no add.
template <typename Byte>
TL_DEVICE vec_type<Byte, 128>
tl_hvx_mul_round_high_bytes(const tl_hvx_dealt_h128 &a128,
                            const tl_hvx_dealt_h128 &b) {
  static_assert(sizeof(Byte) == 1);
  HVX_Vector even = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a128.even, b.even);
  HVX_Vector odd = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a128.odd, b.odd);
  HVX_Vector packed = Q6_Vb_vshuffe_VbVb(odd, even);
  vec_type<Byte, 128> out;
  __builtin_memcpy(&out, &packed, sizeof(out));
  return out;
}
template <typename Byte, typename V, tl_if_h128<V> = 0>
TL_DEVICE vec_type<Byte, 128>
tl_hvx_mul_round_high_bytes(const tl_hvx_dealt_h128 &a128, const V &b) {
  return tl_hvx_mul_round_high_bytes<Byte>(a128, tl_hvx_dealt_h128::from(b));
}
template <typename Byte, typename V, tl_if_h128<V> = 0>
TL_DEVICE vec_type<Byte, 128>
tl_hvx_mul_round_high_bytes(const V &a128, const tl_hvx_dealt_h128 &b) {
  return tl_hvx_mul_round_high_bytes<Byte>(tl_hvx_dealt_h128::from(a128), b);
}
template <typename Byte>
TL_DEVICE vec_type<Byte, 128>
tl_hvx_mul_round_high_bytes(const vec_type<int16_t, 128> &a128,
                            const vec_type<int16_t, 128> &b) {
  static_assert(sizeof(Byte) == 1);
  HVX_VectorPair a, c;
  __builtin_memcpy(&a, &a128, sizeof(a));
  __builtin_memcpy(&c, &b, sizeof(c));
  HVX_Vector lo = Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(a), Q6_V_lo_W(c));
  HVX_Vector hi = Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(a), Q6_V_hi_W(c));
  HVX_Vector packed = Q6_Vb_vpacke_VhVh(hi, lo);
  vec_type<Byte, 128> out;
  __builtin_memcpy(&out, &packed, sizeof(out));
  return out;
}

template <typename Byte, typename Halfword>
TL_DEVICE vec_type<Byte, 128>
tl_hvx_high_bytes(const vec_type<Halfword, 128> &x) {
  static_assert(sizeof(Byte) == 1 && sizeof(Halfword) == 2);
  HVX_VectorPair pair;
  __builtin_memcpy(&pair, &x, sizeof(pair));
  HVX_Vector packed = Q6_Vb_vpacko_VhVh(Q6_V_hi_W(pair), Q6_V_lo_W(pair));
  vec_type<Byte, 128> out;
  __builtin_memcpy(&out, &packed, sizeof(out));
  return out;
}

// Four consecutive elements per group. Nibbles occupy one half of each
// 32-bit lane. A byte-panel row instead supplies a word from each register.
template <int Bits, int N, typename T>
TL_DEVICE auto tl_hvx_load_groups(const T *p) {
  if constexpr (Bits == 4) {
    int high = reinterpret_cast<uintptr_t>(p) & 2;
    HVX_Vector v = tl_hvx_load_window<N, true>(p - high);
    v = Q6_Vuw_vlsr_VuwR(v, high * 8);
    HVX_Vector halves = Q6_Vh_vpacke_VwVw(v, v);
    vec_type<T, N / 2> packed;
    __builtin_memcpy(&packed, &halves, N / 2);
    return packed;
  } else {
    vec_type<T, N> out;
#pragma clang loop unroll(full)
    for (int i = 0; i < N / 4; ++i)
      __builtin_memcpy(reinterpret_cast<char *>(&out) + i * 4, p + i * 128, 4);
    return out;
  }
}

// An N-lane vector (at most two registers) of two runs of N / 2 elements, at
// p and stride elements on, interleaved: lane l is p[(l % 2) * stride + l / 2],
// as a Crouton tile register's row pair reads two rows of a row-major matrix.
// One load of each run, and a shuffle. Aligned: both runs start on multiples
// of their size.
template <int E, int N, bool Aligned, typename T>
TL_DEVICE vec_type<T, N> tl_hvx_load_interleave(const T *p, int stride) {
  constexpr int B = static_cast<int>(sizeof(T));
  constexpr int run = N / 2 * B;
  static_assert(E == 2 && N % 2 == 0 && run <= 128 && (run & (run - 1)) == 0,
                "two runs of a power of two of at most one register");
  HVX_Vector even = tl_hvx_load_window<run, Aligned>(p);
  HVX_Vector odd = tl_hvx_load_window<run, Aligned>(p + stride);
  // Not inside the intrinsic: it is a macro (see tl_hvx_load_replicate).
  constexpr int lanes = -B;
  HVX_VectorPair w = Q6_W_vshuff_VVR(odd, even, lanes);
  vec_type<T, N> out;
  __builtin_memcpy(&out, &w, N * B);
  return out;
}
