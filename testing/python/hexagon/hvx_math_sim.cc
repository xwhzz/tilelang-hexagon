// Executed by test_tilelang_hexagon_math_sim.py on the SDK simulator.
#include <hexagon_standalone.h>
#include <stdint.h>
#include <stdio.h>
#include <tl_templates/hexagon/hvx_math.h>

// Check both signs on either side of every binary16 rounding midpoint,
// including zero, the smallest normal, and overflow.
static bool check_scalar_half_rounding() {
  for (uint16_t h = 0; h < 0x7c00; ++h) {
    float lo = __builtin_bit_cast(half, h);
    uint16_t next = h + 1;
    float hi =
        next == 0x7c00 ? 65536.0f : (float)__builtin_bit_cast(half, next);
    uint32_t mid = __builtin_bit_cast(uint32_t, (lo + hi) * 0.5f);
    for (uint32_t bits = mid - 1; bits <= mid + 1; ++bits) {
      for (uint32_t sign : {0u, 0x80000000u}) {
        float x = __builtin_bit_cast(float, bits | sign);
        float expected = static_cast<float>(static_cast<half>(x));
        if (__builtin_bit_cast(uint32_t, tl_hvx_round_half(x)) !=
            __builtin_bit_cast(uint32_t, expected))
          return false;
      }
    }
  }
  for (float x : {0.0f, -0.0f, __builtin_inff(), -__builtin_inff()})
    if (__builtin_bit_cast(uint32_t, tl_hvx_round_half(x)) !=
        __builtin_bit_cast(uint32_t, x))
      return false;
  return __builtin_isnan(tl_hvx_round_half(__builtin_nanf("")));
}

// Clang pads a 96-lane native vector to 512 bytes. All three logical HVX
// registers must remain usable by callers of the header template.
static bool check_three_register_division() {
  vec_type<float, 96> numerator(0x1p127f), denominator(0x1p127f);
  denominator.v[95] = -0x1p127f;
  auto quotient = tl_hvx_div(numerator, denominator);
  for (int i = 0; i < 96; ++i)
    if (quotient.v[i] != (i == 95 ? -1.0f : 1.0f))
      return false;
  return true;
}

int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  SIM_ACQUIRE_HVX;
  SIM_SET_HVX_DOUBLE_MODE;
  if (!check_three_register_division())
    return 7;
  if (!check_scalar_half_rounding())
    return 8;
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (!in || !out)
    return 2;
  uint32_t counts[4];
  if (fread(counts, sizeof(counts), 1, in) != 1 || counts[0] % 32 ||
      counts[1] % 64 || counts[2] % 64 || counts[3] % 64)
    return 3;
  uint32_t header[2] = {0x4856584d, __HVX_ARCH__};
  fwrite(header, sizeof(header), 1, out);
  fwrite(counts, sizeof(counts), 1, out);

  for (uint32_t base = 0; base < counts[0]; base += 32) {
    alignas(128) HVX_Vector x;
    if (fread(&x, sizeof(x), 1, in) != 1)
      return 4;
    HVX_Vector result[] = {tl_hvx_log_vsf(x),      tl_hvx_log2_vsf(x),
                           tl_hvx_log_fast_vsf(x), tl_hvx_log2_fast_vsf(x),
                           tl_hvx_exp2_vsf(x),     tl_hvx_exp_vsf(x)};
    fwrite(result, sizeof(result), 1, out);
  }
  for (int function = 0; function < 3; ++function) {
    for (uint32_t base = 0; base < counts[function + 1]; base += 64) {
      alignas(128) vec_type<half, 64> x;
      if (fread(&x.v, sizeof(x.v), 1, in) != 1)
        return 4;
      auto result = function == 0   ? tl_hvx_exp_fast(x)
                    : function == 1 ? tl_hvx_exp2_fast(x)
                                    : tl_hvx_sigmoid_fast(x);
      fwrite(&result.v, sizeof(result.v), 1, out);
    }
  }
  if (ferror(in) || ferror(out))
    return 5;
  fclose(in);
  if (fclose(out))
    return 6;
  puts("HVX_MATH_SIM_OK");
  return 0;
}
