// Wide row-major to byte Crouton copies, including the untouched tile lanes.
#include <cstdint>
#include <cstring>
#include <tl_templates/hexagon/crouton.h>

template <typename Byte>
static bool check(int row, int col, int rows, int cols, int row_stride,
                  int col_stride, int shift = 5) {
  constexpr int height = 128, width = 384;
  alignas(128) static Byte input[height * width * 2 + 128];
  alignas(128) static Byte packed[height * width + 128];
  alignas(128) static Byte expected[sizeof packed];
  for (unsigned i = 0; i < sizeof input; ++i)
    input[i] = static_cast<Byte>((i * 37 + (i >> 5) * 17) & 255);
  std::memset(packed, 0xa5, sizeof packed);
  std::memset(expected, 0xa5, sizeof expected);
  // With the default shift, the first row and successive row starts have
  // different HVX alignments. Shift 0 and register-multiple strides take the
  // aligned loads.
  Byte *src = input + shift;
  tl_crouton_copy<true, false>(packed, height / 64, width / 32, row, col, rows,
                               cols, src, row_stride, col_stride);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      int r = row + i, c = col + j;
      int tile = r / 64 * (width / 32) + c / 32;
      expected[tile * 2048 + (r % 64 / 4) * 128 + (c % 32) * 4 + r % 4] =
          src[i * row_stride + j * col_stride];
    }
  }
  return std::memcmp(packed, expected, sizeof packed) == 0;
}

template <typename Byte> static bool cases() {
  return check<Byte>(0, 0, 64, 384, 389, 1) &&
         check<Byte>(61, 32, 14, 287, 303, 1) &&
         check<Byte>(64, 256, 4, 128, 131, 1) &&
         check<Byte>(12, 32, 4, 127, 147, 1) &&
         check<Byte>(3, 13, 7, 145, 160, 1) &&
         check<Byte>(9, 32, 9, 256, 517, 2) &&
         check<Byte>(0, 0, 64, 384, 384, 1, 0) &&
         check<Byte>(60, 32, 8, 300, 512, 1, 0) &&
         check<Byte>(4, 96, 6, 256, 640, 1, 128) &&
         check<Byte>(8, 0, 4, 384, 384, 1, 64);
}

int main() { return cases<int8_t>() && cases<uint8_t>() ? 0 : 1; }
