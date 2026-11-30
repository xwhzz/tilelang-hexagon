// The fp32 row sums of fp16 Crouton tiles (tl_crouton_reduce, the pipelined
// v79 path for two or more column tiles) against the transpose tree they
// replace, value for value: every class of halves, signed zeros alone,
// subnormals, accumulation into dst, strided dst and column tile order.
#include <hexagon_standalone.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <tl_templates/hexagon/crouton.h>

template <bool ColumnTiles>
static void tree(float *dst, const half *c, int rt, int ct, int ds,
                 bool clear) {
  for (int r = 0; r < rt; ++r)
    tl_reduce_store<TL_REDUCE_SUM, float>(
        dst + r * 32 * ds, ds,
        tl_crouton_row_tree<TL_REDUCE_SUM, float, ColumnTiles, 16>(c, rt, ct, r,
                                                                   0),
        32, clear);
}

alignas(128) static uint16_t tiles[4 * 6 * 1024];
alignas(128) static float expected[4 * 32 * 2], actual[4 * 32 * 2];
static uint32_t state = 1;
static uint32_t next() { return (state = state * 1103515245u + 12345u) >> 8; }

int main() {
  SIM_ACQUIRE_HVX;
  SIM_SET_HVX_DOUBLE_MODE;
  long mismatches = 0, values = 0;
  for (int it = 0; it < 160; ++it) {
    int rt = 1 + it % 4, ct = 1 + (it / 4) % 6, mode = (it / 24) % 8;
    bool clear = it & 1, column_tiles = (it / 2) & 1;
    int ds = 1 + ((it / 3) & 1);
    for (int i = 0; i < rt * ct * 1024; ++i) {
      uint32_t x = next();
      uint16_t h;
      switch (mode) {
      case 0:
        h = x & 0xffff;
        break; // every class
      case 1:
        h = x % 0x3c01;
        break; // [0, 1]
      case 2:
        h = (x & 7) ? 0x8000 : (x >> 4) % 0x3c01;
        break; // mostly -0
      case 3:
        h = (x & 1) ? 0x8000 : 0;
        break; // signed zeros
      case 4:
        h = 0x8000;
        break; // -0 alone
      case 5:
        h = (x % 0x7c00) | (((x >> 20) & 1) << 15);
        break;
      case 6:
        h = (x & 3) ? 0 : x % 0x0400;
        break; // subnormals
      default:
        h = (x % 0x3c01) | ((i & 1023) < 512 ? 0x8000 : 0);
        break;
      }
      tiles[i] = h;
    }
    for (int i = 0; i < rt * 32 * ds; ++i)
      expected[i] = actual[i] = (int)(next() % 2000) / 7.0f - 100;
    const half *c = reinterpret_cast<const half *>(tiles);
    if (column_tiles) {
      tree<true>(expected, c, rt, ct, ds, clear);
      tl_crouton_reduce<TL_REDUCE_SUM, float, true, true>(actual, c, rt, ct, ds,
                                                          clear);
    } else {
      tree<false>(expected, c, rt, ct, ds, clear);
      tl_crouton_reduce<TL_REDUCE_SUM, float, true, false>(actual, c, rt, ct,
                                                           ds, clear);
    }
    for (int i = 0; i < rt * 32 * ds; ++i, ++values) {
      uint32_t a, b;
      memcpy(&a, expected + i, 4);
      memcpy(&b, actual + i, 4);
      if (a != b) {
        if (mismatches < 8)
          printf("case %d (%d x %d tiles, mode %d) value %d: %08lx != %08lx\n",
                 it, rt, ct, mode, i, (unsigned long)a, (unsigned long)b);
        ++mismatches;
      }
    }
  }
  printf("%ld of %ld values differ\n", mismatches, values);
  return mismatches != 0;
}
