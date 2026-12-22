#pragma once
#include <tl_templates/hexagon/gang.h>

namespace tl_sched {
using tl_gang::page;

// Offsets in 128-byte lines. The header holds the version in word zero.
// Keep space for cancellation, event indices and eight 4 KiB rings.
constexpr unsigned bytes = 65536, version = 1, processes = 8;
constexpr unsigned header = 0, stops = 1, cancel = 9;
constexpr unsigned writes = 16, reads = 24, rings = 32, ring_bytes = 4096;

struct stop_check {
  page base;
  uint32_t step;

  bool operator()() const {
    if (!base)
      return false;
    uint32_t limit = 0;
    for (unsigned p = 0; p < processes; ++p) {
      uint32_t at = tl_gang::load(tl_gang::line(base, stops + p));
      if (at && (!limit || at < limit))
        limit = at;
    }
    return limit && step >= limit;
  }
};

// Shared by the dispatch thread and all workers of this PD.
struct context {
  page base;
  unsigned process;
  uint32_t step, requested;
};
TL_HEXAGON_SESSION_STATE context active;
} // namespace tl_sched

static inline int32_t tl_sched_stop() {
  auto &s = tl_sched::active;
  if (!s.base)
    return -1;
  // Workers of the same dispatch request the same step. Elect one writer
  // locally so they never invalidate one another's pending store.
  if (!__atomic_exchange_n(&s.requested, 1u, __ATOMIC_RELAXED)) {
    auto *line = tl_gang::line(s.base, tl_sched::stops + s.process);
    uint32_t prior = tl_gang::load(line);
    if (!prior || s.step + 1 < prior)
      tl_gang::publish(line, s.step + 1);
  }
  return 0;
}
