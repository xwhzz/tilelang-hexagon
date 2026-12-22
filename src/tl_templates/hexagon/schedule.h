#pragma once
#include <tl_templates/hexagon/gang.h>

namespace tl_sched {
using tl_gang::page;

// Offsets in 128-byte lines. The header holds the version in word zero.
constexpr unsigned bytes = 65536, version = 2, processes = 8;
constexpr unsigned header = 0, stops = 1, cancel = 9, single_abort = 10;
constexpr unsigned writes = 16, reads = 24, rings = 32, ring_bytes = 4096;
constexpr unsigned record_bytes = 16, capacity = ring_bytes / record_bytes;

static inline void request(page base, unsigned process, uint32_t step) {
  auto *line = tl_gang::line(base, stops + process);
  uint32_t prior = tl_gang::load(line);
  if (!prior || step + 1 < prior)
    tl_gang::publish(line, step + 1);
}

struct stop_check {
  page base;
  uint32_t step;
  unsigned participants, process;
  bool last;

  // Dependency polls need only know whether any participant stopped us.
  bool operator()() const {
    for (unsigned mask = participants; mask; mask &= mask - 1) {
      unsigned p = __builtin_ctz(mask);
      uint32_t at = tl_gang::load(tl_gang::line(base, stops + p));
      if (at && step >= at)
        return true;
    }
    return false;
  }

  // Only a stage that has reached its turn can choose the stopping step.
  bool decide(unsigned stage) const {
    if (!base)
      return false;
    if ((*this)())
      return true;
    // After the last step starts there is no later step to suppress.
    if (tl_gang::load(tl_gang::line(base, cancel)) && (!last || !stage))
      request(base, process, step);
    return false;
  }
};

// Shared by the dispatch thread and all workers of this PD.
struct context {
  page base;
  unsigned process;
  uint32_t step, requested, stage;
  page control;
  tl_gang::result status;
};
TL_HEXAGON_SESSION_STATE context active;
} // namespace tl_sched

static inline int32_t tl_sched_stop() {
  auto &s = tl_sched::active;
  if (!s.base)
    return -1;
  // Workers of the same dispatch request the same step. Elect one writer
  // locally so they never invalidate one another's pending store.
  if (!__atomic_exchange_n(&s.requested, 1u, __ATOMIC_RELAXED))
    tl_sched::request(s.base, s.process, s.step);
  return 0;
}

static inline int32_t tl_sched_cancelled() {
  auto *base = tl_sched::active.base;
  return base && tl_gang::load(tl_gang::line(base, tl_sched::cancel));
}

// A single worker emits for the PD. The host owns the read counter and
// advances it only after the corresponding frame has been sent.
static inline int32_t tl_sched_emit(int32_t tag, int32_t value) {
  using namespace tl_sched;
  auto &s = active;
  if (!s.base || s.status != tl_gang::ok)
    return -1;
  auto *write = tl_gang::line(s.base, writes + s.process);
  uint32_t n = tl_gang::load(write);
  if (n == UINT32_MAX) {
    s.status = tl_gang::cancel(s.control, tl_gang::expired);
    return -1;
  }
  if (n >= capacity) {
    auto *read = tl_gang::line(s.base, reads + s.process);
    if (tl_gang::load(read) <= n - capacity) {
      s.status = tl_gang::wait(s.control, read, n - capacity + 1);
      if (s.status != tl_gang::ok)
        return -1;
    }
  }
  auto *ring = tl_gang::line(s.base, rings) + s.process * (ring_bytes / 4);
  auto *record = ring + (n % capacity) * (record_bytes / 4);
  record[0] = s.step;
  record[1] = s.stage;
  record[2] = (uint32_t)tag;
  record[3] = (uint32_t)value;
#ifdef __hexagon__
  asm volatile("dccleaninva(%0)\n\tsyncht" : : "r"(record) : "memory");
#endif
  tl_gang::publish(write, n + 1);
  return 0;
}
