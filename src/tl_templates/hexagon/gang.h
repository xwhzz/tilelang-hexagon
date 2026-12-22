#pragma once
// Two cDSPs share DDR, not a coherent data cache. The writer of a counter
// owns its entire 128-byte line. Readers must never write back an old value.
#include <stdint.h>
#include <tl_templates/hexagon/session_state.h>
#ifdef __hexagon__
#include <HAP_perf.h>
#include <qurt.h>
#endif

namespace tl_gang {
using page = volatile uint32_t *;
enum result { ok, cancelled, expired, invalid, stopped };

static inline uint32_t load(page p) {
#ifdef __hexagon__
  asm volatile("dcinva(%0)" : : "r"(p) : "memory");
  return *p;
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void publish(page p, uint32_t value) {
#ifdef __hexagon__
  asm volatile("" : : : "memory");
  *p = value;
  asm volatile("dccleaninva(%0)\n\tsyncht" : : "r"(p) : "memory");
#else
  __atomic_store_n(p, value, __ATOMIC_RELEASE);
#endif
}

// Layout in cache lines: reserved, abort, two kernel epochs, two gang
// arrivals, then two completion counters per stage. Domain 3 owns rank 0.
static inline page line(page control, unsigned index) {
  return control + 32u * index;
}

static inline result cancel(page control, result why) {
  publish(line(control, 1), 1);
  return why;
}

// A faster peer may already be at its next epoch. Counters never wrap
// within a call. This bounds polling even if the abort line is invisible.
template <class Stop>
static inline result wait(page control, page counter, uint32_t epoch,
                          Stop stop) {
  const uint64_t start = HAP_perf_get_qtimer_count();
  for (unsigned spins = 0;; ++spins) {
    if (load(line(control, 1)))
      return cancelled;
    if (load(counter) >= epoch)
      return ok;
    if (stop())
      return stopped;
    if (HAP_perf_get_qtimer_count() - start >= 5 * 19200000ULL)
      return cancel(control, expired);
    if (spins < 512) {
#ifdef __hexagon__
      asm volatile("pause(#64)");
#endif
    } else {
      // Shorter requests can return immediately and starve the peer.
      qurt_sleep(QURT_TIMER_MIN_DURATION);
    }
  }
}

// Once admitted, kernel barriers, joins and IOVA retirements must finish.
static inline result wait(page control, page counter, uint32_t epoch) {
  return wait(control, counter, epoch, [] { return false; });
}

// Only one kernel runs in a PD. Dispatch binds this before releasing the
// worker pool and reads it after all workers have returned. Only worker 0
// enters the cross-device barrier, between two local grid synchronizations.
struct context {
  page control;
  unsigned rank;
  uint32_t epoch;
  result status;
};
TL_HEXAGON_SESSION_STATE context active;
} // namespace tl_gang

// T.evaluate(T.call_extern("int32", "tl_gang_barrier",
// control.access_ptr("rw"))) Complete DMA writes before entering. A second
// barrier is needed before reusing the same payload while the peer may still be
// reading it.
static inline int32_t tl_gang_barrier(void *control) {
  using namespace tl_gang;
  auto &g = active;
  if (!g.control)
    return invalid;
  if (g.status != ok)
    return g.status;
  if (control != g.control || g.epoch == UINT32_MAX)
    return g.status = cancel(g.control, invalid);
  publish(line(g.control, 2 + g.rank), ++g.epoch);
  g.status = wait(g.control, line(g.control, 2 + (1 - g.rank)), g.epoch);
  return g.status;
}

// After the second T.sync_grid(), workers can skip dependent work on
// failure. Dispatch propagates the error even if the kernel ignores it.
static inline int32_t tl_gang_ok() {
  return tl_gang::active.control && tl_gang::active.status == tl_gang::ok;
}
