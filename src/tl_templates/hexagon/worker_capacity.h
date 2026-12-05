#pragma once
// The DSP's worker capacity: how many HW threads a tilelang kernel's worker
// pool (worker.h) can run at once. The session skel also reports it to the
// host (Session.worker_capacity), so that a host can size a cooperative grid,
// which fails with TL_ERR_GRID on more workers than this.
//
// Needs only QuRT, so the skel's dispatcher can include it without a kernel's
// other templates.
#include <qurt.h>
#include <tl_templates/hexagon/session_state.h>

// QuRT's cross-target array capacity, not the current device's worker count.
static constexpr int TL_MAX_WORKERS = QURT_MAX_HTHREAD_LIMIT;

// Hardware configuration, not currently free resources. Dispatch and pool
// creation are serial, so cache once per Session. If either query is
// unavailable, use only the calling thread; this fallback does not claim a
// detected HVX unit.
TL_HEXAGON_SESSION_STATE int tl_worker_capacity;
static inline int tl_num_workers(void) {
  int &workers = tl_worker_capacity;
  if (workers)
    return workers;
  qurt_sysenv_max_hthreads_t h;
  if (qurt_sysenv_get_max_hw_threads(&h) != QURT_EOK || !h.max_hthreads)
    return workers = 1;
  int units = qurt_hvx_get_units();
  unsigned int contexts = units > 0 ? ((unsigned int)units >> 8) & 255u : 0u;
  if (!contexts)
    return workers = 1;
  unsigned int n = h.max_hthreads;
  if (n > contexts)
    n = contexts;
  if (n > TL_MAX_WORKERS)
    n = TL_MAX_WORKERS;
  return workers = (int)n;
}
