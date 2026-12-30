// Included after session_pipeline.h. Each list uses the ordinary independent
// scheduler. No VTCM, HMX, workers or DMA queues are held across the wait.
#pragma once

namespace tl_lists {
using namespace tl_gang;
using tl_gang::page;

// ARM clears and cleans the private page before each launch. Line 1 is
// abort. Each lane owns one fresh line per list. Publish the status last,
// after the three timestamps. QTimer differences fit in signed 32 bits.
static inline page record(page control, unsigned list, unsigned rank) {
  return line(control, 2 + 2 * list + rank);
}

static inline result meet(page control, page peer, uint32_t arrival,
                          uint32_t &remaining) {
  for (unsigned spins = 0;; ++spins) {
    if (load(line(control, 1)))
      return cancelled;
    uint32_t status = load(peer);
    if (status) {
      if (status != 1)
        return cancelled;
      // Even if one waiter woke late, both sides must agree on whether
      // the arrivals met each other's deadline.
      if (int32_t(peer[2] - arrival) > int32_t(remaining) ||
          int32_t(arrival - peer[3]) > 0)
        return cancel(control, expired);
      uint32_t elapsed = HAP_perf_get_qtimer_count() - arrival;
      remaining -= elapsed < remaining ? elapsed : remaining;
      return load(line(control, 1)) ? cancelled : ok;
    }
    if (uint32_t(HAP_perf_get_qtimer_count() - arrival) >= remaining)
      return cancel(control, expired);
    if (spins < 32) {
#ifdef __hexagon__
      asm volatile("pause(#64)");
#endif
    } else {
      qurt_sleep(QURT_TIMER_MIN_DURATION);
    }
  }
}

// Prefix: timeout in ms followed by (word count, stage count, schedule)
// for each list. The ARM agent validated every schedule before launch.
static AEEResult run(const int32_t *p, int words, int count, int fd,
                     uint32_t budget, unsigned rank) {
  if (words < 1 || count < 2 || count > TL_MAX_LISTS || fd < 0 || rank > 1 ||
      *p < 1 || *p > TL_MAX_LIST_WAIT_MS)
    return AEE_EBADPARM;
  auto control = (page)tl_session_address(fd);
  if (!control)
    return AEE_EFAILED;
  auto end = p + words;
  uint32_t remaining = 19200u * *p++;
  for (int i = 0; i < count; ++i) {
    if (end - p < 2 || p[0] < 3 || p[0] > end - p - 2 || p[1] < 1) {
      cancel(control, invalid);
      return AEE_EBADPARM;
    }
    auto mine = record(control, i, rank);
    if (load(line(control, 1)))
      return TL_STAGE_GAVE_UP;
    mine[1] = HAP_perf_get_qtimer_count();
    AEEResult rc =
        tl_session_stages(p + 2, p[0], 1, p[1], -1, budget, TL_RESIDENT_LIST);
    p += 2 + p[0];
    if (i + 1 == count && p != end)
      rc = AEE_EBADPARM;
    uint32_t arrival = HAP_perf_get_qtimer_count();
    mine[2] = arrival;
    mine[3] = arrival + remaining;
    publish(mine, rc ? 2 : 1);
    if (rc) {
      cancel(control, cancelled);
      return rc;
    }
    if (i + 1 != count) {
      result status =
          meet(control, record(control, i, 1 - rank), arrival, remaining);
      if (status != ok)
        return tl_stage_edges::status(status);
    }
  }
  return AEE_SUCCESS;
}
} // namespace tl_lists
