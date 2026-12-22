// Exercise the actual scheduling loop on CPU threads representing PDs.
// Only the device primitives and the kernel invocation are replaced.
#define TL_TEST_STREAM
#include "session_dispatch_host.cc"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <tl_templates/hexagon/session_state.h>
#include <vector>
#undef TL_HEXAGON_SESSION_STATE
#define TL_HEXAGON_SESSION_STATE static thread_local

using qurt_addr_t = uintptr_t;
enum {
  QURT_MEM_CACHE_FLUSH_INVALIDATE,
  QURT_MEM_CACHE_INVALIDATE,
  QURT_MEM_DCACHE,
  HAP_PROT_READ,
  HAP_PROT_WRITE,
  TL_SESSION_MAPS = 256
};
static int qurt_thread_get_priority(qurt_thread_t) { return 240; }
static int qurt_mem_cache_clean(qurt_addr_t, int, int, int) { abort(); }
static int HAP_munmap(void *, int) { abort(); }
static void *HAP_mmap(void *, int, int, int, int, int) { abort(); }
static qurt_sem_t *tl_stage_wake;
#define QURT_TIMER_MIN_DURATION 100uL
static void qurt_sleep(int us) {
  assert(us >= QURT_TIMER_MIN_DURATION);
  std::this_thread::sleep_for(std::chrono::microseconds(us));
}
static uint64_t HAP_perf_get_qtimer_count() {
  // Accelerate the five-second timeout for missing peers and unequal barrier
  // counts.
  using namespace std::chrono;
  auto us = duration_cast<microseconds>(steady_clock::now().time_since_epoch())
                .count();
  return us * (failure == "missing" || failure == "unequal" ? 1920 : 19);
}
alignas(128) static uint32_t page[1024];
static uint8_t *tl_session_address(int fd) {
  assert(fd == 99);
  return (uint8_t *)page;
}
#define TL_TURN_FAILED UINT32_MAX
#define TL_TURN_TIMEOUT -2
static int tl_turn_wait(volatile uint32_t *, uint32_t, volatile uint32_t *,
                        bool) {
  abort();
}
static void tl_turn_write(volatile uint32_t *, uint32_t) { abort(); }
static int tl_session_dispatch_run(int kernel, void **args);
// GENERATED_SCHEDULER

static constexpr int steps = 100;
static std::atomic<int> entered[2], progress[2], active[2], slots[2];
static int data[2];
static int depth;
static thread_local int domain;
enum { gang, produce, consume, before, after };

static int tl_session_dispatch_run(int kernel, void **args) {
  int k = (int)(intptr_t)args[0];
  int d = domain;
  assert(active[d].fetch_add(1) == 0); // two PDs on one DSP must never overlap
  int status = 0;
  switch (kernel) {
  case gang:
    if (failure == "kernel" && d == 1) {
      status = 0x1003;
      break;
    }
    if (failure == "unequal" && d == 1)
      break;
    if (failure == "wrong" && d == 1) {
      assert(tl_gang_barrier(page + 32) != 0);
      break;
    }
    if (failure.empty()) {
      assert(progress[0] == k + 1);
      assert(progress[1] == k);
    }
    for (int i = 0; i < 32; ++i) {
      data[d] = 1000 * k + 2 * i + d;
      if (tl_gang_barrier(page))
        break;
      assert(tl_gang_ok() && data[1 - d] == 1000 * k + 2 * i + 1 - d);
      if (tl_gang_barrier(page))
        break;
    }
    entered[d] = k + 1;
    break;
  case before:
    if (!depth)
      assert(progress[1] == k);
    progress[0] = k + 1;
    break;
  case after:
    assert(entered[0] == k + 1 && entered[1] == k + 1);
    progress[1] = k + 1;
    break;
  case produce:
    assert(k < depth || progress[1] >= k - depth + 1);
    slots[k % depth] = k + 1;
    progress[0] = k + 1;
    break;
  case consume:
    if (depth == 2 && k == 0) {
      // Without real overlap this would expire waiting for producer step 1.
      assert(tl_gang::wait(page, tl_gang::line(page, 6), 2) == tl_gang::ok);
    }
    assert(slots[k % depth] == k + 1);
    progress[1] = k + 1;
    break;
  }
  --active[d];
  return status;
}

struct pd {
  int rank;
  std::vector<int> schedule;
  int result = -1;
  void member(int stage, int kernel) {
    schedule.insert(schedule.end(), {stage, kernel, 1, TL_STEP, 0, 0});
  }
  void run(int total) {
    domain = rank;
    result = tl_session_stages(
        schedule.data(), schedule.size(), steps, total, 99, 4096,
        TL_EDGE_SCHEDULE | TL_BOUND_TURN_WAIT | (rank ? TL_SECOND_DSP : 0));
    assert(!tl_gang::active.control);
  }
};

static void reset() {
  for (auto &word : page)
    word = 0;
  for (int d : {0, 1})
    progress[d] = entered[d] = slots[d] = 0;
}

int main() {
  for (depth = 1; depth <= 2; ++depth) {
    reset();
    pd a{0, {depth, 0, 1, 2}}, b{1, a.schedule};
    a.member(0, produce);
    b.member(1, consume);
    std::thread first([&] { a.run(2); });
    b.run(2);
    first.join();
    assert(!a.result && !b.result && progress[1] == steps);
  }
  // PDs 0 and 2 share domain 3. The middle gang must wait for the
  // preceding stage and the following one must observe both members.
  for (int ring : {0, 2}) {
    reset();
    depth = ring;
    pd a{0, {ring, ring, 0, 1, 3, 2}}, b{1, a.schedule}, c{0, a.schedule};
    a.member(0, before);
    b.member(1, gang);
    b.member(2, after);
    c.member(1, gang);
    std::thread first([&] { a.run(3); }), second([&] { b.run(3); });
    c.run(3);
    first.join();
    second.join();
    assert(!a.result && !b.result && !c.result && progress[1] == steps);
  }
  for (auto fault : {"kernel", "wrong", "missing", "unequal"}) {
    reset();
    failure = fault;
    pd a{0, {0, 3}}, b{1, a.schedule};
    a.member(0, gang);
    b.member(0, gang);
    if (failure == "missing") {
      a.run(1);
      assert(a.result == TL_STAGE_TIMEOUT);
    } else {
      std::thread first([&] { a.run(1); });
      b.run(1);
      first.join();
      if (failure == "unequal") {
        // One member is in its kernel barrier, the other in the join.
        assert(a.result && b.result);
        assert(a.result == TL_STAGE_TIMEOUT || b.result == TL_STAGE_TIMEOUT);
      } else {
        assert(a.result == TL_STAGE_GAVE_UP);
        assert(b.result == (failure == "kernel" ? 0x1003 : AEE_EFAILED));
      }
    }
    assert(page[32] == 1);
  }
}
