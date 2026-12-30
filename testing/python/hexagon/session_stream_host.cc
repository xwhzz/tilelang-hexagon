// Use the same QuRT and compute-resource doubles as the dispatch tests.
#define TL_TEST_STREAM
#include "session_dispatch_host.cc"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <tl_templates/hexagon/stream_access.h>
#include <vector>

using qurt_addr_t = uintptr_t;
using remote_handle64 = uint64_t;
using uint64 = uint64_t;
using int32 = int32_t;
enum {
  HAP_PROT_READ = 1,
  HAP_PROT_WRITE = 2,
  QURT_MEM_CACHE_FLUSH_INVALIDATE = 3,
  QURT_MEM_DCACHE = 4,
  QURT_MEM_CACHE_INVALIDATE = 5
};
static int qurt_thread_get_priority(qurt_thread_t) { return 240; }

static uint8_t pages[4][2][256];
static uint8_t *mapped[4];
// A clean cached byte survives both unmapping and a change of VA.
static uint8_t backing[4] = {0, 2, 0, 11}, cached[4];
static int invalidations[4];
static int maps[4], live, peak, flushes, unmaps, calls;
static bool cleaned, ahead, recycling, ranges, dynamic;
static std::vector<int> offsets;
static bool granted[4];
static std::atomic<int> speculative;
static std::thread::id caller;
static std::vector<int> seen;

static void *map_page(void *base, int bytes, int prot, int flags, int fd,
                      int offset) {
  assert(!base && bytes == 256 && prot == 3 && !flags && !offset);
  assert(fd > 0 && fd < 4 && !mapped[fd]);
  assert(!recycling || granted[fd]);
  bool helper = std::this_thread::get_id() != caller;
  assert(!helper || ahead);
  if ((failure == "first" && fd == 1) ||
      ((failure == "next" || failure == "stop_map") && fd == 2)) {
    if (helper)
      ++speculative;
    return (void *)-1;
  }
  // Alternate VAs on every remap. A cached pointer will fail the kernel.
  mapped[fd] = pages[fd][maps[fd]++ % 2];
  peak = std::max(peak, ++live);
  if (helper)
    ++speculative;
  return mapped[fd];
}
static int qurt_mem_cache_clean(qurt_addr_t ptr, int bytes, int how,
                                int cache) {
  if (how == QURT_MEM_CACHE_INVALIDATE) {
    assert(cache == QURT_MEM_DCACHE);
    for (int fd = 1; fd <= 3; ++fd) {
      if (ptr < (qurt_addr_t)pages[fd] || ptr >= (qurt_addr_t)(pages[fd] + 2))
        continue;
      auto offset = ptr - (qurt_addr_t)mapped[fd];
      if (!invalidations[fd])
        assert(offset == 0 && bytes == 256);
      else
        assert(fd == (ranges ? 2 : 3) && offset == 128 && bytes == 9);
      ++invalidations[fd];
      if (failure == "invalidate" && fd == 2)
        return -1;
      cached[fd] = backing[fd];
      return QURT_EOK;
    }
    abort();
  }
  assert(how == QURT_MEM_CACHE_FLUSH_INVALIDATE && cache == QURT_MEM_DCACHE);
  if (bytes == 64) {
    assert(ranges);
    offsets.push_back(ptr - (qurt_addr_t)mapped[2]);
    if (failure == "range_error")
      return -1;
  } else {
    assert((void *)ptr == mapped[2] && bytes == 256);
    ++flushes;
  }
  cleaned = true;
  return failure == "cache" ? -1 : 0;
}
static int unmap_page(void *ptr, int bytes) {
  assert(!resources_live && bytes == 256);
  for (int fd = 1; fd <= 3; ++fd) {
    if (ptr != mapped[fd])
      continue;
    assert((fd == 2) == cleaned);
    cleaned = false;
    if (failure == "stuck" && fd == 1) {
      ++unmaps;
      return -1;
    }
    if (failure == "unmap" && !unmaps++)
      return -1;
    if (failure == "stop_retire" && fd == 1 && calls == 4 && !unmaps++)
      return -1;
    --live;
    mapped[fd] = nullptr;
    return 0;
  }
  abort();
}
#if __HEXAGON_ARCH__ >= 79
#define HAP_mmap2 map_page
#define HAP_munmap2 unmap_page
#else
#define HAP_mmap map_page
#define HAP_munmap unmap_page
#endif

alignas(128) static uint32_t turn[1024];
alignas(128) static uint32_t schedule_page[65536 / 4];
static int roots[256], gets, puts_count;
static int HAP_mmap_get(int fd, void **p, uint64 *) {
  if (fd == 10) {
    *p = schedule_page;
    ++gets;
    return 0;
  }
  assert(fd == 9 || (fd >= 100 && fd < 356));
  *p = fd == 9 ? (void *)turn : (void *)(roots + (fd - 100));
  ++gets;
  return 0;
}
static void HAP_mmap_put(int) { ++puts_count; }
// GENERATED_ADDRESSES
#define TL_TURN_FAILED UINT32_MAX
static uint32_t tl_turn_read(volatile uint32_t *word) { return *word; }
static uint64_t ticks;
static uint64_t HAP_perf_get_qtimer_count() {
  if (!recycling || failure == "iova_timeout")
    return ticks;
  using namespace std::chrono;
  return duration_cast<microseconds>(steady_clock::now().time_since_epoch())
             .count() *
         19;
}
#define QURT_TIMER_MIN_DURATION 100uL
static volatile uint32_t *publish_on_sleep;
static int sleeps;
static void qurt_sleep(int us) {
  assert(us >= QURT_TIMER_MIN_DURATION);
  if (publish_on_sleep) {
    // A sub-minimum request can return without yielding to the peer.
    assert(us == QURT_TIMER_MIN_DURATION);
    ++sleeps;
    assert(sleeps <= 2);
    if (sleeps == 2)
      *publish_on_sleep = 1;
    return;
  }
  if (!recycling || failure == "iova_timeout")
    ticks += 19200000;
  else
    std::this_thread::yield();
}
#include <tl_templates/hexagon/schedule.h>
// GENERATED_WAIT
static void check_turn_wait() {
  volatile uint32_t word = 0, cancel = 0;
  publish_on_sleep = &word;
  assert(test_wait(&word, 0) == 0 && sleeps == 0);
  assert(test_wait(&word, 1) == 0 && sleeps == 2);
  sleeps = 0;
  publish_on_sleep = &cancel;
  assert(test_wait(&word, 2, &cancel, true) == -1 && sleeps == 2);
  word = TL_TURN_FAILED;
  assert(test_wait(&word, 2) == -1 && sleeps == 2);
  publish_on_sleep = nullptr;
}
static int tl_turn_wait(volatile uint32_t *word, uint32_t mine,
                        volatile uint32_t *cancel, bool bounded = false,
                        tl_sched::stop_check check = {}) {
  assert(word == turn && cancel == turn + 32);
  seen.push_back(mine);
  if (failure == "peer" && mine == 2)
    *cancel = 1;
  // Model the other PD publishing its turn, or a stuck shared word.
  if (failure != "timeout" || mine != 2)
    *word = mine;
  return test_wait(word, mine, cancel, bounded, check);
}
static void tl_turn_write(volatile uint32_t *word, uint32_t value) {
  *word = value;
}

static int tl_session_kernel_0(int32_t *p, int32_t fd, int32_t step) {
  assert(resources_live && owner == std::this_thread::get_id());
  if (failure == "roots") {
    assert(p == roots + fd && step == 0);
    return 0;
  }
  assert(p == (int32_t *)(mapped[fd] + 128));
  assert(step == 17 + calls / 4);
  assert(cached[fd] == backing[fd]);
  ++calls;
  if (dynamic && calls == 1) {
    // This kernel runs on the persistent dispatch thread. Its workers
    // share the context, including when the mapper is active.
    std::thread peer([] { assert(!tl_sched_stop()); });
    assert(!tl_sched_stop());
    peer.join();
    assert(schedule_page[32] == 1);
  }
  if (ranges && fd == 2 && failure != "range_unmarked") {
    tl_stream_cache_range(mapped[fd], 64, 64,
                          failure == "range_bad" ? 96 : 128);
    if (failure == "range_duplicate")
      tl_stream_cache_range(mapped[fd], 0, 64, 128);
    if (failure == "range_kernel")
      return 3;
  }
  // Force real overlap. The first map of fd 2 must finish while this
  // invocation still owns the execution resources.
  if (ahead && calls == 1 && failure != "budget") {
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!speculative.load()) {
      assert(std::chrono::steady_clock::now() < until);
      std::this_thread::yield();
    }
  }
  return failure == "kernel" || failure == "stop_kernel" ? 3 : 0;
}

// The first stage releases both mappings before the last stage runs.
// Only cross-step prefetch can bring them back while that stage is active.
static int tl_session_kernel_1(int32_t *weight, int32_t *out) {
  if (failure == "guard_keep") {
    assert(calls % 2 == 1 && (void *)weight == mapped[1] &&
           (void *)out == mapped[2]);
    ++calls;
    return 0;
  }
  assert(calls == 0 && (void *)weight == mapped[1] && (void *)out == mapped[2]);
  ++calls;
  return 0;
}

static int tl_session_kernel_2(int32_t step) {
  if (failure == "list" || failure == "give" || failure == "release") {
    assert(resources_live && owner == std::this_thread::get_id());
    ++calls;
    return step;
  }
  if (failure == "guard" || failure == "guard_keep") {
    assert(step == calls / 2 && resources_live);
    if (calls % 2)
      assert(!mapped[1] && !mapped[2]);
    ++calls;
    return 0;
  }
  assert(calls == 1 && step == 0 && resources_live);
  ++calls;
  assert(!tl_sched_stop());
  if (ahead) {
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (speculative.load() < 2) {
      assert(std::chrono::steady_clock::now() < until);
      std::this_thread::yield();
    }
    assert(mapped[1] && mapped[2]);
  }
  return 0;
}

static int tl_session_kernel_3() {
  assert(!resources_live);
  ++calls;
  return 0;
}

// GENERATED_STREAM

static void check_list() {
  // Two managed calls, a resource-free one, and a second managed run.
  // Force failures on all three paths and submit again in the same session.
  int32_t plan[] = {0, 2, 1, TL_SCALAR, 0, 0, 1, 2,         1, TL_STEP, 0,
                    0, 2, 3, 0,         3, 2, 1, TL_SCALAR, 0, 0};
  auto run = [&](unsigned jobs, unsigned grants, int status) {
    auto before = opened;
    calls = 0;
    assert(tl_session_stages(plan, sizeof(plan) / 4, 1, 4, -1, 512,
                             TL_RESIDENT_LIST) == status);
    assert(calls == (int)jobs && opened == before + grants);
    assert(!resources_live && opened == closed);
  };
  constexpr bool reuse = __HEXAGON_ARCH__ == 73;
  failure = "take";
  run(0, 0, 0x1001);
  failure = "list";
  plan[10] = 37;
  run(2, reuse ? 1 : 2, 0x1000 + 37);
  failure = "give";
  plan[4] = 37;
  run(1, 1, 0x1000 + 37); // first error wins over cleanup
  plan[4] = plan[10] = 0;
  run(reuse ? 2 : 1, 1, 0x1001);
  failure = "list";
  plan[9] = TL_STREAMED;
  run(0, 0, AEE_EBADPARM);
  plan[9] = TL_STEP;
  for (int i = 0; i < 100; ++i)
    run(4, reuse ? 2 : 3, AEE_SUCCESS);
  if (reuse) {
    // A failed release poisons the session. Even a later list starting
    // with resource-free work must fail before any bind or body.
    failure = "release";
    run(2, 1, 0x1001);
    failure = "list";
    int32_t plain[] = {0, 3, 0, 1, 3, 0};
    int32_t mapped[] = {0,         0, 3, TL_RESIDENT, 100, 0,
                        TL_SCALAR, 0, 0, TL_STEP,     0,   0};
    auto before = opened;
    auto bindings = gets;
    calls = 0;
    assert(tl_session_stages(plain, 6, 1, 2, -1, 512, TL_RESIDENT_LIST) ==
           0x1001);
    assert(tl_session_stages(mapped, 12, 1, 1, -1, 512, TL_RESIDENT_LIST) ==
           0x1001);
    assert(!calls && opened == before && gets == bindings);
  }
  assert(!stream_test_close(0));
}

// Emulate Linux acknowledgements. The service cannot see a retire
// until HAP_munmap succeeds, even after a failed cache operation.
static std::atomic<bool> stop;
static int grants, drops;
static void serve() {
  auto *line = turn + 128;
  auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  unsigned seen = 0;
  while (!stop.load()) {
    assert(std::chrono::steady_clock::now() < until);
    unsigned ticket = tl_gang::load(line);
    if (ticket == seen) {
      std::this_thread::yield();
      continue;
    }
    assert(ticket == ++seen);
    int32_t request = (int32_t)line[1];
    int fd = request < 0 ? ~request : request;
    assert(fd >= 1 && fd <= 3 && !mapped[fd]);
    assert(granted[fd] == (request < 0));
    granted[fd] = request >= 0;
    if (granted[fd])
      ++grants;
    else
      ++drops;
    assert(grants - drops <= 2);
    if (failure == "stop_iova" && drops == 3)
      line[65] = 1;
    tl_gang::publish(line + 64, ticket);
  }
}

int main(int argc, char **argv) {
  check_turn_wait();
  recycling = argc == 4;
  caller = std::this_thread::get_id();
  caller_stack = std::string(argv[1]) == "direct" ? 512 * 1024 : 16 * 1024;
  ahead = std::string(argv[1]) == "ahead";
  assert(tl_session_dispatch_open() == 0);
  failure = argv[2];
  if (failure == "list") {
    check_list();
    return 0;
  }
  if (failure == "roots") {
    // Exercise the real address table and single-stage pipeline at 255
    // and 256 resident roots. No slot or cache access for the turn page.
    for (int i = 0; i < 256; ++i) {
      int args[] = {TL_RESIDENT, 100 + i, 0, TL_SCALAR, i, 0, TL_STEP, 0, 0};
      assert(!stream_test_pipeline(0, 0, args, 9, 1, 0, 1, -1));
      assert(gets == i + 1 && tl_session_nmaps == gets && seen.empty());
    }
    assert(!tl_session_address(9)); // table is full
    assert(!stream_test_close(0) && puts_count == 256);
    return 0;
  }
  ranges = failure.find("range") == 0;
  bool guarded = failure == "guard" || failure == "guard_keep";
  dynamic = failure.find("stop") == 0 || guarded;
  for (int fd = 1; fd <= 3; ++fd)
    assert(tl_stream_register(fd, 256, fd == 2) == 0);
  std::vector<int32_t> schedule;
  bool wrap = failure == "stop_wrap";
  if (guarded) {
    // The false guard on stage 1 is resolved only after stage 0 has
    // finished prefetching. Stage 2 either needs both maps or neither.
    schedule = {0,           2, 1, TL_STEP,     0, 0, 1,       1,   3,
                TL_STREAMED, 1, 0, TL_STREAMED, 2, 0, TL_WHEN, 100, 4};
    if (failure == "guard_keep")
      schedule.insert(schedule.end(),
                      {2, 1, 2, TL_STREAMED, 1, 0, TL_STREAMED, 2, 0});
    else
      schedule.insert(schedule.end(), {2, 2, 1, TL_STEP, 0, 0});
  } else if (wrap) {
    schedule = {0, 1, 2, TL_STREAMED, 1, 0, TL_STREAMED, 2, 0,
                1, 2, 1, TL_STEP,     0, 0};
  } else {
    // Keep fd 2 over consecutive stages. The next step reacquires fd 1.
    int index = 0;
    bool keep = !ranges || failure == "range_keep";
    // A dynamic step retains its last fd for the next step's first stage.
    // On stop, only shutdown can release that mapping.
    for (int fd : {1, 2, keep ? 2 : 3, dynamic ? 1 : 3}) {
      schedule.insert(schedule.end(), {index, 0, 3, TL_STREAMED, fd, 128,
                                       TL_SCALAR, fd, 0, TL_STEP, 17, 0});
      index += index == 0 ? 2 : 1; // another process owns turn 1
    }
  }
  std::thread service;
  if (dynamic) {
    schedule_page[0] = tl_sched::version;
    schedule.insert(schedule.begin(), {10, 0, 1});
  }
  if (recycling) {
    schedule.insert(schedule.begin(), {9, 0});
    if (failure != "iova_timeout")
      service = std::thread(serve);
  }
  bool single = guarded || recycling || failure == "single" ||
                (ranges && failure != "range_peer");
  int rc = tl_session_stages(schedule.data(), schedule.size(), 2,
                             guarded ? 3
                             : wrap  ? 2
                                     : 5,
                             single ? -1 : 9, failure == "budget" ? 255 : 512,
                             ahead | (failure == "timeout" ? 2 : 0) |
                                 (dynamic ? TL_DYNAMIC : 0) |
                                 (recycling ? TL_RECYCLE_IOVA : 0));
  if (service.joinable()) {
    if (wrap || guarded) {
      // The last retirement must already be acknowledged at RPC return.
      auto *line = turn + 128;
      assert(tl_gang::load(line + 64) == tl_gang::load(line));
    }
    stop = true;
    service.join();
    assert(grants == drops + (failure == "first" || failure == "next" ||
                              failure == "stuck" || failure == "stop_map" ||
                              failure == "stop_retire"));
  }
  if (failure == "stop_retire") {
    assert(rc == AEE_EFAILED && calls == 4 && live == 1 && mapped[1]);
    assert(!stream_test_release(0, 1) && !live);
  }
  if (failure == "stuck") {
    assert(rc && unmaps == 2 && live == 1 && mapped[1]);
    assert(stream_test_release(0, 1) && unmaps == 3);
    assert(tl_stream_find(1)->base == mapped[1] && live == 1);
    assert(stream_test_close(0) && unmaps == 4 && live == 1);
    assert(!resources_live && opened == closed);
    return 0;
  }
  assert(!live && peak <= 2 && !resources_live);
  if (guarded) {
    int expected = ahead || failure == "guard_keep" ? 2 : 0;
    assert(!rc && calls == 4 && !schedule_page[32]);
    assert(maps[1] == expected && maps[2] == expected && flushes == expected);
    assert(speculative == (ahead ? 4 : 0));
    assert(!recycling || (grants == 2 * expected && grants == drops));
  } else if (dynamic) {
    assert(schedule_page[32] == 1 && tl_sched_stop() != 0);
    if (wrap) {
      int expected_maps = ahead ? 2 : 1;
      assert(!rc && calls == 2 && speculative == (ahead ? 2 : 0));
      assert(maps[1] == expected_maps && maps[2] == expected_maps);
      assert(flushes == expected_maps);
      assert(!mapped[1] && !mapped[2]);
      if (recycling) {
        assert(grants == 2 * expected_maps && drops == grants);
        assert(!granted[1] && !granted[2]);
      }
    } else if (failure == "stop_kernel")
      assert(rc == 0x1003 && calls == 1);
    else if (failure == "stop_map")
      assert(rc == AEE_EFAILED && calls == 1);
    else {
      assert(rc == (failure == "stop" ? AEE_SUCCESS : AEE_EFAILED));
      assert(calls == 4 && flushes == 1);
      assert(maps[1] == 2 && maps[2] == 1 && !maps[3]);
      assert(!recycling || grants == 3);
      assert(speculative == (ahead ? 2 : 0));
    }
  } else if (ranges) {
    if (failure == "range") {
      assert(!rc && flushes == 0 &&
             offsets == std::vector<int>({64, 192, 64, 192}));
      assert(tl_stream_find(2)->host_write(128, 9) == 0);
      backing[2] = 13;
      calls = 0;
      // Drop the declaration. The remap must see the host write and the
      // previous range must not leak into this call.
      failure = "range_unmarked";
      assert(!tl_session_stages(schedule.data(), schedule.size(), 1, 5, -1, 512,
                                ahead));
      assert(invalidations[2] == 2 && flushes == 1 && offsets.size() == 4);
    } else if (failure == "range_error") {
      assert(rc && flushes == 1 && offsets == std::vector<int>({64}));
    } else if (failure == "range_kernel") {
      assert(rc == 0x1003 && flushes == 1 && offsets.empty());
    } else {
      assert(!rc && flushes == 2 && offsets.empty());
    }
  } else if (recycling) {
    if (failure == "none")
      assert(!rc && calls == 8 && grants == 6 && drops == 6);
    else if (failure == "iova_timeout")
      assert(rc && !calls && ticks >= 5 * 19200000ULL && turn[160] == 1);
    else
      assert(rc);
  } else if (failure == "none" || single) {
    assert(!rc && calls == 8 && flushes == 2);
    assert(maps[1] == 2 && maps[2] == 2 && maps[3] == 2);
    assert(speculative == (ahead ? 5 : 0));
    if (single)
      assert(seen.empty());
    else {
      assert((seen == std::vector<int>{0, 2, 3, 4, 5, 7, 8, 9}));
      assert(turn[0] == 10);
    }
    // The next call reuses two unchanged buffers and rewrites two ranges
    // of the third between calls. The prefetch path maps it on the helper.
    auto *weight = tl_stream_find(3);
    assert(weight->host_write(255, 2) == AEE_EBADPARM);
    assert(weight->host_write(136, 1) == 0);
    assert(weight->host_write(128, 4) == 0);
    backing[3] = 12;
    calls = 0;
    assert(!tl_session_stages(schedule.data(), schedule.size(), 2, 5, -1, 512,
                              ahead));
    assert(calls == 8 && !live && !resources_live);
    assert(invalidations[1] == 1 && invalidations[2] == 1 &&
           invalidations[3] == 2);
  } else if (failure == "timeout") {
    assert(rc == TL_STAGE_TIMEOUT && calls == 1 && turn[32] == 1);
    assert(ticks == 30 * 19200000ULL);
  } else if (failure == "peer") {
    assert(rc == TL_STAGE_GAVE_UP && calls == 1);
  } else {
    assert(rc && turn[0] == TL_TURN_FAILED);
    if (failure == "kernel")
      assert(rc == 0x1003);
    int expected = failure == "first" || failure == "budget" ||
                           failure == "take" || failure == "create"
                       ? 0
                   : failure == "cache" ? 3
                                        : 1;
    assert(calls == expected);
  }
  failure = "none";
  assert(!stream_test_close(0) && gets == puts_count);
  assert(created == joined && !semaphores && opened == closed);
}
