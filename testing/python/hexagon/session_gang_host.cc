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
// One read-only fd per PD, retained across all uses until shutdown.
alignas(128) static thread_local uint8_t weight[128];
static thread_local int maps, drops;
static int qurt_mem_cache_clean(qurt_addr_t addr, int size, int how, int) {
  assert(addr == (qurt_addr_t)weight && size == 128);
  assert(how == QURT_MEM_CACHE_INVALIDATE);
  return 0;
}
static int HAP_munmap(void *base, int size) {
  assert(base == weight && size == 128 && ++drops == 1);
  return 0;
}
static void *HAP_mmap(void *, int size, int, int, int fd, int) {
  assert(fd == 97 && size == 128 && ++maps == 1);
  return weight;
}
static qurt_sem_t *tl_stage_wake;
#define QURT_TIMER_MIN_DURATION 100uL
static std::atomic<bool> sleeping;
static void qurt_sleep(int us) {
  assert(us >= QURT_TIMER_MIN_DURATION);
  sleeping = true;
  std::this_thread::sleep_for(std::chrono::microseconds(us));
}
static uint64_t HAP_perf_get_qtimer_count() {
  // Accelerate the five-second timeout for missing peers and unequal barrier
  // counts.
  using namespace std::chrono;
  auto us = duration_cast<microseconds>(steady_clock::now().time_since_epoch())
                .count();
  return us * (failure == "missing" || failure == "unequal" || failure == "full"
                   ? 1920
                   : 19);
}
alignas(128) static uint32_t page[1024];
#include <tl_templates/hexagon/schedule.h>
alignas(128) static uint32_t dynamic_page[tl_sched::bytes / 4];
alignas(128) static uint32_t state[32];
static uint8_t *tl_session_address(int fd) {
  if (fd == 96)
    return (uint8_t *)state;
  if (fd == 98)
    return (uint8_t *)dynamic_page;
  assert(fd == 99);
  return (uint8_t *)page;
}
#define TL_TURN_FAILED UINT32_MAX
static uint32_t tl_turn_read(volatile uint32_t *word) {
  return tl_gang::load(word);
}
static void tl_turn_write(volatile uint32_t *word, uint32_t value) {
  tl_gang::publish(word, value);
}
static int tl_session_dispatch_run(int kernel, void **args);
// GENERATED_SCHEDULER

static constexpr int steps = 100;
static std::atomic<int> entered[2], progress[2], active[2], slots[2];
static int data[2];
static int depth;
static thread_local int domain;
enum {
  gang,
  produce,
  consume,
  before,
  after,
  emit,
  toggle,
  odd,
  even,
  never,
  pair_words,
  mark,
  join,
  tail,
  grouped
};
static int action, ran[2][3];

static thread_local int process;
static int visits[2][3], request[2];
static bool overlap, enabled;
static int cancel_at;

static int tl_session_dispatch_run(int kernel, void **args) {
  int k = (int)(intptr_t)args[0];
  int d = domain;
  assert(active[d].fetch_add(1) == 0); // two PDs on one DSP must never overlap
  int status = 0;
  switch (kernel) {
  case grouped:
    assert(progress[d]++ == k);
    if (k == 1 && d && failure == "delay")
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (k == 1 && d && failure == "middle")
      status = 0x1003;
    break;
  case toggle:
    assert(ran[process][0]++ == k);
    tl_gang::publish(state, k % 2 ? -3 : 0);
    tl_gang::publish(state + 2, -11 - k);
    if (k == 4 && action == 1)
      assert(!tl_sched_stop());
    if (k == 4 && action == 2)
      tl_gang::publish(tl_gang::line(dynamic_page, tl_sched::cancel), 1);
    break;
  case odd:
  case even:
    assert((kernel == odd) == (k % 2 == 1));
    assert((intptr_t)args[1] == -11 - k);
    ++ran[process][kernel == odd ? 1 : 2];
    if (tl_gang::active.control)
      assert(!tl_gang_barrier(page));
    break;
  case never:
    abort();
  case pair_words:
    assert(k == (ran[0][2] % 2 ? -3 : 0));
    assert((intptr_t)args[1] == -11 - ran[0][2]);
    ++ran[0][2];
    break;
  case emit:
    // Ignore the return code, as T.evaluate does.
    for (int i = 0; i < 257; ++i)
      tl_sched_emit(-7, -i);
    break;
  case mark:
  case join:
  case tail:
    assert(args[1] == weight && maps == 1 && drops == 0);
    assert(visits[process][kernel - mark]++ == k);
    if (!enabled)
      assert(tl_sched_stop() != 0);
    if (kernel == mark && k == cancel_at) {
      if (overlap)
        assert(tl_gang::wait(page, tl_gang::line(page, 9), k) == tl_gang::ok);
      assert(!tl_sched_cancelled());
      tl_gang::publish(tl_gang::line(dynamic_page, tl_sched::cancel), 1);
      assert(tl_sched_cancelled());
    }
    if (enabled) {
      assert(!tl_sched_emit(-kernel, k));
      if (cancel_at >= 0 && k >= cancel_at)
        assert(tl_sched_cancelled());
    }
    if (k == request[process]) {
      // Force a producer to finish k+1 before the consumer stops at k.
      if (overlap && process == 1 && k + 1 < steps)
        assert(tl_gang::wait(page, tl_gang::line(page, 6), k + 2) ==
               tl_gang::ok);
      assert(!tl_sched_stop() && !tl_sched_stop());
    }
    if (kernel == join)
      assert(!tl_gang_barrier(page));
    break;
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
    int n = kernel >= mark ? 2 : 1;
    schedule.insert(schedule.end(), {stage, kernel, n, TL_STEP, 0, 0});
    if (n == 2)
      schedule.insert(schedule.end(), {TL_STREAMED, 97, 0});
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
  for (auto &word : dynamic_page)
    word = 0;
  dynamic_page[0] = tl_sched::version;
}

enum shape { single, strict, mixed, paired, ring };

static void check_guards(shape kind, int stop, bool debug) {
  reset();
  action = stop;
  for (auto &counts : ran)
    for (int &n : counts)
      n = 0;
  int last = kind == single ? 0 : 1;
  int done = stop ? 5 : 9;
  auto run = [&](int p) {
    process = p;
    domain = kind == strict ? 0 : p;
    int flags = TL_DYNAMIC | (debug ? TL_DEBUG_WORDS : 0);
    std::vector<int32_t> plan{98, p, last ? 3 : 1};
    if (kind == mixed)
      flags |= TL_BOUND_TURN_WAIT;
    if (kind == paired || kind == ring) {
      // Returning to PD 0 for the tail orders the next write after both
      // readers, even with a depth-two ring.
      flags |= TL_EDGE_SCHEDULE | (p ? TL_SECOND_DSP : 0);
      int depth = kind == ring ? 2 : 0;
      plan.insert(plan.end(), {depth, depth, depth, depth, 0, 1, 1,
                               kind == paired ? 3 : 2, 2, 1});
    }
    if (!p)
      plan.insert(plan.end(),
                  {0, never, 1, TL_WHEN, 96, 4, 1, toggle, 1, TL_STEP, 0, 0});
    if (p == last || kind == paired)
      plan.insert(plan.end(),
                  {2, odd, 3, TL_STEP, 0, 0, TL_WORD, 96, 8, TL_WHEN, 96, 0});
    if (p == last)
      plan.insert(plan.end(), {3, even, 3, TL_STEP, 0, 0, TL_WORD, 96, 8,
                               TL_UNLESS, 96, 0});
    if (!p)
      plan.insert(plan.end(), {4, never, 1, TL_WHEN, 96, 4});
    assert(!tl_session_stages(plan.data(), plan.size(), 9, 5, last ? 99 : -1,
                              4096, flags));
    assert(!tl_sched::active.base && !tl_gang::active.control);
  };
  if (last) {
    std::thread peer(run, 1);
    run(0);
    peer.join();
  } else {
    run(0);
  }
  assert(!page[32] && ran[0][0] == done);
  assert(ran[last][1] == done / 2 && ran[last][2] == (done + 1) / 2);
  if (kind == paired) {
    assert(ran[0][1] == done / 2);
    for (unsigned p : {0, 1}) {
      // The last step skipped the gang. No new arrival, both done.
      assert(*tl_gang::line(page, 4 + p) == (unsigned)((done - 2) * 5 + 3));
      assert(*tl_gang::line(page, 10 + p) == (unsigned)done);
    }
  }
  if (kind == mixed || kind == strict)
    assert(page[0] == (unsigned)done * 5);
  assert(*tl_gang::line(dynamic_page, tl_sched::cancel) == (stop == 2));
  for (int p = 0; p <= last; ++p) {
    auto *records = tl_gang::line(dynamic_page, tl_sched::rings) + 1024 * p;
    unsigned n = 0;
    auto expect = [&](int k, int stage, int tag, int value) {
      auto *event = records + 4 * n++;
      assert((int)event[0] == k && (int)event[1] == stage);
      assert((int)event[2] == tag && (int)event[3] == value);
    };
    for (int k = 0; debug && k < done; ++k) {
      if (!p)
        expect(k, 0, TL_GUARD_TAG, 0);
      for (int stage : {2, 3})
        if (p == last || (stage == 2 && kind == paired)) {
          expect(k, stage, TL_GUARD_TAG, k % 2 ? -3 : 0);
          expect(k, stage, TL_WORD_TAG, -11 - k);
        }
      if (!p)
        expect(k, 4, TL_GUARD_TAG, 0);
    }
    assert(*tl_gang::line(dynamic_page, tl_sched::writes + p) == n);
  }
}

static void check_stop(shape kind, int a, int b, bool dynamic = true,
                       int cancel = -1) {
  reset();
  cancel_at = cancel;
  if (cancel == -2)
    *tl_gang::line(dynamic_page, tl_sched::cancel) = 1;
  // An unrelated process must never contribute to a stop decision.
  *tl_gang::line(dynamic_page, tl_sched::stops + 7) = 1;
  for (auto &counts : visits)
    for (int &n : counts)
      n = 0;
  request[0] = a;
  request[1] = b;
  enabled = dynamic;
  overlap = kind == ring;
  int total = kind == paired ? 3 : 2;
  auto run = [&](int p) {
    process = p;
    domain = kind == strict ? 0 : p;
    if (!tl_stream_count)
      assert(!tl_stream_register(97, sizeof(weight), 0));
    maps = drops = 0;
    pd local{domain, {}};
    if (dynamic)
      local.schedule = {98, p, kind == single ? 1 : 3};
    int flags = dynamic ? TL_DYNAMIC : 0;
    if (kind >= mixed)
      flags |= TL_BOUND_TURN_WAIT;
    if (kind == paired || kind == ring) {
      flags |= TL_EDGE_SCHEDULE | (p ? TL_SECOND_DSP : 0);
      if (kind == paired)
        local.schedule.insert(local.schedule.end(), {0, 0, 0, 1, 3, 2});
      else
        local.schedule.insert(local.schedule.end(), {2, 0, 1, 2});
    }
    if (!p)
      local.member(0, mark);
    if (kind == paired)
      local.member(1, join);
    if (p || kind == single)
      local.member(total - 1, tail);
    assert(!tl_session_stages(local.schedule.data(), local.schedule.size(),
                              steps, total, kind == single ? -1 : 99, 4096,
                              flags));
    assert(!tl_gang::active.control && tl_sched_stop() != 0);
    assert(tl_sched_emit(0, 0) != 0 && !tl_sched_cancelled());
    assert(maps == 1 && drops == 1 && !tl_stream_find(97)->base);
  };
  if (kind == single) {
    run(0);
  } else {
    std::thread peer(run, 1);
    run(0);
    peer.join();
  }
  assert(!page[32]);
  int done = steps;
  for (int p : {0, 1}) {
    auto *line = tl_gang::line(dynamic_page, tl_sched::stops + p);
    if (cancel == -1 || cancel == steps - 1)
      assert(*line == (unsigned)(request[p] + 1));
    if (*line)
      done = std::min(done, (int)*line);
    unsigned n = 0;
    if (dynamic) {
      auto *ring = tl_gang::line(dynamic_page, tl_sched::rings) + p * 1024;
      for (int k = 0; k < steps; ++k)
        for (int i = 0; i < 3; ++i)
          if (visits[p][i] > k) {
            assert(ring[4 * n] == (unsigned)k);
            assert(ring[4 * n + 1] == (unsigned)(i == 2 ? total - 1 : i));
            assert((int)ring[4 * n + 2] == -(mark + i));
            assert(ring[4 * n + 3] == (unsigned)k);
            ++n;
          }
    }
    assert(*tl_gang::line(dynamic_page, tl_sched::writes + p) == n);
  }
  if (cancel != -1)
    assert(done == (cancel == -2 ? 1 : cancel + 1));
  int producer = overlap && b >= 0 ? std::min(done + 1, steps) : done;
  if (overlap && cancel >= 0)
    assert(visits[0][0] >= done && visits[0][0] <= done + 1);
  else
    assert(visits[0][0] == producer);
  assert(visits[kind != single][2] == done);
  if (kind == paired)
    assert(visits[0][1] == done && visits[1][1] == done);
}

static void check_word_arguments() {
  reset();
  action = ran[0][0] = ran[0][2] = 0;
  int32_t plan[] = {98, 0,          1, 0,       toggle, 1, TL_STEP, 0,  0,
                    1,  pair_words, 2, TL_WORD, 96,     0, TL_WORD, 96, 8};
  auto run = [&] {
    return tl_session_stages(plan, sizeof(plan) / 4, 8, 2, -1, 4096,
                             TL_DYNAMIC | TL_DEBUG_WORDS);
  };
  assert(!run() && ran[0][2] == 8);
  auto *records = tl_gang::line(dynamic_page, tl_sched::rings);
  assert(*tl_gang::line(dynamic_page, tl_sched::writes) == 16);
  for (int i = 0; i < 16; ++i) {
    assert(records[4 * i] == (unsigned)i / 2 && records[4 * i + 1] == 1);
    assert((int)records[4 * i + 2] == TL_WORD_TAG);
    assert((int)records[4 * i + 3] == (i % 2       ? -11 - i / 2
                                       : i / 2 % 2 ? -3
                                                   : 0));
  }
  // Debug publication is subject to the same timeout as a kernel emit.
  reset();
  ran[0][0] = ran[0][2] = 0;
  *tl_gang::line(dynamic_page, tl_sched::writes) = 256;
  failure = "full";
  assert(run() == TL_STAGE_TIMEOUT);
  assert(!ran[0][2] && !tl_sched::active.base);
  failure.clear();
}

static void check_backpressure() {
  pd local{0, {98, 7, 1 << 7}};
  local.member(0, emit);
  for (int invalid : {0, 1, 256, -1}) {
    local.schedule[2] = invalid;
    assert(tl_session_stages(local.schedule.data(), local.schedule.size(), 1, 1,
                             -1, 4096, TL_DYNAMIC) == AEE_EBADPARM);
  }
  local.schedule[2] = 1 << 7;
  auto *writes = tl_gang::line(dynamic_page, tl_sched::writes + 7);
  auto *reads = tl_gang::line(dynamic_page, tl_sched::reads + 7);
  auto *ring = tl_gang::line(dynamic_page, tl_sched::rings) + 7 * 1024;
  for (int mode : {0, 1, 2}) {
    reset();
    sleeping = false;
    failure = mode == 2 ? "full" : "";
    std::thread consumer([&] {
      while (!sleeping)
        std::this_thread::yield();
      assert(tl_gang::load(writes) == 256);
      for (int i = 0; i < 256; ++i)
        assert((int)ring[4 * i + 2] == -7 && (int)ring[4 * i + 3] == -i);
      if (!mode)
        tl_gang::publish(reads, 1);
      if (mode == 1)
        tl_gang::publish(page + 32, 1);
    });
    auto rc = tl_session_stages(local.schedule.data(), local.schedule.size(), 1,
                                1, mode == 1 ? 99 : -1, 4096, TL_DYNAMIC);
    consumer.join();
    assert(rc == (mode == 2 ? TL_STAGE_TIMEOUT
                  : mode    ? TL_STAGE_GAVE_UP
                            : AEE_SUCCESS));
    assert(*tl_gang::line(dynamic_page, tl_sched::single_abort) == (mode == 2));
    assert(*writes == (mode ? 256 : 257) && (int)ring[3] == (mode ? 0 : -256));
    assert(!tl_sched::active.base);
  }
  failure.clear();
}

// Inject a stop only after the real wait has begun sleeping. No peer
// ever publishes the missing dependency, turn, slot or arrival.
static void check_waiters() {
  for (int test = 0; test < 5; ++test) {
    reset();
    sleeping = false;
    std::thread writer([] {
      while (!sleeping)
        std::this_thread::yield();
      tl_gang::publish(tl_gang::line(dynamic_page, tl_sched::stops + 7), 2);
    });
    tl_sched::stop_check stop{dynamic_page, 2, 1u << 7, 7, false};
    if (test < 2) {
      assert(tl_turn_wait(page, 4, page + 32, test != 0, stop) ==
             TL_TURN_STOPPED);
    } else {
      int depth[] = {2, 0}, mask[] = {1, 2};
      tl_stage_edges edges{page, depth, mask, 2, 0, 0, 0};
      tl_gang::publish(edges.done(0, 0), 2);
      if (test == 4) {
        mask[0] = 3;
        tl_gang::publish(edges.done(0, 1), 2);
        tl_gang::publish(edges.done(1, 1), 1);
      }
      unsigned stage = test == 2 ? 1 : 0;
      auto ready = edges.start(stop, stage);
      if (ready == tl_gang::ok)
        ready = edges.admit(stop, stage);
      assert(ready == tl_gang::stopped);
    }
    writer.join();
    assert(!page[32] && !tl_gang::active.control);
  }
}

static void check_lists() {
  auto run = [](unsigned rank, int timeout) {
    domain = rank;
    std::vector<int32_t> plan{timeout};
    for (int i = 0; i < 3; ++i)
      plan.insert(plan.end(), {6, 1, 0, grouped, 1, TL_SCALAR, i, 0});
    return tl_lists::run(plan.data(), plan.size(), 3, 99, 4096, rank);
  };
  reset();
  sleeping = false;
  assert(run(0, 1) == TL_STAGE_TIMEOUT && sleeping && progress[0] == 1);
  assert(run(1, 1) == TL_STAGE_GAVE_UP && !progress[1]);
  for (auto mode : {"delay", "middle", ""}) {
    reset();
    failure = mode;
    sleeping = false;
    int left;
    std::thread peer([&] { left = run(0, 8); });
    int right = run(1, 8);
    peer.join();
    if (failure == "middle") {
      assert(right == 0x1003 && left == TL_STAGE_GAVE_UP);
      assert(progress[1] == 2 && progress[0] <= 2);
    } else {
      assert(!left && !right && progress[0] == 3 && progress[1] == 3);
    }
  }
}

int main() {
  check_lists();
  assert(tl_gang::line(dynamic_page, 1) ==
         dynamic_page + TEST_LINE_BYTES / sizeof(uint32_t));
  assert(tl_sched_stop() != 0);
  assert(tl_sched_emit(-1, -1) != 0 && !tl_sched_cancelled());
  tl_sched::active = {dynamic_page, 7, 5, 0, 0, page, tl_gang::ok};
  auto *line = tl_gang::line(dynamic_page, tl_sched::stops + 7);
  *line = 2;
  assert(!tl_sched_stop() && *line == 2);
  tl_sched::active = {};
  check_waiters();
  check_word_arguments();
  check_backpressure();
  for (auto kind : {single, strict, mixed, paired, ring}) {
    check_guards(kind, 0, false);
    for (int stop : {0, 1, 2})
      check_guards(kind, stop, true);
    for (int cancel : {-2, steps / 2, steps - 1})
      check_stop(kind, -1, -1, true, cancel);
    for (int k : {0, steps / 2, steps - 1}) {
      check_stop(kind, k, -1);
      if (kind != single) {
        check_stop(kind, -1, k);
        check_stop(kind, kind == ring && k + 1 < steps ? k + 1 : k, k);
      }
    }
    check_stop(kind, -1, -1);
    check_stop(kind, -1, -1, false);
  }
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
