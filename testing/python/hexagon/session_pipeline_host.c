#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <unistd.h>
// Exercise the generated ARM pipeline handler, with real pthread launch/join.
// FastRPC and wire I/O are injected; this does not model DSP turn visibility.
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

typedef int AEEResult;
typedef uint64_t remote_handle64;
#define AEE_SUCCESS 0
#define MAX_PROCESSES 4
#define MAX_BUFFERS 4
static int g_processes, g_multiple_domains;
static remote_handle64 g_handles[MAX_PROCESSES];
static uint32_t turn_storage[1024];
static uint8_t *g_turn = (uint8_t *)turn_storage;
static int g_turn_fd = 99;
static int64_t g_last_run_ns;
static struct {
  void *ptr;
  int fd;
  unsigned procs, held;
  int recycle, streamed, dma_only;
  uint64_t size;
} g_buffers[MAX_BUFFERS];
// Legacy resident pipelines must never enter the IOVA service.
#define CDSP1_DOMAIN_ID 4
#define FASTRPC_MAP_FD_DELAYED 1
#define fastrpc_mmap(domain, fd, ptr, off, size, flags)                        \
  ((void)(ptr), abort(), -1)
#define fastrpc_munmap(...) (abort(), -1)
static struct {
  int domain;
} g_placement[MAX_PROCESSES];
static int fail_sync, sync_calls, replies, reply_status, allocations, frees;
static int injected[MAX_PROCESSES];
static atomic_int launched;
static pthread_t caller;
static int32_t wire[64];
static size_t wire_size, wire_read;
static uint32_t schedule_page[65536 / 4], control_page[65536 / 4];
static int page_syncs, fail_page, framed, requested[2];
static uint32_t done;
static uint8_t stopped;

static int read_full(int fd, void *out, size_t size) {
  assert(fd == 42 && wire_read + size <= wire_size);
  memcpy(out, (uint8_t *)wire + wire_read, size);
  wire_read += size;
  return 0;
}
static int reply(int fd, unsigned char status, const void *data, size_t size) {
  assert(fd == 42);
  framed = size != 0;
  if (framed) {
    const uint8_t *body = data;
    assert(status == 0 && size == 6);
    status = body[0];
    memcpy(&done, body + 1, 4);
    stopped = body[5];
  } else {
    assert(!data);
  }
  ++replies;
  reply_status = status;
  return 0;
}
static void *counted_malloc(size_t size) {
  void *p = malloc(size);
  assert(p);
  ++allocations;
  return p;
}
static void counted_free(void *p) {
  if (!p)
    return;
  ++frees;
  free(p);
}
static void *counted_calloc(size_t count, size_t size) {
  return memset(counted_malloc(count * size), 0, count * size);
}
static int sync_buffer(int id, uint64_t offset, uint64_t size, int writeback) {
  assert(id == 2 && !offset && (size == 1280 || size == 1024) && !writeback);
  assert(!atomic_load(&launched));
  return 0;
}
static int open_turn(void) { abort(); }
static int tl_session_x_sync(remote_handle64 h, int fd, uint32_t offset,
                             uint32_t size, int writeback) {
  if (fd == 101) {
    assert(h == (unsigned)page_syncs && !atomic_load(&launched));
    assert(!offset && size == sizeof(schedule_page) && !writeback);
    assert(schedule_page[0] == 2);
    for (unsigned i = 1; i < sizeof(schedule_page) / 4; ++i)
      assert(!schedule_page[i]);
    return page_syncs++ == fail_page ? 123 : AEE_SUCCESS;
  }
  assert(fd == g_turn_fd && offset == 0 && size == 256 && writeback == 0);
  assert(h == (remote_handle64)sync_calls && atomic_load(&launched) == 0);
  assert(turn_storage[0] == 0 && turn_storage[32] == 0);
  return sync_calls++ == fail_sync ? 123 : AEE_SUCCESS;
}
static AEEResult tl_session_x_pipeline(remote_handle64 h, int kernel,
                                       const int32_t *args, int args_len,
                                       int steps, int stage, int stages,
                                       int turn_fd) {
  assert(sync_calls == (stages == 1 ? 0 : g_processes) && fail_sync < 0);
  assert(h == (remote_handle64)stage && kernel == 7 && stages == g_processes);
  assert(args_len == 6 && args[0] == TEST_RESIDENT && args[1] == 100 + stage &&
         args[2] == 128 && args[3] == TEST_STEP && args[4] == 0 &&
         args[5] == 0);
  assert(steps == 4 && turn_fd == (stages == 1 ? -1 : g_turn_fd));
  assert((stages == 1) == !!pthread_equal(pthread_self(), caller));
  atomic_fetch_add(&launched, 1);
  if (injected[stage] == -1) {
    // Peer failed in transport before the skel could set TL_TURN_FAILED.
    for (int n = 0; n < 2000; ++n) {
      if (__atomic_load_n(turn_storage + 32, __ATOMIC_ACQUIRE))
        return TEST_TURN_GAVE_UP;
      struct timespec pause = {0, 1000000};
      nanosleep(&pause, NULL);
    }
    abort();
  }
  return injected[stage];
}

static AEEResult tl_session_x_stages(remote_handle64 h, const int32_t *schedule,
                                     int words, int steps, int total, int fd,
                                     uint32_t budget, int flags) {
  int p = (int)h;
  if (total == 1) {
    int32_t expected[] = {101, p, 3, 0, 3, 0, 1, 2, 7, 100, 124, 8, 100, 4};
    assert(steps == 4 && page_syncs == 2 && fd == 102 &&
           (flags & TEST_DEBUG_WORDS));
    assert(words == 14 && !memcmp(schedule, expected, sizeof(expected)));
    atomic_fetch_add(&launched, 1);
    return 0;
  }
  assert(p < 2 && steps == 4 && total == 2 && budget == 4096);
  if (flags & 16) {
    assert(schedule[0] == g_turn_fd && schedule[1] == p);
    schedule += 2;
    words -= 2;
  }
  if (flags & TEST_DYNAMIC) {
    assert(page_syncs == 2 && schedule[0] == 101 && schedule[1] == p);
    assert(schedule[2] == 3);
    schedule += 3;
    words -= 3;
    schedule_page[32 * (1 + p)] = requested[p];
    if (!p)
      schedule_page[32 * (1 + 7)] = 1; // never count a nonparticipant
  } else {
    assert(!page_syncs);
  }
  if (flags & 4) {
    assert(fd == 102 && !sync_calls && !!(flags & 8) == p);
    assert(schedule[0] == 2 && !schedule[1] && schedule[2] == 1 &&
           schedule[3] == 2);
    schedule += 4;
    words -= 4;
  } else {
    assert(fd == g_turn_fd && sync_calls == 2);
  }
  assert(words == 6 && schedule[0] == p && !schedule[1] && schedule[2] == 1);
  assert(schedule[3] == TEST_RESIDENT && schedule[4] == 100 && !schedule[5]);
  atomic_fetch_add(&launched, 1);
  if (injected[p] == -1) {
    for (int n = 0; n < 2000; ++n) {
      if (__atomic_load_n(turn_storage + 32, __ATOMIC_ACQUIRE))
        return TEST_TURN_GAVE_UP;
      struct timespec pause = {0, 1000000};
      nanosleep(&pause, NULL);
    }
    abort();
  }
  return injected[p];
}

static int sleeps;
static int count_sleep(const struct timespec *delay, struct timespec *rem) {
  assert(delay->tv_sec == 0 && delay->tv_nsec == 20000);
  ++sleeps;
  return nanosleep(delay, rem);
}
#define nanosleep count_sleep
#define malloc counted_malloc
#define calloc counted_calloc
#define free counted_free
#define recv(...) (errno = EAGAIN, -1)
// GENERATED_PIPELINE_LAUNCH
#undef nanosleep
static int serve_pipeline(int cli, unsigned char op) {
  // GENERATED_PIPELINE_HANDLER
  return 1;
}
#undef malloc
#undef calloc
#undef free

static void run_case(int processes, int sync_failure, int a, int b, int c,
                     int expected) {
  g_processes = processes;
  fail_sync = sync_failure;
  sync_calls = replies = allocations = frees = 0;
  atomic_store(&launched, 0);
  injected[0] = a;
  injected[1] = b;
  injected[2] = c;
  turn_storage[0] = UINT32_MAX; // Every attempt must initialize the turn anew.
  turn_storage[32] = UINT32_MAX;
  caller = pthread_self();
  wire[0] = processes;
  wire[1] = 4;
  size_t n = 2;
  for (int p = 0; p < processes; ++p) {
    g_handles[p] = p;
    g_buffers[p].ptr = turn_storage;
    g_buffers[p].fd = 100 + p;
    g_buffers[p].procs = 1u << p;
    int32_t stage[] = {7, p, 2, TEST_RESIDENT, p, 128, TEST_STEP, 0, 0};
    memcpy(wire + n, stage, sizeof(stage));
    n += sizeof(stage) / sizeof(stage[0]);
  }
  wire_size = n * sizeof(wire[0]);
  wire_read = 0;
  assert(serve_pipeline(42, TEST_PIPELINE_OP) == 0);
  assert(wire_read == wire_size && replies == 1 && !framed &&
         reply_status == expected);
  assert(allocations == processes && frees == allocations);
  assert(atomic_load(&launched) == (sync_failure < 0 ? processes : 0));
  assert(sync_calls == (processes == 1     ? 0
                        : sync_failure < 0 ? processes
                                           : sync_failure + 1));
  if (processes == 1)
    assert(turn_storage[0] == UINT32_MAX && turn_storage[32] == UINT32_MAX);
}

static void check_resident_deadline(void) {
  // No RPC publishes a failed turn. The agent watchdog must wake both
  // waiters, join them and close the connection without a kernel status.
  struct stage st[2] = {0};
  g_processes = 2;
  sync_calls = replies = allocations = frees = 0;
  fail_sync = -1;
  atomic_store(&launched, 0);
  for (int i = 0; i < g_processes; ++i) {
    injected[i] = -1;
    int32_t args[] = {TEST_RESIDENT, 100 + i, 128, TEST_STEP, 0, 0};
    st[i].args = counted_malloc(sizeof(args));
    memcpy(st[i].args, args, sizeof(args));
    st[i].kernel = 7;
    st[i].process = st[i].index = i;
    st[i].n = st[i].stages = 2;
    st[i].steps = 4;
    st[i].turn = g_turn_fd;
    st[i].deadline_ms = 6100;
  }
  assert(launch_pipeline(42, st, 2, 1) == 1);
  assert(!replies && allocations == frees && turn_storage[32] == 1);
  assert(atomic_load(&launched) == 2);
}

static void grouped(int flags, int edges, int page, int expected, int completed,
                    int stop) {
  g_processes = 2;
  g_multiple_domains = edges;
  sync_calls = page_syncs = replies = allocations = frees = 0;
  atomic_store(&launched, 0);
  int32_t header[] = {2, 4, 2, 4096, flags};
  memcpy(wire, header, sizeof(header));
  int n = 5;
  if (edges || (flags & 16))
    wire[n++] = 60000;
  if (flags & 16)
    wire[n++] = 65536;
  if (flags & TEST_DYNAMIC)
    wire[n++] = page;
  if (edges) {
    wire[n++] = 2;
    wire[n++] = 2;
    wire[n++] = 0;
  }
  for (int p = 0; p < 2; ++p) {
    g_placement[p].domain = edges ? 3 + p : 3;
    int32_t group[] = {p, 6, p, 0, 1, TEST_RESIDENT, 0, 0};
    memcpy(wire + n, group, sizeof(group));
    n += 8;
  }
  wire_size = n * 4;
  wire_read = 0;
  int rc = serve_stages(42, edges);
  assert(allocations == frees);
  if (expected < 0) {
    assert(rc && !page_syncs && !sync_calls && !replies && !launched);
    return;
  }
  assert(rc == (expected == TEST_STREAM_ERROR));
  assert(wire_read == wire_size && replies == 1 && reply_status == expected);
  assert(framed == !!(flags & TEST_DYNAMIC));
  if (framed)
    assert(done == (unsigned)completed && stopped == stop);
  assert(launched == (fail_sync < 0 && fail_page < 0 ? 2 : 0));
}

static void check_dynamic(void) {
  g_buffers[0].size = 128;
  g_buffers[0].procs = 3;
  g_buffers[1].ptr = schedule_page;
  g_buffers[1].procs = 3;
  g_buffers[1].size = sizeof(schedule_page);
  g_buffers[2].ptr = control_page;
  g_buffers[2].procs = 3;
  g_buffers[2].size = sizeof(control_page);
  fail_page = -1;
  // Invalid flags, ids, sizes, registrations, participant masks and aliases.
  grouped(64, 0, 1, -1, 0, 0);
  for (int id = -1; id <= MAX_BUFFERS; ++id)
    if (id != 1 && id != 2)
      grouped(TEST_DYNAMIC, 0, id, -1, 0, 0);
  grouped(TEST_DYNAMIC, 1, 2, -1, 0, 0);
  g_buffers[0].size = sizeof(schedule_page);
  grouped(TEST_DYNAMIC, 0, 0, -1, 0, 0);
  g_buffers[0].size = 128;
  g_buffers[1].streamed = 1;
  grouped(TEST_DYNAMIC, 0, 1, -1, 0, 0);
  g_buffers[1].streamed = 0;
  g_buffers[1].procs = 1;
  grouped(TEST_DYNAMIC, 1, 1, -1, 0, 0);
  g_buffers[1].procs = 3;
  memset(schedule_page, 0xaa, sizeof(schedule_page));
  grouped(1, 0, 0, 0, 4, 0);
  assert(schedule_page[0] == 0xaaaaaaaa);
  requested[0] = 4;
  requested[1] = 2;
  grouped(TEST_DYNAMIC, 0, 1, 0, 2, 1);
  requested[1] = 0;
  grouped(TEST_DYNAMIC | 16, 1, 1, 0, 4, 1);
  requested[0] = 0;
  grouped(TEST_DYNAMIC, 0, 1, 0, 4, 0);
  requested[0] = 1;
  injected[1] = TEST_KERNEL_STATUS_BASE + 7;
  grouped(TEST_DYNAMIC, 0, 1, 7, 1, 1);
  injected[1] = 123;
  grouped(TEST_DYNAMIC, 0, 1, TEST_STREAM_ERROR, 1, 1);
  injected[0] = -1; // transport failure must still signal abort
  grouped(TEST_DYNAMIC, 0, 1, TEST_STREAM_ERROR, 1, 1);
  injected[0] = injected[1] = 0;
  fail_page = 1;
  grouped(TEST_DYNAMIC, 0, 1, TEST_STREAM_ERROR, 4, 0);
  fail_page = -1;
  fail_sync = 0;
  grouped(TEST_DYNAMIC, 0, 1, 255, 4, 0);
}

static void check_words(void) {
  // The old resident and grouped requests cannot contain indirect scalars.
  g_multiple_domains = 0;
  int32_t plain[] = {1, 1, 1, 0, 1, 7, 0, 4};
  int32_t group[] = {1, 1, 1, 4096, 1, 0, 6, 0, 1, 1, 7, 0, 4};
  sync_calls = page_syncs = replies = allocations = frees = 0;
  atomic_store(&launched, 0);
  wire_read = 0;
  wire_size = sizeof(plain);
  memcpy(wire, plain, wire_size);
  assert(serve_pipeline(42, TEST_PIPELINE_OP));
  wire_read = 0;
  wire_size = sizeof(group);
  memcpy(wire, group, wire_size);
  assert(serve_stages(42, 0));
  assert(!launched && !sync_calls && !page_syncs && !replies &&
         allocations == frees);

  // A single guarded gang. Both the scalar and guard ids must resolve to
  // fd 100 in both PDs before the first RPC starts.
  g_multiple_domains = 1;
  g_placement[1].domain = 4;
  fail_sync = -1;
  int32_t valid[] = {2,     4,   1,   4096, TEST_DYNAMIC | TEST_DEBUG_WORDS,
                     60000, 1,   2,   0,    0,
                     9,     0,   1,   2,    7,
                     0,     124, 8,   0,    4,
                     1,     9,   0,   1,    2,
                     7,     0,   124, 8,    0,
                     4};
  // Corrupt one field of the second member (or a gang guard).
  int32_t faults[][2] = {
      {23, 0},   {23, 2}, // word for pointer or float
      {25, 8},   {26, -1}, {26, 1},   {26, 2},  {26, MAX_BUFFERS},
      {27, -4},  {27, 3},  {27, 128}, {28, 7},  {28, 9},
      {29, 1},   {30, 8}, // unknown or mismatched guard
      {17, 9},   {18, 1},  {18, 2},   {19, -4}, {19, 3},
      {19, 128}, {21, 6}, // missing second guard
  };
  int n = sizeof(faults) / sizeof(faults[0]);
  for (int i = 0; i <= n + 2; ++i) {
    memcpy(wire, valid, sizeof(valid));
    wire_size = sizeof(valid);
    wire_read = 0;
    sync_calls = page_syncs = replies = allocations = frees = 0;
    atomic_store(&launched, 0);
    if (i < n) {
      wire[faults[i][0]] = faults[i][1];
      if (faults[i][0] == 21) {
        wire[24] = 1;
        wire_size -= 12;
      }
    }
    g_buffers[0].streamed = i == n;
    g_buffers[0].procs = i == n + 1 ? 1 : 3;
    int rc = serve_stages(42, 1);
    assert(allocations == frees);
    if (i == n + 2)
      assert(!rc && launched == 2 && framed && !reply_status && done == 4);
    else
      assert(rc && !launched && !sync_calls && !page_syncs && !replies);
  }
}

int main(int argc, char **argv) {
  configure_service();
  if (argc == 3 && !strcmp(argv[1], "poll")) {
    int sleep = !strcmp(argv[2], "sleep");
    assert((service_cpu == -1) == !!strcmp(argv[2], "default"));
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    service_idle(1); // Waits 20 us, in the kernel only in sleep mode.
    clock_gettime(CLOCK_MONOTONIC, &end);
    assert((end.tv_sec - start.tv_sec) * 1000000000LL + end.tv_nsec -
               start.tv_nsec >=
           20000);
    assert(sleeps == sleep);
    service_idle(0); // A blocked final drain still backs off.
    assert(sleeps == sleep + 1);
    return 0;
  }
#ifdef __linux__
  if (argc == 3 && !strcmp(argv[1], "cpu")) {
    uint64_t allowed[TL_CPU_WORDS] = {(1u << 1) | (1u << 3)};
    printf("%d\n", smallest_cpu(argv[2], allowed));
    return 0;
  }
#endif
  // Isolate either fault when checking that an older handler fails this test.
  if (argc == 2) {
    assert(strcmp(argv[1], "sync") == 0 || strcmp(argv[1], "giveup") == 0);
    if (strcmp(argv[1], "sync") == 0)
      run_case(2, 0, 0, 0, 0, 255);
    else
      run_case(1, -1, TEST_TURN_GAVE_UP, 0, 0, 255);
    return 0;
  }
  assert(argc == 1);
  run_case(1, -1, 0, 0, 0, 0);
  run_case(3, -1, 0, 0, 0, 0);
  run_case(2, 0, 0, 0, 0, 255);
  run_case(3, 1, 0, 0, 0, 255);
  run_case(3, 2, 0, 0, 0, 255);
  run_case(1, -1, TEST_TURN_GAVE_UP, 0, 0, 255);
  run_case(3, -1, 0, TEST_TURN_GAVE_UP, 0, 255);
  run_case(3, -1, TEST_TURN_GAVE_UP, TEST_TURN_GAVE_UP, TEST_TURN_GAVE_UP, 255);
  run_case(3, -1, TEST_TURN_GAVE_UP, TEST_KERNEL_STATUS_BASE + 7,
           TEST_KERNEL_STATUS_BASE + 8, 7);
  run_case(3, -1, TEST_KERNEL_STATUS_BASE + 8, TEST_TURN_GAVE_UP,
           TEST_KERNEL_STATUS_BASE + 7, 8);
  run_case(3, -1, -1, 123, -1, 255);
  check_resident_deadline();
  // Failures must not retain request allocations or poison the next request.
  run_case(1, -1, 0, 0, 0, 0);
  run_case(3, -1, 0, 0, 0, 0);
  check_dynamic();
  check_words();
  stop_callers();
  puts("generated pipeline cases passed");
  return 0;
}
