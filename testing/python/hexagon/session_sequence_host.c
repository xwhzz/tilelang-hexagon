#define _DEFAULT_SOURCE
// Execute the generated ARM agent natively with a cache-aware fake DSP.
// Each allocation has distinct CPU and DSP bytes. Omitting either side of
// Copy's cache protocol corrupts the resident recurrence tested by Python.
#include <pthread.h>
#include <sys/socket.h>
static ssize_t test_send(int, const void *, size_t, int);
static int test_pthread_create(pthread_t *, const pthread_attr_t *,
                               void *(*)(void *), void *);
static int test_pthread_join(pthread_t, void **);
#define pthread_create test_pthread_create
#define pthread_join test_pthread_join
#define send test_send
#include "agent.c"
#undef send
#undef pthread_create
#undef pthread_join
#include <assert.h>

static uint32_t blocked, retired;
static ssize_t test_send(int fd, const void *data, size_t n, int flags) {
  assert(flags == MSG_DONTWAIT);
  if (getenv("TL_TEST_SLOW_IOVA")) {
    // Withhold socket space until the same thread retires a grant.
    if (!retired) {
      __atomic_store_n(&blocked, 1, __ATOMIC_RELEASE);
      errno = EAGAIN;
      return -1;
    }
    if (n > 13)
      n = 13; // resume even in the middle of a record
  }
  return send(fd, data, n, flags);
}

#define TRACE(...)                                                             \
  do {                                                                         \
    if (getenv("TL_TEST_TRACE"))                                               \
      fprintf(stderr, __VA_ARGS__);                                            \
  } while (0)

struct allocation {
  uint8_t *host, *dsp[MAX_PROCESSES], *valid[MAX_PROCESSES],
      *dirty[MAX_PROCESSES];
  size_t size, lines;
  int fd;
  int mapped[MAX_PROCESSES], delayed[MAX_PROCESSES], recycle[MAX_PROCESSES];
};
static struct allocation memory[1024];
static int next_fd = 100, runs, acquires, releases, lease, sync_failure;
static int pipeline_calls, thread_attempts, threads_created, threads_joined;
static int last_pipeline_process = -1;
static int last_pipeline_scalar_kind, last_pipeline_scalar_value;

// Force the first scan to occur after the final RPC returned.
static void *defer_service(void *arg) {
  struct launch_gate *gate = ((struct stage *)arg)->gate;
  const struct timespec delay = {0, 50000};
  for (;;) {
    pthread_mutex_lock(&gate->mutex);
    int done = gate->remaining == 1;
    pthread_mutex_unlock(&gate->mutex);
    if (done)
      return run_dynamic(arg);
    nanosleep(&delay, NULL);
  }
}

static int test_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                               void *(*entry)(void *), void *arg) {
  const char *fail_after = getenv("TL_TEST_FAIL_CREATE_AFTER");
  if (fail_after && thread_attempts++ == atoi(fail_after))
    return 11;
  if (entry == run_dynamic && getenv("TL_TEST_FINAL_DRAIN"))
    entry = defer_service;
  int status = pthread_create(thread, attr, entry, arg);
  if (status == 0)
    ++threads_created;
  return status;
}
static int test_pthread_join(pthread_t thread, void **result) {
  int status = pthread_join(thread, result);
  if (status == 0)
    ++threads_joined;
  return getenv("TL_TEST_FAIL_JOIN") ? EINVAL : status;
}

static struct allocation *by_fd(int fd) {
  for (int i = 0; i < 1024; ++i)
    if (memory[i].host && memory[i].fd == fd)
      return &memory[i];
  return 0;
}
void *rpcmem_alloc(int heap, int flags, int size) {
  (void)heap;
  (void)flags;
  for (int i = 0; i < 1024; ++i)
    if (!memory[i].host) {
      struct allocation *m = &memory[i];
      m->size = (size_t)size;
      m->lines = (m->size + 127) / 128;
      m->host = calloc(1, m->size);
      for (int p = 0; p < MAX_PROCESSES; ++p) {
        m->dsp[p] = calloc(1, m->size);
        m->valid[p] = calloc(m->lines, 1);
        m->dirty[p] = calloc(m->lines, 1);
        assert(m->dsp[p] && m->valid[p] && m->dirty[p]);
      }
      m->fd = next_fd++;
      assert(m->host);
      return m->host;
    }
  return 0;
}
int rpcmem_to_fd(void *p) {
  for (int i = 0; i < 1024; ++i)
    if (memory[i].host == p)
      return memory[i].fd;
  return -1;
}
void rpcmem_free(void *p) {
  for (int i = 0; i < 1024; ++i)
    if (memory[i].host == p) {
      if (getenv("TL_TEST_RELEASE_TRACE"))
        TRACE("free %d\n", memory[i].fd);
      free(memory[i].host);
      for (int p = 0; p < MAX_PROCESSES; ++p) {
        assert(!memory[i].mapped[p]);
        free(memory[i].dsp[p]);
        free(memory[i].valid[p]);
        free(memory[i].dirty[p]);
      }
      memset(&memory[i], 0, sizeof(memory[i]));
      return;
    }
  assert(!p);
}
static int process_for(int domain_id) {
  for (int i = 0; i < g_processes; ++i)
    if (g_domains[i] == domain_id)
      return i;
  abort();
}
int fastrpc_mmap(int d, int fd, void *p, int offset, uint64_t n, int flags) {
  int i = process_for(d);
  struct allocation *m = by_fd(fd);
  assert(m && m->host == p && m->size == n && !offset && !m->mapped[i]);
  if (fd == g_turn_fd && i == 1 && getenv("TL_TEST_FAIL_TURN_MAP"))
    return -1;
  if (i == 1 && flags == FASTRPC_MAP_FD_DELAYED && getenv("TL_TEST_SECOND_MAP"))
    return -1;
  if (m->recycle[i]) {
    assert(flags == FASTRPC_MAP_FD_DELAYED);
    if (getenv("TL_TEST_IOVA_REGISTER"))
      return -1;
    if (getenv("TL_TEST_HUNG_IOVA")) {
      struct timespec delay = {10, 0};
      nanosleep(&delay, NULL);
      abort();
    }
  }
  TRACE("map %d %d %d\n", fd, d, flags);
  m->mapped[i] = 1;
  m->delayed[i] = flags == FASTRPC_MAP_FD_DELAYED;
  return 0;
}
int fastrpc_munmap(int d, int fd, void *p, uint64_t n) {
  assert(by_fd(fd)->host == p && by_fd(fd)->size == n);
  int i = process_for(d);
  assert(by_fd(fd)->mapped[i] && by_fd(fd)->delayed[i] != 2);
  if ((by_fd(fd)->recycle[i] && getenv("TL_TEST_IOVA_RETIRE")) ||
      (by_fd(fd)->delayed[i] && getenv("TL_TEST_HOST_UNREGISTER"))) {
    TRACE("failed unmap %d %d\n", fd, d);
    return -1;
  }
  TRACE("unmap %d %d\n", fd, d);
  if (by_fd(fd)->recycle[i] && getenv("TL_TEST_SLOW_IOVA"))
    retired = 1;
  by_fd(fd)->mapped[i] = 0;
  return 0;
}
static int opened, closed; // of this session, an embedded agent can have more
int seq_test_open(const char *uri, remote_handle64 *h) {
  if (getenv("TL_TEST_FAIL_OPEN") &&
      opened == atoi(getenv("TL_TEST_FAIL_OPEN")))
    return AEE_EBADPARM;
  TRACE("open %s\n", uri);
  *h = (remote_handle64)opened++;
  return 0;
}
#ifdef TL_AGENT_EMBEDDED
int remote_handle64_control(remote_handle64 h, uint32_t what, void *arg,
                            uint32_t size) {
  struct remote_rpc_control_latency *vote = arg;
  assert(what == DSPRPC_CONTROL_LATENCY && size == sizeof(*vote));
  assert(vote->latency == (vote->enable ? 100 : 0));
  TRACE("vote %d %d\n", (int)h, (int)vote->enable);
  return vote->enable && getenv("TL_TEST_FAIL_VOTE") && h == 1;
}
#endif
int seq_test_close(remote_handle64 h) {
  TRACE("close %d\n", (int)h);
  assert(!lease && acquires == releases);
  assert(threads_created == threads_joined);
  // Only quarantined storage can survive through the last PD close.
  for (int i = 0; i < 1024; ++i) {
    if (!memory[i].host)
      continue;
    struct session_buffer *b = g_buffers;
    while (b != g_buffers + MAX_BUFFERS && b->ptr != memory[i].host)
      ++b;
    assert(b != g_buffers + MAX_BUFFERS && b->quarantined);
    TRACE("retained %d at close %d\n", b->fd, (int)h);
    if (getenv("TL_TEST_IOVA_NO_MAP") || getenv("TL_TEST_IOVA_RETIRE"))
      assert(b->held && memory[i].mapped[h] && !memory[i].recycle[h]);
  }
  if (++closed == opened)
    opened = closed = 0;
  return getenv("TL_TEST_CLOSE_ERROR") ? 0x1005 : 0;
}
int seq_test_release(remote_handle64 h, int32_t fd) {
  struct allocation *m = by_fd(fd);
  if (getenv("TL_TEST_RELEASE_TRACE") && fd != g_turn_fd)
    TRACE("release %d %d\n", fd, (int)h);
  if (m && (m->recycle[h] || m->delayed[h]) &&
      (getenv("TL_TEST_DSP_RELEASE") || (h == 0 && getenv("TL_TEST_ROLLBACK"))))
    return AEE_EBADPARM;
  if (m && m->recycle[h]) {
    m->recycle[h] = 0;
    return 0;
  }
  assert(m && m->mapped[h]);
  if (m->delayed[h]) {
    assert(m->delayed[h] == 2);
    m->delayed[h] = 1;
  }
  return 0;
}

int seq_test_stream(remote_handle64 h, int32_t fd, uint32_t bytes,
                    int32_t writable) {
  struct allocation *m = by_fd(fd);
  if (m && !m->mapped[h]) {
    assert(!m->recycle[h] && m->size == bytes);
    m->recycle[h] = 1;
    return 0;
  }
  assert(m && m->delayed[h] == 1 && m->size == bytes);
  assert(writable == 0 || writable == 1);
  m->delayed[h] = 2;
  if (h == 1 && (getenv("TL_TEST_SECOND_STREAM") || getenv("TL_TEST_ROLLBACK")))
    return AEE_EBADPARM; // installed metadata, lost the success reply
  return 0;
}

// Model the two DSP requests around a successful full map/unmap. The
// native mapper harness exercises the other side of this exchange.
static int exchange_iova(uint32_t *line, int fd) {
  uint32_t ticket = __atomic_load_n(line, __ATOMIC_RELAXED) + 1;
  line[1] = (uint32_t)fd;
  __atomic_store_n(line, ticket, __ATOMIC_RELEASE);
  struct timespec delay = {0, 50000};
  for (int i = 0; i < 20000; ++i) {
    if (__atomic_load_n(line + 32, __ATOMIC_ACQUIRE))
      return -1;
    if (__atomic_load_n(line + 64, __ATOMIC_ACQUIRE) == ticket)
      return __atomic_load_n(line + 65, __ATOMIC_ACQUIRE) ? -1 : 0;
    nanosleep(&delay, NULL);
  }
  abort();
}

static void wait_counter(uint32_t *line, uint32_t target) {
  const struct timespec delay = {0, 50000};
  for (int i = 0; i < 20000; ++i) {
    if (__atomic_load_n(line, __ATOMIC_ACQUIRE) >= target)
      return;
    nanosleep(&delay, NULL);
  }
  abort();
}

static void emit_record(uint32_t *page, int p, int stage, int step, int i) {
  uint32_t *write = page + 32 * (16 + p);
  uint32_t n = __atomic_load_n(write, __ATOMIC_RELAXED);
  if (n >= 256)
    wait_counter(page + 32 * (24 + p), n - 255);
  uint32_t *record = page + 32 * 32 + p * 1024 + (n % 256) * 4;
  record[0] = step;
  record[1] = stage;
  record[2] = -17 - p;
  record[3] = i;
  __atomic_store_n(write, n + 1, __ATOMIC_RELEASE);
}

static void load_line(struct allocation *m, int p, size_t line);
static uint32_t arrivals;

// In the batch tests kernel 0 adds to a cached word. A zero add primes a
// stale reader. Kernel 1 injects an RPC result and kernel 2 waits for its peer.
static int batch_stage(int p, struct allocation *m, const int32_t *s,
                       int turn) {
  int32_t value = s[7];
  TRACE("batch %d %d %d %d\n", p, turn, s[1], value);
  if (s[1] == 1)
    return value;
  if (s[1] == 2) {
    assert(turn == -1);
    __atomic_add_fetch(&arrivals, 1, __ATOMIC_RELEASE);
    wait_counter(&arrivals, 2);
    return 0;
  }
  if (value < 0) {
    struct timespec pause = {0, 50000000};
    nanosleep(&pause, NULL);
    TRACE("drained %d\n", p);
    value = -value;
  }
  size_t line = s[5] / 128;
  load_line(m, p, line);
  if (value) {
    *(int32_t *)(m->dsp[p] + s[5]) += value;
    m->dirty[p][line] = 1;
  }
  return 0;
}

// Validate grouped RPC framing here. The skel test exercises the actual
// turn loop, helper synchronization and temporary address lifetime.
int seq_test_stages(remote_handle64 h, const int32_t *schedule, int words,
                    int32_t steps, int32_t total, int32_t turn, uint32_t budget,
                    int32_t flags) {
  assert(steps >= 0 && budget > 0);
  uint32_t *channel = NULL;
  if (flags & 16) {
    assert(schedule[0] == g_turn_fd && schedule[1] == h && words >= 5);
    channel = (uint32_t *)g_turn + 128 + h * 96;
    assert(!channel[0] && !channel[32] && !channel[64]);
    schedule += 2;
    words -= 2;
    flags &= ~16;
  }
  uint32_t *events = NULL;
  if (flags & 32) {
    assert(words >= 6 && schedule[1] == h && (schedule[2] & (1 << h)));
    events = (uint32_t *)by_fd(schedule[0])->host;
    assert(events[0] == 2 && !events[32 * (16 + h)]);
    schedule += 3;
    words -= 3;
    flags &= ~32;
  }
  if (flags & 4) {
    struct allocation *page = by_fd(turn);
    int rank = g_placement[h].domain == 4;
    assert(page && page->mapped[h] && !page->delayed[h]);
    assert((flags & ~1) == (rank ? 14 : 6));
    assert(total >= 1 && words > 2 * total);
    if (getenv("TL_TEST_EVENT_DEADLINE")) {
      const struct timespec delay = {0, 10000000};
      for (int i = 0; i < 100; ++i) {
        if (__atomic_load_n((uint32_t *)page->host + 32, __ATOMIC_ACQUIRE))
          return 0;
        emit_record(events, h, 0, 0, i);
        nanosleep(&delay, NULL);
      }
      abort();
    }
    if (getenv("TL_TEST_HUNG_RPC")) {
      struct timespec delay = {10, 0};
      nanosleep(&delay, NULL);
      abort(); // the agent must have exited before this
    }
    if (getenv("TL_TEST_LATE_RPC")) {
      struct timespec delay = {0, 250000000};
      nanosleep(&delay, NULL);
      assert(__atomic_load_n((uint32_t *)page->host + 32, __ATOMIC_ACQUIRE) ==
             1);
    } else {
      assert(((uint32_t *)page->host)[32] == 0);
    }
    for (int i = 0; i < total; ++i)
      TRACE("edge %d %d %d %d\n", (int)h, i, schedule[i], schedule[total + i]);
    words -= 2 * total;
    schedule += 2 * total;
  } else if (flags == 256) {
    assert(g_multiple_domains && turn == -1 && !channel && !events &&
           steps == 1);
    TRACE("resident list %d\n", (int)h);
  } else {
    assert((flags & ~1) ==
           (channel || (g_multiple_domains && turn >= 0) ? 2 : 0));
    assert(turn == -1 || turn == g_turn_fd);
  }
  if (getenv("TL_TEST_TURN_TIMEOUT"))
    return h == 0 ? 0x10ff : 0x10fd; // peer gave up, waiter timed out
  __atomic_add_fetch(&pipeline_calls, 1, __ATOMIC_SEQ_CST);
  int last = -1;
  for (int i = 0; i < words;) {
    const int32_t *s = schedule + i;
    assert(s[0] > last && s[0] < total && s[2] == 2);
    last = s[0];
    struct allocation *m = by_fd(s[4]);
    if (channel && s[3] == 6) {
      assert(m && m->recycle[h] && !m->mapped[h]);
      for (int k = 0; k < steps; ++k) {
        if (exchange_iova(channel, m->fd))
          return AEE_EBADPARM;
        assert(m->mapped[h] && m->delayed[h]);
        if (getenv("TL_TEST_IOVA_NO_MAP"))
          return AEE_EBADPARM;
        if (events) {
          emit_record(events, h, last, k, k);
          if (getenv("TL_TEST_SLOW_IOVA") && !k) {
            wait_counter(&blocked, 1);
            assert(!__atomic_load_n(events + 32 * (24 + h), __ATOMIC_ACQUIRE));
          }
        }
        if (exchange_iova(channel, ~m->fd))
          return AEE_EBADPARM;
        assert(!m->mapped[h]);
      }
    } else {
      assert(m && m->mapped[h] && m->delayed[h] == (s[3] == 6 ? 2 : 0));
      if (events && steps) {
        int count = s[7];
        for (int j = 0; j < count; ++j)
          emit_record(events, h, last, count == steps ? j : 0, j);
        if (count < 0) {
          emit_record(events, h, last, 0, -1);
          // The callback must run before the RPC returns, even on EOF.
          wait_counter(events + 32 * 9, 1);
          wait_counter(events + 32 * (24 + h), 1);
          if (steps > 1)
            events[32 * (1 + h)] = 1;
          emit_record(events, h, last, 0, -2);
        }
      }
    }
    assert(s[6] == 3 || s[6] == 4);
    if (getenv("TL_TEST_BATCH")) {
      int rc = batch_stage((int)h, m, s, turn);
      if (rc)
        return rc;
    } else if (s[1] == 1)
      return AEE_EBADPARM;
    i += 3 + 3 * s[2];
  }
  return 0;
}

static void load_line(struct allocation *m, int p, size_t line) {
  if (m->valid[p][line])
    return;
  size_t start = line * 128, n = m->size - start;
  if (n > 128)
    n = 128;
  memcpy(m->dsp[p] + start, m->host + start, n);
  m->valid[p][line] = 1;
}
int seq_test_sync(remote_handle64 h, int32_t fd, uint32_t off, uint32_t size,
                  int32_t writeback) {
  int p = (int)h;
  if (sync_failure && --sync_failure == 0)
    return (int)0x80000073u;
  struct allocation *m = by_fd(fd);
  if (m && m->recycle[h]) {
    assert(!m->mapped[h] && !writeback && off + size <= m->size);
    return 0;
  }
  assert(m && m->mapped[h]);
  TRACE("sync %d %d %d\n", fd, p, writeback);
  if (m->delayed[h]) {
    assert(m->delayed[h] == 2 && !writeback);
    assert(off <= m->size && size <= m->size - off);
    return AEE_SUCCESS;
  }
  if (!m || off > m->size || size > m->size - off)
    return AEE_EBADPARM;
  if (!size)
    return 0;
  for (size_t line = off / 128; line <= ((size_t)off + size - 1) / 128;
       ++line) {
    size_t start = line * 128, n = m->size - start;
    if (n > 128)
      n = 128;
    if (m->valid[p][line] && m->dirty[p][line])
      memcpy(m->host + start, m->dsp[p] + start, n);
    m->dirty[p][line] = 0;
    if (!writeback)
      m->valid[p][line] = 0;
  }
  return 0;
}
int seq_test_run(remote_handle64 h, int32_t kernel, const int32_t *args, int n,
                 const uint8_t *in, int ni, uint8_t *out, int no) {
  int p = (int)h;
  (void)in;
  (void)ni;
  (void)out;
  (void)no;
  assert(n == (kernel == 3 ? 3 : 6));
  assert(!lease);
  lease = 1;
  ++acquires;
  struct allocation *m = by_fd(args[1]);
  assert(m && m->mapped[h] && args[0] == 0);
  size_t offset = (uint32_t)args[2];
  load_line(m, p, offset / 128);
  int32_t *values = (int32_t *)(m->dsp[p] + offset);
  int status = 0, scalar = kernel == 3 ? 0 : args[4];
  if (kernel == 0) {
    values[1] = values[0] + scalar;
    values[31] +=
        1; // Dirty adjacent bytes must survive a four-byte feedback copy.
  } else if (kernel == 1) {
    values[2] += 1;
    status = scalar;
  } else if (kernel == 2) {
    sync_failure = scalar;
  } else {
    values[0] = runs;
    values[1] = acquires - 1;
    values[2] = releases;
    values[3] = pipeline_calls;
    values[4] = threads_created;
    values[5] = threads_joined;
    values[6] = __atomic_load_n(&last_pipeline_process, __ATOMIC_SEQ_CST);
    values[7] = __atomic_load_n(&last_pipeline_scalar_kind, __ATOMIC_SEQ_CST);
    values[8] = __atomic_load_n(&last_pipeline_scalar_value, __ATOMIC_SEQ_CST);
  }
  m->dirty[p][offset / 128] = 1;
  ++runs;
  ++releases;
  lease = 0;
  return status;
}

int remote_session_control(int op, void *arg, unsigned int size) {
  (void)size;
  if (op == FASTRPC_RESERVE_NEW_SESSION) {
    remote_rpc_reserve_new_session_t *r = arg;
    r->effective_domain_id = 11;
    r->session_id = 1;
  } else if (op == FASTRPC_GET_URI) {
    remote_rpc_get_uri_t *u = arg;
    u->uri[0] = 0;
  }
  return AEE_SUCCESS;
}
int seq_test_pipeline(remote_handle64 h, int32_t kernel, const int32_t *args,
                      int n, int32_t steps, int32_t stage, int32_t stages,
                      int32_t turn) {
  (void)kernel;
  (void)stage;
  (void)stages;
  (void)turn;
  __atomic_store_n(&last_pipeline_process, (int)h, __ATOMIC_SEQ_CST);
  if (n == 6) {
    __atomic_store_n(&last_pipeline_scalar_kind, args[3], __ATOMIC_SEQ_CST);
    __atomic_store_n(&last_pipeline_scalar_value, args[4], __ATOMIC_SEQ_CST);
  }
  __atomic_add_fetch(&pipeline_calls, 1, __ATOMIC_SEQ_CST);
  return steps == 0 ? AEE_SUCCESS : AEE_EBADPARM;
}
int seq_test_worker_capacity(remote_handle64 h, int32_t *workers) {
  *workers = 1 + (int)h;
  return AEE_SUCCESS;
}
