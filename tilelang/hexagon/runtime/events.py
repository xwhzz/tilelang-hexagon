"""Dynamic pipeline service in the generated Hexagon Session agent."""

AGENT = r"""
static int service_sleep;
static int service_cpu = -2;  // -2 pending discovery, -1 unpinned

static void configure_service(void) {
  const char* mode = getenv("TL_HEXAGON_SERVICE_POLL");
  service_sleep = mode && !strcmp(mode, "sleep");
  if (service_sleep || (mode && !strcmp(mode, "unpinned"))) service_cpu = -1;
}

#ifdef __linux__
// Use the Linux affinity syscalls directly. Enabling _GNU_SOURCE for the
// libc wrappers would also select C23 strtol/scanf on newer cross sysroots,
// which the v73 BSP's glibc lacks. Cover 1024 CPUs on both ARM64 targets.
#include <sys/syscall.h>
enum { TL_CPU_WORDS = 16 };

// Compare one metric across the entire allowed set. Don't mix frequency
// and capacity or assume that the first CPU is a little core.
static int smallest_cpu(const char* root, const uint64_t* allowed) {
  const char* metrics[] = {"cpu_capacity", "cpufreq/cpuinfo_max_freq"};
  for (int m = 0; m < 2; ++m) {
    int best = -1, low = INT32_MAX, high = 0, i;
    for (i = 0; i < 64 * TL_CPU_WORDS; ++i) {
      if (!(allowed[i / 64] & (1ULL << (i % 64)))) continue;
      char path[512];
      int n = snprintf(path, sizeof(path), "%s/cpu%d/%s", root, i, metrics[m]);
      if (n < 0 || (size_t)n >= sizeof(path)) return -1;
      FILE* file = fopen(path, "r");
      if (!file) break;
      int value;
      int ok = fscanf(file, "%d", &value);
      fclose(file);
      if (ok != 1 || value <= 0) break;
      if (value < low) { low = value; best = i; }
      if (value > high) high = value;
    }
    if (i == 64 * TL_CPU_WORDS) return low < high ? best : -1;
  }
  return -1;
}
#endif

static void pin_service(void) {
#ifdef __linux__
  // Service threads inherit the caller's online, allowed CPUs. The agent
  // joins each before the next call, so cache discovery, including failure.
  if (service_cpu == -2) {
    uint64_t allowed[TL_CPU_WORDS] = {0};
    service_cpu = syscall(SYS_sched_getaffinity, 0, sizeof(allowed), allowed) < 0
                      ? -1 : smallest_cpu("/sys/devices/system/cpu", allowed);
  }
  if (service_cpu >= 0) {
    uint64_t one[TL_CPU_WORDS] = {0};
    one[service_cpu / 64] = 1ULL << (service_cpu % 64);
    (void)syscall(SYS_sched_setaffinity, 0, sizeof(one), one);
  }
#endif
}

// Wait 20 us between polls. While a kernel runs, spin in user space: periodic
// CPU wakeups slow memory-bound DSP kernels on v79, and back-to-back
// sched_yield() calls slow them on SA8650.
static void service_idle(int running) {
  if (!running || service_sleep) {
    nanosleep(&(const struct timespec){0, 20000}, NULL);
    return;
  }
  struct timespec start, now;
  clock_gettime(CLOCK_MONOTONIC, &start);
  do {
#ifdef __aarch64__
    for (int i = 0; i < 16; ++i) __asm__ volatile("yield" ::: "memory");
#endif
    clock_gettime(CLOCK_MONOTONIC, &now);
  } while ((now.tv_sec - start.tv_sec) * 1000000000LL + now.tv_nsec - start.tv_nsec < 20000);
}

// Keep a single bounded frame across partial writes. A slow receiver must
// never prevent us from granting or retiring an IOVA or noticing a cancel.
struct event_frame {
  uint8_t data[4 + TL_RING_CAPACITY * TL_RECORD_BYTES];
  size_t size, sent;
  uint32_t next;
  int index;
};

static int poll_events(struct stage* st, struct event_frame* f) {
  struct launch_gate* gate = st->gate;
  int busy = 0;
  for (int i = 0; i < gate->count; ++i) {
    int p = st[f->index].process;
    uint32_t* read = st->schedule_page + TL_READS + 32 * p;
    if (!f->size) {
      uint32_t start = __atomic_load_n(read, __ATOMIC_RELAXED);
      f->next = __atomic_load_n(st->schedule_page + TL_WRITES + 32 * p, __ATOMIC_ACQUIRE);
      uint32_t count = f->next - start;
      if (count > TL_RING_CAPACITY) gate->disconnected = 1;
      if (count && !gate->disconnected) {
        uint8_t* ring = (uint8_t*)(st->schedule_page + TL_RINGS) + p * TL_RING_CAPACITY * TL_RECORD_BYTES;
        uint32_t slot = start % TL_RING_CAPACITY;
        uint32_t first = TL_RING_CAPACITY - slot;
        if (first > count) first = count;
        f->data[0] = 1;
        f->data[1] = p;
        f->data[2] = count;
        f->data[3] = count >> 8;
        memcpy(f->data + 4, ring + slot * TL_RECORD_BYTES, first * TL_RECORD_BYTES);
        memcpy(f->data + 4 + first * TL_RECORD_BYTES, ring, (count - first) * TL_RECORD_BYTES);
        f->size = 4 + count * TL_RECORD_BYTES;
        f->sent = 0;
      }
    }
    if (f->size && !gate->disconnected) {
      ssize_t n = send(gate->cli, f->data + f->sent, f->size - f->sent, MSG_DONTWAIT);
      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) break;
      if (n <= 0) gate->disconnected = 1;
      else {
        busy = 1;
        f->sent += n;
        if (f->sent < f->size) break;
      }
    }
    // On EOF discard the records so even a full-ring writer can return.
    if (f->size || gate->disconnected) __atomic_store_n(read, f->next, __ATOMIC_RELEASE);
    f->size = 0;
    f->index = (f->index + 1) % gate->count;
  }
  return busy;
}

static void* run_dynamic(void* arg) {
  pin_service();
  struct stage* st = (struct stage*)arg;
  struct launch_gate* gate = st->gate;
  uint64_t used[2] = {0};
  uint32_t served[MAX_PROCESSES] = {0};
  struct event_frame frame = {0};
  for (;;) {
    pthread_mutex_lock(&gate->mutex);
    int running = gate->remaining > 1;  // includes this service
    pthread_mutex_unlock(&gate->mutex);
    if (!gate->run) return NULL;
    int busy = running && st->iova_budget && poll_iova(st, used, served);
    busy |= poll_events(st, &frame);
    if (!gate->disconnected) {
      uint8_t op;
      ssize_t n = recv(gate->cli, &op, 1, MSG_DONTWAIT);
      if (n == 1 && op == TL_OP_CANCEL)
        __atomic_store_n(st->schedule_page + TL_CANCEL, 1, __ATOMIC_RELEASE);
      else if (n >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
        gate->disconnected = 1;
    }
    if (gate->disconnected) __atomic_store_n(st->schedule_page + TL_CANCEL, 1, __ATOMIC_RELEASE);
    // A pending frame may predate the last write. Require a complete
    // empty scan after observing that every RPC has returned.
    if (!running && !busy && !frame.size) break;
    if (!busy) service_idle(running);
  }
  finish_service(gate, used);
  return NULL;
}
"""
