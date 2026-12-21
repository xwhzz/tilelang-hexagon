// Test-only code compiled into a one-PD Session agent. The first stage
// already mapped and dropped the whole weight before the spin publishes 1.
// The resident page uses separate 128-byte lines for DSP and host writers.
#include <errno.h>
#include <signal.h>

static int64_t probe_us(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts))
    _exit(125);
  return (int64_t)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

static void *probe_recycle(void *arg) {
  int32_t *page = arg;
  int32_t *report = page + 32;
  int domain = g_domains[0], fd = g_buffers[1].fd;
  void *ptr = g_buffers[1].ptr;
  uint32_t bytes = g_buffers[1].size;
  int64_t start = probe_us();
  report[1] = report[5] = INT32_MIN; // not attempted
  while (__atomic_load_n(page, __ATOMIC_ACQUIRE) == 0) {
    if (probe_us() - start > 3000000)
      return NULL;
    usleep(100);
  }
  if (__atomic_load_n(page, __ATOMIC_ACQUIRE) != 1)
    return NULL;

  int64_t before = probe_us();
  report[9] = (int32_t)(before - start);
  errno = 0;
  report[1] = fastrpc_munmap(domain, fd, ptr, bytes);
  report[2] = errno;
  report[3] = (int32_t)(probe_us() - before);
  report[4] = __atomic_load_n(page, __ATOMIC_ACQUIRE);
  if (report[1])
    return NULL;
  __atomic_store_n(report, 1, __ATOMIC_RELEASE);

  before = probe_us();
  errno = 0;
  report[5] = fastrpc_mmap(domain, fd, ptr, 0, bytes, FASTRPC_MAP_FD_DELAYED);
  report[6] = errno;
  report[7] = (int32_t)(probe_us() - before);
  report[8] = __atomic_load_n(page, __ATOMIC_ACQUIRE);
  if (!report[5])
    __atomic_store_n(report, 2, __ATOMIC_RELEASE);
  return NULL;
}

static void probe_run(struct stage *s) {
  if (s->stages == 1) {
    run_stage(s); // ordinary post-probe verification
    return;
  }
  if (g_processes != 1 || g_domains[0] != 3 || s->stages != 2 ||
      s->steps != 1 || s->flags || !g_buffers[0].ptr || g_buffers[0].streamed ||
      g_buffers[0].size != 4096 || !g_buffers[1].streamed ||
      !g_buffers[1].size || g_buffers[1].size > (512u << 20)) {
    s->result = AEE_EBADPARM;
    return;
  }
  int32_t *page = (int32_t *)g_buffers[0].ptr;
  pthread_t worker;
  if (pthread_create(&worker, NULL, probe_recycle, page)) {
    s->result = AEE_EFAILED;
    return;
  }
  run_stage(s);
  if (pthread_join(worker, NULL))
    _exit(124); // never free memory while a caller may still use it
  if (page[32] == 1) {
    // Host unmap succeeded but re-registration failed. The skel drops
    // its inactive descriptor on close. Do not unmap this fd a second time.
    g_buffers[1].procs = 0;
  }
}
