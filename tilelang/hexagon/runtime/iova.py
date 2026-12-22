"""SA8650 Linux FastRPC registration service for streamed Session pipelines."""

from .config import hlos


def needs_recycling(arch: str) -> bool:
    return arch == "v73" and hlos() == "linux"


# Included in the generated Session agent. The existing launch gate owns
# the service thread and bounds both driver operations and RPC completion.
AGENT = r"""
// See tl_iova_link. Three 128-byte lines per logical PD in g_turn:
// DSP request (ticket, fd or ~fd), abort, host acknowledgement.
static uint32_t* iova_channel(int p) {
  return (uint32_t*)g_turn + 32 * (4 + 3 * p);
}

static void abort_stages(struct stage* st) {
  if (st->schedule_page && st->turn < 0) {
    __atomic_store_n(st->schedule_page + TL_SINGLE_ABORT, 1, __ATOMIC_RELEASE);
  } else {
    uint8_t* page = st->control ? st->control : g_turn;
    __atomic_store_n((uint32_t*)(page + 128), 1, __ATOMIC_RELEASE);
  }
}

static void abort_pipeline(struct stage* st, int count) {
  abort_stages(st);
  if (st->iova_budget)
    for (int i = 0; i < count; ++i)
      __atomic_store_n(iova_channel(st[i].process) + 32, 1, __ATOMIC_RELEASE);
}

// Only the service thread changes these registrations. The stream entry
// in the skel is independent of the driver's shorter-lived registration.
static int service_iova(int p, int32_t request, uint64_t* used, uint32_t budget) {
  int drop = request < 0;
  int fd = drop ? ~request : request;
  int id = 0;
  while (id < MAX_BUFFERS && (!g_buffers[id].ptr || g_buffers[id].fd != fd)) ++id;
  unsigned bit = 1u << p;
  if (id == MAX_BUFFERS || !g_buffers[id].recycle || !(g_buffers[id].procs & bit) ||
      !!(g_buffers[id].held & bit) != drop) return -1;
  uint8_t* ptr = g_buffers[id].ptr;
  uint64_t size = g_buffers[id].size;
  uint64_t bytes = (size + 4095) & ~4095ULL;
  if (drop) {
    // A retirement proves the registration was DSP-mapped and unmapped.
    if (bytes > *used) return -1;
    if (fastrpc_munmap(g_domains[p], fd, ptr, size)) return -1;
    g_buffers[id].held &= ~bit;
    *used -= bytes;
  } else {
    if (*used + bytes > budget ||
        fastrpc_mmap(g_domains[p], fd, ptr, 0, size, FASTRPC_MAP_FD_DELAYED)) return -1;
    g_buffers[id].held |= bit;
    *used += bytes;
  }
  return 0;
}

static int poll_iova(struct stage* st, uint64_t* used, uint32_t* served) {
  struct launch_gate* gate = st->gate;
  int busy = 0;
  for (int i = 0; i < gate->count; ++i) {
    int p = st[i].process;
    uint32_t* line = iova_channel(p);
    uint32_t ticket = __atomic_load_n(line, __ATOMIC_ACQUIRE);
    if (ticket == served[p]) continue;
    int bank = g_placement[p].domain == CDSP1_DOMAIN_ID;
    int32_t request = (int32_t)line[1];
    if (ticket != served[p] + 1 || (gate->iova_error && request >= 0) ||
        service_iova(p, request, &used[bank], st->iova_budget)) {
      // Stop admission but keep servicing retirements. The DSP may
      // still own earlier grants, including in a prefetch helper.
      gate->iova_error = 1;
      abort_stages(st);
      __atomic_store_n(line + 65, 1, __ATOMIC_RELEASE);
    }
    served[p] = ticket;
    __atomic_store_n(line + 64, ticket, __ATOMIC_RELEASE);
    busy = 1;
  }
  return busy;
}

static void finish_service(struct launch_gate* gate, const uint64_t* used) {
  // Never guess whether an unacknowledged grant was actually DSP-mapped.
  if (used[0] || used[1]) gate->iova_error = 1;
  pthread_mutex_lock(&gate->mutex);
  if (!--gate->remaining) pthread_cond_signal(&gate->done);
  pthread_mutex_unlock(&gate->mutex);
}

static void* run_iova(void* arg) {
  struct stage* st = (struct stage*)arg;
  struct launch_gate* gate = st->gate;
  uint64_t used[2] = {0};
  uint32_t served[MAX_PROCESSES] = {0};
  const struct timespec delay = {0, 20000};
  for (;;) {
    pthread_mutex_lock(&gate->mutex);
    int running = gate->run && gate->remaining > 1;
    pthread_mutex_unlock(&gate->mutex);
    if (!running) break;
    int busy = poll_iova(st, used, served);
    if (!busy) nanosleep(&delay, NULL);
  }
  finish_service(gate, used);
  return NULL;
}
"""
