"""Dynamic pipeline service in the generated Hexagon Session agent."""

AGENT = r"""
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
  struct stage* st = (struct stage*)arg;
  struct launch_gate* gate = st->gate;
  uint64_t used[2] = {0};
  uint32_t served[MAX_PROCESSES] = {0};
  struct event_frame frame = {0};
  const struct timespec delay = {0, 20000};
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
    if (!busy) nanosleep(&delay, NULL);
  }
  finish_service(gate, used);
  return NULL;
}
"""
