// Streamed Session stages. Included by the generated skel after its dispatch
// and turn helpers. One pipeline RPC owns this PD's table until it returns.
#pragma once
#include <tl_templates/hexagon/schedule.h>
#include <tl_templates/hexagon/stream_access.h>

struct tl_stream_buffer {
  int fd;
  uint32_t size;
  bool writable;
  uint8_t *base;
  // HAP_munmap can leave clean lines in the DSP cache. Coalesce host
  // modifications while unmapped, then invalidate once at the next VA.
  uint32_t begin, end;
  // No default initializers: an isolated Session declares the table inline,
  // and dynamic initialization would import the C++ guard functions the DSP
  // does not have.
  bool retained;

  AEEResult host_write(uint32_t offset, uint32_t bytes) {
    if (base || offset > size || bytes > size - offset)
      return AEE_EBADPARM;
    // A bounded retirement can leave clean lines outside the touched tiles.
    if (bytes) {
      if (offset < begin)
        begin = offset;
      if (offset + bytes > end)
        end = offset + bytes;
    }
    return AEE_SUCCESS;
  }

  bool invalidate() {
    if (begin < end &&
        qurt_mem_cache_clean((qurt_addr_t)(base + begin), end - begin,
                             QURT_MEM_CACHE_INVALIDATE,
                             QURT_MEM_DCACHE) != QURT_EOK)
      return false;
    begin = size;
    end = 0;
    return true;
  }
};

TL_HEXAGON_SESSION_STATE tl_stream_buffer tl_stream_buffers[TL_SESSION_MAPS];
TL_HEXAGON_SESSION_STATE int tl_stream_count;

static tl_stream_buffer *tl_stream_find(int fd) {
  for (int i = 0; i < tl_stream_count; ++i)
    if (tl_stream_buffers[i].fd == fd)
      return &tl_stream_buffers[i];
  return nullptr;
}

static AEEResult tl_stream_register(int fd, uint32_t size, int writable) {
  if (fd < 0 || !size || size > INT32_MAX || tl_stream_find(fd) ||
      tl_stream_count >= TL_SESSION_MAPS)
    return AEE_EBADPARM;
  // The agent zeros the whole allocation, possibly on recycled pages.
  tl_stream_buffers[tl_stream_count++] = {fd, size, writable != 0, nullptr,
                                          0,  size, false};
  return AEE_SUCCESS;
}

// The default and all failure paths cover the entire allocation. An access
// declaration applies only to a single successful use of this mapping.
static bool tl_stream_flush(tl_stream_buffer &b, const tl_stream_access *a) {
  auto clean = [&](uint32_t offset, uint32_t bytes) {
    return qurt_mem_cache_clean((qurt_addr_t)(b.base + offset), bytes,
                                QURT_MEM_CACHE_FLUSH_INVALIDATE,
                                QURT_MEM_DCACHE) == QURT_EOK;
  };
  if (!a || b.retained || !a->stride || b.size % a->stride || !a->bytes ||
      a->offset >= a->stride || a->bytes > a->stride - a->offset)
    return clean(0, b.size);
  for (uint32_t pos = 0; pos < b.size; pos += a->stride)
    if (!clean(pos + a->offset, a->bytes)) {
      clean(0, b.size); // Best effort before unmapping. Still fail the call.
      return false;
    }
  return true;
}

// Drop exactly the registration acquired at offset zero, even on error.
// A failed unmap remains visible to release/close for final cleanup.
static bool tl_stream_drop(tl_stream_buffer &b,
                           const tl_stream_access *access = nullptr) {
  if (!b.base)
    return true;
  bool ok = !b.writable || tl_stream_flush(b, access);
#if __HEXAGON_ARCH__ >= 79
  if (HAP_munmap2(b.base, b.size))
#else
  if (HAP_munmap(b.base, b.size))
#endif
    return false;
  b.base = nullptr;
  return ok;
}

// A stage starts with its global turn index, kernel index and triple count.
// A final guard triple, if present, is not a kernel parameter.
struct tl_stage {
  const int32_t *words;
  int index() const { return words[0]; }
  int kernel() const { return words[1]; }
  int count() const { return words[2]; }
  const int32_t *arg(int i) const { return words + 3 + 3 * i; }
  bool guarded() const {
    if (!count())
      return false;
    int kind = arg(count() - 1)[0];
    return kind == TL_WHEN || kind == TL_UNLESS;
  }

  // Snapshot every indirect scalar before admission and before the mapper
  // can start. Debug events follow guard, then parameter order even on skip.
  tl_gang::result read_words(void **args, int &arity, bool &skip,
                             bool debug) const {
    auto read = [&](const int32_t *ref, int32_t tag, int32_t &value) {
      uint8_t *base = tl_session_address(ref[1]);
      if (!base)
        return tl_gang::invalid;
      value = (int32_t)tl_gang::load((tl_gang::page)(base + ref[2]));
      if (debug && tl_sched_emit(tag, value))
        return tl_sched::active.status;
      return tl_gang::ok;
    };
    int32_t value;
    if (guarded()) {
      const auto *guard = arg(--arity);
      auto rc = read(guard, TL_GUARD_TAG, value);
      if (rc != tl_gang::ok)
        return rc;
      skip = (guard[0] == TL_WHEN) ? !value : !!value;
    }
    for (int i = 0; i < arity; ++i) {
      if (arg(i)[0] != TL_WORD)
        continue;
      auto rc = read(arg(i), TL_WORD_TAG, value);
      if (rc != tl_gang::ok)
        return rc;
      args[i] = (void *)(intptr_t)value;
    }
    return tl_gang::ok;
  }
  bool uses(int fd) const {
    if (words)
      for (int i = 0; i < count(); ++i)
        if (arg(i)[0] == TL_STREAMED && arg(i)[1] == fd)
          return true;
    return false;
  }
};

// A Linux v73 PD has one outstanding request at most. The pipeline
// caller and its prefetch helper own the mapper in turn. Registration is
// synchronous with acquire, but a retired fd can be released during the
// next kernel. No subsequent grant can overtake a pending host unmap.
struct tl_iova_link {
  tl_gang::page channel = nullptr;
  uint32_t ticket = 0;

  bool drain(bool cleanup = false) const {
    if (!channel || !ticket)
      return true;
    auto *ack = tl_gang::line(channel, 2);
    if (tl_gang::wait(channel, ack, ticket) != tl_gang::ok)
      return false;
    // A driver error rejects new grants. Still report successful unmaps
    // so the agent can release the other fds in this PD.
    return cleanup || !tl_gang::load(ack + 1);
  }

  bool post(int fd, bool retire) {
    if (!channel)
      return true;
    if (!drain(retire) || ticket == UINT32_MAX)
      return false;
    // Both words are on the line published with dccleaninva + syncht.
    channel[1] = retire ? ~fd : fd;
    tl_gang::publish(channel, ++ticket);
    return retire || drain();
  }
};

struct tl_stage_maps {
  uint32_t budget, used;
  tl_iova_link iova{};

  bool acquire(tl_stage stage) {
    for (int i = 0; i < stage.count(); ++i) {
      const int32_t *arg = stage.arg(i);
      if (arg[0] != TL_STREAMED)
        continue;
      auto *b = tl_stream_find(arg[1]);
      if (!b || (uint32_t)arg[2] >= b->size)
        return false;
      if (b->base)
        continue;
      if (b->size > budget - used || !iova.post(b->fd, false))
        return false;
#if __HEXAGON_ARCH__ >= 79
      void *base = HAP_mmap2(nullptr, b->size, HAP_PROT_READ | HAP_PROT_WRITE,
                             0, b->fd, 0);
#else
      void *base = HAP_mmap(nullptr, b->size, HAP_PROT_READ | HAP_PROT_WRITE, 0,
                            b->fd, 0);
#endif
      if (!base || base == (void *)-1)
        return false;
      b->base = (uint8_t *)base;
      b->retained = false;
      used += b->size;
      // Account first so a failed invalidate follows normal map cleanup.
      if (!b->invalidate())
        return false;
    }
    return true;
  }

  // Keep only next-use mappings. Publish writable data across process
  // boundaries even if this PD needs the buffer again on its next turn.
  bool retire(tl_stage next, tl_stage handoff = {}, tl_stage current = {},
              tl_stream_access_list accesses = {}) {
    bool ok = true;
    for (int i = 0; i < tl_stream_count; ++i) {
      auto &b = tl_stream_buffers[i];
      if (!b.base)
        continue;
      // Skipping makes no new writes. An earlier use retained across the
      // skip can still require a flush at a process boundary.
      if (next.uses(b.fd) && !(b.writable && (current.words || b.retained) &&
                               handoff.uses(b.fd))) {
        // A speculative map of next has not been used by current.
        if (b.writable && current.uses(b.fd))
          b.retained = true;
        continue;
      }
      if (!tl_stream_drop(b, accesses.find(b.base)))
        ok = false;
      if (!b.base) {
        used -= b.size;
        // A failed cache flush can still have a successful HAP_munmap.
        // Never signal retirement while the VA remains live.
        if (!iova.post(b.fd, true))
          ok = false;
      }
    }
    return ok;
  }
};

// One helper for the whole call. Only the helper changes mappings during a
// kernel, and only for missing arguments of the following local stage.
// Semaphore handoffs protect the table, byte counter and request lifetime.
struct tl_stage_mapper {
  tl_stage_maps &maps;
  qurt_thread_t thread{};
  qurt_sem_t go{}, done{};
  void *stack = nullptr;
  tl_stage next{};
  bool ok = true;

  static void worker(void *arg) {
    auto &m = *static_cast<tl_stage_mapper *>(arg);
    for (;;) {
      qurt_sem_down(&m.go);
      if (!m.next.words)
        break;
      m.ok = m.maps.acquire(m.next);
      qurt_sem_up(&m.done);
    }
    // No more references to the caller's request, even if join fails.
    qurt_sem_up(&m.done);
  }

  bool open() {
    constexpr int bytes = 65536;
    stack = malloc(bytes);
    if (!stack)
      return false;
    qurt_sem_init_val(&go, 0);
    qurt_sem_init_val(&done, 0);
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, stack);
    qurt_thread_attr_set_stack_size(&attr, bytes);
    qurt_thread_attr_set_priority(
        &attr, qurt_thread_get_priority(qurt_thread_get_id()));
    if (qurt_thread_create(&thread, &attr, worker, this) == QURT_EOK)
      return true;
    destroy();
    return false;
  }

  void destroy() {
    qurt_sem_destroy(&go);
    qurt_sem_destroy(&done);
    free(stack);
    stack = nullptr;
  }

  bool close() {
    if (!stack)
      return true;
    next.words = nullptr;
    qurt_sem_up(&go);
    qurt_sem_down(&done);
    int status;
    int rc = qurt_thread_join(thread, &status);
    if (rc != QURT_EOK && rc != QURT_ENOTHREAD)
      return false;
    destroy();
    return true;
  }
};

static AEEResult tl_stage_bind(tl_stage stage, uint32_t step, void **args,
                               int arity) {
  for (int i = 0; i < arity; ++i) {
    const int32_t *arg = stage.arg(i);
    int kind = arg[0], value = arg[1];
    if (kind == TL_STREAMED || kind == TL_RESIDENT) {
      uint8_t *base = kind == TL_STREAMED ? tl_stream_find(value)->base
                                          : tl_session_address(value);
      if (!base)
        return AEE_EFAILED;
      args[i] = base + (uint32_t)arg[2];
    } else if (kind == TL_STEP) {
      args[i] = (void *)(uintptr_t)((uint32_t)value + step);
    } else if (kind == TL_SCALAR) {
      args[i] = (void *)(intptr_t)value;
    } else if (kind == TL_WORD && tl_sched::active.base) {
      continue; // Already in args from the decision point.
    } else {
      return AEE_EBADPARM;
    }
  }
  return AEE_SUCCESS;
}

static AEEResult tl_stage_run(tl_stage stage, tl_stage next, uint32_t step,
                              tl_stage_mapper &mapper, bool prefetch,
                              void **args, int arity) {
  if (!mapper.maps.acquire(stage))
    return AEE_EFAILED;
  if (auto rc = tl_stage_bind(stage, step, args, arity))
    return rc;
  bool missing = false;
  if (prefetch && next.words) {
    for (int i = 0; i < next.count(); ++i) {
      const int32_t *arg = next.arg(i);
      if (arg[0] != TL_STREAMED)
        continue;
      auto *b = tl_stream_find(arg[1]);
      if (!b)
        return AEE_EBADPARM;
      missing |= !b->base;
    }
  }
  if (!missing)
    return tl_session_dispatch_run(stage.kernel(), args);

  if (!mapper.stack && !mapper.open())
    return AEE_ENOMEMORY;
  mapper.next = next;
  // The special entry posts go only inside the admitted kernel callback.
  // If taking resources fails, the helper was never woken.
  tl_stage_wake = &mapper.go;
  AEEResult rc = tl_session_dispatch_run(~stage.kernel(), args);
  if (!tl_stage_wake)
    qurt_sem_down(&mapper.done);
  tl_stage_wake = nullptr;
  return mapper.ok ? rc : AEE_EFAILED;
}

// Simple schedules retain their original single turn word.
struct tl_stage_turns {
  volatile uint32_t *word;
  uint32_t total;
  bool bounded;

  tl_gang::result wait(tl_sched::stop_check stop, tl_stage stage) const {
    if (word) {
      int rc = tl_turn_wait(word, stop.step * total + stage.index(), word + 32,
                            bounded, stop);
      if (rc == TL_TURN_STOPPED)
        return tl_gang::stopped;
      if (rc == TL_TURN_TIMEOUT) {
        tl_turn_write(word + 32, 1);
        return tl_gang::expired;
      }
      if (rc)
        return tl_gang::cancelled;
    }
    return stop.decide(stage.index()) ? tl_gang::stopped : tl_gang::ok;
  }

  bool handoff(tl_stage stage, tl_stage next) const {
    return word && next.words &&
           (uint32_t)next.index() != (stage.index() + 1) % total;
  }

  void finish(uint32_t step, tl_stage stage, AEEResult rc) const {
    if (word)
      tl_turn_write(word,
                    rc ? TL_TURN_FAILED : step * total + stage.index() + 1);
  }
};

// A member's completion is both an input-ready counter for its successor
// and a slot-free counter for its predecessor. Every counter has one writer.
// All members of a stage must complete before its output can be consumed.
struct tl_stage_edges {
  tl_gang::page control;
  const int32_t *depth, *mask;
  unsigned total, rank, first, last;

  tl_gang::page done(unsigned stage, unsigned domain) const {
    return tl_gang::line(control, 6 + 2 * stage + domain);
  }

  tl_gang::result completed(unsigned stage, uint32_t epoch,
                            tl_sched::stop_check stop) const {
    for (unsigned d = 0; d < 2; ++d) {
      if (!(mask[stage] & (1 << d)))
        continue;
      auto rc = tl_gang::wait(control, done(stage, d), epoch, stop);
      if (rc != tl_gang::ok)
        return rc;
    }
    return tl_gang::ok;
  }

  tl_gang::result start(tl_sched::stop_check stop, unsigned s) const {
    using namespace tl_gang;
    uint32_t k = stop.step;
    if (load(line(control, 1)))
      return cancelled;
    if (s) {
      auto rc = completed(s - 1, k + 1, stop);
      if (rc != ok)
        return rc;
    }
    if (!depth[0]) {
      // Strict steps wrap the dependency chain back to stage zero.
      if (!s && k) {
        auto rc = completed(total - 1, k, stop);
        if (rc != ok)
          return rc;
      }
    } else {
      // Intra-step edges already order every PD on this cDSP. Also order
      // the last local stage of k-1 before the first local stage of k.
      if (s == first && k) {
        auto rc = completed(last, k, stop);
        if (rc != ok)
          return rc;
      }
      unsigned slots = depth[s];
      if (slots && k >= slots) {
        auto rc = completed(s + 1, k - slots + 1, stop);
        if (rc != ok)
          return rc;
      }
    }
    return stop.decide(s) ? stopped : ok;
  }

  tl_gang::result admit(tl_sched::stop_check stop, unsigned s) const {
    using namespace tl_gang;
    if (mask[s] == 3) {
      // A gang spans both domains. Reset each member's own epoch before
      // announcing arrival. The preceding gang joined before this reset.
      publish(line(control, 2 + rank), 0);
      uint32_t ticket = stop.step * total + s + 1;
      publish(line(control, 4 + rank), ticket);
      auto rc = tl_gang::wait(control, line(control, 5 - rank), ticket, stop);
      if (rc != ok)
        return rc;
      active = {control, rank, 0, ok};
    }
    return ok;
  }

  static AEEResult status(tl_gang::result rc) {
    if (rc == tl_gang::ok)
      return AEE_SUCCESS;
    if (rc == tl_gang::cancelled)
      return TL_STAGE_GAVE_UP;
    return rc == tl_gang::expired ? TL_STAGE_TIMEOUT : AEE_EFAILED;
  }

  AEEResult finish(uint32_t k, unsigned s, AEEResult rc, bool skipped) const {
    using namespace tl_gang;
    bool join = !skipped && mask[s] == 3;
    if (join) {
      if (!rc)
        rc = status(active.status);
      active = {};
    }
    if (rc) {
      cancel(control, cancelled);
      return rc;
    }
    publish(done(s, rank), k + 1);
    if (join)
      return status(tl_gang::wait(control, done(s, 1 - rank), k + 1));
    return AEE_SUCCESS;
  }
};

static AEEResult tl_session_stages(const int32_t *schedule, int words,
                                   int steps, int total, int turn,
                                   uint32_t budget, int flags) {
  volatile uint32_t *word =
      turn < 0 ? nullptr : (volatile uint32_t *)tl_session_address(turn);
  if ((turn >= 0 && !word) || words < 3 || steps < 0 || total <= 0 ||
      (uint64_t)steps * total > UINT32_MAX || !budget)
    return AEE_EBADPARM;
  const int32_t *end = schedule + words;
  tl_stage_maps maps{budget, 0};
  if (flags & TL_RECYCLE_IOVA) {
    if (words < 5 || schedule[0] < 0 || (unsigned)schedule[1] >= 8)
      return AEE_EBADPARM;
    auto *page = (tl_gang::page)tl_session_address(schedule[0]);
    if (!page)
      return AEE_EFAILED;
    // The first four lines are reserved for ordinary turns and abort.
    maps.iova.channel = tl_gang::line(page, 4 + 3 * schedule[1]);
    schedule += 2;
    words -= 2;
  }
  tl_gang::page dynamic = nullptr;
  unsigned process = 0, participants = 0;
  if (flags & TL_DYNAMIC) {
    if (words < 6 || schedule[0] < 0 ||
        (unsigned)schedule[1] >= tl_sched::processes ||
        (unsigned)schedule[2] >= (1u << tl_sched::processes) ||
        !(schedule[2] & (1u << schedule[1])))
      return AEE_EBADPARM;
    dynamic = (tl_gang::page)tl_session_address(schedule[0]);
    if (!dynamic || tl_gang::load(tl_gang::line(dynamic, tl_sched::header)) !=
                        tl_sched::version)
      return AEE_EFAILED;
    process = schedule[1];
    participants = schedule[2];
    schedule += 3;
    words -= 3;
  }
  bool advanced = flags & TL_EDGE_SCHEDULE;
  unsigned rank = !!(flags & TL_SECOND_DSP);
  tl_stage_edges edges{word, schedule,        nullptr, (unsigned)total,
                       rank, (unsigned)total, 0};
  if (advanced) {
    if (!word || total > TL_MAX_EDGE_STAGES || words < 2 * total + 3)
      return AEE_EBADPARM;
    edges.mask = schedule + total;
    for (int i = 0; i < total; ++i) {
      if (edges.mask[i] < 1 || edges.mask[i] > 3 || edges.depth[i] < 0 ||
          (i + 1 == total ? edges.depth[i] != 0
                          : !!edges.depth[i] != !!edges.depth[0]))
        return AEE_EBADPARM;
      if (edges.mask[i] & (1 << rank)) {
        if (edges.first == (unsigned)total)
          edges.first = i;
        edges.last = i;
      }
    }
    schedule += 2 * total;
  }
  bool indirect = false;
  int last = -1;
  for (tl_stage s{schedule}; s.words < end; s.words = s.arg(s.count())) {
    if (end - s.words < 3 || s.index() <= last || s.index() >= total ||
        s.kernel() < 0 || s.count() < 0 ||
        s.count() > (end - s.words - 3) / 3 ||
        (s.count() > TL_STAGE_PARAMS &&
         (!dynamic || s.count() != TL_STAGE_PARAMS + 1 || !s.guarded())))
      return AEE_EBADPARM;
#ifdef TL_RESIDENT_LIST
    if (flags == TL_RESIDENT_LIST)
      for (int i = 0; i < s.count(); ++i)
        if (s.arg(i)[0] != TL_RESIDENT && s.arg(i)[0] != TL_SCALAR &&
            s.arg(i)[0] != TL_STEP)
          return AEE_EBADPARM;
#endif
    for (int i = 0; dynamic && i < s.count(); ++i) {
      const auto *arg = s.arg(i);
      if (arg[0] != TL_WORD && arg[0] != TL_WHEN && arg[0] != TL_UNLESS)
        continue;
      if ((arg[0] != TL_WORD && i + 1 != s.count()) || arg[1] < 0 ||
          arg[2] < 0 || arg[2] % 4)
        return AEE_EBADPARM;
      indirect = true;
    }
    if (advanced && !(edges.mask[s.index()] & (1 << rank)))
      return AEE_EBADPARM;
    last = s.index();
  }
#if defined(TL_RESIDENT_LIST) && __HEXAGON_ARCH__ == 73 &&                     \
    !defined(TL_HEXAGON_USES_COOPERATIVE)
  // One submission on the same thread that owns HMX. The list has no
  // mapper, turn, or decision point. The kernel joins the pool (including
  // each worker's HMX scope and DMA drain) before returning. Release even
  // on bind or kernel failure, before the caller publishes or waits.
  if (flags == TL_RESIDENT_LIST && !word && steps == 1) {
    return tl_session_dispatch_job([=]() -> AEEResult {
      tl_kernel_resources resources;
      AEEResult status = AEE_SUCCESS;
      for (tl_stage s{schedule}; s.words < end; s.words = s.arg(s.count())) {
#if defined(TL_HEXAGON_USES_VTCM) || defined(TL_HEXAGON_USES_HMX)
        // Earlier lists can leave ownership unknown. Even a resource-free
        // first kernel must fail before binding or writing any output.
        if (int err = __atomic_load_n(&tl_vtcm_poisoned, __ATOMIC_ACQUIRE)) {
          status = TL_KERNEL_STATUS_BASE + err;
          break;
        }
#endif
        void *args[TL_STAGE_PARAMS];
        status = tl_stage_bind(s, 0, args, s.count());
        if (!status)
          status = tl_session_invoke(s.kernel(), args, &resources);
        if (status)
          break;
#ifdef TL_HEXAGON_USES_HMX
        // A pool thread can fail to unlock even in the last kernel.
        if (int err = __atomic_load_n(&tl_vtcm_poisoned, __ATOMIC_ACQUIRE)) {
          status = TL_KERNEL_STATUS_BASE + err;
          break;
        }
#endif
      }
      int cleanup = resources.release();
      if (!status && cleanup)
        status = TL_KERNEL_STATUS_BASE + cleanup;
      return status;
    });
  }
#endif
  tl_stage_turns turns{word, (uint32_t)total,
                       (flags & TL_BOUND_TURN_WAIT) != 0};
  tl_stage_mapper mapper{maps};
  tl_stream_access ranges[TL_STAGE_PARAMS];
  AEEResult rc = AEE_SUCCESS;
  bool ring = advanced && edges.depth[0];
  bool stopped = false;
  for (int step = 0; !rc && !stopped && step < steps; ++step) {
    tl_sched::stop_check stop{dynamic, (uint32_t)step, participants, process,
                              step + 1 == steps};
    for (tl_stage s{schedule}; s.words < end; s.words = s.arg(s.count())) {
      auto ready =
          advanced ? edges.start(stop, s.index()) : turns.wait(stop, s);
      if (ready == tl_gang::stopped) {
        stopped = true;
        break;
      }
      if (ready != tl_gang::ok) {
        rc = tl_stage_edges::status(ready);
        break;
      }
      tl_stage next{s.arg(s.count())};
      // Strict schedules can prefetch across steps. Shutdown retires any
      // unused mappings on stop. Dynamic rings map only at admission.
      bool prefetch = (flags & 1) && (!dynamic || !ring);
      if (next.words == end)
        next.words = step + 1 < steps ? schedule : nullptr;
      if (dynamic) {
        // A single PD has no turn page. Its watchdog uses the spare abort
        // line on the schedule page (control + one line for gang waits).
        auto *control =
            word ? word : tl_gang::line(dynamic, tl_sched::single_abort - 1);
        tl_sched::active = {
            dynamic, process,    (uint32_t)step, 0, (uint32_t)s.index(),
            control, tl_gang::ok};
      }
      void *args[TL_STAGE_PARAMS];
      int arity = s.count();
      bool skip = false;
      if (indirect) {
        ready = s.read_words(args, arity, skip, flags & TL_DEBUG_WORDS);
        if (ready == tl_gang::invalid && word)
          tl_gang::cancel(word, ready);
      }
      if (ready == tl_gang::ok && advanced && !skip)
        ready = edges.admit(stop, s.index());
      if (ready != tl_gang::ok) {
        if (dynamic)
          tl_sched::active = {};
        stopped = ready == tl_gang::stopped;
        if (!stopped)
          rc = tl_stage_edges::status(ready);
        break;
      }
      if (!skip) {
        if (!word)
          tl_stream_accesses = {ranges, 0, TL_STAGE_PARAMS};
        rc = tl_stage_run(s, next, step, mapper, prefetch, args, arity);
      }
      if (dynamic) {
        if (!rc)
          rc = tl_stage_edges::status(tl_sched::active.status);
        tl_sched::active = {};
      }
      auto accesses = tl_stream_accesses;
      tl_stream_accesses = {};
      // Dispatch has joined workers and drained their DMA contexts. The
      // mapper is idle, including on kernel and speculative map failures.
      // Advanced schedules may have a peer even at the same index.
      bool handoff = advanced || turns.handoff(s, next);
      if (!maps.retire(rc ? tl_stage{} : next, handoff ? s : tl_stage{},
                       skip ? tl_stage{} : s,
                       rc ? tl_stream_access_list{} : accesses))
        rc = AEE_EFAILED;
      if (advanced)
        rc = edges.finish(step, s.index(), rc, skip);
      else
        turns.finish(step, s, rc);
      if (rc)
        break;
    }
  }
  bool joined = mapper.close();
  bool retired = maps.retire({});
  if (!maps.iova.drain() || !retired || !joined)
    return AEE_EFAILED;
  return rc;
}
