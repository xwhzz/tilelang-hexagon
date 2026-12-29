#include "session_client.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// Generated with the package (client.py): the wire protocol's constants, and
// the interface, target and library directories this program was built for.
#include "tl_session_wire.h"

// In the generated agent.
int tl_agent_serve(int fd, int processes, const char *domains, int pm_qos);

enum {
  MAX_PROCESSES = 2 * TL_WIRE_PROCESSES_PER_DOMAIN,
  READY_TIMEOUT_MS = 30000, // to open the DSP processes
  CLOSE_TIMEOUT_MS = 10000,
  MAX_MANIFEST = 64 << 20,
  STEPS_OFFSET = 5,      // in every pipeline request
  STATIC_HEADER = 9,     // op, stages, steps
  GROUPED_HEADER = 21,   // op, groups, steps, stages, budget, flags
  RUN_HEADER = 17,       // op, kernel, arguments, output bytes, process
  SEQUENCE_HEADER = 9,   // op, payload bytes, operations
  EVENT_HEADER = 4,      // kind, process, count
  FINAL_FRAME = 7,       // kind, status, steps, flags
  SEQUENCE_REPLY = 28,   // before the timings
  SEQUENCE_TIMING = 16,  // operation, kernel, ns
  SEQUENCE_COPY = 52,    // a Copy descriptor
  SEQUENCE_ARGUMENT = 24 // an argument of a Run descriptor
};

struct buffer {
  int live, streamed, dma_only;
  int64_t size, generation;
};

struct view {
  const char *name;
  int buffer;
  uint64_t offset, size;
};

struct file {
  const char *name, *path;
  int64_t size;
};

enum scalar { INT32, UINT32, FLOAT32 };
struct param {
  const char *name;
  enum scalar type;
  int64_t min, max;
};
struct patch {
  size_t offset, param;
};

// What a sequence's reply is checked against: each operation's kernel, or -1
// for a copy.
struct sequence {
  uint32_t operations, runs;
  int32_t *kernels;
};

enum reply {
  REPLY_STATUS,
  REPLY_DYNAMIC,
  REPLY_SEQUENCE,
  REPLY_RUN,
  REPLY_BATCH
};
struct program {
  const char *name;
  enum reply reply;
  uint8_t *request; // the template, patched in place by every call
  size_t size, param_count, patch_count;
  struct param *params;
  struct patch *patches;
  uint8_t retire[256];
  struct sequence sequence;
  // Pipelines: the steps, and per process the stages it runs as bits.
  int64_t steps;
  int steps_param; // index, or -1
  uint32_t stages;
  uint8_t *stages_of[MAX_PROCESSES];
};

// Allocations that live as long as the session.
struct memory {
  struct memory *previous;
  max_align_t data[];
};

// The agent's thread. Separate from the session, which may be gone before a
// thread that hangs in the driver.
struct agent {
  pthread_t thread;
  pthread_mutex_t mutex;
  pthread_cond_t finished;
  int done, abandoned, status;
  int fd, processes, pm_qos;
  char domains[128];
};

struct tl_session {
  char error[1024];
  int broken, opened;
  int64_t batch[3 + TL_WIRE_MAX_BATCH_ITEMS];
  atomic_int busy;
  struct memory *memory;
  tl_json_document *manifest;
  char directory[PATH_MAX];
  uint8_t *requests; // until the setup has been replayed
  size_t requests_size;

  int processes, recycle_iova;
  int64_t workers[MAX_PROCESSES];
  struct buffer buffers[TL_WIRE_MAX_BUFFERS];
  struct file *files;
  struct view *views;
  struct program *programs;
  size_t file_count, view_count, program_count;

  struct agent *agent;
  int fd, timeout_ms;
  int wake[2]; // written by tl_session_cancel

  // Calls that can be cancelled are numbered from 1. `active` is the one
  // running, or 0, and `requested` the last one a cancel was meant for.
  unsigned long long calls;
  atomic_ullong active, requested;

  // Bytes of a dynamic reply read ahead.
  uint8_t
      frames[2 * (EVENT_HEADER + TL_WIRE_EVENT_CAPACITY * TL_WIRE_EVENT_BYTES)];
  size_t frame_at, frame_end;
};

// tl_session_cancel runs in signal handlers.
_Static_assert(ATOMIC_LLONG_LOCK_FREE == 2,
               "atomic 64-bit words must be lock-free");

__attribute__((format(printf, 3, 4))) static int fail(tl_session *s, int status,
                                                      const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(s->error, sizeof(s->error), format, args);
  va_end(args);
  if (status == TL_SESSION_BROKEN)
    s->broken = 1;
  return status;
}

static void *keep(tl_session *s, size_t count, size_t size) {
  struct memory *memory = NULL;
  if (!size || count <= (SIZE_MAX - sizeof(*memory)) / size)
    memory = (struct memory *)calloc(1, sizeof(*memory) + count * size);
  if (!memory) {
    fail(s, TL_SESSION_FAILED, "out of memory");
    return NULL;
  }
  memory->previous = s->memory;
  s->memory = memory;
  return memory->data;
}

// ---- transfers -------------------------------------------------------------

static int disconnected(tl_session *s) {
  return fail(s, TL_SESSION_BROKEN,
              "the session's agent closed the connection, the DSP state is "
              "unknown (see its messages on stderr)");
}

// Wait until the agent's socket is ready, or `wake` if it is not negative.
static int wait_ready(tl_session *s, short events, int wake, int timeout_ms) {
  struct pollfd fds[2] = {{s->fd, events, 0}, {wake, POLLIN, 0}};
  for (;;) {
    int n = poll(fds, 2, timeout_ms);
    if (n > 0)
      return TL_SESSION_OK;
    if (n == 0)
      return fail(s, TL_SESSION_BROKEN,
                  "the agent did not answer within %d ms, the DSP state is "
                  "unknown",
                  timeout_ms);
    if (errno != EINTR)
      return fail(s, TL_SESSION_BROKEN, "poll failed: %s", strerror(errno));
  }
}

static int send_all(tl_session *s, const void *data, size_t size) {
  const char *at = (const char *)data;
  while (size) {
    ssize_t n = send(s->fd, at, size, MSG_DONTWAIT | MSG_NOSIGNAL);
    if (n > 0) {
      at += n;
      size -= (size_t)n;
    } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (wait_ready(s, POLLOUT, -1, s->timeout_ms))
        return TL_SESSION_BROKEN;
    } else if (n == 0 || errno != EINTR) {
      return disconnected(s);
    }
  }
  return TL_SESSION_OK;
}

static int receive_within(tl_session *s, void *data, size_t size,
                          int timeout_ms) {
  char *at = (char *)data;
  while (size) {
    ssize_t n = recv(s->fd, at, size, MSG_DONTWAIT);
    if (n > 0) {
      at += n;
      size -= (size_t)n;
    } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (wait_ready(s, POLLIN, -1, timeout_ms))
        return TL_SESSION_BROKEN;
    } else if (n == 0 || errno != EINTR) {
      return disconnected(s);
    }
  }
  return TL_SESSION_OK;
}

static int receive(tl_session *s, void *data, size_t size) {
  return receive_within(s, data, size, s->timeout_ms);
}

static const char *status_text(int status, char *text, size_t size) {
  static const struct {
    int status;
    const char *text;
  } known[] = {TL_WIRE_KERNEL_STATUS};
  for (size_t i = 0; i < sizeof(known) / sizeof(*known); ++i)
    if (known[i].status == status)
      return known[i].text;
  if (status == 255)
    return "the FastRPC call failed";
  snprintf(text, size, "status %d", status);
  return text;
}

// A status byte's meaning, as in Session._status. `retire` holds the ones that
// leave the DSP processes unusable, or is NULL.
static int check_status(tl_session *s, int status, const uint8_t *retire,
                        const char *what, const char *name) {
  char text[32];
  if (!status)
    return TL_SESSION_OK;
  if (!retire || !retire[status])
    return fail(s, TL_SESSION_FAILED, "%s %s failed: %s", what, name,
                status_text(status, text, sizeof(text)));
  return fail(s, TL_SESSION_BROKEN, "%s %s failed: %s. Close the session", what,
              name,
              status == TL_WIRE_TURN_TIMEOUT ? "a pipeline turn timed out"
              : status == TL_WIRE_STREAM_ERROR
                  ? "a pipeline mapping or RPC failed"
                  : status_text(status, text, sizeof(text)));
}

static int receive_status(tl_session *s, const uint8_t *retire,
                          const char *what, const char *name) {
  uint8_t status;
  if (receive(s, &status, 1))
    return TL_SESSION_BROKEN;
  return check_status(s, status, retire, what, name);
}

// The checks of sequence.py's receive().
static int receive_sequence(tl_session *s, const struct sequence *sequence,
                            const char *what, const char *name,
                            tl_program_result *result) {
  uint8_t head[SEQUENCE_REPLY], timing[SEQUENCE_TIMING];
  uint32_t words[5];
  int64_t wall;
  if (receive(s, head, sizeof(head)))
    return TL_SESSION_BROKEN;
  memcpy(words, head, sizeof(words));
  memcpy(&wall, head + sizeof(words), sizeof(wall));
  uint32_t completed = words[0], failed = words[1], stage = words[2];
  uint32_t status = words[3], count = words[4];
  uint32_t operations = sequence->operations;
  int valid =
      completed <= operations && count <= operations && stage <= 3 && wall >= 0;
  int64_t last = -1;
  uint32_t runs = 0; // before the operation that failed, or in all
  for (uint32_t i = 0; valid && i < count; ++i) {
    uint32_t entry[2];
    int64_t ns;
    if (receive(s, timing, sizeof(timing)))
      return TL_SESSION_BROKEN;
    memcpy(entry, timing, sizeof(entry));
    memcpy(&ns, timing + sizeof(entry), sizeof(ns));
    valid = entry[0] < operations && (int64_t)entry[0] > last && ns >= 0 &&
            sequence->kernels[entry[0]] >= 0 &&
            (uint32_t)sequence->kernels[entry[0]] == entry[1];
    last = entry[0];
  }
  if (valid && !stage) {
    valid = !status && failed == UINT32_MAX && completed == operations &&
            count == sequence->runs;
  } else if (valid && stage == 1) {
    valid = status && !completed && !count &&
            (failed == UINT32_MAX || failed < operations);
  } else if (valid) {
    valid = status && failed == completed && failed < operations &&
            (sequence->kernels[failed] >= 0) == (stage == 2);
    // Timings are in order, so a full count means every run has one.
    for (uint32_t i = 0; valid && i < completed + (stage == 2); ++i)
      runs += sequence->kernels[i] >= 0;
    valid = valid && runs == count && last < (int64_t)completed + (stage == 2);
  }
  if (!valid)
    return fail(s, TL_SESSION_BROKEN, "%s %s got an invalid sequence reply",
                what, name);
  if (result) {
    result->operations = completed;
    result->operation_ns = wall;
  }
  if (!stage)
    return TL_SESSION_OK;
  char text[32], where[48] = "";
  if (failed != UINT32_MAX)
    snprintf(where, sizeof(where), " at operation %u", failed);
  uint32_t kernel = status - TL_WIRE_KERNEL_STATUS_BASE;
  return fail(
      s, TL_SESSION_FAILED, "%s %s failed in %s%s: %s (0x%08x)", what, name,
      stage == 1   ? "validation"
      : stage == 2 ? "a kernel"
                   : "a copy",
      where,
      kernel > 0 && kernel < 255 ? status_text((int)kernel, text, sizeof(text))
                                 : "FastRPC or agent error",
      status);
}

// ---- dynamic replies -------------------------------------------------------

struct dynamic_call {
  unsigned long long number;
  int cancel_sent;
};

static int send_cancel(tl_session *s, struct dynamic_call *call) {
  const uint8_t op = TL_WIRE_OP_CANCEL;
  if (call->cancel_sent)
    return TL_SESSION_OK;
  // The agent also accepts it after the final frame.
  call->cancel_sent = 1;
  return send_all(s, &op, 1);
}

static int check_cancel(tl_session *s, struct dynamic_call *call) {
  return atomic_load(&s->requested) == call->number ? send_cancel(s, call)
                                                    : TL_SESSION_OK;
}

// The next `size` bytes of the reply, or NULL. The agent sends nothing after
// the final frame, so reading ahead stays within this call.
static const uint8_t *next_bytes(tl_session *s, struct dynamic_call *call,
                                 size_t size) {
  while (s->frame_end - s->frame_at < size) {
    if (check_cancel(s, call))
      return NULL;
    if (s->frame_at) {
      s->frame_end -= s->frame_at;
      memmove(s->frames, s->frames + s->frame_at, s->frame_end);
      s->frame_at = 0;
    }
    ssize_t n = recv(s->fd, s->frames + s->frame_end,
                     sizeof(s->frames) - s->frame_end, MSG_DONTWAIT);
    if (n > 0) {
      s->frame_end += (size_t)n;
    } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (wait_ready(s, POLLIN, s->wake[0], s->timeout_ms))
        return NULL;
      // Empty the pipe before looking at `requested`: a request made after
      // that look has yet to write its byte.
      char drained[64];
      while (read(s->wake[0], drained, sizeof(drained)) > 0) {
      }
    } else if (n == 0 || errno != EINTR) {
      disconnected(s);
      return NULL;
    }
  }
  const uint8_t *bytes = s->frames + s->frame_at;
  s->frame_at += size;
  return bytes;
}

// The checks of Session._pipeline_frames.
static int receive_dynamic(tl_session *s, const struct program *program,
                           uint32_t steps, struct dynamic_call *call,
                           tl_event_fn on_event, void *user,
                           tl_program_result *result) {
  s->frame_at = s->frame_end = 0;
  for (;;) {
    const uint8_t *kind = next_bytes(s, call, 1);
    if (!kind)
      return TL_SESSION_BROKEN;
    if (*kind == 0) {
      const uint8_t *final = next_bytes(s, call, FINAL_FRAME - 1);
      if (!final)
        return TL_SESSION_BROKEN;
      uint32_t done;
      int status = final[0], flags = final[5], stopped = flags & 1;
      memcpy(&done, final + 1, sizeof(done));
      if (flags & ~3 || done > steps || (!stopped && done != steps) ||
          (stopped && !done) || s->frame_at != s->frame_end)
        return fail(s, TL_SESSION_BROKEN,
                    "program %s got an invalid final reply", program->name);
      if (result) {
        result->steps = done;
        result->stopped = stopped;
        result->cancelled = !!(flags & 2);
      }
      return check_status(s, status, program->retire, "program", program->name);
    }
    const uint8_t *head =
        *kind == 1 ? next_bytes(s, call, EVENT_HEADER - 1) : 0;
    if (!head && s->broken)
      return TL_SESSION_BROKEN;
    uint16_t count = 0;
    if (head)
      memcpy(&count, head + 1, sizeof(count));
    if (!head || head[0] >= s->processes || !program->stages_of[head[0]] ||
        !count || count > TL_WIRE_EVENT_CAPACITY)
      return fail(s, TL_SESSION_BROKEN, "program %s got an invalid event frame",
                  program->name);
    // Keep what the header says: next_bytes moves it when it refills.
    tl_event event = {.process = head[0]};
    const uint8_t *records =
        next_bytes(s, call, (size_t)count * TL_WIRE_EVENT_BYTES);
    if (!records)
      return TL_SESSION_BROKEN;
    for (unsigned i = 0; i < count; ++i) {
      uint32_t words[4];
      memcpy(words, records + i * TL_WIRE_EVENT_BYTES, sizeof(words));
      event.step = words[0];
      event.stage = words[1];
      memcpy(&event.tag, &words[2], sizeof(event.tag));
      memcpy(&event.value, &words[3], sizeof(event.value));
      if (event.step >= steps || event.stage >= program->stages ||
          !(program->stages_of[event.process][event.stage / 8] >>
                (event.stage % 8) &
            1))
        return fail(s, TL_SESSION_BROKEN, "program %s got an invalid event",
                    program->name);
      if (on_event && on_event(&event, user) && send_cancel(s, call))
        return TL_SESSION_BROKEN;
      // A slow callback must not hold up a cancel behind buffered events.
      if (check_cancel(s, call))
        return TL_SESSION_BROKEN;
    }
  }
}

// ---- the manifest ----------------------------------------------------------

// Where in the manifest a check failed.
struct place {
  const char *section;
  size_t index;
};

static int bad(tl_session *s, struct place at, const char *problem) {
  return fail(s, TL_SESSION_FAILED,
              "%s/%s: %s[%zu] %s. Export the package again", s->directory,
              TL_WIRE_MANIFEST, at.section, at.index, problem);
}

static int get_integer(tl_session *s, struct place at, const tl_json *object,
                       const char *key, int64_t min, int64_t max,
                       int64_t *value) {
  const tl_json *member = tl_json_get(object, key);
  *value = tl_json_integer(member, min);
  if (tl_json_typeof(member) == TL_JSON_INTEGER && *value >= min &&
      *value <= max)
    return 0;
  char problem[160];
  snprintf(problem, sizeof(problem), "needs an integer '%s' from %lld to %lld",
           key, (long long)min, (long long)max);
  return bad(s, at, problem);
}

static int get_boolean(tl_session *s, struct place at, const tl_json *object,
                       const char *key, int *value) {
  *value = tl_json_boolean(tl_json_get(object, key), -1);
  char problem[64];
  snprintf(problem, sizeof(problem), "needs a boolean '%s'", key);
  return *value < 0 ? bad(s, at, problem) : 0;
}

static int get_string(tl_session *s, struct place at, const tl_json *object,
                      const char *key, const char **value) {
  *value = tl_json_string(tl_json_get(object, key), NULL);
  char problem[64];
  snprintf(problem, sizeof(problem), "needs a string '%s'", key);
  return *value && **value ? 0 : bad(s, at, problem);
}

// An array of objects, and zeroed storage for its records and one more.
static int get_records(tl_session *s, const char *section, size_t size,
                       const tl_json **array, void **storage) {
  *array = tl_json_get(tl_json_root(s->manifest), section);
  if (tl_json_typeof(*array) != TL_JSON_ARRAY)
    return fail(s, TL_SESSION_FAILED, "%s/%s: '%s' is not an array",
                s->directory, TL_WIRE_MANIFEST, section);
  *storage = keep(s, tl_json_length(*array) + 1, size);
  return *storage ? 0 : TL_SESSION_FAILED;
}

static int get_request(tl_session *s, struct place at, const tl_json *record,
                       const uint8_t **request, size_t *size) {
  const tl_json *range = tl_json_get(record, "request");
  int64_t offset, bytes, limit = (int64_t)s->requests_size;
  if (get_integer(s, at, range, "offset", 0, limit, &offset) ||
      get_integer(s, at, range, "size", 1, limit, &bytes))
    return TL_SESSION_FAILED;
  if (bytes > limit - offset)
    return bad(s, at, "has a request outside " TL_WIRE_REQUESTS);
  *request = s->requests + offset;
  *size = (size_t)bytes;
  return 0;
}

static uint32_t word_at(const uint8_t *bytes, size_t offset) {
  uint32_t word;
  memcpy(&word, bytes + offset, sizeof(word));
  return word;
}

// A kernel call without inline tensors, complete as the agent reads it.
static int valid_run(const tl_session *s, const uint8_t *request, size_t size) {
  if (size < RUN_HEADER + 4 || request[0] != TL_WIRE_OP_RUN)
    return 0;
  uint64_t arguments = word_at(request, 5);
  uint64_t input = RUN_HEADER + 12 * arguments;
  return arguments <= INT32_MAX / 3 && !word_at(request, 9) &&
         word_at(request, 13) < (uint32_t)s->processes && input + 4 == size &&
         !word_at(request, (size_t)input);
}

// Reads the operations of a sequence request. 0, or a problem.
static const char *read_sequence(tl_session *s, const uint8_t *request,
                                 size_t size, const tl_json *record,
                                 struct sequence *sequence) {
  if (size < SEQUENCE_HEADER || request[0] != TL_WIRE_OP_SEQUENCE ||
      word_at(request, 1) != size - SEQUENCE_HEADER)
    return "has an incomplete sequence request";
  uint32_t count = word_at(request, 5);
  if (!count || count > TL_WIRE_MAX_OPERATIONS)
    return "has a wrong number of operations";
  sequence->operations = count;
  sequence->kernels = (int32_t *)keep(s, count, sizeof(int32_t));
  if (!sequence->kernels)
    return "is too large";
  size_t at = SEQUENCE_HEADER;
  for (uint32_t i = 0; i < count; ++i) {
    if (size - at < 12)
      return "has an incomplete sequence request";
    size_t bytes = SEQUENCE_COPY;
    sequence->kernels[i] = -1;
    if (word_at(request, at) == 0) {
      uint32_t kernel = word_at(request, at + 4);
      uint32_t arguments = word_at(request, at + 8);
      if (kernel > INT32_MAX || arguments > size / SEQUENCE_ARGUMENT)
        return "has an incomplete sequence request";
      sequence->kernels[i] = (int32_t)kernel;
      ++sequence->runs;
      bytes = 12 + (size_t)arguments * SEQUENCE_ARGUMENT;
    } else if (word_at(request, at) != 1) {
      return "has an unknown sequence operation";
    }
    if (bytes > size - at)
      return "has an incomplete sequence request";
    at += bytes;
  }
  if (at != size)
    return "has bytes after its sequence request";
  if (tl_json_integer(tl_json_get(record, "operations"), -1) != count ||
      tl_json_integer(tl_json_get(record, "runs"), -1) != sequence->runs)
    return "counts other operations than its request";
  return NULL;
}

// Whether a pipeline request is complete, as the agent reads it, and has the
// kind of reply the program expects.
static int valid_pipeline(const tl_session *s, const uint8_t *request,
                          size_t size, uint32_t stages, int dynamic) {
  if (size < STATIC_HEADER)
    return 0;
  uint64_t at;
  if (request[0] == TL_WIRE_OP_PIPELINE) {
    at = STATIC_HEADER;
    if (dynamic || word_at(request, 1) != stages)
      return 0;
    for (uint32_t i = 0; i < stages; ++i) {
      if (at + 12 > size)
        return 0;
      at += 12 + 12 * (uint64_t)word_at(request, (size_t)at + 8);
    }
    return at == size;
  }
  int edges = request[0] == TL_WIRE_OP_EDGES;
  if ((!edges && request[0] != TL_WIRE_OP_STAGES) || size < GROUPED_HEADER ||
      word_at(request, 9) != stages)
    return 0;
  uint32_t groups = word_at(request, 1), flags = word_at(request, 17);
  int recycle = !!(flags & TL_WIRE_RECYCLE_IOVA);
  if (!groups || groups > (uint32_t)s->processes ||
      !!(flags & TL_WIRE_DYNAMIC) != dynamic)
    return 0;
  at = GROUPED_HEADER + 4 * (edges || recycle) + 4 * recycle + 4 * dynamic +
       (edges ? 4 + 4 * (uint64_t)stages : 0);
  for (uint32_t i = 0; i < groups; ++i) {
    if (at + 8 > size)
      return 0;
    at += 8 + 4 * (uint64_t)word_at(request, (size_t)at + 4);
  }
  return at == size;
}

static int read_target(tl_session *s, struct agent *agent) {
  const tl_json *root = tl_json_root(s->manifest);
  const tl_json *target = tl_json_get(root, "target");
  const tl_json *format = tl_json_get(root, "format");
  if (tl_json_typeof(format) != TL_JSON_INTEGER ||
      tl_json_integer(format, 0) != TL_WIRE_FORMAT)
    return fail(s, TL_SESSION_FAILED,
                "%s is not a package of format %d. Export it again",
                s->directory, TL_WIRE_FORMAT);
  const char *iface = tl_json_string(tl_json_get(root, "iface"), "");
  const char *hlos = tl_json_string(tl_json_get(target, "hlos"), "");
  const char *arch = tl_json_string(tl_json_get(target, "arch"), "");
  if (strcmp(iface, TL_WIRE_IFACE) || strcmp(hlos, TL_WIRE_HLOS) ||
      strcmp(arch, TL_WIRE_ARCH))
    return fail(s, TL_SESSION_FAILED,
                "this program was built for %s (%s %s), %s holds '%s' (%s %s). "
                "Use the program exported with the package",
                TL_WIRE_IFACE, TL_WIRE_HLOS, TL_WIRE_ARCH, s->directory, iface,
                hlos, arch);
  const tl_json *domains = tl_json_get(target, "domains");
  const tl_json *workers = tl_json_get(target, "workers");
  size_t count = tl_json_length(domains);
  struct place at = {"target.domains", 0};
  if (tl_json_typeof(domains) != TL_JSON_ARRAY || !count ||
      count > MAX_PROCESSES)
    return bad(s, at, "is not a list of 1 to 8 domains");
  if (tl_json_typeof(workers) != TL_JSON_ARRAY ||
      tl_json_length(workers) != count)
    return bad(s, (struct place){"target.workers", 0},
               "is not one worker count per process");
  s->processes = agent->processes = (int)count;
  size_t used = 0;
  const tl_json *domain = tl_json_first(domains);
  const tl_json *worker = tl_json_first(workers);
  int multiple = 0;
  for (at.index = 0; at.index < count; ++at.index) {
    int64_t id = tl_json_integer(domain, -1);
    if (id < 0 || id > INT32_MAX)
      return bad(s, at, "is not a domain");
    s->workers[at.index] = tl_json_integer(worker, 0);
    if (s->workers[at.index] < 1)
      return bad(s, (struct place){"target.workers", at.index},
                 "is not a positive integer");
    used +=
        (size_t)snprintf(agent->domains + used, sizeof(agent->domains) - used,
                         "%s%lld", used ? "," : "", (long long)id);
    multiple |= id != tl_json_integer(tl_json_first(domains), -1);
    domain = tl_json_next(domain);
    worker = tl_json_next(worker);
  }
  // As the live launch names them: one domain, or one per process.
  if (!multiple)
    agent->domains[strcspn(agent->domains, ",")] = 0;
  // Older packages have no vote.
  if (tl_json_get(target, "rpc_pm_qos") &&
      get_boolean(s, (struct place){"target", 0}, target, "rpc_pm_qos",
                  &agent->pm_qos))
    return TL_SESSION_FAILED;
  return get_boolean(s, (struct place){"target", 0}, target, "recycle_iova",
                     &s->recycle_iova);
}

static int check_size(tl_session *s, const char *path, int64_t size,
                      const char *advice) {
  struct stat info;
  if (stat(path, &info))
    return fail(s, TL_SESSION_FAILED, "%s: %s. %s", path, strerror(errno),
                advice);
  if (!S_ISREG(info.st_mode))
    return fail(s, TL_SESSION_FAILED, "%s is not a file. %s", path, advice);
  if (size >= 0 && info.st_size != size)
    return fail(s, TL_SESSION_FAILED, "%s has %lld bytes, not %lld. %s", path,
                (long long)info.st_size, (long long)size, advice);
  return 0;
}

static const char *in_package(tl_session *s, const char *name) {
  size_t size = strlen(s->directory) + strlen(name) + 2;
  char *path = (char *)keep(s, size, 1);
  if (path)
    snprintf(path, size, "%s/%s", s->directory, name);
  return path;
}

static int read_files(tl_session *s, const tl_open_options *options) {
  const tl_json *array;
  if (get_records(s, "files", sizeof(*s->files), &array, (void **)&s->files))
    return TL_SESSION_FAILED;
  size_t overrides = options ? options->file_count : 0;
  struct place at = {"files", 0};
  for (const tl_json *v = tl_json_first(array); v; v = tl_json_next(v)) {
    struct file *file = &s->files[at.index];
    if (get_string(s, at, v, "name", &file->name) ||
        get_string(s, at, v, "path", &file->path) ||
        get_integer(s, at, v, "size", 0, INT64_MAX, &file->size))
      return TL_SESSION_FAILED;
    if (!strcmp(file->name, TL_WIRE_SETUP) || tl_session_file(s, file->name))
      return bad(s, at, "has a name that is taken");
    ++s->file_count;
    ++at.index;
  }
  for (size_t i = 0; i < overrides; ++i) {
    const tl_file *given = &options->files[i];
    struct file *file = s->files;
    while (file != s->files + s->file_count &&
           (!given->name || strcmp(file->name, given->name)))
      ++file;
    if (file == s->files + s->file_count || !given->path)
      return fail(s, TL_SESSION_INVALID,
                  "the package loads no file named '%s', or it has no path",
                  given->name ? given->name : "");
    file->path = given->path;
  }
  for (size_t i = 0; i < s->file_count; ++i) {
    struct file *file = &s->files[i];
    char advice[256];
    snprintf(advice, sizeof(advice),
             "Copy the file the package was exported for there, or give "
             "another path for '%.64s'",
             file->name);
    if (strlen(file->path) > TL_WIRE_MAX_PATH)
      return fail(s, TL_SESSION_INVALID,
                  "the path of file '%s' is longer than %d bytes", file->name,
                  TL_WIRE_MAX_PATH);
    // The caller's string may not outlive this call.
    char *path = (char *)keep(s, strlen(file->path) + 1, 1);
    if (!path)
      return TL_SESSION_FAILED;
    file->path = strcpy(path, file->path);
    if (check_size(s, file->path, file->size, advice))
      return TL_SESSION_FAILED;
  }
  return 0;
}

// Read a file of the package. The caller frees it.
static char *read_file(tl_session *s, const char *path, int64_t limit,
                       size_t *size) {
  static const char advice[] = "Copy the whole package directory";
  struct stat info;
  char *data = NULL;
  if (check_size(s, path, -1, advice))
    return NULL;
  FILE *f = fopen(path, "rbe");
  if (!f || fstat(fileno(f), &info)) {
    fail(s, TL_SESSION_FAILED, "%s: %s. %s", path, strerror(errno), advice);
  } else if (info.st_size > limit) {
    fail(s, TL_SESSION_FAILED, "%s is larger than %lld bytes. %s", path,
         (long long)limit, advice);
  } else if (!(data = (char *)malloc((size_t)info.st_size + 1))) {
    fail(s, TL_SESSION_FAILED, "out of memory");
  } else if (fread(data, 1, (size_t)info.st_size, f) != (size_t)info.st_size) {
    fail(s, TL_SESSION_FAILED, "%s could not be read. %s", path, advice);
    free(data);
    data = NULL;
  }
  *size = data ? (size_t)info.st_size : 0;
  if (f)
    fclose(f);
  return data;
}

static int read_data(tl_session *s) {
  const tl_json *data = tl_json_get(tl_json_root(s->manifest), "data");
  int64_t setup = -1, requests = -1;
  for (const tl_json *v = tl_json_first(data); v; v = tl_json_next(v)) {
    const char *name = tl_json_string(tl_json_get(v, "name"), "");
    int64_t size = tl_json_integer(tl_json_get(v, "size"), -1);
    if (!strcmp(name, TL_WIRE_SETUP))
      setup = size;
    if (!strcmp(name, TL_WIRE_REQUESTS))
      requests = size;
  }
  const char *skel =
      tl_json_string(tl_json_get(tl_json_root(s->manifest), "skel"), NULL);
  if (setup < 0 || requests < 0 || !skel || strchr(skel, '/'))
    return bad(s, (struct place){"data", 0},
               "does not name the package's files with their sizes");
  static const char advice[] = "Copy the whole package directory";
  const char *path = in_package(s, TL_WIRE_REQUESTS);
  if (!path || check_size(s, path, requests, advice))
    return TL_SESSION_FAILED;
  s->requests = (uint8_t *)read_file(s, path, requests, &s->requests_size);
  if (!s->requests)
    return TL_SESSION_FAILED;
  if ((int64_t)s->requests_size != requests)
    return fail(s, TL_SESSION_FAILED, "%s changed while it was read", path);
  if (!(path = in_package(s, skel)) || check_size(s, path, -1, advice) ||
      !(path = in_package(s, TL_WIRE_SETUP)) ||
      check_size(s, path, setup, advice))
    return TL_SESSION_FAILED;
  if (strlen(path) > TL_WIRE_MAX_PATH)
    return fail(s, TL_SESSION_FAILED,
                "the path %s is longer than %d bytes. Move the package", path,
                TL_WIRE_MAX_PATH);
  // Loads name it like a declared file. get_records left room for it.
  s->files[s->file_count].name = TL_WIRE_SETUP;
  s->files[s->file_count].path = path;
  s->files[s->file_count].size = setup;
  return 0;
}

// ---- the setup -------------------------------------------------------------

// Describe a record for messages, as in "load of 'weights' into buffer 3".
static void describe(const tl_json *record, char *text, size_t size) {
  const char *op = tl_json_string(tl_json_get(record, "op"), "?");
  long long id = tl_json_integer(tl_json_get(record, "id"), -1);
  if (!strcmp(op, "load"))
    snprintf(text, size, "load of '%s' into buffer %lld",
             tl_json_string(tl_json_get(record, "file"), "?"), id);
  else if (!strcmp(op, "alloc") || !strcmp(op, "free"))
    snprintf(text, size, "%s of buffer %lld", op, id);
  else if (!strcmp(op, "run"))
    snprintf(text, size, "run of kernel '%s'",
             tl_json_string(tl_json_get(tl_json_get(record, "call"), "kernel"),
                            "?"));
  else
    snprintf(text, size, "%s", op);
}

struct step {
  const uint8_t *request;
  size_t size;
  const struct file *file; // of a load
  int64_t expect;          // an allocation's id, a load's byte count
  struct sequence sequence;
};

// The record's request must be the one its fields describe. `s->buffers`
// follows the allocations.
static int check_alloc(tl_session *s, struct place at, const tl_json *record,
                       struct step *step) {
  uint8_t request[14];
  int64_t size, id, generation;
  int streamed, writable, dma_only = 0;
  if (get_integer(s, at, record, "id", 0, TL_WIRE_MAX_BUFFERS - 1, &id) ||
      get_integer(s, at, record, "size", 1, INT32_MAX, &size) ||
      get_integer(s, at, record, "generation", 1, INT64_MAX, &generation) ||
      get_boolean(s, at, record, "streamed", &streamed) ||
      get_boolean(s, at, record, "writable", &writable) ||
      (tl_json_get(record, "dma_only") &&
       get_boolean(s, at, record, "dma_only", &dma_only)))
    return TL_SESSION_FAILED;
  const tl_json *processes = tl_json_get(record, "processes");
  uint32_t mask = 0;
  if (tl_json_typeof(processes) != TL_JSON_ARRAY || !tl_json_first(processes))
    return bad(s, at, "needs a list 'processes'");
  for (const tl_json *v = tl_json_first(processes); v; v = tl_json_next(v)) {
    int64_t process = tl_json_integer(v, -1);
    if (process < 0 || process >= s->processes)
      return bad(s, at, "names a process outside the target's");
    mask |= 1u << process;
  }
  struct buffer *buffer = &s->buffers[id];
  if (buffer->live || generation != buffer->generation + 1)
    return bad(s, at, "reuses a buffer id out of order");
  if (dma_only &&
      (streamed || writable || size % 128 || strcmp(TL_WIRE_ARCH, "v73") ||
       strcmp(TL_WIRE_HLOS, "linux")))
    return bad(s, at, "invalid dma_only allocation");
  *buffer = (struct buffer){1, streamed, dma_only, size, generation};
  request[0] = dma_only          ? TL_WIRE_OP_DMA_ALLOC
               : !streamed       ? TL_WIRE_OP_ALLOC
               : s->recycle_iova ? TL_WIRE_OP_IOVA_STREAM
                                 : TL_WIRE_OP_STREAM;
  uint64_t bytes = (uint64_t)size;
  memcpy(request + 1, &bytes, sizeof(bytes));
  memcpy(request + 9, &mask, sizeof(mask));
  request[13] = (uint8_t)writable;
  size_t length = streamed ? 14 : 13;
  if (step->size != length || memcmp(step->request, request, length))
    return bad(s, at, "differs from its request");
  step->expect = id;
  return 0;
}

static int check_free(tl_session *s, struct place at, const tl_json *record,
                      struct step *step) {
  uint8_t request[5];
  int64_t id;
  int streamed;
  if (get_integer(s, at, record, "id", 0, TL_WIRE_MAX_BUFFERS - 1, &id) ||
      get_boolean(s, at, record, "streamed", &streamed))
    return TL_SESSION_FAILED;
  if (!s->buffers[id].live || s->buffers[id].streamed != streamed)
    return bad(s, at, "frees a buffer that is not allocated");
  s->buffers[id].live = 0;
  request[0] = streamed ? TL_WIRE_OP_FREE_STREAM : TL_WIRE_OP_FREE;
  int32_t word = (int32_t)id;
  memcpy(request + 1, &word, sizeof(word));
  if (step->size != sizeof(request) ||
      memcmp(step->request, request, sizeof(request)))
    return bad(s, at, "differs from its request");
  step->expect = streamed;
  return 0;
}

static int check_load(tl_session *s, struct place at, const tl_json *record,
                      struct step *step) {
  uint8_t request[29];
  int64_t id;
  int64_t range[3]; // the buffer's offset and size, the file's start
  const char *name;
  if (get_integer(s, at, record, "id", 0, TL_WIRE_MAX_BUFFERS - 1, &id) ||
      get_integer(s, at, record, "offset", 0, INT32_MAX, &range[0]) ||
      get_integer(s, at, record, "size", 0, INT32_MAX, &range[1]) ||
      get_integer(s, at, record, "start", 0, INT64_MAX, &range[2]) ||
      get_integer(s, at, record, "expect", 0, range[1], &step->expect) ||
      get_string(s, at, record, "file", &name))
    return TL_SESSION_FAILED;
  const struct buffer *buffer = &s->buffers[id];
  if (!buffer->live || range[0] > buffer->size ||
      range[1] > buffer->size - range[0])
    return bad(s, at, "loads outside an allocated buffer");
  // The entry after the last file is the setup data.
  for (size_t i = 0; i <= s->file_count; ++i)
    if (!strcmp(s->files[i].name, name))
      step->file = &s->files[i];
  if (!step->file)
    return bad(s, at, "loads a file that is not in 'files'");
  int64_t left = range[2] < step->file->size ? step->file->size - range[2] : 0;
  if (step->expect != (left < range[1] ? left : range[1]))
    return bad(s, at, "expects other bytes than its file holds");
  request[0] = TL_WIRE_OP_LOAD;
  int32_t word = (int32_t)id;
  memcpy(request + 1, &word, sizeof(word));
  memcpy(request + 5, range, sizeof(range));
  if (step->size != sizeof(request) ||
      memcmp(step->request, request, sizeof(request)))
    return bad(s, at, "differs from its request");
  return 0;
}

// Bound the frame here. The agent validates every item before launching any.
static int valid_batch(const uint8_t *wire, size_t size,
                       const tl_json *record) {
  if (size <= 13 || size - 13 > TL_WIRE_MAX_BATCH_BYTES ||
      wire[0] != TL_WIRE_OP_BATCH || word_at(wire, 5) != size - 13)
    return 0;
  uint32_t count = word_at(wire, 1), limit = word_at(wire, 9);
  return count && count <= TL_WIRE_MAX_BATCH_ITEMS && limit &&
         limit <= INT32_MAX - 6000 &&
         count == tl_json_integer(tl_json_get(record, "items"), -1) &&
         limit == tl_json_integer(tl_json_get(record, "call_limit_ms"), -1);
}

static int receive_batch(tl_session *s, const uint8_t *wire, const char *name,
                         tl_program_result *result) {
  uint32_t count = word_at(wire, 1);
  int64_t limit = (int64_t)word_at(wire, 9) * 1000000;
  if (receive(s, s->batch, (count + 3) * sizeof(int64_t)))
    return TL_SESSION_BROKEN;
  int64_t status = s->batch[0], failed = s->batch[1], left = s->batch[2];
  int64_t *times = s->batch + 3;
  if (status < 0 || status > 255 || failed < 0 || failed > count ||
      !!status != !!failed)
    return fail(s, TL_SESSION_BROKEN, "invalid batch status for %s", name);
  for (uint32_t i = 0; i < count; ++i) {
    if (times[i] < 0 || times[i] > left ||
        (failed && i >= failed && times[i]) ||
        ((!failed || i + 1 < failed) && times[i] >= limit))
      return fail(s, TL_SESSION_BROKEN, "invalid batch timings for %s", name);
    left -= times[i];
  }
  if (result) {
    result->items = count;
    result->failed_item = (uint32_t)failed;
    result->batch_ns = s->batch[2];
    result->item_ns = times;
  }
  if (!status)
    return TL_SESSION_OK;
  char text[32];
  int broken = status == TL_WIRE_TURN_TIMEOUT || status == TL_WIRE_STREAM_ERROR;
  return fail(s, broken ? TL_SESSION_BROKEN : TL_SESSION_FAILED,
              "%s batch item %d failed: %s", name, (int)failed - 1,
              status == TL_WIRE_TURN_TIMEOUT ? "timed out"
              : status == TL_WIRE_STREAM_ERROR
                  ? "RPC or cache sync failed"
                  : status_text((int)status, text, sizeof(text)));
}

static int read_setup(tl_session *s, struct step **steps, size_t *count) {
  const tl_json *array;
  if (get_records(s, "setup", sizeof(**steps), &array, (void **)steps))
    return TL_SESSION_FAILED;
  struct place at = {"setup", 0};
  for (const tl_json *v = tl_json_first(array); v; v = tl_json_next(v)) {
    struct step *step = &(*steps)[at.index];
    const char *op;
    if (get_string(s, at, v, "op", &op) ||
        get_request(s, at, v, &step->request, &step->size))
      return TL_SESSION_FAILED;
    if (!strcmp(op, "alloc")) {
      if (check_alloc(s, at, v, step))
        return TL_SESSION_FAILED;
    } else if (!strcmp(op, "free")) {
      if (check_free(s, at, v, step))
        return TL_SESSION_FAILED;
    } else if (!strcmp(op, "load")) {
      if (check_load(s, at, v, step))
        return TL_SESSION_FAILED;
    } else if (!strcmp(op, "run")) {
      if (!valid_run(s, step->request, step->size))
        return bad(s, at, "has an incomplete kernel call");
    } else if (!strcmp(op, "batch")) {
      if (!valid_batch(step->request, step->size, v))
        return bad(s, at, "differs from its batch request");
    } else if (!strcmp(op, "sequence")) {
      const char *problem =
          read_sequence(s, step->request, step->size, v, &step->sequence);
      if (problem)
        return bad(s, at, problem);
    } else {
      return bad(s, at, "has an unknown operation");
    }
    ++at.index;
  }
  *count = at.index;
  return 0;
}

static int replay_step(tl_session *s, const char *what,
                       const struct step *step) {
  int64_t got = 0;
  uint8_t op = step->request[0];
  if (send_all(s, step->request, step->size))
    return TL_SESSION_BROKEN;
  if (op == TL_WIRE_OP_LOAD) {
    uint32_t length = (uint32_t)strlen(step->file->path);
    if (send_all(s, &length, sizeof(length)) ||
        send_all(s, step->file->path, length) || receive(s, &got, sizeof(got)))
      return TL_SESSION_BROKEN;
    if (got < 0)
      return fail(s, TL_SESSION_FAILED,
                  "%s failed: expected %lld bytes, the agent could not read %s",
                  what, (long long)step->expect, step->file->path);
    if (got != step->expect)
      return fail(s, TL_SESSION_FAILED,
                  "%s failed: expected %lld bytes, the agent read %lld from %s",
                  what, (long long)step->expect, (long long)got,
                  step->file->path);
    return 0;
  }
  if (op == TL_WIRE_OP_ALLOC || op == TL_WIRE_OP_DMA_ALLOC ||
      op == TL_WIRE_OP_STREAM || op == TL_WIRE_OP_IOVA_STREAM) {
    int32_t id;
    if (receive(s, &id, sizeof(id)))
      return TL_SESSION_BROKEN;
    if (id < 0)
      return fail(s, TL_SESSION_FAILED,
                  "%s failed: expected id %lld, the agent could not allocate "
                  "and map the memory (%d)",
                  what, (long long)step->expect, id);
    if (id != step->expect)
      return fail(s, TL_SESSION_FAILED,
                  "%s failed: expected id %lld, the agent gave %d", what,
                  (long long)step->expect, id);
    return 0;
  }
  if (op == TL_WIRE_OP_BATCH)
    return receive_batch(s, step->request, what, NULL);
  if (op == TL_WIRE_OP_SEQUENCE)
    return receive_sequence(s, &step->sequence, "the", what, NULL);
  if (op == TL_WIRE_OP_FREE)
    return 0;
  uint8_t status;
  char text[32];
  if (receive(s, &status, 1))
    return TL_SESSION_BROKEN;
  if (status)
    return fail(s, TL_SESSION_FAILED, "%s failed: expected status 0, got %s",
                what, status_text(status, text, sizeof(text)));
  return 0;
}

// Any failure ends the open, so a recoverable one needs no distinction.
static int replay_setup(tl_session *s, const struct step *steps, size_t count) {
  const tl_json *record =
      tl_json_first(tl_json_get(tl_json_root(s->manifest), "setup"));
  for (size_t i = 0; i < count; ++i, record = tl_json_next(record)) {
    char what[256], operation[160];
    describe(record, operation, sizeof(operation));
    snprintf(what, sizeof(what), "setup[%zu], %s,", i, operation);
    int status = replay_step(s, what, &steps[i]);
    if (status == TL_SESSION_BROKEN) {
      char cause[512];
      snprintf(cause, sizeof(cause), "%.511s", s->error);
      return fail(s, status, "%s did not complete: %s", what, cause);
    }
    if (status)
      return status;
  }
  return 0;
}

// ---- programs and views ----------------------------------------------------

static int read_params(tl_session *s, struct place at, const tl_json *record,
                       struct program *program) {
  const tl_json *params = tl_json_get(record, "params");
  const tl_json *patches = tl_json_get(record, "patches");
  if (tl_json_typeof(params) != TL_JSON_ARRAY ||
      tl_json_typeof(patches) != TL_JSON_ARRAY)
    return bad(s, at, "needs lists 'params' and 'patches'");
  program->params = (struct param *)keep(s, tl_json_length(params) + 1,
                                         sizeof(*program->params));
  program->patches = (struct patch *)keep(s, tl_json_length(patches) + 1,
                                          sizeof(*program->patches));
  if (!program->params || !program->patches)
    return TL_SESSION_FAILED;
  static const char *const types[] = {"int32", "uint32", "float32"};
  static const int64_t limits[][2] = {{INT32_MIN, INT32_MAX}, {0, UINT32_MAX}};
  for (const tl_json *v = tl_json_first(params); v; v = tl_json_next(v)) {
    struct param *param = &program->params[program->param_count];
    const char *type;
    int found = -1;
    if (get_string(s, at, v, "name", &param->name) ||
        get_string(s, at, v, "type", &type))
      return TL_SESSION_FAILED;
    for (int i = 0; i < 3; ++i)
      if (!strcmp(type, types[i]))
        found = i;
    if (found < 0)
      return bad(s, at, "has a parameter of an unknown type");
    param->type = (enum scalar)found;
    if (param->type != FLOAT32 &&
        (get_integer(s, at, v, "min", limits[found][0], limits[found][1],
                     &param->min) ||
         get_integer(s, at, v, "max", param->min, limits[found][1],
                     &param->max)))
      return TL_SESSION_FAILED;
    for (size_t i = 0; i < program->param_count; ++i)
      if (!strcmp(program->params[i].name, param->name))
        return bad(s, at, "has two parameters of one name");
    ++program->param_count;
  }
  // The bytes before the arguments keep the agent and client in step. Only a
  // pipeline's steps vary there.
  size_t header = program->reply == REPLY_RUN                  ? RUN_HEADER
                  : program->reply == REPLY_SEQUENCE           ? SEQUENCE_HEADER
                  : program->request[0] == TL_WIRE_OP_PIPELINE ? STATIC_HEADER
                                                               : GROUPED_HEADER;
  int pipeline =
      program->reply == REPLY_STATUS || program->reply == REPLY_DYNAMIC;
  const char *steps_param =
      tl_json_string(tl_json_get(record, "steps_param"), "");
  program->steps_param = -1;
  for (const tl_json *v = tl_json_first(patches); v; v = tl_json_next(v)) {
    struct patch *patch = &program->patches[program->patch_count];
    const char *name, *type;
    int64_t offset;
    if (get_integer(s, at, v, "offset", 0, INT64_MAX, &offset) ||
        get_string(s, at, v, "param", &name) ||
        get_string(s, at, v, "type", &type))
      return TL_SESSION_FAILED;
    patch->offset = (size_t)offset;
    int is_steps = pipeline && offset == STEPS_OFFSET;
    if (program->size < 4 || patch->offset > program->size - 4 ||
        (patch->offset < header && !is_steps))
      return bad(s, at, "has a patch outside its request's arguments");
    while (patch->param < program->param_count &&
           strcmp(program->params[patch->param].name, name))
      ++patch->param;
    if (patch->param == program->param_count ||
        strcmp(types[program->params[patch->param].type], type))
      return bad(s, at, "has a patch for an unknown parameter");
    if (is_steps) {
      if (strcmp(steps_param, name) ||
          program->params[patch->param].type != INT32 ||
          program->params[patch->param].min < 0)
        return bad(s, at, "has another parameter as its steps");
      program->steps_param = (int)patch->param;
    }
    ++program->patch_count;
  }
  return 0;
}

static int read_pipeline(tl_session *s, struct place at, const tl_json *record,
                         struct program *program) {
  const tl_json *processes = tl_json_get(record, "processes");
  int64_t stages;
  // Every stage has an entry in some process's list, which bounds the bitmaps.
  size_t entries = 0;
  for (const tl_json *v = tl_json_first(processes); v; v = tl_json_next(v))
    entries += tl_json_length(tl_json_get(v, "stages"));
  if (entries > INT32_MAX)
    entries = INT32_MAX;
  if (get_integer(s, at, record, "stages", 1, (int64_t)entries, &stages))
    return TL_SESSION_FAILED;
  program->stages = (uint32_t)stages;
  if (!valid_pipeline(s, program->request, program->size, program->stages,
                      program->reply == REPLY_DYNAMIC))
    return bad(s, at, "differs from its pipeline request");
  for (const tl_json *v = tl_json_first(processes); v; v = tl_json_next(v)) {
    int64_t process;
    if (get_integer(s, at, v, "process", 0, s->processes - 1, &process))
      return TL_SESSION_FAILED;
    if (program->stages_of[process])
      return bad(s, at, "lists a process twice");
    uint8_t *bits = (uint8_t *)keep(s, program->stages / 8 + 1, 1);
    if (!(program->stages_of[process] = bits))
      return TL_SESSION_FAILED;
    const tl_json *list = tl_json_get(v, "stages");
    for (const tl_json *i = tl_json_first(list); i; i = tl_json_next(i)) {
      int64_t stage = tl_json_integer(i, -1);
      if (stage < 0 || stage >= stages)
        return bad(s, at, "lists a stage it does not have");
      bits[stage / 8] |= (uint8_t)(1 << stage % 8);
    }
  }
  // Without a parameter the steps are part of the request.
  program->steps = word_at(program->request, STEPS_OFFSET);
  if (program->steps_param < 0 &&
      tl_json_integer(tl_json_get(record, "steps"), -1) != program->steps)
    return bad(s, at, "has other steps than its request");
  return 0;
}

static int read_programs(tl_session *s) {
  const tl_json *array;
  if (get_records(s, "programs", sizeof(*s->programs), &array,
                  (void **)&s->programs))
    return TL_SESSION_FAILED;
  static const char *const replies[] = {"status", "dynamic", "sequence", "run",
                                        "batch"};
  struct place at = {"programs", 0};
  for (const tl_json *v = tl_json_first(array); v; v = tl_json_next(v)) {
    struct program *program = &s->programs[at.index];
    const uint8_t *request;
    const char *reply;
    int found = -1;
    if (get_string(s, at, v, "name", &program->name) ||
        get_string(s, at, v, "reply", &reply) ||
        get_request(s, at, v, &request, &program->size))
      return TL_SESSION_FAILED;
    for (size_t i = 0; i < at.index; ++i)
      if (!strcmp(s->programs[i].name, program->name))
        return bad(s, at, "has the name of another program");
    for (int i = 0; i <= REPLY_BATCH; ++i)
      if (!strcmp(reply, replies[i]))
        found = i;
    if (found < 0)
      return bad(s, at, "has an unknown reply");
    program->reply = (enum reply)found;
    if (!(program->request = (uint8_t *)keep(s, program->size, 1)))
      return TL_SESSION_FAILED;
    memcpy(program->request, request, program->size);
    const tl_json *retire = tl_json_get(v, "retire");
    if (tl_json_typeof(retire) != TL_JSON_ARRAY)
      return bad(s, at, "needs a list 'retire'");
    for (const tl_json *i = tl_json_first(retire); i; i = tl_json_next(i)) {
      int64_t status = tl_json_integer(i, 0);
      if (status < 1 || status > 255)
        return bad(s, at, "has a wrong status in 'retire'");
      program->retire[status] = 1;
    }
    if (read_params(s, at, v, program))
      return TL_SESSION_FAILED;
    if (program->reply == REPLY_RUN) {
      if (!valid_run(s, request, program->size))
        return bad(s, at, "has an incomplete kernel call");
    } else if (program->reply == REPLY_BATCH) {
      if (program->param_count || program->patch_count ||
          !valid_batch(request, program->size, v))
        return bad(s, at, "differs from its fixed batch request");
    } else if (program->reply == REPLY_SEQUENCE) {
      const char *problem =
          read_sequence(s, request, program->size, v, &program->sequence);
      if (problem)
        return bad(s, at, problem);
    } else if (read_pipeline(s, at, v, program)) {
      return TL_SESSION_FAILED;
    }
    s->program_count = ++at.index;
  }
  return 0;
}

static int read_views(tl_session *s) {
  const tl_json *array;
  if (get_records(s, "views", sizeof(*s->views), &array, (void **)&s->views))
    return TL_SESSION_FAILED;
  struct place at = {"views", 0};
  for (const tl_json *v = tl_json_first(array); v; v = tl_json_next(v)) {
    struct view *view = &s->views[at.index];
    int64_t id, offset, size;
    if (get_string(s, at, v, "name", &view->name) ||
        get_integer(s, at, v, "buffer", 0, TL_WIRE_MAX_BUFFERS - 1, &id) ||
        get_integer(s, at, v, "offset", 0, INT32_MAX, &offset) ||
        get_integer(s, at, v, "size", 0, INT32_MAX, &size))
      return TL_SESSION_FAILED;
    if (tl_view_size(s, view->name) >= 0)
      return bad(s, at, "has the name of another view");
    if (!s->buffers[id].live || offset > s->buffers[id].size ||
        size > s->buffers[id].size - offset)
      return bad(s, at, "is outside an allocated buffer");
    int dma_only = 0;
    if (tl_json_get(v, "dma_only") &&
        get_boolean(s, at, v, "dma_only", &dma_only))
      return TL_SESSION_FAILED;
    if (dma_only != s->buffers[id].dma_only)
      return bad(s, at, "view dma_only differs from its allocation");
    if (dma_only) {
      if (offset || size != s->buffers[id].size)
        return bad(s, at, "a dma_only view must cover its entire allocation");
      for (size_t i = 0; i < s->view_count; ++i)
        if (s->views[i].buffer == id)
          return bad(s, at, "dma_only views cannot share an allocation");
    }
    view->buffer = (int)id;
    view->offset = (uint64_t)offset;
    view->size = (uint64_t)size;
    s->view_count = ++at.index;
  }
  return 0;
}

// ---- the agent's thread ----------------------------------------------------

static void free_agent(struct agent *agent) {
  pthread_cond_destroy(&agent->finished);
  pthread_mutex_destroy(&agent->mutex);
  free(agent);
}

static struct agent *new_agent(void) {
  struct agent *agent = (struct agent *)calloc(1, sizeof(*agent));
  pthread_condattr_t clock;
  if (!agent)
    return NULL;
  if (pthread_condattr_init(&clock)) {
    free(agent);
    return NULL;
  }
  int failed = pthread_condattr_setclock(&clock, CLOCK_MONOTONIC) ||
               pthread_cond_init(&agent->finished, &clock);
  pthread_condattr_destroy(&clock);
  if (failed || pthread_mutex_init(&agent->mutex, NULL)) {
    if (!failed)
      pthread_cond_destroy(&agent->finished);
    free(agent);
    return NULL;
  }
  return agent;
}

static void *run_agent(void *arg) {
  struct agent *agent = (struct agent *)arg;
  int status = tl_agent_serve(agent->fd, agent->processes, agent->domains,
                              agent->pm_qos);
  pthread_mutex_lock(&agent->mutex);
  agent->status = status;
  agent->done = 1;
  int abandoned = agent->abandoned;
  pthread_cond_signal(&agent->finished);
  pthread_mutex_unlock(&agent->mutex);
  if (abandoned)
    free_agent(agent);
  return NULL;
}

// Join the agent's thread, or leave it to itself when it does not end. Its
// status, or -1.
static int finish_agent(struct agent *agent) {
  struct timespec until;
  clock_gettime(CLOCK_MONOTONIC, &until);
  until.tv_sec += CLOSE_TIMEOUT_MS / 1000;
  pthread_t thread = agent->thread;
  pthread_mutex_lock(&agent->mutex);
  while (!agent->done &&
         !pthread_cond_timedwait(&agent->finished, &agent->mutex, &until)) {
  }
  int done = agent->done, status = agent->status;
  agent->abandoned = !done;
  pthread_mutex_unlock(&agent->mutex);
  if (!done) {
    pthread_detach(thread);
    return -1;
  }
  pthread_join(thread, NULL);
  free_agent(agent);
  return status;
}

static int close_on_exec(int fd, int nonblocking) {
  int flags = fcntl(fd, F_GETFL);
  return fcntl(fd, F_SETFD, FD_CLOEXEC) || flags < 0 ||
         (nonblocking && fcntl(fd, F_SETFL, flags | O_NONBLOCK));
}

static int start_agent(tl_session *s, struct agent *agent) {
  int ends[2];
  if (pipe(s->wake)) {
    s->wake[0] = s->wake[1] = -1;
    return fail(s, TL_SESSION_FAILED, "pipe failed: %s", strerror(errno));
  }
  if (close_on_exec(s->wake[0], 1) || close_on_exec(s->wake[1], 1))
    return fail(s, TL_SESSION_FAILED, "fcntl failed: %s", strerror(errno));
  if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends))
    return fail(s, TL_SESSION_FAILED, "socketpair failed: %s", strerror(errno));
  s->fd = ends[0];
  agent->fd = ends[1];
  int error = pthread_create(&agent->thread, NULL, run_agent, agent);
  if (error) {
    close(ends[1]);
    return fail(s, TL_SESSION_FAILED, "could not start the agent's thread: %s",
                strerror(error));
  }
  s->agent = agent; // now released by finish_agent
  return 0;
}

// FastRPC reads the variables when a process opens, and again when the DSP
// loads another library. They stay set.
static int set_library_paths(tl_session *s) {
  static const char *const names[] = {TL_WIRE_LIBRARY_VARIABLES};
  char path[PATH_MAX + sizeof(TL_WIRE_LIBRARY_DIRS) + 1];
  if (strchr(s->directory, ';'))
    return fail(s, TL_SESSION_FAILED,
                "the DSP cannot load libraries from a path with ';': %s",
                s->directory);
  snprintf(path, sizeof(path), "%s;%s", s->directory, TL_WIRE_LIBRARY_DIRS);
  for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i)
    if (setenv(names[i], path, 1))
      return fail(s, TL_SESSION_FAILED, "setenv failed: %s", strerror(errno));
  return 0;
}

// The first replies come once the DSP processes are open.
static int check_workers(tl_session *s) {
  for (int32_t p = 0; p < s->processes; ++p) {
    uint8_t request[5] = {p ? TL_WIRE_OP_PROCESS_CAPACITY
                            : TL_WIRE_OP_WORKER_CAPACITY};
    int32_t workers;
    memcpy(request + 1, &p, sizeof(p));
    if (send_all(s, request, p ? sizeof(request) : 1) ||
        receive_within(s, &workers, sizeof(workers),
                       p || s->timeout_ms < READY_TIMEOUT_MS
                           ? s->timeout_ms
                           : READY_TIMEOUT_MS))
      return TL_SESSION_BROKEN;
    s->opened = 1;
    if (workers < 1)
      return fail(s, TL_SESSION_FAILED,
                  "process %d did not report its worker capacity", p);
    if (workers < s->workers[p])
      return fail(s, TL_SESSION_FAILED,
                  "the package needs %lld DSP workers on process %d, this "
                  "device has %d. Export it with worker_capacity=%d",
                  (long long)s->workers[p], p, workers, workers);
  }
  return 0;
}

static int open_session(tl_session *s, const char *package_dir,
                        const tl_open_options *options, struct agent *agent) {
  char *directory = package_dir ? realpath(package_dir, NULL) : NULL;
  if (!directory)
    return fail(s, TL_SESSION_INVALID, "%s: %s. Give a package directory",
                package_dir ? package_dir : "(null)",
                package_dir ? strerror(errno) : "no path");
  size_t length = strlen(directory);
  if (length < sizeof(s->directory))
    memcpy(s->directory, directory, length + 1);
  free(directory);
  if (length >= sizeof(s->directory))
    return fail(s, TL_SESSION_INVALID, "the package's path is too long");
  if (options && options->timeout_ms < 0)
    return fail(s, TL_SESSION_INVALID, "timeout_ms must not be negative");
  if (options && options->file_count && !options->files)
    return fail(s, TL_SESSION_INVALID, "file_count is set without files");
  s->timeout_ms = options && options->timeout_ms ? options->timeout_ms
                                                 : TL_WIRE_CALL_TIMEOUT_MS;

  char problem[128];
  size_t size;
  const char *path = in_package(s, TL_WIRE_MANIFEST);
  char *text = path ? read_file(s, path, MAX_MANIFEST, &size) : NULL;
  if (!text)
    return TL_SESSION_FAILED;
  s->manifest = tl_json_parse(text, size, problem, sizeof(problem));
  free(text);
  if (!s->manifest)
    return fail(s, TL_SESSION_FAILED,
                "%s is damaged: %s. Copy the package again", path, problem);
  struct step *steps;
  size_t count = 0;
  int status;
  if (read_target(s, agent) || read_files(s, options) || read_data(s) ||
      read_setup(s, &steps, &count) || read_programs(s) || read_views(s) ||
      set_library_paths(s))
    return TL_SESSION_FAILED;
  if ((status = start_agent(s, agent)) || (status = check_workers(s)) ||
      (status = replay_setup(s, steps, count)))
    return status;
  free(s->requests);
  s->requests = NULL;
  return 0;
}

static void free_session(tl_session *s) {
  if (s->fd >= 0)
    close(s->fd);
  for (int i = 0; i < 2; ++i)
    if (s->wake[i] >= 0)
      close(s->wake[i]);
  for (struct memory *memory = s->memory; memory;) {
    struct memory *previous = memory->previous;
    free(memory);
    memory = previous;
  }
  free(s->requests);
  tl_json_free(s->manifest);
  free(s);
}

// Disconnects, and waits for the agent to release the DSP. Its status, -1 when
// it does not end, 0 when none was started.
static int stop_agent(tl_session *s) {
  struct agent *agent = s->agent;
  s->agent = NULL;
  if (s->fd >= 0)
    close(s->fd);
  s->fd = -1;
  return agent ? finish_agent(agent) : 0;
}

tl_session *tl_session_open(const char *package_dir,
                            const tl_open_options *options, char *error,
                            size_t error_size) {
  error_size = error ? error_size : 0;
  tl_session *s = (tl_session *)calloc(1, sizeof(*s));
  struct agent *agent = s ? new_agent() : NULL;
  if (!agent) {
    free(s);
    snprintf(error, error_size, "out of memory");
    return NULL;
  }
  s->fd = s->wake[0] = s->wake[1] = -1;
  if (!open_session(s, package_dir, options, agent))
    return s;
  if (!s->agent)
    free_agent(agent);
  int unopened = s->agent && !s->opened, status = stop_agent(s);
  if (unopened && status == TL_WIRE_AGENT_IN_USE)
    fail(s, TL_SESSION_BROKEN,
         "another session is open in this process, or could not finish. Close "
         "it first, or start a new process");
  else if (unopened && status == TL_WIRE_AGENT_UNUSABLE)
    fail(s, TL_SESSION_BROKEN,
         "an earlier session could not release its DSP memory. Start a new "
         "process");
  else if (unopened && status > 0)
    fail(s, TL_SESSION_BROKEN,
         "could not open the DSP processes (see the agent's messages on "
         "stderr). Check that %s holds the exported library and that no other "
         "program holds the DSP",
         s->directory);
  snprintf(error, error_size, "%s", s->error);
  free_session(s);
  return NULL;
}

int tl_session_close(tl_session *s, char *error, size_t error_size) {
  if (!s)
    return TL_SESSION_OK;
  if (atomic_exchange(&s->busy, 1))
    return TL_SESSION_BUSY;
  uint8_t refused = 0;
  if (!s->broken) {
    int streamed = 0;
    for (int i = 0; i < TL_WIRE_MAX_BUFFERS; ++i)
      streamed |= s->buffers[i].live && s->buffers[i].streamed;
    uint8_t op = streamed ? TL_WIRE_OP_CLOSE_STREAM : TL_WIRE_OP_SHUTDOWN;
    if (!send_all(s, &op, 1) && streamed)
      receive_within(s, &refused, 1, CLOSE_TIMEOUT_MS);
  }
  int status = stop_agent(s);
  const char *problem =
      status < 0 ? "the DSP did not finish within ten seconds. What the "
                   "session holds is released when this process exits"
      : status || refused
          ? "the agent could not release everything it held (see its messages "
            "on stderr). Start a new process to open another session"
          : NULL;
  if (problem && error)
    snprintf(error, error_size, "%s", problem);
  free_session(s);
  return problem ? TL_SESSION_BROKEN : TL_SESSION_OK;
}

const char *tl_session_error(const tl_session *s) {
  return s ? s->error : "no session";
}

// ---- calls -----------------------------------------------------------------

static int begin(tl_session *s) {
  if (!s)
    return TL_SESSION_INVALID;
  if (atomic_exchange(&s->busy, 1))
    return TL_SESSION_BUSY;
  if (!s->broken)
    return TL_SESSION_OK;
  atomic_store(&s->busy, 0);
  return TL_SESSION_BROKEN;
}

static int end(tl_session *s, int status) {
  atomic_store(&s->busy, 0);
  return status;
}

void tl_session_cancel(tl_session *s) {
  if (!s)
    return;
  int saved = errno;
  unsigned long long call = atomic_load(&s->active);
  unsigned long long seen = atomic_load(&s->requested);
  // Never go back: a caller that was held up here may name an earlier call.
  while (seen < call &&
         !atomic_compare_exchange_weak(&s->requested, &seen, call)) {
  }
  if (call) {
    // A full pipe wakes the reader as well.
    ssize_t written = write(s->wake[1], "", 1);
    (void)written;
  }
  errno = saved;
}

// Patch the parameters into the program's request.
static int set_params(tl_session *s, struct program *program,
                      const tl_param *params, int count) {
  if (count < 0 || (count && !params))
    return fail(s, TL_SESSION_INVALID, "program %s got no parameter array",
                program->name);
  for (int i = 0; i < count; ++i) {
    size_t known = 0;
    while (known < program->param_count &&
           (!params[i].name ||
            strcmp(program->params[known].name, params[i].name)))
      ++known;
    if (known == program->param_count)
      return fail(s, TL_SESSION_INVALID, "program %s has no parameter '%s'",
                  program->name, params[i].name ? params[i].name : "(null)");
  }
  for (size_t p = 0; p < program->param_count; ++p) {
    const struct param *param = &program->params[p];
    const tl_param *given = NULL;
    for (int i = 0; i < count; ++i) {
      if (strcmp(params[i].name, param->name))
        continue;
      if (given)
        return fail(s, TL_SESSION_INVALID,
                    "program %s got parameter '%s' twice", program->name,
                    param->name);
      given = &params[i];
    }
    if (!given)
      return fail(s, TL_SESSION_INVALID, "program %s needs parameter '%s'",
                  program->name, param->name);
    uint32_t word;
    if (param->type == FLOAT32) {
      double value =
          given->type == TL_PARAM_FLOAT ? given->real : (double)given->integer;
      float narrow = (float)value;
      if (isfinite(value) && !isfinite(narrow))
        return fail(s, TL_SESSION_INVALID,
                    "parameter '%s' of program %s does not fit in a float32",
                    param->name, program->name);
      memcpy(&word, &narrow, sizeof(word));
    } else {
      if (given->type != TL_PARAM_INTEGER)
        return fail(s, TL_SESSION_INVALID,
                    "parameter '%s' of program %s must be an integer",
                    param->name, program->name);
      if (given->integer < param->min || given->integer > param->max)
        return fail(s, TL_SESSION_INVALID,
                    "parameter '%s' of program %s must be from %lld to %lld, "
                    "not %lld",
                    param->name, program->name, (long long)param->min,
                    (long long)param->max, (long long)given->integer);
      word = (uint32_t)given->integer;
      if (program->steps_param == (int)p)
        program->steps = given->integer;
    }
    for (size_t i = 0; i < program->patch_count; ++i)
      if (program->patches[i].param == p)
        memcpy(program->request + program->patches[i].offset, &word,
               sizeof(word));
  }
  return TL_SESSION_OK;
}

static int run_program(tl_session *s, const char *name, const tl_param *params,
                       int count, tl_event_fn on_event, void *user,
                       tl_program_result *result) {
  struct program *program = s->programs;
  while (program != s->programs + s->program_count &&
         (!name || strcmp(program->name, name)))
    ++program;
  if (program == s->programs + s->program_count)
    return fail(s, TL_SESSION_INVALID, "the package has no program '%s'",
                name ? name : "(null)");
  int status = set_params(s, program, params, count);
  if (status)
    return status;
  if (program->reply == REPLY_DYNAMIC) {
    struct dynamic_call call = {++s->calls, 0};
    atomic_store(&s->active, call.number);
    status = send_all(s, program->request, program->size);
    if (!status)
      status = receive_dynamic(s, program, (uint32_t)program->steps, &call,
                               on_event, user, result);
    atomic_store(&s->active, 0);
    return status;
  }
  if (send_all(s, program->request, program->size))
    return TL_SESSION_BROKEN;
  if (program->reply == REPLY_BATCH)
    return receive_batch(s, program->request, name, result);
  if (program->reply == REPLY_SEQUENCE)
    return receive_sequence(s, &program->sequence, "program", name, result);
  status = receive_status(s, program->retire, "program", name);
  if (!status && result && program->reply == REPLY_STATUS)
    result->steps = (uint32_t)program->steps;
  return status;
}

int tl_program_run(tl_session *s, const char *program, const tl_param *params,
                   int count, tl_event_fn on_event, void *user,
                   tl_program_result *result) {
  int status = begin(s);
  if (result)
    *result = (tl_program_result){0};
  return status ? status
                : end(s, run_program(s, program, params, count, on_event, user,
                                     result));
}

int tl_session_last_run_ns(tl_session *s, int64_t *ns) {
  const uint8_t op = TL_WIRE_OP_TIMING;
  int status = begin(s);
  if (status)
    return status;
  return end(s, send_all(s, &op, 1) || receive(s, ns, sizeof(*ns))
                    ? TL_SESSION_BROKEN
                    : TL_SESSION_OK);
}

static const struct view *find_view(const tl_session *s, const char *name) {
  for (size_t i = 0; name && i < s->view_count; ++i)
    if (!strcmp(s->views[i].name, name))
      return &s->views[i];
  return NULL;
}

int64_t tl_view_size(const tl_session *s, const char *name) {
  const struct view *view = s ? find_view(s, name) : NULL;
  return view ? (int64_t)view->size : -1;
}

static int send_access(tl_session *s, uint8_t op, const struct view *view,
                       size_t offset, size_t bytes) {
  uint8_t request[21];
  int32_t id = view->buffer;
  uint64_t range[2] = {view->offset + offset, bytes};
  request[0] = op;
  memcpy(request + 1, &id, sizeof(id));
  memcpy(request + 5, range, sizeof(range));
  return send_all(s, request, sizeof(request));
}

// The agent still owns cache synchronization. For resident views only the
// address crosses the socket. The session stays busy through the local copy.
static int borrow(tl_session *s, const struct view *view, size_t offset,
                  size_t bytes, int writing, void **address) {
  uint8_t op = writing ? TL_WIRE_OP_FILL : TL_WIRE_OP_INSPECT;
  int status = send_access(s, op, view, offset, bytes);
  if (!status)
    status = receive_status(
        s, NULL, writing ? "a write to view" : "a read of view", view->name);
  return status ? status : receive(s, address, sizeof(*address));
}

int tl_view_fill(tl_session *s, const char *name, size_t bytes,
                 tl_fill_fn write, void *user) {
  int status = begin(s);
  if (status)
    return status;
  const struct view *view = find_view(s, name);
  if (!view || !write || !bytes || bytes != view->size ||
      s->buffers[view->buffer].streamed)
    return end(
        s, fail(s, TL_SESSION_INVALID,
                "fill needs a writer and a whole resident view of %zu bytes",
                bytes));
  void *dest;
  status = borrow(s, view, 0, bytes, 1, &dest);
  if (!status)
    write(dest, bytes, user);
  return end(s, status);
}

static int transfer(tl_session *s, const char *name, size_t offset,
                    size_t bytes, const void *src, void *dst) {
  const struct view *view = find_view(s, name);
  if (!view)
    return fail(s, TL_SESSION_INVALID, "the package has no view '%s'",
                name ? name : "(null)");
  if (offset > view->size || bytes > view->size - offset ||
      (bytes && !src && !dst))
    return fail(s, TL_SESSION_INVALID,
                "%zu bytes at %zu are not in view '%s' of %llu bytes", bytes,
                offset, name, (unsigned long long)view->size);
  if (!bytes)
    return TL_SESSION_OK;
  if (!s->buffers[view->buffer].streamed) {
    void *address;
    int status = borrow(s, view, offset, bytes, src != NULL, &address);
    if (status)
      return status;
    if (src)
      memcpy(address, src, bytes);
    else
      memcpy(dst, address, bytes);
    return TL_SESSION_OK;
  }
  int status = send_access(s, src ? TL_WIRE_OP_WRITE : TL_WIRE_OP_READ, view,
                           offset, bytes);
  if (!status && src)
    status = send_all(s, src, bytes);
  if (!status)
    status = receive_status(s, NULL, src ? "a write to view" : "a read of view",
                            name);
  if (!status && dst)
    status = receive(s, dst, bytes);
  return status;
}

int tl_view_write(tl_session *s, const char *view, size_t offset,
                  const void *data, size_t bytes) {
  int status = begin(s);
  return status ? status : end(s, transfer(s, view, offset, bytes, data, NULL));
}

int tl_view_read(tl_session *s, const char *view, size_t offset, void *data,
                 size_t bytes) {
  int status = begin(s);
  return status ? status : end(s, transfer(s, view, offset, bytes, NULL, data));
}

const tl_json *tl_session_user(const tl_session *s) {
  return s ? tl_json_get(tl_json_root(s->manifest), "user") : NULL;
}

const char *tl_session_file(const tl_session *s, const char *name) {
  for (size_t i = 0; s && name && i < s->file_count; ++i)
    if (!strcmp(s->files[i].name, name))
      return s->files[i].path;
  return NULL;
}

const char *tl_session_directory(const tl_session *s) {
  return s ? s->directory : NULL;
}
