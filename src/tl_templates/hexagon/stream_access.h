#pragma once
// A Session stage may bound its cached accesses to a streamed allocation.
// One worker declares all ranges, once per whole allocation. DMA reads
// outside these ranges are fine. No cached reads or writes outside them.
#include <stdint.h>
#include <tl_templates/hexagon/session_state.h>

struct tl_stream_access {
  const void *base;
  uint32_t offset, bytes, stride;
};

// One pipeline owns the PD. Install this scratch only across dispatch and
// consume it after workers and the speculative mapper have joined.
struct tl_stream_access_list {
  tl_stream_access *items;
  unsigned count, capacity;

  const tl_stream_access *find(const void *base) const {
    const tl_stream_access *match = nullptr;
    for (unsigned i = 0; i < count; ++i) {
      if (items[i].base != base)
        continue;
      if (match)
        return nullptr;
      match = &items[i];
    }
    return match;
  }
};
TL_HEXAGON_SESSION_STATE tl_stream_access_list tl_stream_accesses;

// Cover [offset, offset + bytes) in every stride of this allocation.
// With no declaration, or on ambiguity, the Session maintains the whole fd.
static inline void tl_stream_cache_range(const void *base, uint32_t offset,
                                         uint32_t bytes, uint32_t stride) {
  auto &list = tl_stream_accesses;
  if (!list.items)
    return;
  if (list.count == list.capacity) {
    list = {};
    return;
  }
  list.items[list.count++] = {base, offset, bytes, stride};
}
