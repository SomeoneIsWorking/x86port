/* jit_chain.c -- see jit_chain.h. */
#include "jit_chain.h"

#include <stdlib.h>
#include <string.h>

/*
 * The run header and the slots are one allocation, header first, so emitted
 * code holds ONE address and reaches both by displacement.
 */
struct X86pJitChain {
  X86pJitChainRun run;
  const struct JcBlockFront *front;
  size_t capacity;
  size_t claimed;
  /* The refused addresses, open-addressed: `refused_size` is a power of two or
     0, and guest 0, which no run stops at, marks a free entry. */
  uint32_t *refused;
  size_t refused_size;
  size_t refused_count;
  X86pJitChainSlot slots[];
};

/* Emitted displacements are 32-bit. */
#define MAX_SLOTS ((size_t)(INT32_MAX / (int32_t)sizeof(X86pJitChainSlot)) - 64u)

static void unlink_slot(X86pJitChainSlot *slot) {
  slot->guest = X86P_JIT_CHAIN_UNLINKED;
  slot->host = slot->miss;
}

static void unlink_slots(X86pJitChain *chain, size_t count) {
  size_t i;
  for (i = 0; i < count; i++) {
    unlink_slot(&chain->slots[i]);
  }
  chain->run.pending = 0u;
}

X86pJitChain *x86p_jit_chain_create(size_t slots) {
  X86pJitChain *chain;
  if (slots == 0u || slots > MAX_SLOTS) {
    return NULL;
  }
  chain = (X86pJitChain *)calloc(1u, sizeof *chain + slots * sizeof(X86pJitChainSlot));
  if (!chain) {
    return NULL;
  }
  /* Slots are initialised as they are claimed, so the pages of a large pool
     stay untouched until the working set reaches them. */
  chain->capacity = slots;
  return chain;
}

void x86p_jit_chain_destroy(X86pJitChain *chain) {
  if (chain) {
    free(chain->refused);
  }
  free(chain);
}

X86pJitChainRun *x86p_jit_chain_run(X86pJitChain *chain) {
  return &chain->run;
}

int64_t x86p_jit_chain_claim(X86pJitChain *chain) {
  if (chain->claimed >= chain->capacity) {
    return -1;
  }
  chain->slots[chain->claimed].miss = NULL;
  unlink_slot(&chain->slots[chain->claimed]);
  return (int64_t)chain->claimed++;
}

void x86p_jit_chain_set_front(X86pJitChain *chain, const struct JcBlockFront *front) {
  chain->front = front;
}

const struct JcBlockFront *x86p_jit_chain_front(const X86pJitChain *chain) {
  return chain->front;
}

size_t x86p_jit_chain_claimed(const X86pJitChain *chain) {
  return chain->claimed;
}

void x86p_jit_chain_rewind(X86pJitChain *chain, size_t claimed) {
  if (claimed < chain->claimed) {
    chain->claimed = claimed;
  }
}

size_t x86p_jit_chain_capacity(const X86pJitChain *chain) {
  return chain->capacity;
}

uintptr_t x86p_jit_chain_base(const X86pJitChain *chain) {
  return (uintptr_t)chain;
}

int32_t x86p_jit_chain_slot_disp(const X86pJitChain *chain, int64_t slot) {
  (void)chain;
  return (int32_t)(offsetof(X86pJitChain, slots) + (size_t)slot * sizeof(X86pJitChainSlot));
}

/* The entry of `guest` in a table of `size`, or the free one it would take. */
static uint32_t *refused_entry(uint32_t *table, size_t size, uint32_t guest) {
  size_t i = (guest * 2654435761u) & (size - 1u);
  while (table[i] != 0u && table[i] != guest) {
    i = (i + 1u) & (size - 1u);
  }
  return &table[i];
}

static int is_refused(const X86pJitChain *chain, uint32_t guest) {
  return chain->refused_size != 0u && *refused_entry(chain->refused, chain->refused_size, guest) == guest;
}

int x86p_jit_chain_refuse(X86pJitChain *chain, uint32_t guest) {
  size_t i;
  if (guest == 0u || is_refused(chain, guest)) {
    return 1; /* guest 0 is never linked: x86p_jit_chain_link */
  }
  if ((chain->refused_count + 1u) * 2u > chain->refused_size) {
    const size_t size = chain->refused_size ? chain->refused_size * 2u : 16u;
    uint32_t *table = (uint32_t *)calloc(size, sizeof *table);
    if (!table) {
      return 0;
    }
    for (i = 0; i < chain->refused_size; i++) {
      if (chain->refused[i] != 0u) {
        *refused_entry(table, size, chain->refused[i]) = chain->refused[i];
      }
    }
    free(chain->refused);
    chain->refused = table;
    chain->refused_size = size;
  }
  *refused_entry(chain->refused, chain->refused_size, guest) = guest;
  chain->refused_count++;
  for (i = 0; i < chain->claimed; i++) {
    if (chain->slots[i].guest == guest) {
      unlink_slot(&chain->slots[i]);
    }
  }
  return 1;
}

int x86p_jit_chain_link(X86pJitChain *chain, int64_t slot, uint32_t guest, void *host) {
  if (guest == 0u || is_refused(chain, guest)) {
    return 0;
  }
  chain->slots[slot].host = host;
  chain->slots[slot].guest = guest;
  return 1;
}

void x86p_jit_chain_set_miss(X86pJitChain *chain, int64_t slot, size_t offset) {
  /* An offset until x86p_jit_chain_place; nothing runs the block before it. */
  chain->slots[slot].miss = (void *)(uintptr_t)offset; /* NOLINT(performance-no-int-to-ptr) */
}

void x86p_jit_chain_describe(X86pJitChain *chain, int64_t slot, uint32_t target, uint32_t owner) {
  chain->slots[slot].target = target;
  chain->slots[slot].owner = owner;
}

void x86p_jit_chain_place(X86pJitChain *chain, size_t claimed, void *exec) {
  size_t i;
  for (i = claimed; i < chain->claimed; i++) {
    X86pJitChainSlot *slot = &chain->slots[i];
    if (slot->miss) {
      slot->miss = (uint8_t *)exec + (uintptr_t)slot->miss;
      unlink_slot(slot);
    }
  }
}

const X86pJitChainSlot *x86p_jit_chain_slot(const X86pJitChain *chain, int64_t slot) {
  return &chain->slots[slot];
}

void x86p_jit_chain_unlink_all(X86pJitChain *chain) {
  unlink_slots(chain, chain->claimed);
}

void x86p_jit_chain_reset(X86pJitChain *chain) {
  unlink_slots(chain, chain->claimed);
  chain->claimed = 0u;
}
