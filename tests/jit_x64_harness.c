/*
 * jit_x64_harness.c -- see jit_x64_harness.h.
 */
#include "jit_x64_harness.h"

#include "cpu_compare.h"

#include "code_memory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

/*
 * The guest mapping sits at the END of a page, with an unreadable page after
 * it.
 *
 * A static array would let an over-wide HOST read run past the guest mapping
 * into memory that happens to be readable, and the store that follows would
 * still write the right number of bytes -- so a one-byte guest load emitted as
 * a four-byte host load passes every comparison while reading three bytes it
 * has no right to. Measured: that mutation SURVIVED until this guard page
 * existed. Here the same code takes SIGSEGV at the mapping's last address.
 */

uint8_t *jit_x64_harness_guest_init(void) {
#if defined(_WIN32)
  SYSTEM_INFO info;
  size_t page;
  size_t span;
  DWORD old_protection;
  uint8_t *base;
  GetSystemInfo(&info);
  page = (size_t)info.dwPageSize;
  span = page * 2u;
  base = (uint8_t *)VirtualAlloc(NULL, span, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!base) {
    printf("FATAL: could not reserve %zu bytes for the guest mapping and its guard\n", span);
    exit(1);
  }
  if (!VirtualProtect(base + page, page, PAGE_NOACCESS, &old_protection)) {
    printf("FATAL: could not make the guard page unreadable; an over-wide read would go unnoticed\n");
    exit(1);
  }
#else
  long page = sysconf(_SC_PAGESIZE);
  size_t span;
  uint8_t *base;
  if (page <= 0) {
    printf("FATAL: cannot determine the page size, so no guard page can be placed\n");
    exit(1);
  }
  span = (size_t)page * 2u;
  base = (uint8_t *)mmap(NULL, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (base == MAP_FAILED) {
    printf("FATAL: could not map %zu bytes for the guest mapping and its guard\n", span);
    exit(1);
  }
  if (mprotect(base + page, (size_t)page, PROT_NONE) != 0) {
    printf("FATAL: could not make the guard page unreadable; an over-wide read would go unnoticed\n");
    exit(1);
  }
#endif
  if (GUEST_SIZE > (size_t)page) {
    printf("FATAL: the guest mapping is larger than a page and cannot end on one\n");
    exit(1);
  }
  return base + page - GUEST_SIZE;
}

/* Low addresses a process is unlikely to have taken; each is a hint only. */
static const uintptr_t kIdentityHints[] = {0x20000000u, 0x30000000u, 0x50000000u, 0x70000000u};

uint8_t *jit_x64_harness_identity_page(size_t *page_size) {
  for (size_t i = 0; i < sizeof kIdentityHints / sizeof kIdentityHints[0]; i++) {
#if defined(_WIN32)
    SYSTEM_INFO info;
    DWORD old_protection;
    GetSystemInfo(&info);
    const size_t page = (size_t)info.dwPageSize;
    uint8_t *base =
        (uint8_t *)VirtualAlloc((void *)kIdentityHints[i], page * 2u, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!base) {
      continue;
    }
    if ((uintptr_t)base != kIdentityHints[i] || !VirtualProtect(base + page, page, PAGE_NOACCESS, &old_protection)) {
      VirtualFree(base, 0, MEM_RELEASE);
      continue;
    }
#else
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    uint8_t *base = (uint8_t *)mmap(
        (void *)kIdentityHints[i], page * 2u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
      continue;
    }
    if ((uintptr_t)base != kIdentityHints[i] || mprotect(base + page, page, PROT_NONE) != 0) {
      munmap(base, page * 2u);
      continue;
    }
#endif
    *page_size = page;
    return base;
  }
  printf("    SKIP identity mapping: no page below 4 GiB could be placed on this host\n");
  return NULL;
}

X86pMem jit_x64_harness_mem(uint8_t *guest) {
  X86pMem m = {0};
  m.host = guest;
  m.lo = GUEST_BASE;
  m.size = GUEST_SIZE;
  return m;
}

/* ---- host code memory ---------------------------------------------------- */

static JcCodeRegion g_code_region;
static int g_code_published;

void *jit_x64_harness_code_alloc(size_t n) {
  char reason[192] = {0};
  memset(&g_code_region, 0, sizeof g_code_region);
  g_code_published = 0;
  if (jc_code_region_create(n, &g_code_region, reason, (unsigned)sizeof reason) != kJcCodeOk) {
    printf("    REFUSED: code memory: %s\n", reason);
    return NULL;
  }
  return g_code_region.write;
}

void jit_x64_harness_code_free(void *code, size_t n) {
  (void)code;
  (void)n;
  jc_code_region_destroy(&g_code_region);
  g_code_published = 0;
}

static int g_x87_double;

void jit_x64_harness_set_x87_double(int on) {
  g_x87_double = on;
}

static X86pJitStatus translate_bounded(const X86pMem *mem,
                                       uint32_t eip,
                                       void *code,
                                       size_t code_cap,
                                       const X86pJitTranslateEnv *env,
                                       X86pJitBlock *block,
                                       char *reason,
                                       unsigned reason_len) {
  X86pJitStatus status;
  if (code != g_code_region.write) {
    snprintf(reason, reason_len, "code pointer is not the active writable region");
    return kX86pJitOutOfSpace;
  }
  if (g_code_published && jc_code_begin_write(&g_code_region) != kJcCodeOk) {
    snprintf(reason, reason_len, "could not reopen code region for writing");
    return kX86pJitOutOfSpace;
  }
  g_code_published = 0;
  /* Every other block of a roomy buffer branches to a shared set at its end, as
     a storage's do; the rest stand alone. */
  X86pJitTranslateEnv with_shared = *env;
  X86pJitShared shared;
  static unsigned turns;
  const size_t set_at = g_code_region.size - X86P_JIT_SHARED_BYTES;
  if (code_cap >= 16384u && code_cap <= g_code_region.size && ++turns % 2u == 0u &&
      x86p_jit_emit_shared(mem, env->chain, g_code_region.write + set_at, X86P_JIT_SHARED_BYTES, &shared) != 0u) {
    with_shared.shared = &shared;
    code_cap = code_cap < set_at ? code_cap : set_at;
  }
  status = x86p_jit_translate_bounded(mem, eip, code, code_cap, &with_shared, block, reason, reason_len);
  if (status != kX86pJitOk) {
    return status;
  }
  if (jc_code_publish(&g_code_region, with_shared.shared ? g_code_region.size : block->host_bytes) != kJcCodeOk) {
    snprintf(reason, reason_len, "could not publish translated code");
    return kX86pJitOutOfSpace;
  }
  block->entry = g_code_region.exec;
  g_code_published = 1;
  return status;
}

X86pJitStatus jit_x64_harness_translate(const X86pMem *mem,
                                        uint32_t eip,
                                        void *code,
                                        size_t code_cap,
                                        X86pJitBlock *block,
                                        char *reason,
                                        unsigned reason_len) {
  return jit_x64_harness_translate_chained(mem, eip, code, code_cap, NULL, block, reason, reason_len);
}

X86pJitStatus jit_x64_harness_translate_chained(const X86pMem *mem,
                                                uint32_t eip,
                                                void *code,
                                                size_t code_cap,
                                                X86pJitChain *chain,
                                                X86pJitBlock *block,
                                                char *reason,
                                                unsigned reason_len) {
  X86pJitTranslateEnv env;
  memset(&env, 0, sizeof env);
  env.chain = chain;
  env.x87_double = g_x87_double;
  return translate_bounded(mem, eip, code, code_cap, &env, block, reason, reason_len);
}

static int at_end(uint32_t pc, void *user) {
  return pc == *(const uint32_t *)user;
}

X86pJitExit jit_x64_harness_finish(const X86pMem *mem,
                                   uint32_t start,
                                   const X86pJitBlock *first,
                                   const X86pCpu *oracle,
                                   int oracle_stopped,
                                   X86pCpu *cpu,
                                   void *code,
                                   size_t code_cap,
                                   X86pJitExit exit) {
  uint32_t end = start + first->guest_len;
  X86pJitTranslateEnv env;
  uint32_t left = first->insns;
  memset(&env, 0, sizeof env);
  env.x87_double = g_x87_double;
  env.boundary = at_end;
  env.boundary_user = &end;
  while (exit == kX86pJitExitBlockEnd && cpu->eip > start && cpu->eip < end && left-- &&
         (oracle_stopped || x86p_cpu_diff(oracle, cpu, NULL, NULL) != 0u)) {
    X86pJitBlock rest;
    char reason[192];
    if (translate_bounded(mem, cpu->eip, code, code_cap, &env, &rest, reason, sizeof reason) != kX86pJitOk) {
      printf("    the rest of the block at %08X does not translate: %s\n", cpu->eip, reason);
      return exit;
    }
    exit = x86p_jit_enter(&rest, cpu);
  }
  /* Left at the last instruction: past it is where the block refused one. */
  return exit == kX86pJitExitBlockEnd && first->stopper && cpu->eip == end ? kX86pJitExitUnsupported : exit;
}
