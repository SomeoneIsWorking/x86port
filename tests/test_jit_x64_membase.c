/*
 * test_jit_x64_membase -- memory forms against the interpreter, through a
 * mapping whose host base is a 64-bit address.
 *
 * A 64-bit process's guest reservation lies far above 2 GB, so its base is no
 * lea displacement: the block holds it in MEMBASE_REG and forms each access's
 * host address from it (jit_x64_internal.h, THE MAPPING BASE REGISTER).
 * test_jit_x64's mapping is high too, but it is one page with a bounds check
 * on every access, and its addresses never leave that page. Here the guest
 * owns the whole 4 GB, as a product's does, so the block drops the bounds
 * checks and every effective address is the guest's own 32-bit sum: a base
 * near the top plus a displacement or a scaled index wraps to the bottom, and
 * the host address must wrap with it, not land 4 GB past the base.
 *
 * Every program mixes the addressing forms (disp8, disp32, SIB with each
 * scale, an index without a base, an index that wraps by itself) with the
 * instruction classes that form addresses on their own paths: loads, stores,
 * read-modify-writes, PUSH and POP of memory, extensions, SSE and x87 memory
 * operands, and an unsigned divide, whose helper call and fault register end
 * the base register's life. Both engines run from the same state and the
 * registers, flags, XMM registers and both touched regions are compared.
 */
#include "alu.h"
#include "cpu.h"
#include "exec.h"
#include "jit_x64.h"
#include "jit_x64_harness.h"

#include <stdio.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

static int g_checks;
static int g_failed;

#define CHECK(cond)                                                                                                    \
  do {                                                                                                                 \
    g_checks++;                                                                                                        \
    if (!(cond)) {                                                                                                     \
      g_failed++;                                                                                                      \
      printf("    FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                                       \
    }                                                                                                                  \
  } while (0)

#if !defined(_WIN32)

/* The guest regions backed by memory: the bottom LOW_BYTES and the top page.
   The rest of the 4 GB, and the guard above it, stays inaccessible. */
#define LOW_BYTES 0x10000u
#define TOP_PAGE 0xFFFFF000u
#define CODE_AT 0xE000u
#define STACK_AT 0xD000u
#define GUARD 0x10000u

/* Fixed address registers. Programs write only EAX, ECX, EDX and ESP. */
#define EBX_AT 0xFFFFFFF0u /* + 0x10..0x6F wraps to the bottom */
#define EBP_AT 0x00008000u
#define ESI_AT 0xFFFFFF00u
#define EDI_AT 3u

static uint8_t *g_space;
static uint8_t g_low_before[LOW_BYTES];
static uint8_t g_top_before[4096];
static uint8_t g_low_interp[LOW_BYTES];
static uint8_t g_top_interp[4096];
static unsigned long g_wrapped;
static unsigned long g_forms;

static uint64_t next(uint64_t *s) {
  *s = *s * 6364136223846793005ull + 1442695040888963407ull;
  return *s >> 16;
}

static void put_u32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)v;
  p[1] = (uint8_t)(v >> 8);
  p[2] = (uint8_t)(v >> 16);
  p[3] = (uint8_t)(v >> 24);
}

/*
 * A memory operand for ModRM `reg`, every address inside the backed regions
 * with 16 bytes to spare. Returns its length and counts a sum that crossed
 * 4 GB.
 */
static uint32_t put_mem(uint8_t *p, unsigned reg, uint64_t r) {
  const unsigned scale = (unsigned)(r >> 8) & 3u;
  uint32_t n = 0;
  uint32_t ea = 0;
  switch (r % 10u) {
  case 0: /* [EBX + disp8], wrapping to the bottom */
    p[n++] = (uint8_t)(0x40u | (reg << 3) | 3u);
    p[n] = (uint8_t)(0x10u + (r >> 12) % 0x60u);
    ea = EBX_AT + p[n++];
    break;
  case 1: /* [EBX - disp8], inside the top page */
    p[n++] = (uint8_t)(0x40u | (reg << 3) | 3u);
    p[n] = (uint8_t)(0x100u - 0x20u - (r >> 12) % 0x50u);
    ea = EBX_AT + (uint32_t)(int32_t)(int8_t)p[n++];
    break;
  case 2: /* [ESI + disp8], signed */
    p[n++] = (uint8_t)(0x40u | (reg << 3) | 6u);
    p[n] = (uint8_t)(r >> 12);
    ea = ESI_AT + (uint32_t)(int32_t)(int8_t)p[n++];
    break;
  case 3: /* [EBX + disp32], wrapping */
    p[n++] = (uint8_t)(0x80u | (reg << 3) | 3u);
    put_u32(p + n, 0x10u + (uint32_t)((r >> 12) % 0x9000u));
    ea = EBX_AT + 0x10u + (uint32_t)((r >> 12) % 0x9000u);
    n += 4u;
    break;
  case 4: /* [EBX + EDI*scale + disp8], wrapping or in the top page */
    p[n++] = (uint8_t)(0x44u | (reg << 3));
    p[n++] = (uint8_t)((scale << 6) | (7u << 3) | 3u);
    p[n] = (uint8_t)(((r >> 12) & 1u) ? 0x10u + (r >> 13) % 0x40u : 0x100u - 0x30u - (r >> 13) % 0x40u);
    ea = EBX_AT + (EDI_AT << scale) + (uint32_t)(int32_t)(int8_t)p[n++];
    break;
  case 5: /* [EBP + EBX*scale + disp8]: the index alone crosses 4 GB */
    p[n++] = (uint8_t)(0x44u | (reg << 3));
    p[n++] = (uint8_t)((scale << 6) | (3u << 3) | 5u);
    p[n] = (uint8_t)(r >> 12);
    ea = EBP_AT + (EBX_AT << scale) + (uint32_t)(int32_t)(int8_t)p[n++];
    break;
  case 6: /* [EDI*scale + disp32], no base, wrapping */
    p[n++] = (uint8_t)(0x04u | (reg << 3));
    p[n++] = (uint8_t)((scale << 6) | (7u << 3) | 5u);
    put_u32(p + n, 0xFFFFFFC0u + (uint32_t)((r >> 12) % 0x20u) * 0x100u);
    ea = (EDI_AT << scale) + 0xFFFFFFC0u + (uint32_t)((r >> 12) % 0x20u) * 0x100u;
    n += 4u;
    break;
  case 7: /* [disp32], absolute, in either region */
    p[n++] = (uint8_t)(0x05u | (reg << 3));
    ea = ((r >> 12) & 1u) ? TOP_PAGE + (uint32_t)((r >> 13) % 0xF00u) : 0x9000u + (uint32_t)((r >> 13) % 0x3000u);
    put_u32(p + n, ea);
    n += 4u;
    return n;
  case 9: { /* [EDI], [ESI] or [EBP+0]: the address is the register alone */
    static const unsigned kBase[3] = {7u, 6u, 5u};
    static const uint32_t kAt[3] = {EDI_AT, ESI_AT, EBP_AT};
    const unsigned k = (unsigned)(r >> 12) % 3u;
    p[n++] = (uint8_t)((kBase[k] == 5u ? 0x40u : 0x00u) | (reg << 3) | kBase[k]);
    if (kBase[k] == 5u) {
      p[n++] = 0u;
    }
    ea = kAt[k];
    break;
  }
  default: /* [EBP + ESI*1 + disp32]: base and index sum past 4 GB */
    p[n++] = (uint8_t)(0x84u | (reg << 3));
    p[n++] = (uint8_t)((6u << 3) | 5u);
    put_u32(p + n, 0x200u + (uint32_t)((r >> 12) % 0x800u));
    ea = EBP_AT + ESI_AT + 0x200u + (uint32_t)((r >> 12) % 0x800u);
    n += 4u;
    break;
  }
  if (ea < LOW_BYTES) {
    g_wrapped++;
  }
  return n;
}

/* One guest instruction (or a short fixed group) with a memory operand; its
   register operand is EAX, ECX or EDX. Returns the instruction count. */
static unsigned put_form(uint8_t *p, uint32_t *len, uint64_t r, uint64_t m) {
  static const uint8_t kAlu[] = {0x01u,
                                 0x03u,
                                 0x09u,
                                 0x0Bu,
                                 0x11u,
                                 0x13u,
                                 0x19u,
                                 0x1Bu,
                                 0x21u,
                                 0x23u,
                                 0x29u,
                                 0x2Bu,
                                 0x31u,
                                 0x33u,
                                 0x39u,
                                 0x3Bu,
                                 0x85u};
  static const uint8_t kExt[] = {0xB6u, 0xB7u, 0xBEu, 0xBFu, 0xAFu};
  static const uint8_t kSse[][3] = {{0x66u, 0x0Fu, 0x6Fu},
                                    {0x66u, 0x0Fu, 0x7Fu},
                                    {0x66u, 0x0Fu, 0xFDu},
                                    {0xF3u, 0x0Fu, 0x7Eu},
                                    {0x66u, 0x0Fu, 0xD6u},
                                    {0x66u, 0x0Fu, 0x6Eu},
                                    {0x66u, 0x0Fu, 0x7Eu},
                                    {0x66u, 0x0Fu, 0xEFu}};
  const unsigned reg = (unsigned)(r >> 20) % 3u;
  uint32_t n = *len;
  unsigned insns = 1u;
  switch ((r >> 24) % 16u) {
  case 0:
    p[n++] = 0x8Bu; /* MOV r32, m32 */
    break;
  case 1:
    p[n++] = 0x89u; /* MOV m32, r32 */
    break;
  case 2:
  case 3:
    p[n++] = kAlu[(r >> 28) % sizeof kAlu];
    break;
  case 4:
    p[n++] = 0x0Fu;
    p[n++] = kExt[(r >> 28) % sizeof kExt];
    break;
  case 5:
    p[n++] = 0x88u; /* MOV m8, r8 */
    break;
  case 6:
    p[n++] = 0xFFu; /* INC or DEC m32 */
    n += put_mem(p + n, (unsigned)(r >> 28) & 1u, m);
    *len = n;
    return 1u;
  case 7:
    p[n++] = (r >> 28) & 1u ? 0xFFu : 0x8Fu; /* PUSH m32 or POP m32 */
    n += put_mem(p + n, (r >> 28) & 1u ? 6u : 0u, m);
    *len = n;
    return 1u;
  case 8:
    p[n++] = 0x8Du; /* LEA */
    break;
  case 9:
  case 10: {
    const uint8_t *s = kSse[(r >> 28) % (sizeof kSse / sizeof kSse[0])];
    p[n++] = s[0];
    p[n++] = s[1];
    p[n++] = s[2];
    break;
  }
  case 11: { /* FLD m32 ; FSTP m32, balanced */
    p[n++] = 0xD9u;
    n += put_mem(p + n, 0u, m);
    p[n++] = 0xD9u;
    n += put_mem(p + n, 3u, m >> 7);
    *len = n;
    return 2u;
  }
  case 12: /* MOV m32, imm32: an immediate after the displacement */
    p[n++] = 0xC7u;
    n += put_mem(p + n, 0u, m);
    put_u32(p + n, (uint32_t)(r >> 32));
    *len = n + 4u;
    return 1u;
  case 13: /* ADD/OR/ADC/SBB/AND/SUB/XOR/CMP m32, imm8 */
    p[n++] = 0x83u;
    n += put_mem(p + n, (unsigned)(r >> 28) & 7u, m);
    p[n++] = (uint8_t)(r >> 32);
    *len = n;
    return 1u;
  case 14: { /* XOR EDX,EDX ; OR m32,1 ; DIV m32: the divide helper */
    p[n++] = 0x31u;
    p[n++] = 0xD2u;
    p[n++] = 0x83u;
    const uint32_t at = n;
    n += put_mem(p + n, 1u, m);
    const uint32_t end = n;
    p[n++] = 0x01u;
    p[n++] = 0xF7u;
    p[n++] = (uint8_t)((p[at] & 0xC7u) | (6u << 3));
    for (uint32_t k = at + 1u; k < end; k++) {
      p[n++] = p[k];
    }
    *len = n;
    return 3u;
  }
  default:
    p[n++] = 0x87u; /* XCHG m32, r32 */
    break;
  }
  n += put_mem(p + n, reg, m);
  *len = n;
  return insns;
}

static void seed(X86pCpu *cpu, uint64_t *s) {
  x86p_cpu_reset(cpu);
  cpu->reg[kX86pEax] = (uint32_t)next(s);
  cpu->reg[kX86pEcx] = (uint32_t)next(s);
  cpu->reg[kX86pEdx] = (uint32_t)next(s);
  cpu->reg[kX86pEbx] = EBX_AT;
  cpu->reg[kX86pEsp] = STACK_AT;
  cpu->reg[kX86pEbp] = EBP_AT;
  cpu->reg[kX86pEsi] = ESI_AT;
  cpu->reg[kX86pEdi] = EDI_AT;
  uint8_t lanes[sizeof cpu->xmm];
  for (size_t i = 0; i < sizeof lanes; i++) {
    lanes[i] = (uint8_t)next(s);
  }
  memcpy(cpu->xmm, lanes, sizeof lanes);
  cpu->eip = CODE_AT;
}

static int same(const X86pCpu *a, const X86pCpu *b) {
  int ok = memcmp(a->reg, b->reg, sizeof a->reg) == 0 && a->eip == b->eip && memcmp(a->xmm, b->xmm, sizeof a->xmm) == 0;
  ok = ok && x86p_flag_cf(&a->flags) == x86p_flag_cf(&b->flags) && x86p_flag_pf(&a->flags) == x86p_flag_pf(&b->flags) &&
       x86p_flag_af(&a->flags) == x86p_flag_af(&b->flags) && x86p_flag_zf(&a->flags) == x86p_flag_zf(&b->flags) &&
       x86p_flag_sf(&a->flags) == x86p_flag_sf(&b->flags) && x86p_flag_of(&a->flags) == x86p_flag_of(&b->flags);
  if (!ok) {
    for (int i = 0; i < kX86pRegCount; i++) {
      if (a->reg[i] != b->reg[i]) {
        printf("    reg %d interp=%08X jit=%08X\n", i, a->reg[i], b->reg[i]);
      }
    }
    if (a->eip != b->eip) {
      printf("    eip interp=%08X jit=%08X\n", a->eip, b->eip);
    }
  }
  return ok;
}

static void fill(uint64_t *s) {
  for (uint32_t i = 0; i < LOW_BYTES; i++) {
    g_space[i] = (uint8_t)next(s);
  }
  for (uint32_t i = 0; i < 4096u; i++) {
    g_space[TOP_PAGE + i] = (uint8_t)next(s);
  }
}

static X86pMem whole_space(void) {
  X86pMem mem = {0};
  mem.host = g_space;
  mem.lo = 0u;
  mem.size = UINT32_MAX;
  mem.guard_above = 16u;
  return mem;
}

static void test_memory_forms_match_the_interpreter(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  uint64_t s = 0x3E3BA5Eull;
  const X86pMem mem = whole_space();
  for (unsigned round = 0; round < 3000u; round++) {
    X86pCpu ci;
    X86pCpu cj;
    X86pJitBlock blk;
    char reason[192] = {0};
    fill(&s);
    uint32_t len = CODE_AT;
    unsigned insns = 0;
    const unsigned forms = 2u + round % 24u;
    for (unsigned i = 0; i < forms; i++) {
      const uint64_t r = next(&s);
      insns += put_form(g_space, &len, r ^ (r << 31), next(&s));
    }
    g_forms += forms;
    /* PFRCP MM0, MM0 stops the block. */
    memcpy(g_space + len, "\x0F\x0F\xC0\x96", 4u);
    seed(&ci, &s);
    cj = ci;
    g_checks++;
    if (jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) != kX86pJitOk ||
        blk.insns != insns) {
      g_failed++;
      printf("    FAIL round %u: %u of %u translated (%s, stopper %s)\n",
             round,
             blk.insns,
             insns,
             reason,
             blk.stopper ? blk.stopper : "none");
      continue;
    }
    memcpy(g_low_before, g_space, LOW_BYTES);
    memcpy(g_top_before, g_space + TOP_PAGE, 4096u);
    X86pStepStatus st = kX86pStepOk;
    for (unsigned i = 0; i < insns && st == kX86pStepOk; i++) {
      st = x86p_step(&ci, &mem, NULL);
    }
    memcpy(g_low_interp, g_space, LOW_BYTES);
    memcpy(g_top_interp, g_space + TOP_PAGE, 4096u);
    memcpy(g_space, g_low_before, LOW_BYTES);
    memcpy(g_space + TOP_PAGE, g_top_before, 4096u);
    const X86pJitExit got = x86p_jit_enter(&blk, &cj);
    g_checks++;
    if (st != kX86pStepOk || got != kX86pJitExitUnsupported || !same(&ci, &cj) ||
        memcmp(g_low_interp, g_space, LOW_BYTES) != 0 || memcmp(g_top_interp, g_space + TOP_PAGE, 4096u) != 0) {
      g_failed++;
      printf("    FAIL round %u: %u instructions, interp %d, jit exit %d\n", round, insns, (int)st, (int)got);
    }
  }
  jit_x64_harness_code_free(code, 65536);
}

/* A run of accesses with nothing between them that calls or joins loads the
   base once, and forms no host pointer. */
#if defined(__x86_64__) || defined(_M_X64) /* it reads x64 code */
static void test_one_base_load_per_straight_run(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  const X86pMem mem = whole_space();
  uint8_t *p = g_space + CODE_AT;
  for (unsigned i = 0; i < 8u; i++) { /* MOV EAX,[EBX+0x10+i*4] ; MOV [EBP+i*4],EAX */
    *p++ = 0x8Bu;
    *p++ = 0x43u;
    *p++ = (uint8_t)(0x10u + i * 4u);
    *p++ = 0x89u;
    *p++ = 0x45u;
    *p++ = (uint8_t)(i * 4u);
  }
  memcpy(p, "\x0F\x0F\xC0\x96", 4u);
  X86pJitBlock blk;
  char reason[192] = {0};
  CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
  CHECK(blk.insns == 16u);
  /* movabs r10, imm64 is 49 BA imm64. */
  uint8_t want[10] = {0x49u, 0xBAu};
  const uint64_t host = (uint64_t)(uintptr_t)g_space;
  memcpy(want + 2, &host, sizeof host);
  unsigned loads = 0;
  const uint8_t *bytes = (const uint8_t *)blk.entry;
  for (size_t i = 0; i + sizeof want <= blk.host_bytes; i++) {
    loads += memcmp(bytes + i, want, sizeof want) == 0;
  }
  CHECK(loads == 1u);
  /* And the accesses address [r10 + offset] themselves: no lea r11, [r10 +
     index] (4D 8D 1C) forms a host pointer first. */
  unsigned pointers = 0;
  for (size_t i = 0; i + 3u <= blk.host_bytes; i++) {
    pointers += bytes[i] == 0x4Du && bytes[i + 1u] == 0x8Du && bytes[i + 2u] == 0x1Cu;
  }
  CHECK(pointers == 0u);
  jit_x64_harness_code_free(code, 65536);
}
#endif

/* Back the bottom and the top page of a 4 GB reservation, and run the
   differential through it; the base load count only where the base is high. */
static int run_space(uint8_t *space) {
  g_space = space;
  if (mprotect(g_space, LOW_BYTES, PROT_READ | PROT_WRITE) != 0 ||
      mprotect(g_space + TOP_PAGE, 4096u, PROT_READ | PROT_WRITE) != 0) {
    printf("FATAL: mprotect\n");
    return 0;
  }
  printf("test_memory_forms_match_the_interpreter (host base %p)\n", (void *)g_space);
  test_memory_forms_match_the_interpreter();
#if defined(__x86_64__) || defined(_M_X64)
  if ((uintptr_t)g_space > (uintptr_t)INT32_MAX) {
    printf("test_one_base_load_per_straight_run\n");
    test_one_base_load_per_straight_run();
  }
#endif
  return 1;
}

int main(void) {
  const size_t span = (size_t)UINT32_MAX + 1u + GUARD;
  void *high = mmap(NULL, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (high == MAP_FAILED) {
    printf("SKIP: no 4 GB reservation on this host\n");
    return 77;
  }
  if ((uintptr_t)high <= (uintptr_t)INT32_MAX) {
    printf("SKIP: the reservation landed below 2 GB, where the base is a displacement\n");
    return 77;
  }
  if (!run_space(high)) {
    return 1;
  }
  munmap(high, span);
  /* A base below 2 GB is the operand's displacement instead: a hint, which a
     host may decline. */
  void *low = MAP_FAILED;
  for (uintptr_t want = 0x10000000u; want < 0x80000000u && (low == MAP_FAILED || (uintptr_t)low > INT32_MAX);
       want += 0x10000000u) {
    if (low != MAP_FAILED) {
      munmap(low, span);
    }
    /* An address hint is an integer by nature. */
    void *const hint = (void *)want; /* NOLINT(performance-no-int-to-ptr) */
    low = mmap(hint, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  }
  if (low != MAP_FAILED && (uintptr_t)low <= (uintptr_t)INT32_MAX) {
    if (!run_space(low)) {
      return 1;
    }
  } else {
    printf("    SKIP low base: no reservation below 2 GB on this host\n");
  }
  if (low != MAP_FAILED) {
    munmap(low, span);
  }
  printf("%lu form(s), %lu address(es) wrapped past 4 GB to the bottom\n", g_forms, g_wrapped);
  CHECK(g_wrapped > g_forms / 8u);
  printf("%d check(s), %d failure(s)\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}

#else

int main(void) {
  printf("SKIP: needs a 4 GB reservation through mmap\n");
  return 77;
}

#endif
