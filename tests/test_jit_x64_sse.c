/*
 * test_jit_x64_sse -- every SSE and SSE2 floating-point form the x64 back end
 * emits as the host instruction, against the interpreter.
 *
 * Each form runs with a register source, its own destination as source, and a
 * memory source, over lanes drawn from the values that separate one rule from
 * another: signed zeros, infinities, quiet and signalling NaNs of either sign,
 * denormals, the integers either side of what a conversion can hold, halfway
 * cases, and random bits. Compares run every predicate. A block must hold no
 * helper call, so a form that fell back to the SIMD helper is a failure here
 * though its result would be right. Random runs of the forms then share
 * registers through the XMM cache.
 */
#include "cpu.h"
#include "exec.h"
#include "jit_x64.h"
#include "jit_x64_harness.h"

#include <stdio.h>
#include <string.h>

static int g_checks;
static int g_failed;

#define CODE_AT GUEST_BASE
#define DATA_AT (GUEST_BASE + 0x800u)
#define CODE_CAP 65536u

typedef enum Dest { kDestXmm, kDestGpr, kDestStore } Dest;

typedef struct Form {
  const char *name;
  uint8_t prefix;
  uint8_t op;
  uint8_t imms; /* how many immediates to try; 0 for a form without one */
  Dest dest;
  int registers; /* has a register source */
  int memory;    /* has a memory operand */
} Form;

#define ARITH(suffix, prefix)                                                                                          \
  {"SQRT" suffix, prefix, 0x51u, 0u, kDestXmm, 1, 1}, {"ADD" suffix, prefix, 0x58u, 0u, kDestXmm, 1, 1},               \
      {"MUL" suffix, prefix, 0x59u, 0u, kDestXmm, 1, 1}, {"SUB" suffix, prefix, 0x5Cu, 0u, kDestXmm, 1, 1},            \
      {"MIN" suffix, prefix, 0x5Du, 0u, kDestXmm, 1, 1}, {"DIV" suffix, prefix, 0x5Eu, 0u, kDestXmm, 1, 1},            \
      {"MAX" suffix, prefix, 0x5Fu, 0u, kDestXmm, 1, 1}, {"CMP" suffix, prefix, 0xC2u, 8u, kDestXmm, 1, 1}

static const Form kForms[] = {
    ARITH("PS", 0u),
    ARITH("PD", 0x66u),
    ARITH("SS", 0xF3u),
    ARITH("SD", 0xF2u),
    {"RSQRTPS", 0u, 0x52u, 0u, kDestXmm, 1, 1},
    {"RSQRTSS", 0xF3u, 0x52u, 0u, kDestXmm, 1, 1},
    {"RCPPS", 0u, 0x53u, 0u, kDestXmm, 1, 1},
    {"RCPSS", 0xF3u, 0x53u, 0u, kDestXmm, 1, 1},
    {"UNPCKLPS", 0u, 0x14u, 0u, kDestXmm, 1, 1},
    {"UNPCKHPS", 0u, 0x15u, 0u, kDestXmm, 1, 1},
    {"SHUFPS", 0u, 0xC6u, 255u, kDestXmm, 1, 1},
    {"SHUFPD", 0x66u, 0xC6u, 4u, kDestXmm, 1, 1},
    {"CVTDQ2PS", 0u, 0x5Bu, 0u, kDestXmm, 1, 1},
    {"CVTPS2DQ", 0x66u, 0x5Bu, 0u, kDestXmm, 1, 1},
    {"CVTTPS2DQ", 0xF3u, 0x5Bu, 0u, kDestXmm, 1, 1},
    {"CVTPS2PD", 0u, 0x5Au, 0u, kDestXmm, 1, 1},
    {"CVTPD2PS", 0x66u, 0x5Au, 0u, kDestXmm, 1, 1},
    {"CVTSS2SD", 0xF3u, 0x5Au, 0u, kDestXmm, 1, 1},
    {"CVTSD2SS", 0xF2u, 0x5Au, 0u, kDestXmm, 1, 1},
    {"CVTDQ2PD", 0xF3u, 0xE6u, 0u, kDestXmm, 1, 1},
    {"CVTPD2DQ", 0xF2u, 0xE6u, 0u, kDestXmm, 1, 1},
    {"CVTTPD2DQ", 0x66u, 0xE6u, 0u, kDestXmm, 1, 1},
    {"MOVSD load", 0xF2u, 0x10u, 0u, kDestXmm, 0, 1},
    {"MOVSD store", 0xF2u, 0x11u, 0u, kDestStore, 0, 1},
    {"MOVMSKPS", 0u, 0x50u, 0u, kDestGpr, 1, 0},
    {"MOVMSKPD", 0x66u, 0x50u, 0u, kDestGpr, 1, 0},
    {"PMOVMSKB", 0x66u, 0xD7u, 0u, kDestGpr, 1, 0},
};
#define FORM_COUNT (sizeof kForms / sizeof kForms[0])

static uint64_t next(uint64_t *s) {
  *s = *s * 6364136223846793005ull + 1442695040888963407ull;
  return *s >> 16;
}

/* Sixteen bytes: four single lanes, two double lanes, or random bits. */
static void put_lanes(uint8_t *out, uint64_t *s) {
  static const uint32_t kSingles[] = {0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u,
                                      0x7FC00001u, 0xFFC12345u, 0x7F800001u, 0xFFA00000u, 0x00000001u, 0x807FFFFFu,
                                      0x3FC00000u, 0x40200000u, 0xC0200000u, 0x4EFFFFFFu, 0x4F000000u, 0xCF000000u,
                                      0xCF000001u, 0x7F7FFFFFu, 0x7FFFFFFFu, 0x3EAAAAABu};
  static const uint64_t kDoubles[] = {
      0x0000000000000000ull, 0x8000000000000000ull, 0x3FF0000000000000ull, 0xBFF0000000000000ull,
      0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x7FF8000000000001ull, 0xFFF8123456789ABCull,
      0x7FF0000000000001ull, 0xFFF4000000000000ull, 0x0000000000000001ull, 0x3FF8000000000000ull,
      0x4004000000000000ull, 0x41DFFFFFFFC00000ull, 0x41E0000000000000ull, 0xC1E0000000000000ull,
      0xC1E0000000200000ull, 0x47EFFFFFF0000000ull, 0x36A0000000000000ull, 0x3FD5555555555555ull};
  const uint64_t kind = next(s) % 5u;
  if (kind < 2u) {
    for (unsigned i = 0; i < 4u; i++) {
      memcpy(out + 4u * i, &kSingles[next(s) % (sizeof kSingles / sizeof kSingles[0])], 4u);
    }
  } else if (kind < 4u) {
    for (unsigned i = 0; i < 2u; i++) {
      memcpy(out + 8u * i, &kDoubles[next(s) % (sizeof kDoubles / sizeof kDoubles[0])], 8u);
    }
  } else {
    for (unsigned i = 0; i < 16u; i++) {
      out[i] = (uint8_t)next(s);
    }
  }
}

static void seed(X86pCpu *cpu, uint8_t *guest, uint64_t *s) {
  uint8_t lanes[sizeof cpu->xmm];
  x86p_cpu_reset(cpu);
  for (int i = 0; i < kX86pRegCount; i++) {
    cpu->reg[i] = (uint32_t)next(s);
  }
  cpu->reg[kX86pEsi] = DATA_AT;
  for (size_t i = 0; i < sizeof lanes; i += 16u) {
    put_lanes(lanes + i, s);
  }
  memcpy(cpu->xmm, lanes, sizeof lanes);
  for (uint32_t i = 0; i < 256u; i += 16u) {
    put_lanes(guest + (DATA_AT - GUEST_BASE) + i, s);
  }
  cpu->eip = CODE_AT;
}

/* One instruction of `f`: ModRM `reg`, with register `rm`, or [ESI + disp8]
   when `rm` is negative. */
static uint32_t put_insn(uint8_t *p, const Form *f, unsigned reg, int rm, uint8_t disp, uint8_t imm) {
  uint32_t n = 0;
  if (f->prefix) {
    p[n++] = f->prefix;
  }
  p[n++] = 0x0Fu;
  p[n++] = f->op;
  if (rm < 0) {
    p[n++] = (uint8_t)(0x46u | (reg << 3));
    p[n++] = disp;
  } else {
    p[n++] = (uint8_t)(0xC0u | (reg << 3) | (unsigned)rm);
  }
  if (f->imms) {
    p[n++] = imm;
  }
  return n;
}

/* MOV RAX, imm64 ; CALL RAX: a helper call. */
static int calls_a_helper(const X86pJitBlock *blk) {
  const uint8_t *b = (const uint8_t *)blk->entry;
  for (size_t i = 0; i + 12u <= blk->host_bytes; i++) {
    if (b[i] == 0x48u && b[i + 1u] == 0xB8u && b[i + 10u] == 0xFFu && b[i + 11u] == 0xD0u) {
      return 1;
    }
  }
  return 0;
}

/* Run the `insns` instructions of `len` bytes at CODE_AT in both engines. */
static void
compare(uint8_t *guest, void *code, uint32_t len, unsigned insns, int inline_only, uint64_t *s, const char *what) {
  const X86pMem mem = jit_x64_harness_mem(guest);
  static uint8_t before[GUEST_SIZE];
  static uint8_t interp[GUEST_SIZE];
  X86pCpu ci;
  X86pCpu cj;
  X86pJitBlock blk;
  char reason[192] = {0};
  memcpy(guest + len, "\x0F\x0F\xC0\x96", 4u); /* PFRCP MM0, MM0 stops the block */
  seed(&ci, guest, s);
  cj = ci;
  g_checks++;
  if (jit_x64_harness_translate(&mem, CODE_AT, code, CODE_CAP, &blk, reason, sizeof reason) != kX86pJitOk ||
      blk.insns != insns) {
    g_failed++;
    printf("    FAIL %s: %u of %u translated (%s)\n", what, blk.insns, insns, reason);
    return;
  }
  if (inline_only && calls_a_helper(&blk)) {
    g_failed++;
    printf("    FAIL %s: went through a helper\n", what);
  }
  memcpy(before, guest, GUEST_SIZE);
  X86pStepStatus st = kX86pStepOk;
  for (unsigned i = 0; i < insns && st == kX86pStepOk; i++) {
    st = x86p_step(&ci, &mem, NULL);
  }
  memcpy(interp, guest, GUEST_SIZE);
  memcpy(guest, before, GUEST_SIZE);
  const X86pJitExit got = x86p_jit_enter(&blk, &cj);
  g_checks++;
  if (st != kX86pStepOk || got != kX86pJitExitUnsupported || ci.eip != cj.eip ||
      memcmp(ci.reg, cj.reg, sizeof ci.reg) != 0 || memcmp(ci.xmm, cj.xmm, sizeof ci.xmm) != 0 ||
      memcmp(interp, guest, GUEST_SIZE) != 0) {
    g_failed++;
    printf("    FAIL %s: interp %d, jit exit %d\n", what, (int)st, (int)got);
    for (int i = 0; i < 8; i++) {
      uint32_t a[4];
      uint32_t b[4];
      memcpy(a, &ci.xmm[i], sizeof a);
      memcpy(b, &cj.xmm[i], sizeof b);
      if (memcmp(a, b, sizeof a) != 0) {
        printf("      xmm%d interp %08X %08X %08X %08X jit %08X %08X %08X %08X\n",
               i,
               a[0],
               a[1],
               a[2],
               a[3],
               b[0],
               b[1],
               b[2],
               b[3]);
      }
    }
  }
}

static void test_each_form_is_the_host_instruction(uint8_t *guest, void *code) {
  uint64_t s = 0x55E0F0ull;
  for (size_t i = 0; i < FORM_COUNT; i++) {
    const Form *f = &kForms[i];
    for (unsigned round = 0; round < 1200u; round++) {
      const unsigned reg = (unsigned)next(&s) % 8u;
      const int rm = (int)(next(&s) % 8u);
      const int in_memory = f->memory && (!f->registers || (round & 1u));
      const uint8_t imm = (uint8_t)(f->imms ? next(&s) % (f->imms == 255u ? 256u : f->imms) : 0u);
      /* A general destination other than ESI, which addresses memory. */
      const unsigned dest = f->dest == kDestGpr && reg == (unsigned)kX86pEsi ? (unsigned)kX86pEax : reg;
      char what[64];
      /* Scalar memory operands need no alignment. */
      const int packed = f->prefix == 0u || f->prefix == 0x66u;
      const uint8_t disp = (uint8_t)(next(&s) % 7u * 16u + (packed ? 0u : next(&s) % 8u));
      (void)snprintf(what, sizeof what, "%s %u,%s%d imm %u", f->name, dest, in_memory ? "mem " : "", rm, imm);
      const uint32_t len = put_insn(guest, f, dest, in_memory ? -1 : rm, in_memory ? disp : 0u, imm);
      compare(guest, code, len, 1u, 1, &s, what);
    }
  }
}

static void test_runs_share_the_xmm_cache(uint8_t *guest, void *code) {
  uint64_t s = 0xCAC4Eull;
  for (unsigned round = 0; round < 6000u; round++) {
    const unsigned count = 2u + (unsigned)(next(&s) % 14u);
    uint32_t len = 0;
    char what[64];
    for (unsigned i = 0; i < count; i++) {
      const Form *f = &kForms[next(&s) % FORM_COUNT];
      const int in_memory = f->memory && (!f->registers || next(&s) % 3u == 0u);
      unsigned reg = (unsigned)next(&s) % 8u;
      if (f->dest == kDestGpr && reg == (unsigned)kX86pEsi) {
        reg = (unsigned)kX86pEcx;
      }
      const uint8_t imm = (uint8_t)(f->imms ? next(&s) % (f->imms == 255u ? 256u : f->imms) : 0u);
      const int rm = (int)(next(&s) % 8u);
      const uint8_t disp = (uint8_t)(next(&s) % 7u * 16u);
      len += put_insn(guest + len, f, reg, in_memory ? -1 : rm, in_memory ? disp : 0u, imm);
    }
    (void)snprintf(what, sizeof what, "run %u of %u instructions", round, count);
    compare(guest, code, len, count, 1, &s, what);
  }
}

int main(void) {
  uint8_t *guest = jit_x64_harness_guest_init();
  void *code = jit_x64_harness_code_alloc(CODE_CAP);
  if (!code) {
    printf("SKIP: no executable memory on this host\n");
    return 77;
  }
  printf("test_each_form_is_the_host_instruction (%u forms)\n", (unsigned)FORM_COUNT);
  test_each_form_is_the_host_instruction(guest, code);
  printf("test_runs_share_the_xmm_cache\n");
  test_runs_share_the_xmm_cache(guest, code);
  jit_x64_harness_code_free(code, CODE_CAP);
  printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}
