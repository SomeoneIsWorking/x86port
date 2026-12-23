/*
 * test_jit_x64_sse -- every SSE and SSE2 form a native back end emits inline,
 * against the interpreter: the host's own instructions on x64, Advanced SIMD
 * on ARM64.
 *
 * Each form runs with a register source, its own destination as source, and a
 * memory source, over lanes drawn from the values that separate one rule from
 * another: signed zeros, infinities, quiet and signalling NaNs of either sign,
 * denormals, the integers either side of what a conversion can hold, halfway
 * cases, and random bits. Compares run every predicate. A block must hold no
 * helper call, so a form that fell back to the SIMD helper is a failure here
 * though its result would be right. Random runs of the forms then share
 * registers through the XMM cache.
 *
 * All of it runs over a small mapping, where every write reaches X86pCpu at
 * once, and over a guarded whole-space one, where writes wait for the block's
 * end; and on ARM64 with the host's x86-compatible arithmetic and without it.
 */
#include "cpu.h"
#include "exec.h"
#include "jit_x64.h"
#include "jit_x64_harness.h"

#include <stdio.h>
#include <string.h>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#if defined(__aarch64__)
#include "jit_arm64_internal.h"
#endif

static int g_checks;
static int g_failed;

#define CODE_AT GUEST_BASE
#define DATA_AT (GUEST_BASE + 0x800u)
#define CODE_CAP 65536u

static int g_whole_space;

static X86pMem guest_mem(uint8_t *guest) {
  X86pMem mem = jit_x64_harness_mem(guest);
  if (g_whole_space) {
    mem.host = guest - GUEST_BASE;
    mem.lo = 0u;
    mem.size = UINT32_MAX;
    mem.guard_above = 0x10000u;
  }
  return mem;
}

typedef enum Dest { kDestXmm, kDestGpr, kDestStore } Dest;

typedef struct Form {
  const char *name;
  uint8_t prefix;
  uint8_t op;
  uint8_t imms; /* how many immediates to try; 0 for a form without one */
  Dest dest;
  int registers; /* has a register source */
  int memory;    /* has a memory operand */
  int arm_only;  /* the x64 back end may call the helper for it */
  uint8_t group; /* the ModRM opcode extension of a form whose only register is in rm */
} Form;

#define ARITH(suffix, prefix)                                                                                          \
  {"SQRT" suffix, prefix, 0x51u, 0u, kDestXmm, 1, 1, 0, 0u}, {"ADD" suffix, prefix, 0x58u, 0u, kDestXmm, 1, 1, 0, 0u}, \
      {"MUL" suffix, prefix, 0x59u, 0u, kDestXmm, 1, 1, 0, 0u},                                                        \
      {"SUB" suffix, prefix, 0x5Cu, 0u, kDestXmm, 1, 1, 0, 0u},                                                        \
      {"MIN" suffix, prefix, 0x5Du, 0u, kDestXmm, 1, 1, 0, 0u},                                                        \
      {"DIV" suffix, prefix, 0x5Eu, 0u, kDestXmm, 1, 1, 0, 0u},                                                        \
      {"MAX" suffix, prefix, 0x5Fu, 0u, kDestXmm, 1, 1, 0, 0u},                                                        \
      {"CMP" suffix, prefix, 0xC2u, 8u, kDestXmm, 1, 1, 0, 0u}

static const Form kForms[] = {
    ARITH("PS", 0u),
    ARITH("PD", 0x66u),
    ARITH("SS", 0xF3u),
    ARITH("SD", 0xF2u),
    {"RSQRTPS", 0u, 0x52u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"RSQRTSS", 0xF3u, 0x52u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"RCPPS", 0u, 0x53u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"RCPSS", 0xF3u, 0x53u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"UNPCKLPS", 0u, 0x14u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"UNPCKHPS", 0u, 0x15u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"SHUFPS", 0u, 0xC6u, 255u, kDestXmm, 1, 1, 0, 0u},
    {"SHUFPD", 0x66u, 0xC6u, 4u, kDestXmm, 1, 1, 0, 0u},
    {"CVTDQ2PS", 0u, 0x5Bu, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTPS2DQ", 0x66u, 0x5Bu, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTTPS2DQ", 0xF3u, 0x5Bu, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTPS2PD", 0u, 0x5Au, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTPD2PS", 0x66u, 0x5Au, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTSS2SD", 0xF3u, 0x5Au, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTSD2SS", 0xF2u, 0x5Au, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTDQ2PD", 0xF3u, 0xE6u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTPD2DQ", 0xF2u, 0xE6u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"CVTTPD2DQ", 0x66u, 0xE6u, 0u, kDestXmm, 1, 1, 0, 0u},
    {"MOVSD load", 0xF2u, 0x10u, 0u, kDestXmm, 0, 1, 0, 0u},
    {"MOVSD store", 0xF2u, 0x11u, 0u, kDestStore, 0, 1, 0, 0u},
    {"MOVMSKPS", 0u, 0x50u, 0u, kDestGpr, 1, 0, 0, 0u},
    {"MOVMSKPD", 0x66u, 0x50u, 0u, kDestGpr, 1, 0, 0, 0u},
    {"MOVAPS", 0u, 0x28u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"MOVAPS store", 0u, 0x29u, 0u, kDestStore, 1, 1, 1, 0u},
    {"MOVSS", 0xF3u, 0x10u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"MOVSS store", 0xF3u, 0x11u, 0u, kDestStore, 0, 1, 1, 0u},
    {"MOVSD", 0xF2u, 0x10u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"MOVLPS or MOVHLPS", 0u, 0x12u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"MOVHPS or MOVLHPS", 0u, 0x16u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"MOVLPS store", 0u, 0x13u, 0u, kDestStore, 0, 1, 1, 0u},
    {"MOVHPS store", 0u, 0x17u, 0u, kDestStore, 0, 1, 1, 0u},
    {"MOVQ", 0xF3u, 0x7Eu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"MOVQ store", 0x66u, 0xD6u, 0u, kDestStore, 1, 1, 1, 0u},
    {"MOVD", 0x66u, 0x6Eu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"MOVD to r32", 0x66u, 0x7Eu, 0u, kDestStore, 0, 1, 1, 0u},
    {"ANDPS", 0u, 0x54u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"ANDNPS", 0u, 0x55u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"ORPS", 0u, 0x56u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"XORPS", 0u, 0x57u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"UCOMISS", 0u, 0x2Eu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"COMISS", 0u, 0x2Fu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"UCOMISD", 0x66u, 0x2Eu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"COMISD", 0x66u, 0x2Fu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"CVTSI2SS", 0xF3u, 0x2Au, 0u, kDestXmm, 1, 1, 1, 0u},
    {"CVTTSS2SI", 0xF3u, 0x2Cu, 0u, kDestGpr, 1, 1, 1, 0u},
    {"CVTSS2SI", 0xF3u, 0x2Du, 0u, kDestGpr, 1, 1, 1, 0u},
    {"CVTSI2SD", 0xF2u, 0x2Au, 0u, kDestXmm, 1, 1, 1, 0u},
    {"CVTTSD2SI", 0xF2u, 0x2Cu, 0u, kDestGpr, 1, 1, 1, 0u},
    {"CVTSD2SI", 0xF2u, 0x2Du, 0u, kDestGpr, 1, 1, 1, 0u},
    {"PUNPCKLBW", 0x66u, 0x60u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PUNPCKLWD", 0x66u, 0x61u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PUNPCKLDQ", 0x66u, 0x62u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PACKSSWB", 0x66u, 0x63u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PCMPGTB", 0x66u, 0x64u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PCMPGTW", 0x66u, 0x65u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PCMPGTD", 0x66u, 0x66u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PACKUSWB", 0x66u, 0x67u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PUNPCKHBW", 0x66u, 0x68u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PUNPCKHWD", 0x66u, 0x69u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PUNPCKHDQ", 0x66u, 0x6Au, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PACKSSDW", 0x66u, 0x6Bu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PUNPCKLQDQ", 0x66u, 0x6Cu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PUNPCKHQDQ", 0x66u, 0x6Du, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PCMPEQB", 0x66u, 0x74u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PCMPEQW", 0x66u, 0x75u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PCMPEQD", 0x66u, 0x76u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PADDQ", 0x66u, 0xD4u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PMULLW", 0x66u, 0xD5u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSUBUSB", 0x66u, 0xD8u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSUBUSW", 0x66u, 0xD9u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PMINUB", 0x66u, 0xDAu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PAND", 0x66u, 0xDBu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PADDUSB", 0x66u, 0xDCu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PADDUSW", 0x66u, 0xDDu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PMAXUB", 0x66u, 0xDEu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PANDN", 0x66u, 0xDFu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PAVGB", 0x66u, 0xE0u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PAVGW", 0x66u, 0xE3u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSUBSB", 0x66u, 0xE8u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSUBSW", 0x66u, 0xE9u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PMINSW", 0x66u, 0xEAu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"POR", 0x66u, 0xEBu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PADDSB", 0x66u, 0xECu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PADDSW", 0x66u, 0xEDu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PMAXSW", 0x66u, 0xEEu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PXOR", 0x66u, 0xEFu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PMADDWD", 0x66u, 0xF5u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSUBB", 0x66u, 0xF8u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSUBW", 0x66u, 0xF9u, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSUBD", 0x66u, 0xFAu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSUBQ", 0x66u, 0xFBu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PADDB", 0x66u, 0xFCu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PADDW", 0x66u, 0xFDu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PADDD", 0x66u, 0xFEu, 0u, kDestXmm, 1, 1, 1, 0u},
    {"PSHUFD", 0x66u, 0x70u, 255u, kDestXmm, 1, 1, 1, 0u},
    {"PSHUFLW", 0xF2u, 0x70u, 255u, kDestXmm, 1, 1, 1, 0u},
    {"PSHUFHW", 0xF3u, 0x70u, 255u, kDestXmm, 1, 1, 1, 0u},
    {"PSRLW", 0x66u, 0x71u, 20u, kDestXmm, 1, 0, 1, 2u},
    {"PSRAW", 0x66u, 0x71u, 20u, kDestXmm, 1, 0, 1, 4u},
    {"PSLLW", 0x66u, 0x71u, 20u, kDestXmm, 1, 0, 1, 6u},
    {"PSRLD", 0x66u, 0x72u, 36u, kDestXmm, 1, 0, 1, 2u},
    {"PSRAD", 0x66u, 0x72u, 36u, kDestXmm, 1, 0, 1, 4u},
    {"PSLLD", 0x66u, 0x72u, 36u, kDestXmm, 1, 0, 1, 6u},
    {"PSRLQ", 0x66u, 0x73u, 68u, kDestXmm, 1, 0, 1, 2u},
    {"PSRLDQ", 0x66u, 0x73u, 18u, kDestXmm, 1, 0, 1, 3u},
    {"PSLLQ", 0x66u, 0x73u, 68u, kDestXmm, 1, 0, 1, 6u},
    {"PSLLDQ", 0x66u, 0x73u, 18u, kDestXmm, 1, 0, 1, 7u},
#if !defined(__aarch64__)
    {"PMOVMSKB", 0x66u, 0xD7u, 0u, kDestGpr, 1, 0, 0, 0u},
#endif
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
  if (f->group) {
    reg = f->group;
  }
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

#if defined(__aarch64__)
/* A BLR ahead of the block's first unconditional branch, which goes to its
   shared return. What follows that is the cold tail, where the helper calls
   for NaN results belong. */
static int calls_a_helper(const X86pJitBlock *blk) {
  const uint8_t *b = (const uint8_t *)blk->entry;
  for (size_t i = 0; i + 4u <= blk->host_bytes; i += 4u) {
    uint32_t word;
    memcpy(&word, b + i, sizeof word);
    if ((word & 0xFC000000u) == 0x14000000u) {
      return 0;
    }
    if ((word & 0xFFFFFC1Fu) == 0xD63F0000u) {
      return 1;
    }
  }
  return 0;
}
static int is_inline(const Form *f) {
  (void)f;
  return 1;
}
#else
static int is_inline(const Form *f) {
  return !f->arm_only;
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
#endif

/* Run the `insns` instructions of `len` bytes at CODE_AT in both engines. */
static void
compare(uint8_t *guest, void *code, uint32_t len, unsigned insns, int inline_only, uint64_t *s, const char *what) {
  const X86pMem mem = guest_mem(guest);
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
#if defined(__aarch64__)
  {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    g_checks++;
    if (fpcr != 0u) {
      g_failed++;
      printf("    FAIL %s: returned with FPCR %llX\n", what, (unsigned long long)fpcr);
    }
  }
#endif
  g_checks++;
  if (st != kX86pStepOk || got != kX86pJitExitUnsupported || ci.eip != cj.eip ||
      memcmp(ci.reg, cj.reg, sizeof ci.reg) != 0 || x86p_eflags(&ci.flags) != x86p_eflags(&cj.flags) ||
      memcmp(ci.xmm, cj.xmm, sizeof ci.xmm) != 0 || memcmp(interp, guest, GUEST_SIZE) != 0) {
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
      const int packed = f->arm_only || f->prefix == 0u || f->prefix == 0x66u;
      const uint8_t disp = (uint8_t)(next(&s) % 7u * 16u + (packed ? 0u : next(&s) % 8u));
      (void)snprintf(what, sizeof what, "%s %u,%s%d imm %u", f->name, dest, in_memory ? "mem " : "", rm, imm);
      const uint32_t len = put_insn(guest, f, dest, in_memory ? -1 : rm, in_memory ? disp : 0u, imm);
      compare(guest, code, len, 1u, is_inline(f), &s, what);
    }
  }
}

static void test_runs_share_the_xmm_cache(uint8_t *guest, void *code) {
  uint64_t s = 0xCAC4Eull;
  for (unsigned round = 0; round < 6000u; round++) {
    const unsigned count = 2u + (unsigned)(next(&s) % 14u);
    uint32_t len = 0;
    int all_inline = 1;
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
      all_inline &= is_inline(f);
      len += put_insn(guest + len, f, reg, in_memory ? -1 : rm, in_memory ? disp : 0u, imm);
    }
    (void)snprintf(what, sizeof what, "run %u of %u instructions", round, count);
    compare(guest, code, len, count, all_inline, &s, what);
  }
}

/* A SETcc of every condition right after each compare: MOVed flags must read
   the same from the registers the compare left as from the CPU state. */
static void test_a_condition_after_a_compare(uint8_t *guest, void *code) {
  uint64_t s = 0xC0A155ull;
  for (unsigned round = 0; round < 6400u; round++) {
    const unsigned cond = round % 16u;
    uint32_t len = 0;
    char what[64];
    if (round & 16u) {
      guest[len++] = 0x66u;
    }
    guest[len++] = 0x0Fu;
    guest[len++] = (round & 32u) ? 0x2Eu : 0x2Fu;
    guest[len++] = (uint8_t)(0xC0u | (next(&s) % 64u));
    for (unsigned i = 0; i < 2u; i++) {
      guest[len++] = 0x0Fu;
      guest[len++] = (uint8_t)(0x90u | cond);
      guest[len++] = (uint8_t)(0xC0u | (i ? 3u : 1u)); /* CL, then BL */
    }
    (void)snprintf(what, sizeof what, "compare and SETcc %u, twice", cond);
    compare(guest, code, len, 3u, 0, &s, what);
  }
}

/* A long block of arithmetic, each form with its way out for a NaN: what those
   add to the block's tail stays inside what was reserved for them. */
static void test_a_block_of_arithmetic_fits_its_tail(uint8_t *guest, void *code) {
  enum { kCount = 120 };
  uint64_t s = 0x7A11ull;
  uint32_t n = 0;
  for (unsigned i = 0; i < kCount; i++) {
    const uint8_t bytes[3] = {0x0Fu, i & 1u ? 0x59u : 0x58u, (uint8_t)(0xC0u | (i % 8u) << 3 | (i / 8u) % 8u)};
    memcpy(guest + n, bytes, sizeof bytes);
    n += (uint32_t)sizeof bytes;
  }
  compare(guest, code, n, kCount, 1, &s, "ADDPS and MULPS in a long block");
}

static void test_everything(uint8_t *guest, void *code) {
  printf("test_each_form_is_the_host_instruction (%u forms)\n", (unsigned)FORM_COUNT);
  test_each_form_is_the_host_instruction(guest, code);
  printf("test_runs_share_the_xmm_cache\n");
  test_runs_share_the_xmm_cache(guest, code);
  printf("test_a_condition_after_a_compare\n");
  test_a_condition_after_a_compare(guest, code);
  printf("test_a_block_of_arithmetic_fits_its_tail\n");
  test_a_block_of_arithmetic_fits_its_tail(guest, code);
}

/* With each kind of host arithmetic there is. */
static void test_the_mapping(uint8_t *guest, void *code, const char *mapping) {
  printf("%s\n", mapping);
  test_everything(guest, code);
#if defined(__aarch64__)
  if (x86p_a64_x86_math_available()) {
    printf("%s, with the host's x86 arithmetic\n", mapping);
    x86p_a64_use_x86_math(kA64MathAlways);
    test_everything(guest, code);
    x86p_a64_use_x86_math(kA64MathInLoops);
  }
#endif
}

int main(void) {
  uint8_t *guest = jit_x64_harness_guest_init();
  void *code = jit_x64_harness_code_alloc(CODE_CAP);
  if (!code) {
    printf("SKIP: no executable memory on this host\n");
    return 77;
  }
  test_the_mapping(guest, code, "a small mapping");
#if !defined(_WIN32)
  {
    const size_t guard = 0x10000u;
    const size_t span = (size_t)UINT32_MAX + 1u + 2u * guard;
    uint8_t *space = mmap(NULL, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (space == MAP_FAILED || mprotect(space + guard + GUEST_BASE, GUEST_SIZE, PROT_READ | PROT_WRITE) != 0) {
      printf("no 4 GB reservation on this host: the whole-space mapping is not tested\n");
    } else {
      g_whole_space = 1;
      test_the_mapping(space + guard + GUEST_BASE, code, "a guarded whole-space mapping");
    }
  }
#endif
  jit_x64_harness_code_free(code, CODE_CAP);
  printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}
