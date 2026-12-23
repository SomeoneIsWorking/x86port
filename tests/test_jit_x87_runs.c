/*
 * test_jit_x87_runs -- x87 values cached across a block, against the
 * interpreter.
 *
 * jit_arm64_x87_cache.c holds binary64 values in host registers over a run of
 * instructions and leaves the block where it meets a value it does not take.
 * What can go wrong is a combination: which slots a run has read, written,
 * renamed and popped when it is written back or left. So the programs are
 * generated, from a fixed seed: straight-line mixes of the forms a run takes,
 * the integer instructions it spans and the ones that end it, started from a
 * register file holding ordinary values, values wider than binary64, zeros,
 * infinities, NaNs, denormals and empty registers at every TOP. Whatever the
 * block does, the machine at the end is the interpreter's.
 *
 * `uncached` as the argument runs the same programs without the runs, to tell
 * a fault of theirs from one of the inline forms.
 */
#include "cpu.h"
#include "cpu_compare.h"
#include "exec.h"
#include "jit_x64.h"
#include "jit_x64_harness.h"
#include "x87.h"

#include <stdio.h>
#include <string.h>

#define DATA_OFF 0x800u
#define DATA_BYTES 0x100u
#define STACK_TOP 0x700u
#define PARTS 4u
/* In each part; the parts' sequences start at different seeds. */
#define PROGRAMS 15000u
#define MAX_STEPS 60u
#define CODE_BYTES 65536u

static uint8_t *g_guest;
static uint32_t g_random = 0x2545F491u;

static uint32_t rnd(uint32_t n) {
  g_random ^= g_random << 13;
  g_random ^= g_random >> 17;
  g_random ^= g_random << 5;
  return g_random % n;
}

typedef struct Program {
  uint8_t code[1024];
  uint32_t len;
  uint32_t insns;
} Program;

static void put(Program *p, const uint8_t *bytes, uint32_t n) {
  memcpy(p->code + p->len, bytes, n);
  p->len += n;
  p->insns++;
}
#define PUT(...) put(p, (const uint8_t[]){__VA_ARGS__}, (uint32_t)sizeof((const uint8_t[]){__VA_ARGS__}))

/* One x87 instruction. Pushes and pops balance on average, so a run neither
   sits on a full stack nor on an empty one. */
static void put_x87(Program *p) {
  const uint8_t i = (uint8_t)rnd(rnd(4) ? 3 : 8);
  const uint8_t m32 = (uint8_t)(4u * rnd(28));
  const uint8_t m64 = (uint8_t)(8u * rnd(14));
  const uint8_t arith = (uint8_t)(((const uint8_t[]){0, 1, 4, 5, 6, 7})[rnd(6)] << 3);
  switch (rnd(28)) {
  case 0:
  case 1:
  case 2:
    PUT(0xD9, 0x43, m32); /* fld m32 */
    break;
  case 3:
    PUT(0xDD, 0x43, m64); /* fld m64 */
    break;
  case 4:
    PUT(0xD9, (uint8_t)(0xC0 + i)); /* fld st(i) */
    break;
  case 5:
    PUT(0xD9, rnd(2) ? 0xEE : 0xE8); /* fldz, fld1 */
    break;
  case 6:
    PUT(rnd(2) ? 0xDB : 0xDF, 0x43, m32); /* fild m32, m16 */
    break;
  case 7:
  case 8:
    PUT(0xD8, (uint8_t)(0xC0 + arith + i)); /* op st, st(i) */
    break;
  case 9:
    PUT(0xDC, (uint8_t)(0xC0 + arith + i)); /* op st(i), st */
    break;
  case 10:
  case 11:
  case 12:
    PUT(0xDE, (uint8_t)(0xC0 + arith + i)); /* opp st(i), st */
    break;
  case 13:
    PUT(0xD8, (uint8_t)(0x43 + arith), m32);
    break;
  case 14:
    PUT(0xDC, (uint8_t)(0x43 + arith), m64);
    break;
  case 15:
    PUT(rnd(2) ? 0xDA : 0xDE, (uint8_t)(0x43 + arith), m32); /* fiop m32, m16 */
    break;
  case 16:
    PUT(0xD9, rnd(2) ? 0x53 : 0x5B, m32); /* fst, fstp m32 */
    break;
  case 17:
    PUT(0xDD, rnd(2) ? 0x53 : 0x5B, m64); /* fst, fstp m64 */
    break;
  case 18:
    PUT(0xDD, (uint8_t)((rnd(2) ? 0xD0 : 0xD8) + i)); /* fst, fstp st(i) */
    break;
  case 19:
  case 20:
    PUT(0xD9, (uint8_t)(0xC8 + i)); /* fxch */
    break;
  case 21:
    PUT(0xD9, rnd(2) ? 0xE0 : 0xE1); /* fchs, fabs */
    break;
  case 22:
    if (rnd(2)) {
      PUT(rnd(2) ? 0xD8 : 0xDD, (uint8_t)((rnd(2) ? 0xD0 : 0xD8) + i)); /* fcom, fst: both read ST(0) */
    } else {
      PUT(0xDD, (uint8_t)((rnd(2) ? 0xE0 : 0xE8) + i)); /* fucom, fucomp */
    }
    break;
  case 23:
    PUT(rnd(2) ? 0xD8 : 0xDC, rnd(2) ? 0x53 : 0x5B, m64); /* fcom, fcomp m */
    break;
  case 24:
    if (rnd(2)) {
      PUT(rnd(2) ? 0xDE : 0xDA, rnd(2) ? 0xD9 : 0xE9);
      if (p->code[p->len - 2] == 0xDE && p->code[p->len - 1] == 0xE9) {
        p->code[p->len - 1] = 0xD9; /* fcompp */
      } else if (p->code[p->len - 2] == 0xDA) {
        p->code[p->len - 1] = 0xE9; /* fucompp */
      }
    } else {
      PUT(0xD9, 0xFA); /* fsqrt */
    }
    break;
  case 25:
  case 26:
    PUT(rnd(2) ? 0xDB : 0xDF, (uint8_t)((rnd(2) ? 0xE8 : 0xF0) + i)); /* fucomi, fcomi and with a pop */
    break;
  default:
    PUT(0xDF, 0xE0); /* fnstsw ax */
    break;
  }
}

/* What sits between x87 instructions in a compiler's output, and now and then
   something that ends a run or faults. */
static void put_other(Program *p) {
  const uint8_t m = (uint8_t)(4u * rnd(28));
  switch (rnd(27)) {
  case 0:
  case 1:
    PUT(0x8B, 0x43, m); /* mov eax, m */
    break;
  case 2:
  case 3:
    PUT(0x89, 0x4B, m); /* mov m, ecx */
    break;
  case 4:
    PUT(0x01, 0xC8); /* add eax, ecx */
    break;
  case 5:
    PUT(0xF6, 0xC4, 0x41); /* test ah, 0x41 */
    break;
  case 6:
    PUT(0x0F, 0x94, 0xC1); /* sete cl */
    break;
  case 7:
    PUT(0x50); /* push eax */
    break;
  case 8:
    PUT(0x5A); /* pop edx */
    break;
  case 9:
    PUT(0x8D, 0x54, 0x43, 0x04); /* lea edx, [ebx+eax*2+4] */
    break;
  case 10:
    PUT(0x0F, 0xAF, 0xC8); /* imul ecx, eax */
    break;
  case 11:
    PUT(0xC1, 0xE1, 0x03); /* shl ecx, 3 */
    break;
  case 12:
    PUT(0x9B); /* fwait */
    break;
  case 13:
    PUT(0x3B, 0x4B, m); /* cmp ecx, m */
    break;
  case 14:
    PUT((uint8_t)(0x70 + rnd(16)), 0x00); /* jcc to the next instruction */
    break;
  case 15:
    PUT(0xF7, 0xE1); /* mul ecx */
    break;
  case 16:
    PUT(0xD9, 0x6B, (uint8_t)(0xC0 + 2u * rnd(4))); /* fldcw: one of four words below EBX's end */
    break;
  case 17:
    PUT(0xDD, 0x7B, m); /* fnstsw m16 */
    break;
  case 18:
    PUT(0xD9, 0xFE); /* fsin */
    break;
  case 19:
    PUT(0xF3, 0x0F, 0x10, 0x43, m); /* movss xmm0, m */
    break;
  case 20:
    PUT(0xF3, 0x0F, 0x11, 0x43, m); /* movss m, xmm0 */
    break;
  case 21:
    PUT(0xF3, 0x0F, (uint8_t)(rnd(2) ? 0x59 : 0x5E), 0x43, m); /* mulss, divss xmm0, m */
    break;
  case 22:
    PUT(0x0F, 0x2F, 0x43, m); /* comiss xmm0, m */
    break;
  case 23:
    if (rnd(4)) {
      PUT(0x66, 0x0F, 0x6E, 0xC9); /* movd xmm1, ecx */
    } else {
      /* movd mm0, ecx; emms: the x87 file. MOVD alone would tag every register
         valid, and one the run popped holds no specified value. */
      PUT(0x0F, 0x6E, 0xC1);
      PUT(0x0F, 0x77);
    }
    break;
  case 24:
  case 25:
    PUT(0x0F, (uint8_t)(0x90 + rnd(16)), 0xC1); /* setcc cl */
    break;
  default:
    if (rnd(6) == 0) {
      if (rnd(2)) {
        PUT(0xD9, 0x86, 0, 0, 0, 0); /* fld m32 past the mapping */
      } else {
        PUT(0x8B, 0x86, 0, 0, 0, 0); /* mov eax, past the mapping */
      }
    } else {
      PUT(0x40); /* inc eax */
    }
    break;
  }
}

static void generate(Program *p) {
  const uint32_t n = 3u + rnd(MAX_STEPS - 3u);
  memset(p, 0, sizeof *p);
  while (p->insns < n) {
    if (rnd(3)) {
      put_x87(p);
    } else {
      put_other(p);
    }
  }
}

static uint32_t random_single(void) {
  static const uint32_t kSpecial[] = {
      0u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 1u, 0x7F7FFFFFu, 0x00800000u};
  if (rnd(24) == 0) {
    return kSpecial[rnd(8)];
  }
  /* Exponents near one, so values meet; short significands, so some compare
     equal and some results are exact. */
  return rnd(2) << 31 | (120u + rnd(14)) << 23 | (rnd(1u << 23) & (rnd(2) ? 0x7FFFFFu : 0x700000u));
}

static void seed_data(void) {
  static const uint16_t kControl[] = {0x037Fu, 0x027Fu, 0x0F7Fu, 0x007Fu};
  uint32_t k;
  for (k = 0; k < DATA_BYTES / 4u; k++) {
    uint32_t v = random_single();
    if (k % 2u == 1u && k >= 16u && k < 32u) {
      /* The high word of a double. */
      v = rnd(2) << 31 | (1016u + rnd(14)) << 20 | rnd(1u << 20);
    }
    memcpy(g_guest + DATA_OFF + 4u * k, &v, 4);
  }
  /* The usual control word mostly; EBX sits at the data's middle, so a
     negative displacement reaches these. */
  for (k = 0; k < 4u; k++) {
    const uint16_t cw = kControl[rnd(3) ? rnd(2) : k];
    memcpy(g_guest + DATA_OFF - 0x40u + 2u * k, &cw, 2);
  }
}

static void seed_cpu(X86pCpu *cpu) {
  int k;
  x86p_cpu_reset(cpu);
  x86p_x87_set_double_arith(&cpu->x87, 1);
  cpu->reg[kX86pEax] = rnd(1000);
  cpu->reg[kX86pEcx] = rnd(1000);
  cpu->reg[kX86pEbx] = GUEST_BASE + DATA_OFF;
  cpu->reg[kX86pEsi] = GUEST_BASE + GUEST_SIZE + 0x100u;
  cpu->reg[kX86pEsp] = GUEST_BASE + STACK_TOP;
  cpu->eip = GUEST_BASE;
  cpu->x87.control = rnd(16) ? (rnd(2) ? 0x027Fu : 0x037Fu) : 0x007Fu;
  cpu->x87.top = (uint8_t)rnd(8);
  /* A stack mostly part full; sometimes with holes no compiler makes. */
  {
    const uint32_t depth = rnd(9);
    const int holes = rnd(8) == 0;
    for (k = 0; k < X86P_X87_REGS; k++) {
      const unsigned phys = (cpu->x87.top + (unsigned)k) & 7u;
      uint64_t signif = 1ull << 63 | (uint64_t)rnd(0x7FFFFFFFu) << 32;
      uint16_t sign_exp = (uint16_t)(rnd(2) << 15 | (16376u + rnd(14)));
      if (holes ? rnd(2) : (uint32_t)k >= depth) {
        continue;
      }
      switch (rnd(12)) {
      case 0:
        signif |= rnd(0x7FFFFFFFu) | 1u; /* wider than binary64 */
        break;
      case 1:
        signif = 0;
        sign_exp &= 0x8000u;
        break;
      case 2:
        signif = rnd(2) ? 1ull << 63 : 3ull << 62;
        sign_exp |= 0x7FFFu;
        break;
      case 3:
        /* A denormal, or below binary64's range. */
        sign_exp = (uint16_t)rnd(3);
        signif = sign_exp ? signif : signif >> 1;
        break;
      default:
        break;
      }
      memset(&cpu->x87.reg[phys], 0, sizeof cpu->x87.reg[phys]);
      memcpy(&cpu->x87.reg[phys], &signif, 8);
      memcpy((uint8_t *)&cpu->x87.reg[phys] + 8, &sign_exp, 2);
      cpu->x87.tag[phys] = kX86pX87TagValid;
    }
  }
}

typedef struct Differences {
  unsigned count;
  char text[256];
} Differences;

static void note(Differences *d, const char *field, const char *a, const char *b) {
  if (!d->count++) {
    snprintf(d->text, sizeof d->text, "%s: interpreter %s, JIT %s", field, a, b);
  }
}

/* The x87 registers are compared whole below: an empty one's value is
   unspecified. The lazy tuple may differ where the flags it means do not. */
static void on_diff(const char *field, const char *a, const char *b, void *user) {
  if (strncmp(field, "ST(", 3) != 0 && strcmp(field, "lazy flags") != 0) {
    note((Differences *)user, field, a, b);
  }
}

static void compare(const X86pCpu *a, const X86pCpu *b, Differences *d) {
  int p;
  char what[32];
  (void)x86p_cpu_diff(a, b, on_diff, d);
  if (a->x87.top != b->x87.top) {
    note(d, "TOP", "", "differs");
  }
  for (p = 0; p < X86P_X87_REGS; p++) {
    snprintf(what, sizeof what, "physical %d", p);
    if (a->x87.tag[p] != b->x87.tag[p]) {
      note(d, what, a->x87.tag[p] == kX86pX87TagEmpty ? "empty" : "occupied", "the other");
    } else if (a->x87.tag[p] != kX86pX87TagEmpty && memcmp(&a->x87.reg[p], &b->x87.reg[p], 10) != 0) {
      char x[32];
      char y[32];
      uint64_t s;
      uint16_t e;
      memcpy(&s, &a->x87.reg[p], 8);
      memcpy(&e, (const uint8_t *)&a->x87.reg[p] + 8, 2);
      snprintf(x, sizeof x, "%04X:%016llX", e, (unsigned long long)s);
      memcpy(&s, &b->x87.reg[p], 8);
      memcpy(&e, (const uint8_t *)&b->x87.reg[p] + 8, 2);
      snprintf(y, sizeof y, "%04X:%016llX", e, (unsigned long long)s);
      note(d, what, x, y);
    }
  }
}

static void dump(const Program *p) {
  uint32_t i;
  printf("      code:");
  for (i = 0; i < p->len; i++) {
    printf(" %02X", p->code[i]);
  }
  printf("\n");
}

int main(int argc, char **argv) {
  void *code;
  unsigned failed = 0;
  unsigned long entries = 0;
  unsigned long insns = 0;
  unsigned long faults = 0;
  uint32_t n;
  if (!x86p_jit_available() || !x86p_x87_double_arith_available()) {
    printf("SKIP: no JIT here has the binary64 arithmetic mode\n");
    return 77;
  }
  g_guest = jit_x64_harness_guest_init();
  code = jit_x64_harness_code_alloc(CODE_BYTES);
  if (!code) {
    return 1;
  }
  if (argc < 2 || argv[1][0] < '0' || argv[1][0] >= '0' + (int)PARTS || argv[1][1]) {
    printf("usage: test_jit_x87_runs <part, 0 to %u> [uncached]\n", PARTS - 1u);
    return 2;
  }
  g_random += 0x9E3779B9u * (uint32_t)(argv[1][0] - '0');
  jit_x64_harness_set_x87_double(argc < 3 || strcmp(argv[2], "uncached") != 0);
  for (n = 0; n < PROGRAMS && failed < 10u; n++) {
    static uint8_t before[GUEST_SIZE];
    static uint8_t after[GUEST_SIZE];
    const X86pMem mem = jit_x64_harness_mem(g_guest);
    Program p;
    X86pCpu ci;
    X86pCpu cj;
    Differences d = {0, ""};
    X86pStepStatus step = kX86pStepOk;
    X86pJitExit exit_code = kX86pJitExitBlockEnd;
    /* A block may be left at each instruction, and the next one gets past it. */
    uint32_t left;
    uint32_t end;

    generate(&p);
    memset(g_guest, 0x90, GUEST_SIZE);
    memcpy(g_guest, p.code, p.len);
    /* PFRCP MM0, MM0: refused by name, so the last block stops here. */
    memcpy(g_guest + p.len, (const uint8_t[]){0x0F, 0x0F, 0xC0, 0x96}, 4);
    end = GUEST_BASE + p.len;
    seed_data();
    memcpy(before, g_guest, GUEST_SIZE);
    seed_cpu(&ci);
    cj = ci;

    while (ci.eip != end && step == kX86pStepOk) {
      step = x86p_step(&ci, &mem, NULL);
    }
    memcpy(after, g_guest, GUEST_SIZE);
    memcpy(g_guest, before, GUEST_SIZE);

    for (left = p.insns; left && cj.eip != end && exit_code == kX86pJitExitBlockEnd; left--) {
      X86pJitBlock blk;
      char reason[192] = {0};
      if (jit_x64_harness_translate(&mem, cj.eip, code, CODE_BYTES, &blk, reason, sizeof reason) != kX86pJitOk) {
        note(&d, "translate", "", reason);
        break;
      }
      exit_code = x86p_jit_enter(&blk, &cj);
      entries++;
    }
    insns += p.insns;
    faults += step == kX86pStepMemoryFault;
    if ((step == kX86pStepMemoryFault) != (exit_code == kX86pJitExitMemoryFault)) {
      note(&d, "exit", step == kX86pStepMemoryFault ? "faulted" : "did not fault", "the other");
    }
    compare(&ci, &cj, &d);
    if (memcmp(after, g_guest, GUEST_SIZE) != 0) {
      note(&d, "memory", "", "differs");
    }
    if (d.count) {
      failed++;
      printf("FAIL program %u: %u difference(s), %s\n", n, d.count, d.text);
      dump(&p);
    }
  }
  jit_x64_harness_code_free(code, CODE_BYTES);
  printf("%u program(s), %lu instruction(s), %lu block entries, %lu faulted, %u failed\n",
         n,
         insns,
         entries,
         faults,
         failed);
  return failed ? 1 : 0;
}
