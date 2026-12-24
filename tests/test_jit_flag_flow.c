/* Flags a block leaves out because the blocks after it overwrite them unread
   (X86pJitFlagFlow): programs of many small blocks, whose ALU forms, flag
   readers and transfers follow each other at random, end with the registers and
   memory the interpreter gives them. EFLAGS itself is not compared: what is left
   there at the end is what nothing read. */
#include "exec.h"
#include "jit_engine.h"
#include "jit_x64.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

enum {
  kCode = 0x00020000u,
  kCodeBytes = 0x8000u,
  kBlockBytes = 0x100u, /* one block's place */
  kBlocks = 24,
  kData = 0x00040000u,
  kDataBytes = 0x1000u,
  kStack = 0x00050000u,
  kStackBytes = 0x1000u,
  kNowhere = 0x00700000u, /* never mapped */
  kPrograms = 3000,
};

/* Every order two floats can be in, at kData + kFloatsAt. */
enum { kFloatsAt = 0x100u, kFloatCount = 9u };
static const uint32_t kFloats[kFloatCount] = {
    0u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x40000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0x7F800001u};

static uint8_t *g_guest;
static X86pMem g_mem;
static unsigned g_checks, g_failures, g_asked_nowhere;

static uint32_t next(uint64_t *s) {
  *s ^= *s << 13;
  *s ^= *s >> 7;
  *s ^= *s << 17;
  return (uint32_t)(*s >> 16);
}

static int readable(uint32_t eip, uint32_t bytes, void *user) {
  (void)user;
  g_asked_nowhere += eip >= kNowhere;
  return eip >= kCode && eip + bytes <= kCode + kCodeBytes;
}

static void put(uint32_t *at, const void *bytes, uint32_t n) {
  memcpy(g_guest + *at, bytes, n);
  *at += n;
}

static void put_transfer(uint32_t *at, const uint8_t *op, uint32_t n, uint32_t target) {
  put(at, op, n);
  const uint32_t relative = target - (*at + 4u);
  put(at, &relative, 4u);
}

/* EAX, ECX, EDX or EBX: the others hold the data, the stack and the count. */
static uint8_t reg(uint64_t *s) {
  return (uint8_t)(next(s) & 3u);
}

/* MOVSS xmm0, UCOMISS or COMISS xmm0, both of kFloats, and at times a Jcc over a
   MOV of a constant, which leaves the block from its middle. */
static void put_compare(uint32_t *at, uint64_t *s) {
  const uint8_t a = (uint8_t)(next(s) % kFloatCount * 4u), b = (uint8_t)(next(s) % kFloatCount * 4u);
  put(at, (const uint8_t[]){0xF3u, 0x0Fu, 0x10u, 0x86u, a, kFloatsAt >> 8, 0u, 0u}, 8u);
  put(at, (const uint8_t[]){0x0Fu, (uint8_t)(0x2Eu | (next(s) & 1u)), 0x86u, b, kFloatsAt >> 8, 0u, 0u}, 7u);
  if (next(s) & 1u) {
    put(at, (const uint8_t[]){(uint8_t)(0x70u | (next(s) & 15u)), 5u}, 2u);
    put(at, (const uint8_t[]){(uint8_t)(0xB8u | reg(s)), (uint8_t)next(s), 1u, 2u, 3u}, 5u);
  }
}

static void put_instruction(uint32_t *at, uint64_t *s) {
  /* ADD, OR, ADC, SBB, AND, SUB, XOR, CMP and TEST of two registers */
  static const uint8_t kTwo[] = {0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31, 0x39, 0x85};
  const uint8_t modrm = (uint8_t)(0xC0u | (reg(s) << 3) | reg(s));
  const uint8_t memory = (uint8_t)(0x46u | (reg(s) << 3)); /* [esi + disp8] */
  const uint8_t disp = (uint8_t)(next(s) & 0x7Cu);
  switch (next(s) % 12u) {
  case 0:
  case 1:
  case 2:
    put(at, (const uint8_t[]){kTwo[next(s) % sizeof kTwo], modrm}, 2u);
    return;
  case 3:
    put(at, (const uint8_t[]){kTwo[next(s) % sizeof kTwo], memory, disp}, 3u);
    return;
  case 4: /* INC or DEC */
    put(at, (const uint8_t[]){0xFFu, (uint8_t)(0xC0u | ((next(s) & 1u) << 3) | reg(s))}, 2u);
    return;
  case 5: /* INC or DEC in memory */
    put(at, (const uint8_t[]){0xFFu, (uint8_t)(0x46u | ((next(s) & 1u) << 3)), disp}, 3u);
    return;
  case 6: /* SHL, SHR or SAR by a constant, which may be 0, or by CL */
    if (next(s) & 1u) {
      put(at, (const uint8_t[]){0xC1u, (uint8_t)(0xE0u | ((next(s) & 1u) << 3) | reg(s)), next(s) & 7u}, 3u);
    } else {
      put(at, (const uint8_t[]){0xD3u, (uint8_t)(0xF8u | reg(s))}, 2u);
    }
    return;
  case 7: /* SETcc */
    put(at, (const uint8_t[]){0x0Fu, (uint8_t)(0x90u | (next(s) & 15u)), (uint8_t)(0xC0u | reg(s))}, 3u);
    return;
  case 8: /* CMOVcc */
    put(at, (const uint8_t[]){0x0Fu, (uint8_t)(0x40u | (next(s) & 15u)), modrm}, 3u);
    return;
  case 9:
    put_compare(at, s);
    return;
  case 10: /* LEA, which keeps them */
    put(at, (const uint8_t[]){0x8Du, memory, disp}, 3u);
    return;
  default: /* MOV to memory or from it */
    put(at, (const uint8_t[]){next(s) & 1u ? 0x89u : 0x8Bu, memory, disp}, 3u);
    return;
  }
}

/* Block 0 is the program's start; each ends in transfers to others, the last in
   the way out. EDI counts the blocks down, so that every program ends. */
static uint32_t put_program(uint64_t *s) {
  const uint32_t out = kCode + kBlocks * kBlockBytes;
  memset(g_guest + kCode, 0xCC, kCodeBytes);
  memcpy(g_guest + out, "\xEB\xFE", 2u); /* JMP to itself */
  for (uint32_t b = 0; b < kBlocks; b++) {
    uint32_t at = kCode + b * kBlockBytes;
    const uint32_t to = kCode + (next(s) % kBlocks) * kBlockBytes;
    const uint32_t or_to = kCode + (next(s) % kBlocks) * kBlockBytes;
    if (next(s) % 3u == 0u) {
      put(&at, (const uint8_t[]){0x4Fu}, 1u); /* DEC EDI */
      put_transfer(&at, (const uint8_t[]){0x0Fu, 0x88u}, 2u, out);
    } else {                                         /* the flags live through it */
      put(&at, (const uint8_t[]){0x9Cu, 0x4Fu}, 2u); /* PUSHFD; DEC EDI */
      put_transfer(&at, (const uint8_t[]){0x0Fu, 0x88u}, 2u, out);
      put(&at, (const uint8_t[]){0x9Du}, 1u); /* POPFD */
    }
    for (uint32_t n = next(s) % 6u; n != 0u; n--) {
      put_instruction(&at, s);
    }
    const uint8_t jcc[] = {0x0Fu, (uint8_t)(0x80u | (next(s) & 15u))};
    switch (next(s) % 6u) {
    case 0: /* a branch that is never taken, to nowhere: PF after XOR EDX, EDX is set */
      put(&at, (const uint8_t[]){0x31u, 0xD2u}, 2u);
      put_transfer(&at, (const uint8_t[]){0x0Fu, 0x8Bu}, 2u, kNowhere + (next(s) & 0xFFFFu));
      put_transfer(&at, (const uint8_t[]){0xE9u}, 1u, to);
      break;
    case 1: /* CALL, whose return address the next block may leave on the stack */
      put_transfer(&at, (const uint8_t[]){0xE8u}, 1u, to);
      break;
    case 2:
      put_transfer(&at, (const uint8_t[]){0xE9u}, 1u, to);
      break;
    case 3: /* round its own loop */
      put_transfer(&at, jcc, sizeof jcc, kCode + b * kBlockBytes);
      put_transfer(&at, (const uint8_t[]){0xE9u}, 1u, to);
      break;
    default:
      put_transfer(&at, jcc, sizeof jcc, to);
      put_transfer(&at, (const uint8_t[]){0xE9u}, 1u, or_to);
      break;
    }
  }
  return out;
}

static void seed(X86pCpu *cpu, uint64_t *s) {
  x86p_cpu_reset(cpu);
  for (unsigned r = 0; r < 4u; r++) {
    cpu->reg[r] = next(s);
  }
  cpu->reg[kX86pEsp] = kStack + kStackBytes - 64u;
  cpu->reg[kX86pEsi] = kData;
  cpu->reg[kX86pEdi] = 60u;
  cpu->eip = kCode;
}

static int run_one(X86pJitEngine *engine, uint64_t *s, unsigned program) {
  static uint8_t before[kDataBytes], data[kDataBytes];
  char reason[256] = {0};
  X86pCpu interpreted, translated;
  const uint32_t out = put_program(s);
  for (uint32_t i = 0; i < kDataBytes; i++) {
    g_guest[kData + i] = (uint8_t)next(s);
  }
  memcpy(g_guest + kData + kFloatsAt, kFloats, sizeof kFloats);
  memset(g_guest + kStack, 0, kStackBytes);
  memcpy(before, g_guest + kData, kDataBytes);
  seed(&interpreted, s);
  translated = interpreted;
  while (interpreted.eip != out) {
    if (x86p_step(&interpreted, &g_mem, NULL) != kX86pStepOk) {
      printf("FAIL program %u: the interpreter stopped at %08X\n", program, interpreted.eip);
      return 0;
    }
  }
  memcpy(data, g_guest + kData, kDataBytes);
  memcpy(g_guest + kData, before, kDataBytes);
  memset(g_guest + kStack, 0, kStackBytes);
  if (!x86p_jit_engine_invalidate_all(engine, reason, sizeof reason)) {
    printf("FAIL program %u: %s\n", program, reason);
    return 0;
  }
  do {
    const X86pJitRunStatus status = x86p_jit_engine_run(engine, &translated, NULL, 256u, reason, sizeof reason);
    if (status != kX86pRunBudget) {
      printf("FAIL program %u: %s at %08X: %s\n", program, x86p_jit_run_status_name(status), translated.eip, reason);
      return 0;
    }
  } while (translated.eip != out);
  if (memcmp(translated.reg, interpreted.reg, sizeof translated.reg) != 0 ||
      memcmp(data, g_guest + kData, kDataBytes) != 0) {
    printf("FAIL program %u: registers or memory differ\n", program);
    return 0;
  }
  return 1;
}

int main(void) {
  const size_t guard = 0x10000u, space = (size_t)1 << 32;
  char reason[256] = {0};
  uint64_t s = 0xF1A6F10Dull;
  uint8_t *at = mmap(NULL, space + 2u * guard, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (at == MAP_FAILED || !x86p_jit_available()) {
    printf("SKIP: no whole-space mapping or no JIT\n");
    return 77;
  }
  g_guest = at + guard;
  if (mprotect(g_guest + kCode, kCodeBytes, PROT_READ | PROT_WRITE) != 0 ||
      mprotect(g_guest + kData, kDataBytes, PROT_READ | PROT_WRITE) != 0 ||
      mprotect(g_guest + kStack, kStackBytes, PROT_READ | PROT_WRITE) != 0) {
    printf("SKIP: no guest memory\n");
    return 77;
  }
  g_mem = (X86pMem){.host = g_guest, .lo = 0u, .size = UINT32_MAX, .guard_above = guard, .edge_guard = guard};
  X86pJitEngine *engine = x86p_jit_engine_create(&g_mem, (size_t)8 << 20, 1024u, reason, sizeof reason);
  const X86pJitFlagFlow flow = {readable, NULL};
  if (!engine || !x86p_jit_engine_set_flag_flow(engine, &flow, reason, sizeof reason)) {
    printf("FAIL no engine: %s\n", reason);
    return 1;
  }
  for (unsigned program = 0; program < kPrograms && g_failures < 10u; program++) {
    g_checks++;
    g_failures += !run_one(engine, &s, program);
  }
  g_checks++;
  if (x86p_jit_engine_set_flag_flow(engine, &flow, reason, sizeof reason)) {
    g_failures++;
    printf("FAIL accepted after the first translation\n");
  }
#if defined(__aarch64__)
  g_checks++;
  if (g_asked_nowhere == 0u) {
    g_failures++;
    printf("FAIL no scan met a target that is not mapped\n");
  }
#endif
  x86p_jit_engine_destroy(engine);
  printf("%u checks, %u failed; %u scans met an unmapped target\n", g_checks, g_failures, g_asked_nowhere);
  return g_failures != 0u;
}
