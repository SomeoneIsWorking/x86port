/* Host addresses kept in host registers from one access to the next: straight
   programs that read and write through EBX, EBP, ESI and EDI, change those
   registers in every way an instruction can between accesses, and pass through
   helper calls on the way, end with the registers, XMM and memory the
   interpreter gives them. */
#include "exec.h"
#include "jit_engine.h"
#include "jit_x64.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

enum {
  kCode = 0x00020000u,
  kCodeBytes = 0x1000u,
  kData = 0x00040000u,
  kDataBytes = 0x10000u,
  kPointers = kData, /* a table of kPointerCount addresses inside the data */
  kPointerCount = 16u,
  kStack = 0x00060000u,
  kStackBytes = 0x1000u,
  kPrograms = 4000,
  kInstructions = 60,
};

static uint8_t *g_guest;
static X86pMem g_mem;

static uint32_t next(uint64_t *s) {
  *s ^= *s << 13;
  *s ^= *s >> 7;
  *s ^= *s << 17;
  return (uint32_t)(*s >> 16);
}

static void put(uint32_t *at, const void *bytes, uint32_t n) {
  memcpy(g_guest + *at, bytes, n);
  *at += n;
}

/* EAX, ECX or EDX: they hold values, the other four hold addresses. */
static uint8_t value_reg(uint64_t *s) {
  return (uint8_t)(next(s) % 3u);
}

static uint8_t pointer_reg(uint64_t *s) {
  static const uint8_t kRegs[] = {kX86pEbx, kX86pEbp, kX86pEsi, kX86pEdi};
  return kRegs[next(s) & 3u];
}

static uint32_t inside(uint64_t *s) {
  return kData + 0x5000u + next(s) % 0x6000u;
}

/* The opcode, then `reg` and [pointer + displacement], in both sizes of one. */
static void put_access(uint32_t *at, uint64_t *s, const uint8_t *op, uint32_t n, uint8_t reg) {
  const uint8_t pointer = pointer_reg(s);
  put(at, op, n);
  if (next(s) & 3u) {
    put(at, (const uint8_t[]){(uint8_t)(0x40u | (reg << 3) | pointer), (uint8_t)next(s)}, 2u);
  } else {
    const int32_t disp = (int32_t)(next(s) & 0x3FFFu) - 0x2000;
    put(at, (const uint8_t[]){(uint8_t)(0x80u | (reg << 3) | pointer)}, 1u);
    put(at, &disp, 4u);
  }
}

static void put_memory(uint32_t *at, uint64_t *s) {
  static const uint8_t kWhole[] = {0x8Bu, 0x89u, 0x03u, 0x01u, 0x33u, 0x31u, 0x3Bu, 0x88u, 0x8Au, 0x87u};
  static const uint8_t kScalar[] = {0x10u, 0x11u, 0x58u, 0x59u, 0x5Cu, 0x5Eu, 0x51u};
  switch (next(s) % 8u) {
  case 0: /* MOVUPS */
    put_access(at, s, (const uint8_t[]){0x0Fu, (uint8_t)(0x10u | (next(s) & 1u))}, 2u, (uint8_t)(next(s) & 7u));
    return;
  case 1: /* a scalar SSE form, whose NaN takes the way through a helper */
  case 2:
    put_access(at, s, (const uint8_t[]){0xF3u, 0x0Fu, kScalar[next(s) % sizeof kScalar]}, 3u, (uint8_t)(next(s) & 7u));
    return;
  case 3: /* FILD, FISTP: they leave the register stack as it was */
    put_access(at, s, (const uint8_t[]){0xDBu}, 1u, 0u);
    put_access(at, s, (const uint8_t[]){0xDBu}, 1u, 3u);
    return;
  case 4: /* MOV and ADD of 16 bits */
    put_access(at, s, (const uint8_t[]){0x66u, next(s) & 1u ? 0x89u : 0x03u}, 2u, value_reg(s));
    return;
  default:
    put_access(at, s, &kWhole[next(s) % sizeof kWhole], 1u, value_reg(s));
    return;
  }
}

/* A pointer gets another address inside the data. */
static void put_change(uint32_t *at, uint64_t *s) {
  const uint8_t p = pointer_reg(s), q = pointer_reg(s), small = (uint8_t)(next(s) % 100u);
  const uint32_t address = inside(s), slot = kPointers + (next(s) % kPointerCount) * 4u;
  switch (next(s) % 17u) {
  case 0: /* ADD or SUB */
    put(at, (const uint8_t[]){0x83u, (uint8_t)((next(s) & 1u ? 0xC0u : 0xE8u) | p), small}, 3u);
    return;
  case 1: /* LEA of its own register or of another */
    put(at, (const uint8_t[]){0x8Du, (uint8_t)(0x40u | (p << 3) | q), small}, 3u);
    return;
  case 2:
    put(at, (const uint8_t[]){0x89u, (uint8_t)(0xC0u | (q << 3) | p)}, 2u);
    return;
  case 3: /* XCHG */
    put(at, (const uint8_t[]){0x87u, (uint8_t)(0xC0u | (q << 3) | p)}, 2u);
    return;
  case 4:
    put(at, (const uint8_t[]){(uint8_t)(0xB8u | p)}, 1u);
    put(at, &address, 4u);
    return;
  case 5:
    put(at, (const uint8_t[]){0x8Bu, (uint8_t)(0x05u | (p << 3))}, 2u);
    put(at, &slot, 4u);
    return;
  case 6:
    put(at, (const uint8_t[]){(uint8_t)(0x50u | q), (uint8_t)(0x58u | p)}, 2u);
    return;
  case 7: /* INC or DEC */
    put(at, (const uint8_t[]){(uint8_t)(0x40u | ((next(s) & 1u) << 3) | p)}, 1u);
    return;
  case 8: /* MOV of its low 16 bits */
    put(at, (const uint8_t[]){0x66u, (uint8_t)(0xB8u | p)}, 2u);
    put(at, &address, 2u);
    return;
  case 9: /* MOV BL */
    put(at, (const uint8_t[]){0xB3u, small}, 2u);
    return;
  case 10: /* CMOVcc */
    put(at, (const uint8_t[]){0x0Fu, (uint8_t)(0x40u | (next(s) & 15u)), (uint8_t)(0xC0u | (p << 3) | q)}, 3u);
    return;
  case 11: /* BSWAP and back */
    put(at, (const uint8_t[]){0x0Fu, (uint8_t)(0xC8u | p), 0x0Fu, (uint8_t)(0xC8u | p)}, 4u);
    return;
  case 12: /* LODSD, STOSD or MOVSD */
    put(at, (const uint8_t[]){(uint8_t)("\xAD\xAB\xA5"[next(s) % 3u])}, 1u);
    return;
  case 13: /* REP MOVSD of a few */
    put(at, (const uint8_t[]){0xB9u, (uint8_t)(small & 7u), 0u, 0u, 0u, 0xF3u, 0xA5u}, 7u);
    return;
  case 14: /* MOVD from XMM7, loaded from the table */
    put(at, (const uint8_t[]){0x66u, 0x0Fu, 0x6Eu, 0x3Du}, 4u);
    put(at, &slot, 4u);
    put(at, (const uint8_t[]){0x66u, 0x0Fu, 0x7Eu, (uint8_t)(0xC0u | (7u << 3) | p)}, 4u);
    return;
  case 15: /* IMUL by 1 */
    put(at, (const uint8_t[]){0x6Bu, (uint8_t)(0xC0u | (p << 3) | q), 1u}, 3u);
    return;
  default: /* CPUID, whose EBX is no address; then one again */
    put(at, (const uint8_t[]){0x31u, 0xC0u, 0x0Fu, 0xA2u, 0xBBu}, 5u);
    put(at, &address, 4u);
    return;
  }
}

static uint32_t put_program(uint64_t *s) {
  uint32_t at = kCode;
  memset(g_guest + kCode, 0xCC, kCodeBytes);
  for (unsigned i = 0; i < kInstructions; i++) {
    if (next(s) % 3u) {
      put_memory(&at, s);
    } else {
      put_change(&at, s);
    }
  }
  put(&at, (const uint8_t[]){0xE9u, 0u, 0u, 0u, 0u}, 5u);
  memcpy(g_guest + at, "\xEB\xFE", 2u); /* JMP to itself */
  return at;
}

static void put_data(uint64_t *s) {
  for (uint32_t i = 0; i < kDataBytes; i += 4u) {
    const uint32_t word = next(s) & 3u ? 0x3F000000u + (next(s) & 0xFFFFFFu) : next(s);
    memcpy(g_guest + kData + i, &word, 4u);
  }
  for (uint32_t i = 0; i < kPointerCount; i++) {
    const uint32_t address = inside(s);
    memcpy(g_guest + kPointers + i * 4u, &address, 4u);
  }
}

static int run_one(X86pJitEngine *engine, uint64_t *s, unsigned program) {
  static uint8_t before[kDataBytes], data[kDataBytes];
  char reason[256] = {0};
  X86pCpu interpreted, translated;
  const uint32_t out = put_program(s);
  put_data(s);
  memcpy(before, g_guest + kData, kDataBytes);
  memset(g_guest + kStack, 0, kStackBytes);
  x86p_cpu_reset(&interpreted);
  for (unsigned r = 0; r < 8u; r++) {
    interpreted.reg[r] = r < 3u ? next(s) : inside(s);
  }
  interpreted.reg[kX86pEsp] = kStack + kStackBytes - 64u;
  interpreted.eip = kCode;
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
      memcmp(translated.xmm, interpreted.xmm, sizeof translated.xmm) != 0 ||
      memcmp(data, g_guest + kData, kDataBytes) != 0) {
    printf("FAIL program %u: registers, XMM or memory differ\n", program);
    return 0;
  }
  return 1;
}

int main(void) {
  const size_t guard = 0x10000u, space = (size_t)1 << 32;
  char reason[256] = {0};
  unsigned failures = 0, program = 0;
  uint64_t s = 0xBA5E5EEDull;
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
  if (!engine) {
    printf("FAIL no engine: %s\n", reason);
    return 1;
  }
  for (; program < kPrograms && failures < 10u; program++) {
    failures += !run_one(engine, &s, program);
  }
  x86p_jit_engine_destroy(engine);
  printf("%u programs, %u failed\n", program, failures);
  return failures != 0u;
}
