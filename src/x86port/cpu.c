#include "cpuid.h"
/* cpu.c -- see cpu.h for the two traps this file exists to get right. */
#include "alu.h"
#include "bit_ops.h"
#include "cpu.h"
#include "diagnostic.h"

#include <string.h>

void x86p_cpu_reset(X86pCpu *cpu) {
  if (!cpu) {
    return;
  }
  memset(cpu, 0, sizeof *cpu);
  /* An all-zero FPU is a stack whose registers are all tagged VALID and whose
     control word selects single precision -- neither of which is the state a
     process starts in. The FPU owns its own reset. */
  x86p_x87_reset(&cpu->x87);
}

/* ---- registers ---------------------------------------------------------- */

/*
 * Byte registers 4-7 are the HIGH bytes of EAX..EBX, not registers 4-7. This
 * is the single most consequential three-line function in the file: getting it
 * wrong reads a stack pointer where the guest asked for a character, and it
 * looks correct.
 */
int x86p_byte_reg(int index, int *shift) {
  if (index < 4) {
    *shift = 0;
    return index;
  }
  *shift = 8;
  return index - 4;
}

uint32_t x86p_reg_read(const X86pCpu *cpu, int index, int w) {
  if (!cpu || index < 0) {
    return 0;
  }
  if (w == 1) {
    int shift;
    int r;
    if (index >= 8) {
      return 0;
    }
    r = x86p_byte_reg(index, &shift);
    return (cpu->reg[r] >> shift) & 0xFFu;
  }
  if (index >= (int)kX86pRegCount) {
    return 0;
  }
  if (w == 2) {
    return cpu->reg[index] & 0xFFFFu;
  }
  if (w == 4) {
    return cpu->reg[index];
  }
  x86p_diagnostic_fatalf("cpu", "x86p_reg_read: width %d is not 1, 2 or 4", w);
}

void x86p_reg_write(X86pCpu *cpu, int index, int w, uint32_t value) {
  if (!cpu || index < 0) {
    return;
  }
  if (w == 1) {
    int shift, r;
    if (index >= 8) {
      return;
    }
    r = x86p_byte_reg(index, &shift);
    /* PRESERVES the other 24 bits. Writing the whole register here is the most
       natural mistake in an interpreter, looks right at every call site, and
       corrupts a value the guest is still using. */
    cpu->reg[r] = (cpu->reg[r] & ~(0xFFu << shift)) | ((value & 0xFFu) << shift);
    return;
  }
  if (index >= (int)kX86pRegCount) {
    return;
  }
  if (w == 2) {
    /* Likewise: MOV AX, 0 leaves the top half of EAX alone. */
    cpu->reg[index] = (cpu->reg[index] & 0xFFFF0000u) | (value & 0xFFFFu);
    return;
  }
  if (w == 4) {
    cpu->reg[index] = value;
    return;
  }
  x86p_diagnostic_fatalf("cpu", "x86p_reg_write: width %d is not 1, 2 or 4", w);
}

const char *x86p_reg_name(int index, int w) {
  static const char *k8[] = {"AL", "CL", "DL", "BL", "AH", "CH", "DH", "BH"};
  static const char *k16[] = {"AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI"};
  static const char *k32[] = {"EAX", "ECX", "EDX", "EBX", "ESP", "EBP", "ESI", "EDI"};
  if (index < 0 || index >= 8) {
    return "?";
  }
  switch (w) {
  case 1:
    return k8[index];
  case 2:
    return k16[index];
  case 4:
    return k32[index];
  default:
    return "?";
  }
}

/* ---- stack -------------------------------------------------------------- */

int x86p_push32(X86pCpu *cpu, const X86pMem *m, uint32_t value) {
  uint32_t esp;
  if (!cpu) {
    return 0;
  }
  esp = cpu->reg[kX86pEsp] - 4u;
  /* The store is attempted BEFORE ESP moves, so a faulting push leaves the
     stack pointer where it was rather than past a value it never stored --
     which would corrupt every subsequent frame while the fault report blamed
     the address. */
  if (!x86p_mem_write(m, esp, 4, value)) {
    return 0;
  }
  cpu->reg[kX86pEsp] = esp;
  return 1;
}

int x86p_pop32(X86pCpu *cpu, const X86pMem *m, uint32_t *out) {
  uint32_t v;
  if (!cpu || !out) {
    return 0;
  }
  if (!x86p_mem_read(m, cpu->reg[kX86pEsp], 4, &v)) {
    return 0;
  }
  cpu->reg[kX86pEsp] += 4u;
  *out = v;
  return 1;
}

void x86p_cpu_sahf(X86pCpu *cpu) {
  const uint32_t ah = x86p_reg_read(cpu, kX86pEax, 2) >> 8;
  const uint32_t keep = x86p_eflags(&cpu->flags) & ~UINT32_C(0xFF);
  x86p_flags_set_explicit(&cpu->flags, keep | (ah & 0xD5u) | 0x02u);
}

void x86p_cpu_lahf(X86pCpu *cpu) {
  const uint32_t f = x86p_eflags(&cpu->flags);
  const uint32_t ax = x86p_reg_read(cpu, kX86pEax, 2);
  x86p_reg_write(cpu, kX86pEax, 2, (ax & 0xFFu) | (((f & 0xD5u) | 0x02u) << 8));
}

void x86p_cpu_cpuid(X86pCpu *cpu) {
  X86pCpuidResult r;
  x86p_cpuid(cpu->reg[kX86pEax], cpu->reg[kX86pEcx], &r);
  cpu->reg[kX86pEax] = r.eax;
  cpu->reg[kX86pEbx] = r.ebx;
  cpu->reg[kX86pEcx] = r.ecx;
  cpu->reg[kX86pEdx] = r.edx;
}

void x86p_cpu_rdtsc(X86pCpu *cpu) {
  const uint64_t value = x86p_rdtsc_next(&cpu->tsc);
  cpu->reg[kX86pEax] = (uint32_t)value;
  cpu->reg[kX86pEdx] = (uint32_t)(value >> 32);
}

void x86p_cpu_double_shift32(X86pCpu *cpu, void *destination, uint32_t source, uint32_t count, uint32_t left) {
  uint32_t value, result, flags = x86p_eflags(&cpu->flags);
  int defined;
  memcpy(&value, destination, sizeof value);
  if (x86p_double_shift((int)left, value, source, count, 4, &result, &flags, &defined)) {
    memcpy(destination, &result, sizeof result);
    x86p_flags_set_explicit(&cpu->flags, flags);
  }
  /* Every masked count is defined for the admitted 32-bit operand width. */
}

void x86p_cpu_bit(X86pCpu *cpu, void *destination, uint32_t bit, uint32_t operation, uint32_t width) {
  uint32_t value = 0u, flags = x86p_eflags(&cpu->flags);
  memcpy(&value, destination, width);
  const uint32_t result = x86p_bit_apply((X86pBitOp)operation, value, bit & (width * 8u - 1u), &flags);
  if (operation != (uint32_t)kX86pBitTest) {
    memcpy(destination, &result, width);
  }
  x86p_flags_set_explicit(&cpu->flags, flags);
}

uint32_t x86p_cpu_eflags(const X86pCpu *cpu) {
  return x86p_eflags(&cpu->flags) | (cpu->df ? X86P_DF : 0u) | cpu->user_system_flags;
}

void x86p_cpu_set_eflags(X86pCpu *cpu, uint32_t eflags) {
  x86p_flags_set_explicit(&cpu->flags, eflags);
  cpu->df = (eflags & X86P_DF) ? 1u : 0u;
  cpu->user_system_flags = eflags & X86P_USER_SYSTEM_FLAGS;
}

void x86p_cpu_bit_scan(X86pCpu *cpu, uint32_t reg, uint32_t source, uint32_t reverse, uint32_t width) {
  uint32_t flags = x86p_eflags(&cpu->flags);
  const uint32_t old = x86p_reg_read(cpu, (int)reg, (int)width);
  x86p_reg_write(cpu, (int)reg, (int)width, x86p_bit_scan((int)reverse, source, (int)width, old, &flags));
  x86p_flags_set_explicit(&cpu->flags, flags);
}

/*
 * x86 performs a locked operation at any alignment; AArch64 raises an
 * alignment fault for one that is not naturally aligned. There, an operand
 * inside one aligned quadword is exchanged through that quadword, so it stays
 * atomic against every other access. One that straddles two quadwords has no
 * host atomic: it takes a process-wide lock, which holds against the other
 * straddling operations alone.
 */
#if defined(__aarch64__) || defined(_M_ARM64)
static int is_misaligned(const void *destination, uint32_t width) {
  return ((uintptr_t)destination & (width - 1u)) != 0u;
}

/* Stores `desired` if the operand holds *seen, else reports what it holds. */
static int misaligned_compare_exchange(void *destination, uint64_t *seen, uint64_t desired, uint32_t width) {
  static char straddle_lock;
  const uint32_t offset = (uint32_t)((uintptr_t)destination & 7u);
  if (offset + width > 8u) {
    uint64_t held = 0u;
    while (__atomic_test_and_set(&straddle_lock, __ATOMIC_ACQUIRE)) {
    }
    memcpy(&held, destination, width);
    const int equal = held == *seen;
    if (equal) {
      memcpy(destination, &desired, width);
    }
    __atomic_clear(&straddle_lock, __ATOMIC_RELEASE);
    *seen = held;
    return equal;
  }
  /* A misaligned operand inside a quadword is narrower than it. */
  uint64_t *quad = (uint64_t *)((uint8_t *)destination - offset);
  const uint32_t shift = offset * 8u;
  const uint64_t mask = ((UINT64_C(1) << (width * 8u)) - 1u) << shift;
  uint64_t whole = __atomic_load_n(quad, __ATOMIC_SEQ_CST);
  for (;;) {
    const uint64_t held = (whole & mask) >> shift;
    if (held != *seen) {
      *seen = held;
      return 0;
    }
    const uint64_t next = (whole & ~mask) | ((desired << shift) & mask);
    if (__atomic_compare_exchange_n(quad, &whole, next, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
      return 1;
    }
  }
}
#else
static int is_misaligned(const void *destination, uint32_t width) {
  (void)destination;
  (void)width;
  return 0;
}

static int misaligned_compare_exchange(void *destination, uint64_t *seen, uint64_t desired, uint32_t width) {
  (void)destination;
  (void)seen;
  (void)desired;
  (void)width;
  return 0;
}
#endif

static uint32_t atomic_fetch_add_w(void *destination, uint32_t addend, uint32_t width) {
  if (is_misaligned(destination, width)) {
    const uint64_t mask = (UINT64_C(1) << (width * 8u)) - 1u;
    uint64_t seen = 0u;
    while (!misaligned_compare_exchange(destination, &seen, (seen + addend) & mask, width)) {
    }
    return (uint32_t)seen;
  }
  switch (width) {
  case 1:
    return __atomic_fetch_add((uint8_t *)destination, (uint8_t)addend, __ATOMIC_SEQ_CST);
  case 2:
    return __atomic_fetch_add((uint16_t *)destination, (uint16_t)addend, __ATOMIC_SEQ_CST);
  default:
    return __atomic_fetch_add((uint32_t *)destination, addend, __ATOMIC_SEQ_CST);
  }
}

/* Returns the destination's value before the operation; it is `expected` on success. */
static uint32_t atomic_compare_exchange_w(void *destination, uint32_t expected, uint32_t desired, uint32_t width) {
  if (is_misaligned(destination, width)) {
    uint64_t seen = expected;
    (void)misaligned_compare_exchange(destination, &seen, desired, width);
    return (uint32_t)seen;
  }
  switch (width) {
  case 1: {
    uint8_t seen = (uint8_t)expected;
    (void)__atomic_compare_exchange_n(
        (uint8_t *)destination, &seen, (uint8_t)desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return seen;
  }
  case 2: {
    uint16_t seen = (uint16_t)expected;
    (void)__atomic_compare_exchange_n(
        (uint16_t *)destination, &seen, (uint16_t)desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return seen;
  }
  default: {
    uint32_t seen = expected;
    (void)__atomic_compare_exchange_n((uint32_t *)destination, &seen, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return seen;
  }
  }
}

void x86p_cpu_xadd(X86pCpu *cpu, void *destination, uint32_t source, uint32_t width) {
  const uint32_t addend = x86p_reg_read(cpu, (int)source, (int)width);
  const uint32_t old = atomic_fetch_add_w(destination, addend, width);
  (void)x86p_alu(kX86pAluAdd, old, addend, (int)width, &cpu->flags);
  x86p_reg_write(cpu, (int)source, (int)width, old);
}

void x86p_cpu_cmpxchg(X86pCpu *cpu, void *destination, uint32_t source, uint32_t width) {
  const uint32_t accumulator = x86p_reg_read(cpu, kX86pEax, (int)width);
  const uint32_t desired = x86p_reg_read(cpu, (int)source, (int)width);
  const uint32_t old = atomic_compare_exchange_w(destination, accumulator, desired, width);
  (void)x86p_alu(kX86pAluCmp, accumulator, old, (int)width, &cpu->flags);
  if (old != accumulator) {
    x86p_reg_write(cpu, kX86pEax, (int)width, old);
  }
}

void x86p_cpu_locked(X86pCpu *cpu, void *destination, uint32_t value, uint32_t operation, uint32_t width) {
  const uint32_t mask = width == 4u ? UINT32_MAX : (1u << (width * 8u)) - 1u;
  const uint32_t which = operation & 0xFFu;
  const X86pFlags before = cpu->flags;
  uint32_t old = 0u;
  memcpy(&old, destination, width);
  for (;;) {
    uint32_t desired;
    cpu->flags = before;
    switch (operation & ~0xFFu) {
    case X86P_LOCKED_ALU:
      desired = x86p_alu((X86pAluOp)which, old, value & mask, (int)width, &cpu->flags);
      break;
    case X86P_LOCKED_UNARY:
      desired = x86p_alu_unary((X86pAluUnOp)which, old, (int)width, &cpu->flags);
      break;
    case X86P_LOCKED_BIT: {
      uint32_t flags = x86p_eflags(&cpu->flags);
      desired = x86p_bit_apply((X86pBitOp)which, old, value & (width * 8u - 1u), &flags);
      x86p_flags_set_explicit(&cpu->flags, flags);
      break;
    }
    default:
      desired = x86p_reg_read(cpu, (int)value, (int)width);
      break;
    }
    const uint32_t seen = atomic_compare_exchange_w(destination, old, desired & mask, width);
    if (seen == old) {
      break;
    }
    old = seen;
  }
  if (operation == X86P_LOCKED_XCHG) {
    x86p_reg_write(cpu, (int)value, (int)width, old);
  }
}

void x86p_cpu_cmpxchg8b(X86pCpu *cpu, void *destination) {
  uint64_t seen = ((uint64_t)cpu->reg[kX86pEdx] << 32) | cpu->reg[kX86pEax];
  const uint64_t desired = ((uint64_t)cpu->reg[kX86pEcx] << 32) | cpu->reg[kX86pEbx];
  const int equal =
      is_misaligned(destination, 8u)
          ? misaligned_compare_exchange(destination, &seen, desired, 8u)
          : __atomic_compare_exchange_n((uint64_t *)destination, &seen, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  uint32_t flags = x86p_eflags(&cpu->flags) & ~X86P_ZF;
  if (equal) {
    flags |= X86P_ZF;
  } else {
    cpu->reg[kX86pEax] = (uint32_t)seen;
    cpu->reg[kX86pEdx] = (uint32_t)(seen >> 32);
  }
  x86p_flags_set_explicit(&cpu->flags, flags);
}

/* LOOP preserves flags and the upper half of ECX for address-size 16. */
int x86p_cpu_loop(X86pCpu *cpu, uint32_t width, int zf_condition) {
  const uint32_t mask = width == 16 ? 0xFFFFu : UINT32_MAX;
  const uint32_t old = cpu->reg[kX86pEcx];
  const uint32_t count = (old - 1u) & mask;
  cpu->reg[kX86pEcx] = (old & ~mask) | count;
  return count != 0 &&
         (zf_condition == 0 || (zf_condition > 0 ? x86p_flag_zf(&cpu->flags) : !x86p_flag_zf(&cpu->flags)));
}
