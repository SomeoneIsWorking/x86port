/*
 * test_jit_x64_deferred -- deferred register write-back against the
 * interpreter (jit_x64_internal.h, DEFERRED WRITE-BACK).
 *
 * In a guarded whole-space mapping a block leaves guest register writes in
 * its cache registers and stores them at the next observation point. Every
 * program here mixes the instructions that defer (register moves and
 * arithmetic, PUSH and POP, packed and scalar SSE) with the ones that must
 * find X86pCpu exact: helpers that read guest registers from it (PUSHAD,
 * CPUID, DIV, a string move, RCL, an SSE helper, IMUL, an x87 form), the
 * lowerings that read one register's slot directly (MOVD, MOVQ, the scalar
 * conversions and compares, the narrow SSE stores), narrow GPR writes into a
 * dirty register, and the block's end through an unsupported instruction, a
 * JMP and a Jcc. Both engines run from the same state; registers, flags, XMM
 * registers and memory are compared. Under X86P_JIT_GPR_CHECK the block also
 * traps wherever memory disagrees with a cache register after a write-back.
 *
 * Two mappings must not defer at all: a whole-space span without a guard,
 * and a bounded span, whose faults reach the guest with exact state.
 *
 * The same mapping kind lets a flag record die across memory moves
 * (jit_flag_liveness.h), so the programs also read flags past loads, stores,
 * PUSH and POP, and the block's code is checked for the record it drops.
 */
#include "cpu.h"
#include "exec.h"
#include "jit_chain.h"
#include "jit_x64.h"
#include "jit_x64_harness.h"

#include <stddef.h>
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

/* The accessible bytes, clear of the space's ends as an edge guard promises. */
#define LOW_AT 0x10000u
#define LOW_BYTES 0x10000u
#define CODE_AT (LOW_AT + 0xE000u)
#define STACK_AT (LOW_AT + 0xD000u)
#define EBP_AT (LOW_AT + 0x8000u) /* MOV and SSE memory operands: [EBP - 0x80..0x7F] */
#define STRING_AT (LOW_AT + 0x9000u)
#define GUARD 0x10000u /* on both sides of the space */
/* Deferred writes and their measurements are the x64 backend's. The ARM64 one
   keeps the registers in host registers throughout, and runs the same programs,
   side exits and loops against the interpreter, cut to its block length. */
#if defined(__x86_64__) || defined(_M_X64)
#define X64_BACKEND 1
#define MAX_PROGRAM_INSNS 200u
#else
#define X64_BACKEND 0
#define MAX_PROGRAM_INSNS 124u
#endif

static uint8_t *g_space;
static uint8_t g_before[LOW_BYTES];
static uint8_t g_interp[LOW_BYTES];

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

/* The registers a program writes: every one but ESP and EBP. */
static unsigned gpr(uint64_t r) {
  static const unsigned kWritable[6] = {0u, 1u, 2u, 3u, 6u, 7u};
  return kWritable[r % 6u];
}

static void put(uint8_t *p, uint32_t *n, const uint8_t *bytes, uint32_t count) {
  memcpy(p + *n, bytes, count);
  *n += count;
}

/* How many forward branches the program may still hold: they do not end a
   chaining translation's block (jit_x64_internal.h, SIDE EXITS). */
static unsigned g_side_exits;

/* A dword operation a branch after it can test on the host's flags, or whose
   record it must read. */
static void put_flag_writer(uint8_t *p, uint32_t *n, uint64_t r) {
  static const uint8_t kRegReg[] = {0x39u, 0x85u, 0x01u, 0x29u, 0x21u, 0x31u, 0x09u};
  const unsigned d = gpr(r >> 8), s = gpr(r >> 12);
  const uint8_t mem = (uint8_t)(0x45u | (s << 3)), disp = (uint8_t)((r >> 16) & 0xFCu);
  switch (r % 8u) {
  case 0: /* INC or DEC r32 */
    put(p, n, (const uint8_t[]){(uint8_t)(((r >> 24) & 1u ? 0x40u : 0x48u) + d)}, 1u);
    break;
  case 1: /* ADD, OR, ADC, SBB, AND, SUB, XOR, CMP r32, imm8 */
    put(p, n, (const uint8_t[]){0x83u, (uint8_t)(0xC0u | ((r >> 24) & 7u) << 3 | d), (uint8_t)(r >> 32)}, 3u);
    break;
  case 2: /* CMP or TEST [EBP + disp8], r32 ; CMP r32, [EBP + disp8] */
    put(p, n, (const uint8_t[]){(r >> 24) & 1u ? 0x39u : (r >> 25) & 1u ? 0x85u : 0x3Bu, mem, disp}, 3u);
    break;
  case 3: /* CMP dword [EBP + disp8], imm8 */
    put(p, n, (const uint8_t[]){0x83u, 0x7Du, disp, (uint8_t)(r >> 32)}, 4u);
    break;
  case 4: /* TEST r32, imm32 */
    put(p, n, (const uint8_t[]){0xF7u, (uint8_t)(0xC0u | d), 0u, 0u, 0u, 0u}, 6u);
    put_u32(p + *n - 4u, (uint32_t)(r >> 24));
    break;
  default:
    put(p, n, (const uint8_t[]){kRegReg[(r >> 24) % sizeof kRegReg], (uint8_t)(0xC0u | (s << 3) | d)}, 2u);
    break;
  }
}

/* One instruction or short group at p + *n; returns its instruction count. */
static unsigned put_form(uint8_t *p, uint32_t *n, uint64_t r) {
  static const uint8_t kAlu[] = {0x01u, 0x29u, 0x31u, 0x21u, 0x09u, 0x39u, 0x85u};
  static const uint8_t kPacked[] = {0x58u, 0x59u, 0x5Cu, 0x57u, 0x54u, 0x56u};
  static const uint8_t kInteger[] = {0xFEu, 0xEFu, 0xFAu};
  static const uint8_t kScalar[] = {0x10u, 0x58u, 0x59u};
  static const uint8_t kNarrowStore[][2] = {{0xF3u, 0x11u}, {0x00u, 0x13u}, {0x00u, 0x17u}};
  const unsigned d = gpr(r >> 8), s = gpr(r >> 12);
  const unsigned xd = (unsigned)(r >> 16) & 7u, xs = (unsigned)(r >> 19) & 7u;
  const uint8_t imm = (uint8_t)(r >> 24);
  const uint8_t rr = (uint8_t)(0xC0u | (s << 3) | d);
  const uint8_t xx = (uint8_t)(0xC0u | (xd << 3) | xs);
  const uint8_t disp = (uint8_t)((r >> 32) & 0xF0u);
  uint32_t k = *n;
  if (g_side_exits != 0u && (r >> 60) == 3u) { /* JMP over bytes that are no instruction */
    const unsigned over = 2u + ((unsigned)(r >> 24) & 7u);
    p[k++] = 0xEBu;
    p[k++] = (uint8_t)over;
    for (unsigned i = 0; i < over; i += 2u) {
      memcpy(p + k + i, "\x0F\xFF", 2u);
    }
    *n = k + over;
    return 1u;
  }
  if (g_side_exits != 0u && (r >> 60) < 3u) { /* a flag writer or nothing ; Jcc +disp ; CMP or nothing */
    unsigned count = 1u;
    if ((r >> 48) & 1u) {
      put_flag_writer(p, &k, r >> 8);
      count++;
    }
    g_side_exits--;
    p[k++] = (uint8_t)(0x70u + ((r >> 49) & 15u));
    p[k++] = (uint8_t)(((r >> 24) & 0x7Fu) | 1u); /* never the next instruction */
    if ((r >> 53) & 1u) {                         /* no flag outlives the branch where it is not taken */
      p[k++] = 0x39u;
      p[k++] = rr;
      count++;
    }
    *n = k;
    return count;
  }
  switch ((r >> 40) % 55u) {
  case 0: /* MOV r32, imm32 */
    p[k++] = (uint8_t)(0xB8u + d);
    put_u32(p + k, (uint32_t)(r >> 3));
    k += 4u;
    break;
  case 1: /* MOV r32, r32 */
    p[k++] = 0x89u;
    p[k++] = rr;
    break;
  case 2:
  case 3: /* ADD, SUB, XOR, AND, OR, CMP, TEST r32, r32 */
    p[k++] = kAlu[(r >> 48) % sizeof kAlu];
    p[k++] = rr;
    break;
  case 4: /* LEA d, [s + s2*4 + disp8] */
    p[k++] = 0x8Du;
    p[k++] = (uint8_t)(0x44u | (d << 3));
    p[k++] = (uint8_t)((2u << 6) | (gpr(r >> 50) << 3) | s);
    p[k++] = imm;
    break;
  case 5: /* INC or DEC r32 */
    p[k++] = (uint8_t)(((r >> 48) & 1u ? 0x40u : 0x48u) + d);
    break;
  case 6: /* NEG or NOT r32 */
    p[k++] = 0xF7u;
    p[k++] = (uint8_t)(0xC0u | (((r >> 48) & 1u ? 3u : 2u) << 3) | d);
    break;
  case 7: /* XCHG r32, r32 */
    p[k++] = 0x87u;
    p[k++] = rr;
    break;
  case 8: /* PUSH s ; POP d */
    p[k++] = (uint8_t)(0x50u + s);
    p[k++] = (uint8_t)(0x58u + d);
    *n = k;
    return 2u;
  case 9: /* BSWAP, or MOVZX r32, r8 */
    p[k++] = 0x0Fu;
    if ((r >> 48) & 1u) {
      p[k++] = (uint8_t)(0xC8u + d);
    } else {
      p[k++] = 0xB6u;
      p[k++] = (uint8_t)(0xC0u | (d << 3) | ((r >> 50) & 7u));
    }
    break;
  case 10: /* MOV [EBP + disp8], r32 or MOV r32, [EBP + disp8], or at a constant address */
    p[k++] = (r >> 48) & 1u ? 0x89u : 0x8Bu;
    if ((r >> 49) & 1u) {
      p[k++] = (uint8_t)(0x05u | (d << 3));
      put_u32(p + k, EBP_AT + disp);
      k += 4u;
      break;
    }
    p[k++] = (uint8_t)(0x45u | (d << 3));
    p[k++] = disp;
    break;
  case 11: /* MOV r8, imm8: a narrow write into a register a dword write left dirty */
    p[k++] = (uint8_t)(0xB0u + ((r >> 48) & 7u));
    p[k++] = imm;
    break;
  case 12: /* MOV r8, r8 or ADD r8, r8 */
    p[k++] = (r >> 51) & 1u ? 0x88u : 0x00u;
    p[k++] = (uint8_t)(0xC0u | (((r >> 48) & 7u) << 3) | ((r >> 52) & 7u));
    break;
  case 13: /* MOV r16, imm16 */
    p[k++] = 0x66u;
    p[k++] = (uint8_t)(0xB8u + d);
    p[k++] = imm;
    p[k++] = (uint8_t)(r >> 3);
    break;
  case 14: /* MOVAPS x, x */
    put(p, &k, (const uint8_t[]){0x0Fu, 0x28u, xx}, 3u);
    break;
  case 15:
  case 16: /* ADDPS, MULPS, SUBPS, XORPS, ANDPS, ORPS x, x */
    put(p, &k, (const uint8_t[]){0x0Fu, kPacked[(r >> 48) % sizeof kPacked], xx}, 3u);
    break;
  case 17: /* PADDD, PXOR, PSUBD x, x */
    put(p, &k, (const uint8_t[]){0x66u, 0x0Fu, kInteger[(r >> 48) % sizeof kInteger], xx}, 4u);
    break;
  case 18: /* SHUFPS or PSHUFD x, x, imm8 */
    if ((r >> 48) & 1u) {
      put(p, &k, (const uint8_t[]){0x0Fu, 0xC6u, xx, imm}, 4u);
    } else {
      put(p, &k, (const uint8_t[]){0x66u, 0x0Fu, 0x70u, xx, imm}, 5u);
    }
    break;
  case 19: /* MOVSS, ADDSS, MULSS x, x */
    put(p, &k, (const uint8_t[]){0xF3u, 0x0Fu, kScalar[(r >> 48) % sizeof kScalar], xx}, 4u);
    break;
  case 20: /* MOVHLPS or MOVLHPS x, x; PSLLD x, imm8 */
    if ((r >> 48) & 1u) {
      put(p, &k, (const uint8_t[]){0x0Fu, (r >> 49) & 1u ? 0x12u : 0x16u, xx}, 3u);
    } else {
      put(p, &k, (const uint8_t[]){0x66u, 0x0Fu, 0x72u, (uint8_t)(0xF0u | xd), (uint8_t)(imm & 31u)}, 5u);
    }
    break;
  case 21: /* MOVAPS x, [EBP + disp8] or MOVAPS [EBP + disp8], x */
    put(p, &k, (const uint8_t[]){0x0Fu, (r >> 48) & 1u ? 0x28u : 0x29u, (uint8_t)(0x45u | (xd << 3)), disp}, 4u);
    break;
  case 22: /* MOVD r32, x or MOVD x, r32: a slot read directly */
    put(p, &k, (const uint8_t[]){0x66u, 0x0Fu, (r >> 48) & 1u ? 0x7Eu : 0x6Eu, (uint8_t)(0xC0u | (xd << 3) | d)}, 4u);
    break;
  case 23: /* MOVQ x, x */
    put(p, &k, (const uint8_t[]){0xF3u, 0x0Fu, 0x7Eu, xx}, 4u);
    break;
  case 24: /* CVTSI2SS x, r32 or CVTTSS2SI r32, x */
    if ((r >> 48) & 1u) {
      put(p, &k, (const uint8_t[]){0xF3u, 0x0Fu, 0x2Au, (uint8_t)(0xC0u | (xd << 3) | d)}, 4u);
    } else {
      put(p, &k, (const uint8_t[]){0xF3u, 0x0Fu, 0x2Cu, (uint8_t)(0xC0u | (d << 3) | xs)}, 4u);
    }
    break;
  case 25: /* COMISS x, x */
    put(p, &k, (const uint8_t[]){0x0Fu, 0x2Fu, xx}, 3u);
    break;
  case 26: { /* MOVSS, MOVLPS or MOVHPS [EBP + disp8], x */
    const uint8_t *op = kNarrowStore[(r >> 48) % 3u];
    if (op[0]) {
      p[k++] = op[0];
    }
    put(p, &k, (const uint8_t[]){0x0Fu, op[1], (uint8_t)(0x45u | (xs << 3)), disp}, 4u);
    break;
  }
  case 27: /* PUSHAD ; POPAD: the stack owner reads every register */
    put(p, &k, (const uint8_t[]){0x60u, 0x61u}, 2u);
    *n = k;
    return 2u;
  case 28: /* OR ECX, 1 ; XOR EDX, EDX ; DIV ECX */
    put(p, &k, (const uint8_t[]){0x83u, 0xC9u, 0x01u, 0x31u, 0xD2u, 0xF7u, 0xF1u}, 7u);
    *n = k;
    return 3u;
  case 29: /* CPUID reads EAX and ECX */
    put(p, &k, (const uint8_t[]){0x0Fu, 0xA2u}, 2u);
    break;
  case 30: /* MOV ESI, imm ; MOV EDI, imm ; MOVSD: deferred, then read by the string owner */
    p[k++] = 0xBEu;
    put_u32(p + k, STRING_AT + (uint32_t)((r >> 3) & 0x3FCu));
    k += 4u;
    p[k++] = 0xBFu;
    put_u32(p + k, STRING_AT + 0x800u + (uint32_t)((r >> 13) & 0x3FCu));
    k += 4u;
    p[k++] = 0xA5u;
    *n = k;
    return 3u;
  case 31: /* RCL r32, 1 through the ALU helper */
    put(p, &k, (const uint8_t[]){0xD1u, (uint8_t)(0xD0u | d)}, 2u);
    break;
  case 32: /* MAXPS or SQRTPS x, x through the SIMD helper */
    put(p, &k, (const uint8_t[]){0x0Fu, (r >> 48) & 1u ? 0x5Fu : 0x51u, xx}, 3u);
    break;
  case 33: /* IMUL r32, r32 with its flags read by the next ADC */
    put(p, &k, (const uint8_t[]){0x0Fu, 0xAFu, (uint8_t)(0xC0u | (d << 3) | s), 0x11u, rr}, 5u);
    *n = k;
    return 2u;
  case 34: /* SETcc r8, after a CMP the block recorded */
    put(p, &k, (const uint8_t[]){0x39u, rr, 0x0Fu, (uint8_t)(0x90u + ((r >> 48) & 15u)), (uint8_t)(0xC0u | d)}, 5u);
    *n = k;
    return 2u;
  case 35: /* MOV [EBP + disp8], r32 ; PUSH r32 ; POP r32 ; SETcc r8: the flags
             of whatever wrote them before, read past memory moves */
    put(p,
        &k,
        (const uint8_t[]){0x89u,
                          (uint8_t)(0x45u | (s << 3)),
                          disp,
                          (uint8_t)(0x50u + s),
                          (uint8_t)(0x58u + d),
                          0x0Fu,
                          (uint8_t)(0x90u + ((r >> 48) & 15u)),
                          (uint8_t)(0xC0u | gpr(r >> 52))},
        8u);
    *n = k;
    return 4u;
  case 36: /* MOVZX r32, byte [EBP + disp8] ; MOVAPS x, [EBP + disp8] ; ADC r32, r32 */
    put(p,
        &k,
        (const uint8_t[]){0x0Fu,
                          0xB6u,
                          (uint8_t)(0x45u | (d << 3)),
                          (uint8_t)(disp + 3u),
                          0x0Fu,
                          0x28u,
                          (uint8_t)(0x45u | (xd << 3)),
                          disp,
                          0x11u,
                          rr},
        10u);
    *n = k;
    return 3u;
  case 37:
  case 38: { /* SHL, SHR or SAR r32 by a constant, or by CL */
    static const uint8_t kShift[3] = {4u, 5u, 7u};
    const uint8_t modrm = (uint8_t)(0xC0u | (kShift[(r >> 48) % 3u] << 3) | d);
    if ((r >> 50) & 3u) {
      put(p, &k, (const uint8_t[]){0xC1u, modrm, imm}, 3u);
    } else {
      put(p, &k, (const uint8_t[]){0xD3u, modrm}, 2u);
    }
    break;
  }
  case 39: /* CMP or SUB r32, r32 ; CMOVcc r32, r32: a condition proven inline */
    put(p,
        &k,
        (const uint8_t[]){(r >> 52) & 1u ? 0x39u : 0x29u,
                          rr,
                          0x0Fu,
                          (uint8_t)(0x40u + ((r >> 48) & 15u)),
                          (uint8_t)(0xC0u | (gpr(r >> 53) << 3) | gpr(r >> 56))},
        5u);
    *n = k;
    return 2u;
  case 40: /* ADD, OR, ADC, SBB, AND, SUB, XOR or CMP r32, imm8 */
    put(p, &k, (const uint8_t[]){0x83u, (uint8_t)(0xC0u | (((r >> 48) & 7u) << 3) | d), imm}, 3u);
    break;
  case 41: /* ADD, SUB, XOR, AND, OR, CMP r32, [EBP + disp8] */
    put(p, &k, (const uint8_t[]){(uint8_t)(kAlu[(r >> 48) % 6u] + 2u), (uint8_t)(0x45u | (d << 3)), disp}, 3u);
    break;
  case 42: /* ADD, SUB, XOR, AND, OR, CMP, TEST [EBP + disp8], r32 */
    put(p, &k, (const uint8_t[]){kAlu[(r >> 48) % sizeof kAlu], (uint8_t)(0x45u | (s << 3)), disp}, 3u);
    break;
  case 43: /* PUSH ESP ; POP r32, or PUSH ESP ; POP ESP */
    put(p, &k, (const uint8_t[]){0x54u, (uint8_t)(0x58u + ((r >> 48) & 1u ? d : 4u))}, 2u);
    *n = k;
    return 2u;
  case 44: /* PUSH imm8 ; POP [EBP + disp8], or PUSH [EBP + disp8] ; POP r32 */
    if ((r >> 48) & 1u) {
      put(p, &k, (const uint8_t[]){0x6Au, imm, 0x8Fu, 0x45u, disp}, 5u);
    } else {
      put(p, &k, (const uint8_t[]){0xFFu, 0x75u, disp, (uint8_t)(0x58u + d)}, 4u);
    }
    *n = k;
    return 2u;
  case 45: /* PUSH EBP ; MOV EBP, ESP ; PUSH r32 ; LEAVE */
    put(p, &k, (const uint8_t[]){0x55u, 0x89u, 0xE5u, (uint8_t)(0x50u + s), 0xC9u}, 5u);
    *n = k;
    return 4u;
  case 46: /* MOVZX or MOVSX r32 from a byte or word, in a register or at [EBP + disp8] */
    p[k++] = 0x0Fu;
    p[k++] = (uint8_t)(0xB6u + ((r >> 48) & 1u) + ((r >> 49) & 1u ? 8u : 0u));
    if ((r >> 50) & 1u) {
      p[k++] = (uint8_t)(0xC0u | (d << 3) | ((r >> 51) & 1u ? d : (r >> 52) & 3u));
    } else {
      p[k++] = (uint8_t)(0x45u | (d << 3));
      p[k++] = disp;
    }
    break;
  case 47: { /* LEA r32, [EBP + disp8] ; FLD1 ; FSTP m32, m64 or m80 [r32]: an
                x87 form addressed through a cache register */
    static const uint8_t kStore[3][2] = {{0xD9u, 3u}, {0xDDu, 3u}, {0xDBu, 7u}};
    const uint8_t *op = kStore[(r >> 48) % 3u];
    put(p,
        &k,
        (const uint8_t[]){
            0x8Du, (uint8_t)(0x45u | (d << 3)), disp, 0xD9u, 0xE8u, op[0], (uint8_t)((unsigned)op[1] << 3 | d)},
        7u);
    *n = k;
    return 3u;
  }
  case 48: /* SHL, SHR r32, CL whose flags the ADD overwrites */
    put(p, &k, (const uint8_t[]){0xD3u, (uint8_t)(((r >> 48) & 1u ? 0xE0u : 0xE8u) | d), 0x01u, rr}, 4u);
    *n = k;
    return 2u;
  case 49: /* LEA d, [disp32], or LEA d, [d + s*8] */
    p[k++] = 0x8Du;
    if ((r >> 48) & 1u) {
      p[k++] = (uint8_t)(0x05u | (d << 3));
      put_u32(p + k, (uint32_t)(r >> 5));
      k += 4u;
    } else {
      p[k++] = (uint8_t)(0x04u | (d << 3));
      p[k++] = (uint8_t)((3u << 6) | (s << 3) | d);
    }
    break;
  case 50: { /* BSF, BSR or IMUL r32 or r16, r ; INC r32, ROL r32, imm8 or SHR r32, CL ; and the
                flags of the first overwritten by an ADD, or read by a SETcc */
    static const uint8_t kFirst[3] = {0xBCu, 0xBDu, 0xAFu};
    if ((r >> 50) & 1u) {
      p[k++] = 0x66u;
    }
    put(p, &k, (const uint8_t[]){0x0Fu, kFirst[(r >> 48) % 3u], (uint8_t)(0xC0u | (d << 3) | gpr(r >> 51))}, 3u);
    switch ((r >> 54) % 3u) {
    case 0:
      p[k++] = (uint8_t)(0x40u + s);
      break;
    case 1:
      put(p, &k, (const uint8_t[]){0xC1u, (uint8_t)(0xC0u | s), imm}, 3u);
      break;
    default:
      put(p, &k, (const uint8_t[]){0xD3u, (uint8_t)(0xE8u | s)}, 2u);
      break;
    }
    if ((r >> 56) & 1u) {
      put(p, &k, (const uint8_t[]){0x01u, rr}, 2u);
    } else {
      put(p, &k, (const uint8_t[]){0x0Fu, (uint8_t)(0x90u + ((r >> 57) & 15u)), (uint8_t)(0xC0u | d)}, 3u);
    }
    *n = k;
    return 3u;
  }
  case 52: { /* MOVQ x, m64 ; MOVD x, m32 ; MOVQ m64, x ; MOVD m32, x at [EBP + disp8], or CVTSI2SS x, m32 */
    static const uint8_t kMove[5][2] = {{0xF3u, 0x7Eu}, {0x66u, 0x6Eu}, {0x66u, 0xD6u}, {0x66u, 0x7Eu}, {0xF3u, 0x2Au}};
    const uint8_t *op = kMove[(r >> 48) % 5u];
    put(p, &k, (const uint8_t[]){op[0], 0x0Fu, op[1], (uint8_t)(0x45u | (xd << 3)), disp}, 5u);
    break;
  }
  case 51: /* BSF or BSR r32, [EBP + disp8], of zero half the time ; CMP r32, r32 */
    if ((r >> 48) & 1u) {
      put(p, &k, (const uint8_t[]){0x83u, 0x65u, disp, 0x00u}, 4u); /* AND dword [EBP + disp8], 0 */
    }
    put(p,
        &k,
        (const uint8_t[]){0x0Fu, (r >> 49) & 1u ? 0xBCu : 0xBDu, (uint8_t)(0x45u | (d << 3)), disp, 0x39u, rr},
        6u);
    *n = k;
    return 2u + ((unsigned)(r >> 48) & 1u);
  default:
    if ((r >> 48) & 1u) { /* FLD1 ; FSTP ST0 */
      put(p, &k, (const uint8_t[]){0xD9u, 0xE8u, 0xDDu, 0xD8u}, 4u);
      *n = k;
      return 2u;
    }
    /* FLD1 ; MOV r32, r32 ; ADDPS x, x ; FSTP ST0: the packed form empties
       the x87 mirror the MOV kept, which calls, with the MOV's write dirty */
    put(p, &k, (const uint8_t[]){0xD9u, 0xE8u, 0x89u, rr, 0x0Fu, 0x58u, xx, 0xDDu, 0xD8u}, 9u);
    *n = k;
    return 4u;
  }
  *n = k;
  return 1u;
}

static void seed(X86pCpu *cpu, uint64_t *s) {
  x86p_cpu_reset(cpu);
  for (int i = 0; i < kX86pRegCount; i++) {
    cpu->reg[i] = (uint32_t)next(s);
  }
  cpu->reg[kX86pEsp] = STACK_AT;
  cpu->reg[kX86pEbp] = EBP_AT;
  uint8_t lanes[sizeof cpu->xmm];
  for (size_t i = 0; i < sizeof lanes; i++) {
    lanes[i] = (uint8_t)next(s);
  }
  memcpy(cpu->xmm, lanes, sizeof lanes);
  cpu->eip = CODE_AT;
}

static int same(const X86pCpu *a, const X86pCpu *b) {
  int ok = memcmp(a->reg, b->reg, sizeof a->reg) == 0 && a->eip == b->eip && memcmp(a->xmm, b->xmm, sizeof a->xmm) == 0;
  ok = ok && x86p_cpu_eflags(a) == x86p_cpu_eflags(b);
  if (!ok) {
    for (int i = 0; i < kX86pRegCount; i++) {
      if (a->reg[i] != b->reg[i]) {
        printf("    reg %d interp=%08X jit=%08X\n", i, a->reg[i], b->reg[i]);
      }
    }
    for (int i = 0; i < 8; i++) {
      if (memcmp(a->xmm[i], b->xmm[i], sizeof a->xmm[i]) != 0) {
        printf("    xmm%d differs\n", i);
      }
    }
    printf("    eip interp=%08X jit=%08X eflags interp=%08X jit=%08X\n",
           a->eip,
           b->eip,
           x86p_cpu_eflags(a),
           x86p_cpu_eflags(b));
  }
  return ok;
}

static X86pMem whole_space(uint32_t guard) {
  X86pMem mem = {0};
  mem.host = g_space;
  mem.lo = 0u;
  mem.size = UINT32_MAX;
  mem.guard_above = guard;
  return mem;
}

#if X64_BACKEND
/* The accessible bytes alone. */
static void bound(X86pMem *mem) {
  mem->host = g_space + LOW_AT;
  mem->lo = LOW_AT;
  mem->size = LOW_BYTES;
}
#endif

/* Generates a program at CODE_AT ending in one of three terminators; returns
   the instruction count the block must translate. */
static unsigned program(uint64_t *s, unsigned round) {
  uint32_t len = CODE_AT;
  unsigned insns = 0;
  const unsigned forms = round % 16u == 5u ? 150u : 2u + round % 30u;
  for (unsigned i = 0; i < forms && insns < MAX_PROGRAM_INSNS - 4u; i++) {
    insns += put_form(g_space, &len, next(s) ^ (next(s) << 32));
  }
  switch (round % 3u) {
  case 0: /* PFRCP MM0, MM0: no emitter, so the block ends before it */
    memcpy(g_space + len, "\x0F\x0F\xC0\x96", 4u);
    break;
  case 1: /* JMP +16: followed in a chaining translation, whose block ends at the marker there */
    memcpy(g_space + len, "\xE9\x10\x00\x00\x00", 5u);
    memcpy(g_space + len + 21u, "\x0F\x0F\xC0\x96", 4u);
    insns++;
    break;
  default: { /* Jcc +16, half the time right after a compare, whose flags the host still holds */
    const uint64_t r = next(s);
    if (r & 1u) {
      const uint8_t rr = (uint8_t)(0xC0u | (gpr(r >> 8) << 3) | gpr(r >> 12));
      static const uint8_t kFlagWriters[6][2] = {
          {0x39u, 0u}, {0x01u, 0u}, {0x85u, 0u}, {0xFFu, 0xC0u}, {0xF7u, 0xD8u}, {0xD1u, 0xE0u}};
      const uint8_t *op = kFlagWriters[(r >> 16) % 6u];
      g_space[len++] = op[0];
      g_space[len++] = op[1] ? (uint8_t)(op[1] | gpr(r >> 20)) : rr;
      insns++;
    }
    memcpy(g_space + len, "\x0F\x80\x10\x00\x00\x00", 6u);
    g_space[len + 1u] |= (uint8_t)((r >> 24) & 15u);
    memcpy(g_space + len + 6u, "\x0F\x0F\xC0\x96", 4u);
    insns++;
    break;
  }
  }
  return insns;
}

static void test_deferred_writes_match_the_interpreter(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  uint64_t s = 0xDEFE22EDull;
  X86pMem mem = whole_space(16u);
  X86pJitChain *chain = x86p_jit_chain_create(16u);
  CHECK(chain != NULL);
  unsigned taken = 0;
  unsigned long deferred = 0;
  unsigned retried = 0;
  for (unsigned round = 0; round < 4000u; round++) {
    X86pCpu ci;
    X86pCpu cj;
    X86pJitBlock blk;
    char reason[192] = {0};
    for (uint32_t i = 0; i < LOW_BYTES; i++) {
      g_space[LOW_AT + i] = (uint8_t)next(&s);
    }
    const int chained = chain && (round >> 1 & 1u);
    g_side_exits = chained ? 6u : 0u;
    const unsigned insns = program(&s, round);
    mem.edge_guard = round & 1u ? GUARD : 0u;
    seed(&ci, &s);
    cj = ci;
    g_checks++;
    if (jit_x64_harness_translate_chained(
            &mem, CODE_AT, code, 65536, chained ? chain : NULL, &blk, reason, sizeof reason) != kX86pJitOk ||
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
    deferred += blk.deferred_writes;
    retried += blk.write_back_retried;
    memcpy(g_before, g_space + LOW_AT, LOW_BYTES);
    X86pStepStatus st = kX86pStepOk;
    int left = 0; /* through a side exit, whose branch was taken */
    for (unsigned i = 0; i < insns && st == kX86pStepOk && !left; i++) {
      const uint32_t at = ci.eip;
      const uint32_t next_at = at + ((g_space[at] & 0xF0u) == 0x70u ? 2u : 6u);
      const int branch =
          (g_space[at] & 0xF0u) == 0x70u || (g_space[at] == 0x0Fu && (g_space[at + 1u] & 0xF0u) == 0x80u);
      st = x86p_step(&ci, &mem, NULL);
      left = branch && ci.eip != next_at;
    }
    taken += (unsigned)left;
    memcpy(g_interp, g_space + LOW_AT, LOW_BYTES);
    memcpy(g_space + LOW_AT, g_before, LOW_BYTES);
    if (chained) {
      x86p_jit_chain_place(chain, 0u, blk.entry);
      x86p_jit_chain_run(chain)->budget = 100u;
      x86p_jit_chain_run(chain)->last = CODE_AT;
    }
    const X86pJitExit got = x86p_jit_enter(&blk, &cj);
    if (chained) {
      CHECK(x86p_jit_chain_run(chain)->budget == 100u); /* no exit was linked: none was a transfer */
      CHECK(x86p_jit_chain_run(chain)->last == CODE_AT);
      x86p_jit_chain_reset(chain);
    }
    /* Past a closing Jcc that was a side exit too, the block stops at the marker behind it. */
    const X86pJitExit want =
        !left && (round % 3u == 0u || (round % 3u == 1u && chained) || (round % 3u == 2u && g_side_exits != 0u))
            ? kX86pJitExitUnsupported
            : kX86pJitExitBlockEnd;
    g_checks++;
    if (st != kX86pStepOk || got != want || !same(&ci, &cj) || memcmp(g_interp, g_space + LOW_AT, LOW_BYTES) != 0) {
      g_failed++;
      printf("    FAIL round %u: %u instructions, interp %d, jit exit %d\n", round, insns, (int)st, (int)got);
    }
  }
  printf("    %lu register write(s) deferred, %u block(s) retranslated by the fail-safe\n", deferred, retried);
  CHECK(!X64_BACKEND || deferred > 4000u);
  CHECK(retried == 0u);
  printf("    %u program(s) left through a side exit\n", taken);
  CHECK(taken > 200u);
  x86p_jit_chain_destroy(chain);
  jit_x64_harness_code_free(code, 65536);
}

#if X64_BACKEND
/* A whole-space span without a guard bounds-checks every access, and a
   bounded span is test_jit_x64's: both deliver faults to the guest, so
   neither defers a write. */
static void test_fault_delivering_mappings_store_every_write(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  /* MOV EAX, 1 ; ADD ECX, EAX ; MOVAPS XMM1, XMM2 ; ADDPS XMM1, XMM1 */
  static const uint8_t kProgram[] = {0xB8u,
                                     0x01u,
                                     0x00u,
                                     0x00u,
                                     0x00u,
                                     0x01u,
                                     0xC1u,
                                     0x0Fu,
                                     0x28u,
                                     0xCAu,
                                     0x0Fu,
                                     0x58u,
                                     0xC9u,
                                     0x0Fu,
                                     0x0Fu,
                                     0xC0u,
                                     0x96u};
  memcpy(g_space + CODE_AT, kProgram, sizeof kProgram);
  X86pJitBlock blk;
  char reason[192] = {0};
  X86pMem mem = whole_space(16u);
  CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
  CHECK(blk.deferred_writes == 4u);
  mem = whole_space(0u);
  CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
  CHECK(blk.deferred_writes == 0u);
  mem = whole_space(8u); /* narrower than a sixteen-byte access */
  CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
  CHECK(blk.deferred_writes == 0u);
  bound(&mem);
  mem.guard_above = 16u;
  CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
  CHECK(blk.deferred_writes == 0u);
  jit_x64_harness_code_free(code, 65536);
}

/* BSF ; INC ; SHR by CL ; IMUL ; CMP: each keeps some of the old flags, and the
   CMP overwrites them all, so nothing but the CMP is recorded and nothing calls. */
static void test_flag_records_die_across_forms_that_keep_some(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  static const uint8_t kProgram[] = {
      0x0Fu, 0xBCu, 0xC1u, 0x42u, 0xD3u, 0xEBu, 0x0Fu, 0xAFu, 0xF7u, 0x39u, 0xD0u, 0x0Fu, 0x0Fu, 0xC0u, 0x96u};
  memcpy(g_space + CODE_AT, kProgram, sizeof kProgram);
  const X86pMem mem = whole_space(16u);
  X86pJitBlock blk;
  char reason[192] = {0};
  CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
  CHECK(blk.insns == 5u);
  CHECK(blk.deferred_writes == 4u);
  const uint8_t *bytes = (const uint8_t *)blk.entry;
  unsigned kinds = 0u;
  for (size_t i = 0; i + 3u <= blk.host_bytes; i++) {
    kinds += bytes[i] == 0x66u && bytes[i + 1u] == 0xC7u && bytes[i + 2u] == 0x43u;
  }
  CHECK(kinds == 1u);
  jit_x64_harness_code_free(code, 65536);
}

/* ADD ; memory moves ; SUB: in the guarded whole-space mapping the moves
   cannot fault to the guest, so ADD's flag record is dead and only SUB's
   kind word is stored. In a bounded mapping a fault at a move would show the
   ADD's flags, so both are. */
static void test_flag_records_die_across_memory_moves(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  /* ADD EAX, ECX ; MOV [EBP+4], EAX ; MOVZX EDX, byte [EBP+8] ; PUSH EAX ;
     POP EBX ; MOVAPS XMM1, [EBP+16] ; SUB EAX, EDX ; PFRCP */
  static const uint8_t kProgram[] = {0x01u, 0xC8u, 0x89u, 0x45u, 0x04u, 0x0Fu, 0xB6u, 0x55u, 0x08u, 0x50u, 0x5Bu,
                                     0x0Fu, 0x28u, 0x4Du, 0x10u, 0x29u, 0xD0u, 0x0Fu, 0x0Fu, 0xC0u, 0x96u};
  memcpy(g_space + CODE_AT, kProgram, sizeof kProgram);
  unsigned kinds[2] = {0u, 0u};
  for (int bounded = 0; bounded < 2; bounded++) {
    X86pMem mem = whole_space(16u);
    if (bounded) {
      bound(&mem);
    }
    X86pJitBlock blk;
    char reason[192] = {0};
    CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
    CHECK(blk.insns == 7u);
    /* The kind word is a 16-bit immediate store through RBX: 66 C7 43 disp8. */
    const uint8_t *bytes = (const uint8_t *)blk.entry;
    for (size_t i = 0; i + 3u <= blk.host_bytes; i++) {
      kinds[bounded] += bytes[i] == 0x66u && bytes[i + 1u] == 0xC7u && bytes[i + 2u] == 0x43u;
    }
  }
  printf("    kind word stores: %u guarded, %u bounded\n", kinds[0], kinds[1]);
  CHECK(kinds[0] == 1u);
  CHECK(kinds[1] == 2u);
  jit_x64_harness_code_free(code, 65536);
}

/* A shift by a constant, and a CMOVcc or SETcc whose condition is proven
   inline, call nothing and join nothing, so their writes defer too. */
static void test_shifts_and_proven_conditions_defer(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  /* MOV EAX, 1 ; SHL EAX, 3 ; CMP EAX, ECX ; CMOVL EDX, EAX ; SETZ BL ; PFRCP */
  static const uint8_t kProgram[] = {0xB8u, 0x01u, 0x00u, 0x00u, 0x00u, 0xC1u, 0xE0u, 0x03u, 0x39u, 0xC8u,
                                     0x0Fu, 0x4Cu, 0xD0u, 0x0Fu, 0x94u, 0xC3u, 0x0Fu, 0x0Fu, 0xC0u, 0x96u};
  memcpy(g_space + CODE_AT, kProgram, sizeof kProgram);
  const X86pMem mem = whole_space(16u);
  X86pJitBlock blk;
  char reason[192] = {0};
  CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
  CHECK(blk.insns == 5u);
  CHECK(blk.deferred_writes == 3u); /* MOV, SHL and CMOVL; SETZ writes a byte */
  CHECK(blk.write_back_retried == 0u);
  jit_x64_harness_code_free(code, 65536);
}

/* A Jcc right after the operation that recorded its flags branches on the
   host's own: the block reads no operand back from the record. Anything
   emitted between them that writes the host's flags brings the read back. */
static void test_a_branch_after_its_compare_reads_no_record(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  /* CMP EAX, ECX ; JL +16, and the same with a PUSH EAX between them. */
  static const uint8_t kPrograms[2][16] = {{0x39u, 0xC8u, 0x0Fu, 0x8Cu, 0x10u, 0u, 0u, 0u},
                                           {0x39u, 0xC8u, 0x50u, 0x0Fu, 0x8Cu, 0x10u, 0u, 0u, 0u}};
  const X86pMem mem = whole_space(16u);
  for (int between = 0; between < 2; between++) {
    memcpy(g_space + CODE_AT, kPrograms[between], sizeof kPrograms[between]);
    X86pJitBlock blk;
    char reason[192] = {0};
    CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
    /* MOV ECX, [RBX + flags.a]: 8B 4B disp8. */
    const uint8_t *bytes = (const uint8_t *)blk.entry;
    unsigned reads = 0u;
    for (size_t i = 0; i + 3u <= blk.host_bytes; i++) {
      reads += bytes[i] == 0x8Bu && bytes[i + 1u] == 0x4Bu &&
               bytes[i + 2u] == (uint8_t)(offsetof(X86pCpu, flags) + offsetof(X86pFlags, a));
    }
#if X86P_JIT_GPR_CHECK
    CHECK(reads == 1u); /* the checked build compares registers between any two instructions */
#else
    CHECK(reads == (unsigned)between);
#endif
  }
  jit_x64_harness_code_free(code, 65536);
}

/* An edge guard leaves a displacement it covers, with the access's width, to
   the host's addressing: one instruction fewer than the sum formed first. A
   constant address below 2 GB needs no guard. */
static void test_an_edge_guard_folds_displacements(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  CHECK(code != NULL);
  if (!code) {
    return;
  }
  static const uint32_t kDisps[] = {0x10u, GUARD - 4u, GUARD - 3u, 4u - GUARD, 3u - GUARD, 0x7FFFFFF0u};
  static const int kFolds[] = {1, 1, 0, 1, 0, 0};
  for (size_t i = 0; i < sizeof kFolds / sizeof kFolds[0]; i++) {
    uint8_t *p = g_space + CODE_AT;
    p[0] = 0x8Bu; /* MOV EAX, [EBX + disp32] */
    p[1] = 0x83u;
    put_u32(p + 2u, kDisps[i]);
    memcpy(p + 6u, "\x0F\x0F\xC0\x96", 4u);
    size_t bytes[2] = {0u, 0u};
    for (int guarded = 0; guarded < 2; guarded++) {
      X86pMem mem = whole_space(GUARD);
      mem.edge_guard = guarded ? GUARD : 0u;
      X86pJitBlock blk;
      char reason[192] = {0};
      CHECK(jit_x64_harness_translate(&mem, CODE_AT, code, 65536, &blk, reason, sizeof reason) == kX86pJitOk);
      bytes[guarded] = blk.host_bytes;
    }
    CHECK((bytes[1] < bytes[0]) == kFolds[i]);
  }
  jit_x64_harness_code_free(code, 65536);
}

#endif /* X64_BACKEND */

/* A buffer with room for one instruction and no more holds a loop's block,
   which then only does not go round in place. */
static void test_a_loop_fits_a_minimal_buffer(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  X86pJitChain *chain = x86p_jit_chain_create(16u);
  CHECK(code != NULL && chain != NULL);
  if (!code || !chain) {
    return;
  }
  /* DEC ECX ; JNZ -3 */
  static const uint8_t kProgram[] = {0x49u, 0x75u, 0xFDu};
  memcpy(g_space + CODE_AT, kProgram, sizeof kProgram);
  const X86pMem mem = whole_space(16u);
  unsigned looped = 0, plain = 0;
#if X86P_JIT_GPR_CHECK && !defined(__aarch64__)         /* which defers nothing */
  const size_t least = X86P_JIT_MIN_BLOCK_BYTES + 640u; /* its comparisons after a write-back */
#else
  const size_t least = X86P_JIT_MIN_BLOCK_BYTES;
#endif
  for (size_t cap = least; cap < 8192u; cap += 16u) {
    X86pJitBlock blk;
    char reason[192] = {0};
    CHECK(jit_x64_harness_translate_chained(&mem, CODE_AT, code, cap, chain, &blk, reason, sizeof reason) ==
          kX86pJitOk);
    CHECK(blk.insns >= 1u);
    looped += blk.loops;
    plain += !blk.loops;
    x86p_jit_chain_reset(chain);
  }
  CHECK(looped != 0u && plain != 0u);
  x86p_jit_chain_destroy(chain);
  jit_x64_harness_code_free(code, 65536);
}

/* A block that goes back to its own start (jit_x64_internal.h, LOOPS): random
   bodies with side exits closed by a JMP or a Jcc, against the interpreter over
   as many rounds as the run's budget allows. A run whose stop is the loop's own
   address leaves at the first closing. */
static void test_loops_match_the_interpreter(void) {
  void *code = jit_x64_harness_code_alloc(65536);
  X86pJitChain *chain = x86p_jit_chain_create(16u);
  CHECK(code != NULL && chain != NULL);
  if (!code || !chain) {
    return;
  }
  uint64_t s = 0x10095ull;
  X86pMem mem = whole_space(16u);
  unsigned loops = 0, through = 0, spent = 0;
  for (unsigned round = 0; round < 6000u; round++) {
    for (uint32_t i = 0; i < LOW_BYTES; i++) {
      g_space[LOW_AT + i] = (uint8_t)next(&s);
    }
    g_side_exits = round % 7u;
    uint32_t len = CODE_AT;
    unsigned insns = 0;
    const unsigned forms = 1u + round % 13u;
    for (unsigned i = 0; i < forms; i++) {
      insns += put_form(g_space, &len, next(&s) ^ (next(&s) << 32));
    }
    const uint64_t r = next(&s);
    if (r % 5u != 0u) { /* a compare or an arithmetic form, then the Jcc */
      put_flag_writer(g_space, &len, r >> 4);
      if ((r >> 28) & 1u) { /* a write between them */
        g_space[len++] = 0x89u;
        g_space[len++] = (uint8_t)(0xC0u | (gpr(r >> 32) << 3) | gpr(r >> 36));
        insns++;
      }
      g_space[len++] = 0x0Fu;
      g_space[len++] = (uint8_t)(0x80u | ((r >> 24) & 15u));
      insns += 2u;
    } else {
      g_space[len++] = 0xE9u;
      insns++;
    }
    put_u32(g_space + len, CODE_AT - (len + 4u));
    len += 4u;
    mem.edge_guard = round & 1u ? GUARD : 0u;
    X86pCpu ci;
    X86pCpu cj;
    seed(&ci, &s);
    cj = ci;
    X86pJitBlock blk;
    char reason[192] = {0};
    g_checks++;
    if (jit_x64_harness_translate_chained(&mem, CODE_AT, code, 65536, chain, &blk, reason, sizeof reason) !=
            kX86pJitOk ||
        blk.insns != insns || blk.write_back_retried) {
      g_failed++;
      printf("    FAIL round %u: %u of %u translated (%s)\n", round, blk.insns, insns, reason);
      x86p_jit_chain_reset(chain);
      continue;
    }
    loops += blk.loops;
    const uint64_t budget = 1u + (r >> 40) % 6u;
    const int stops = (r >> 44) % 8u == 0u;
    uint64_t left = budget;
    if (!blk.loops) {
      left = 1u; /* the closing exit is unlinked: once through */
    }
    memcpy(g_before, g_space + LOW_AT, LOW_BYTES);
    X86pStepStatus st = kX86pStepOk;
    int out = 0;
    while (!out && st == kX86pStepOk) {
      unsigned i = 0;
      for (; i < insns && st == kX86pStepOk; i++) {
        const uint32_t at = ci.eip;
        const int near_jcc = g_space[at] == 0x0Fu && (g_space[at + 1u] & 0xF0u) == 0x80u;
        const int branch = near_jcc || (g_space[at] & 0xF0u) == 0x70u;
        st = x86p_step(&ci, &mem, NULL);
        if (branch && i + 1u < insns && ci.eip != at + 2u) {
          break;
        }
      }
      through++;
      if (i < insns || ci.eip != CODE_AT) {
        out = 1;
        left -= left == 1u; /* an unlinked exit gives back what it took, unless it took the last */
      } else if (stops && blk.loops) {
        out = 1;
      } else if (--left == 0u) {
        out = 1;
        spent += blk.loops;
      }
    }
    memcpy(g_interp, g_space + LOW_AT, LOW_BYTES);
    memcpy(g_space + LOW_AT, g_before, LOW_BYTES);
    x86p_jit_chain_place(chain, 0u, blk.entry);
    X86pJitChainRun *run = x86p_jit_chain_run(chain);
    run->budget = blk.loops ? budget : 100u;
    run->stop = stops ? CODE_AT : 0u;
    run->last = CODE_AT;
    const X86pJitExit got = x86p_jit_enter(&blk, &cj);
    CHECK(run->last == CODE_AT);
    /* A spent budget is 0, or 1 again from a backend that takes the refused
       transfer back: the dispatcher counts the same either way. */
    const uint64_t rest = run->budget ? run->budget : 1u;
    CHECK(rest == (!blk.loops ? 100u : left ? left : 1u));
    x86p_jit_chain_reset(chain);
    g_checks++;
    if (st != kX86pStepOk || got != kX86pJitExitBlockEnd || !same(&ci, &cj) ||
        memcmp(g_interp, g_space + LOW_AT, LOW_BYTES) != 0) {
      g_failed++;
      printf("    FAIL round %u: %u instructions, loops %u, interp %d, jit exit %d\n",
             round,
             insns,
             blk.loops,
             (int)st,
             (int)got);
    }
  }
  printf("    %u loop(s), %.1f times through each program, %u left on the budget\n", loops, through / 6000.0, spent);
  CHECK(loops > 2000u);
  CHECK(spent > 200u);
  x86p_jit_chain_destroy(chain);
  jit_x64_harness_code_free(code, 65536);
}

int main(void) {
  const size_t span = (size_t)UINT32_MAX + 1u + 2u * GUARD;
  void *space = mmap(NULL, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (space == MAP_FAILED) {
    printf("SKIP: no 4 GB reservation on this host\n");
    return 77;
  }
  g_space = (uint8_t *)space + GUARD;
  if (mprotect(g_space + LOW_AT, LOW_BYTES, PROT_READ | PROT_WRITE) != 0) {
    printf("FATAL: mprotect\n");
    return 1;
  }
  printf("test_deferred_writes_match_the_interpreter\n");
  test_deferred_writes_match_the_interpreter();
#if X64_BACKEND
  printf("test_fault_delivering_mappings_store_every_write\n");
  test_fault_delivering_mappings_store_every_write();
  printf("test_flag_records_die_across_memory_moves\n");
  test_flag_records_die_across_memory_moves();
  printf("test_flag_records_die_across_forms_that_keep_some\n");
  test_flag_records_die_across_forms_that_keep_some();
  printf("test_shifts_and_proven_conditions_defer\n");
  test_shifts_and_proven_conditions_defer();
  printf("test_a_branch_after_its_compare_reads_no_record\n");
  test_a_branch_after_its_compare_reads_no_record();
  printf("test_an_edge_guard_folds_displacements\n");
  test_an_edge_guard_folds_displacements();
#endif
  printf("test_a_loop_fits_a_minimal_buffer\n");
  test_a_loop_fits_a_minimal_buffer();
  printf("test_loops_match_the_interpreter\n");
  test_loops_match_the_interpreter();
  munmap(space, span);
  printf("%d check(s), %d failure(s)\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}

#else

int main(void) {
  printf("SKIP: needs a 4 GB reservation through mmap\n");
  return 77;
}

#endif
