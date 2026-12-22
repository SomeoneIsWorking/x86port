/*
 * test_emit_x64 -- does the encoder emit the instruction it was asked for?
 *
 * NOT CHECKED BY READING THE BYTES. Hand-written expected byte strings test
 * that the encoder agrees with whoever wrote the test, and both can hold the
 * same misreading of the manual -- which is precisely how the RSP-needs-a-SIB
 * and RBP-needs-a-disp8 traps survive review. So every instruction here is
 * DECODED with Zydis, the same decoder the guest side already trusts, and the
 * decoded registers and displacement are compared against what was requested.
 * The oracle is an independent implementation of the encoding, not my opinion
 * of it.
 *
 * The sweep is exhaustive over registers rather than sampled. There are only
 * sixteen, the traps live at four of them (RSP, RBP, R12, R13), and a sample
 * that happens to miss those reports a clean run over a broken encoder --
 * which is the failure this file exists to prevent.
 */
#include "code_memory.h"
#include "emit_x64.h"
#include "jit_x64_abi.h"

#include <Zydis/Zydis.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(_M_X64) || (defined(__x86_64__) && defined(_WIN32))
#define X86P_TEST_MS_ABI
#define X86P_TEST_CAN_EXECUTE_MS_ABI 1
#elif defined(__x86_64__) && defined(__clang__) && __has_attribute(ms_abi)
#define X86P_TEST_MS_ABI __attribute__((ms_abi))
#define X86P_TEST_CAN_EXECUTE_MS_ABI 1
#else
#define X86P_TEST_CAN_EXECUTE_MS_ABI 0
#endif

static int g_checks;
static int g_failed;
static int g_test_failed;

#define CHECK(cond)                                                                                                    \
  do {                                                                                                                 \
    g_checks++;                                                                                                        \
    if (!(cond)) {                                                                                                     \
      g_failed++;                                                                                                      \
      printf("    FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                                       \
    }                                                                                                                  \
  } while (0)

#define RUN(fn)                                                                                                        \
  do {                                                                                                                 \
    int before = g_failed;                                                                                             \
    printf("test %s\n", #fn);                                                                                          \
    fn();                                                                                                              \
    if (g_failed != before) {                                                                                          \
      g_test_failed++;                                                                                                 \
      printf("  FAIL\n");                                                                                              \
    } else {                                                                                                           \
      printf("  PASS\n");                                                                                              \
    }                                                                                                                  \
  } while (0)

/* How many instructions the oracle actually decoded. Printed at the end as the
   denominator: "all assertions passed" over zero decoded instructions is the
   report a broken harness produces, and it must not look like success. */
static unsigned long g_decoded;

typedef struct Decoded {
  int ok;
  ZydisDecodedInstruction insn;
  ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
} Decoded;

static Decoded decode64(const uint8_t *bytes, size_t len) {
  static ZydisDecoder decoder;
  static int inited;
  Decoded d;
  memset(&d, 0, sizeof d);
  if (!inited) {
    if (!ZYAN_SUCCESS(ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64))) {
      printf("    FATAL: could not initialise the 64-bit decoder; this suite has no oracle\n");
      return d;
    }
    inited = 1;
  }
  if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, bytes, len, &d.insn, d.ops))) {
    return d;
  }
  d.ok = 1;
  g_decoded++;
  return d;
}

/*
 * Decode one emitted instruction and require that it consumed EXACTLY the bytes
 * emitted.
 *
 * The length check is not incidental. An encoder that emits a spurious extra
 * byte still decodes to the right instruction -- Zydis simply stops early --
 * and the trailing byte then becomes the first byte of whatever follows. In a
 * block of translated code that is a garbage instruction in the middle of a
 * working sequence, which is about the least debuggable thing this module could
 * produce.
 */
static Decoded emit_and_decode(const X86pEmit *e) {
  Decoded d;
  if (!x86p_emit_ok(e)) {
    printf("    FAIL: emitter overflowed\n");
    g_checks++;
    g_failed++;
    memset(&d, 0, sizeof d);
    return d;
  }
  d = decode64(e->buf, e->len);
  g_checks++;
  if (!d.ok) {
    g_failed++;
    printf("    FAIL: %zu emitted byte(s) did not decode\n", e->len);
    return d;
  }
  g_checks++;
  if (d.insn.length != e->len) {
    g_failed++;
    printf("    FAIL: emitted %zu byte(s), decoder consumed %u\n", e->len, (unsigned)d.insn.length);
  }
  return d;
}

static Decoded decode_next(const X86pEmit *e, size_t *offset) {
  Decoded d;
  g_checks++;
  if (*offset >= e->len) {
    g_failed++;
    printf("    FAIL: ABI sequence ended after %zu byte(s)\n", *offset);
    memset(&d, 0, sizeof d);
    return d;
  }
  d = decode64(e->buf + *offset, e->len - *offset);
  g_checks++;
  if (!d.ok) {
    g_failed++;
    printf("    FAIL: ABI sequence did not decode at byte %zu\n", *offset);
    return d;
  }
  *offset += d.insn.length;
  return d;
}

static int reg_id(ZydisRegister r) {
  return (int)ZydisRegisterGetId(r);
}

static void check_unary_register(const Decoded *d, ZydisMnemonic mnemonic, X86pHostReg reg) {
  CHECK(d->ok);
  if (!d->ok) {
    return;
  }
  CHECK(d->insn.mnemonic == mnemonic);
  CHECK(d->ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER);
  CHECK(reg_id(d->ops[0].reg.value) == (int)reg);
}

/* ---- moves -------------------------------------------------------------- */

static void test_mov_r32_r32_every_pair(void) {
  int dst;
  int src;
  for (dst = 0; dst < kX64RegCount; dst++) {
    for (src = 0; src < kX64RegCount; src++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_mov_r32_r32(&e, (X86pHostReg)dst, (X86pHostReg)src);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
      CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER && reg_id(d.ops[0].reg.value) == dst);
      CHECK(d.ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER && reg_id(d.ops[1].reg.value) == src);
      /* 32-bit operands: a missing REX.W is not what makes this 32-bit, and a
         stray one would silently widen every guest register write to 64 bits. */
      CHECK(ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR32);
    }
  }
}

static void test_mov_r64_r64_is_64_bit(void) {
  int dst;
  for (dst = 0; dst < kX64RegCount; dst++) {
    uint8_t buf[16];
    X86pEmit e;
    Decoded d;
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_mov_r64_r64(&e, (X86pHostReg)dst, kX64Rdi);
    d = emit_and_decode(&e);
    if (!d.ok) {
      continue;
    }
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
    CHECK(ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR64);
    CHECK(reg_id(d.ops[0].reg.value) == dst);
    CHECK(reg_id(d.ops[1].reg.value) == kX64Rdi);
  }
}

static void test_mov_r32_imm32(void) {
  static const uint32_t values[] = {0u, 1u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 0xDEADBEEFu};
  int dst;
  size_t v;
  for (dst = 0; dst < kX64RegCount; dst++) {
    for (v = 0; v < sizeof values / sizeof values[0]; v++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_mov_r32_imm32(&e, (X86pHostReg)dst, values[v]);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
      CHECK(reg_id(d.ops[0].reg.value) == dst);
      CHECK(d.ops[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE);
      CHECK((uint32_t)d.ops[1].imm.value.u == values[v]);
    }
  }
}

/* ---- memory: where all three traps live --------------------------------- */

/*
 * Displacements chosen at the encoding's decision boundaries, not at round
 * numbers: 0 selects mod 00 (except at RBP/R13), 127/-128 are the last disp8
 * values, and 128/-129 are the first that must widen to disp32. An encoder that
 * picks the wrong mod at a boundary is wrong for a narrow band of offsets --
 * and guest structure fields land exactly in that band.
 */
static const int32_t kDisps[] = {0, 1, -1, 127, -128, 128, -129, 4096, -100000};

static void test_load32_every_base_and_displacement(void) {
  int base;
  size_t i;
  for (base = 0; base < kX64RegCount; base++) {
    for (i = 0; i < sizeof kDisps / sizeof kDisps[0]; i++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_load32(&e, kX64Rax, (X86pHostReg)base, kDisps[i]);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
      CHECK(reg_id(d.ops[0].reg.value) == kX64Rax);
      CHECK(d.ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY);
      /* The base must be the register asked for -- and NOT RIP, which is what
         RBP and R13 decode to when the zero displacement is left implicit. */
      CHECK(d.ops[1].mem.base != ZYDIS_REGISTER_RIP);
      CHECK(reg_id(d.ops[1].mem.base) == base);
      CHECK(d.ops[1].mem.index == ZYDIS_REGISTER_NONE);
      CHECK((int32_t)d.ops[1].mem.disp.value == kDisps[i]);
      CHECK(d.ops[1].size == 32u);
    }
  }
}

static void test_load64_every_base_and_displacement(void) {
  int base;
  size_t i;
  for (base = 0; base < kX64RegCount; base++) {
    for (i = 0; i < sizeof kDisps / sizeof kDisps[0]; i++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_load64(&e, kX64R15, (X86pHostReg)base, kDisps[i]);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
      CHECK(d.ops[0].reg.value == ZYDIS_REGISTER_R15);
      CHECK(d.ops[1].mem.base != ZYDIS_REGISTER_RIP);
      CHECK(reg_id(d.ops[1].mem.base) == base);
      CHECK((int32_t)d.ops[1].mem.disp.value == kDisps[i]);
      CHECK(d.ops[1].size == 64u);
    }
  }
}

/* An X86pHostMem through lea, at both widths: every base (or none), every index
   but RSP (or none), every scale, and each displacement size. */
static void test_host_mem_every_form(void) {
  static const int32_t kMemDisps[] = {0, 0x7F, -0x80, 0x12345};
  for (int base = -1; base < kX64RegCount; base++) {
    for (int index = -1; index < kX64RegCount; index++) {
      for (unsigned k = 0; k < 16u && index != kX64Rsp; k++) {
        const X86pHostReg dst = (X86pHostReg)((unsigned)(base + index + (int)k) & 15u);
        X86pHostMem m = x86p_host_mem_index(
            base < 0 ? kX64Rax : (X86pHostReg)base, index < 0 ? kX64Rax : (X86pHostReg)index, kMemDisps[k & 3u]);
        m.based = base >= 0;
        m.indexed = index >= 0;
        m.scale = (uint8_t)(k >> 2);
        uint8_t buf[16];
        X86pEmit e;
        x86p_emit_init(&e, buf, sizeof buf);
        (k & 1u ? x86p_emit_lea32_m : x86p_emit_lea64_m)(&e, dst, m);
        const Decoded d = emit_and_decode(&e);
        if (!d.ok) {
          continue;
        }
        const int64_t disp = base < 0 ? (int64_t)(int32_t)d.ops[1].mem.disp.value : d.ops[1].mem.disp.value;
        CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_LEA);
        CHECK(reg_id(d.ops[0].reg.value) == (int)dst && d.ops[0].size == (k & 1u ? 32u : 64u));
        CHECK(base < 0 ? d.ops[1].mem.base == ZYDIS_REGISTER_NONE : reg_id(d.ops[1].mem.base) == base);
        CHECK(index < 0 ? d.ops[1].mem.index == ZYDIS_REGISTER_NONE : reg_id(d.ops[1].mem.index) == index);
        CHECK(index < 0 || d.ops[1].mem.scale == 1u << m.scale);
        CHECK(disp == kMemDisps[k & 3u]);
      }
    }
  }
}

/* imul r64, r64 and test r32, imm32 over every register pair and register:
   a swapped ModRM field is another valid instruction. */
static void test_imul_and_test_immediate(void) {
  int a;
  int b;
  for (a = 0; a < kX64RegCount; a++) {
    uint8_t buf[16];
    X86pEmit e;
    Decoded d;
    for (b = 0; b < kX64RegCount; b++) {
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_imul_r64_r64(&e, (X86pHostReg)a, (X86pHostReg)b);
      d = emit_and_decode(&e);
      CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_IMUL && reg_id(d.ops[0].reg.value) == a &&
            reg_id(d.ops[1].reg.value) == b && ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR64);
    }
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_test_r32_imm32(&e, (X86pHostReg)a, 0x80u);
    d = emit_and_decode(&e);
    CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_TEST && reg_id(d.ops[0].reg.value) == a &&
          ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR32 && d.ops[1].imm.value.u == 0x80u);
  }
}

static void test_store32_every_base_and_displacement(void) {
  int base;
  size_t i;
  for (base = 0; base < kX64RegCount; base++) {
    for (i = 0; i < sizeof kDisps / sizeof kDisps[0]; i++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_store32(&e, (X86pHostReg)base, kDisps[i], kX64Rcx);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
      CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
      CHECK(d.ops[0].mem.base != ZYDIS_REGISTER_RIP);
      CHECK(reg_id(d.ops[0].mem.base) == base);
      CHECK((int32_t)d.ops[0].mem.disp.value == kDisps[i]);
      CHECK(d.ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER && reg_id(d.ops[1].reg.value) == kX64Rcx);
    }
  }
}

static void test_store64_is_a_qword_store(void) {
  int base;
  size_t i;
  for (base = 0; base < kX64RegCount; base++) {
    for (i = 0; i < sizeof kDisps / sizeof kDisps[0]; i++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_store64(&e, (X86pHostReg)base, kDisps[i], kX64R9);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
      CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
      CHECK(d.ops[0].size == 64);
      CHECK(reg_id(d.ops[0].mem.base) == base);
      CHECK((int32_t)d.ops[0].mem.disp.value == kDisps[i]);
      CHECK(d.ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER && reg_id(d.ops[1].reg.value) == kX64R9);
    }
  }
}

static void test_store8_imm_is_a_byte_store(void) {
  int base;
  for (base = 0; base < kX64RegCount; base++) {
    uint8_t buf[16];
    X86pEmit e;
    Decoded d;
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_store8_imm(&e, (X86pHostReg)base, 12, 0xABu);
    d = emit_and_decode(&e);
    if (!d.ok) {
      continue;
    }
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
    CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
    /* A BYTE store. Widening this to 32 bits would clobber the three X86pFlags
       fields that follow `kind`, which is a corruption no register comparison
       would attribute to the store. */
    CHECK(d.ops[0].size == 8u);
    CHECK(reg_id(d.ops[0].mem.base) == base);
    CHECK((int32_t)d.ops[0].mem.disp.value == 12);
    CHECK(d.ops[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE);
    CHECK((uint8_t)d.ops[1].imm.value.u == 0xABu);
  }
}

/* ---- arithmetic --------------------------------------------------------- */

static void test_alu_r32_r32_every_op(void) {
  static const ZydisMnemonic want[kX64AluCount] = {ZYDIS_MNEMONIC_ADD,
                                                   ZYDIS_MNEMONIC_OR,
                                                   ZYDIS_MNEMONIC_ADC,
                                                   ZYDIS_MNEMONIC_SBB,
                                                   ZYDIS_MNEMONIC_AND,
                                                   ZYDIS_MNEMONIC_SUB,
                                                   ZYDIS_MNEMONIC_XOR,
                                                   ZYDIS_MNEMONIC_CMP};
  int op;
  int dst;
  for (op = 0; op < kX64AluCount; op++) {
    for (dst = 0; dst < kX64RegCount; dst++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_alu_r32_r32(&e, (X86pHostAlu)op, (X86pHostReg)dst, kX64R11);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      /* The opcode is computed as op*8+1 rather than looked up, so this check
         is what proves that arithmetic matches the manual's ordering. */
      CHECK(d.insn.mnemonic == want[op]);
      CHECK(reg_id(d.ops[0].reg.value) == dst);
      CHECK(reg_id(d.ops[1].reg.value) == kX64R11);
    }
  }
}

static void test_alu_r32_imm32_every_op(void) {
  static const ZydisMnemonic want[kX64AluCount] = {ZYDIS_MNEMONIC_ADD,
                                                   ZYDIS_MNEMONIC_OR,
                                                   ZYDIS_MNEMONIC_ADC,
                                                   ZYDIS_MNEMONIC_SBB,
                                                   ZYDIS_MNEMONIC_AND,
                                                   ZYDIS_MNEMONIC_SUB,
                                                   ZYDIS_MNEMONIC_XOR,
                                                   ZYDIS_MNEMONIC_CMP};
  /* Each side of the sign-extended byte boundary, and the encoded length
     that says which form was chosen. */
  static const struct {
    uint32_t imm;
    size_t len;
  } kImms[] = {{0x12345678u, 6u}, {0x7Fu, 3u}, {0x80u, 6u}, {0xFFFFFF80u, 3u}, {0xFFFFFF7Fu, 6u}, {0u, 3u}};
  int op;
  int dst;
  size_t k;
  for (op = 0; op < kX64AluCount; op++) {
    for (dst = 0; dst < kX64RegCount; dst++) {
      for (k = 0; k < sizeof kImms / sizeof kImms[0]; k++) {
        uint8_t buf[16];
        X86pEmit e;
        Decoded d;
        x86p_emit_init(&e, buf, sizeof buf);
        x86p_emit_alu_r32_imm32(&e, (X86pHostAlu)op, (X86pHostReg)dst, kImms[k].imm);
        CHECK(e.len == kImms[k].len + (dst >= 8 ? 1u : 0u));
        d = emit_and_decode(&e);
        if (!d.ok) {
          continue;
        }
        CHECK(d.insn.mnemonic == want[op]);
        CHECK(reg_id(d.ops[0].reg.value) == dst);
        CHECK(d.ops[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE);
        CHECK((uint32_t)d.ops[1].imm.value.u == kImms[k].imm);
      }
    }
  }
}

static void test_test_r32_r32(void) {
  int a;
  for (a = 0; a < kX64RegCount; a++) {
    uint8_t buf[16];
    X86pEmit e;
    Decoded d;
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_test_r32_r32(&e, (X86pHostReg)a, (X86pHostReg)a);
    d = emit_and_decode(&e);
    if (!d.ok) {
      continue;
    }
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_TEST);
    CHECK(reg_id(d.ops[0].reg.value) == a);
    CHECK(reg_id(d.ops[1].reg.value) == a);
    CHECK(ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR32);
  }
}

/* Every shift, both count forms, every register: the digit selects the
   operation, and a wrong one is another valid shift. */
static void test_shift_every_op_and_register(void) {
  static const X86pHostShift ops[5] = {kX64Rol, kX64Ror, kX64Shl, kX64Shr, kX64Sar};
  static const ZydisMnemonic want[5] = {
      ZYDIS_MNEMONIC_ROL, ZYDIS_MNEMONIC_ROR, ZYDIS_MNEMONIC_SHL, ZYDIS_MNEMONIC_SHR, ZYDIS_MNEMONIC_SAR};
  int k, a;
  for (k = 0; k < 5; k++) {
    for (a = 0; a < kX64RegCount; a++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_shift_r32_imm8(&e, ops[k], (X86pHostReg)a, 29u);
      d = emit_and_decode(&e);
      CHECK(d.ok && d.insn.mnemonic == want[k] && reg_id(d.ops[0].reg.value) == a &&
            ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR32 && d.ops[1].imm.value.u == 29u);
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_shift_r64_imm8(&e, ops[k], (X86pHostReg)a, 56u);
      d = emit_and_decode(&e);
      CHECK(d.ok && d.insn.mnemonic == want[k] && reg_id(d.ops[0].reg.value) == a &&
            ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR64 && d.ops[1].imm.value.u == 56u);
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_shift_r32_cl(&e, ops[k], (X86pHostReg)a);
      d = emit_and_decode(&e);
      CHECK(d.ok && d.insn.mnemonic == want[k] && reg_id(d.ops[0].reg.value) == a &&
            ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR32 &&
            d.ops[1].reg.value == ZYDIS_REGISTER_CL);
    }
  }
}

/* The vector moves against every base and a displacement of each size, and
   each packed operation: the opcode byte picks the operation, and a wrong one
   is another valid instruction. */
static void test_packed_single(void) {
  static const X86pHostPacked ops[10] = {
      kX64Addps, kX64Mulps, kX64Subps, kX64Divps, kX64Andps, kX64Andnps, kX64Orps, kX64Xorps, kX64Movhlps, kX64Movlhps};
  static const ZydisMnemonic want[10] = {ZYDIS_MNEMONIC_ADDPS,
                                         ZYDIS_MNEMONIC_MULPS,
                                         ZYDIS_MNEMONIC_SUBPS,
                                         ZYDIS_MNEMONIC_DIVPS,
                                         ZYDIS_MNEMONIC_ANDPS,
                                         ZYDIS_MNEMONIC_ANDNPS,
                                         ZYDIS_MNEMONIC_ORPS,
                                         ZYDIS_MNEMONIC_XORPS,
                                         ZYDIS_MNEMONIC_MOVHLPS,
                                         ZYDIS_MNEMONIC_MOVLHPS};
  static const int32_t disps[3] = {0, 0x70, 0x1230};
  int b, k, x;
  for (b = 0; b < kX64RegCount; b++) {
    for (k = 0; k < 3; k++) {
      for (x = 0; x < 2; x++) {
        uint8_t buf[16];
        X86pEmit e;
        Decoded d;
        x86p_emit_init(&e, buf, sizeof buf);
        x86p_emit_movups_load(&e, (X86pHostXmm)x, (X86pHostReg)b, disps[k]);
        d = emit_and_decode(&e);
        CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_MOVUPS &&
              d.ops[0].reg.value == (ZydisRegister)(ZYDIS_REGISTER_XMM0 + x) && reg_id(d.ops[1].mem.base) == b &&
              d.ops[1].mem.index == ZYDIS_REGISTER_NONE && d.ops[1].mem.disp.value == disps[k]);
        x86p_emit_init(&e, buf, sizeof buf);
        x86p_emit_movups_store(&e, (X86pHostReg)b, disps[k], (X86pHostXmm)x);
        d = emit_and_decode(&e);
        CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_MOVUPS &&
              d.ops[1].reg.value == (ZydisRegister)(ZYDIS_REGISTER_XMM0 + x) && reg_id(d.ops[0].mem.base) == b &&
              d.ops[0].mem.index == ZYDIS_REGISTER_NONE && d.ops[0].mem.disp.value == disps[k]);
        x86p_emit_init(&e, buf, sizeof buf);
        x86p_emit_movss_load(&e, (X86pHostXmm)x, (X86pHostReg)b, disps[k]);
        d = emit_and_decode(&e);
        CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_MOVSS &&
              d.ops[0].reg.value == (ZydisRegister)(ZYDIS_REGISTER_XMM0 + x) && reg_id(d.ops[1].mem.base) == b &&
              d.ops[1].size == 32 && d.ops[1].mem.disp.value == disps[k]);
        x86p_emit_init(&e, buf, sizeof buf);
        x86p_emit_half_load(&e, x ? kX64Movhps : kX64Movlps, (X86pHostXmm)x, (X86pHostReg)b, disps[k]);
        d = emit_and_decode(&e);
        CHECK(d.ok && d.insn.mnemonic == (x ? ZYDIS_MNEMONIC_MOVHPS : ZYDIS_MNEMONIC_MOVLPS) &&
              d.ops[0].reg.value == (ZydisRegister)(ZYDIS_REGISTER_XMM0 + x) && reg_id(d.ops[1].mem.base) == b &&
              d.ops[1].size == 64 && d.ops[1].mem.disp.value == disps[k]);
      }
    }
  }
  for (k = 0; k < 10; k++) {
    uint8_t buf[16];
    X86pEmit e;
    Decoded d;
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_packed_ps(&e, ops[k], kX64Xmm0, kX64Xmm1);
    d = emit_and_decode(&e);
    CHECK(d.ok && d.insn.mnemonic == want[k] && d.ops[0].reg.value == ZYDIS_REGISTER_XMM0 &&
          d.ops[1].reg.value == ZYDIS_REGISTER_XMM1);
  }
  {
    uint8_t buf[16];
    X86pEmit e;
    Decoded d;
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_movss_rr(&e, kX64Xmm1, kX64Xmm0);
    d = emit_and_decode(&e);
    CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_MOVSS && d.ops[0].reg.value == ZYDIS_REGISTER_XMM1 &&
          d.ops[1].reg.value == ZYDIS_REGISTER_XMM0);
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_shufps(&e, kX64Xmm0, kX64Xmm1, 0x1Bu);
    d = emit_and_decode(&e);
    CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_SHUFPS && d.ops[0].reg.value == ZYDIS_REGISTER_XMM0 &&
          d.ops[1].reg.value == ZYDIS_REGISTER_XMM1 && d.ops[2].imm.value.u == 0x1Bu);
  }
}

/*
 * All sixteen conditions, decoded.
 *
 * The condition number is added straight to a base opcode, so an off-by-one
 * here emits a DIFFERENT, perfectly valid conditional move -- CMOVB where
 * CMOVBE was meant. That never faults and never looks wrong in a register
 * dump; it just takes the wrong branch on some inputs and not others. Only
 * decoding each of the sixteen catches it.
 */
static void test_cmovcc_every_condition(void) {
  static const ZydisMnemonic want[16] = {ZYDIS_MNEMONIC_CMOVO,
                                         ZYDIS_MNEMONIC_CMOVNO,
                                         ZYDIS_MNEMONIC_CMOVB,
                                         ZYDIS_MNEMONIC_CMOVNB,
                                         ZYDIS_MNEMONIC_CMOVZ,
                                         ZYDIS_MNEMONIC_CMOVNZ,
                                         ZYDIS_MNEMONIC_CMOVBE,
                                         ZYDIS_MNEMONIC_CMOVNBE,
                                         ZYDIS_MNEMONIC_CMOVS,
                                         ZYDIS_MNEMONIC_CMOVNS,
                                         ZYDIS_MNEMONIC_CMOVP,
                                         ZYDIS_MNEMONIC_CMOVNP,
                                         ZYDIS_MNEMONIC_CMOVL,
                                         ZYDIS_MNEMONIC_CMOVNL,
                                         ZYDIS_MNEMONIC_CMOVLE,
                                         ZYDIS_MNEMONIC_CMOVNLE};
  unsigned cc;
  int dst;
  for (cc = 0; cc < 16u; cc++) {
    for (dst = 0; dst < kX64RegCount; dst++) {
      uint8_t buf[16];
      X86pEmit e;
      Decoded d;
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_cmovcc_r32_r32(&e, cc, (X86pHostReg)dst, kX64R10);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      CHECK(d.insn.mnemonic == want[cc]);
      /* Destination is the REG field and source the RM field. Swapping them
         decodes to a valid CMOV in the wrong direction. */
      CHECK(reg_id(d.ops[0].reg.value) == dst);
      CHECK(reg_id(d.ops[1].reg.value) == kX64R10);
    }
  }
}

/* ---- structure ---------------------------------------------------------- */

static void test_push_pop_every_register(void) {
  int r;
  for (r = 0; r < kX64RegCount; r++) {
    uint8_t buf[16];
    X86pEmit e;
    Decoded d;

    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_push_r64(&e, (X86pHostReg)r);
    d = emit_and_decode(&e);
    if (d.ok) {
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_PUSH);
      CHECK(reg_id(d.ops[0].reg.value) == r);
      CHECK(ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR64);
    }

    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_pop_r64(&e, (X86pHostReg)r);
    d = emit_and_decode(&e);
    if (d.ok) {
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_POP);
      CHECK(reg_id(d.ops[0].reg.value) == r);
    }
  }
}

/* A jump bound to an offset already emitted lands there: the way back from
   an out-of-line path, and one onto that jump. Checked by decoding the
   displacement, not by restating the arithmetic. */
static void test_bind_to_earlier_offset(void) {
  uint8_t buf[64];
  X86pEmit e;
  X86pEmitSite back, again;
  size_t target, jmp_at;
  Decoded d;
  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_ret(&e);
  target = x86p_emit_here(&e);
  x86p_emit_ret(&e);
  x86p_emit_ret(&e);
  jmp_at = x86p_emit_here(&e);
  back = x86p_emit_jmp_rel32(&e);
  x86p_emit_bind_to(&e, back, target);
  again = x86p_emit_jmp_rel32(&e);
  x86p_emit_bind_to(&e, again, jmp_at);
  CHECK(x86p_emit_ok(&e) && x86p_emit_sites_bound(&e));
  d = decode64(buf + jmp_at, back.end - jmp_at);
  CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_JMP &&
        (long long)back.end + d.ops[0].imm.value.s == (long long)target);
  d = decode64(buf + back.end, again.end - back.end);
  CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_JMP &&
        (long long)again.end + d.ops[0].imm.value.s == (long long)jmp_at);
}

/* A call bound like a jump: to a subroutine already emitted, and to one
   emitted after it. */
static void test_call_rel32(void) {
  uint8_t buf[64];
  X86pEmit e;
  X86pEmitSite back, ahead;
  size_t sub, back_at, ahead_at, later;
  Decoded d;
  x86p_emit_init(&e, buf, sizeof buf);
  sub = x86p_emit_here(&e);
  x86p_emit_ret(&e);
  back_at = x86p_emit_here(&e);
  back = x86p_emit_call_rel32(&e);
  x86p_emit_bind_to(&e, back, sub);
  ahead_at = x86p_emit_here(&e);
  ahead = x86p_emit_call_rel32(&e);
  x86p_emit_ret(&e);
  later = x86p_emit_here(&e);
  x86p_emit_bind(&e, ahead);
  x86p_emit_ret(&e);
  CHECK(x86p_emit_ok(&e) && x86p_emit_sites_bound(&e));
  d = decode64(buf + back_at, back.end - back_at);
  CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_CALL && back.end - back_at == 5u &&
        (long long)back.end + d.ops[0].imm.value.s == (long long)sub);
  d = decode64(buf + ahead_at, ahead.end - ahead_at);
  CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_CALL &&
        (long long)ahead.end + d.ops[0].imm.value.s == (long long)later);
}

static void test_ret(void) {
  uint8_t buf[16];
  X86pEmit e;
  Decoded d;
  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_ret(&e);
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_RET);
  }
}

static void test_alu_r64_imm8_stack_adjust(void) {
  static const struct {
    X86pHostAlu op;
    ZydisMnemonic want;
    int8_t imm;
  } kCases[] = {
      {kX64Sub, ZYDIS_MNEMONIC_SUB, 16}, {kX64Add, ZYDIS_MNEMONIC_ADD, 16}, {kX64Sub, ZYDIS_MNEMONIC_SUB, -8}};
  size_t i;
  for (i = 0; i < sizeof kCases / sizeof kCases[0]; i++) {
    uint8_t buf[16];
    X86pEmit e;
    Decoded d;
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_alu_r64_imm8(&e, kCases[i].op, kX64Rsp, kCases[i].imm);
    d = emit_and_decode(&e);
    if (d.ok) {
      CHECK(d.insn.mnemonic == kCases[i].want);
      CHECK(reg_id(d.ops[0].reg.value) == kX64Rsp);
      CHECK(ZydisRegisterGetClass(d.ops[0].reg.value) == ZYDIS_REGCLASS_GPR64);
      CHECK((int64_t)d.ops[1].imm.value.s == kCases[i].imm);
    }
  }
}

static void test_host_abi_argument_locations(void) {
  static const X86pHostReg system_v[] = {kX64Rdi, kX64Rsi, kX64Rdx, kX64Rcx, kX64R8, kX64R9};
  static const X86pHostReg win64[] = {kX64Rcx, kX64Rdx, kX64R8, kX64R9};
  unsigned index;
  for (index = 0u; index < sizeof system_v / sizeof system_v[0]; index++) {
    CHECK(x86p_jit_abi_arg(kX86pJitHostAbiSystemV, index) == system_v[index]);
  }
  for (index = 0u; index < sizeof win64 / sizeof win64[0]; index++) {
    CHECK(x86p_jit_abi_arg(kX86pJitHostAbiWin64, index) == win64[index]);
  }
  CHECK(x86p_jit_abi_call_frame_bytes(kX86pJitHostAbiSystemV) == 0);
  CHECK(x86p_jit_abi_call_frame_bytes(kX86pJitHostAbiWin64) == 48);
  CHECK(x86p_jit_abi_stack_arg_offset(4u) == 32);
}

/* One ABI's frame: the pushes in order, the call-frame reservation, the CPU
   pointer parked in RBX, and the exact reverse on leaving. */
static void
check_host_abi_frame(X86pJitHostAbi abi, const X86pHostReg *saved, unsigned nsaved, X86pHostReg arg0, uint64_t frame) {
  uint8_t buf[128];
  X86pEmit e;
  Decoded d;
  size_t offset = 0u;
  unsigned i;

  x86p_emit_init(&e, buf, sizeof buf);
  x86p_jit_abi_emit_enter(&e, abi, kX64Rbx);
  x86p_jit_abi_emit_leave(&e, abi, kX64Rbx);
  for (i = 0u; i < nsaved; i++) {
    d = decode_next(&e, &offset);
    check_unary_register(&d, ZYDIS_MNEMONIC_PUSH, saved[i]);
  }
  d = decode_next(&e, &offset);
  CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_SUB);
  if (d.ok) {
    CHECK(reg_id(d.ops[0].reg.value) == kX64Rsp);
    CHECK(d.ops[1].imm.value.u == frame);
  }
  d = decode_next(&e, &offset);
  CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
  if (d.ok) {
    CHECK(reg_id(d.ops[0].reg.value) == kX64Rbx);
    CHECK(reg_id(d.ops[1].reg.value) == (int)arg0);
  }
  d = decode_next(&e, &offset);
  CHECK(d.ok && d.insn.mnemonic == ZYDIS_MNEMONIC_ADD);
  if (d.ok) {
    CHECK(reg_id(d.ops[0].reg.value) == kX64Rsp);
    CHECK(d.ops[1].imm.value.u == frame);
  }
  for (i = nsaved; i-- > 0u;) {
    d = decode_next(&e, &offset);
    check_unary_register(&d, ZYDIS_MNEMONIC_POP, saved[i]);
  }
  CHECK(offset == e.len);
  /* Entry RSP is 8 mod 16; every call the block makes needs 0. */
  CHECK((8u + 8u * nsaved + frame) % 16u == 0u);
}

static void test_host_abi_frames(void) {
  static const X86pHostReg system_v[] = {kX64Rbx, kX64R14, kX64R15, kX64R12, kX64R13, kX64Rbp};
  static const X86pHostReg win64[] = {kX64Rbx, kX64R14, kX64R15, kX64R12, kX64R13, kX64Rbp, kX64Rsi, kX64Rdi};
  check_host_abi_frame(kX86pJitHostAbiSystemV, system_v, 6u, kX64Rdi, 8u);
  check_host_abi_frame(kX86pJitHostAbiWin64, win64, 8u, kX64Rcx, 56u);
}

static void test_win64_fifth_argument_slot(void) {
  uint8_t buf[32];
  X86pEmit e;
  Decoded d;
  x86p_emit_init(&e, buf, sizeof buf);
  x86p_jit_abi_emit_arg32_imm(&e, kX86pJitHostAbiWin64, 4u, 0x12345678u);
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
    CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
    CHECK(reg_id(d.ops[0].mem.base) == kX64Rsp);
    CHECK(d.ops[0].mem.disp.value == 32);
    CHECK(d.ops[1].imm.value.u == 0x12345678u);
  }
}

static void test_host_abi_pointer_arguments(void) {
  uint8_t buf[32];
  X86pEmit e;
  Decoded d;
  for (unsigned abi = kX86pJitHostAbiSystemV; abi <= kX86pJitHostAbiWin64; ++abi) {
    for (unsigned index = 0; index <= 4; ++index) {
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_jit_abi_emit_arg64_reg(&e, (X86pJitHostAbi)abi, index, kX64Rax);
      d = emit_and_decode(&e);
      if (!d.ok) {
        continue;
      }
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_MOV);
      CHECK(d.ops[0].size == 64);
      CHECK(reg_id(d.ops[1].reg.value) == kX64Rax);
      if (abi == kX86pJitHostAbiWin64 && index == 4) {
        CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
        CHECK(reg_id(d.ops[0].mem.base) == kX64Rsp);
        CHECK(d.ops[0].mem.disp.value == 32);
      } else {
        CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER);
        CHECK(reg_id(d.ops[0].reg.value) == (int)x86p_jit_abi_arg((X86pJitHostAbi)abi, index));
      }
    }
  }
}

#if X86P_TEST_CAN_EXECUTE_MS_ABI
typedef uint64_t(X86P_TEST_MS_ABI *MsAbiEntry)(uint32_t first);

static uint32_t X86P_TEST_MS_ABI
ms_abi_probe(uint32_t first, uint32_t second, uint32_t third, uint32_t fourth, uint32_t fifth) {
  return first + second * 3u + third * 5u + fourth * 7u + fifth * 11u;
}

static uint64_t X86P_TEST_MS_ABI
ms_abi_pointer_probe(uint32_t first, uint32_t second, uint32_t third, uint32_t fourth, const uint64_t *fifth) {
  return *fifth ^ (first + second * 3u + third * 5u + fourth * 7u);
}

static uint64_t execute_ms_abi_probe(uint64_t fifth, int pointer_argument) {
  JcCodeRegion region = {0};
  char reason[192] = {0};
  X86pEmit e;
  uint64_t result;
  if (jc_code_region_create(4096u, &region, reason, sizeof reason) != kJcCodeOk) {
    printf("    REFUSED Win64 ABI code memory: %s\n", reason);
    return UINT32_MAX;
  }
  x86p_emit_init(&e, region.write, region.size);
  x86p_jit_abi_emit_enter(&e, kX86pJitHostAbiWin64, kX64Rbx);
  x86p_emit_mov_r32_r32(&e, x86p_jit_abi_arg(kX86pJitHostAbiWin64, 0u), kX64Rbx);
  x86p_jit_abi_emit_arg32_imm(&e, kX86pJitHostAbiWin64, 1u, 13u);
  x86p_jit_abi_emit_arg32_imm(&e, kX86pJitHostAbiWin64, 2u, 17u);
  x86p_jit_abi_emit_arg32_imm(&e, kX86pJitHostAbiWin64, 3u, 19u);
  if (pointer_argument) {
    x86p_emit_mov_r64_imm64(&e, kX64Rax, fifth);
    x86p_jit_abi_emit_arg64_reg(&e, kX86pJitHostAbiWin64, 4u, kX64Rax);
  } else {
    x86p_jit_abi_emit_arg32_imm(&e, kX86pJitHostAbiWin64, 4u, (uint32_t)fifth);
  }
  x86p_emit_mov_r64_imm64(
      &e, kX64Rax, pointer_argument ? (uint64_t)(uintptr_t)&ms_abi_pointer_probe : (uint64_t)(uintptr_t)&ms_abi_probe);
  x86p_emit_call_r64(&e, kX64Rax);
  x86p_jit_abi_emit_leave(&e, kX86pJitHostAbiWin64, kX64Rbx);
  x86p_emit_ret(&e);
  if (!x86p_emit_ok(&e) || jc_code_publish(&region, x86p_emit_here(&e)) != kJcCodeOk) {
    jc_code_region_destroy(&region);
    return UINT32_MAX;
  }
  result = ((MsAbiEntry)(void *)region.exec)(11u);
  jc_code_region_destroy(&region);
  return result;
}
#endif

static void test_win64_executable_call_contract(void) {
#if X86P_TEST_CAN_EXECUTE_MS_ABI
  const uint32_t expected = 11u + 13u * 3u + 17u * 5u + 19u * 7u + 23u * 11u;
  CHECK(execute_ms_abi_probe(23u, 0) == expected);
  /* Prove the discriminator sees the other answer: the fifth stack argument
     participates in the result rather than the probe accidentally checking
     only the four register arguments. */
  CHECK(execute_ms_abi_probe(29u, 0) != expected);
#else
  printf("    SKIP: host Clang cannot execute an ms_abi discriminator\n");
  CHECK(1);
#endif
}

static void test_win64_executable_pointer_argument(void) {
#if X86P_TEST_CAN_EXECUTE_MS_ABI
  const uint64_t first = UINT64_C(0x1234567812345678);
  const uint64_t second = UINT64_C(0x8765432112345678);
  const uint64_t register_arguments = 11u + 13u * 3u + 17u * 5u + 19u * 7u;
  CHECK(execute_ms_abi_probe((uint64_t)(uintptr_t)&first, 1) == (first ^ register_arguments));
  CHECK(execute_ms_abi_probe((uint64_t)(uintptr_t)&second, 1) == (second ^ register_arguments));
  /* The same low 32 bits must not hide a truncated pointer or pointee. */
  CHECK(execute_ms_abi_probe((uint64_t)(uintptr_t)&second, 1) != (first ^ register_arguments));
#else
  printf("    SKIP: host Clang cannot execute an ms_abi discriminator\n");
  CHECK(1);
#endif
}

static void test_or_m16_imm16_sets_status_bits(void) {
  uint8_t buf[16];
  X86pEmit e;
  Decoded d;
  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_or_m16_imm16(&e, kX64Rbx, 0x8c, 0x0241u); /* IE | SF | C1 */
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_OR);
    CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
    CHECK(d.ops[0].size == 16);
    CHECK(reg_id(d.ops[0].mem.base) == kX64Rbx);
    CHECK((int32_t)d.ops[0].mem.disp.value == 0x8c);
    CHECK((uint64_t)d.ops[1].imm.value.u == 0x0241u);
  }
}

/* The forms a chained block exit uses on its slot: a budget stepped in memory,
   a 64-bit compare with the slot's address, and a jump through its host
   address. */
static void test_memory_counter_and_jump(void) {
  uint8_t buf[16];
  X86pEmit e;
  Decoded d;

  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_dec_m64(&e, kX64Rcx, -0x1230);
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_DEC);
    CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
    CHECK(d.ops[0].size == 64);
    CHECK(reg_id(d.ops[0].mem.base) == kX64Rcx);
    CHECK((int32_t)d.ops[0].mem.disp.value == -0x1230);
  }

  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_inc_m64(&e, kX64Rcx, 0x1230);
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_INC);
    CHECK(d.ops[0].size == 64);
    CHECK(reg_id(d.ops[0].mem.base) == kX64Rcx);
    CHECK((int32_t)d.ops[0].mem.disp.value == 0x1230);
  }

  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_alu_r64_mem(&e, kX64Cmp, kX64Rax, kX64Rcx, 0x40);
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_CMP);
    CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER);
    CHECK(reg_id(d.ops[0].reg.value) == kX64Rax);
    CHECK(d.ops[0].size == 64);
    CHECK(d.ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY);
    CHECK(reg_id(d.ops[1].mem.base) == kX64Rcx);
    CHECK((int32_t)d.ops[1].mem.disp.value == 0x40);
  }

  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_jmp_m64(&e, kX64R9, 8);
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_JMP);
    CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
    CHECK(d.ops[0].size == 64);
    CHECK(reg_id(d.ops[0].mem.base) == kX64R9);
    CHECK((int32_t)d.ops[0].mem.disp.value == 8);
  }

  {
    const X86pHostReg targets[] = {kX64Rdx, kX64R11};
    unsigned i;
    for (i = 0; i < 2u; i++) {
      x86p_emit_init(&e, buf, sizeof buf);
      x86p_emit_jmp_r64(&e, targets[i]);
      d = emit_and_decode(&e);
      if (d.ok) {
        CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_JMP);
        CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER);
        CHECK(d.ops[0].size == 64);
        CHECK(reg_id(d.ops[0].reg.value) == (int)targets[i]);
      }
    }
  }
}

/* The x87 forms the FLD backend lays down: fld dword/qword [r11], fstp tbyte
   [rsp], fld st(i). Decoded rather than byte-matched for the same reason the
   rest of this file is -- the REX.B for r11 and the SIB for rsp are exactly the
   traps a hand-written expectation shares. */
static void test_x87_forms(void) {
  uint8_t buf[16];
  X86pEmit e;
  Decoded d;
  int i;

  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_x87_m(&e, 0xD9u, 0u, kX64R11, 0); /* fld dword [r11] */
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_FLD);
    CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
    CHECK(d.ops[0].size == 32);
    CHECK(reg_id(d.ops[0].mem.base) == kX64R11);
  }

  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_x87_m(&e, 0xDDu, 0u, kX64R11, 0); /* fld qword [r11] */
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_FLD);
    CHECK(d.ops[0].size == 64);
    CHECK(reg_id(d.ops[0].mem.base) == kX64R11);
  }

  x86p_emit_init(&e, buf, sizeof buf);
  x86p_emit_x87_m(&e, 0xDBu, 7u, kX64Rsp, 0); /* fstp tbyte [rsp] */
  d = emit_and_decode(&e);
  if (d.ok) {
    CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_FSTP);
    CHECK(d.ops[0].size == 80);
    CHECK(reg_id(d.ops[0].mem.base) == kX64Rsp);
    CHECK(d.ops[0].mem.index == ZYDIS_REGISTER_NONE);
  }

  for (i = 0; i < 8; i++) {
    x86p_emit_init(&e, buf, sizeof buf);
    x86p_emit_x87_reg(&e, 0xD9u, (uint8_t)(0xC0u | i)); /* fld st(i) */
    d = emit_and_decode(&e);
    if (d.ok) {
      CHECK(d.insn.mnemonic == ZYDIS_MNEMONIC_FLD);
      CHECK(d.ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER);
      CHECK(reg_id(d.ops[0].reg.value) == i); /* ST(i) ids run 0..7 */
    }
  }
}

/* ---- the negative: overflow is reported, not truncated ------------------ */

static void test_overflow_is_sticky_and_never_writes_past_the_end(void) {
  uint8_t buf[4];
  uint8_t guard[8];
  X86pEmit e;
  int i;

  memset(guard, 0xCD, sizeof guard);

  x86p_emit_init(&e, buf, sizeof buf);
  CHECK(x86p_emit_ok(&e));

  /* Five 5-byte MOVs into a 4-byte buffer: the first must not fit. */
  for (i = 0; i < 5; i++) {
    x86p_emit_mov_r32_imm32(&e, kX64Rax, 0x11111111u);
  }
  CHECK(!x86p_emit_ok(&e));
  CHECK(e.len <= sizeof buf);

  /* STICKY. A later small emit that would fit must not clear the failure --
     otherwise a caller checking once at the end sees a clean result over a
     block with a hole in the middle. */
  x86p_emit_ret(&e);
  CHECK(!x86p_emit_ok(&e));

  /* A null buffer is overflowed from the start rather than a crash. */
  x86p_emit_init(&e, NULL, 64);
  CHECK(!x86p_emit_ok(&e));
  x86p_emit_ret(&e);
  CHECK(!x86p_emit_ok(&e));

  for (i = 0; i < (int)sizeof guard; i++) {
    CHECK(guard[i] == 0xCD);
  }
}

int main(void) {
  RUN(test_mov_r32_r32_every_pair);
  RUN(test_mov_r64_r64_is_64_bit);
  RUN(test_mov_r32_imm32);
  RUN(test_load32_every_base_and_displacement);
  RUN(test_store32_every_base_and_displacement);
  RUN(test_store64_is_a_qword_store);
  RUN(test_store8_imm_is_a_byte_store);
  RUN(test_alu_r32_r32_every_op);
  RUN(test_alu_r32_imm32_every_op);
  RUN(test_test_r32_r32);
  RUN(test_cmovcc_every_condition);
  RUN(test_push_pop_every_register);
  RUN(test_alu_r64_imm8_stack_adjust);
  RUN(test_memory_counter_and_jump);
  RUN(test_call_rel32);
  RUN(test_shift_every_op_and_register);
  RUN(test_load64_every_base_and_displacement);
  RUN(test_host_mem_every_form);
  RUN(test_imul_and_test_immediate);
  RUN(test_packed_single);
  RUN(test_host_abi_argument_locations);
  RUN(test_host_abi_frames);
  RUN(test_win64_fifth_argument_slot);
  RUN(test_host_abi_pointer_arguments);
  RUN(test_win64_executable_call_contract);
  RUN(test_win64_executable_pointer_argument);
  RUN(test_or_m16_imm16_sets_status_bits);
  RUN(test_x87_forms);
  RUN(test_bind_to_earlier_offset);
  RUN(test_ret);
  RUN(test_overflow_is_sticky_and_never_writes_past_the_end);

  printf("\n%d check(s), %d failure(s) in %d test(s)\n", g_checks, g_failed, g_test_failed);
  printf("%lu instruction(s) decoded by the Zydis oracle\n", g_decoded);
  if (g_decoded == 0u) {
    printf("REFUSED: the oracle decoded nothing; these results mean nothing\n");
    return 1;
  }
  return g_failed ? 1 : 0;
}
