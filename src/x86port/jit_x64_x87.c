/*
 * jit_x64_x87.c -- native x87 emission for the x86-64 JIT backend.
 *
 * The hottest forms first try jit_x64_x87_inline.c's inline register-file
 * sequence; every case it guards against jumps to the helper sequence emitted
 * here, which remains the complete implementation.
 *
 * See jit_x64_x87.h for the scope. Every emitted sequence widens its operands
 * inline and then calls the same x86p_x87_* helper the interpreter calls, so
 * the reverse flag, the ZE/IE/SF status bits, the divide-by-zero infinity, the
 * result tag and TOP stay that one module's business -- jit.verify compares the
 * full x87 state on every block end and would fail on the first divergence.
 */
#include "jit_x64_x87.h"
#include "jit_x64_x87_inline.h"

#include "cpu.h"
#include "emit_x64.h"
#include "jit_x64_gpr.h"
#include "x87.h"

#include <stddef.h>
#include <stdint.h>

/* The X86pX87 sub-struct, and where it lives in X86pCpu. */
static int32_t x87_off(void) {
  return (int32_t)offsetof(X86pCpu, x87);
}

/* ---- shared emission helpers ----------------------------------------- */

/* First argument to every x86p_x87_* helper. */
static void x87_lea_self(X86pEmit *e) {
  x86p_emit_lea64(e, X86P_JIT_HOST_ARG0, CPU_REG, x87_off());
}

/* mov rax, imm64(fn); call rax. */
static void x87_call(X86pEmit *e, const void *fn) {
  x86p_emit_mov_r64_imm64(e, kX64Rax, (uint64_t)(uintptr_t)fn);
  x86p_emit_call_r64(e, kX64Rax);
}

/* Keep long double out of the generated-code ABI. System V passes an 80-bit
 * long double by value in memory while Win64 passes non-register-sized values
 * indirectly. These pointer-valued adapters give both emitters one ordinary
 * register-argument contract and dereference only inside compiler-generated C.
 *
 * TWO KINDS OF SCRATCH, AND THEY ARE NOT THE SAME BYTES. A value read out of
 * the register file by x86p_x87_get is the host's own `long double`. A memory
 * operand widened by the host `fld`/`fstp tbyte` pair is the ten-byte x87
 * format. On a host whose `long double` IS that format the two coincide, which
 * hid the difference; where it is IEEE binary128 -- Android x86_64 -- reading
 * the widened bytes as a `long double` produced garbage values and status.
 * The `_f80` adapters take the widened form and decode it through the one
 * owner of that conversion. */
static int jit_x87_push(X86pX87 *x87, const long double *value) {
  return x86p_x87_push(x87, *value);
}

static int jit_x87_push_f80(X86pX87 *x87, const uint8_t f80[10]) {
  return x86p_x87_push(x87, x86p_x87_from_f80(f80));
}

static int jit_x87_set(X86pX87 *x87, uint32_t index, const long double *value) {
  return x86p_x87_set(x87, (int)index, *value);
}

static int jit_x87_arith_value(X86pX87 *x87, uint32_t operation_destination_reverse, long double source) {
  X86pX87Op operation = (X86pX87Op)(operation_destination_reverse & 0xFFu);
  int destination = (int)((operation_destination_reverse >> 8) & 0xFFu);
  int reverse = (int)((operation_destination_reverse >> 16) & 1u);
  return x86p_x87_arith(x87, operation, destination, source, reverse);
}

static int jit_x87_arith_f80(X86pX87 *x87, uint32_t operation_destination_reverse, const uint8_t f80[10]) {
  return jit_x87_arith_value(x87, operation_destination_reverse, x86p_x87_from_f80(f80));
}

/*
 * FADD/FSUB/FMUL/FDIV with a STACK-REGISTER source, as one call.
 *
 * The three steps this replaces -- read ST(i), do the arithmetic, pop -- were
 * three emitted `mov rax, imm64; call rax` pairs around a 16-byte stack slot
 * the value was written to and read straight back out of. Register-source
 * arithmetic is most of the x87 this engine runs (FMULP and FADDP dominate the
 * Dead Zone route), so that call-per-step shape was paying host call overhead
 * and an 80-bit memory round trip for work that is one instruction.
 *
 * It is composition, not a second implementation: the same x86p_x87_get,
 * x86p_x87_arith and x86p_x87_pop run in the same order, so the stack-fault
 * rule below and every status bit stay those owners' business. jit.verify
 * compares the whole x87 state at each block end and would name the first
 * divergence.
 *
 * AN EMPTY SOURCE REGISTER IS A WHOLE NO-OP -- no arithmetic AND no pop, which
 * is what the emitted skip branch did by jumping past both.
 */
static int jit_x87_arith_reg(X86pX87 *x87, uint32_t operation_destination_reverse, uint32_t source_and_pops) {
  const int source = (int)(source_and_pops & 0xFFu);
  unsigned pops = (source_and_pops >> 8) & 0xFFu;
  long double value;
  int ok;
  if (!x86p_x87_get(x87, source, &value)) {
    return 0;
  }
  ok = jit_x87_arith_value(x87, operation_destination_reverse, value);
  while (pops--) {
    x86p_x87_pop(x87, NULL);
  }
  return ok;
}

static int jit_x87_compare_f80(X86pX87 *x87, const uint8_t f80[10]) {
  return x86p_x87_compare(x87, x86p_x87_from_f80(f80));
}

static uint32_t jit_x87_to_f32(const X86pX87 *x87, const long double *value) {
  return x86p_x87_to_f32(x87, *value);
}

static uint64_t jit_x87_to_f64(const X86pX87 *x87, const long double *value) {
  return x86p_x87_to_f64(x87, *value);
}

static uint64_t jit_x87_to_i16(X86pX87 *x87, const long double *value) {
  return x86p_x87_to_i16(x87, *value);
}
static uint64_t jit_x87_to_i32(X86pX87 *x87, const long double *value) {
  return x86p_x87_to_i32(x87, *value);
}
static uint64_t jit_x87_to_i64(X86pX87 *x87, const long double *value) {
  return x86p_x87_to_i64(x87, *value);
}

static int32_t x87_scratch_off(void) {
  return X86P_JIT_HOST_CALL_FRAME_BYTES;
}

static void x87_lea_scratch(X86pEmit *e, X86pHostReg destination) {
  x86p_emit_lea64(e, destination, kX64Rsp, x87_scratch_off());
}

void emit_x87_constant(BlockCtx *c, const X86pInsn *insn) {
  X87Inline fast;
  x87_inline_constant(c, insn, &fast);
  if (!x87_inline_begin_slow(c, &fast)) {
    return;
  }
  x87_lea_self(c->e);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG1, insn->x87);
  x87_call(c->e, (const void *)&x86p_x87_push_constant);
  x87_inline_end(c, &fast);
}

/* x86p_x87_status into ECX: the stored word with TOP merged into bits 11..13.
   EAX is scratch. */
static void x87_inline_status_word(BlockCtx *c) {
  X86pEmit *e = c->e;
  const int32_t status = (int32_t)(offsetof(X86pCpu, x87) + offsetof(X86pX87, status));
  x86p_emit_load16_zx(e, kX64Rcx, CPU_REG, status);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rcx, ~(7u << X86P_X87_TOP_SHIFT) & 0xFFFFu);
  x87_load_top(c);
  x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rax, (uint8_t)X86P_X87_TOP_SHIFT);
  x86p_emit_alu_r32_r32(e, kX64Or, kX64Rcx, kX64Rax);
}

/* FNSTSW AX, which calls nothing and so keeps the mirror: written to AX with EAX's upper half kept. */
static void x87_inline_status_ax(BlockCtx *c) {
  x87_inline_status_word(c);
  gpr_store(c, kX86pEax, kX64Rcx, 2);
  c->x87_kept = 1;
}

/* FNSTSW AX: the status word with the live TOP merged in, as x86p_x87_status
   builds it, stored to AX with EAX's upper half kept, like
   x86p_reg_write(..., width=2). No call, so the mirror survives it, and none
   of this materialises or changes the separate integer EFLAGS model. */
void emit_x87_status_ax(BlockCtx *c) {
  x87_inline_status_ax(c);
}

/* FNCLEX changes no integer flags or registers. The shared semantic owner
   clears precisely the architectural exception/busy mask in the guest x87
   status field and leaves every other x87 field untouched. */
void emit_x87_clear_exceptions(BlockCtx *c) {
  x87_lea_self(c->e);
  x87_call(c->e, (const void *)&x86p_x87_clear_exceptions);
}

/* fld dword/qword [r11] (D9 /0 or DD /0); fstp tbyte into the ABI-owned scratch
   slot. The widen-and-spill leaves the host x87 stack balanced and an 80-bit
   copy of the memory float for the pointer-valued helper adapter. */
static void x87_widen_mem_to_scratch(X86pEmit *e, int w, int integer) {
  x86p_emit_x87_m(e, integer ? (w == 4 ? 0xDBu : 0xDFu) : (w == 4 ? 0xD9u : 0xDDu), 0u, HOSTPTR_REG, 0);
  x86p_emit_x87_m(e, 0xDBu, 7u, kX64Rsp, x87_scratch_off());
}

/* ---- emission -------------------------------------------------------- */

/*
 * FLD -- push a float onto the x87 stack.
 *
 * The value is widened to 80 bits by the host `fld` (exact for every 32- and
 * 64-bit float) and handed to x86p_x87_push, which owns the overflow flags, the
 * tag and TOP exactly as it does for the interpreter. The FLD ST(i) form reads
 * the source with x86p_x87_get first and pushes nothing when that register is
 * empty -- the interpreter's own order, because the push would renumber the
 * position being read.
 *
 * A 16-byte scratch slot is opened on the stack for the long double. On Win64
 * it sits above the active shadow/stack-argument area; on System V it begins at
 * RSP. `sub rsp, 16` keeps the 16-byte alignment a CALL needs. The memory
 * form's bounds check runs BEFORE the sub, so the fault stub -- which restores
 * the ABI frame and returns -- is never reached with the slot still open.
 */
void emit_x87_load(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *o = &insn->operand[0];
  X87Inline fast;

  if (o->kind == kX86pOperandMem) {
    const int w = o->size; /* 4 or 8 -- can_emit gate */
    emit_mem_prepare_w(c, o, insn_eip, w);
    x87_inline_load(c, insn, &fast);
    if (!x87_inline_begin_slow(c, &fast)) {
      return;
    }
    x86p_emit_alu_r64_imm8(e, kX64Sub, kX64Rsp, 16);
    if (insn->x87 == kX86pX87InsnLoadInt) {
      x86p_emit_x87_m(e, w == 4 ? 0xDB : 0xDF, w == 8 ? 5 : 0, HOSTPTR_REG, 0);
      x86p_emit_x87_m(e, 0xDB, 7, kX64Rsp, x87_scratch_off());
    } else {
      x87_widen_mem_to_scratch(e, w, 0);
    }
    x87_lea_self(e);
    x87_lea_scratch(e, X86P_JIT_HOST_ARG1);
    x87_call(e, (const void *)&jit_x87_push_f80);
    x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);
    x87_inline_end(c, &fast);
    return;
  }

  /* FLD ST(i): x86p_x87_get(&cpu->x87, i, &slot); push only when it succeeded. */
  x87_inline_load(c, insn, &fast);
  if (!x87_inline_begin_slow(c, &fast)) {
    return;
  }
  x86p_emit_alu_r64_imm8(e, kX64Sub, kX64Rsp, 16);
  x87_lea_self(e);
  x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, (uint32_t)o->reg);
  x87_lea_scratch(e, X86P_JIT_HOST_ARG2);
  x87_call(e, (const void *)&x86p_x87_get);
  x86p_emit_test_r32_r32(e, kX64Rax, kX64Rax);
  {
    X86pEmitSite skip = x86p_emit_jcc_rel32(e, 0x4u); /* jz: source register was empty */
    x87_lea_self(e);
    x87_lea_scratch(e, X86P_JIT_HOST_ARG1);
    x87_call(e, (const void *)&jit_x87_push);
    x86p_emit_bind(e, skip);
  }
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);
  x87_inline_end(c, &fast);
}

/*
 * FADD / FSUB / FMUL / FDIV (+R, +P), in two shapes that want different code.
 *
 * A MEMORY source is widened to 80 bits by a host `fld` into a 16-byte stack
 * slot, and a pointer-valued adapter hands it to x86p_x87_arith -- which keeps
 * the host's by-value long double convention, different on each ABI, out of
 * emitted code.
 *
 * A REGISTER source has no value to carry at all, only an index, so the whole
 * instruction is one call to jit_x87_arith_reg. That is where the empty-source
 * rule now lives too: an empty ST(i) is a whole no-op, no arithmetic and no
 * pop, which the emitted code used to express as a branch past both.
 */
void emit_x87_arith(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *o0 = &insn->operand[0];
  const int two_op = (insn->operands == 2);
  const int dst = two_op ? o0->reg : 0; /* mem and short reg form accumulate into ST(0) */
  const uint32_t operation_destination_reverse =
      (uint32_t)insn->x87_op | ((uint32_t)dst << 8) | ((uint32_t)insn->x87_reverse << 16);
  X87Inline fast;
  int i;

  if (o0->kind != kX86pOperandMem) {
    /* Read ST(i), operate and pop in ONE call -- see jit_x87_arith_reg. The
       16-byte scratch slot the memory form opens is not needed: the source is
       a register INDEX, so no 80-bit value crosses the emitted boundary. */
    const uint32_t source = (uint32_t)(two_op ? insn->operand[1].reg : o0->reg);
    x87_inline_arith(c, insn, &fast);
    if (!x87_inline_begin_slow(c, &fast)) {
      return;
    }
    x87_lea_self(e);
    x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, operation_destination_reverse);
    x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG2, source | ((uint32_t)insn->x87_pops << 8));
    x87_call(e, (const void *)&jit_x87_arith_reg);
    x87_inline_end(c, &fast);
    return;
  }

  emit_mem_prepare_w(c, o0, insn_eip, o0->size);
  x87_inline_arith(c, insn, &fast);
  if (!x87_inline_begin_slow(c, &fast)) {
    return;
  }
  x86p_emit_alu_r64_imm8(e, kX64Sub, kX64Rsp, 16);
  x87_widen_mem_to_scratch(e, o0->size, insn->x87_mem_int);
  x87_lea_self(e);
  x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, operation_destination_reverse);
  x87_lea_scratch(e, X86P_JIT_HOST_ARG2);
  x87_call(e, (const void *)&jit_x87_arith_f80);
  for (i = 0; i < (int)insn->x87_pops; i++) {
    x87_lea_self(e);
    x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, 0u);
    x87_call(e, (const void *)&x86p_x87_pop);
  }
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);
  x87_inline_end(c, &fast);
}

/*
 * FCOM / FCOMP m32/m64. The memory access is validated before opening the
 * outgoing long-double stack slot so the shared fault stub always observes
 * the post-prologue RSP. A host FLD widens the operand exactly and
 * x86p_x87_compare remains the sole owner of C0/C2/C3, NaN and empty-ST(0)
 * status semantics. FCOMP then pops through the same stack owner as the
 * interpreter. Neither comparison nor pop changes integer EFLAGS.
 */
void emit_x87_compare_mem(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *o0 = &insn->operand[0];
  X87Inline fast;
  int i;

  emit_mem_prepare_w(c, o0, insn_eip, o0->size);
  x87_inline_compare_mem(c, insn, &fast);
  if (!x87_inline_begin_slow(c, &fast)) {
    return;
  }
  x86p_emit_alu_r64_imm8(e, kX64Sub, kX64Rsp, 16);
  x87_widen_mem_to_scratch(e, o0->size, insn->x87_mem_int);
  x87_lea_self(e);
  x87_lea_scratch(e, X86P_JIT_HOST_ARG1);
  x87_call(e, (const void *)&jit_x87_compare_f80);
  for (i = 0; i < (int)insn->x87_pops; i++) {
    x87_lea_self(e);
    x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, 0u);
    x87_call(e, (const void *)&x86p_x87_pop);
  }
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);
  x87_inline_end(c, &fast);
}

/*
 * FST ST(i) / FSTP ST(i): read ST(0), copy it into ST(i), pop when the P form.
 * Both slots are 80-bit so nothing rounds. An empty ST(0) is a stack fault the
 * interpreter turns into a no-op.
 */
void emit_x87_store_reg(BlockCtx *c, const X86pInsn *insn) {
  X86pEmit *e = c->e;
  const X86pOperand *o0 = &insn->operand[0];
  X86pEmitSite skip;
  X87Inline fast;
  int i;

  x87_inline_store_reg(c, insn, &fast);
  if (!x87_inline_begin_slow(c, &fast)) {
    return;
  }
  x86p_emit_alu_r64_imm8(e, kX64Sub, kX64Rsp, 16);
  x87_lea_self(e);
  x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, 0u);
  x87_lea_scratch(e, X86P_JIT_HOST_ARG2);
  x87_call(e, (const void *)&x86p_x87_get);
  x86p_emit_test_r32_r32(e, kX64Rax, kX64Rax);
  skip = x86p_emit_jcc_rel32(e, 0x4u); /* jz: ST(0) empty */
  x87_lea_self(e);
  x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, (uint32_t)o0->reg);
  x87_lea_scratch(e, X86P_JIT_HOST_ARG2);
  x87_call(e, (const void *)&jit_x87_set);
  for (i = 0; i < (int)insn->x87_pops; i++) {
    x87_lea_self(e);
    x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, 0u);
    x87_call(e, (const void *)&x86p_x87_pop);
  }
  x86p_emit_bind(e, skip);
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);
  x87_inline_end(c, &fast);
}

/*
 * FST m32/m64 / FSTP m32/m64.
 *
 * ORDER MATTERS. The interpreter reads ST(0) and, only if it is not empty,
 * narrows and writes memory. An empty ST(0) never touches memory, so it never
 * faults on a bad address. This emits the same order: x86p_x87_get into a stack
 * slot, then -- if it succeeded -- x86p_x87_to_f32/f64 (which now round by the
 * guest control word), then the bounds check, then the store, then the pop.
 *
 * The scratch slot is released BEFORE emit_mem_prepare_w so its fault stub sees
 * the post-prologue RSP; the narrowed bits survive that in R9, which the
 * address path (RAX/RDI/R10/R11) does not touch.
 */
void emit_x87_store_mem(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *o0 = &insn->operand[0];
  const int w = o0->size; /* 4 or 8 -- gate */
  X86pEmitSite empty;
  X86pEmitSite done;
  X87Inline fast;
  int i;

  x87_inline_store_mem(c, insn, insn_eip, &fast);
  if (!x87_inline_begin_slow(c, &fast)) {
    return;
  }
  x86p_emit_alu_r64_imm8(e, kX64Sub, kX64Rsp, 16);
  x87_lea_self(e);
  x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, 0u);
  x87_lea_scratch(e, X86P_JIT_HOST_ARG2);
  x87_call(e, (const void *)&x86p_x87_get);
  x86p_emit_test_r32_r32(e, kX64Rax, kX64Rax);
  empty = x86p_emit_jcc_rel32(e, 0x4u); /* jz: ST(0) empty -> no store, no pop, no fault */

  x87_lea_self(e);
  x87_lea_scratch(e, X86P_JIT_HOST_ARG1);
  x87_call(e,
           insn->x87 == kX86pX87InsnStoreInt
               ? (w == 2   ? (const void *)&jit_x87_to_i16
                  : w == 4 ? (const void *)&jit_x87_to_i32
                           : (const void *)&jit_x87_to_i64)
               : (w == 4 ? (const void *)&jit_x87_to_f32 : (const void *)&jit_x87_to_f64));
  x86p_emit_mov_r64_r64(e, kX64R9, kX64Rax);
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);

  emit_mem_prepare_w(c, o0, insn_eip, w);
  if (w == 2) {
    x86p_emit_store16_reg(e, HOSTPTR_REG, 0, kX64R9);
  } else if (w == 4) {
    x86p_emit_store32(e, HOSTPTR_REG, 0, kX64R9);
  } else {
    x86p_emit_store64(e, HOSTPTR_REG, 0, kX64R9);
  }
  for (i = 0; i < (int)insn->x87_pops; i++) {
    x87_lea_self(e);
    x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, 0u);
    x87_call(e, (const void *)&x86p_x87_pop);
  }
  done = x86p_emit_jmp_rel32(e);

  x86p_emit_bind(e, empty);
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);
  x86p_emit_bind(e, done);
  x87_inline_end(c, &fast);
}

/*
 * FLD m80 / FSTP m80 -- the ten-byte operand, copied rather than converted.
 *
 * The x64 backend alone admits these: the AArch64 and wasm emitters hand a
 * memory operand to their helpers as 64 bits, which ten bytes do not fit. Here
 * the bytes are already addressable, so the load passes the operand's host
 * pointer straight to jit_x87_push_f80 -- the decode every widened m32/m64
 * operand above goes through -- and no inline mirror form exists for either,
 * so emit_x87 flushes the mirror first.
 *
 * The store keeps the interpreter's order, as emit_x87_store_mem does: read
 * ST(0), and only when it is not empty encode it, bounds-check the ten bytes,
 * write them and pop. An empty ST(0) touches no memory and faults on nothing.
 * The encoding crosses emit_mem_prepare_w in R9 (bytes 0-7) and R8 (bytes 8-9),
 * which the address path does not touch.
 */
int x64_x87_m80_is_emittable(const X86pInsn *insn) {
  const X86pOperand *o0 = &insn->operand[0];
  return x87_values_are_emittable() && (insn->x87 == kX86pX87InsnLoad || insn->x87 == kX86pX87InsnStore) &&
         !insn->x87_mem_int && insn->operands == 1 && o0->kind == kX86pOperandMem && o0->size == 10 && !o0->addr16;
}

int x64_x87_is_emittable(const X86pInsn *insn) {
  return x87_register_is_emittable(insn) || x87_fn_is_emittable(insn) || x87_control_is_emittable(insn) ||
         (insn->x87 == kX86pX87InsnWait && insn->operands == 0) || x87_load_is_emittable(insn) ||
         x87_arith_is_emittable(insn) || x87_store_reg_is_emittable(insn) || x87_store_mem_is_emittable(insn) ||
         x87_compare_mem_is_emittable(insn) || x87_constant_is_emittable(insn) || x87_status_ax_is_emittable(insn) ||
         x87_clear_exceptions_is_emittable(insn) || x87_compare_flags_is_emittable(insn) ||
         x64_x87_m80_is_emittable(insn);
}

/* ST(0) as its ten-byte encoding; 0, and nothing written, when it is empty. */
static int jit_x87_top_f80(const X86pX87 *x87, uint8_t f80[10]) {
  X86pX87Reg value;
  if (!x86p_x87_get_raw(x87, 0, &value)) {
    return 0;
  }
  x86p_x87_reg_to_f80(value, f80);
  return 1;
}

static void emit_x87_m80(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *o0 = &insn->operand[0];
  X86pEmitSite empty;
  X86pEmitSite done;
  int i;

  if (insn->x87 == kX86pX87InsnLoad) {
    emit_mem_prepare_w(c, o0, insn_eip, 10);
    x87_lea_self(e);
    x86p_emit_mov_r64_r64(e, X86P_JIT_HOST_ARG1, HOSTPTR_REG);
    x87_call(e, (const void *)&jit_x87_push_f80);
    return;
  }
  x86p_emit_alu_r64_imm8(e, kX64Sub, kX64Rsp, 16);
  x87_lea_self(e);
  x87_lea_scratch(e, X86P_JIT_HOST_ARG1);
  x87_call(e, (const void *)&jit_x87_top_f80);
  x86p_emit_test_r32_r32(e, kX64Rax, kX64Rax);
  empty = x86p_emit_jcc_rel32(e, 0x4u); /* jz: ST(0) empty -> no store, no pop, no fault */
  x86p_emit_load64(e, kX64R9, kX64Rsp, x87_scratch_off());
  x86p_emit_load16_zx(e, kX64R8, kX64Rsp, x87_scratch_off() + 8);
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);
  emit_mem_prepare_w(c, o0, insn_eip, 10);
  x86p_emit_store64(e, HOSTPTR_REG, 0, kX64R9);
  x86p_emit_store16_reg(e, HOSTPTR_REG, 8, kX64R8);
  for (i = 0; i < (int)insn->x87_pops; i++) {
    x87_lea_self(e);
    x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG1, 0u);
    x87_call(e, (const void *)&x86p_x87_pop);
  }
  done = x86p_emit_jmp_rel32(e);
  x86p_emit_bind(e, empty);
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 16);
  x86p_emit_bind(e, done);
}

void emit_x87_control(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  const int32_t offset = (int32_t)(offsetof(X86pCpu, x87) + offsetof(X86pX87, control));
  emit_mem_prepare_w(c, &insn->operand[0], insn_eip, 2);
  if (insn->x87 == kX86pX87InsnLoadControl) {
    x86p_emit_load16_zx(c->e, kX64Rdx, HOSTPTR_REG, 0);
    x86p_emit_store16_reg(c->e, CPU_REG, offset, kX64Rdx);
  } else if (insn->x87 == kX86pX87InsnStoreControl) {
    x86p_emit_load16_zx(c->e, kX64Rdx, CPU_REG, offset);
    x86p_emit_store16_reg(c->e, HOSTPTR_REG, 0, kX64Rdx);
  } else {
    x87_inline_status_word(c);
    x86p_emit_store16_reg(c->e, HOSTPTR_REG, 0, kX64Rcx);
  }
}

/* An empty register leaves the flags as they were, and they are recorded again
   as the word they stand for: the translator then knows the record is Explicit
   after every FCOMI. */
static void x87_compare_flags_call(X86pCpu *cpu, uint32_t index, uint32_t pops) {
  x86p_flags_set_explicit(&cpu->flags, x86p_eflags(&cpu->flags));
  x86p_x87_compare_flags_pop(&cpu->x87, &cpu->flags, (int)index, pops);
}

/* FCOMI/FUCOMI(P) through the helper: the inline form's slow path. */
static void emit_x87_compare_flags(BlockCtx *c, const X86pInsn *insn) {
  const int index = insn->operands == 2 ? insn->operand[1].reg : insn->operand[0].reg;
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG1, (uint32_t)index);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG2, insn->x87_pops);
  x87_call(c->e, (const void *)&x87_compare_flags_call);
}

void emit_x87_fn(BlockCtx *c, const X86pInsn *insn) {
  x87_lea_self(c->e);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG1, insn->x87_fn);
  x87_call(c->e, (const void *)&x86p_x87_apply_fn);
}

/* FSQRT inline, with the helper as the slow path. */
static void emit_x87_fn_inline(BlockCtx *c, const X86pInsn *insn) {
  X87Inline fast;
  x87_inline_fn(c, insn, &fast);
  if (!x87_inline_begin_slow(c, &fast)) {
    return;
  }
  emit_x87_fn(c, insn);
  x87_inline_end(c, &fast);
}

/* FXCH, FCHS, FABS and the register compares, FCOMI's included: inline, with
   the helper as the slow path. FTST has no inline form and takes the helper alone. */
static void emit_x87_register_inline(BlockCtx *c, const X86pInsn *insn) {
  X87Inline fast;
  x87_inline_register(c, insn, &fast);
  if (!x87_inline_begin_slow(c, &fast)) {
    return;
  }
  if (x87_compare_flags_is_emittable(insn)) {
    emit_x87_compare_flags(c, insn);
  } else {
    emit_x87_register(c, insn);
  }
  x87_inline_end(c, &fast);
}

/*
 * One X87 instruction. The forms with an inline path keep the host-stack
 * mirror (jit_x64_x87_inline.h) across themselves, and pop it themselves when
 * a shape has no inline form; the rest call a helper, so the mirror is popped
 * first. FWAIT emits nothing, and FLDCW/FNSTCW only move a word, so both keep it.
 */
void emit_x87(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  if (insn->x87 == kX86pX87InsnWait) {
    /* The synchronous, masked-exception model has no pending work. */
    c->x87_kept = 1;
    return;
  }
  if (x87_arith_is_emittable(insn)) {
    emit_x87_arith(c, insn, insn_eip);
  } else if (x87_store_reg_is_emittable(insn)) {
    emit_x87_store_reg(c, insn);
  } else if (x87_store_mem_is_emittable(insn)) {
    emit_x87_store_mem(c, insn, insn_eip);
  } else if (x87_load_is_emittable(insn)) {
    emit_x87_load(c, insn, insn_eip);
  } else if (x87_register_is_emittable(insn) || x87_compare_flags_is_emittable(insn)) {
    emit_x87_register_inline(c, insn);
  } else if (x87_compare_mem_is_emittable(insn)) {
    emit_x87_compare_mem(c, insn, insn_eip);
  } else if (x87_constant_is_emittable(insn)) {
    emit_x87_constant(c, insn);
  } else if (x87_status_ax_is_emittable(insn)) {
    emit_x87_status_ax(c);
  } else if (x87_fn_is_emittable(insn) && insn->x87_fn == kX86pX87FnSqrt) {
    emit_x87_fn_inline(c, insn);
  } else if (x87_control_is_emittable(insn)) {
    /* FLDCW/FNSTCW move a word and call nothing. The inline forms
       after it compare the new guest control word themselves. */
    emit_x87_control(c, insn, insn_eip);
    c->x87_kept = 1;
  } else {
    x87_cache_flush(c);
    if (x64_x87_m80_is_emittable(insn)) {
      emit_x87_m80(c, insn, insn_eip);
    } else if (x87_fn_is_emittable(insn)) {
      emit_x87_fn(c, insn);
    } else {
      emit_x87_clear_exceptions(c);
    }
  }
}
