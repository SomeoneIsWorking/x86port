#include "bit_ops.h"
#include "jit_arm64_internal.h"
#include "jit_call_forms.h"
#include "stack_ops.h"
#include "string_ops.h"
#include <stddef.h>
#include <string.h>

/* Forms that run their semantics owner from the block (jit_call_forms.h). */

static void emit_call_with_cpu(BlockCtx *c, void *fn) {
  x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
  emit_cpu_call(c->e, fn);
}

void emit_simd_call(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pSimdCallShape call = x86p_jit_simd_call_shape(insn);
  const uint32_t bytes = x86p_simd_memory_bytes(insn);
  if (call.memory && bytes > 0u) {
    emit_mem_prepare_w(c, call.memory, pc, (int)bytes);
    x86p_a64_emit_mov_x_x(c->e, kA64X1, HOSTPTR_REG);
  } else {
    x86p_a64_emit_mov_x_imm64(c->e, kA64X1, 0u);
  }
  x86p_a64_emit_mov_w_imm32(c->e, kA64X2, call.shape);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X3, call.immediate);
  emit_call_with_cpu(c, (void *)&x86p_jit_simd_call);
}

/* HOSTPTR_REG = the `w`-byte operand: guest memory, or the register in X86pCpu, which holds it from
   emit_call_with_cpu's store to its load. */
static void emit_operand_pointer(BlockCtx *c, const X86pOperand *o, uint32_t pc, int w) {
  if (o->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, o, pc, w);
  } else {
    x86p_a64_emit_lea64(c->e, HOSTPTR_REG, CPU_REG, reg_off(o->reg));
  }
}

/* The operand a signed bit offset lands in: whole dwords from the computed address. */
static void emit_bit_string_prepare(BlockCtx *c, const X86pOperand *dst, const X86pOperand *index, uint32_t pc) {
  emit_effective_address(c->e, dst);
  x86p_a64_emit_load32(c->e, ADDR_TMP, CPU_REG, reg_off(index->reg));
  x86p_a64_emit_sar_w_imm(c->e, ADDR_TMP, 5u);
  x86p_a64_emit_alu_w_w_lsl(c->e, kA64Add, EA_REG, EA_REG, ADDR_TMP, 2u);
  emit_checked_host_pointer(c, pc, 4);
}

void emit_bit(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *dst = &insn->operand[0], *index = &insn->operand[1];
  if (dst->kind == kX86pOperandMem && index->kind == kX86pOperandReg) {
    emit_bit_string_prepare(c, dst, index, pc);
  } else {
    emit_operand_pointer(c, dst, pc, dst->size);
  }
  x86p_a64_emit_mov_x_x(c->e, kA64X1, HOSTPTR_REG);
  if (index->kind == kX86pOperandImm) {
    x86p_a64_emit_mov_w_imm32(c->e, kA64X2, index->imm);
  } else {
    x86p_a64_emit_load32(c->e, kA64X2, CPU_REG, reg_off(index->reg));
  }
  x86p_a64_emit_mov_w_imm32(c->e, kA64X3, insn->bit);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X4, (uint32_t)dst->size);
  emit_call_with_cpu(c, (void *)&x86p_cpu_bit);
}

/* The forms of x86p_jit_locked_operation. */
void emit_locked(BlockCtx *c, const X86pInsn *insn, uint32_t operation, uint32_t pc) {
  const X86pOperand *a = &insn->operand[0], *b = &insn->operand[1];
  const X86pOperand *memory = a->kind == kX86pOperandMem ? a : b;
  const X86pOperand *other = memory == a ? b : a;
  const int w = memory->size;
  if ((operation & ~0xFFu) == X86P_LOCKED_BIT && other->kind == kX86pOperandReg) {
    emit_bit_string_prepare(c, memory, other, pc);
  } else {
    emit_mem_prepare_w(c, memory, pc, w);
  }
  x86p_a64_emit_mov_x_x(c->e, kA64X1, HOSTPTR_REG);
  if (operation == X86P_LOCKED_XCHG) {
    x86p_a64_emit_mov_w_imm32(c->e, kA64X2, (uint32_t)other->reg);
  } else if (insn->operands == 2 && other->kind == kX86pOperandReg) {
    emit_load_w(c->e, kA64X2, CPU_REG, reg_off_w(other->reg, other->size), other->size);
  } else {
    x86p_a64_emit_mov_w_imm32(c->e, kA64X2, insn->operands == 2 ? other->imm : 0u);
  }
  x86p_a64_emit_mov_w_imm32(c->e, kA64X3, operation);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X4, (uint32_t)w);
  emit_call_with_cpu(c, (void *)&x86p_cpu_locked);
}

void emit_bit_scan(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  if (src->kind == kX86pOperandMem) {
    emit_guest_load(c, kA64X2, src, pc, src->size);
  } else {
    emit_load_w(c->e, kA64X2, CPU_REG, reg_off(src->reg), src->size);
  }
  x86p_a64_emit_mov_w_imm32(c->e, kA64X1, (uint32_t)dst->reg);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X3, insn->op == (uint8_t)kX86pInsnBsr);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X4, (uint32_t)dst->size);
  emit_call_with_cpu(c, (void *)&x86p_cpu_bit_scan);
}

void emit_exchange_rmw(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  void (*helper)(X86pCpu *, void *, uint32_t, uint32_t) =
      insn->op == (uint8_t)kX86pInsnXadd ? x86p_cpu_xadd : x86p_cpu_cmpxchg;
  emit_operand_pointer(c, dst, pc, dst->size);
  x86p_a64_emit_mov_x_x(c->e, kA64X1, HOSTPTR_REG);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X2, (uint32_t)src->reg);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X3, (uint32_t)dst->size);
  emit_call_with_cpu(c, (void *)helper);
}

void emit_cmpxchg8b(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  emit_mem_prepare_w(c, &insn->operand[0], pc, 8);
  x86p_a64_emit_mov_x_x(c->e, kA64X1, HOSTPTR_REG);
  emit_call_with_cpu(c, (void *)&x86p_cpu_cmpxchg8b);
}

/* PUSHAD and POPAD through the stack owner. */
void emit_stack_all(BlockCtx *c, uint8_t op, uint32_t pc) {
  x86p_a64_emit_mov_x_imm64(c->e, kA64X1, (uint64_t)(uintptr_t)c->mem);
  x86p_a64_emit_mov_x_imm64(c->e, kA64X2, 0u);
  emit_call_with_cpu(c, op == (uint8_t)kX86pInsnPushad ? (void *)&x86p_stack_pushad : (void *)&x86p_stack_popad);
  x86p_a64_emit_tst_w_w(c->e, kA64X0, kA64X0);
  x86p_a64_emit_mov_w_imm32(c->e, FAULTPC_REG, pc);
  note_fault(c, x86p_a64_emit_bcc(c->e, kA64CondEq));
}

static int jit_string(X86pCpu *cpu, const X86pMem *mem, uint32_t operation, uint32_t repeat, uint32_t width) {
  X86pInsn insn;

  memset(&insn, 0, sizeof insn);
  insn.op = (uint8_t)kX86pInsnString;
  insn.str = (uint8_t)operation;
  insn.rep = (uint8_t)repeat;
  insn.str_width = (uint8_t)width;
  return x86p_string_execute(cpu, mem, &insn, NULL) == kX86pStringOk;
}

void emit_string(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pA64EmitSite failed;

  x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
  x86p_a64_emit_mov_x_imm64(c->e, kA64X1, (uint64_t)(uintptr_t)c->mem);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X2, insn->str);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X3, insn->rep);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X4, insn->str_width);
  emit_cpu_call(c->e, (void *)&jit_string);
  x86p_a64_emit_tst_w_w(c->e, kA64X0, kA64X0);
  x86p_a64_emit_mov_w_imm32(c->e, FAULTPC_REG, insn_eip);
  failed = x86p_a64_emit_bcc(c->e, kA64CondEq);
  note_fault(c, failed);
}
