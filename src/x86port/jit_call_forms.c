#include "jit_call_forms.h"
#include "cond.h"
#include "diagnostic.h"
#include <stddef.h>
#include <string.h>

/* A register bit offset into memory addresses a signed bit string beyond the
   operand (exec.c): emitted at 32 bits, where the offset is the whole register. */
int x86p_jit_bit_is_callable(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0], *index = &insn->operand[1];
  return insn->operands == 2 && insn->bit < (uint8_t)kX86pBitOpCount && (dst->size == 2 || dst->size == 4) &&
         ((dst->kind == kX86pOperandReg && dst->reg >= 0 && dst->reg < 8) ||
          (dst->kind == kX86pOperandMem && !dst->addr16)) &&
         (index->kind == kX86pOperandImm || (index->kind == kX86pOperandReg && index->reg >= 0 && index->reg < 8 &&
                                             (dst->kind == kX86pOperandReg || dst->size == 4)));
}

/* BSF and BSR: a 2- or 4-byte register destination, the source a register or memory at its width. */
int x86p_jit_bit_scan_is_callable(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  const int w = dst->size;
  return insn->operands == 2 && (w == 2 || w == 4) && dst->kind == kX86pOperandReg && dst->reg >= 0 && dst->reg < 8 &&
         src->size == w &&
         ((src->kind == kX86pOperandReg && src->reg >= 0 && src->reg < 8) ||
          (src->kind == kX86pOperandMem && !src->addr16));
}

/* XADD and CMPXCHG. A register destination is the 2- or 4-byte register
   itself, and must not be the source: the helper writes the source last. */
int x86p_jit_exchange_rmw_is_callable(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  const int w = dst->size;
  return insn->operands == 2 && (w == 1 || w == 2 || w == 4) && src->kind == kX86pOperandReg && src->size == w &&
         src->reg >= 0 && src->reg < 8 &&
         ((dst->kind == kX86pOperandMem && !dst->addr16) ||
          (dst->kind == kX86pOperandReg && w != 1 && dst->reg >= 0 && dst->reg < 8 && dst->reg != src->reg));
}

uint32_t x86p_jit_locked_operation(const X86pInsn *insn) {
  if (insn->op == (uint8_t)kX86pInsnXchg) {
    return insn->operand[0].kind == kX86pOperandMem || insn->operand[1].kind == kX86pOperandMem ? X86P_LOCKED_XCHG : 0u;
  }
  if (!insn->lock || insn->operand[0].kind != kX86pOperandMem) {
    return 0u;
  }
  switch (insn->op) {
  case kX86pInsnAlu:
    return X86P_LOCKED_ALU | insn->alu;
  case kX86pInsnAluUnary:
    return X86P_LOCKED_UNARY | insn->alu;
  case kX86pInsnBit:
    return X86P_LOCKED_BIT | insn->bit;
  default:
    return 0u;
  }
}

int x86p_jit_cmpxchg8b_is_callable(const X86pInsn *insn) {
  return insn->operands == 1 && insn->operand[0].kind == kX86pOperandMem && !insn->operand[0].addr16;
}

int x86p_jit_cmovcc_is_callable(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  const int w = dst->size;
  return insn->cond < (uint8_t)kX86pCondCount && insn->operands == 2 && (w == 2 || w == 4) &&
         dst->kind == kX86pOperandReg && dst->reg >= 0 && dst->reg < 8 && src->size == w &&
         ((src->kind == kX86pOperandReg && src->reg >= 0 && src->reg < 8) || src->kind == kX86pOperandMem);
}

/*
 * Every other SIMD form runs its semantics owner, x86p_simd_execute_host, from
 * the block: the block computes and bounds-checks the memory operand, and the
 * helper reads the operands, computes and writes back. The shape word carries
 * the operand kinds and registers, which is all the owner reads of an operand
 * besides its memory, so the helper needs no decoded instruction at run time.
 */
enum { kShapeKindBits = 4, kShapeRegBits = 3 };

/* MMX registers alias the x87 file; SIMD does not keep the x87 mirror, so the
   block has flushed it and the helper finds the register file complete. */
static int call_operand_ok(const X86pOperand *o) {
  switch (o->kind) {
  case kX86pOperandXmm:
  case kX86pOperandMmx:
    return o->reg >= 0 && o->reg < 8;
  case kX86pOperandReg:
    return o->reg >= 0 && o->reg < 8 && o->size == 4;
  case kX86pOperandMem:
    return !o->addr16;
  case kX86pOperandImm:
    return 1;
  default:
    return 0;
  }
}

int x86p_jit_simd_is_callable(const X86pInsn *insn) {
  const X86pSimdOp op = (X86pSimdOp)insn->simd;
  int memories = 0;
  int i;
  if (!x86p_simd_is_implemented(op) || op == kX86pSimdMaskmovdqu || op == kX86pSimdPf || insn->operands > 3) {
    return 0;
  }
  for (i = 0; i < insn->operands; i++) {
    if (!call_operand_ok(&insn->operand[i])) {
      return 0;
    }
    memories += insn->operand[i].kind == kX86pOperandMem;
  }
  return memories <= 1;
}

static uint32_t shape_operand(const X86pOperand *o) {
  return (uint32_t)o->kind | ((uint32_t)(o->reg < 0 ? 0 : o->reg) << kShapeKindBits);
}

static void unshape_operand(uint32_t bits, X86pOperand *o) {
  o->kind = (uint8_t)(bits & ((1u << kShapeKindBits) - 1u));
  o->reg = (int8_t)((bits >> kShapeKindBits) & ((1u << kShapeRegBits) - 1u));
  o->size = 4;
}

void x86p_jit_simd_call(X86pCpu *cpu, uint8_t *memory, uint32_t shape, uint32_t immediate) {
  const uint32_t per = kShapeKindBits + kShapeRegBits;
  X86pInsn insn;
  int i;
  memset(&insn, 0, sizeof insn);
  insn.op = (uint8_t)kX86pInsnSimd;
  insn.simd = (uint8_t)(shape & 0xFFu);
  insn.operands = (uint8_t)((shape >> 8) & 3u);
  for (i = 0; i < insn.operands; i++) {
    unshape_operand(shape >> (10u + per * (uint32_t)i), &insn.operand[i]);
    if (insn.operand[i].kind == kX86pOperandImm) {
      insn.operand[i].imm = immediate;
      insn.operand[i].size = 1;
    }
  }
  if (x86p_simd_execute_host(cpu, memory, &insn) != kX86pSimdOk) {
    x86p_diagnostic_fatalf("jit.simd", "%s was admitted and refused", x86p_simd_op_name((X86pSimdOp)insn.simd));
  }
}

X86pSimdCallShape x86p_jit_simd_call_shape(const X86pInsn *insn) {
  const uint32_t per = kShapeKindBits + kShapeRegBits;
  X86pSimdCallShape call = {(uint32_t)insn->simd | ((uint32_t)insn->operands << 8), 0u, NULL};
  int i;
  for (i = 0; i < insn->operands; i++) {
    const X86pOperand *o = &insn->operand[i];
    call.shape |= shape_operand(o) << (10u + per * (uint32_t)i);
    if (o->kind == kX86pOperandImm) {
      call.immediate = o->imm;
    } else if (o->kind == kX86pOperandMem) {
      call.memory = o;
    }
  }
  return call;
}
