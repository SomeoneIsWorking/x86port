/*
 * jit_call_forms.h -- instruction forms a native backend may run by calling
 * their semantics owner from the block: which operand shapes the call takes,
 * and the owner's entry for SIMD. Shared by the x64 and ARM64 backends, which
 * differ only in how they pass the arguments.
 */
#ifndef X86PORT_JIT_CALL_FORMS_H
#define X86PORT_JIT_CALL_FORMS_H

#include "cpu.h"
#include "decode.h"
#include "simd.h"

#include <stdint.h>

int x86p_jit_bit_is_callable(const X86pInsn *insn);
int x86p_jit_bit_scan_is_callable(const X86pInsn *insn);
int x86p_jit_exchange_rmw_is_callable(const X86pInsn *insn); /* XADD, CMPXCHG */
int x86p_jit_cmpxchg8b_is_callable(const X86pInsn *insn);
int x86p_jit_cmovcc_is_callable(const X86pInsn *insn);
/*
 * What x86p_cpu_locked does for an instruction that locks its memory operand:
 * an ALU form, NOT, NEG, INC, DEC, BTS, BTR or BTC with a LOCK prefix, or an
 * XCHG with memory. 0 for every other: XADD and CMPXCHG are atomic as they are.
 */
uint32_t x86p_jit_locked_operation(const X86pInsn *insn);
int x86p_jit_simd_is_callable(const X86pInsn *insn);

/* What x86p_jit_simd_call needs of an instruction: its memory operand (or
   NULL), whose host address the block computes and bounds-checks, and two
   constants. */
typedef struct X86pSimdCallShape {
  uint32_t shape;
  uint32_t immediate;
  const X86pOperand *memory;
} X86pSimdCallShape;

X86pSimdCallShape x86p_jit_simd_call_shape(const X86pInsn *insn);
void x86p_jit_simd_call(X86pCpu *cpu, uint8_t *memory, uint32_t shape, uint32_t immediate);

#endif /* X86PORT_JIT_CALL_FORMS_H */
