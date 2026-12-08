/*
 * jit_x64_x87.h -- native x87 emission for the x86-64 JIT backend.
 *
 * x87 is ~38% of in-game guest CPU on pc/xmen2, and it is the single largest
 * broad-codegen lever left. This unit emits the translatable subset -- FLD, the
 * FADD/FSUB/FMUL/FDIV family, FCOM/FCOMP against m32/m64, and FST/FSTP (to a
 * register or to m32/m64) -- with inline operand widening and direct calls to
 * the shared x86p_x87_* semantic helpers, so the status word, tags and TOP stay
 * that module's business and the test oracle can check operand plumbing
 * independently. FLD m80 and FSTP m80 are this backend's alone
 * (x64_x87_m80_is_emittable). FNSTSW AX and FNCLEX are emitted through their
 * canonical status owners. Value-dependent forms are also refused when the
 * host cannot hold every ext80 value (x86p_x87_values_are_supported: a
 * binary64 `long double`, as on Win64); status-only forms and pointer/integer
 * helper boundaries remain available there. A binary128 host (Android
 * x86_64) emits them, decoding each widened memory operand through
 * x86p_x87_from_f80.
 */
#ifndef X86PORT_JIT_X64_X87_H
#define X86PORT_JIT_X64_X87_H

#include "decode.h"
#include "jit_x64_internal.h"

#include "jit_x87_predicates.h"

/* Emit one X87 instruction that can_emit admitted. None of these write
   EFLAGS. */
void emit_x87(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);

/* Every X87 form this backend emits: the shared predicates plus the m80 pair. */
int x64_x87_is_emittable(const X86pInsn *insn);
int x64_x87_m80_is_emittable(const X86pInsn *insn);

/* The forms emit_x87 dispatches to. */
void emit_x87_load(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_x87_arith(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_x87_compare_mem(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_x87_store_reg(BlockCtx *c, const X86pInsn *insn);
void emit_x87_store_mem(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_x87_constant(BlockCtx *c, const X86pInsn *insn);
void emit_x87_status_ax(BlockCtx *c);
void emit_x87_clear_exceptions(BlockCtx *c);

int x87_control_is_emittable(const X86pInsn *insn);
void emit_x87_control(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);

int x87_fn_is_emittable(const X86pInsn *insn);
void emit_x87_fn(BlockCtx *c, const X86pInsn *insn);

#endif /* X86PORT_JIT_X64_X87_H */
