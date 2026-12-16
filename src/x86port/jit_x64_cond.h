#ifndef X86PORT_JIT_X64_COND_H
#define X86PORT_JIT_X64_COND_H

#include "decode.h"
#include "jit_x64_internal.h"

#include <stdint.h>

/* `last_kind`/`last_w` are the block's statically known flag predecessor, or
   -1 when unknown. They choose the inline lowering; the recorded kind guards
   it at run time. */

/* A conditional branch out of the block: evaluates `cond` and leaves through
   the epilogue at `target` or `fallthrough`. */
void x86p_x64_emit_jcc(BlockCtx *c, uint8_t cond, uint32_t target, uint32_t fallthrough, int last_kind, int last_w);

/* Whether emit_condition_value lowers `cond` inline with the recorded kind
   proven, so with no guard, no join and no call. */
int x86p_x64_cond_is_proven(const BlockCtx *c, uint8_t cond, int last_kind, int last_w);

/* SETcc: the condition as 0 or 1 into the instruction's byte destination,
   without touching guest flags. */
void x86p_x64_emit_setcc(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int last_kind, int last_w);

/* CMOVcc: a 2- or 4-byte register destination takes the source when the
   condition holds. The source is read either way, as the hardware reads it. */
int x86p_x64_cmovcc_is_emittable(const X86pInsn *insn);
void x86p_x64_emit_cmovcc(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int last_kind, int last_w);

#endif /* X86PORT_JIT_X64_COND_H */
