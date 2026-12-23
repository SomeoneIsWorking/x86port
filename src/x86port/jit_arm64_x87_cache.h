/*
 * jit_arm64_x87_cache.h -- x87 values kept in D8-D15 across the guest
 * instructions of one block.
 *
 * WHY. The inline forms (jit_arm64_x87_inline.h) read every operand from the
 * ext80 register file and write every result back: two conversions around one
 * host operation, and the tag and TOP work of a stack that mostly pushes and
 * pops its own temporaries. In the binary64 arithmetic mode (x87_double_arith.h)
 * a result IS a binary64 number, so a run of x87 code can hold it in a host
 * register and convert once, when the run ends.
 *
 * THE RUN. It opens at an x87 form this file takes, spans the integer
 * instructions and the SSE forms on XMM registers, which leave the x87 unit
 * alone, and is written back -- values, tags, TOP -- before anything else:
 * another x87 form, MMX, a string instruction, and every exit of the block. TOP moves are known while
 * translating, so inside a run they cost nothing; a value pushed and popped
 * inside one never reaches the register file.
 *
 * A REFUSAL LEAVES THE BLOCK. The guards are the inline forms' own (an empty
 * or full stack, a value or a result outside zeros and binary64 normals, a
 * value that is not exactly binary64 where that would lose bits, a control
 * word or a census the mode does not answer), and so is a memory access outside
 * the mapping. Every guard of an instruction runs before it changes anything;
 * a failed one writes the run back as the instruction found it and returns to
 * the dispatcher at that instruction's address. The block's FIRST instruction
 * is never taken here, so the block entered next runs it by its inline form
 * and helper: a refusal costs a dispatch, never an answer, and always makes
 * progress.
 *
 * D8-D15 and X23 are callee-saved, so a helper called inside a run keeps them.
 */
#ifndef X86PORT_JIT_ARM64_X87_CACHE_H
#define X86PORT_JIT_ARM64_X87_CACHE_H

#include "decode.h"
#include "jit_arm64_internal.h"

/* The most an open run adds to the code still to come: the write-back of
   eight slots and TOP before the next instruction, and the shared routines. */
#define X86P_A64_X87_FLUSH_BYTES 256u
#define X86P_A64_X87_CACHE_BYTES (X86P_A64_X87_FLUSH_BYTES + 384u)
/* One instruction's exit: the state's description and its address. */
#define X86P_A64_X87_EXIT_BYTES 28u

/* Emit `insn`, the block's `count`th, inside the run, opening one if none is
   open. Returns 0 having emitted nothing when the run does not take it. */
int emit_x87_cached(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, uint32_t count);

/* Whether `insn`, which emit_x87_cached did not take, can be emitted with the run left open. */
int x87_cache_spans(const BlockCtx *c, const X86pInsn *insn);

/* Around such an instruction: a fault site it adds leaves through the run. */
void x87_cache_span_begin(BlockCtx *c);
void x87_cache_span_end(BlockCtx *c, uint32_t insn_eip);

/* Write the run back and close it; nothing when none is open. Clobbers X3-X7
   and EA_REG only, so the flag tuple's registers survive it. */
void emit_x87_cache_flush(BlockCtx *c);

/* The tail: every refusal's exit, and the routines. */
void emit_x87_cache_tail(BlockCtx *c);

#endif /* X86PORT_JIT_ARM64_X87_CACHE_H */
