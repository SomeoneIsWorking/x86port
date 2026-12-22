/*
 * jit_x64_x87_inline.h -- the x87 register file, accessed from emitted code.
 *
 * jit_x64_x87.c lowers every x87 instruction to a call into the x86p_x87_*
 * owners. On the Dead Zone gameplay route that call, not the arithmetic, is the
 * cost: the x87 helper family was 57% of the frame, and one guest FMUL paid a
 * call, two ten-byte loads, a ten-byte store, a tag classification through a
 * second store, and a return.
 *
 * This unit emits the ORDINARY case of the hottest forms inline -- FLD, the
 * four arithmetic operations and their R/P variants, and FST/FSTP to a
 * register or to 32/64-bit memory -- and names every case it does not own as a
 * jump to the caller's existing helper sequence:
 *
 *   - a stack fault: an empty source, an empty destination, a full push slot;
 *   - a guest control word that unmasks an exception, which the helpers own
 *     (one that only rounds or narrows differently is loaded around the
 *     form's one host instruction, as the helpers' FLDCW sandwich does);
 *   - a divisor of zero, whose ZE status the helper owns;
 *   - an armed op census, which counts inside the helper.
 *
 * Inside those guards the helper's own work on an x87 host IS one host
 * instruction on the same ten-byte values, so the answer, the tag, TOP and the
 * status word are the ones the helper would have written. The block
 * differentials in tests/test_jit_x64.c and
 * tests/test_jit_x64_x87.c compare the whole x87 state against the
 * interpreter, including the fallback cases.
 *
 * Between the forms the values stay on the host x87 stack, and TOP and the
 * occupancy in the translator's record: jit_x64_x87_mirror.h, which also says
 * which guards leave the block and which rejoin it. A form whose guards the
 * block has already proven emits its host instruction and no slow path.
 */
#ifndef X86PORT_JIT_X64_X87_INLINE_H
#define X86PORT_JIT_X64_X87_INLINE_H

#include "jit_x64_internal.h"
#include "jit_x64_x87_mirror.h"

/* The most guards one inline sequence emits. */
#define X87_INLINE_MAX_SLOW 8

/* One host x87 instruction: with a prepared memory operand and an opcode
   digit, or with its second byte. */
typedef struct HostOp {
  uint8_t memory;
  uint8_t opcode;
  uint8_t field;
} HostOp;

/*
 * An emitted fast path: every guard's jump to the slow path with the state it
 * jumps in (x87_track_word), and the jump the completed fast path takes over
 * it. `emitted` is 0 when this host or this operand shape has no inline form;
 * the caller then emits only its helper sequence and binds nothing.
 */
typedef struct X87Inline {
  int emitted;
  X86pEmitSite slow[X87_INLINE_MAX_SLOW];
  uint32_t slow_state[X87_INLINE_MAX_SLOW];
  uint8_t slow_leaves[X87_INLINE_MAX_SLOW];
  unsigned nslow;
  X86pEmitSite done;
  /* How many of the guards prove something later code relies on: their slow
     path leaves the block after the helper. */
  unsigned leaves;
  /* The instruction that rounds by the guest's control word, and its copy
     under a word that is not the host's. */
  int controlled;
  X86pEmitSite control;
  uint32_t control_state;
  HostOp control_op;
  size_t control_resume;
  /* The record the fast path ends with. */
  X87Track after;
  /* What the register caches, the mapping base and the flag word had proven
     where the fast path ends. */
  unsigned epoch;
  unsigned gpr_live;
  unsigned xmm_live;
  int membase;
  int flag_word;
} X87Inline;

/* The host x87 control word, read now; 0 where this unit emits nothing. The
   x86-64 backend's x86p_jit_host_state(). */
uint32_t x87_inline_host_control(void);

/* Load `control` as the host x87 control word and return the one it replaces;
   nothing, and 0, where this unit emits nothing. */
uint32_t x87_inline_set_host_control(uint32_t control);

/* Bind the guards to the caller's helper sequence, which follows, with memory
   complete and the host stack empty for its call. 0 when the fast path has no
   guard: there is no sequence to emit, and x87_inline_end is not called. */
int x87_inline_begin_slow(BlockCtx *c, X87Inline *fast);
/* After that sequence: leave the block, or rebuild the state the fast path
   ended with; then bind the fast path's completion jump. */
void x87_inline_end(BlockCtx *c, X87Inline *fast);

/* FLD m32/m64, FILD m16/m32/m64 and FLD ST(i). A memory operand must already
   be prepared in HOSTPTR_REG. */
void x87_inline_load(BlockCtx *c, const X86pInsn *insn, X87Inline *fast);

/* FADD/FSUB/FMUL/FDIV (+R, +P) with a register or a prepared memory source. */
void x87_inline_arith(BlockCtx *c, const X86pInsn *insn, X87Inline *fast);

/* FXCH, FCHS, FABS, and FCOM/FCOMP/FCOMPP/FUCOM* and FCOMI/FUCOMI(P) against a
   register. */
void x87_inline_register(BlockCtx *c, const X86pInsn *insn, X87Inline *fast);

/* FSQRT; the other function forms take the helper alone. */
void x87_inline_fn(BlockCtx *c, const X86pInsn *insn, X87Inline *fast);

/* FCOM/FCOMP m32/m64 and FICOM m16/m32 with the operand prepared in
   HOSTPTR_REG. */
void x87_inline_compare_mem(BlockCtx *c, const X86pInsn *insn, X87Inline *fast);

/* FLDZ and FLD1, the two constants that do not depend on the rounding
   control. */
void x87_inline_constant(BlockCtx *c, const X86pInsn *insn, X87Inline *fast);

/* FST/FSTP ST(i). */
void x87_inline_store_reg(BlockCtx *c, const X86pInsn *insn, X87Inline *fast);

/*
 * FST/FSTP m32/m64. Prepares the memory operand itself, AFTER the empty-ST(0)
 * guard, because an empty ST(0) must not fault on a bad address.
 */
void x87_inline_store_mem(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, X87Inline *fast);

#endif /* X86PORT_JIT_X64_X87_INLINE_H */
