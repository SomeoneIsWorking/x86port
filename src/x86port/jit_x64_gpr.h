/*
 * jit_x64_gpr.h -- the guest register cache: guest GPRs held in host registers
 * across a block's instructions.
 *
 * Every guest register access was a load or a store of X86pCpu.reg, so a value
 * one instruction wrote reached the next through memory: a store, then a load
 * that waits for store-to-load forwarding. On the Dead Zone route the
 * instructions right after those loads were a sixth of the samples inside
 * translated code.
 *
 * THE CACHE is WRITE-THROUGH. A block gives up to GPR_CACHE_SLOTS guest
 * registers a host register each, the first ones it uses at full
 * width. Every store still writes X86pCpu.reg, and a full-width store also
 * writes the host register, so memory is always complete: an exit, a fault, a
 * helper and the next block find the guest state where they always did, and
 * nothing is ever written back. A load reads the host register instead of
 * memory while the cache knows the two agree.
 *
 * THE HOST REGISTERS are every one the emitter has no other use for: three
 * callee-saved ones, then R8 and R9 under System V, where they are helper
 * arguments five and six and are written only after a call's operands are read
 * (under Win64 they are arguments three and four), then the two the x87 track
 * holds its TOP and occupancy in, until a block's first x87 form
 * (gpr_yield_x87). A call drops the live set whichever they are, so a
 * caller-saved one costs nothing more.
 *
 * WHEN THEY AGREE. BlockCtx.gpr_live has a bit per guest register whose host
 * register equals memory. It is only trusted between two points of the emitted
 * code with nothing between them that could change memory behind the cache or
 * arrive from elsewhere: the live set is dropped whenever the emitter has
 * emitted a call (a helper may write X86pCpu.reg) or bound a jump (another path
 * arrives there, with its own state) since the set was built, and explicitly at
 * a position a later jump will return to (gpr_forget). A narrow store drops
 * that register's bit rather than merging into the host register.
 *
 * A dropped register is loaded from memory again at its next use, which is
 * what every access did before, so forgetting too much costs only speed.
 * Trusting too much reads a stale value: the checked build
 * (X86P_JIT_GPR_CHECK) compares every live host register with memory at every
 * instruction boundary and traps on a difference, and the block differentials
 * run under it.
 *
 * ONE EXCEPTION to write-through: in a whole-space mapping with a guard, where
 * a host fault is not delivered to the guest, a deferring instruction's dword
 * and XMM writes stay in the cache register, dirty, until gpr_write_back
 * stores them at the next observation point (jit_x64_internal.h, DEFERRED
 * WRITE-BACK). A dirty register is live by definition, and the checked build
 * compares it with memory only once it has been written back.
 */
/*
 * THE XMM REGISTERS are cached the same way: write-through, a host XMM
 * register per guest XMM register a block uses (XMM2 to XMM9 under System V,
 * XMM2 to XMM5 under Win64, where XMM6 and up are the caller's), live only
 * between a call or a bound jump and the next. A packed form then reads its
 * operands from host registers and computes in place, and the only access to
 * X86pCpu.xmm left is the store that keeps memory complete. Before it, every
 * form loaded both operands from X86pCpu.xmm and stored the result: a sixth
 * of the instructions Bink 2's decoder retired in translated code.
 *
 * The XMM slots are caller-saved, so the call that ends the live set is also
 * what clobbers them.
 *
 * The checked build also compares MEMBASE_REG, while the block holds it, with
 * the mapping's base (jit_x64_internal.h, THE MAPPING BASE REGISTER).
 */
#ifndef X86PORT_JIT_X64_GPR_H
#define X86PORT_JIT_X64_GPR_H

#include "jit_x64_internal.h"

#ifndef X86P_JIT_GPR_CHECK
#define X86P_JIT_GPR_CHECK 0
#endif

/* Load guest register operand `reg` at width `w` into `dst`, zero-extended --
   emit_load_w's contract, with reg_off_w's naming of a byte register. */
void gpr_load(BlockCtx *c, X86pHostReg dst, int reg, int w);

/* The host register holding dword guest register `reg`, to read in place:
   its cache register, loaded first unless live, or `scratch` loaded when it
   has none. Every write to a cache register is 32 bits wide, so a live one's
   upper half is zero and it can index a host address as it stands. */
X86pHostReg gpr_source(BlockCtx *c, int reg, X86pHostReg scratch);

/* The host register to compute dword guest register `reg`'s whole new value
   in: its cache register, not loaded, or `scratch`. Pass it to gpr_store.
   What gpr_source returned for the same register is this one, so a value is
   also changed in place there. */
X86pHostReg gpr_target(BlockCtx *c, int reg, X86pHostReg scratch);

/* The block's next form may load X87_TOP_REG and X87_FULL_REG: the guest registers
   cached there go back to memory, and no other gets them in this block. */
void gpr_yield_x87(BlockCtx *c);

/* Store `src` (or `imm`) to guest register operand `reg` at width `w`. */
void gpr_store(BlockCtx *c, int reg, X86pHostReg src, int w);
void gpr_store_imm(BlockCtx *c, int reg, uint32_t imm, int w);

/* The host register holding guest XMM register `reg`: its slot, loaded from
   X86pCpu.xmm first unless live, or `scratch` loaded when no slot is free. A
   caller that computes the register's new value in place there passes the
   result to xmm_store. */
X86pHostXmm xmm_load(BlockCtx *c, int reg, X86pHostXmm scratch);

/* The register a load of guest XMM register `reg`'s whole new value goes
   to: its slot, not loaded, or `scratch`. Pass the result to xmm_store. */
X86pHostXmm xmm_target(BlockCtx *c, int reg, X86pHostXmm scratch);

/* `value` is guest XMM register `reg`'s new value: stored to X86pCpu.xmm, and
   kept in the slot (copied there when `value` is not the slot). */
void xmm_store(BlockCtx *c, int reg, X86pHostXmm value);

/* Guest XMM register `reg` was written in X86pCpu.xmm behind the cache. */
void xmm_written(BlockCtx *c, int reg);

/* An observation point (jit_x64_internal.h, DEFERRED WRITE-BACK): store
   every register written since the last one, so X86pCpu is exact. The
   checked build then traps unless every cached register equals memory. */
void gpr_write_back(BlockCtx *c);

/* The register cache as a loop's closing branch finds it; that cache made to
   hold at the loop's head, and made to hold again before going back to it
   (jit_x64_internal.h, LOOPS). */
void gpr_plan_loop(const BlockCtx *c, LoopPlan *plan);
void gpr_enter_loop(BlockCtx *c, const LoopPlan *plan);
void gpr_close_loop(BlockCtx *c, const LoopPlan *plan);

/* The most bytes gpr_write_back emits, in this build. */
size_t gpr_write_back_bytes(void);

/* Guest XMM register `reg` is about to be read from X86pCpu.xmm directly:
   store it first if its slot holds a newer value. */
void xmm_sync(BlockCtx *c, int reg);

/* Whether `insn`, after a flag writer of `last_kind` at width `last_w` (or
   -1), may leave its register writes dirty: its lowering calls nothing, binds
   no jump and reads no register from X86pCpu without the cache (DEFERRED
   WRITE-BACK). */
int insn_defers_writes(const BlockCtx *c, const X86pInsn *insn, int last_kind, int last_w);

/* A position a later jump returns to: nothing is known there, of either file. */
void gpr_forget(BlockCtx *c);

/* Between two guest instructions: in the checked build, trap unless every live
   host register, general or XMM, equals memory. Emits nothing otherwise. */
void gpr_check(BlockCtx *c);

#endif /* X86PORT_JIT_X64_GPR_H */
