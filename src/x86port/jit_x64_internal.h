/*
 * jit_x64_internal.h -- the contract between jit_x64.c and its per-family
 * emission units (currently jit_x64_x87.c).
 *
 * NOT a public header. It exposes exactly what a split-out emitter needs to
 * form a guest memory operand and thread block state: the host register roles,
 * the per-block MemPlan/BlockCtx, and emit_mem_prepare_w. Everything else about
 * a block stays private to jit_x64.c.
 */
#ifndef X86PORT_JIT_X64_INTERNAL_H
#define X86PORT_JIT_X64_INTERNAL_H

#include "bit_ops.h"
#include "cpu.h"
#include "decode.h"
#include "emit_x64.h"
#include "jit_chain.h"
#include "jit_x64.h"
#include "jit_x64_abi.h"

#include <stddef.h>
#include <stdint.h>

/*
 * The host register holding the X86pCpu pointer for the life of a block. RBX is
 * callee-saved, so the helper calls the JIT emits cannot clobber it.
 */
#define CPU_REG kX64Rbx

/*
 * Scratch roles in the emitted memory sequence. Named rather than spelled at
 * each site, because a collision between the host pointer and an operand is
 * silent: the access simply reads the wrong address.
 */
#define EA_REG kX64Rax      /* the guest effective address, 32-bit */
#define HOSTPTR_REG kX64R11 /* the host address it maps to */
#define FAULTPC_REG kX64R10 /* guest EIP to report if the access faults */
/*
 * THE MAPPING BASE REGISTER. A mapping whose host base is above 2 GB, as a
 * 64-bit process's reservation is, cannot be a lea displacement, so its base
 * is a 64-bit immediate. It is loaded into MEMBASE_REG once and each access's
 * host address is one lea from it, instead of an immediate load and an add
 * per access.
 *
 * R10, a scratch register, because no other is left: under both host ABIs the
 * block keeps RBX (the CPU), R12, R13 and RBP (the guest register cache) and
 * R14 and R15 (the x87 cache, or two more guest registers) callee-saved, and Win64's other two, RSI and
 * RDI, are this emitter's scratch. Taking one of those six would shrink a
 * cache. R10 is an argument register under neither ABI, so setting up a
 * helper's arguments never touches it, and no emitter uses it as scratch. A
 * call clobbers it, so like the register cache it is live only between a
 * call or a bound jump and the next (BlockCtx.membase_epoch, and gpr_forget
 * at a position a later jump returns to), and the first access after that
 * loads it again: once per block entry in a block that calls nothing.
 *
 * FAULTPC_REG is the same register. It is written only on a path that leaves
 * the block through a fault stub, or, after the divide helper's call, where
 * the base is already dead.
 *
 * An access addresses [MEMBASE_REG + offset] itself (emit_mem_operand_w),
 * with no host pointer formed first. The offset is EA_REG, formed by one
 * 32-bit lea from the guest registers where they are, or in a guarded
 * whole-space mapping the guest register's cache register when the address
 * is that register alone. Only a form that needs the pointer in a register
 * (a helper's argument) or computes into EAX before writing back (a
 * read-modify-write) forms HOSTPTR_REG.
 */
#define MEMBASE_REG kX64R10
/*
 * DEFERRED WRITE-BACK. The guest register cache (jit_x64_gpr.h) is
 * write-through: every register write also stores X86pCpu. In one kind of
 * mapping that store is deferred: a dword GPR write or a whole XMM write
 * stays in its cache register, marked dirty, and every dirty register is
 * stored at the next OBSERVATION POINT, where something other than the
 * block's own code can read X86pCpu.
 *
 * THE MAPPING KIND (plan_defers_writes): a span from guest 0 covering the
 * whole space (lo 0, size UINT32_MAX) with a guard of at least 16 bytes
 * above it (X86pMem.guard_above). There no access up to 16 bytes, the widest
 * any form makes, has a bounds check, so no guest memory access leaves the
 * block through the fault stub: an access outside the guest's pages is a
 * host fault, and the host fault is not delivered to the guest. The
 * consumer that sets guard_above accepts that (cpu.h). Any other mapping
 * delivers its faults to the guest with exact state, and keeps every write
 * stored where it is made.
 *
 * WHERE GUEST STATE IS OBSERVED. Audited against the one consumer that sets
 * guard_above, win32-guest, and its title ports:
 *   - Block exits: every exit, chained or not, the fault stubs, a leaf call.
 *     The dispatcher, the services and the next block read X86pCpu there.
 *   - Helper calls: a helper takes X86pCpu and may read any register.
 *   - Delivered faults: the divide error and every bounds-checked access
 *     (none in this mapping kind up to 16 bytes, by its definition).
 *   - Thread suspension and inspection: none mid-block. One guest thread runs
 *     at a time under the guest lock; the scheduler preempts only when a run
 *     returns on its step budget, between blocks; SuspendThread changes a
 *     count the target reads at its next budget return or service call, a
 *     block exit; GetThreadContext and SetThreadContext are not implemented;
 *     no APC is ever queued to a guest thread; and no process in the
 *     framework installs a host fault handler that reads guest state.
 * So nothing stops a thread inside a block, and the boundaries are block
 * exits and helper calls.
 *
 * WHAT DEFERS (insn_defers_writes): only instructions whose lowering calls
 * nothing, binds no jump and reads no register from X86pCpu directly: MOV,
 * MOVZX, MOVSX, LEA, XCHG, PUSH, POP and LEAVE, NOP, CDQ, CWDE, BSWAP, the inline
 * ALU forms, a shift by a constant, INC, DEC, NEG and NOT where the carry-in
 * is inline, SETcc and CMOVcc where the condition is read inline off a
 * proven flag kind, with their flags dead a shift by CL, ROL, ROR, IMUL, BSF
 * and BSR, and the SIMD forms emit_simd_bits lowers but EMMS. Any other
 * instruction but a side exit's or a loop's branch is an observation point:
 * gpr_write_back runs before it, so it and anything it calls find X86pCpu
 * exact. The block end writes back before its exit; a branch is an observation
 * point itself. A narrow GPR store first stores its whole register.
 *
 * THE FAIL-SAFE. Should a deferring instruction change the flow epoch (a
 * call or a bound jump) or add a fault site while a register is dirty, the
 * live sets would be dropped with the only copy. That is a defect in the
 * list above, not in the guest program: the block is translated again with
 * every write stored (BlockCtx.lazy_failed, X86pJitBlock.write_back_retried).
 *
 * The checked build (X86P_JIT_GPR_CHECK) compares every cached register
 * with memory after each write-back, so a test that runs under it proves
 * X86pCpu exact at every observation point, and compares the clean ones at
 * every instruction boundary.
 */
/*
 * ADDR_TMP and CARRY_REG must be DIFFERENT registers, and that is a correctness
 * constraint rather than a preference. The carry-in bit is computed before the
 * address -- it reads the OLD flag state, which the operation is about to
 * overwrite -- but it must not be STORED until the bounds check has passed. So
 * the bit stays live in CARRY_REG across the whole address computation, and the
 * address machinery cannot use that register.
 */
#define ADDR_TMP kX64Rdi  /* index/offset scratch during address forming */
#define CARRY_REG kX64Rcx /* the pending carry-in bit, until it is safe to store */

/* The guest x87 TOP and occupancy as the block's first x87 form read them
   (jit_x64_x87_mirror.h). Callee-saved, so helper calls keep them, and saved
   by the block's frame (jit_x64_abi.h). */
#define X87_TOP_REG kX64R14
#define X87_FULL_REG kX64R15

/* Guest instructions per block. A cut in straight-line code stores every
   register and loads it again, so this is past the longest runs seen (an
   unrolled SSE transform of about 250). */
#define MAX_INSNS 256

/*
 * THE MAPPING IS BAKED IN AS CONSTANTS. A block embeds the host base, guest low
 * address, and size of the X86pMem it was translated against, so an access is a
 * bounds check and an add rather than a call. A block is only valid for the
 * mapping it was translated against; the block cache's flush is what discards
 * blocks when the guest memory is remapped, moved, or resized.
 */
typedef struct MemPlan {
  uint64_t host;
  uint32_t lo;
  uint32_t size;
  uint32_t guard_above; /* X86pMem.guard_above */
  uint32_t edge_guard;  /* X86pMem.edge_guard */
} MemPlan;

/* The translator's record of the guest x87 stack (jit_x64_x87_mirror.h). A
   register is named relative to the BASE, the TOP that R14 holds. */
typedef struct X87Track {
  int live;           /* whether R14 and R15 are current; the rest is zero when not */
  unsigned depth;     /* how many guest registers the host x87 stack mirrors */
  unsigned dirty;     /* bit k: host ST(k) holds a value the register file does not */
  unsigned top;       /* TOP relative to the base */
  unsigned known;     /* bit r: register r's occupancy is proven, */
  unsigned full;      /* and is this */
  unsigned mem_top;   /* what memory holds: TOP relative to the base, */
  unsigned mem_known; /* the registers whose stored tag is proven, */
  unsigned mem_full;  /* and those tags */
} X87Track;

/*
 * SIDE EXITS. In a chaining translation a forward Jcc does not end its block:
 * the taken side leaves through an exit of its own, emitted after the block's
 * last one, and the block goes on with the instruction after the branch, its
 * registers where they are. Forward, because a backward branch is most often a
 * loop's and taken: the code after it would be translated for one run in many.
 *
 * The branch is an observation point only where it is taken, so a condition
 * read inline off a proven kind defers no write-back to it: the side exit
 * stores the registers that were dirty at the branch, and the block goes on
 * with them dirty.
 *
 * A forward JMP does not end it either: the block goes on at the target, which
 * emits nothing. X86pJitBlock.guest_len then spans what was jumped over too, so
 * at most FOLLOWED_JUMP_BYTES are.
 */
#define FOLLOWED_JUMP_BYTES 1024u
#define MAX_SIDE_EXITS 6u
typedef struct SideExit {
  X86pEmitSite at;
  uint32_t target;
  unsigned gpr_dirty; /* the write-back it owes, and the slots it is made from */
  unsigned xmm_dirty;
  uint8_t gpr_slot[8];
  uint8_t xmm_slot[8];
} SideExit;

/*
 * LOOPS. A block that ends by going back to its own first instruction keeps
 * its registers there: the closing branch jumps to the LOOP HEAD, a point
 * after the entry's loads, instead of leaving through the chain and entering
 * again. The head is a join, so what holds at it is fixed before the body is
 * translated: a first translation runs to the closing branch and records the
 * register cache it finds there (LoopPlan), and the second one makes it hold
 * at the head: the entry loads those registers, the ones the body leaves dirty
 * count as dirty from the start, and the closing branch loads what a call in
 * the body dropped and stores what is dirty and was not promised.
 *
 * Going round is a transfer like any other: it steps the run's budget and
 * leaves at the run's stop address, with every register stored.
 *
 * Only where writes are deferred, in a chaining translation, for a JMP or a
 * Jcc whose condition is proven, with no x87 state in the translator.
 */
typedef struct LoopPlan {
  int on;
  int membase; /* MEMBASE_REG holds the mapping's base at the head */
  uint8_t gpr_slot[8];
  uint8_t xmm_slot[8];
  unsigned gpr_slots;
  unsigned xmm_slots;
  unsigned gpr_live; /* at the head, and the ones newer than memory there */
  unsigned gpr_dirty;
  unsigned xmm_live;
  unsigned xmm_dirty;
} LoopPlan;

/*
 * Per-block emission state. The fault sites are collected rather than bound as
 * they are made, because they all jump to ONE stub emitted after the normal
 * epilogue.
 */
typedef struct BlockCtx {
  X86pEmit *e;
  const X86pMem *mem;
  /* x86p_jit_host_state() for this translation; see jit_x64.h. */
  uint32_t host_state;
  /* The engine's chain slots, or NULL: exits then only return. */
  X86pJitChain *chain;
  /* Names the leaf a direct CALL makes in place, or NULL (jit_x64.h,
     X86pJitLeafFn). Set only with `chain`. */
  X86pJitLeafResolveFn leaf;
  void *leaf_user;
  unsigned leaf_calls;
  /* Where a CALL through a register or memory claims its site, or NULL. Set
     only with `leaf`. */
  X86pJitLeafSites *leaf_sites;
  unsigned leaf_site_count;
  unsigned chain_exits;
  unsigned chain_exits_unslotted;
  /* The exits that jump to the block's front-array probe (jit_chain.h, THE
     PROBE) when they miss their slot. */
  X86pEmitSite chain_probes[4];
  unsigned nchain_probes;
  /* The guest x87 stack between the inline forms (jit_x64_x87_mirror.h);
     whether the previous instruction was an x87 form, and whether its inline
     form ran; whether a guard proved the op census unarmed. */
  X87Track x87;
  int x87_open;
  int x87_kept;
  int x87_census_off;
  /* Calls into the block's mirror loader and settle routine, and jumps to its
     leave routine: each is emitted once, after the exits, when it is used. */
  X86pEmitSite x87_loads[MAX_INSNS * 2];
  unsigned nx87_loads;
  X86pEmitSite x87_settles[MAX_INSNS * 5];
  unsigned nx87_settles;
  X86pEmitSite x87_leaves[MAX_INSNS];
  unsigned nx87_leaves;
  /* The block's own guest address. */
  uint32_t eip;
  /* The guest address after the instruction being emitted. */
  uint32_t next_eip;
  /* The guest register cache (jit_x64_gpr.h): the cache slot + 1 each guest
     general register was given, or 0; how many slots are given out; the registers
     whose host copy equals memory; and the emitter's calls + bound sites when
     that set was last known good. */
  uint8_t gpr_slot[8];
  unsigned gpr_slots;
  int gpr_x87; /* the x87 track has its two registers, for the rest of the block */
  unsigned gpr_live;
  unsigned gpr_epoch;
  /* The same for the guest XMM registers, in host XMM registers. */
  uint8_t xmm_slot[8];
  unsigned xmm_slots;
  unsigned xmm_live;
  /* Deferred write-back (DEFERRED WRITE-BACK above): whether the mapping
     allows it, whether the instruction being emitted may defer, the guest
     registers written only in their host registers, and whether a join or
     call found one still dirty, which retranslates the block without it. */
  int lazy;
  int lazy_insn;
  unsigned gpr_dirty;
  unsigned xmm_dirty;
  int lazy_failed;
  unsigned deferred_writes; /* register writes left dirty, for X86pJitBlock */
  /* Whether MEMBASE_REG holds plan.host, and the flow epoch when it was
     loaded. */
  int membase_live;
  unsigned membase_epoch;
  /* The kind word the block last stored to the flag record, and the flow
     epoch when it did; see THE PROOF in jit_x64_cond.c. */
  int flag_word_known;
  uint16_t flag_word;
  unsigned flag_word_epoch;
  size_t host_flags_at; /* THE HOST'S FLAGS below: the position they hold at */
  unsigned flag_helper_calls;
  unsigned conds;
  unsigned cond_unknown_kind;
  unsigned cond_helper_calls;
  unsigned cond_inline;
  unsigned cond_proven;
  MemPlan plan;
  /* Memory-fault sites and the guest EIP each reports. The EIP is loaded in
     the block's tail, on a trampoline per run of sites that share one, not
     before every access (note_fault). fault_tail_bytes is what those
     trampolines will take. */
  X86pEmitSite faults[MAX_INSNS * 2];
  uint32_t fault_eips[MAX_INSNS * 2];
  uint32_t fault_x87[MAX_INSNS * 2]; /* x87_track_word at the site */
  unsigned nfaults;
  size_t fault_tail_bytes;
  X86pEmitSite divide_faults[MAX_INSNS];
  unsigned ndivide_faults;
  /* A Jcc's inline condition whose recorded-kind guard failed is completed by
     x86p_cond out of line, after the block's exits, and jumps back. A Jcc ends
     its block, so there is at most one, and X86P_JIT_EPILOGUE_BYTES holds it. */
  int has_cond_slow;
  SideExit side_exits[MAX_SIDE_EXITS + 1u]; /* and a loop's way out */
  unsigned nside_exits;
  X86pEmitSite cond_slow_guard;
  size_t cond_slow_resume;
  uint8_t cond_slow_cond;
  const LoopPlan *loop; /* LOOPS above; NULL in the translation that records it */
  size_t loop_head;
} BlockCtx;

/* The emitter's calls plus bound jump sites. Between two points with the same
   epoch the code ran straight through: no helper could write guest state and
   no other path arrived. */
static inline unsigned block_flow_epoch(const X86pEmit *e) {
  return e->calls + e->sites_bound;
}

/* THE HOST'S FLAGS after a 32-bit ALU form are the guest's, wherever flags.c
   derives them from the recorded tuple, and stay so while only moves follow.
   A form that ends that way says so, and a condition read at the same position
   of the code needs no second comparison. */
static inline void host_flags_hold(BlockCtx *c) {
  c->host_flags_at = c->e->len;
}
static inline int host_flags_held(const BlockCtx *c) {
  return c->host_flags_at == c->e->len;
}

/* Leave for `target` where the guest condition holds, through a side exit, and
   go on; and the side exits, after the block's own, with the most bytes one
   takes. */
void x86p_x64_emit_jcc_side(BlockCtx *c, uint8_t cond, uint32_t target, int last_kind, int last_w);
void emit_side_exits(BlockCtx *c);
size_t side_exit_bytes(void);

/* What the side exits so far take after the block's own exits; and whether
   `insn` leaves through one, is a JMP the block follows, or closes a loop (LOOPS), a Jcc's way out of which
   is a side exit too. `room` is what is left beyond a worst-case instruction
   and a whole block end. */
size_t side_tail_bytes(const BlockCtx *c);
int is_side_exit(const BlockCtx *c, const X86pInsn *insn, size_t room);
int is_followed_jump(const BlockCtx *c, const X86pInsn *insn);
int is_loop_back(const BlockCtx *c, const X86pInsn *insn, uint32_t pc, int last_kind, int last_w, size_t room);

/* The loop's entry and head, and the jump back to it (LOOPS). */
void emit_loop_head(BlockCtx *c, const LoopPlan *plan);
void emit_loop_back(BlockCtx *c);

/* Emit the out-of-line x86p_cond path recorded in `c`, if any; after the
   exits. */
void x86p_x64_emit_cond_slow_path(BlockCtx *c);

/*
 * Leave HOSTPTR_REG pointing at the guest operand of width `w`, or record a
 * fault site that jumps to the block's fault stub. The width is the ACCESS
 * width, not a constant: a two-byte access ending one byte past the mapping
 * must be refused.
 */
void emit_mem_prepare_w(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip, int w);

/*
 * The guest operand of width `w` as a host memory operand, or a fault site,
 * as emit_mem_prepare_w, without forming the host address in HOSTPTR_REG
 * first: a high mapping's operand is [MEMBASE_REG + offset], a low one's
 * [offset + base], an identity one's [offset]. In a guarded whole-space
 * mapping, a guest address that is one cached register is the offset
 * itself, with nothing copied, and a constant address or, with an edge guard
 * (X86pMem.edge_guard), a register's small displacement is the operand's own.
 *
 * The operand names EA_REG, ADDR_TMP, MEMBASE_REG or a guest register's
 * cache register: it is good until one of those is written, or a call, so a
 * form that computes into EAX between its read and its write-back uses
 * emit_mem_prepare_w instead.
 */
X86pHostMem emit_mem_operand_w(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip, int w);

/* MEMBASE_REG holds the mapping's base, where its operands use it. */
void emit_membase(BlockCtx *c);

/* The operand for EA_REG's address, already bounds-checked: the stack forms'
   emit_mem_operand_w. */
X86pHostMem emit_host_operand(BlockCtx *c);

/* The pieces of that, for the forms that compose them differently
   (jit_x64_mem.c): LEA's offset without a segment base, the linear address an
   access uses, the bounds check whose returned site the caller binds, and the
   host pointer for an address that passed it. */
void emit_address_parts(BlockCtx *c, const X86pOperand *o);
/* Dword guest register `reg` = that offset, computed in its cache register. */
void emit_address_to_gpr(BlockCtx *c, const X86pOperand *o, int reg);
/* Whether an access of `w` bytes needs no bounds check in this mapping, and
   the operand for a guest address in any register there. */
int plan_is_guarded(const MemPlan *plan, int w);
X86pHostMem emit_guarded_operand(BlockCtx *c, X86pHostReg address);
void emit_effective_address(BlockCtx *c, const X86pOperand *o);
void emit_bounds_check(BlockCtx *c, int w, uint32_t insn_eip);
void emit_host_pointer(BlockCtx *c);
/* The tail bytes of one memory-fault trampoline: MOV r10d, imm32 and a JMP
   rel32 to the shared stub. */
#define FAULT_TRAMPOLINE_BYTES 11u

/* Record a site that jumps to the block's memory-fault stub reporting guest
   `eip`, or to its divide-error stub. */
void note_fault(BlockCtx *c, X86pEmitSite site, uint32_t eip);
void note_divide_fault(BlockCtx *c, X86pEmitSite site);

/* Guest CPU layout, shared by every x64 emission family. These were statics in
   jit_x64.c until jit_x64_cond.c needed the same two answers; jit_arm64_internal.h
   states the identical, arch-independent forms. */
static inline int32_t reg_off(int index) {
  return (int32_t)(offsetof(X86pCpu, reg) + (size_t)index * sizeof(uint32_t));
}

static inline int32_t flags_off(void) {
  return (int32_t)offsetof(X86pCpu, flags);
}

/*
 * The recorded flag kind and operand width, as ONE 16-bit field: the inline
 * condition guard reads them with one load, so they are written with one
 * store. Two byte stores cannot forward to that wider load, and on the Dead
 * Zone route waiting for them to retire was 7% of translated-code samples.
 */
_Static_assert(offsetof(X86pFlags, w) == offsetof(X86pFlags, kind) + 1u,
               "kind and width are stored and read as one 16-bit value");

/* The lazy tuple's fields. */
#define FLAG_A (flags_off() + (int32_t)offsetof(X86pFlags, a))
#define FLAG_B (flags_off() + (int32_t)offsetof(X86pFlags, b))
#define FLAG_R (flags_off() + (int32_t)offsetof(X86pFlags, r))
#define FLAG_CARRY_IN (flags_off() + (int32_t)offsetof(X86pFlags, carry_in))

static inline int32_t flag_kind_off(void) {
  return flags_off() + (int32_t)offsetof(X86pFlags, kind);
}

static inline uint16_t flag_kind_word(unsigned kind, unsigned w) {
  return (uint16_t)(kind | (w << 8));
}

/*
 * Where a guest register operand of width `w` lives, as a byte offset.
 *
 * The host is little-endian and the guest slot is a dword, so the low byte of a
 * register is the slot's first byte and a HIGH byte register (AH, CH, DH, BH)
 * is its second. That means narrow writes need no read-modify-write at all: a
 * one-byte store to the right offset preserves the other 24 bits by
 * construction, which is exactly the rule x86p_reg_write states.
 *
 * x86p_byte_reg owns which register an index names -- indices 4..7 are the
 * SECOND byte of EAX..EBX, not four different registers -- so this does not
 * restate it.
 */
static inline int32_t reg_off_w(int index, int w) {
  if (w == 1) {
    int shift = 0;
    int r = x86p_byte_reg(index, &shift);
    return reg_off(r) + shift / 8;
  }
  return reg_off(index);
}

/* Load a guest value of width `w` into `dst`, zero-extended. The upper bits are
   cleared rather than left alone because the value is about to be stored back
   at that width, and stale high bits would be written into the neighbouring
   part of a register the guest still owns. */
static inline void emit_load_w_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m, int w) {
  if (w == 1) {
    x86p_emit_load8_zx_m(e, dst, m);
  } else if (w == 2) {
    x86p_emit_load16_zx_m(e, dst, m);
  } else {
    x86p_emit_load32_m(e, dst, m);
  }
}

static inline void emit_store_w_m(X86pEmit *e, X86pHostMem m, X86pHostReg src, int w) {
  if (w == 1) {
    x86p_emit_store8_reg_m(e, m, src);
  } else if (w == 2) {
    x86p_emit_store16_reg_m(e, m, src);
  } else {
    x86p_emit_store32_m(e, m, src);
  }
}

static inline void emit_store_imm_w_m(X86pEmit *e, X86pHostMem m, uint32_t imm, int w) {
  if (w == 1) {
    x86p_emit_store8_imm_m(e, m, (uint8_t)(imm & 0xFFu));
  } else if (w == 2) {
    x86p_emit_store16_imm_m(e, m, (uint16_t)(imm & 0xFFFFu));
  } else {
    x86p_emit_store32_imm_m(e, m, imm);
  }
}

static inline void emit_load_w(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp, int w) {
  emit_load_w_m(e, dst, x86p_host_mem(base, disp), w);
}

static inline void emit_store_w(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src, int w) {
  emit_store_w_m(e, x86p_host_mem(base, disp), src, w);
}

static inline void emit_store_imm_w(X86pEmit *e, X86pHostReg base, int32_t disp, uint32_t imm, int w) {
  emit_store_imm_w_m(e, x86p_host_mem(base, disp), imm, w);
}

void emit_epilogue(X86pEmit *e, uint32_t next_eip, X86pJitExit exit);
void emit_epilogue_from(X86pEmit *e, X86pHostReg eip_reg, X86pJitExit exit);
/* The routines a block's exits and x87 forms call, after its exits and fault
   stubs: the chain probe and the x87 cache's (jit_x64_x87_inline.h). */
void emit_tail_routines(BlockCtx *c);
/* Where the block's memory faults and divide errors land, after its exits. */
void emit_fault_stubs(BlockCtx *c);

/* The block's exits to a next guest EIP: chained through a slot of
   `c->chain` when the translation has one (jit_chain.h), otherwise the plain
   return. emit_block_end chains only kX86pJitExitBlockEnd. emit_exit_from is
   for a target computed at run time, and asks the front array when it misses
   its slot (jit_chain.h, THE PROBE). */
void emit_exit(BlockCtx *c, uint32_t next_eip);
void emit_exit_from(BlockCtx *c, X86pHostReg eip_reg);
void emit_block_end(BlockCtx *c, uint32_t next_eip, X86pJitExit exit);
/* EAX nonzero: to `taken`; zero: to `not_taken`. */
void emit_two_way_exit(BlockCtx *c, uint32_t taken, uint32_t not_taken);
/* The same two exits, chosen by host condition `host_cond` on the current
   host EFLAGS instead of by RAX. */
void emit_exits_on(BlockCtx *c, uint8_t host_cond, uint32_t taken, uint32_t not_taken);
/* Push RSI onto the guest stack (PUSH's store), faulting as PUSH does. */
void emit_push_rsi(BlockCtx *c, uint32_t insn_eip);
/* CALL rel32, JMP and CALL through a register or memory, and RET imm16
   (jit_x64_branch.c): each ends the block with an exit to its target. */
void emit_call_rel(BlockCtx *c, uint32_t return_eip, uint32_t target, uint32_t insn_eip);
void emit_jmp_indirect(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_call_indirect(BlockCtx *c, const X86pInsn *insn, uint32_t return_eip, uint32_t insn_eip);
void emit_ret(BlockCtx *c, uint32_t release, uint32_t insn_eip);
/* The end of a direct CALL whose return address is pushed: `leaf` completes
   it in place and the block leaves for `return_eip`, or declines and the block
   leaves for `target` as an ordinary call does (X86pJitLeafFn). */
void emit_leaf_call(BlockCtx *c, X86pJitLeafFn leaf, uint32_t return_eip, uint32_t target);
void emit_loop(BlockCtx *c, const X86pInsn *insn, uint32_t target, uint32_t next);

/* The guest ALU operations emitted as host arithmetic plus the lazy tuple
   (jit_x64_alu.c). `last_kind` is the kind the previous flag writer in this
   block recorded, or -1; `flags_dead` skips the tuple a later instruction
   overwrites unread. */
int inline_alu_shape(uint8_t alu, X86pHostAlu *host, X86pFlagKind *kind, int *writes_dest);
/* Whether the carry-in after a flag writer of `last_kind` (or -1) is computed
   inline, rather than by a call to x86p_flag_cf. */
int carry_in_is_inline(int last_kind);
/* A 32-bit ROL or ROR by an immediate or CL, emitted as the host rotate when its
   flags are dead (jit_flag_liveness.h); otherwise it goes to x86p_alu. */
int rotate_is_inline(const X86pInsn *insn);
/* A 32-bit ADC or SBB as the host instruction on the derived carry, recording the
   host's EFLAGS as Explicit, or only the value when its flags are dead. */
int carry_alu_is_inline(const X86pInsn *insn);
void emit_carry_alu(BlockCtx *c, const X86pInsn *insn, int last_kind, int flags_dead, uint32_t insn_eip);
/* Records the EFLAGS word in `eflags` as the Explicit state x86p_flags_set_explicit stores. */
void emit_flags_explicit(BlockCtx *c, X86pHostReg eflags);
/* Whether emit_simd_bits records this instruction's flags as Explicit inline (COMISS, UCOMISS). */
int simd_writes_explicit_flags(const X86pInsn *insn);
void emit_rotate_flags_dead(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
/* The same rotate by a constant with its flags live, when the previous flag writer is this
   block's ADD, SUB, logical op or Explicit word: the kept flags replayed on the host, CF and OF
   computed, recorded as Explicit. Returns whether it recorded (0 for a zero count). */
int rotate_flags_live_is_inline(const X86pInsn *insn, int last_kind, int last_w);
int emit_rotate_flags_live(BlockCtx *c, const X86pInsn *insn, int last_kind, uint32_t insn_eip);
void emit_alu_inline(BlockCtx *c,
                     const X86pInsn *insn,
                     X86pHostAlu host,
                     X86pFlagKind kind,
                     int writes_dest,
                     int last_kind,
                     int flags_dead,
                     uint32_t insn_eip);
/* INC, DEC, NEG and NOT: the kind recorded, or -1 for NOT. */
int emit_alu_unary_inline(BlockCtx *c, const X86pInsn *insn, int last_kind, int flags_dead, uint32_t insn_eip);
void emit_alu_helper(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);

/* What emit_shift_inline says the flag state holds afterwards, besides a kind
   it recorded: a count known to be zero writes no flags, and a CL count is not
   known until the block runs. */
#define SHIFT_FLAGS_UNKNOWN (-1)
#define SHIFT_FLAGS_UNCHANGED (-2)

int emit_shift_inline(BlockCtx *c, const X86pInsn *insn, int flags_dead, uint32_t insn_eip);

void emit_cpu_transfer(BlockCtx *c, uint8_t op);

/* Whether the mapping kind lets register writes wait for an observation
   point (DEFERRED WRITE-BACK above): a whole-space span with a guard of at
   least 16 bytes, where no access is bounds-checked and a host fault is not
   delivered to the guest (jit_x64_mem.c). */
int plan_defers_writes(const MemPlan *plan);

int simd_bits_is_emittable(const X86pInsn *insn);
void emit_simd_bits(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
int simd_call_is_emittable(const X86pInsn *insn);
void emit_simd_call(BlockCtx *c, const X86pInsn *insn, uint32_t pc);

int x87_register_is_emittable(const X86pInsn *insn);
void emit_x87_register(BlockCtx *c, const X86pInsn *insn);

void emit_mul32(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
/* DIV and IDIV r/m32 through the semantic owner; a divide error leaves the
   block through its divide fault stub. */
void emit_div32(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int signed_divide);
/* IMUL r, r/m[, imm] at 16 or 32 bits. */
void emit_imul_to_register(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int flags_dead);

int double_shift_is_emittable(const X86pInsn *insn);
void emit_double_shift(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
int bit_is_emittable(const X86pInsn *insn);
void emit_bit(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
int bit_scan_is_emittable(const X86pInsn *insn);
/* BSF and BSR: the host's own where `flags_dead`, with nothing recorded. */
void emit_bit_scan(BlockCtx *c, const X86pInsn *insn, uint32_t pc, int flags_dead);
int exchange_rmw_is_emittable(const X86pInsn *insn);
void emit_exchange_rmw(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
void emit_cmpxchg8b(BlockCtx *c, const X86pInsn *insn, uint32_t pc);

#endif /* X86PORT_JIT_X64_INTERNAL_H */
