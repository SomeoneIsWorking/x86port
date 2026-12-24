/*
 * jit_arm64_internal.h -- the contract between jit_arm64.c and its per-family
 * integer and x87 emission units.
 *
 * The AArch64 counterpart of jit_x64_internal.h: same shape, same contract,
 * different host registers and a different emitter type. NOT a public header.
 */
#ifndef X86PORT_JIT_ARM64_INTERNAL_H
#define X86PORT_JIT_ARM64_INTERNAL_H

#include "cpu.h"
#include "decode.h"
#include "emit_arm64.h"
#include "jit_arm64_cond.h"
#include "jit_chain.h"
#include "jit_x64.h"
#include "simd.h"

#include <stddef.h>
#include <stdint.h>

/*
 * The host register holding the X86pCpu pointer for the life of a block. X19
 * is callee-saved, so the BLR helper calls this backend emits cannot clobber
 * it -- the AArch64 counterpart of CPU_REG=RBX on the x64 side.
 */
#define CPU_REG kA64X19

/*
 * Scratch roles in the emitted memory sequence, kept OUTSIDE x0..x7 so they
 * survive across the AAPCS64 argument setup for every helper call: x0..x7 are
 * reloaded fresh immediately before each BLR, exactly as the x64 backend
 * reloads RDI/RSI/RDX/RCX/R8 last. A collision between a role register and an
 * argument register would be silent -- the call would receive a stale
 * address instead of the one just computed.
 */
#define EA_REG kA64X10      /* the guest effective address, 32-bit */
#define RUN_REG kA64Fp      /* the chain's run header (X86pJitChainRun), where the block has one */
#define HOSTPTR_REG kA64X11 /* the host address it maps to */
#define FAULTPC_REG kA64X12 /* guest EIP to report if the access faults */
/*
 * ADDR_TMP and CARRY_REG must be DIFFERENT registers, and that is a
 * correctness constraint rather than a preference -- see jit_x64_internal.h's
 * comment on the same pair. The carry-in bit is computed before the address,
 * from the OLD flag state, but must not be stored until the bounds check has
 * passed, so it stays live in CARRY_REG across the whole address computation.
 */
#define ADDR_TMP kA64X13  /* index/offset scratch during address forming */
#define CARRY_REG kA64X14 /* the pending carry-in bit, until safe to store */

/* The indirect branch/call target, read before anything else touches memory
   (see emit_read_branch_target in jit_arm64.c). Its own role register for the
   same reason: CALL [ESP+4] must read the stack as it stands before the
   return address push disturbs it. */
#define TARGET_REG kA64X15

/*
 * The host address of the block's mapping (MemPlan.host), set once by the
 * prologue and held for the whole dispatcher entry. Callee-saved, so every
 * helper and leaf call keeps it; a chained transfer enters past the prologue
 * into a block translated against the same mapping, so the value is already
 * right. A guest access then forms its host address with one ADD instead of
 * materialising the 64-bit base with up to four MOVZ/MOVK every time.
 */
#define MEM_BASE_REG kA64X22

/*
 * THE GUEST'S EIGHT GENERAL REGISTERS live in callee-saved host registers from
 * the prologue to the return to the dispatcher, chained transfers included.
 * The emitter's register window (emit_arm64.h) turns every access to
 * X86pCpu.reg through CPU_REG into an access to its host register, so a form
 * that knows nothing of this is still right; the frequent ones name
 * guest_reg() and need no copy.
 *
 * X86pCpu.reg is therefore out of date inside a block, except where memory is
 * observed (BlockCtx.unobserved is 0): each write then goes to both. Code that
 * reads or writes the registers through a pointer to the CPU -- a leaf, a
 * helper -- is called by emit_cpu_call, which stores them all before the call
 * and loads them all after it. A leaf may hand the guest over to another
 * thread meanwhile; the host registers hold only this thread's.
 *
 * X29 is left alone: Apple's ABI and the frame-pointer unwinders want it.
 */
static inline X86pA64Reg guest_reg(int index) {
  static const X86pA64Reg host[8] = {kA64X20, kA64X21, kA64X23, kA64X24, kA64X25, kA64X26, kA64X27, kA64X28};
  return host[index & 7];
}

/* x8 and x9 are the ENCODER's own internal scratch (see emit_arm64.c's
   A64_SCRATCH and its store8_imm/store16_imm/store32_imm/cmp_w_imm
   fallbacks) -- never used here to carry a value across more than one
   emit_arm64.h call, and never assigned a role above. */

/* Guest instructions per block, and the host bytes past which none is added:
   a TBZ to the block's tail reaches 32 KB. */
#define MAX_INSNS 128
#define MAX_BLOCK_BYTES 20480u

/*
 * THE MAPPING IS BAKED IN AS CONSTANTS -- see jit_x64_internal.h's MemPlan for
 * the full rationale, which applies identically here.
 */
typedef struct MemPlan {
  uint64_t host;
  uint32_t lo;
  uint32_t size;
  uint32_t guard_above; /* X86pMem.guard_above */
  uint32_t edge_guard;  /* X86pMem.edge_guard */
} MemPlan;

/* An open run of cached x87 values (jit_arm64_x87_cache.h). */
typedef struct X87RunSlot {
  uint8_t now;    /* occupied, empty, or not read yet */
  uint8_t entry;  /* the same, as memory still holds it */
  uint8_t cached; /* D(8 + dreg) holds the value */
  uint8_t dreg;
  uint8_t dirty;  /* memory does not hold the value */
  uint8_t exact;  /* the value is exactly the binary64, not a rounding of it */
  uint8_t single; /* ... and exactly a binary32 */
} X87RunSlot;

/* One instruction's refusals: they leave with the run's state as the
   instruction found it. */
typedef struct X87RunExit {
  uint64_t description;
  uint32_t eip;
  unsigned first;
  unsigned count;
} X87RunExit;

typedef struct X87Run {
  int open;
  int reserved;    /* its tail bytes are in `tail_reserve` */
  int mode_proven; /* this block has checked the arithmetic mode */
  uint8_t delta;   /* TOP now, less TOP where the run opened */
  uint8_t dregs;   /* bit r: D(8 + r) is taken */
  X87RunSlot slot[8];
  unsigned faults_before;
  X87RunExit exits[MAX_INSNS];
  unsigned nexits;
  X86pA64EmitSite sites[MAX_INSNS * 6];
  unsigned nsites;
  X86pA64EmitSite fetch[MAX_INSNS * 2];
  unsigned nfetch;
  X86pA64EmitSite store[MAX_INSNS * 2];
  unsigned nstore;
} X87Run;

/* A guest operand's host address: `base` and the displacement its access adds. */
typedef struct X86pA64HostAt {
  X86pA64Reg base;
  int32_t disp;
} X86pA64HostAt;

/* An inline SSE form's way out for a NaN result (jit_arm64_sse.c): the branch
   that leaves, and what the helper call in the block's tail needs. */
typedef struct X86pA64ColdSimd {
  X86pA64EmitSite site;
  size_t resume;
  uint32_t shape;
  uint32_t immediate;
  int memory; /* the operand is in memory, at: */
  X86pA64HostAt at;
  int bases;     /* X16 or X17 holds a base the way back uses */
  uint8_t dirty; /* X86pA64Vectors.dirty at the branch */
  uint8_t valid; /* X86pA64Vectors.valid at `resume` */
} X86pA64ColdSimd;

/*
 * The flag tuple of an ALU form whose Jcc comes next, still in registers and
 * not yet in X86pCpu. Where the branch is a side exit and the block overwrites
 * the flags unread after it, only the exit stores the tuple; anything else that
 * follows makes emit_sunk_flags store it first.
 */
typedef struct X86pA64SunkFlags {
  int on;
  int compare; /* NZCV holds them, as an FCMP left it, and the registers nothing */
  X86pA64Reg a;
  X86pA64Reg b;
  X86pA64Reg r;
  int kind;
  int w;
} X86pA64SunkFlags;

/*
 * SIDE EXITS. In a chaining translation a forward Jcc does not end its block:
 * the taken side leaves through an exit of its own in the tail, and the block
 * goes on with the instruction after the branch. Forward, because a backward
 * branch is most often a loop's and taken. A forward JMP does not end it
 * either: the block goes on at the target, which emits nothing;
 * X86pJitBlock.guest_len then spans what was jumped over too, so at most
 * FOLLOWED_JUMP_BYTES are.
 *
 * LOOPS. A block that ends by going back to its own first instruction jumps to
 * the point past its prologue. The guest's registers are where they always
 * are, and everything else the block proved it proves again on the way round.
 * Going round is a transfer like any other: it steps the run's budget and
 * leaves at the run's stop address.
 */
#define FOLLOWED_JUMP_BYTES 1024u
#define MAX_SIDE_EXITS 6u
#define SIDE_EXIT_BYTES 176u
typedef struct SideExit {
  X86pA64EmitSite at;
  uint32_t target;
  X86pA64SunkFlags flags; /* what it stores first, */
  uint8_t vectors;        /* and the XMM registers: X86pA64Vectors.dirty */
} SideExit;

/* Where an exit whose slot does not lead to its address goes: to the probe with
   the address in W0, or back to the dispatcher, the slot saying where to. */
typedef enum X86pA64Way { kWayProbe, kWayMiss } X86pA64Way;

/*
 * Per-block emission state. The fault sites are collected rather than bound
 * as they are made, because they all jump to ONE stub emitted after the
 * normal epilogue.
 */
typedef struct BlockCtx {
  X86pA64Emit *e;
  const X86pMem *mem;
  unsigned flag_helper_calls;
  unsigned conds;
  unsigned cond_helper_calls;
  unsigned cond_inline;
  unsigned cond_unknown_kind;
  MemPlan plan;
  /* The flag tuple's registers (X86pA64FlagRegs): `flag_regs_out` is set by
     an inline flag writer as it records the tuple, and the translator hands
     it to the NEXT guest instruction alone as `flag_regs_in`, so a Jcc or
     SETcc right after a CMP reads the registers it would otherwise reload. */
  X86pA64FlagRegs flag_regs_out;
  X86pA64FlagRegs flag_regs_in;
  /* Set for a flag writer that may leave its tuple in `sunk`, for a Jcc on
     `sink_cond`. */
  int sink_flags;
  uint8_t sink_cond;
  /* Set for an INC or DEC whose preserved CF nothing reads: the Jcc after it
     does not, and both its ways on overwrite the flags unread. */
  int carry_unread;
  X86pA64SunkFlags sunk;
  uint32_t eip; /* the block's own address */
  size_t loop_head;
  SideExit side_exits[MAX_SIDE_EXITS + 1u]; /* and a loop's way out */
  unsigned nside_exits;
  X86pA64EmitSite faults[MAX_INSNS * 2];
  unsigned nfaults;
  X86pA64EmitSite divide_faults[MAX_INSNS];
  unsigned ndivide_faults;
  /* Exit slots for chained transfers (jit_chain.h), or NULL: every exit then
     returns to the dispatcher. */
  X86pJitChain *chain;
  unsigned chain_exits;
  unsigned chain_exits_unslotted;
  /* Exits' ways out, to the shared code. */
  struct {
    X86pA64EmitSite at;
    X86pA64Way way;
  } ways[MAX_SIDE_EXITS + 6u];
  unsigned nways;
  /* The set the block branches to, or NULL when it carries its own; and the
     head's branch there. */
  const X86pJitShared *shared;
  X86pA64EmitSite enter;
  X86pA64EmitSite spent; /* the head refusing a transfer the budget is out for */
  /* Leaves (X86pJitLeafFn), only with `chain`: a leaf returns into the block
     through a chained exit. */
  X86pJitLeafResolveFn leaf;
  void *leaf_user;
  X86pJitLeafSites *leaf_sites;
  unsigned leaf_calls;
  unsigned leaf_site_count;
  /* The block's leaf site's refill, which runs only on a miss and so lives in
     the tail (jit_arm64_branch.c): the miss that enters it and the body's
     offsets it returns to. A CALL ends its block, so there is at most one. */
  struct X86pJitLeafSite *site_refill;
  X86pA64EmitSite site_miss;
  size_t site_call_leaf;
  size_t site_reload;
  size_t site_ordinary;
  /* The x87 inline paths' two shared routines (jit_arm64_x87_inline.c): the
     BL sites that call each, bound when the tail emits it. An arithmetic or
     register compare narrows two registers, so a block makes at most two
     narrowing calls per instruction and one widening call. */
  X86pA64EmitSite x87_narrow_calls[MAX_INSNS * 2];
  unsigned x87_narrow_count;
  X86pA64EmitSite x87_widen_calls[MAX_INSNS];
  unsigned x87_widen_count;
  int x87_routines_reserved;
  /* Tail bytes reserved beyond X86P_JIT_EPILOGUE_BYTES, for those routines and
     for an x87 run's exits and routines. */
  size_t tail_reserve;
  /* Branches to the block's one frame return (emit_frame_return). */
  X86pA64EmitSite returns[16];
  unsigned nreturns;
  /* A guarded whole-space mapping: no host fault reaches the guest, so nothing
     sees guest state inside a block (jit_flag_liveness.h). */
  int unobserved;
  int x87_double; /* X86pJitTranslateEnv.x87_double */
  int parallel;   /* X86pJitTranslateEnv.parallel */
  int ebp_frame;  /* EBP holds a frame of this thread's stack at this instruction */
  X87Run x87_run;
  X86pA64ColdSimd cold_simd[MAX_INSNS];
  unsigned ncold_simd;
  X86pA64HostAt host_at; /* the last SSE source read from memory (emit_host_operand) */
} BlockCtx;

/*
 * Leave HOSTPTR_REG pointing at the guest operand of width `w`, or record a
 * fault site that jumps to the block's fault stub. The width is the ACCESS
 * width, not a constant: a two-byte access ending one byte past the mapping
 * must be refused.
 */
void emit_mem_prepare_w(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip, int w);

/* Whether EBP holds a frame of the thread's stack after `insn`, given that it did before (`frame`). */
int ebp_frame_after(int frame, const X86pInsn *insn);

/* The same for one load or store of `w` bytes, in whatever register the address
   is in, less the displacement that access takes as its own. */
X86pA64HostAt emit_host_operand(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip, int w);

/* Its parts, for an address no operand spells: EA_REG = the linear address of
   `o`, then HOSTPTR_REG for the `w` bytes at EA_REG. */
void emit_effective_address(X86pA64Emit *e, const X86pOperand *o);
void emit_checked_host_pointer(BlockCtx *c, uint32_t insn_eip, int w);
/* A plain access: the operand at `pc` to or from a register in one
   instruction after its address. X9 and the address roles are clobbered. */
void emit_guest_load(BlockCtx *c, X86pA64Reg dst, const X86pOperand *o, uint32_t pc, int w);
void emit_guest_store(BlockCtx *c, const X86pOperand *o, X86pA64Reg src, uint32_t pc, int w);
/* The same of the operand `o` that HOSTPTR_REG already points at. */
void emit_host_load(BlockCtx *c, X86pA64Reg dst, const X86pOperand *o, int w);
void emit_host_store(BlockCtx *c, const X86pOperand *o, X86pA64Reg src, int w);
/* `site` jumps to the block's fault stub, which reports FAULTPC_REG. */
void note_fault(BlockCtx *c, X86pA64EmitSite site);

/* Shared CPU-layout and host-instruction primitives for emission families. */
static inline int32_t reg_off(int index) {
  return (int32_t)(offsetof(X86pCpu, reg) + (size_t)index * sizeof(uint32_t));
}

static inline int32_t flags_off(void) {
  return (int32_t)offsetof(X86pCpu, flags);
}

static inline int32_t flag_off(size_t field) {
  return (int32_t)(offsetof(X86pCpu, flags) + field);
}

#define FLAG_A flag_off(offsetof(X86pFlags, a))
#define FLAG_B flag_off(offsetof(X86pFlags, b))
#define FLAG_R flag_off(offsetof(X86pFlags, r))
#define FLAG_KIND flag_off(offsetof(X86pFlags, kind))
#define FLAG_W flag_off(offsetof(X86pFlags, w))
#define FLAG_CARRY_IN flag_off(offsetof(X86pFlags, carry_in))

/*
 * Record the lazy flag tuple from host registers: a and b in one pair store,
 * r, and kind and width -- adjacent bytes -- in one halfword store. Leaves
 * `c->flag_regs_out` naming the registers for the instruction that follows.
 */
void emit_sunk_flags(BlockCtx *c);
void emit_record_flags(BlockCtx *c, X86pA64Reg a, X86pA64Reg b, X86pA64Reg r, int kind, int w);
/* Record the EFLAGS word of the floating-point compare NZCV holds, as COMISS
   and FCOMI leave it. Writes W0-W2. */
void emit_record_compare(BlockCtx *c);
/* The same flags left in NZCV, for the Jcc that follows to read there
   (x86p_a64_condition_after_fcmp). */
void emit_sink_compare(BlockCtx *c);

/* ---- calling a host helper ------------------------------------------------
 * The AAPCS64 counterpart of x64's repeated "mov r64,imm64; call r64"
 * sequence: the target address is materialised into X9 -- the encoder's own
 * second scratch, never a role register and never live across more than this
 * one call -- and BLR'd immediately. Arguments must already be in X0..X7. */
static inline void emit_call(X86pA64Emit *e, void *fn) {
  x86p_a64_emit_mov_x_imm64(e, kA64X9, (uint64_t)(uintptr_t)fn);
  x86p_a64_emit_blr(e, kA64X9);
}

/* Call the routine `at` bytes into the block's shared set (jit_arm64_shared.c),
   around which the block keeps its XMM registers. */
void emit_shared_call(X86pA64Emit *e, uint32_t at);

/* A helper that reads or writes the guest's registers through the CPU. The
   shared set stores and loads them for every such call. */
static inline void emit_cpu_call(X86pA64Emit *e, void *fn) {
  if (e->routines) {
    x86p_a64_emit_mov_x_imm64(e, kA64X9, (uint64_t)(uintptr_t)fn);
    emit_shared_call(e, e->routines->call);
    return;
  }
  x86p_a64_emit_window_store(e);
  emit_call(e, fn);
  x86p_a64_emit_window_load(e);
}

/* `e` wrote guest_reg(index) itself. */
static inline void emit_wrote_reg(X86pA64Emit *e, int index) {
  x86p_a64_emit_window_wrote(e, (unsigned)index);
}

/* Where a guest register operand of width `w` lives, as a byte offset --
   identical to jit_x64.c's reg_off_w, arch-independent. */
static inline int32_t reg_off_w(int index, int w) {
  if (w == 1) {
    int shift = 0;
    int r = x86p_byte_reg(index, &shift);
    return reg_off(r) + shift / 8;
  }
  return reg_off(index);
}

static inline void emit_load_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp, int w) {
  if (w == 1) {
    x86p_a64_emit_load8_zx(e, dst, base, disp);
  } else if (w == 2) {
    x86p_a64_emit_load16_zx(e, dst, base, disp);
  } else {
    x86p_a64_emit_load32(e, dst, base, disp);
  }
}

static inline void emit_store_w(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src, int w) {
  if (w == 1) {
    x86p_a64_emit_store8_reg(e, base, disp, src);
  } else if (w == 2) {
    x86p_a64_emit_store16_reg(e, base, disp, src);
  } else {
    x86p_a64_emit_store32(e, base, disp, src);
  }
}

/* A register operand's value: its host register for a whole dword, else
   `scratch` with the field zero-extended. */
static inline X86pA64Reg emit_reg_value(X86pA64Emit *e, const X86pOperand *o, int w, X86pA64Reg scratch) {
  if (w == 4) {
    return guest_reg(o->reg);
  }
  emit_load_w(e, scratch, CPU_REG, reg_off_w(o->reg, w), w);
  return scratch;
}

/*
 * THE XMM REGISTERS a block uses stay in V16..V23 from their first use to its
 * end (X86pA64Vectors): one written reaches X86pCpu at the block's exits, at a
 * call, and before a form that can leave the block from its middle. Between
 * blocks they are in X86pCpu.
 */

/* What a block shares with every other (jit_arm64_shared.c). The head, which the
   dispatcher enters and a transfer skips, opens the window; `through` when
   memory is observed. The ways are the last of the block: its branches to the
   probe, the leave and the return, and the set itself where `shared` is NULL. */
void emit_block_head(BlockCtx *c, int through);
void emit_shared_ways(BlockCtx *c);

/* Block exits (jit_arm64_branch.c). */
/* Return X0 to the dispatcher: a branch to the tail's one frame return, which
   stores the guest's registers and leaves the frame the prologue opened. */
void emit_frame_return(BlockCtx *c);
void emit_epilogue(BlockCtx *c, uint32_t next_eip, X86pJitExit exit);
void emit_epilogue_from(BlockCtx *c, X86pA64Reg eip_reg, X86pJitExit exit);
/* The exit to a guest EIP, chained through a slot when the block has them. */
void emit_exit(BlockCtx *c, uint32_t next_eip);
void emit_exit_from(BlockCtx *c, X86pA64Reg eip_reg);
/* The block's last exit: chained when it is a plain block end. */
void emit_block_end(BlockCtx *c, uint32_t next_eip, X86pJitExit exit);
/* NZCV holds `cc` true: to `taken`; otherwise to `not_taken`. Two exits
   rather than one to a selected address, so each keeps its own slot. */
void emit_exits_on(BlockCtx *c, X86pA64Cond cc, uint32_t taken, uint32_t not_taken);
/* A CALL's end, its return address already pushed: to the target, or its
   leaf completes the CALL in place. The indirect form takes its target in
   TARGET_REG and asks a leaf site (jit_leaf_sites.h). */
void emit_call_exit(BlockCtx *c, uint32_t return_eip, uint32_t target);
void emit_call_indirect_exit(BlockCtx *c, uint32_t return_eip);
/* Whether a relative branch leaves through a side exit, is a JMP the block
   follows, or closes a loop, whose Jcc needs a side exit too. `room` is what is
   left beyond a worst-case instruction and the tail. */
int is_side_exit(const BlockCtx *c, const X86pInsn *insn, size_t room);
int is_followed_jump(const BlockCtx *c, const X86pInsn *insn);
int is_loop_back(const BlockCtx *c, const X86pInsn *insn, uint32_t pc, size_t room);
/* Whether the block is a loop on itself with enough floating-point SSE to run
   under X86pA64Vectors.x86_math, which its every way out then ends. */
int block_wants_x86_math(const BlockCtx *c);
/* Decode the instruction at `pc`; `avail` is the mapped bytes there. */
int decode_at(const X86pMem *mem, uint32_t pc, X86pInsn *insn, uint32_t *avail);
/* Leave for `target` where the condition holds and go on otherwise; `flags_dead`
   when they are overwritten unread on the way on, so that the exit alone may
   store the sunk ones, and `exit_flags_dead` when they are at `target` too.
   Returns whether the tuple in X86pCpu is still the one from before them. */
int emit_jcc_side(
    BlockCtx *c, uint8_t cond, uint32_t target, int last_kind, int last_w, int flags_dead, int exit_flags_dead);
void emit_loop_back(BlockCtx *c);
/* The side exits; part of the block's tail. */
void emit_side_exits(BlockCtx *c);
/* After every exit and fault stub: the chain probe the exits jump to. */
void emit_tail_routines(BlockCtx *c);
void emit_loop(BlockCtx *c, const X86pInsn *insn, uint32_t target, uint32_t next);

/* Jcc and SETcc (jit_arm64_cond.c): the condition read off the host flags
   when the block knows who wrote them (`last_kind`, `last_w`), else x86p_cond.
   With `flags_dead`, both successors overwrite the flags unread. */
void emit_jcc(
    BlockCtx *c, uint8_t cond, uint32_t target, uint32_t fallthrough, int last_kind, int last_w, int flags_dead);
void emit_setcc(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int last_kind, int last_w);

void emit_cmovcc(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int last_kind, int last_w);

/* The forms of jit_call_forms.h (jit_arm64_calls.c). */
void emit_simd_call(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
void emit_bit(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
void emit_bit_scan(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
void emit_exchange_rmw(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
void emit_cmpxchg8b(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
void emit_locked(BlockCtx *c, const X86pInsn *insn, uint32_t operation, uint32_t pc);
void emit_string(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_stack_all(BlockCtx *c, uint8_t op, uint32_t pc);

/* Moves, address arithmetic and the stack (jit_arm64_move.c). */
void emit_mov(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_movx(BlockCtx *c, const X86pInsn *insn, int is_signed, uint32_t insn_eip);
void emit_xchg32(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_lea(BlockCtx *c, const X86pInsn *insn);
void emit_leave(BlockCtx *c, uint32_t insn_eip);
void emit_push(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
void emit_pop(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);
/* PUSH of `src`, which is not EA_REG, and a POP into `dst`. */
void emit_push_from(BlockCtx *c, X86pA64Reg src, uint32_t insn_eip);
void emit_pop_to(BlockCtx *c, X86pA64Reg dst, uint32_t release, uint32_t insn_eip);

void emit_alu_helper(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip);

void emit_cpu_transfer(BlockCtx *c, uint8_t op);

/* Whether the host's arithmetic can answer as x86's does (X86pA64Vectors.x86_math). */
int x86p_a64_x86_math_available(void);
/* Which blocks translated from here on run under it. A product leaves this
   alone; a test of the SSE forms asks for each. kA64MathAlways is for blocks
   that end in no transfer. */
typedef enum X86pA64MathUse { kA64MathNever, kA64MathInLoops, kA64MathAlways } X86pA64MathUse;
void x86p_a64_use_x86_math(X86pA64MathUse use);
X86pA64MathUse x86p_a64_x86_math_use(void);
/* Emit an XMM form inline, or emit nothing and return 0 (jit_arm64_sse.c). */
int emit_sse(BlockCtx *c, const X86pInsn *insn, uint32_t pc);
/* Add, subtract, multiply, divide and square root: the forms x86_math saves a test. */
int sse_is_arithmetic(X86pSimdOp op);
/* The helper calls those forms branch to; part of the block's tail. */
void emit_sse_tail(BlockCtx *c);

int x87_register_is_emittable(const X86pInsn *insn);
void emit_x87_register(BlockCtx *c, const X86pInsn *insn);

void emit_mul32(BlockCtx *c, const X86pInsn *insn, uint32_t pc);

int double_shift_is_emittable(const X86pInsn *insn);
void emit_double_shift(BlockCtx *c, const X86pInsn *insn, uint32_t pc);

#endif /* X86PORT_JIT_ARM64_INTERNAL_H */
