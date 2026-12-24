/* jit_arm64_branch.c -- block entry and exits, and the control transfers that
   end a block. The AArch64 counterpart of jit_x64_branch.c: the same chained
   exits (jit_chain.h), with X0 carrying the guest EIP, RUN_REG the run header, W4
   the exit's pending slot and X2/X3 as scratch -- none of which an exit
   carries a value in. A transfer leaves the guest's registers where the block
   entered next expects them; a return stores them (guest_reg). */
#include "emit_arm64_vector.h"
#include "jit_arm64_internal.h"
#include "jit_leaf_sites.h"

#include <stddef.h>

void emit_frame_return(BlockCtx *c) {
  if (c->nreturns >= sizeof c->returns / sizeof c->returns[0]) {
    c->e->overflow = 1;
    return;
  }
  c->returns[c->nreturns++] = x86p_a64_emit_b(c->e);
}

void emit_epilogue(BlockCtx *c, uint32_t next_eip, X86pJitExit exit) {
  x86p_a64_emit_store32_imm(c->e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), next_eip);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X0, (uint32_t)exit);
  emit_frame_return(c);
}

void emit_epilogue_from(BlockCtx *c, X86pA64Reg eip_reg, X86pJitExit exit) {
  x86p_a64_emit_store32(c->e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), eip_reg);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X0, (uint32_t)exit);
  emit_frame_return(c);
}

/*
 * AN EXIT is a jump through its slot (jit_chain.h) and no more: the block it
 * reaches steps the run's budget (emit_block_head), and a slot never leads to a
 * run's stop. The way out of one that is not linked follows it: to the shared code
 * with the slot's index in W4, where the slot says the rest.
 *
 * X3 = the slot's 4 KB of the table, which is past a load's reach from the run
 * header; the slot is the returned displacement on.
 */
static int32_t emit_slot(BlockCtx *c, int64_t slot) {
  const int32_t disp = x86p_jit_chain_slot_disp(c->chain, slot);
  x86p_a64_emit_lea64(c->e, kA64X3, RUN_REG, disp & ~0xFFF);
  return disp & 0xFFF;
}

static void way_out(BlockCtx *c, int64_t slot, X86pA64Way way) {
  X86pA64Emit *e = c->e;
  if (c->nways >= sizeof c->ways / sizeof c->ways[0]) {
    e->overflow = 1; /* an unbound branch would go anywhere; refuse the block */
    return;
  }
  x86p_a64_emit_x86_math_off(e);
  x86p_a64_emit_mov_w_imm32(e, kA64X4, (uint32_t)slot);
  c->ways[c->nways].way = way;
  c->ways[c->nways++].at = x86p_a64_emit_b(e);
}

/* To the guest EIP in W0, for an exit whose target varies: the slot is asked
   whether it is linked to that address, and then the front array. Every
   producer of W0 writes a W register, so X0 is the zero-extended EIP the 64-bit
   compare needs. */
static void emit_chained_exit(BlockCtx *c, int64_t slot) {
  X86pA64Emit *e = c->e;
  X86pA64EmitSite miss;
  const int32_t at = emit_slot(c, slot);
  x86p_a64_emit_load64(e, kA64X2, kA64X3, at + (int32_t)offsetof(X86pJitChainSlot, guest));
  x86p_a64_emit_cmp_x_x(e, kA64X0, kA64X2);
  miss = x86p_a64_emit_bcc(e, kA64CondNe);
  x86p_a64_emit_load64(e, kA64X2, kA64X3, at + (int32_t)offsetof(X86pJitChainSlot, host));
  x86p_a64_emit_br(e, kA64X2);

  x86p_a64_emit_bind(e, miss);
  x86p_jit_chain_describe(c->chain, slot, 0u, c->eip);
  way_out(c, slot, kWayProbe);
}

/* To one constant guest address, linked to it or not at all: nothing is asked,
   and an unlinked slot names the way out. */
static void emit_direct_exit(BlockCtx *c, int64_t slot, uint32_t next_eip) {
  X86pA64Emit *e = c->e;
  const int32_t at = emit_slot(c, slot);
  x86p_a64_emit_load64(e, kA64X2, kA64X3, at + (int32_t)offsetof(X86pJitChainSlot, host));
  x86p_a64_emit_br(e, kA64X2);

  x86p_jit_chain_set_miss(c->chain, slot, x86p_a64_emit_label(e));
  x86p_jit_chain_describe(c->chain, slot, next_eip, c->eip);
  way_out(c, slot, kWayMiss);
}

/* A slot for one exit of the block, or -1 for an exit that only returns. */
static int64_t claim_exit(BlockCtx *c) {
  const int64_t slot = c->chain ? x86p_jit_chain_claim(c->chain) : -1;
  c->chain_exits += slot >= 0;
  c->chain_exits_unslotted += c->chain != NULL && slot < 0;
  return slot;
}

void emit_exit_from(BlockCtx *c, X86pA64Reg eip_reg) {
  const int64_t slot = claim_exit(c);
  if (slot < 0) {
    emit_epilogue_from(c, eip_reg, kX86pJitExitBlockEnd);
    return;
  }
  if (eip_reg != kA64X0) {
    x86p_a64_emit_mov_w_w(c->e, kA64X0, eip_reg);
  }
  emit_chained_exit(c, slot);
}

void emit_exit(BlockCtx *c, uint32_t next_eip) {
  const int64_t slot = claim_exit(c);
  if (slot < 0) {
    emit_epilogue(c, next_eip, kX86pJitExitBlockEnd);
    return;
  }
  emit_direct_exit(c, slot, next_eip);
}

/* ---- side exits and loops (jit_arm64_internal.h) ------------------------------ */

int is_side_exit(const BlockCtx *c, const X86pInsn *insn, size_t room) {
  return c->chain && insn->op == (uint8_t)kX86pInsnJcc && (int32_t)insn->operand[0].imm >= 0 &&
         c->nside_exits < MAX_SIDE_EXITS && room >= SIDE_EXIT_BYTES;
}

int is_followed_jump(const BlockCtx *c, const X86pInsn *insn) {
  return c->chain && insn->op == (uint8_t)kX86pInsnJmp && insn->operand[0].kind == kX86pOperandImm &&
         insn->operand[0].imm < FOLLOWED_JUMP_BYTES;
}

int is_loop_back(const BlockCtx *c, const X86pInsn *insn, uint32_t pc, size_t room) {
  if (!c->chain || pc + insn->length + insn->operand[0].imm != c->eip) {
    return 0;
  }
  return insn->op == (uint8_t)kX86pInsnJmp || (insn->op == (uint8_t)kX86pInsnJcc && room >= SIDE_EXIT_BYTES);
}

/* Fewer than this many operations are not worth the two mode changes, 25-35 ns
   each on a Cortex-A720, against 0.4 ns for what one operation saves. */
#define MATH_LOOP_OPERATIONS 4u

int block_wants_x86_math(const BlockCtx *c) {
  uint32_t pc = c->eip;
  unsigned operations = 0;
  unsigned i;
  if (!c->chain || x86p_a64_x86_math_use() != kA64MathInLoops) {
    return x86p_a64_x86_math_use() == kA64MathAlways;
  }
  for (i = 0; i < MAX_INSNS; i++) {
    X86pInsn insn;
    uint32_t avail;
    if (!decode_at(c->mem, pc, &insn, &avail)) {
      return 0;
    }
    if (is_loop_back(c, &insn, pc, SIDE_EXIT_BYTES)) {
      return operations >= MATH_LOOP_OPERATIONS;
    }
    switch (insn.op) {
    case kX86pInsnSimd:
      operations += sse_is_arithmetic((X86pSimdOp)insn.simd) != 0;
      break;
    case kX86pInsnX87:
    case kX86pInsnCall:
    case kX86pInsnRet:
    case kX86pInsnString:
      return 0;
    case kX86pInsnJmp:
      if (!is_followed_jump(c, &insn)) {
        return 0;
      }
      pc += insn.operand[0].imm;
      break;
    case kX86pInsnJcc:
      if ((int32_t)insn.operand[0].imm < 0) {
        return 0;
      }
      break;
    default:
      break;
    }
    pc += insn.length;
  }
  return 0;
}

/* Back to the head, or out at the run's stop address or with its budget spent.
   The run's `last` is this block already: whatever entered it said so. */
void emit_loop_back(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  const int32_t budget = (int32_t)offsetof(X86pJitChainRun, budget);
  X86pA64EmitSite stopped;
  x86p_a64_emit_mov_w_imm32(e, kA64X0, c->eip);
  x86p_a64_emit_load32(e, kA64X2, RUN_REG, (int32_t)offsetof(X86pJitChainRun, stop));
  x86p_a64_emit_cmp_w_w(e, kA64X0, kA64X2);
  stopped = x86p_a64_emit_bcc(e, kA64CondEq);
  x86p_a64_emit_load64(e, kA64X2, RUN_REG, budget);
  x86p_a64_emit_subs_x_imm(e, kA64X2, 1u);
  x86p_a64_emit_store64(e, RUN_REG, budget, kA64X2);
  x86p_a64_emit_bind_to(e, x86p_a64_emit_bcc(e, kA64CondNe), c->loop_head);
  x86p_a64_emit_bind(e, stopped);
  emit_epilogue_from(c, kA64X0, kX86pJitExitBlockEnd);
}

void emit_side_exits(BlockCtx *c) {
  unsigned i;
  for (i = 0; i < c->nside_exits; i++) {
    const SideExit *side = &c->side_exits[i];
    const size_t start = c->e->len;
    x86p_a64_emit_bind(c->e, side->at);
    x86p_a64_emit_x86_math_off(c->e);
    c->e->vectors.dirty = side->vectors;
    x86p_a64_emit_vectors_flush(c->e);
    c->sunk = side->flags;
    emit_sunk_flags(c);
    emit_exit(c, side->target);
    if (c->e->len - start > SIDE_EXIT_BYTES) {
      c->e->overflow = 1; /* past what the translator reserved: refuse the block */
    }
  }
}

void emit_block_end(BlockCtx *c, uint32_t next_eip, X86pJitExit exit) {
  if (exit == kX86pJitExitBlockEnd) {
    emit_exit(c, next_eip);
  } else {
    emit_epilogue(c, next_eip, exit);
  }
}

void emit_exits_on(BlockCtx *c, X86pA64Cond cc, uint32_t taken, uint32_t not_taken) {
  const X86pA64EmitSite branch = x86p_a64_emit_bcc(c->e, cc);
  emit_exit(c, not_taken);
  x86p_a64_emit_bind(c->e, branch);
  emit_exit(c, taken);
}

/* The leaf is entered as the callee would be, EIP included. Taken: on at the return address;
   declined: the ordinary CALL, to the target. */
static void emit_leaf_call(BlockCtx *c, X86pJitLeafFn leaf, uint32_t return_eip, uint32_t target) {
  x86p_a64_emit_store32_imm(c->e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), target);
  x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
  emit_cpu_call(c->e, (void *)leaf);
  c->leaf_calls++;
  x86p_a64_emit_tst_w_w(c->e, kA64X0, kA64X0);
  emit_exits_on(c, kA64CondNe, return_eip, target);
}

void emit_call_exit(BlockCtx *c, uint32_t return_eip, uint32_t target) {
  const X86pJitLeafFn leaf = c->leaf ? c->leaf(target, c->leaf_user) : NULL;
  if (leaf) {
    emit_leaf_call(c, leaf, return_eip, target);
    return;
  }
  emit_exit(c, target);
}

/*
 * A CALL through a register or memory with a leaf site (jit_leaf_sites.h), its
 * return address pushed and its target in TARGET_REG; x86-64's emit_leaf_site
 * is the same sequence, with the refill out of line in the tail:
 *
 *       x2 = site; if target != site.target: refill (in the tail)
 *       x3 = site.leaf; if none, the ordinary exit
 *       [cpu.eip] = target
 *   call_leaf:                          ; x3 = the leaf
 *       taken = x3(cpu): exit to the return address; declined: reload
 *   reload:
 *       target = [cpu.eip]              ; a call clobbered TARGET_REG
 *   ordinary:
 *       the ordinary exit
 */
static void emit_leaf_site(BlockCtx *c, X86pJitLeafSite *site, uint32_t return_eip) {
  X86pA64Emit *e = c->e;
  const int32_t eip_at = (int32_t)offsetof(X86pCpu, eip);
  X86pA64EmitSite reload;
  X86pA64EmitSite ordinary;

  x86p_a64_emit_mov_x_imm64(e, kA64X2, (uint64_t)(uintptr_t)site);
  x86p_a64_emit_load32(e, kA64X3, kA64X2, (int32_t)offsetof(X86pJitLeafSite, target));
  x86p_a64_emit_cmp_w_w(e, TARGET_REG, kA64X3);
  c->site_miss = x86p_a64_emit_bcc(e, kA64CondNe);
  x86p_a64_emit_load64(e, kA64X3, kA64X2, (int32_t)offsetof(X86pJitLeafSite, leaf));
  x86p_a64_emit_cmp_x_x(e, kA64X3, (X86pA64Reg)31); /* Rm = 31 is XZR here */
  ordinary = x86p_a64_emit_bcc(e, kA64CondEq);
  x86p_a64_emit_store32(e, CPU_REG, eip_at, TARGET_REG);

  c->site_call_leaf = x86p_a64_emit_label(e);
  x86p_a64_emit_mov_x_x(e, kA64X0, CPU_REG);
  x86p_a64_emit_window_store(e);
  x86p_a64_emit_blr(e, kA64X3);
  x86p_a64_emit_window_load(e);
  x86p_a64_emit_tst_w_w(e, kA64X0, kA64X0);
  reload = x86p_a64_emit_bcc(e, kA64CondEq); /* declined */
  emit_exit(c, return_eip);

  x86p_a64_emit_bind(e, reload);
  c->site_reload = x86p_a64_emit_label(e);
  x86p_a64_emit_load32(e, TARGET_REG, CPU_REG, eip_at);
  x86p_a64_emit_bind(e, ordinary);
  c->site_ordinary = x86p_a64_emit_label(e);
  emit_exit_from(c, TARGET_REG);
  c->site_refill = site;
}

/* The site's refill, entered on a miss with X2 still the site:
 *
 *       spent refills: ordinary
 *       [cpu.eip] = target; x3 = fill(site, target)
 *       a leaf: call_leaf; none: reload
 */
static void emit_site_refill(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  if (!c->site_refill) {
    return;
  }
  x86p_a64_emit_bind(e, c->site_miss);
  x86p_a64_emit_load32(e, kA64X3, kA64X2, (int32_t)offsetof(X86pJitLeafSite, refills));
  x86p_a64_emit_cmp_w_imm(e, kA64X3, X86P_JIT_LEAF_SITE_REFILLS);
  x86p_a64_emit_bind_to(e, x86p_a64_emit_bcc(e, kA64CondCs), c->site_ordinary);
  x86p_a64_emit_store32(e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), TARGET_REG);
  x86p_a64_emit_mov_x_x(e, kA64X0, kA64X2);
  x86p_a64_emit_mov_w_w(e, kA64X1, TARGET_REG);
  emit_call(e, (void *)&x86p_jit_leaf_site_fill);
  x86p_a64_emit_mov_x_x(e, kA64X3, kA64X0);
  x86p_a64_emit_cmp_x_x(e, kA64X3, (X86pA64Reg)31);
  x86p_a64_emit_bind_to(e, x86p_a64_emit_bcc(e, kA64CondNe), c->site_call_leaf);
  x86p_a64_emit_bind_to(e, x86p_a64_emit_b(e), c->site_reload);
}

void emit_tail_routines(BlockCtx *c) {
  emit_site_refill(c);
}

void emit_call_indirect_exit(BlockCtx *c, uint32_t return_eip) {
  X86pJitLeafSite *const site = c->leaf_sites ? x86p_jit_leaf_sites_claim(c->leaf_sites) : NULL;
  if (site) {
    c->leaf_site_count++;
    emit_leaf_site(c, site, return_eip);
    return;
  }
  emit_exit_from(c, TARGET_REG);
}

/* The two of the block's last branch, and its side exits. */
unsigned x86p_jit_chain_slots_per_block(void) {
  return 2u + MAX_SIDE_EXITS + 1u;
}

/* A transfer is a BR, in the frame the dispatcher's call opened. */
uint64_t x86p_jit_chain_transfer_limit(void) {
  return UINT64_MAX;
}

void emit_loop(BlockCtx *c, const X86pInsn *insn, uint32_t target, uint32_t next) {
  const int condition = insn->op == kX86pInsnLoope ? 1 : insn->op == kX86pInsnLoopne ? -1 : 0;
  x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X1, insn->address_width);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X2, (uint32_t)condition);
  emit_cpu_call(c->e, (void *)&x86p_cpu_loop);
  x86p_a64_emit_tst_w_w(c->e, kA64X0, kA64X0);
  emit_exits_on(c, kA64CondNe, target, next);
}
