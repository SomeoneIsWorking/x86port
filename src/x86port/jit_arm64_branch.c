/* jit_arm64_branch.c -- block entry and exits, and the control transfers that
   end a block. The AArch64 counterpart of jit_x64_branch.c: the same chained
   exits (jit_chain.h), with X0 carrying the guest EIP, X1 the run header, W4
   the exit's pending slot and X2/X3 as scratch -- none of which an exit
   carries a value in. A transfer leaves the guest's registers where the block
   entered next expects them; a return stores them (guest_reg). */
#include "block_cache.h"
#include "emit_arm64_vector.h"
#include "jit_arm64_internal.h"
#include "jit_leaf_sites.h"

#include <stddef.h>

static void open_window(X86pA64Emit *e, int through) {
  int i;
  e->window.on = 1;
  e->window.through = through;
  e->window.base = CPU_REG;
  e->window.disp = reg_off(0);
  for (i = 0; i < 8; i++) {
    e->window.host[i] = guest_reg(i);
  }
}

static void open_vectors(X86pA64Emit *e, int through) {
  e->vectors.on = 1;
  e->vectors.through = through;
  e->vectors.base = CPU_REG;
  e->vectors.disp = (int32_t)offsetof(X86pCpu, xmm);
}

/* Fixed length whatever `mem_base` is: x86p_jit_chain_entry_offset measures
   it once for every block. */
void emit_prologue(X86pA64Emit *e, uint64_t mem_base, int through) {
  unsigned d;
  int i;
  x86p_a64_emit_push_pair(e, CPU_REG, kA64Lr);
  x86p_a64_emit_push_pair(e, MEM_BASE_REG, kA64Fp);
  for (i = 0; i < 8; i += 2) {
    x86p_a64_emit_push_pair(e, guest_reg(i), guest_reg(i + 1));
  }
  for (d = 8; d < 16; d += 2) {
    x86p_a64_emit_push_pair_d(e, d, d + 1);
  }
  x86p_a64_emit_mov_x_x(e, CPU_REG, kA64X0);
  x86p_a64_emit_mov_x_imm64_fixed(e, MEM_BASE_REG, mem_base);
  open_window(e, through);
  x86p_a64_emit_window_load(e);
  open_vectors(e, through);
}

void emit_frame_return(BlockCtx *c) {
  if (c->nreturns >= sizeof c->returns / sizeof c->returns[0]) {
    c->e->overflow = 1;
    return;
  }
  c->returns[c->nreturns++] = x86p_a64_emit_b(c->e);
}

void emit_return_tail(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  unsigned d;
  unsigned i;
  if (!c->nreturns) {
    return;
  }
  for (i = 0; i < c->nreturns; i++) {
    x86p_a64_emit_bind(e, c->returns[i]);
  }
  x86p_a64_emit_x86_math_off(e);
  x86p_a64_emit_window_store(e);
  for (d = 16; d > 8; d -= 2) {
    x86p_a64_emit_pop_pair_d(e, d - 2, d - 1);
  }
  for (i = 8; i > 0; i -= 2) {
    x86p_a64_emit_pop_pair(e, guest_reg((int)i - 2), guest_reg((int)i - 1));
  }
  x86p_a64_emit_pop_pair(e, MEM_BASE_REG, kA64Fp);
  x86p_a64_emit_pop_pair(e, CPU_REG, kA64Lr);
  x86p_a64_emit_ret(e);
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

/* Record a branch to the block's shared return (emit_chain_leave). An
   unbound branch would go anywhere, so a full list refuses the block. */
static void leave_on(BlockCtx *c, X86pA64EmitSite site) {
  if (c->nchain_leaves >= sizeof c->chain_leaves / sizeof c->chain_leaves[0]) {
    c->e->overflow = 1;
    return;
  }
  c->chain_leaves[c->nchain_leaves++] = site;
}

/* The run's stop address and its budget, which every transfer honours, for
   the guest EIP in W0 with X1 holding the run header, clobbering only X2:
   each failure is a branch to the block's shared return. Then records the
   address as the run's last. The decremented budget is stored before the
   branch reads the flags, as x64's `dec [budget]; jz` does. */
static void emit_transfer_checks(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  x86p_a64_emit_load32(e, kA64X2, kA64X1, (int32_t)offsetof(X86pJitChainRun, stop));
  x86p_a64_emit_cmp_w_w(e, kA64X0, kA64X2);
  leave_on(c, x86p_a64_emit_bcc(e, kA64CondEq));
  x86p_a64_emit_load64(e, kA64X2, kA64X1, (int32_t)offsetof(X86pJitChainRun, budget));
  x86p_a64_emit_subs_x_imm(e, kA64X2, 1u);
  x86p_a64_emit_store64(e, kA64X1, (int32_t)offsetof(X86pJitChainRun, budget), kA64X2);
  leave_on(c, x86p_a64_emit_bcc(e, kA64CondEq));
  x86p_a64_emit_store32(e, kA64X1, (int32_t)offsetof(X86pJitChainRun, last), kA64X0);
}

/*
 * The exit to the guest EIP in W0, for an exit whose target varies, through
 * slot `slot` of the block's chain.
 *
 *   linked, and not the run's stop, and budget left -> br slot.host
 *   another address, with a front array            -> the block's probe
 *   otherwise                                      -> return, naming the slot
 *
 * The slot's address is a constant of its own (X3) rather than a displacement
 * from the run header, which a table of many blocks puts beyond a load's
 * scaled 12-bit reach. Every producer of W0 writes a W register, so X0 is the
 * zero-extended EIP the 64-bit slot compare needs.
 */
static void emit_chained_exit(BlockCtx *c, int64_t slot) {
  X86pA64Emit *e = c->e;
  const uintptr_t run = x86p_jit_chain_base(c->chain);
  X86pA64EmitSite miss;

  x86p_a64_emit_mov_x_imm64(e, kA64X1, (uint64_t)run);
  x86p_a64_emit_lea64(e, kA64X3, kA64X1, x86p_jit_chain_slot_disp(c->chain, slot));
  x86p_a64_emit_mov_w_imm32(e, kA64X4, (uint32_t)slot + 1u);
  x86p_a64_emit_load64(e, kA64X2, kA64X3, (int32_t)offsetof(X86pJitChainSlot, guest));
  x86p_a64_emit_cmp_x_x(e, kA64X0, kA64X2);
  miss = x86p_a64_emit_bcc(e, kA64CondNe);
  emit_transfer_checks(c);
  x86p_a64_emit_load64(e, kA64X2, kA64X3, (int32_t)offsetof(X86pJitChainSlot, host));
  x86p_a64_emit_br(e, kA64X2);
  if (!x86p_jit_chain_front(c->chain)) {
    leave_on(c, miss);
    return;
  }
  if (c->nchain_probes >= sizeof c->chain_probes / sizeof c->chain_probes[0]) {
    e->overflow = 1; /* an unbound branch would go anywhere; refuse the block */
    return;
  }
  c->chain_probes[c->nchain_probes++] = miss;
}

/*
 * The probe (jit_chain.h, THE PROBE), entered from an exit that missed its
 * slot with the target in W0, the run header in X1 and the exit's slot in W4.
 * Every exit that jumps here is bound first, to its entry.
 */
static void emit_chain_probe(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  unsigned i;
  if (!c->nchain_probes) {
    return;
  }
  for (i = 0; i < c->nchain_probes; i++) {
    x86p_a64_emit_bind(e, c->chain_probes[i]);
  }
  x86p_a64_emit_mov_w_w(e, kA64X2, kA64X0);
  x86p_a64_emit_lsr_w_imm(e, kA64X2, JC_BLOCK_FRONT_SHIFT);
  x86p_a64_emit_alu_w_imm(e, kA64And, kA64X2, JC_BLOCK_FRONT_SLOTS - 1u);
  _Static_assert(sizeof(JcBlockFront) == 16u, "the probe scales the front index by a shift of 4");
  x86p_a64_emit_shl_w_imm(e, kA64X2, 4u);
  x86p_a64_emit_mov_x_imm64(e, kA64X3, (uint64_t)(uintptr_t)x86p_jit_chain_front(c->chain));
  x86p_a64_emit_alu_x_x(e, kA64Add, kA64X2, kA64X3);
  x86p_a64_emit_load64(e, kA64X3, kA64X2, (int32_t)offsetof(JcBlockFront, guest));
  x86p_a64_emit_cmp_x_x(e, kA64X0, kA64X3);
  leave_on(c, x86p_a64_emit_bcc(e, kA64CondNe));
  /* The host goes to X3, which the transfer checks leave alone; they use X2.
     A NULL host marks an address the cache refuses. Rm = 31 is XZR in the
     shifted-register compare. */
  x86p_a64_emit_load64(e, kA64X3, kA64X2, (int32_t)offsetof(JcBlockFront, host));
  x86p_a64_emit_cmp_x_x(e, kA64X3, (X86pA64Reg)31);
  leave_on(c, x86p_a64_emit_bcc(e, kA64CondEq));
  emit_transfer_checks(c);
  x86p_a64_emit_store32(e, kA64X1, (int32_t)offsetof(X86pJitChainRun, pending), (X86pA64Reg)31); /* Rt = 31 is WZR */
  x86p_a64_emit_alu_x_imm(e, kA64Add, kA64X3, (uint32_t)x86p_jit_chain_entry_offset());
  x86p_a64_emit_br(e, kA64X3);
}

/* The one return every chained exit's failure shares: the slot in W4 named
   as pending, the guest EIP in W0 stored, and back to the dispatcher. */
static void emit_chain_leave(BlockCtx *c) {
  unsigned i;
  if (!c->nchain_leaves) {
    return;
  }
  for (i = 0; i < c->nchain_leaves; i++) {
    x86p_a64_emit_bind(c->e, c->chain_leaves[i]);
  }
  x86p_a64_emit_store32(c->e, kA64X1, (int32_t)offsetof(X86pJitChainRun, pending), kA64X4);
  emit_epilogue_from(c, kA64X0, kX86pJitExitBlockEnd);
}

/*
 * The exit to one constant guest address through slot `slot`, linked to that
 * address or not at all and never to a run's stop (jit_chain.h): the budget is
 * the one thing asked before the jump, which an unlinked slot aims at `miss`.
 * There the transfer it counted is taken back, and the exit returns naming its
 * slot.
 */
static void emit_direct_exit(BlockCtx *c, int64_t slot, uint32_t next_eip) {
  X86pA64Emit *e = c->e;
  const int32_t budget = (int32_t)offsetof(X86pJitChainRun, budget);
  const int32_t last = (int32_t)offsetof(X86pJitChainRun, last);
  X86pA64EmitSite spent;

  x86p_a64_emit_mov_x_imm64(e, kA64X1, (uint64_t)x86p_jit_chain_base(c->chain));
  x86p_a64_emit_load64(e, kA64X2, kA64X1, budget);
  x86p_a64_emit_mov_w_imm32(e, kA64X0, next_eip);
  x86p_a64_emit_subs_x_imm(e, kA64X2, 1u);
  x86p_a64_emit_store64(e, kA64X1, budget, kA64X2);
  spent = x86p_a64_emit_bcc(e, kA64CondEq);
  x86p_a64_emit_store32(e, kA64X1, last, kA64X0);
  x86p_a64_emit_load64(
      e, kA64X2, kA64X1, x86p_jit_chain_slot_disp(c->chain, slot) + (int32_t)offsetof(X86pJitChainSlot, host));
  x86p_a64_emit_br(e, kA64X2);

  x86p_jit_chain_set_miss(c->chain, slot, x86p_a64_emit_label(e));
  x86p_a64_emit_load64(e, kA64X2, kA64X1, budget);
  x86p_a64_emit_alu_x_imm(e, kA64Add, kA64X2, 1u);
  x86p_a64_emit_store64(e, kA64X1, budget, kA64X2);
  x86p_a64_emit_store32_imm(e, kA64X1, last, c->eip);
  x86p_a64_emit_bind(e, spent);
  x86p_a64_emit_mov_w_imm32(e, kA64X4, (uint32_t)slot + 1u);
  leave_on(c, x86p_a64_emit_b(e));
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
  x86p_a64_emit_mov_x_imm64(e, kA64X1, (uint64_t)x86p_jit_chain_base(c->chain));
  x86p_a64_emit_mov_w_imm32(e, kA64X0, c->eip);
  x86p_a64_emit_load32(e, kA64X2, kA64X1, (int32_t)offsetof(X86pJitChainRun, stop));
  x86p_a64_emit_cmp_w_w(e, kA64X0, kA64X2);
  stopped = x86p_a64_emit_bcc(e, kA64CondEq);
  x86p_a64_emit_load64(e, kA64X2, kA64X1, budget);
  x86p_a64_emit_subs_x_imm(e, kA64X2, 1u);
  x86p_a64_emit_store64(e, kA64X1, budget, kA64X2);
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
  emit_chain_probe(c);
  emit_chain_leave(c);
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

size_t x86p_jit_chain_entry_offset(void) {
  uint8_t prologue[X86P_JIT_PROLOGUE_BYTES];
  X86pA64Emit e;
  x86p_a64_emit_init(&e, prologue, sizeof prologue);
  emit_prologue(&e, 0u, 0);
  return e.len;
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
