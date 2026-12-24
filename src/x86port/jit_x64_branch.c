/* jit_x64_branch.c -- block entry and exits, and the control transfers that end
   a block. */
#include "block_cache.h"
#include "cond.h"
#include "jit_leaf_sites.h"
#include "jit_x64_abi.h"
#include "jit_x64_cond.h"
#include "jit_x64_gpr.h"
#include "jit_x64_internal.h"
#include "jit_x64_x87_inline.h"

#include <stddef.h>
#include <string.h>
void emit_epilogue(X86pEmit *e, uint32_t next_eip, X86pJitExit exit) {
  x86p_emit_store32_imm(e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), next_eip);
  x86p_emit_mov_r32_imm32(e, kX64Rax, (uint32_t)exit);
  x86p_jit_abi_emit_leave(e, X86P_JIT_HOST_ABI, CPU_REG);
  x86p_emit_ret(e);
}

/* The same exit, but with the guest EIP already computed into a register --
   which is what a conditional branch produces. */
void emit_epilogue_from(X86pEmit *e, X86pHostReg eip_reg, X86pJitExit exit) {
  x86p_emit_store32(e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), eip_reg);
  x86p_emit_mov_r32_imm32(e, kX64Rax, (uint32_t)exit);
  x86p_jit_abi_emit_leave(e, X86P_JIT_HOST_ABI, CPU_REG);
  x86p_emit_ret(e);
}

/* The run's stop address and its budget, which every transfer honours, for
   the guest EIP in EAX with RCX holding the run header: each failure is a jump
   to the caller's return, stored into `leave`. Then records the address as
   the run's last. */
static void emit_transfer_checks(X86pEmit *e, X86pEmitSite leave[2]) {
  x86p_emit_alu_r32_mem(e, kX64Cmp, kX64Rax, kX64Rcx, (int32_t)offsetof(X86pJitChainRun, stop));
  leave[0] = x86p_emit_jcc_rel32(e, kX86pCondZ);
  x86p_emit_dec_m64(e, kX64Rcx, (int32_t)offsetof(X86pJitChainRun, budget));
  leave[1] = x86p_emit_jcc_rel32(e, kX86pCondZ);
  x86p_emit_store32(e, kX64Rcx, (int32_t)offsetof(X86pJitChainRun, last), kX64Rax);
}

/*
 * The exit to one constant guest address through slot `slot`. Its slot is
 * linked to that address or not at all, and never to a run's stop
 * (jit_chain.h), so the budget is the one thing asked before the jump, which an
 * unlinked slot aims at `miss`: the transfer it counted is taken back, and
 * the exit returns naming its slot.
 */
static void emit_direct_exit(BlockCtx *c, int64_t slot, uint32_t next_eip) {
  X86pEmit *e = c->e;
  const int32_t budget = (int32_t)offsetof(X86pJitChainRun, budget);
  const int32_t last = (int32_t)offsetof(X86pJitChainRun, last);
  X86pEmitSite spent;

  x86p_emit_mov_r64_imm64(e, kX64Rcx, (uint64_t)x86p_jit_chain_base(c->chain));
  x86p_emit_dec_m64(e, kX64Rcx, budget);
  spent = x86p_emit_jcc_rel32(e, kX86pCondZ);
  x86p_emit_store32_imm(e, kX64Rcx, last, next_eip);
  x86p_emit_jmp_m64(e, kX64Rcx, x86p_jit_chain_slot_disp(c->chain, slot) + (int32_t)offsetof(X86pJitChainSlot, host));
  x86p_jit_chain_set_miss(c->chain, slot, x86p_emit_here(e));
  x86p_emit_inc_m64(e, kX64Rcx, budget);
  x86p_emit_store32_imm(e, kX64Rcx, last, c->eip);
  x86p_emit_bind(e, spent);
  x86p_emit_store32_imm(e, kX64Rcx, (int32_t)offsetof(X86pJitChainRun, pending), (uint32_t)slot + 1u);
  emit_epilogue(e, next_eip, kX86pJitExitBlockEnd);
}

/*
 * The exit to the guest EIP in EAX (zero-extended), through slot `slot` of the
 * block's chain, for an exit whose target varies: RCX holds the run header, which the slots follow.
 *
 *   linked, and not the run's stop, and budget left -> jmp [slot.host]
 *   another address, with a front array            -> the block's probe
 *   otherwise                                      -> return, naming the slot
 *
 * Only this exit probes: a direct exit's slot is linked once and then always
 * names its one target, and a probe per block was 30% more translated code on
 * the Dead Zone route.
 */
static void emit_chained_exit(BlockCtx *c, int64_t slot) {
  X86pEmit *e = c->e;
  const int32_t disp = x86p_jit_chain_slot_disp(c->chain, slot);
  const int32_t pending = (int32_t)offsetof(X86pJitChainRun, pending);
  X86pEmitSite miss;
  X86pEmitSite leave[2];

  x86p_emit_mov_r64_imm64(e, kX64Rcx, (uint64_t)x86p_jit_chain_base(c->chain));
  x86p_emit_alu_r64_mem(e, kX64Cmp, kX64Rax, kX64Rcx, disp + (int32_t)offsetof(X86pJitChainSlot, guest));
  miss = x86p_emit_jcc_rel32(e, kX86pCondNZ);
  emit_transfer_checks(e, leave);
  x86p_emit_jmp_m64(e, kX64Rcx, disp + (int32_t)offsetof(X86pJitChainSlot, host));
  if (x86p_jit_chain_front(c->chain)) {
    x86p_emit_bind(e, miss);
    x86p_emit_store32_imm(e, kX64Rcx, pending, (uint32_t)slot + 1u);
    if (c->nchain_probes >= sizeof c->chain_probes / sizeof c->chain_probes[0]) {
      e->overflow = 1; /* an unbound jump would go anywhere; refuse the block */
      return;
    }
    c->chain_probes[c->nchain_probes++] = x86p_emit_jmp_rel32(e);
  } else {
    x86p_emit_bind(e, miss);
  }
  x86p_emit_bind(e, leave[0]);
  x86p_emit_bind(e, leave[1]);
  x86p_emit_store32_imm(e, kX64Rcx, pending, (uint32_t)slot + 1u);
  emit_epilogue_from(e, kX64Rax, kX86pJitExitBlockEnd);
}

/*
 * The probe (jit_chain.h, THE PROBE), entered from an exit that missed its
 * slot with the target in EAX, the run header in RCX and the exit's slot
 * already named as pending. Clobbers RDX and RSI, which no exit carries.
 */
static void emit_chain_probe(BlockCtx *c) {
  X86pEmit *e = c->e;
  const size_t chain_entry = x86p_jit_chain_entry_offset();
  X86pEmitSite leave[4];
  size_t entry;
  unsigned i;
  if (!c->nchain_probes) {
    return;
  }
  if (chain_entry > 127u) {
    e->overflow = 1; /* the add below takes a sign-extended byte */
    return;
  }
  entry = x86p_emit_here(e);
  x86p_emit_mov_r32_r32(e, kX64Rdx, kX64Rax);
  x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rdx, JC_BLOCK_FRONT_SHIFT);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rdx, JC_BLOCK_FRONT_SLOTS - 1u);
  _Static_assert(sizeof(JcBlockFront) == 16u, "the probe scales the front index by a shift of 4");
  x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rdx, 4u);
  x86p_emit_mov_r64_imm64(e, kX64Rsi, (uint64_t)(uintptr_t)x86p_jit_chain_front(c->chain));
  x86p_emit_alu_r64_r64(e, kX64Add, kX64Rdx, kX64Rsi);
  x86p_emit_alu_r64_mem(e, kX64Cmp, kX64Rax, kX64Rdx, (int32_t)offsetof(JcBlockFront, guest));
  leave[0] = x86p_emit_jcc_rel32(e, kX86pCondNZ);
  x86p_emit_load64(e, kX64Rdx, kX64Rdx, (int32_t)offsetof(JcBlockFront, host));
  x86p_emit_alu_r64_imm8(e, kX64Cmp, kX64Rdx, 0); /* a mark: the address is refused */
  leave[1] = x86p_emit_jcc_rel32(e, kX86pCondZ);
  emit_transfer_checks(e, leave + 2);
  x86p_emit_store32_imm(e, kX64Rcx, (int32_t)offsetof(X86pJitChainRun, pending), 0u);
  x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rdx, (int8_t)chain_entry);
  x86p_emit_jmp_r64(e, kX64Rdx);
  for (i = 0; i < 4u; i++) {
    x86p_emit_bind(e, leave[i]);
  }
  emit_epilogue_from(e, kX64Rax, kX86pJitExitBlockEnd);
  for (i = 0; i < c->nchain_probes; i++) {
    x86p_emit_bind_to(e, c->chain_probes[i], entry);
  }
}

/*
 * The shared fault stub, AFTER the normal return so it is never fallen into.
 * Each run of sites with one guest EIP lands on a trampoline that loads that
 * EIP into FAULTPC_REG and joins the stub, so EIP lands ON the faulting
 * instruction and a caller can deliver the correct guest fault -- without an
 * EIP load on every access's path.
 */
void emit_fault_stubs(BlockCtx *c) {
  if (c->nfaults) {
    X86pEmitSite to_stub[MAX_INSNS * 2];
    unsigned njoin = 0;
    unsigned f = 0;
    while (f < c->nfaults) {
      const uint32_t fault_eip = c->fault_eips[f];
      const uint32_t x87 = c->fault_x87[f];
      for (; f < c->nfaults && c->fault_eips[f] == fault_eip && c->fault_x87[f] == x87; f++) {
        x86p_emit_bind(c->e, c->faults[f]);
      }
      x87_settle(c, x87);
      x86p_emit_mov_r32_imm32(c->e, FAULTPC_REG, fault_eip);
      if (f < c->nfaults) {
        to_stub[njoin++] = x86p_emit_jmp_rel32(c->e);
      }
    }
    for (f = 0; f < njoin; f++) {
      x86p_emit_bind(c->e, to_stub[f]);
    }
    x86p_emit_store32(c->e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), FAULTPC_REG);
    x86p_emit_mov_r32_imm32(c->e, kX64Rax, (uint32_t)kX86pJitExitMemoryFault);
    x86p_jit_abi_emit_leave(c->e, X86P_JIT_HOST_ABI, CPU_REG);
    x86p_emit_ret(c->e);
  }

  if (c->ndivide_faults) {
    unsigned f;
    for (f = 0; f < c->ndivide_faults; f++) {
      x86p_emit_bind(c->e, c->divide_faults[f]);
    }
    x86p_emit_store32(c->e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), FAULTPC_REG);
    x86p_emit_mov_r32_imm32(c->e, kX64Rax, (uint32_t)kX86pJitExitDivideError);
    x86p_jit_abi_emit_leave(c->e, X86P_JIT_HOST_ABI, CPU_REG);
    x86p_emit_ret(c->e);
  }
}

void emit_tail_routines(BlockCtx *c) {
  emit_chain_probe(c);
  x87_cache_emit_routines(c);
}

/* A slot for one exit of the block, or -1 for an exit that only returns. */
static int64_t claim_exit(BlockCtx *c) {
  const int64_t slot = c->chain ? x86p_jit_chain_claim(c->chain) : -1;
  c->chain_exits += slot >= 0;
  c->chain_exits_unslotted += c->chain != NULL && slot < 0;
  return slot;
}

void emit_exit_from(BlockCtx *c, X86pHostReg eip_reg) {
  const int64_t slot = claim_exit(c);
  if (slot < 0) {
    emit_epilogue_from(c->e, eip_reg, kX86pJitExitBlockEnd);
    return;
  }
  if (eip_reg != kX64Rax) {
    x86p_emit_mov_r32_r32(c->e, kX64Rax, eip_reg);
  }
  emit_chained_exit(c, slot);
}

void emit_exit(BlockCtx *c, uint32_t next_eip) {
  const int64_t slot = claim_exit(c);
  if (slot < 0) {
    emit_epilogue(c->e, next_eip, kX86pJitExitBlockEnd);
    return;
  }
  emit_direct_exit(c, slot, next_eip);
}

void emit_block_end(BlockCtx *c, uint32_t next_eip, X86pJitExit exit) {
  if (exit == kX86pJitExitBlockEnd) {
    emit_exit(c, next_eip);
  } else {
    emit_epilogue(c->e, next_eip, exit);
  }
}

size_t side_exit_bytes(void) {
  return 96u + gpr_write_back_bytes();
}

size_t side_tail_bytes(const BlockCtx *c) {
  return c->nside_exits * side_exit_bytes();
}

int is_side_exit(const BlockCtx *c, const X86pInsn *insn, size_t room) {
  return c->chain && insn->op == (uint8_t)kX86pInsnJcc && (int32_t)insn->operand[0].imm >= 0 &&
         c->nside_exits < MAX_SIDE_EXITS && room >= side_exit_bytes() + X87_FLUSH_BYTES;
}

int is_followed_jump(const BlockCtx *c, const X86pInsn *insn) {
  return c->chain && insn->op == (uint8_t)kX86pInsnJmp && insn->operand[0].kind == kX86pOperandImm &&
         insn->operand[0].imm < FOLLOWED_JUMP_BYTES;
}

int is_loop_back(const BlockCtx *c, const X86pInsn *insn, uint32_t pc, int last_kind, int last_w, size_t room) {
  if (!c->lazy || !c->chain || pc + insn->length + insn->operand[0].imm != c->eip || x87_track_word(c)) {
    return 0;
  }
  return insn->op == (uint8_t)kX86pInsnJmp || (insn->op == (uint8_t)kX86pInsnJcc && room >= side_exit_bytes() &&
                                               x86p_x64_cond_is_proven(c, insn->cond, last_kind, last_w));
}

void emit_side_exits(BlockCtx *c) {
  for (unsigned i = 0; i < c->nside_exits; i++) {
    const SideExit *side = &c->side_exits[i];
    const size_t start = c->e->len;
    x86p_emit_bind(c->e, side->at);
    /* The register cache as the branch left it; clean registers are of no use here. */
    memcpy(c->gpr_slot, side->gpr_slot, sizeof c->gpr_slot);
    memcpy(c->xmm_slot, side->xmm_slot, sizeof c->xmm_slot);
    c->gpr_live = c->gpr_dirty = side->gpr_dirty;
    c->xmm_live = c->xmm_dirty = side->xmm_dirty;
    c->gpr_epoch = block_flow_epoch(c->e);
    gpr_write_back(c);
    emit_exit(c, side->target);
    if (c->e->len - start > side_exit_bytes()) {
      c->e->overflow = 1; /* past what the translator reserved: refuse the block */
    }
  }
}

void emit_loop_head(BlockCtx *c, const LoopPlan *plan) {
  c->loop = plan;
  gpr_enter_loop(c, plan);
  c->loop_head = x86p_emit_here(c->e);
}

/*
 * Back to the head, or out at the run's stop address or with its budget
 * spent. The run's `last` is this block already: whatever entered it said so.
 */
void emit_loop_back(BlockCtx *c) {
  X86pEmit *e = c->e;
  X86pEmitSite stopped;
  gpr_close_loop(c, c->loop);
  x86p_emit_mov_r64_imm64(e, kX64Rcx, (uint64_t)x86p_jit_chain_base(c->chain));
  x86p_emit_cmp_m32_imm32(e, kX64Rcx, (int32_t)offsetof(X86pJitChainRun, stop), c->eip);
  stopped = x86p_emit_jcc_rel32(e, kX86pCondZ);
  x86p_emit_dec_m64(e, kX64Rcx, (int32_t)offsetof(X86pJitChainRun, budget));
  x86p_emit_bind_to(e, x86p_emit_jcc_rel32(e, kX86pCondNZ), c->loop_head);
  x86p_emit_bind(e, stopped);
  c->gpr_epoch = block_flow_epoch(e); /* that join only comes from above */
  gpr_write_back(c);
  emit_epilogue(e, c->eip, kX86pJitExitBlockEnd);
}

/* The two of the block's last branch, and its side exits. */
unsigned x86p_jit_chain_slots_per_block(void) {
  return 2u + MAX_SIDE_EXITS;
}

/* A transfer is a jump, in the frame the dispatcher's call made. */
uint64_t x86p_jit_chain_transfer_limit(void) {
  return UINT64_MAX;
}

/* x64 blocks stand alone: their way in and out is a few short pushes. */
size_t x86p_jit_emit_shared(const X86pMem *mem, X86pJitChain *chain, void *code, size_t cap, X86pJitShared *out) {
  (void)mem;
  (void)chain;
  (void)code;
  (void)cap;
  (void)out;
  return 0u;
}

size_t x86p_jit_chain_entry_offset(void) {
  uint8_t prologue[32];
  X86pEmit e;
  x86p_emit_init(&e, prologue, sizeof prologue);
  x86p_jit_abi_emit_enter(&e, X86P_JIT_HOST_ABI, CPU_REG);
  return e.len;
}

/* EAX nonzero: to `taken`; zero: to `not_taken`. Two exits rather than one
   exit to a selected address, so each keeps its own slot. */
void emit_two_way_exit(BlockCtx *c, uint32_t taken, uint32_t not_taken) {
  x86p_emit_test_r32_r32(c->e, kX64Rax, kX64Rax);
  emit_exits_on(c, (uint8_t)kX86pCondNZ, taken, not_taken);
}

void emit_leaf_call(BlockCtx *c, X86pJitLeafFn leaf, uint32_t return_eip, uint32_t target) {
  /* The leaf is entered as the callee would be, EIP included. Guest state is
     in memory here: the register cache writes through, and the x87 mirror
     was flushed before the CALL because the CALL ends the block. */
  x86p_emit_store32_imm(c->e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), target);
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)leaf);
  x86p_emit_call_r64(c->e, kX64Rax);
  c->leaf_calls++;
  emit_two_way_exit(c, return_eip, target);
}

void emit_exits_on(BlockCtx *c, uint8_t host_cond, uint32_t taken, uint32_t not_taken) {
  const X86pEmitSite branch = x86p_emit_jcc_rel32(c->e, host_cond);
  emit_exit(c, not_taken);
  x86p_emit_bind(c->e, branch);
  emit_exit(c, taken);
}

void emit_loop(BlockCtx *c, const X86pInsn *insn, uint32_t target, uint32_t next) {
  const int condition = insn->op == kX86pInsnLoope ? 1 : insn->op == kX86pInsnLoopne ? -1 : 0;
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG1, insn->address_width);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG2, (uint32_t)condition);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)&x86p_cpu_loop);
  x86p_emit_call_r64(c->e, kX64Rax);
  emit_two_way_exit(c, target, next);
}

uint32_t x86p_jit_host_state(void) {
  return x87_inline_host_control();
}

uint32_t x86p_jit_host_state_set(uint32_t state) {
  return x87_inline_set_host_control(state);
}

X86pJitExit x86p_jit_enter(const X86pJitBlock *b, X86pCpu *cpu) {
  uint32_t (*fn)(X86pCpu *);
  if (!b || !b->entry || !cpu || b->host_state != x86p_jit_host_state()) {
    return kX86pJitExitUnsupported;
  }
  /* The cast goes through a function-pointer-sized integer because ISO C does
     not define object-to-function pointer conversion; every host this targets
     does, and saying so here keeps the compiler from warning at each call. */
  *(void **)&fn = b->entry;
  return (X86pJitExit)fn(cpu);
}

/*
 * CALL and RET: control transfers the block can COMPLETE rather than refuse.
 *
 * Both end the block -- the target is another block -- but ending it with
 * kX86pJitExitBlockEnd and the right EIP is a different thing from ending it
 * with kX86pJitExitUnsupported. The second refuses the run; the first leaves
 * the dispatcher a plain address to look up. On
 * this corpus that is the difference between 17,640 blocks that must fall back
 * and 17,640 that do not.
 *
 * Indirect forms stay out: a CALL through a register or memory has no target
 * until the block runs, so it belongs to the block cache, not to a constant
 * folded in here.
 */
void emit_call_rel(BlockCtx *c, uint32_t return_eip, uint32_t target, uint32_t insn_eip) {
  const X86pJitLeafFn leaf = c->leaf ? c->leaf(target, c->leaf_user) : NULL;
  x86p_emit_mov_r32_imm32(c->e, kX64Rsi, return_eip);
  emit_push_rsi(c, insn_eip);
  if (leaf) {
    emit_leaf_call(c, leaf, return_eip, target);
    return;
  }
  emit_exit(c, target);
}

/*
 * The indirect forms. TARGET_REG is read before anything else touches memory,
 * because CALL [ESP+4] must take its target from the stack as it stands and not
 * from the stack after the return address has been pushed onto it.
 */
#define TARGET_REG kX64Rdx

static void emit_read_branch_target(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip) {
  if (o->kind == kX86pOperandMem) {
    x86p_emit_load32_m(c->e, TARGET_REG, emit_mem_operand_w(c, o, insn_eip, 4));
    return;
  }
  gpr_load(c, TARGET_REG, o->reg, 4);
}

void emit_jmp_indirect(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  emit_read_branch_target(c, &insn->operand[0], insn_eip);
  emit_exit_from(c, TARGET_REG);
}

/*
 * A CALL through a register or memory with a leaf site (jit_leaf_sites.h), its
 * return address pushed and its target in TARGET_REG:
 *
 *       cmp  target, [site.target]      ; the site's target: its leaf, if any
 *       jne  miss
 *       leaf = [site.leaf]; if none, the ordinary exit
 *   call_leaf:
 *       [cpu.eip] = target; call leaf(cpu)
 *       taken: exit to the return address; declined: the ordinary exit
 *   miss:
 *       spent refills: the ordinary exit
 *       [cpu.eip] = target; leaf = fill(site, target)
 *       a leaf: back to call_leaf; none: the ordinary exit
 *
 * The target survives the calls in [cpu.eip], the store the leaf needs anyway.
 */
static void emit_leaf_site(BlockCtx *c, X86pJitLeafSite *site, uint32_t return_eip) {
  X86pEmit *e = c->e;
  const int32_t eip_at = (int32_t)offsetof(X86pCpu, eip);
  X86pEmitSite reload[1];
  X86pEmitSite ordinary[2];

  x86p_emit_mov_r64_imm64(e, kX64Rax, (uint64_t)(uintptr_t)site);
  x86p_emit_alu_r32_mem(e, kX64Cmp, TARGET_REG, kX64Rax, (int32_t)offsetof(X86pJitLeafSite, target));
  const X86pEmitSite miss = x86p_emit_jcc_rel32(e, kX86pCondNZ);
  x86p_emit_load64(e, kX64Rax, kX64Rax, (int32_t)offsetof(X86pJitLeafSite, leaf));
  x86p_emit_alu_r64_imm8(e, kX64Cmp, kX64Rax, 0);
  ordinary[0] = x86p_emit_jcc_rel32(e, kX86pCondZ);
  x86p_emit_store32(e, CPU_REG, eip_at, TARGET_REG);

  const size_t call_leaf = e->len;
  x86p_emit_mov_r64_r64(e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_call_r64(e, kX64Rax);
  x86p_emit_test_r32_r32(e, kX64Rax, kX64Rax);
  reload[0] = x86p_emit_jcc_rel32(e, kX86pCondZ); /* declined */
  emit_exit(c, return_eip);

  x86p_emit_bind(e, miss); /* RAX still holds the site */
  x86p_emit_load32(e, kX64Rcx, kX64Rax, (int32_t)offsetof(X86pJitLeafSite, refills));
  x86p_emit_alu_r32_imm32(e, kX64Cmp, kX64Rcx, X86P_JIT_LEAF_SITE_REFILLS);
  ordinary[1] = x86p_emit_jcc_rel32(e, kX86pCondNB);
  x86p_emit_store32(e, CPU_REG, eip_at, TARGET_REG);
  /* fill(site, target): ARG1 is TARGET_REG itself on Windows, and neither
     argument register is the other's source on either ABI. */
  x86p_emit_mov_r32_r32(e, X86P_JIT_HOST_ARG1, TARGET_REG);
  x86p_emit_mov_r64_r64(e, X86P_JIT_HOST_ARG0, kX64Rax);
  x86p_emit_mov_r64_imm64(e, kX64Rax, (uint64_t)(uintptr_t)&x86p_jit_leaf_site_fill);
  x86p_emit_call_r64(e, kX64Rax);
  x86p_emit_alu_r64_imm8(e, kX64Cmp, kX64Rax, 0);
  x86p_emit_bind_to(e, x86p_emit_jcc_rel32(e, kX86pCondNZ), call_leaf);

  /* No leaf, or a declined one: the target, kept in [cpu.eip] across the
     call, leaves as an ordinary CALL's would. */
  x86p_emit_bind(e, reload[0]);
  x86p_emit_load32(e, TARGET_REG, CPU_REG, eip_at);
  for (unsigned i = 0; i < 2u; i++) {
    x86p_emit_bind(e, ordinary[i]);
  }
  emit_exit_from(c, TARGET_REG);
}

void emit_call_indirect(BlockCtx *c, const X86pInsn *insn, uint32_t return_eip, uint32_t insn_eip) {
  emit_read_branch_target(c, &insn->operand[0], insn_eip);
  x86p_emit_mov_r32_imm32(c->e, kX64Rsi, return_eip);
  emit_push_rsi(c, insn_eip);
  X86pJitLeafSite *const site = c->leaf_sites ? x86p_jit_leaf_sites_claim(c->leaf_sites) : NULL;
  if (site) {
    c->leaf_site_count++;
    emit_leaf_site(c, site, return_eip);
    return;
  }
  emit_exit_from(c, TARGET_REG);
}

/* `release` is RET imm16's argument count, applied AFTER the pop because the
   immediate counts bytes ABOVE the return address. */
void emit_ret(BlockCtx *c, uint32_t release, uint32_t insn_eip) {
  gpr_load(c, EA_REG, kX86pEsp, 4);
  emit_bounds_check(c, 4, insn_eip);
  x86p_emit_load32_m(c->e, kX64Rsi, emit_host_operand(c));

  x86p_emit_mov_r32_r32(c->e, kX64Rdx, EA_REG);
  x86p_emit_alu_r32_imm32(c->e, kX64Add, kX64Rdx, 4u + release);
  gpr_store(c, kX86pEsp, kX64Rdx, 4);

  emit_exit_from(c, kX64Rsi);
}
