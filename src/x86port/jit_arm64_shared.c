/* jit_arm64_shared.c -- the parts every block has in common, emitted once.
   The way in from the dispatcher, the probe, the ways an exit gives up and the
   return are the same instructions in every block of one mapping and chain.
   Copies of them were a third of a block, between code that runs, on hosts
   whose instruction fetch is what the guest waits for. The storage keeps one
   set beside the blocks that branch to it (X86pJitShared); a block translated
   without one carries its own behind its tail. */
#include "block_cache.h"
#include "emit_arm64_vector.h"
#include "jit_arm64_internal.h"
#include "jit_call_forms.h"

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

/* What a transfer steps on its way in, and the dispatcher does not. */
#define STEP_BYTES 16u

/*
 *   head:  x1 = body; to the shared way in   ; the dispatcher's entry
 *   chain: budget - 1; none left: refuse     ; a transfer's (jit_chain.h)
 *   body:
 *
 * The budget is stepped here, once, rather than at each of the block's exits.
 */
void emit_block_head(BlockCtx *c, int through) {
  X86pA64Emit *e = c->e;
  const int32_t budget = (int32_t)offsetof(X86pJitChainRun, budget);
  x86p_a64_emit_adr(e, kA64X1, (int32_t)(x86p_jit_chain_entry_offset() + (c->chain ? STEP_BYTES : 0u)));
  c->enter = x86p_a64_emit_b(e);
  if (c->chain) {
    x86p_a64_emit_load64(e, kA64X2, RUN_REG, budget);
    x86p_a64_emit_subs_x_imm(e, kA64X2, 1u);
    x86p_a64_emit_store64(e, RUN_REG, budget, kA64X2);
    c->spent = x86p_a64_emit_bcc(e, kA64CondEq);
  }
  open_window(e, through);
  e->vectors.on = 1;
  e->vectors.through = through;
  e->vectors.base = CPU_REG;
  e->vectors.disp = (int32_t)offsetof(X86pCpu, xmm);
}

size_t x86p_jit_chain_entry_offset(void) {
  return 8u;
}

static void emit_enter(X86pA64Emit *e, uint64_t mem_base, uint64_t run) {
  unsigned d;
  int i;
  x86p_a64_emit_push_pair(e, CPU_REG, kA64Lr);
  x86p_a64_emit_push_pair(e, MEM_BASE_REG, RUN_REG);
  for (i = 0; i < 8; i += 2) {
    x86p_a64_emit_push_pair(e, guest_reg(i), guest_reg(i + 1));
  }
  for (d = 8; d < 16; d += 2) {
    x86p_a64_emit_push_pair_d(e, d, d + 1);
  }
  x86p_a64_emit_mov_x_x(e, CPU_REG, kA64X0);
  x86p_a64_emit_mov_x_imm64(e, MEM_BASE_REG, mem_base);
  x86p_a64_emit_mov_x_imm64(e, RUN_REG, run);
  x86p_a64_emit_window_load(e);
  x86p_a64_emit_br(e, kA64X1);
}

static void emit_return(X86pA64Emit *e) {
  unsigned d;
  int i;
  x86p_a64_emit_window_store(e);
  for (d = 16; d > 8; d -= 2) {
    x86p_a64_emit_pop_pair_d(e, d - 2, d - 1);
  }
  for (i = 8; i > 0; i -= 2) {
    x86p_a64_emit_pop_pair(e, guest_reg(i - 2), guest_reg(i - 1));
  }
  x86p_a64_emit_pop_pair(e, MEM_BASE_REG, RUN_REG);
  x86p_a64_emit_pop_pair(e, CPU_REG, kA64Lr);
  x86p_a64_emit_ret(e);
}

/*
 * The probe (jit_chain.h, THE PROBE), entered from an exit that missed its
 * slot with the target in W0 and the exit's slot in W4, which `failed`, to the
 * leave, keep. A run's stop address may be in the front array,
 * unlike in a slot.
 */
static void emit_probe(X86pA64Emit *e, const struct JcBlockFront *front, X86pA64EmitSite failed[3]) {
  x86p_a64_emit_mov_w_w(e, kA64X2, kA64X0);
  x86p_a64_emit_lsr_w_imm(e, kA64X2, JC_BLOCK_FRONT_SHIFT);
  x86p_a64_emit_alu_w_imm(e, kA64And, kA64X2, JC_BLOCK_FRONT_SLOTS - 1u);
  _Static_assert(sizeof(JcBlockFront) == 16u, "the probe scales the front index by a shift of 4");
  x86p_a64_emit_shl_w_imm(e, kA64X2, 4u);
  x86p_a64_emit_mov_x_imm64(e, kA64X5, (uint64_t)(uintptr_t)front);
  x86p_a64_emit_alu_x_x(e, kA64Add, kA64X2, kA64X5);
  x86p_a64_emit_load64(e, kA64X5, kA64X2, (int32_t)offsetof(JcBlockFront, guest));
  x86p_a64_emit_cmp_x_x(e, kA64X0, kA64X5);
  failed[0] = x86p_a64_emit_bcc(e, kA64CondNe);
  /* A NULL host marks an address the cache refuses. Rm = 31 is XZR in the
     shifted-register compare. */
  x86p_a64_emit_load64(e, kA64X5, kA64X2, (int32_t)offsetof(JcBlockFront, host));
  x86p_a64_emit_cmp_x_x(e, kA64X5, (X86pA64Reg)31);
  failed[1] = x86p_a64_emit_bcc(e, kA64CondEq);
  x86p_a64_emit_load32(e, kA64X2, RUN_REG, (int32_t)offsetof(X86pJitChainRun, stop));
  x86p_a64_emit_cmp_w_w(e, kA64X0, kA64X2);
  failed[2] = x86p_a64_emit_bcc(e, kA64CondEq);
  x86p_a64_emit_alu_x_imm(e, kA64Add, kA64X5, (uint32_t)x86p_jit_chain_entry_offset());
  x86p_a64_emit_br(e, kA64X5);
}

/* X3 = the slot numbered W4, whose upper half every MOV to W4 cleared. */
static void emit_slot_address(X86pA64Emit *e, const X86pJitChain *chain) {
  _Static_assert(sizeof(X86pJitChainSlot) == 32u, "a slot's index is scaled by a shift of 5");
  x86p_a64_emit_lea64(e, kA64X3, RUN_REG, x86p_jit_chain_slot_disp(chain, 0));
  x86p_a64_emit_alu_x_x_lsl(e, kA64Add, kA64X3, kA64X3, kA64X4, 5);
}

/* `e` stands where the set goes; its window names the guest's registers. */
static void emit_set(X86pA64Emit *e, const X86pMem *mem, X86pJitChain *chain, X86pJitShared *out) {
  const size_t start = e->len;
  const int32_t last = (int32_t)offsetof(X86pJitChainRun, last);
  X86pA64EmitSite failed[3];
  X86pA64EmitSite spent = {0};
  int probed = 0;
  unsigned i;
  out->at = e->buf + start;
  out->mem_host = mem->host;
  out->chain = chain;
  out->enter = 0u;
  emit_enter(e, (uint64_t)(uintptr_t)mem->host, chain ? (uint64_t)x86p_jit_chain_base(chain) : 0u);
  if (chain) {
    out->probe = (uint32_t)(x86p_a64_emit_label(e) - start);
    if (x86p_jit_chain_front(chain)) {
      emit_probe(e, x86p_jit_chain_front(chain), failed);
      probed = 1;
    } else {
      failed[0] = x86p_a64_emit_b(e);
    }
    /* An exit to its slot's one address, which is not linked. */
    out->miss = (uint32_t)(x86p_a64_emit_label(e) - start);
    emit_slot_address(e, chain);
    x86p_a64_emit_load32(e, kA64X0, kA64X3, (int32_t)offsetof(X86pJitChainSlot, target));
    /* The leave: an exit that found nowhere to go for W0. Its slot is named as
       pending, and its block as the run's last. */
    for (i = 0; i < (probed ? 3u : 1u); i++) {
      x86p_a64_emit_bind(e, failed[i]);
    }
    emit_slot_address(e, chain);
    x86p_a64_emit_load32(e, kA64X3, kA64X3, (int32_t)offsetof(X86pJitChainSlot, owner));
    x86p_a64_emit_alu_w_imm(e, kA64Add, kA64X4, 1u);
    x86p_a64_emit_store32(e, RUN_REG, (int32_t)offsetof(X86pJitChainRun, pending), kA64X4);
    x86p_a64_emit_store32(e, RUN_REG, last, kA64X3);
    /* A block refused its transfer: no slot is to blame, and which block it
       came from is not known here. The guest EIP is in W0, as above. */
    out->spent = (uint32_t)(x86p_a64_emit_label(e) - start);
    x86p_a64_emit_store32(e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), kA64X0);
    x86p_a64_emit_mov_w_imm32(e, kA64X0, (uint32_t)kX86pJitExitBlockEnd);
    spent = x86p_a64_emit_b(e);
  }
  /* X0 to the dispatcher from the block in W3. */
  out->leave_frame = (uint32_t)(x86p_a64_emit_label(e) - start);
  if (chain) {
    x86p_a64_emit_store32(e, RUN_REG, last, kA64X3);
    x86p_a64_emit_bind(e, spent);
  }
  emit_return(e);
  /* Calls to a helper that reads or writes the guest's registers through the
     CPU: x86p_jit_simd_call, and the one in X9. */
  out->simd_call = (uint32_t)(x86p_a64_emit_label(e) - start);
  x86p_a64_emit_mov_x_x(e, kA64X0, CPU_REG);
  x86p_a64_emit_mov_x_imm64(e, kA64X9, (uint64_t)(uintptr_t)&x86p_jit_simd_call);
  out->call = (uint32_t)(x86p_a64_emit_label(e) - start);
  x86p_a64_emit_push_pair(e, kA64Lr, kA64Lr);
  x86p_a64_emit_window_store(e);
  x86p_a64_emit_blr(e, kA64X9);
  x86p_a64_emit_window_load(e);
  x86p_a64_emit_pop_pair(e, kA64Lr, (X86pA64Reg)31); /* Rt2 = 31 is XZR */
  x86p_a64_emit_ret(e);
  out->bytes = e->len - start;
  if (out->bytes > X86P_JIT_SHARED_BYTES) {
    e->overflow = 1;
  }
}

void emit_shared_call(X86pA64Emit *e, uint32_t at) {
  x86p_a64_emit_vectors_before_call(e);
  x86p_a64_emit_bind_far(e, x86p_a64_emit_bl(e), e->routines->at + at);
  x86p_a64_emit_forget_bases(e);
  x86p_a64_emit_vectors_after_call(e);
}

size_t x86p_jit_emit_shared(const X86pMem *mem, X86pJitChain *chain, void *code, size_t cap, X86pJitShared *out) {
  X86pA64Emit e;
  x86p_a64_emit_init(&e, code, cap);
  open_window(&e, 0);
  emit_set(&e, mem, chain, out);
  return x86p_a64_emit_ok(&e) && x86p_a64_emit_sites_bound(&e) ? out->bytes : 0u;
}

/* The block's branches of one kind meet in one branch to the set, which a
   condition does not reach by itself, with the block's address in `eip`. */
static X86pA64EmitSite gather(BlockCtx *c, const X86pA64EmitSite *sites, unsigned count, X86pA64Reg eip) {
  X86pA64Emit *e = c->e;
  unsigned i;
  for (i = 0; i < count; i++) {
    x86p_a64_emit_bind(e, sites[i]);
  }
  x86p_a64_emit_x86_math_off(e);
  if (c->chain) {
    x86p_a64_emit_mov_w_imm32(e, eip, c->eip);
  }
  return x86p_a64_emit_b(e);
}

void emit_shared_ways(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  X86pA64EmitSite frame = {0};
  X86pJitShared own;
  const X86pJitShared *set = c->shared;
  X86pA64EmitSite spent = {0};
  if (c->nreturns) {
    frame = gather(c, c->returns, c->nreturns, kA64X3);
  }
  if (c->chain) {
    spent = gather(c, &c->spent, 1u, kA64X0);
  }
  if (!set) {
    e->cap += X86P_JIT_SHARED_BYTES; /* what the translator held back */
    emit_set(e, c->mem, c->chain, &own);
    set = &own;
  }
  x86p_a64_emit_bind_far(e, c->enter, set->at + set->enter);
  for (unsigned i = 0; i < c->nways; i++) {
    x86p_a64_emit_bind_far(e, c->ways[i].at, set->at + (c->ways[i].way == kWayProbe ? set->probe : set->miss));
  }
  if (c->nreturns) {
    x86p_a64_emit_bind_far(e, frame, set->at + set->leave_frame);
  }
  if (c->chain) {
    x86p_a64_emit_bind_far(e, spent, set->at + set->spent);
  }
}
