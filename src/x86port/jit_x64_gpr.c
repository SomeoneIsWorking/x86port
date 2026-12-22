/* jit_x64_gpr.c -- see jit_x64_gpr.h. */
#include "jit_x64_gpr.h"

#include "jit_x64_cond.h"

#include "alu.h"
#include "cpu.h"
#include "emit_x64.h"
#include "simd.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* The host registers the cache hands out, in order (jit_x64_gpr.h, THE HOST
   REGISTERS). The last two are the x87 track's once a block has an x87 form. */
#if defined(_WIN32)
#define GPR_CACHE_SLOTS 5u
static const X86pHostReg kGprCacheReg[GPR_CACHE_SLOTS] = {kX64R12, kX64R13, kX64Rbp, X87_TOP_REG, X87_FULL_REG};
#else
#define GPR_CACHE_SLOTS 7u
static const X86pHostReg kGprCacheReg[GPR_CACHE_SLOTS] = {
    kX64R12, kX64R13, kX64Rbp, kX64R8, kX64R9, X87_TOP_REG, X87_FULL_REG};
#endif
#define GPR_X87_SLOTS 2u

/* The host XMM registers the XMM cache hands out, in order: caller-saved
   under the host ABI (jit_x64_gpr.h, THE XMM REGISTERS). */
#if defined(_WIN32)
#define XMM_CACHE_SLOTS 4u
static const X86pHostXmm kXmmCacheReg[XMM_CACHE_SLOTS] = {kX64Xmm2, kX64Xmm3, kX64Xmm4, kX64Xmm5};
#else
#define XMM_CACHE_SLOTS 8u
static const X86pHostXmm kXmmCacheReg[XMM_CACHE_SLOTS] = {
    kX64Xmm2, kX64Xmm3, kX64Xmm4, kX64Xmm5, kX64Xmm6, kX64Xmm7, kX64Xmm8, kX64Xmm9};
#endif

#define kCcE 0x4u

/* A new flow epoch forgets the live sets. A register still dirty then would
   lose its only copy: the translator flushes before anything that changes the
   epoch, so this is a defect, and the block is translated again without
   deferred write-back (BlockCtx.lazy_failed). */
static void refresh(BlockCtx *c) {
  const unsigned now = block_flow_epoch(c->e);
  if (c->gpr_epoch != now) {
    if (c->gpr_dirty | c->xmm_dirty) {
      c->lazy_failed = 1;
      c->gpr_dirty = 0u;
      c->xmm_dirty = 0u;
    }
    c->gpr_live = 0u;
    c->xmm_live = 0u;
    c->gpr_epoch = now;
  }
}

static void gpr_write_back_reg(BlockCtx *c, int r);

/* Whether this instruction's register writes may stay in their host
   registers (jit_x64_internal.h, DEFERRED WRITE-BACK). */
static int deferring(const BlockCtx *c) {
  return c->lazy && c->lazy_insn;
}

static int32_t xmm_off(int reg) {
  return (int32_t)offsetof(X86pCpu, xmm) + reg * 16;
}

/* The host register caching dword register `r`: 1 and *host when it has one,
   or when `claim` and a slot is free, which gives it that slot. */
static int cache_reg(BlockCtx *c, int r, int claim, X86pHostReg *host) {
  if (!c->gpr_slot[r]) {
    if (!claim || c->gpr_slots >= GPR_CACHE_SLOTS - (c->gpr_x87 ? GPR_X87_SLOTS : 0u)) {
      return 0;
    }
    c->gpr_slot[r] = (uint8_t)++c->gpr_slots;
    c->gpr_live &= ~(1u << r); /* a set restored from before gpr_yield_x87 may still name it */
  }
  *host = kGprCacheReg[c->gpr_slot[r] - 1u];
  return 1;
}

/* The dword register a width-`w` operand names, and the bit offset of the
   operand inside it. */
static int dword_reg(int reg, int w, int *shift) {
  *shift = 0;
  return w == 1 ? x86p_byte_reg(reg, shift) : reg;
}

/* A dword into a register, unless it is there. */
static void keep(BlockCtx *c, X86pHostReg to, X86pHostReg value) {
  if (to != value) {
    x86p_emit_mov_r32_r32(c->e, to, value);
  }
}

void gpr_load(BlockCtx *c, X86pHostReg dst, int reg, int w) {
  int shift;
  const int r = dword_reg(reg, w, &shift);
  X86pHostReg host;
  refresh(c);
  if (!cache_reg(c, r, w == 4, &host) || (!(c->gpr_live & (1u << r)) && w != 4)) {
    emit_load_w(c->e, dst, CPU_REG, reg_off_w(reg, w), w);
    return;
  }
  if (!(c->gpr_live & (1u << r))) {
    x86p_emit_load32(c->e, host, CPU_REG, reg_off(r));
    c->gpr_live |= 1u << r;
  }
  keep(c, dst, host);
  if (shift) {
    x86p_emit_shift_r32_imm8(c->e, kX64Shr, dst, (uint8_t)shift);
  }
  if (w < 4) {
    x86p_emit_alu_r32_imm32(c->e, kX64And, dst, x86p_width_mask(w));
  }
}

X86pHostReg gpr_source(BlockCtx *c, int reg, X86pHostReg scratch) {
  X86pHostReg host;
  refresh(c);
  if (!cache_reg(c, reg, 1, &host)) {
    x86p_emit_load32(c->e, scratch, CPU_REG, reg_off(reg));
    return scratch;
  }
  if (!(c->gpr_live & (1u << reg))) {
    x86p_emit_load32(c->e, host, CPU_REG, reg_off(reg));
    c->gpr_live |= 1u << reg;
  }
  return host;
}

X86pHostReg gpr_target(BlockCtx *c, int reg, X86pHostReg scratch) {
  X86pHostReg host;
  refresh(c);
  return cache_reg(c, reg, 1, &host) ? host : scratch;
}

void gpr_yield_x87(BlockCtx *c) {
  if (c->gpr_x87) {
    return;
  }
  for (int r = 0; r < 8; r++) {
    if (c->gpr_slot[r] > GPR_CACHE_SLOTS - GPR_X87_SLOTS) {
      gpr_write_back_reg(c, r);
      c->gpr_live &= ~(1u << r);
      c->gpr_slot[r] = 0u;
      c->gpr_slots--;
    }
  }
  c->gpr_x87 = 1;
}

void gpr_store(BlockCtx *c, int reg, X86pHostReg src, int w) {
  int shift;
  const int r = dword_reg(reg, w, &shift);
  X86pHostReg host;
  refresh(c);
  const int cached = cache_reg(c, r, w == 4, &host);
  if (cached && w == 4 && deferring(c)) {
    keep(c, host, src);
    c->gpr_live |= 1u << r;
    c->gpr_dirty |= 1u << r;
    c->deferred_writes++;
    return;
  }
  if (cached && w != 4) {
    gpr_write_back_reg(c, r); /* the narrow store merges into the whole value */
  }
  emit_store_w(c->e, CPU_REG, reg_off_w(reg, w), src, w);
  if (!cached) {
    return;
  }
  c->gpr_dirty &= ~(1u << r);
  if (w == 4) {
    keep(c, host, src);
    c->gpr_live |= 1u << r;
  } else {
    c->gpr_live &= ~(1u << r);
  }
}

void gpr_store_imm(BlockCtx *c, int reg, uint32_t imm, int w) {
  int shift;
  const int r = dword_reg(reg, w, &shift);
  X86pHostReg host;
  refresh(c);
  const int cached = cache_reg(c, r, w == 4, &host);
  if (cached && w == 4 && deferring(c)) {
    x86p_emit_mov_r32_imm32(c->e, host, imm);
    c->gpr_live |= 1u << r;
    c->gpr_dirty |= 1u << r;
    c->deferred_writes++;
    return;
  }
  if (cached && w != 4) {
    gpr_write_back_reg(c, r);
  }
  emit_store_imm_w(c->e, CPU_REG, reg_off_w(reg, w), imm, w);
  if (!cached) {
    return;
  }
  c->gpr_dirty &= ~(1u << r);
  if (w == 4) {
    x86p_emit_mov_r32_imm32(c->e, host, imm);
    c->gpr_live |= 1u << r;
  } else {
    c->gpr_live &= ~(1u << r);
  }
}

/* The host XMM register caching guest XMM register `r`, claiming a slot when
   one is free: 1 and *host, or 0. */
static int xmm_cache_reg(BlockCtx *c, int r, X86pHostXmm *host) {
  if (!c->xmm_slot[r]) {
    if (c->xmm_slots >= XMM_CACHE_SLOTS) {
      return 0;
    }
    c->xmm_slot[r] = (uint8_t)++c->xmm_slots;
  }
  *host = kXmmCacheReg[c->xmm_slot[r] - 1u];
  return 1;
}

X86pHostXmm xmm_load(BlockCtx *c, int reg, X86pHostXmm scratch) {
  X86pHostXmm host;
  refresh(c);
  if (!xmm_cache_reg(c, reg, &host)) {
    x86p_emit_movups_load(c->e, scratch, CPU_REG, xmm_off(reg));
    return scratch;
  }
  if (!(c->xmm_live & (1u << reg))) {
    x86p_emit_movups_load(c->e, host, CPU_REG, xmm_off(reg));
    c->xmm_live |= 1u << reg;
  }
  return host;
}

X86pHostXmm xmm_target(BlockCtx *c, int reg, X86pHostXmm scratch) {
  X86pHostXmm host;
  refresh(c);
  return xmm_cache_reg(c, reg, &host) ? host : scratch;
}

void xmm_store(BlockCtx *c, int reg, X86pHostXmm value) {
  X86pHostXmm host;
  refresh(c);
  const int cached = xmm_cache_reg(c, reg, &host);
  if (!cached || !deferring(c)) {
    x86p_emit_movups_store(c->e, CPU_REG, xmm_off(reg), value);
  }
  if (!cached) {
    return;
  }
  if (host != value) {
    x86p_emit_packed_ps(c->e, kX64Movaps, host, value);
  }
  c->xmm_live |= 1u << reg;
  if (deferring(c)) {
    c->xmm_dirty |= 1u << reg;
    c->deferred_writes++;
  } else {
    c->xmm_dirty &= ~(1u << reg);
  }
}

static void xmm_sync(BlockCtx *c, int reg) {
  if (c->xmm_dirty & (1u << reg)) {
    x86p_emit_movups_store(c->e, CPU_REG, xmm_off(reg), kXmmCacheReg[c->xmm_slot[reg] - 1u]);
    c->xmm_dirty &= ~(1u << reg);
  }
}

static void gpr_write_back_reg(BlockCtx *c, int r) {
  X86pHostReg host;
  if (!(c->gpr_dirty & (1u << r)) || !cache_reg(c, r, 0, &host)) {
    return;
  }
  x86p_emit_store32(c->e, CPU_REG, reg_off(r), host);
  c->gpr_dirty &= ~(1u << r);
}

void gpr_write_back(BlockCtx *c) {
  const unsigned had = c->gpr_dirty | c->xmm_dirty;
  const size_t start = c->e->len;
  const int flags_held = host_flags_held(c);
  refresh(c);
  for (int r = 0; r < 8; r++) {
    gpr_write_back_reg(c, r);
    if (c->xmm_dirty & (1u << r)) {
      x86p_emit_movups_store(c->e, CPU_REG, xmm_off(r), kXmmCacheReg[c->xmm_slot[r] - 1u]);
    }
  }
  c->xmm_dirty = 0u;
  if (flags_held) {
    host_flags_hold(c); /* only moves above */
  }
  if (had) {
    gpr_check(c); /* the checked build: memory is exact here */
  }
  if (c->e->len - start > gpr_write_back_bytes()) {
    c->e->overflow = 1; /* past what the translator reserved: refuse the block */
  }
}

void gpr_plan_loop(const BlockCtx *c, LoopPlan *plan) {
  const unsigned now = block_flow_epoch(c->e);
  const int current = c->gpr_epoch == now;
  plan->on = 1;
  plan->membase = c->membase_live;
  memcpy(plan->gpr_slot, c->gpr_slot, sizeof plan->gpr_slot);
  memcpy(plan->xmm_slot, c->xmm_slot, sizeof plan->xmm_slot);
  plan->gpr_slots = c->gpr_slots;
  plan->xmm_slots = c->xmm_slots;
  plan->gpr_live = current ? c->gpr_live : 0u;
  plan->gpr_dirty = current ? c->gpr_dirty : 0u;
  plan->xmm_live = current ? c->xmm_live : 0u;
  plan->xmm_dirty = current ? c->xmm_dirty : 0u;
}

/* The plan's registers loaded where they are not live. */
static void load_planned(BlockCtx *c, const LoopPlan *plan) {
  for (int r = 0; r < 8; r++) {
    if (plan->gpr_live & (1u << r)) {
      (void)gpr_source(c, r, kX64Rax);
    }
    if (plan->xmm_live & (1u << r)) {
      (void)xmm_load(c, r, kX64Xmm0);
    }
  }
  if (plan->membase) {
    emit_membase(c);
  }
}

void gpr_enter_loop(BlockCtx *c, const LoopPlan *plan) {
  refresh(c);
  memcpy(c->gpr_slot, plan->gpr_slot, sizeof c->gpr_slot);
  memcpy(c->xmm_slot, plan->xmm_slot, sizeof c->xmm_slot);
  c->gpr_slots = plan->gpr_slots;
  c->xmm_slots = plan->xmm_slots;
  load_planned(c, plan);
  c->gpr_dirty = plan->gpr_dirty;
  c->xmm_dirty = plan->xmm_dirty;
}

void gpr_close_loop(BlockCtx *c, const LoopPlan *plan) {
  refresh(c);
  for (int r = 0; r < 8; r++) {
    if (~plan->gpr_dirty & (1u << r)) {
      gpr_write_back_reg(c, r);
    }
    if (~plan->xmm_dirty & (1u << r)) {
      xmm_sync(c, r);
    }
  }
  load_planned(c, plan);
}

int flags_may_die(const X86pInsn *insn) {
  return insn->op == (uint8_t)kX86pInsnAlu || insn->op == (uint8_t)kX86pInsnAluUnary ||
         insn->op == (uint8_t)kX86pInsnImul || insn->op == (uint8_t)kX86pInsnBsf || insn->op == (uint8_t)kX86pInsnBsr;
}

int insn_defers_writes(const BlockCtx *c, const X86pInsn *insn, int last_kind, int last_w, int flags_dead) {
  X86pHostAlu host;
  X86pFlagKind kind;
  int writes_dest;
  switch (insn->op) {
  case kX86pInsnMov:
  case kX86pInsnMovzx:
  case kX86pInsnMovsx:
  case kX86pInsnLea:
  case kX86pInsnXchg:
  case kX86pInsnPush:
  case kX86pInsnPop:
  case kX86pInsnLeave:
  case kX86pInsnNop:
  case kX86pInsnCdq:
  case kX86pInsnCwde:
  case kX86pInsnBswap:
    return 1;
  case kX86pInsnAlu:
    /* A shift by a constant is inline with no branch; by CL it joins a
       zero-count path after its write, unless its flags are dead. */
    return inline_alu_shape(insn->alu, &host, &kind, &writes_dest) ||
           (x86p_alu_is_shift(insn->alu) &&
            (insn->operand[1].kind == kX86pOperandImm ||
             (flags_dead && insn->operand[0].kind == kX86pOperandReg && insn->operand[0].size == 4))) ||
           (flags_dead && rotate_is_inline(insn));
  case kX86pInsnImul:
    return flags_dead && insn->operands >= 2; /* else a helper */
  case kX86pInsnBsf:
  case kX86pInsnBsr:
    return flags_dead;
  case kX86pInsnSetcc:
  case kX86pInsnCmovcc:
    /* Only a condition read inline off a proven kind: a guard joins and a
       helper calls. */
    return x86p_x64_cond_is_proven(c, insn->cond, last_kind, last_w);
  case kX86pInsnAluUnary:
    /* INC and DEC compute the carry-in, which calls after an unknown or
       shift predecessor. */
    return insn->alu == (uint8_t)kX86pAluNeg || insn->alu == (uint8_t)kX86pAluNot || flags_dead ||
           carry_in_is_inline(last_kind);
  case kX86pInsnSimd:
    return simd_bits_is_emittable(insn) && insn->simd != (uint8_t)kX86pSimdEmms;
  default:
    return 0;
  }
}

size_t gpr_write_back_bytes(void) {
  /* The checked build compares every cached register after them. */
  return X86P_JIT_GPR_CHECK ? 640u : X86P_JIT_WRITE_BACK_BYTES;
}

void gpr_forget(BlockCtx *c) {
  refresh(c);
  if (c->gpr_dirty | c->xmm_dirty) {
    c->lazy_failed = 1; /* a join with registers not yet written back */
    c->gpr_dirty = 0u;
    c->xmm_dirty = 0u;
  }
  c->gpr_live = 0u;
  c->xmm_live = 0u;
  c->membase_live = 0; /* MEMBASE_REG too (jit_x64_internal.h) */
}

void gpr_check(BlockCtx *c) {
#if X86P_JIT_GPR_CHECK
  int r;
  refresh(c);
  const int flag_word_current = c->flag_word_known && c->flag_word_epoch == block_flow_epoch(c->e);
  const int membase_current = c->membase_live && c->membase_epoch == block_flow_epoch(c->e);
  for (r = 0; r < 8; r++) {
    X86pHostReg host;
    X86pEmitSite agrees;
    if (!(c->gpr_live & ~c->gpr_dirty & (1u << r)) || !cache_reg(c, r, 0, &host)) {
      continue; /* a dirty register is newer than memory, by design */
    }
    x86p_emit_alu_r32_mem(c->e, kX64Cmp, host, CPU_REG, reg_off(r));
    agrees = x86p_emit_jcc_rel32(c->e, kCcE);
    x86p_emit_byte(c->e, 0x0Fu); /* ud2 */
    x86p_emit_byte(c->e, 0x0Bu);
    x86p_emit_bind(c->e, agrees);
  }
  for (r = 0; r < 8; r++) {
    X86pEmitSite agrees;
    if (!(c->xmm_live & ~c->xmm_dirty & (1u << r))) {
      continue;
    }
    /* pcmpeqb xmm0, [slot]; pmovmskb eax, xmm0; cmp eax, 0xFFFF: every byte equal. */
    x86p_emit_movups_load(c->e, kX64Xmm0, CPU_REG, xmm_off(r));
    x86p_emit_sse_rr(c->e, 0x66u, 0x74u, kX64Xmm0, kXmmCacheReg[c->xmm_slot[r] - 1u], 0, 0u);
    x86p_emit_sse_rr(c->e, 0x66u, 0xD7u, kX64Rax, kX64Xmm0, 0, 0u);
    x86p_emit_alu_r32_imm32(c->e, kX64Cmp, kX64Rax, 0xFFFFu);
    agrees = x86p_emit_jcc_rel32(c->e, kCcE);
    x86p_emit_byte(c->e, 0x0Fu); /* ud2 */
    x86p_emit_byte(c->e, 0x0Bu);
    x86p_emit_bind(c->e, agrees);
  }
  if (membase_current) {
    X86pEmitSite agrees;
    x86p_emit_mov_r64_imm64(c->e, kX64Rax, c->plan.host);
    x86p_emit_alu_r64_r64(c->e, kX64Cmp, MEMBASE_REG, kX64Rax);
    agrees = x86p_emit_jcc_rel32(c->e, kCcE);
    x86p_emit_byte(c->e, 0x0Fu); /* ud2 */
    x86p_emit_byte(c->e, 0x0Bu);
    x86p_emit_bind(c->e, agrees);
  }
  /* Those binds join no other path: the set, a proven flag kind and the
     mapping base are as good as before them. */
  c->gpr_epoch = block_flow_epoch(c->e);
  if (flag_word_current) {
    c->flag_word_epoch = c->gpr_epoch;
  }
  if (membase_current) {
    c->membase_epoch = c->gpr_epoch;
  }
#else
  (void)c;
#endif
}
