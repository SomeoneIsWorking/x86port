/* jit_x64_gpr.c -- see jit_x64_gpr.h. */
#include "jit_x64_gpr.h"

#include "cpu.h"
#include "emit_x64.h"

#include <stddef.h>
#include <stdint.h>

/* The host registers the cache hands out, in order. Callee-saved under both
   host ABIs and saved by the block's frame (jit_x64_abi.h), and used for
   nothing else in a block but a spill of R12 that a helper call brackets. */
#define GPR_CACHE_SLOTS 3u
static const X86pHostReg kGprCacheReg[GPR_CACHE_SLOTS] = {kX64R12, kX64R13, kX64Rbp};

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

static void refresh(BlockCtx *c) {
  const unsigned now = block_flow_epoch(c->e);
  if (c->gpr_epoch != now) {
    c->gpr_live = 0u;
    c->xmm_live = 0u;
    c->gpr_epoch = now;
  }
}

static int32_t xmm_off(int reg) {
  return (int32_t)offsetof(X86pCpu, xmm) + reg * 16;
}

/* The host register caching dword register `r`: 1 and *host when it has one,
   or when `claim` and a slot is free, which gives it that slot. */
static int cache_reg(BlockCtx *c, int r, int claim, X86pHostReg *host) {
  if (!c->gpr_slot[r]) {
    if (!claim || c->gpr_slots >= GPR_CACHE_SLOTS) {
      return 0;
    }
    c->gpr_slot[r] = (uint8_t)++c->gpr_slots;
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
  x86p_emit_mov_r32_r32(c->e, dst, host);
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

void gpr_store(BlockCtx *c, int reg, X86pHostReg src, int w) {
  int shift;
  const int r = dword_reg(reg, w, &shift);
  X86pHostReg host;
  refresh(c);
  emit_store_w(c->e, CPU_REG, reg_off_w(reg, w), src, w);
  if (!cache_reg(c, r, w == 4, &host)) {
    return;
  }
  if (w == 4) {
    x86p_emit_mov_r32_r32(c->e, host, src);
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
  emit_store_imm_w(c->e, CPU_REG, reg_off_w(reg, w), imm, w);
  if (!cache_reg(c, r, w == 4, &host)) {
    return;
  }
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
  x86p_emit_movups_store(c->e, CPU_REG, xmm_off(reg), value);
  if (!xmm_cache_reg(c, reg, &host)) {
    return;
  }
  if (host != value) {
    x86p_emit_packed_ps(c->e, kX64Movaps, host, value);
  }
  c->xmm_live |= 1u << reg;
}

void xmm_written(BlockCtx *c, int reg) {
  refresh(c);
  c->xmm_live &= ~(1u << reg);
}

void gpr_forget(BlockCtx *c) {
  refresh(c);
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
    if (!(c->gpr_live & (1u << r)) || !cache_reg(c, r, 0, &host)) {
      continue;
    }
    x86p_emit_alu_r32_mem(c->e, kX64Cmp, host, CPU_REG, reg_off(r));
    agrees = x86p_emit_jcc_rel32(c->e, kCcE);
    x86p_emit_byte(c->e, 0x0Fu); /* ud2 */
    x86p_emit_byte(c->e, 0x0Bu);
    x86p_emit_bind(c->e, agrees);
  }
  for (r = 0; r < 8; r++) {
    X86pEmitSite agrees;
    if (!(c->xmm_live & (1u << r))) {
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
