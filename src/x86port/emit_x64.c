/* emit_x64.c -- see emit_x64.h for the three encoding traps this gets right. */
#include "emit_x64.h"

#include <stdint.h>
#include <string.h>

void x86p_emit_init(X86pEmit *e, void *buf, size_t cap) {
  if (!e) {
    return;
  }
  e->buf = (uint8_t *)buf;
  e->cap = buf ? cap : 0u;
  e->len = 0u;
  e->sites_made = 0u;
  e->sites_bound = 0u;
  e->calls = 0u;
  /* A null buffer is overflowed from the start rather than a special case
     every emit has to remember to test. */
  e->overflow = buf ? 0 : 1;
}

int x86p_emit_ok(const X86pEmit *e) {
  return e && !e->overflow;
}

/* The only place bytes are appended, so the capacity check exists once. */
static void put(X86pEmit *e, uint8_t b) {
  if (!e || e->overflow) {
    return;
  }
  if (e->len >= e->cap) {
    e->overflow = 1;
    return;
  }
  e->buf[e->len++] = b;
}

static void put32(X86pEmit *e, uint32_t v) {
  put(e, (uint8_t)(v & 0xFFu));
  put(e, (uint8_t)((v >> 8) & 0xFFu));
  put(e, (uint8_t)((v >> 16) & 0xFFu));
  put(e, (uint8_t)((v >> 24) & 0xFFu));
}

/*
 * REX, emitted only when it is needed -- except when `w` is set, where it
 * always is.
 *
 * `r` extends the ModRM.reg field, `b` the ModRM.rm/base field. They are
 * separate arguments rather than one "does this use high registers" flag
 * because swapping them is the off-by-eight described in the header: the code
 * still runs and touches the wrong register.
 */
static void rex(X86pEmit *e, int w, X86pHostReg r, X86pHostReg b) {
  uint8_t v = (uint8_t)(0x40u | (w ? 0x08u : 0u) | (((unsigned)r >> 3) << 2) | ((unsigned)b >> 3));
  if (v != 0x40u) {
    put(e, v);
  }
}

/* ModRM for the register-direct form: mod == 11. */
static void modrm_reg(X86pEmit *e, X86pHostReg reg, X86pHostReg rm) {
  put(e, (uint8_t)(0xC0u | (((unsigned)reg & 7u) << 3) | ((unsigned)rm & 7u)));
}

/*
 * ModRM (+ SIB, + displacement) for [base + disp].
 *
 * Both traps are handled here, once, rather than at each call site:
 *
 *  - base's low three bits == 100 (RSP, R12) means "SIB follows" in the rm
 *    field, so a SIB naming base with no index (0x24 | base) is required.
 *  - base's low three bits == 101 (RBP, R13) at mod == 00 means RIP-relative,
 *    so those two registers must use an explicit disp8 of zero even when the
 *    displacement is zero.
 */
static void modrm_mem(X86pEmit *e, X86pHostReg reg, X86pHostReg base, int32_t disp) {
  unsigned rm = (unsigned)base & 7u;
  int need_sib = (rm == 4u);
  int mod;

  if (disp == 0 && rm != 5u) {
    mod = 0;
  } else if (disp >= -128 && disp <= 127) {
    mod = 1;
  } else {
    mod = 2;
  }

  put(e, (uint8_t)(((unsigned)mod << 6) | (((unsigned)reg & 7u) << 3) | rm));
  if (need_sib) {
    /* scale=0, index=100 (none), base=rm */
    put(e, (uint8_t)(0x20u | rm));
  }
  if (mod == 1) {
    put(e, (uint8_t)(uint32_t)(int32_t)disp);
  } else if (mod == 2) {
    put32(e, (uint32_t)disp);
  }
}

/*
 * REX and ModRM (+ SIB, + displacement) for an X86pHostMem. An operand with
 * a base and no index is modrm_mem's, byte for byte. With an index there is
 * always a SIB byte; with no base, SIB base 101 at mod 00 means a disp32 and
 * no base register.
 */
static void rex_m(X86pEmit *e, int w, X86pHostReg r, const X86pHostMem *m) {
  const unsigned x = m->indexed ? (unsigned)m->index >> 3 : 0u;
  const unsigned b = m->based ? (unsigned)m->base >> 3 : 0u;
  const uint8_t v = (uint8_t)(0x40u | (w ? 0x08u : 0u) | (((unsigned)r >> 3) << 2) | (x << 1) | b);
  if (v != 0x40u) {
    put(e, v);
  }
}

static void modrm_m(X86pEmit *e, X86pHostReg reg, const X86pHostMem *m) {
  if (m->based && !m->indexed) {
    modrm_mem(e, reg, m->base, m->disp);
    return;
  }
  if (m->indexed && m->index == kX64Rsp) {
    e->overflow = 1; /* no SIB names RSP as an index: refuse, do not misencode */
    return;
  }
  const unsigned base = m->based ? (unsigned)m->base & 7u : 5u;
  int mod = 0;
  if (m->based && (m->disp != 0 || base == 5u)) {
    mod = m->disp >= -128 && m->disp <= 127 ? 1 : 2;
  }
  put(e, (uint8_t)(((unsigned)mod << 6) | (((unsigned)reg & 7u) << 3) | 4u));
  put(e, (uint8_t)(((unsigned)m->scale << 6) | ((m->indexed ? (unsigned)m->index & 7u : 4u) << 3) | base));
  if (mod == 1) {
    put(e, (uint8_t)(uint32_t)m->disp);
  } else if (mod == 2 || !m->based) {
    put32(e, (uint32_t)m->disp);
  }
}

/* ---- moves ------------------------------------------------------------- */

void x86p_emit_mov_r32_imm32(X86pEmit *e, X86pHostReg dst, uint32_t imm) {
  rex(e, 0, kX64Rax, dst);
  put(e, (uint8_t)(0xB8u + ((unsigned)dst & 7u)));
  put32(e, imm);
}

void x86p_emit_mov_r64_r64(X86pEmit *e, X86pHostReg dst, X86pHostReg src) {
  rex(e, 1, src, dst);
  put(e, 0x89u);
  modrm_reg(e, src, dst);
}

void x86p_emit_mov_r32_r32(X86pEmit *e, X86pHostReg dst, X86pHostReg src) {
  rex(e, 0, src, dst);
  put(e, 0x89u);
  modrm_reg(e, src, dst);
}

void x86p_emit_load32_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m) {
  rex_m(e, 0, dst, &m);
  put(e, 0x8Bu);
  modrm_m(e, dst, &m);
}

void x86p_emit_load32(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp) {
  x86p_emit_load32_m(e, dst, x86p_host_mem(base, disp));
}

void x86p_emit_load64(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp) {
  rex(e, 1, dst, base);
  put(e, 0x8Bu);
  modrm_mem(e, dst, base, disp);
}

void x86p_emit_imul_r64_r64(X86pEmit *e, X86pHostReg dst, X86pHostReg src) {
  rex(e, 1, dst, src);
  put(e, 0x0Fu);
  put(e, 0xAFu);
  modrm_reg(e, dst, src);
}

void x86p_emit_store32_m(X86pEmit *e, X86pHostMem m, X86pHostReg src) {
  rex_m(e, 0, src, &m);
  put(e, 0x89u);
  modrm_m(e, src, &m);
}

void x86p_emit_store32(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src) {
  x86p_emit_store32_m(e, x86p_host_mem(base, disp), src);
}

void x86p_emit_store64_m(X86pEmit *e, X86pHostMem m, X86pHostReg src) {
  rex_m(e, 1, src, &m);
  put(e, 0x89u);
  modrm_m(e, src, &m);
}

void x86p_emit_store64(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src) {
  x86p_emit_store64_m(e, x86p_host_mem(base, disp), src);
}

void x86p_emit_mov_r64_imm64(X86pEmit *e, X86pHostReg dst, uint64_t imm) {
  rex(e, 1, kX64Rax, dst);
  put(e, (uint8_t)(0xB8u + ((unsigned)dst & 7u)));
  put32(e, (uint32_t)(imm & 0xFFFFFFFFu));
  put32(e, (uint32_t)(imm >> 32));
}

void x86p_emit_lea64_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m) {
  rex_m(e, 1, dst, &m);
  put(e, 0x8Du);
  modrm_m(e, dst, &m);
}

void x86p_emit_lea64(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp) {
  x86p_emit_lea64_m(e, dst, x86p_host_mem(base, disp));
}

/* The 32-bit operand size keeps the low half of the 64-bit address sum, which
   depends only on the low halves of the registers: the guest's 32-bit wrap. */
void x86p_emit_lea32_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m) {
  rex_m(e, 0, dst, &m);
  put(e, 0x8Du);
  modrm_m(e, dst, &m);
}

void x86p_emit_lea64_index(X86pEmit *e, X86pHostReg dst, X86pHostReg base, X86pHostReg index) {
  x86p_emit_lea64_m(e, dst, x86p_host_mem_index(base, index, 0));
}

void x86p_emit_lea_rip(X86pEmit *e, X86pHostReg dst, size_t target_off) {
  size_t end;
  int64_t disp;
  /* mod=00, rm=101 is RIP-relative in 64-bit mode -- the one encoding where
     "no base register" means something other than an absolute address. */
  rex(e, 1, dst, kX64Rax);
  put(e, 0x8Du);
  put(e, (uint8_t)(((dst & 7) << 3) | 5u));
  end = e->len + 4u;
  disp = (int64_t)target_off - (int64_t)end;
  if (disp < INT32_MIN || disp > INT32_MAX) {
    /* Cannot happen for a target in the same block, and is recorded rather
       than truncated if it ever does: a wrapped displacement would read data
       from two gigabytes away and look like a corrupt instruction. */
    e->overflow = 1;
    return;
  }
  put32(e, (uint32_t)(int32_t)disp);
}

void x86p_emit_data(X86pEmit *e, const void *p, size_t n) {
  const uint8_t *b = (const uint8_t *)p;
  size_t i;
  for (i = 0; i < n; i++) {
    put(e, b[i]);
  }
}

void x86p_emit_align(X86pEmit *e, size_t align) {
  if (align == 0u) {
    return;
  }
  while ((e->len % align) != 0u) {
    put(e, 0x90u);
  }
}

size_t x86p_emit_here(const X86pEmit *e) {
  return e->len;
}

void x86p_emit_store32_imm_m(X86pEmit *e, X86pHostMem m, uint32_t imm) {
  rex_m(e, 0, kX64Rax, &m);
  put(e, 0xC7u);
  modrm_m(e, kX64Rax, &m); /* /0 */
  put32(e, imm);
}

void x86p_emit_store32_imm(X86pEmit *e, X86pHostReg base, int32_t disp, uint32_t imm) {
  x86p_emit_store32_imm_m(e, x86p_host_mem(base, disp), imm);
}

void x86p_emit_store8_imm_m(X86pEmit *e, X86pHostMem m, uint8_t imm) {
  rex_m(e, 0, kX64Rax, &m);
  put(e, 0xC6u);
  modrm_m(e, kX64Rax, &m); /* /0 */
  put(e, imm);
}

void x86p_emit_store8_imm(X86pEmit *e, X86pHostReg base, int32_t disp, uint8_t imm) {
  x86p_emit_store8_imm_m(e, x86p_host_mem(base, disp), imm);
}

/* ---- arithmetic -------------------------------------------------------- */

void x86p_emit_alu_r32_r32(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, X86pHostReg src) {
  /* The r/m32, r32 forms run 0x01, 0x09, 0x11, ... -- opcode = op*8 + 1. The
     arithmetic IS the manual's table, not a lookup that can drift from it. */
  rex(e, 0, src, dst);
  put(e, (uint8_t)(((unsigned)op << 3) | 1u));
  modrm_reg(e, src, dst);
}

void x86p_emit_alu_r32_imm32(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, uint32_t imm) {
  const int short_form = (int32_t)imm >= -128 && (int32_t)imm <= 127;
  rex(e, 0, kX64Rax, dst);
  put(e, short_form ? 0x83u : 0x81u);
  put(e, (uint8_t)(0xC0u | (((unsigned)op & 7u) << 3) | ((unsigned)dst & 7u)));
  if (short_form) {
    put(e, (uint8_t)imm);
  } else {
    put32(e, imm);
  }
}

void x86p_emit_alu_r64_r64(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, X86pHostReg src) {
  rex(e, 1, src, dst);
  put(e, (uint8_t)(((unsigned)op << 3) | 1u));
  modrm_reg(e, src, dst);
}

/* C1 /digit ib. */
void x86p_emit_shift_r32_imm8(X86pEmit *e, X86pHostShift op, X86pHostReg dst, uint8_t count) {
  rex(e, 0, kX64Rax, dst);
  put(e, 0xC1u);
  put(e, (uint8_t)(0xC0u | ((unsigned)op << 3) | ((unsigned)dst & 7u)));
  put(e, count);
}

void x86p_emit_bswap_r32(X86pEmit *e, X86pHostReg dst) {
  rex(e, 0, kX64Rax, dst);
  put(e, 0x0Fu);
  put(e, (uint8_t)(0xC8u | ((unsigned)dst & 7u)));
}

/* D3 /digit. */
/* REX.W C1 /digit ib. */
void x86p_emit_shift_r64_imm8(X86pEmit *e, X86pHostShift op, X86pHostReg dst, uint8_t count) {
  rex(e, 1, kX64Rax, dst);
  put(e, 0xC1u);
  put(e, (uint8_t)(0xC0u | ((unsigned)op << 3) | ((unsigned)dst & 7u)));
  put(e, count);
}

void x86p_emit_shift_r32_cl(X86pEmit *e, X86pHostShift op, X86pHostReg dst) {
  rex(e, 0, kX64Rax, dst);
  put(e, 0xD3u);
  put(e, (uint8_t)(0xC0u | ((unsigned)op << 3) | ((unsigned)dst & 7u)));
}

/* [REX] 0F 10 /r and 0F 11 /r. The XMM number takes the ModRM reg field and
   REX.R exactly as a general register would. */
void x86p_emit_movups_load_m(X86pEmit *e, X86pHostXmm dst, X86pHostMem m) {
  rex_m(e, 0, (X86pHostReg)dst, &m);
  put(e, 0x0Fu);
  put(e, 0x10u);
  modrm_m(e, (X86pHostReg)dst, &m);
}

void x86p_emit_movups_load(X86pEmit *e, X86pHostXmm dst, X86pHostReg base, int32_t disp) {
  x86p_emit_movups_load_m(e, dst, x86p_host_mem(base, disp));
}

void x86p_emit_movups_store_m(X86pEmit *e, X86pHostMem m, X86pHostXmm src) {
  rex_m(e, 0, (X86pHostReg)src, &m);
  put(e, 0x0Fu);
  put(e, 0x11u);
  modrm_m(e, (X86pHostReg)src, &m);
}

void x86p_emit_movups_store(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostXmm src) {
  x86p_emit_movups_store_m(e, x86p_host_mem(base, disp), src);
}

/* [REX] 0F op /r, register direct. */
void x86p_emit_packed_ps(X86pEmit *e, X86pHostPacked op, X86pHostXmm dst, X86pHostXmm src) {
  rex(e, 0, (X86pHostReg)dst, (X86pHostReg)src);
  put(e, 0x0Fu);
  put(e, (uint8_t)op);
  modrm_reg(e, (X86pHostReg)dst, (X86pHostReg)src);
}

void x86p_emit_half_load_m(X86pEmit *e, X86pHostHalfLoad op, X86pHostXmm dst, X86pHostMem m) {
  rex_m(e, 0, (X86pHostReg)dst, &m);
  put(e, 0x0Fu);
  put(e, (uint8_t)op);
  modrm_m(e, (X86pHostReg)dst, &m);
}

void x86p_emit_half_load(X86pEmit *e, X86pHostHalfLoad op, X86pHostXmm dst, X86pHostReg base, int32_t disp) {
  x86p_emit_half_load_m(e, op, dst, x86p_host_mem(base, disp));
}

/* F3 [REX] 0F 10: the mandatory prefix precedes REX. */
void x86p_emit_movss_load_m(X86pEmit *e, X86pHostXmm dst, X86pHostMem m) {
  put(e, 0xF3u);
  rex_m(e, 0, (X86pHostReg)dst, &m);
  put(e, 0x0Fu);
  put(e, 0x10u);
  modrm_m(e, (X86pHostReg)dst, &m);
}

void x86p_emit_movss_load(X86pEmit *e, X86pHostXmm dst, X86pHostReg base, int32_t disp) {
  x86p_emit_movss_load_m(e, dst, x86p_host_mem(base, disp));
}

void x86p_emit_movss_rr(X86pEmit *e, X86pHostXmm dst, X86pHostXmm src) {
  put(e, 0xF3u);
  rex(e, 0, (X86pHostReg)dst, (X86pHostReg)src);
  put(e, 0x0Fu);
  put(e, 0x10u);
  modrm_reg(e, (X86pHostReg)dst, (X86pHostReg)src);
}

void x86p_emit_shufps(X86pEmit *e, X86pHostXmm dst, X86pHostXmm src, uint8_t imm) {
  rex(e, 0, (X86pHostReg)dst, (X86pHostReg)src);
  put(e, 0x0Fu);
  put(e, 0xC6u);
  modrm_reg(e, (X86pHostReg)dst, (X86pHostReg)src);
  put(e, imm);
}

void x86p_emit_sse_m(X86pEmit *e, uint8_t prefix, uint8_t op, X86pHostXmm reg, X86pHostMem m) {
  if (prefix != 0u) {
    put(e, prefix);
  }
  rex_m(e, 0, (X86pHostReg)reg, &m);
  put(e, 0x0Fu);
  put(e, op);
  modrm_m(e, (X86pHostReg)reg, &m);
}

void x86p_emit_sse_rr(X86pEmit *e, uint8_t prefix, uint8_t op, uint8_t reg, X86pHostXmm rm, int has_imm, uint8_t imm) {
  if (prefix != 0u) {
    put(e, prefix);
  }
  rex(e, 0, (X86pHostReg)reg, (X86pHostReg)rm);
  put(e, 0x0Fu);
  put(e, op);
  modrm_reg(e, (X86pHostReg)reg, (X86pHostReg)rm);
  if (has_imm) {
    put(e, imm);
  }
}

/* 66 0F 6E /r. */
void x86p_emit_movd_xmm_r32(X86pEmit *e, X86pHostXmm dst, X86pHostReg src) {
  put(e, 0x66u);
  rex(e, 0, (X86pHostReg)dst, src);
  put(e, 0x0Fu);
  put(e, 0x6Eu);
  modrm_reg(e, (X86pHostReg)dst, src);
}

void x86p_emit_test_r32_r32(X86pEmit *e, X86pHostReg a, X86pHostReg b) {
  rex(e, 0, b, a);
  put(e, 0x85u);
  modrm_reg(e, b, a);
}

/* F7 /0 id. */
void x86p_emit_test_r32_imm32(X86pEmit *e, X86pHostReg a, uint32_t imm) {
  rex(e, 0, kX64Rax, a);
  put(e, 0xF7u);
  put(e, (uint8_t)(0xC0u | ((unsigned)a & 7u)));
  put32(e, imm);
}

void x86p_emit_bit_scan_r32_r32(X86pEmit *e, int reverse, X86pHostReg dst, X86pHostReg src) {
  rex(e, 0, dst, src);
  put(e, 0x0Fu);
  put(e, reverse ? 0xBDu : 0xBCu);
  modrm_reg(e, dst, src);
}

void x86p_emit_cmovcc_r32_r32(X86pEmit *e, unsigned cc, X86pHostReg dst, X86pHostReg src) {
  rex(e, 0, dst, src);
  put(e, 0x0Fu);
  put(e, (uint8_t)(0x40u + (cc & 0xFu)));
  modrm_reg(e, dst, src);
}

void x86p_emit_alu_r32_mem(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, X86pHostReg base, int32_t disp) {
  /* The r32, r/m32 direction is opcode = op*8 + 3, one above the r/m32, r32
     form. Getting the two the wrong way round assembles cleanly and computes
     the operation backwards. */
  rex(e, 0, dst, base);
  put(e, (uint8_t)(((unsigned)op << 3) | 3u));
  modrm_mem(e, dst, base, disp);
}

void x86p_emit_alu_r64_mem(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, X86pHostReg base, int32_t disp) {
  rex(e, 1, dst, base);
  put(e, (uint8_t)(((unsigned)op << 3) | 3u));
  modrm_mem(e, dst, base, disp);
}

void x86p_emit_setcc_r8(X86pEmit *e, unsigned cc, X86pHostReg dst) {
  if ((unsigned)dst > (unsigned)kX64Rbx) {
    /* Refused rather than emitted wrongly: see the header. Marking the buffer
       overflowed makes the block discarded instead of silently misbehaving. */
    e->overflow = 1;
    return;
  }
  put(e, 0x0Fu);
  put(e, (uint8_t)(0x90u + (cc & 0xFu)));
  put(e, (uint8_t)(0xC0u | ((unsigned)dst & 7u))); /* /0, mod=11 */
}

void x86p_emit_store8_reg_m(X86pEmit *e, X86pHostMem m, X86pHostReg src) {
  if ((unsigned)src > (unsigned)kX64Rbx) {
    e->overflow = 1;
    return;
  }
  rex_m(e, 0, src, &m);
  put(e, 0x88u);
  modrm_m(e, src, &m);
}

void x86p_emit_store8_reg(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src) {
  x86p_emit_store8_reg_m(e, x86p_host_mem(base, disp), src);
}

void x86p_emit_load8_zx_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m) {
  rex_m(e, 0, dst, &m);
  put(e, 0x0Fu);
  put(e, 0xB6u);
  modrm_m(e, dst, &m);
}

void x86p_emit_load8_zx(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp) {
  x86p_emit_load8_zx_m(e, dst, x86p_host_mem(base, disp));
}

/*
 * 16-bit forms.
 *
 * The 0x66 operand-size prefix comes BEFORE any REX byte -- REX must be the
 * last prefix before the opcode, and a 0x66 placed after it is not a prefix at
 * all but a different instruction. That ordering is the whole trap in these
 * three, and it assembles cleanly either way.
 */
void x86p_emit_load16_zx_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m) {
  /* movzx r32, r/m16 -- the destination's upper bits are CLEARED, which is what
     makes it safe to store the low 16 back without carrying stale bits. */
  rex_m(e, 0, dst, &m);
  put(e, 0x0Fu);
  put(e, 0xB7u);
  modrm_m(e, dst, &m);
}

void x86p_emit_load16_zx(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp) {
  x86p_emit_load16_zx_m(e, dst, x86p_host_mem(base, disp));
}

void x86p_emit_store16_reg_m(X86pEmit *e, X86pHostMem m, X86pHostReg src) {
  put(e, 0x66u);
  rex_m(e, 0, src, &m);
  put(e, 0x89u);
  modrm_m(e, src, &m);
}

void x86p_emit_store16_reg(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src) {
  x86p_emit_store16_reg_m(e, x86p_host_mem(base, disp), src);
}

void x86p_emit_store16_imm_m(X86pEmit *e, X86pHostMem m, uint16_t imm) {
  put(e, 0x66u);
  rex_m(e, 0, kX64Rax, &m);
  put(e, 0xC7u);
  modrm_m(e, kX64Rax, &m); /* /0 */
  put(e, (uint8_t)(imm & 0xFFu));
  put(e, (uint8_t)((imm >> 8) & 0xFFu));
}

void x86p_emit_store16_imm(X86pEmit *e, X86pHostReg base, int32_t disp, uint16_t imm) {
  x86p_emit_store16_imm_m(e, x86p_host_mem(base, disp), imm);
}

void x86p_emit_alu_r64_imm8(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, int8_t imm) {
  /* REX.W 83 /op ib -- the sign-extended-imm8 form, which is all a stack
     adjustment (sub rsp, 16 / add rsp, 16) ever needs. */
  rex(e, 1, kX64Rax, dst);
  put(e, 0x83u);
  put(e, (uint8_t)(0xC0u | (((unsigned)op & 7u) << 3) | ((unsigned)dst & 7u)));
  put(e, (uint8_t)imm);
}

void x86p_emit_or_m16_imm16(X86pEmit *e, X86pHostReg base, int32_t disp, uint16_t imm) {
  /* 66 81 /1 iw -- OR of a 16-bit memory field with an immediate, for setting
     the x87 status-word fault bits without a read/modify/write in registers. */
  put(e, 0x66u);
  rex(e, 0, kX64Rax, base);
  put(e, 0x81u);
  modrm_mem(e, (X86pHostReg)1, base, disp); /* /1 = OR */
  put(e, (uint8_t)(imm & 0xFFu));
  put(e, (uint8_t)((imm >> 8) & 0xFFu));
}

void x86p_emit_x87_m(X86pEmit *e, uint8_t opcode, unsigned digit, X86pHostReg base, int32_t disp) {
  /* An x87 instruction with a memory operand: one escape opcode (D8..DF) then a
     ModRM whose reg field is the opcode extension. REX.B is still needed when
     the base is r8..r15 (the JIT's host-pointer register is r11). x87 has no
     REX.W form, so W stays 0. */
  rex(e, 0, kX64Rax, base);
  put(e, opcode);
  modrm_mem(e, (X86pHostReg)(digit & 7u), base, disp);
}

void x86p_emit_x87_reg(X86pEmit *e, uint8_t opcode, uint8_t modrm) {
  /* The register-to-register x87 forms are a fixed opcode and a fixed ModRM
     byte (e.g. FLD ST(i) is D9 C0+i). No operands to encode -- the caller has
     the byte from the manual. */
  put(e, opcode);
  put(e, modrm);
}

static X86pEmitSite make_site(X86pEmit *e) {
  X86pEmitSite s;
  s.at = e->len;
  put32(e, 0u); /* placeholder */
  s.end = e->len;
  e->sites_made++;
  return s;
}

X86pEmitSite x86p_emit_jcc_rel32(X86pEmit *e, unsigned cc) {
  put(e, 0x0Fu);
  put(e, (uint8_t)(0x80u + (cc & 0xFu)));
  return make_site(e);
}

X86pEmitSite x86p_emit_jmp_rel32(X86pEmit *e) {
  put(e, 0xE9u);
  return make_site(e);
}

X86pEmitSite x86p_emit_call_rel32(X86pEmit *e) {
  e->calls++;
  put(e, 0xE8u);
  return make_site(e);
}

void x86p_emit_bind(X86pEmit *e, X86pEmitSite site) {
  if (!e) {
    return;
  }
  x86p_emit_bind_to(e, site, e->len);
}

void x86p_emit_bind_to(X86pEmit *e, X86pEmitSite site, size_t target) {
  long long rel;
  if (!e) {
    return;
  }
  e->sites_bound++;
  if (e->overflow || site.at + 4u > e->len) {
    /* The jump itself did not fit, so there is nothing to patch. The buffer is
       already marked overflowed and the block will be discarded. */
    return;
  }
  rel = (long long)target - (long long)site.end;
  e->buf[site.at + 0u] = (uint8_t)((unsigned long long)rel & 0xFFu);
  e->buf[site.at + 1u] = (uint8_t)(((unsigned long long)rel >> 8) & 0xFFu);
  e->buf[site.at + 2u] = (uint8_t)(((unsigned long long)rel >> 16) & 0xFFu);
  e->buf[site.at + 3u] = (uint8_t)(((unsigned long long)rel >> 24) & 0xFFu);
}

int x86p_emit_sites_bound(const X86pEmit *e) {
  return e && e->sites_made == e->sites_bound;
}

/* ---- structure --------------------------------------------------------- */

void x86p_emit_push_r64(X86pEmit *e, X86pHostReg r) {
  /* PUSH/POP default to 64-bit operand size, so no REX.W -- but a high
     register still needs REX.B. */
  if ((unsigned)r >= 8u) {
    put(e, 0x41u);
  }
  put(e, (uint8_t)(0x50u + ((unsigned)r & 7u)));
}

void x86p_emit_pop_r64(X86pEmit *e, X86pHostReg r) {
  if ((unsigned)r >= 8u) {
    put(e, 0x41u);
  }
  put(e, (uint8_t)(0x58u + ((unsigned)r & 7u)));
}

void x86p_emit_ret(X86pEmit *e) {
  put(e, 0xC3u);
}

void x86p_emit_call_r64(X86pEmit *e, X86pHostReg target) {
  /* No REX.W: CALL r/m64 is already 64-bit in long mode, but a high register
     still needs REX.B. */
  e->calls++;
  if ((unsigned)target >= 8u) {
    put(e, 0x41u);
  }
  put(e, 0xFFu);
  put(e, (uint8_t)(0xD0u | ((unsigned)target & 7u))); /* /2 */
}

void x86p_emit_dec_m64(X86pEmit *e, X86pHostReg base, int32_t disp) {
  /* REX.W FF /1 */
  rex(e, 1, kX64Rax, base);
  put(e, 0xFFu);
  modrm_mem(e, (X86pHostReg)1, base, disp);
}

void x86p_emit_inc_m64(X86pEmit *e, X86pHostReg base, int32_t disp) {
  /* REX.W FF /0 */
  rex(e, 1, kX64Rax, base);
  put(e, 0xFFu);
  modrm_mem(e, (X86pHostReg)0, base, disp);
}

void x86p_emit_cmp_m32_imm32(X86pEmit *e, X86pHostReg base, int32_t disp, uint32_t imm) {
  /* 81 /7 id */
  rex(e, 0, kX64Rax, base);
  put(e, 0x81u);
  modrm_mem(e, (X86pHostReg)7, base, disp);
  put32(e, imm);
}

void x86p_emit_jmp_m64(X86pEmit *e, X86pHostReg base, int32_t disp) {
  /* FF /4, already 64-bit in long mode; REX only for a high base. */
  rex(e, 0, kX64Rax, base);
  put(e, 0xFFu);
  modrm_mem(e, (X86pHostReg)4, base, disp);
}

void x86p_emit_jmp_r64(X86pEmit *e, X86pHostReg target) {
  /* FF /4, already 64-bit in long mode; REX.B only for a high register. */
  if ((unsigned)target >= 8u) {
    put(e, 0x41u);
  }
  put(e, 0xFFu);
  put(e, (uint8_t)(0xE0u | ((unsigned)target & 7u)));
}

void x86p_emit_byte(X86pEmit *e, uint8_t b) {
  put(e, b);
}
