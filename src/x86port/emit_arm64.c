/*
 * emit_arm64.c -- the AArch64 encoder. See emit_arm64.h for the contract.
 *
 * Every instruction here is one fixed 32-bit little-endian word, so unlike
 * emit_x64.c there is no variable-length prefix puzzle -- the risk here is a
 * wrong field width or an immediate that silently does not fit. Encodings
 * are built from the documented AArch64 bit layouts and cross-checked against
 * known-good disassembly of the same instruction (noted at each base
 * constant) rather than trusted from memory alone.
 */
#include "emit_arm64.h"

#include "emit_arm64_vector.h"

#include <string.h>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

void x86p_a64_emit_init(X86pA64Emit *e, void *buf, size_t cap) {
  e->buf = (uint8_t *)buf;
  e->cap = buf ? cap : 0u;
  e->len = 0;
  /* A null buffer is overflowed from the start rather than a special case
     every emit has to remember to test (matches emit_x64.c's discipline). */
  e->overflow = buf ? 0 : 1;
  e->sites_made = 0;
  e->sites_bound = 0;
  e->fwd_at = SIZE_MAX;
  e->fwd_disp = 0;
  e->fwd_base = kA64X0;
  x86p_a64_emit_forget_bases(e);
  e->fwd_src = kA64X0;
  memset(&e->window, 0, sizeof e->window);
  memset(&e->vectors, 0, sizeof e->vectors);
}

int x86p_a64_emit_ok(const X86pA64Emit *e) {
  return !e->overflow;
}

static void put32(X86pA64Emit *e, uint32_t word) {
  if (e->overflow || e->len + 4 > e->cap) {
    e->overflow = 1;
    return;
  }
  memcpy(e->buf + e->len, &word, 4);
  e->len += 4;
}

/* ---- moves ----------------------------------------------------------------- */

/* MOVZ/MOVK/MOVN, "move wide immediate": sf|opc(2)|100101|hw(2)|imm16|Rd. */
static void move_wide(X86pA64Emit *e, int sf, unsigned opc, unsigned hw, uint16_t imm16, X86pA64Reg rd) {
  uint32_t word = ((uint32_t)sf << 31) | ((uint32_t)opc << 29) | (0x25u << 23) | ((uint32_t)hw << 21) |
                  ((uint32_t)imm16 << 5) | (uint32_t)rd;
  put32(e, word);
}

void x86p_a64_emit_mov_w_imm32(X86pA64Emit *e, X86pA64Reg dst, uint32_t imm) {
  uint16_t lo = (uint16_t)(imm & 0xFFFFu);
  uint16_t hi = (uint16_t)((imm >> 16) & 0xFFFFu);
  if (hi == 0) {
    move_wide(e, 0, 2u /* MOVZ */, 0, lo, dst);
    return;
  }
  if (lo == 0) {
    move_wide(e, 0, 2u, 1, hi, dst);
    return;
  }
  move_wide(e, 0, 2u, 0, lo, dst);
  move_wide(e, 0, 3u /* MOVK */, 1, hi, dst);
}

void x86p_a64_emit_mov_x_imm64(X86pA64Emit *e, X86pA64Reg dst, uint64_t imm) {
  uint16_t chunk[4];
  int i;
  int wrote = 0;
  chunk[0] = (uint16_t)(imm & 0xFFFFu);
  chunk[1] = (uint16_t)((imm >> 16) & 0xFFFFu);
  chunk[2] = (uint16_t)((imm >> 32) & 0xFFFFu);
  chunk[3] = (uint16_t)((imm >> 48) & 0xFFFFu);
  for (i = 0; i < 4; i++) {
    if (chunk[i] == 0 && !(i == 3 && !wrote) && !(imm == 0 && i == 0)) {
      continue;
    }
    if (!wrote) {
      move_wide(e, 1, 2u, (unsigned)i, chunk[i], dst);
      wrote = 1;
    } else {
      move_wide(e, 1, 3u, (unsigned)i, chunk[i], dst);
    }
  }
  if (!wrote) {
    /* imm == 0: MOVZ dst, #0 */
    move_wide(e, 1, 2u, 0, 0, dst);
  }
}

void x86p_a64_emit_mov_x_imm64_fixed(X86pA64Emit *e, X86pA64Reg dst, uint64_t imm) {
  unsigned i;
  move_wide(e, 1, 2u, 0u, (uint16_t)(imm & 0xFFFFu), dst);
  for (i = 1u; i < 4u; i++) {
    move_wide(e, 1, 3u, i, (uint16_t)((imm >> (16u * i)) & 0xFFFFu), dst);
  }
}

/* MOV (register) is the ORR-with-zero-register alias: logical (shifted
   register), opc=01 (ORR), N=0, shift=0, Rn=31 (XZR/WZR -- valid here since
   this position is never SP). */
static void orr_shifted_reg(X86pA64Emit *e, int sf, unsigned opc, X86pA64Reg rd, X86pA64Reg rn, X86pA64Reg rm) {
  uint32_t word =
      ((uint32_t)sf << 31) | (opc << 29) | (0x0Au << 24) | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
  put32(e, word);
}

void x86p_a64_emit_mov_x_x(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src) {
  orr_shifted_reg(e, 1, 1u, dst, (X86pA64Reg)31, src);
}

void x86p_a64_emit_mov_w_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src) {
  orr_shifted_reg(e, 0, 1u, dst, (X86pA64Reg)31, src);
}

/* ---- loads and stores -------------------------------------------------------- */

/*
 * The scaled-unsigned-offset immediate class covers base+[0, 4095*size]. A
 * displacement outside that (negative, or a struct that has grown past the
 * range) falls back to materialising the full address in the encoder's
 * reserved scratch register (X8, never a role register -- see
 * jit_arm64_internal.h) and loading/storing at [X8, #0].
 */
#define A64_SCRATCH kA64X8

static int fits_scaled_unsigned(int32_t disp, int size_bytes, uint32_t *out_imm) {
  if (disp < 0) {
    return 0;
  }
  if ((disp % size_bytes) != 0) {
    return 0;
  }
  {
    uint32_t scaled = (uint32_t)disp / (uint32_t)size_bytes;
    if (scaled > 4095u) {
      return 0;
    }
    *out_imm = scaled;
    return 1;
  }
}

static void
add_sub_imm(X86pA64Emit *e, int sf, int is_sub, X86pA64Reg rd, X86pA64Reg rn, uint32_t imm12, unsigned shift12) {
  uint32_t word = ((uint32_t)sf << 31) | ((uint32_t)(is_sub ? 1 : 0) << 30) | (0u << 29) | (0x22u << 23) |
                  ((uint32_t)shift12 << 22) | ((imm12 & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
  put32(e, word);
}

/* x(dst) = x(base) + disp, for any 32-bit signed disp. Small magnitudes use
   one or two ADD/SUB-immediate instructions (imm12, optionally <<12); a
   value that needs more precision than that is materialised as a 64-bit
   immediate (sign-extended) and added as a register. */
static void materialize_address(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp) {
  uint32_t mag;
  int neg;
  if (disp == 0) {
    /*
     * NOT x86p_a64_emit_mov_x_x (ORR dst,XZR,base): ORR's register field
     * treats 31 as XZR unconditionally, so "mov dst,SP" via that alias
     * silently produces dst=0 instead of the stack pointer -- SP's dual
     * identity (kA64Reg's own header comment) applies to a load/store base
     * or an ADD/SUB immediate operand, NOT to a plain register-register ALU
     * instruction. ADD dst,base,#0 is the one instruction class that reads
     * 31 as SP here, so it is the only correct way to copy a possibly-SP
     * base with zero displacement. Measured: every `lea64(dst, kA64Sp, 0)`
     * call (the x87 backend's scratch-slot address, its only SP-based
     * caller) silently materialized dst=0 and corrupted every long-double
     * marshaled through it, with no compile-time or encoder-test signal --
     * task 2's bitfield-decoder suite checked each instruction's bit layout
     * in isolation, never this address-of-SP case at runtime.
     */
    add_sub_imm(e, 1, 0, dst, base, 0u, 0);
    return;
  }
  neg = disp < 0;
  mag = neg ? (uint32_t)(-(int64_t)disp) : (uint32_t)disp;
  if (mag <= 0xFFFu) {
    add_sub_imm(e, 1, neg, dst, base, mag, 0);
    return;
  }
  if ((mag & 0xFFFu) == 0 && (mag >> 12) <= 0xFFFu) {
    add_sub_imm(e, 1, neg, dst, base, mag >> 12, 1);
    return;
  }
  x86p_a64_emit_mov_x_imm64(e, A64_SCRATCH == dst ? kA64X9 : A64_SCRATCH, (uint64_t)(int64_t)disp);
  {
    X86pA64Reg tmp = (A64_SCRATCH == dst) ? kA64X9 : A64_SCRATCH;
    /* x(dst) = x(base) + x(tmp), 64-bit shifted-register ADD. */
    uint32_t word = (1u << 31) | (0u << 30) | (0u << 29) | (0x0Bu << 24) | ((uint32_t)tmp << 16) |
                    ((uint32_t)base << 5) | (uint32_t)dst;
    put32(e, word);
  }
}

static void
ldst_unsigned(X86pA64Emit *e, uint32_t base_word, X86pA64Reg rt, X86pA64Reg rn, int32_t disp, int size_bytes) {
  uint32_t imm;
  if (fits_scaled_unsigned(disp, size_bytes, &imm)) {
    put32(e, base_word | (imm << 10) | ((uint32_t)rn << 5) | (uint32_t)rt);
    return;
  }
  if (disp >= -256 && disp <= 255) {
    /* The unscaled form (LDUR, STUR): bit 24 clear, imm9 in bits 20:12. */
    put32(e, (base_word & ~0x01000000u) | (((uint32_t)disp & 0x1FFu) << 12) | ((uint32_t)rn << 5) | (uint32_t)rt);
    return;
  }
  materialize_address(e, A64_SCRATCH, rn, disp);
  put32(e, base_word | (0u << 10) | ((uint32_t)A64_SCRATCH << 5) | (uint32_t)rt);
}

/* Base words, verified against known disassembly (e.g. `ldr w0,[x0]` =
   0xB9400000, `str x0,[x0]` = 0xF9000000). */
#define LDR_W_BASE 0xB9400000u
#define STR_W_BASE 0xB9000000u
#define LDR_X_BASE 0xF9400000u
#define STR_X_BASE 0xF9000000u
#define LDRB_BASE 0x39400000u
#define STRB_BASE 0x39000000u
#define LDRH_BASE 0x79400000u
#define STRH_BASE 0x79000000u

/* ---- the register window (emit_arm64.h) */

int x86p_a64_emit_in_window(const X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint32_t size) {
  const int64_t at = (int64_t)disp - e->window.disp;
  return e->window.on && base == e->window.base && at < 32 && at + (int64_t)size > 0;
}

/* The host register holding the `size`-byte field and its lowest bit, or 0. */
static int window_field(X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint32_t size, X86pA64Reg *host, unsigned *lsb) {
  uint32_t at;
  if (!x86p_a64_emit_in_window(e, base, disp, size)) {
    return 0;
  }
  at = (uint32_t)(disp - e->window.disp);
  if (disp < e->window.disp || at % 4u + size > 4u) {
    e->overflow = 1; /* not one register's field */
  }
  *host = e->window.host[(at / 4u) & 7u];
  *lsb = (at % 4u) * 8u;
  return 1;
}

static void window_read(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg host, unsigned lsb, uint32_t size) {
  if (size == 4u) {
    if (dst != host) {
      x86p_a64_emit_mov_w_w(e, dst, host);
    }
    return;
  }
  x86p_a64_emit_ubfx_w(e, dst, host, lsb, size * 8u);
}

static void window_write(X86pA64Emit *e, X86pA64Reg host, unsigned lsb, uint32_t size, X86pA64Reg src) {
  if (size == 4u) {
    if (src != host) {
      x86p_a64_emit_mov_w_w(e, host, src);
    }
    return;
  }
  x86p_a64_emit_bfi_w(e, host, src, lsb, size * 8u);
}

static void pairs(X86pA64Emit *e, uint32_t word) {
  unsigned i;
  for (i = 0; i < 8u; i += 2u) {
    const int32_t disp = e->window.disp + (int32_t)(i * 4u);
    if (!e->window.on || disp % 4 != 0 || disp < -256 || disp > 252) {
      e->overflow = 1;
      return;
    }
    put32(e,
          word | (((uint32_t)(disp / 4) & 0x7Fu) << 15) | ((uint32_t)e->window.host[i + 1u] << 10) |
              ((uint32_t)e->window.base << 5) | (uint32_t)e->window.host[i]);
  }
}

void x86p_a64_emit_window_store(X86pA64Emit *e) {
  pairs(e, 0x29000000u); /* STP Wt, Wt2, [Xn, #imm] */
}

X86pA64Reg x86p_a64_emit_base(X86pA64Emit *e, unsigned word, int *held) {
  X86pA64Bases *b = &e->bases;
  unsigned i;
  for (i = 0; i < 2u; i++) {
    if (b->word[i] == (int8_t)word) {
      *held = 1;
      b->oldest = (uint8_t)(1u - i);
      return i ? kA64X17 : kA64X16;
    }
  }
  i = b->word[0] < 0 ? 0u : b->word[1] < 0 ? 1u : b->oldest;
  *held = 0;
  b->word[i] = (int8_t)word;
  b->oldest = (uint8_t)(1u - i);
  return i ? kA64X17 : kA64X16;
}

void x86p_a64_emit_forget_bases(X86pA64Emit *e) {
  e->bases.word[0] = -1;
  e->bases.word[1] = -1;
}

int x86p_a64_emit_bases_held(const X86pA64Emit *e) {
  return e->bases.word[0] >= 0 || e->bases.word[1] >= 0;
}

void x86p_a64_emit_window_load(X86pA64Emit *e) {
  x86p_a64_emit_forget_bases(e);
  pairs(e, 0x29400000u); /* LDP Wt, Wt2, [Xn, #imm] */
}

void x86p_a64_emit_window_wrote(X86pA64Emit *e, unsigned word) {
  if (e->bases.word[0] == (int8_t)(word & 7u)) {
    e->bases.word[0] = -1;
  }
  if (e->bases.word[1] == (int8_t)(word & 7u)) {
    e->bases.word[1] = -1;
  }
  if (e->window.on && e->window.through) {
    ldst_unsigned(e, STR_W_BASE, e->window.host[word & 7u], e->window.base, e->window.disp + (int32_t)(word * 4u), 4);
  }
}

static void load(X86pA64Emit *e, uint32_t word, X86pA64Reg dst, X86pA64Reg base, int32_t disp, uint32_t size) {
  X86pA64Reg host;
  unsigned lsb;
  if (window_field(e, base, disp, size, &host, &lsb)) {
    window_read(e, dst, host, lsb, size);
    return;
  }
  ldst_unsigned(e, word, dst, base, disp, (int)size);
}

/* Returns 1 when the value went to memory at [base + disp]. */
static int store(X86pA64Emit *e, uint32_t word, X86pA64Reg base, int32_t disp, X86pA64Reg src, uint32_t size) {
  X86pA64Reg host;
  unsigned lsb;
  if (window_field(e, base, disp, size, &host, &lsb)) {
    window_write(e, host, lsb, size, src);
    x86p_a64_emit_window_wrote(e, (unsigned)(disp - e->window.disp) / 4u);
    return 0;
  }
  ldst_unsigned(e, word, src, base, disp, (int)size);
  return 1;
}

void x86p_a64_emit_load32(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp) {
  if (e->len == e->fwd_at && base == e->fwd_base && disp == e->fwd_disp) {
    if (dst != e->fwd_src) {
      x86p_a64_emit_mov_w_w(e, dst, e->fwd_src);
    }
    return;
  }
  load(e, LDR_W_BASE, dst, base, disp, 4u);
}
void x86p_a64_emit_store32(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src) {
  if (!store(e, STR_W_BASE, base, disp, src, 4u)) {
    return;
  }
  e->fwd_at = e->len;
  e->fwd_disp = disp;
  e->fwd_base = base;
  e->fwd_src = src;
}
void x86p_a64_emit_store_pair32(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg a, X86pA64Reg b) {
  /* STP Wa, Wb, [Xn, #disp] (signed offset) -- base 0x29000000, imm7 = disp/4. */
  if (disp % 4 != 0 || disp < -256 || disp > 252 || x86p_a64_emit_in_window(e, base, disp, 8u)) {
    x86p_a64_emit_store32(e, base, disp, a);
    x86p_a64_emit_store32(e, base, disp + 4, b);
    return;
  }
  put32(e,
        0x29000000u | (((uint32_t)(disp / 4) & 0x7Fu) << 15) | ((uint32_t)b << 10) | ((uint32_t)base << 5) |
            (uint32_t)a);
}
void x86p_a64_emit_load64(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp) {
  load(e, LDR_X_BASE, dst, base, disp, 8u);
}
void x86p_a64_emit_store64(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src) {
  (void)store(e, STR_X_BASE, base, disp, src, 8u);
}
void x86p_a64_emit_load8_zx(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp) {
  load(e, LDRB_BASE, dst, base, disp, 1u);
}
void x86p_a64_emit_store8_reg(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src) {
  (void)store(e, STRB_BASE, base, disp, src, 1u);
}
void x86p_a64_emit_load16_zx(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp) {
  load(e, LDRH_BASE, dst, base, disp, 2u);
}
void x86p_a64_emit_store16_reg(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src) {
  (void)store(e, STRH_BASE, base, disp, src, 2u);
}

/* Register offset, option UXTW, no shift; the size is bits 31:30. */
static void at_offset(X86pA64Emit *e, uint32_t word, int size, X86pA64Reg rt, X86pA64Reg base, X86pA64Reg offset) {
  const uint32_t bits = size == 1 ? 0u : size == 2 ? 1u : 2u;
  put32(e, word | (bits << 30) | ((uint32_t)offset << 16) | ((uint32_t)base << 5) | (uint32_t)rt);
}
void x86p_a64_emit_load_at(X86pA64Emit *e, int size, X86pA64Reg dst, X86pA64Reg base, X86pA64Reg offset) {
  at_offset(e, 0x38604800u, size, dst, base, offset);
}
void x86p_a64_emit_store_at(X86pA64Emit *e, int size, X86pA64Reg base, X86pA64Reg offset, X86pA64Reg src) {
  at_offset(e, 0x38204800u, size, src, base, offset);
}

/* The ordered forms, the size in bits 31:30, Rn and Rt in 9:0; the last two
   take a signed offset in 20:12, where LDUR and STUR have it. */
#define A64_LDAPRB 0x38BFC000u
#define A64_LDARB 0x08DFFC00u
#define A64_STLRB 0x089FFC00u
#define A64_LDAPURB 0x19400000u
#define A64_STLURB 0x19000000u

static int host_has(unsigned bit) {
#if defined(__aarch64__) && defined(__linux__)
  return (getauxval(AT_HWCAP) >> bit) & 1u;
#elif defined(__aarch64__) && defined(__APPLE__)
  (void)bit;
  return 1; /* every Apple Silicon Mac has both */
#else
  (void)bit;
  return 0;
#endif
}
#define HOST_LDAPR 15u  /* HWCAP_LRCPC */
#define HOST_LDAPUR 26u /* HWCAP_ILRCPC */

int x86p_a64_ordered_takes(int32_t disp) {
  return disp == 0 || (disp >= -256 && disp <= 255 && host_has(HOST_LDAPUR));
}

static void
ordered(X86pA64Emit *e, uint32_t word, uint32_t offset_word, int size, X86pA64Reg rt, X86pA64Reg at, int32_t disp) {
  const uint32_t offset = disp == 0 ? 0u : ((uint32_t)disp & 0x1FFu) << 12;
  put32(e,
        (disp == 0 ? word : offset_word) | offset |
            ((size == 1   ? 0u
              : size == 2 ? 1u
                          : 2u)
             << 30) |
            ((uint32_t)at << 5) | (uint32_t)rt);
}
void x86p_a64_emit_load_ordered(X86pA64Emit *e, int size, X86pA64Reg dst, X86pA64Reg at, int32_t disp) {
  ordered(e, host_has(HOST_LDAPR) ? A64_LDAPRB : A64_LDARB, A64_LDAPURB, size, dst, at, disp);
}
void x86p_a64_emit_store_ordered(X86pA64Emit *e, int size, X86pA64Reg at, int32_t disp, X86pA64Reg src) {
  ordered(e, A64_STLRB, A64_STLURB, size, src, at, disp);
}
uint32_t x86p_a64_plain_access(uint32_t word) {
  const uint32_t form = word & 0x3FFFFC00u;
  const uint32_t operands = word & 0xC00003FFu;
  if (form == A64_LDAPRB || form == A64_LDARB) {
    return 0x38400000u | operands; /* LDUR */
  }
  if (form == A64_STLRB) {
    return 0x38000000u | operands; /* STUR */
  }
  switch (word & 0x3FE00C00u) {
  case A64_LDAPURB:
    return 0x38400000u | (word & 0xC01FF3FFu);
  case A64_STLURB:
    return 0x38000000u | (word & 0xC01FF3FFu);
  default:
    return 0u;
  }
}

void x86p_a64_emit_store8_imm(X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint8_t imm) {
  x86p_a64_emit_mov_w_imm32(e, kA64X9, imm);
  x86p_a64_emit_store8_reg(e, base, disp, kA64X9);
}
void x86p_a64_emit_store16_imm(X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint16_t imm) {
  x86p_a64_emit_mov_w_imm32(e, kA64X9, imm);
  x86p_a64_emit_store16_reg(e, base, disp, kA64X9);
}
void x86p_a64_emit_store32_imm(X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint32_t imm) {
  X86pA64Reg host;
  unsigned lsb;
  if (window_field(e, base, disp, 4u, &host, &lsb)) {
    x86p_a64_emit_mov_w_imm32(e, host, imm);
    x86p_a64_emit_window_wrote(e, (unsigned)(disp - e->window.disp) / 4u);
    return;
  }
  x86p_a64_emit_mov_w_imm32(e, kA64X9, imm);
  x86p_a64_emit_store32(e, base, disp, kA64X9);
}

void x86p_a64_emit_lea64(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp) {
  materialize_address(e, dst, base, disp);
}

/* ---- arithmetic ------------------------------------------------------------- */

/* <op> dst, a, b (shifted register, no shift): ADD/SUB have opcode 0x0B in
   bits 28:24 with bit 30 selecting SUB; AND/ORR/EOR have 0x0A with the
   logical opc in bits 30:29. */
static void alu_shifted_reg(X86pA64Emit *e, int sf, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b) {
  uint32_t head;
  switch (op) {
  case kA64Add:
    head = (0u << 30) | (0x0Bu << 24);
    break;
  case kA64Sub:
    head = (1u << 30) | (0x0Bu << 24);
    break;
  case kA64And:
    head = (0u << 29) | (0x0Au << 24);
    break;
  case kA64Orr:
    head = (1u << 29) | (0x0Au << 24);
    break;
  case kA64Eor:
  default:
    head = (2u << 29) | (0x0Au << 24);
    break;
  }
  put32(e, ((uint32_t)sf << 31) | head | ((uint32_t)b << 16) | ((uint32_t)a << 5) | (uint32_t)dst);
}

void x86p_a64_emit_alu_w_w(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg src) {
  alu_shifted_reg(e, 0, op, dst, dst, src);
}
void x86p_a64_emit_alu_x_x(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg src) {
  alu_shifted_reg(e, 1, op, dst, dst, src);
}
void x86p_a64_emit_mul_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b) {
  /* MADD Wd, Wn, Wm, WZR -- base 0x1B000000, Ra = 31 in bits 14:10. */
  put32(e, 0x1B000000u | ((uint32_t)b << 16) | (31u << 10) | ((uint32_t)a << 5) | (uint32_t)dst);
}
void x86p_a64_emit_alu_w_w_w(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b) {
  alu_shifted_reg(e, 0, op, dst, a, b);
}

/*
 * The bitmask immediate of AND/ORR/EOR: a run of ones, rotated, repeated in
 * elements of 2, 4, 8, 16 or 32 bits. `imms` holds the element size (its high
 * bits) and the run's length less one, `immr` the right rotation. All zeros and
 * all ones have no encoding.
 */
static int bitmask_immediate(uint32_t v, uint32_t *immr, uint32_t *imms) {
  unsigned size = 32u;
  unsigned ones = 0u;
  unsigned rotate;
  uint32_t mask;
  uint32_t element;
  if (v == 0u || v == 0xFFFFFFFFu) {
    return 0;
  }
  while (size > 2u) {
    const unsigned half = size / 2u;
    const uint32_t low = (1u << half) - 1u;
    if ((v & low) != ((v >> half) & low)) {
      break;
    }
    size = half;
  }
  mask = size == 32u ? 0xFFFFFFFFu : (1u << size) - 1u;
  element = v & mask;
  for (mask = element; mask; mask &= mask - 1u) {
    ones++;
  }
  /* The rotation that brings the run to the bottom, if it is one run. */
  for (rotate = 0u; rotate < size; rotate++) {
    const uint32_t run = ones == 32u ? 0xFFFFFFFFu : (1u << ones) - 1u;
    const uint32_t up = rotate == 0u ? run : (run >> rotate) | (run << (size - rotate));
    if ((size == 32u ? up : up & ((1u << size) - 1u)) == element) {
      *immr = rotate;
      *imms = ((~(size * 2u - 1u)) & 0x3Fu) | (ones - 1u);
      return 1;
    }
  }
  return 0;
}

int x86p_a64_emit_logic_w_imm(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg src, uint32_t imm) {
  const uint32_t opc = op == kA64And ? 0u : op == kA64Orr ? 1u : 2u;
  uint32_t immr;
  uint32_t imms;
  if (op == kA64Add || op == kA64Sub || !bitmask_immediate(imm, &immr, &imms)) {
    return 0;
  }
  put32(e, (opc << 29) | (0x24u << 23) | (immr << 16) | (imms << 10) | ((uint32_t)src << 5) | (uint32_t)dst);
  return 1;
}

int x86p_a64_emit_add_sub_w_imm(X86pA64Emit *e, int is_sub, X86pA64Reg dst, X86pA64Reg src, uint32_t imm) {
  /* In 32 bits, adding imm is subtracting its negation: a small negative
     displacement ([ebp-8]) is one SUB rather than a materialised constant. */
  const uint32_t negated = 0u - imm;
  if (imm > 0xFFFu && negated <= 0xFFFu) {
    imm = negated;
    is_sub = !is_sub;
  }
  if (imm <= 0xFFFu) {
    add_sub_imm(e, 0, is_sub, dst, src, imm, 0);
    return 1;
  }
  if ((imm & 0xFFFu) == 0 && (imm >> 12) <= 0xFFFu) {
    add_sub_imm(e, 0, is_sub, dst, src, imm >> 12, 1);
    return 1;
  }
  return 0;
}

void x86p_a64_emit_alu_w_imm(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, uint32_t imm) {
  if (op == kA64Add || op == kA64Sub) {
    if (x86p_a64_emit_add_sub_w_imm(e, op == kA64Sub, dst, dst, imm)) {
      return;
    }
    x86p_a64_emit_mov_w_imm32(e, kA64X9, imm);
    x86p_a64_emit_alu_w_w(e, op, dst, kA64X9);
    return;
  }
  if (x86p_a64_emit_logic_w_imm(e, op, dst, dst, imm)) {
    return;
  }
  if (op == kA64Eor && imm == 0xFFFFFFFFu) {
    /* Bitwise NOT: MVN dst, dst == ORN dst, XZR, dst (N=1 ORR variant). */
    put32(e, (1u << 29) | (0x0Au << 24) | (1u << 21) | ((uint32_t)dst << 16) | (31u << 5) | (uint32_t)dst);
    return;
  }
  x86p_a64_emit_mov_w_imm32(e, kA64X9, imm);
  x86p_a64_emit_alu_w_w(e, op, dst, kA64X9);
}

void x86p_a64_emit_alu_x_imm(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, uint32_t imm) {
  if (imm <= 0xFFFu) {
    add_sub_imm(e, 1, op == kA64Sub, dst, dst, imm, 0);
    return;
  }
  if ((imm & 0xFFFu) == 0 && (imm >> 12) <= 0xFFFu) {
    add_sub_imm(e, 1, op == kA64Sub, dst, dst, imm >> 12, 1);
    return;
  }
  x86p_a64_emit_mov_x_imm64(e, kA64X9, imm);
  x86p_a64_emit_alu_x_x(e, op, dst, kA64X9);
}

/* Bitfield move (UBFM/SBFM), used for LSL/ASR by immediate. */
static void bitfield(X86pA64Emit *e, unsigned opc, X86pA64Reg dst, X86pA64Reg src, unsigned immr, unsigned imms) {
  uint32_t word = (0u << 31) | (opc << 29) | (0x26u << 23) | (0u << 22) /* N */ | ((immr & 0x3Fu) << 16) |
                  ((imms & 0x3Fu) << 10) | ((uint32_t)src << 5) | (uint32_t)dst;
  put32(e, word);
}

void x86p_a64_emit_rev_w(X86pA64Emit *e, X86pA64Reg dst) {
  put32(e, 0x5AC00800u | ((uint32_t)dst << 5) | (uint32_t)dst);
}

void x86p_a64_emit_shl_w_imm(X86pA64Emit *e, X86pA64Reg dst, uint8_t count) {
  /* LSL Wd, Wn, #s == UBFM Wd, Wn, #(-s mod 32), #(31-s). */
  unsigned s = count & 31u;
  bitfield(e, 2u /* UBFM */, dst, dst, (32u - s) & 31u, 31u - s);
}

void x86p_a64_emit_shl_w_w_imm(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, uint8_t count) {
  unsigned s = count & 31u;
  if (s == 0u) {
    if (dst != src) {
      x86p_a64_emit_mov_w_w(e, dst, src);
    }
    return;
  }
  bitfield(e, 2u /* UBFM */, dst, src, (32u - s) & 31u, 31u - s);
}

void x86p_a64_emit_sar_w_imm(X86pA64Emit *e, X86pA64Reg dst, uint8_t count) {
  /* ASR Wd, Wn, #s == SBFM Wd, Wn, #s, #31. */
  unsigned s = count & 31u;
  bitfield(e, 0u /* SBFM */, dst, dst, s, 31u);
}

void x86p_a64_emit_lsr_w_imm(X86pA64Emit *e, X86pA64Reg dst, uint8_t count) {
  /* LSR Wd, Wn, #s == UBFM Wd, Wn, #s, #31. */
  bitfield(e, 2u /* UBFM */, dst, dst, count & 31u, 31u);
}

void x86p_a64_emit_add_x_x_x(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, X86pA64Reg offset) {
  /* ADD (shifted register), 64-bit, no shift. */
  put32(e, 0x8B000000u | ((uint32_t)offset << 16) | ((uint32_t)base << 5) | (uint32_t)dst);
}

void x86p_a64_emit_shift_w_w(X86pA64Emit *e, X86pA64Shift op, X86pA64Reg dst, X86pA64Reg src, X86pA64Reg count) {
  /* Data-processing (2 source), 32-bit: opcode 0b0010oo in bits 15:10. */
  put32(e, 0x1AC02000u | ((uint32_t)count << 16) | ((uint32_t)op << 10) | ((uint32_t)src << 5) | (uint32_t)dst);
}

void x86p_a64_emit_lsr_x_imm(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, uint8_t count) {
  /* LSR Xd, Xn, #s == UBFM Xd, Xn, #s, #63: sf and N set for 64 bits. */
  uint32_t word = (1u << 31) | (2u << 29) | (0x26u << 23) | (1u << 22) | (((uint32_t)count & 0x3Fu) << 16) |
                  (0x3Fu << 10) | ((uint32_t)src << 5) | (uint32_t)dst;
  put32(e, word);
}

void x86p_a64_emit_cmp_w_w(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b) {
  uint32_t word = (0u << 31) | (1u << 30) | (1u << 29) | (0x0Bu << 24) | ((uint32_t)b << 16) | ((uint32_t)a << 5) | 31u;
  put32(e, word);
}

/* CMN is the same shifted-register encoding with op=0: ADDS Wzr, Wa, Wb. Its
   NZCV is what x86 ADD writes, C included -- unlike SUBS, whose C is the
   complement of x86's borrow. */
void x86p_a64_emit_cmn_w_w(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b) {
  uint32_t word = (0u << 31) | (0u << 30) | (1u << 29) | (0x0Bu << 24) | ((uint32_t)b << 16) | ((uint32_t)a << 5) | 31u;
  put32(e, word);
}

void x86p_a64_emit_cmp_w_imm(X86pA64Emit *e, X86pA64Reg a, uint32_t imm) {
  if (imm <= 0xFFFu) {
    uint32_t word = (0u << 31) | (1u << 30) | (1u << 29) | (0x22u << 23) | (0u << 22) | ((imm & 0xFFFu) << 10) |
                    ((uint32_t)a << 5) | 31u;
    put32(e, word);
    return;
  }
  x86p_a64_emit_mov_w_imm32(e, kA64X9, imm);
  x86p_a64_emit_cmp_w_w(e, a, kA64X9);
}

void x86p_a64_emit_cmp_x_x(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b) {
  uint32_t word = (1u << 31) | (1u << 30) | (1u << 29) | (0x0Bu << 24) | ((uint32_t)b << 16) | ((uint32_t)a << 5) | 31u;
  put32(e, word);
}

void x86p_a64_emit_subs_x_imm(X86pA64Emit *e, X86pA64Reg dst, uint32_t imm) {
  if (imm > 0xFFFu) {
    e->overflow = 1; /* no caller needs more; refuse rather than encode a wrong immediate */
    return;
  }
  put32(e, (1u << 31) | (1u << 30) | (1u << 29) | (0x22u << 23) | (imm << 10) | ((uint32_t)dst << 5) | (uint32_t)dst);
}

void x86p_a64_emit_tst_w_w(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b) {
  uint32_t word = (0u << 31) | (3u << 29) | (0x0Au << 24) | ((uint32_t)b << 16) | ((uint32_t)a << 5) | 31u;
  put32(e, word);
}

/* Conditional select family: sf|op|S|11010100(0xD4 at bits28:21)|Rm|cond|
   op2|Rn|Rd. The fixed field sits at bits28:21, NOT bits31:24 -- it overlaps
   sf/op/S at the top and reaches one bit past where a naive top-byte-only
   placement would put it. */
#define A64_CSEL_BASE 0x1A800000u

void x86p_a64_emit_csel_w(X86pA64Emit *e, X86pA64Cond cc, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b) {
  uint32_t word = A64_CSEL_BASE | ((uint32_t)b << 16) | ((uint32_t)cc << 12) | (0u << 10) /* op2=00: CSEL */ |
                  ((uint32_t)a << 5) | (uint32_t)dst;
  put32(e, word);
}

void x86p_a64_emit_cset_w(X86pA64Emit *e, X86pA64Cond cc, X86pA64Reg dst) {
  /* CSET Wd, cc == CSINC Wd, WZR, WZR, invert(cc). */
  unsigned inv = (unsigned)cc ^ 1u;
  uint32_t word =
      A64_CSEL_BASE | (31u << 16) | (inv << 12) | (1u << 10) /* op2=01: CSINC */ | (31u << 5) | (uint32_t)dst;
  put32(e, word);
}

void x86p_a64_emit_alu_w_mem(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg base, int32_t disp) {
  x86p_a64_emit_load32(e, kA64X9, base, disp);
  x86p_a64_emit_alu_w_w(e, op, dst, kA64X9);
}

/* ---- floating point --------------------------------------------------------- */

/* ldr q(t), [x(n), #disp] -- SIMD&FP 128-bit, unsigned offset (scaled by 16).
   size(31:30)=00, opc(23:22)=11 selects the 128-bit (Q) variant of this
   otherwise-shared load/store-immediate class; base = 0x3DC00000. */
void x86p_a64_emit_load_q(X86pA64Emit *e, unsigned vreg, X86pA64Reg base, int32_t disp) {
  uint32_t imm;
  if (disp >= 0 && (disp % 16) == 0 && ((uint32_t)disp / 16u) <= 4095u) {
    imm = (uint32_t)disp / 16u;
    put32(e, 0x3DC00000u | (imm << 10) | ((uint32_t)base << 5) | vreg);
    return;
  }
  materialize_address(e, A64_SCRATCH, base, disp);
  put32(e, 0x3DC00000u | ((uint32_t)A64_SCRATCH << 5) | vreg);
}

void x86p_a64_emit_store_q(X86pA64Emit *e, X86pA64Reg base, int32_t disp, unsigned vreg) {
  uint32_t imm;
  if (disp >= 0 && (disp % 16) == 0 && ((uint32_t)disp / 16u) <= 4095u) {
    imm = (uint32_t)disp / 16u;
    put32(e, 0x3D800000u | (imm << 10) | ((uint32_t)base << 5) | vreg);
    return;
  }
  materialize_address(e, A64_SCRATCH, base, disp);
  put32(e, 0x3D800000u | ((uint32_t)A64_SCRATCH << 5) | vreg);
}

void x86p_a64_emit_mov_q_q(X86pA64Emit *e, unsigned vdst, unsigned vsrc) {
  /* ORR Vd.16B, Vn.16B, Vn.16B (the canonical 128-bit register-move idiom). */
  uint32_t word = 0x4EA01C00u | (vsrc << 16) | (vsrc << 5) | vdst;
  put32(e, word);
}

/* ---- scalar double arithmetic -------------------------------------------------
 * FP data-processing, type=01 (double). Base words from the ARM ARM encoding
 * tables, checked against `fadd d0,d0,d0` = 0x1E602800, `fcmp d0,d0` =
 * 0x1E602000, `fmov d0,x0` = 0x9E670000 and `ucvtf d0,x0` = 0x9E630000. */

void x86p_a64_emit_fop_d(X86pA64Emit *e, X86pA64FpOp op, unsigned dst, unsigned a, unsigned b) {
  /* opcode bits 15:12: FMUL 0000, FDIV 0001, FADD 0010, FSUB 0011. */
  const uint32_t opcode = op == kA64FMul ? 0u : op == kA64FDiv ? 1u : op == kA64FAdd ? 2u : 3u;
  put32(e, 0x1E600800u | (opcode << 12) | ((b & 31u) << 16) | ((a & 31u) << 5) | (dst & 31u));
}

void x86p_a64_emit_fneg_d(X86pA64Emit *e, unsigned dst, unsigned src) {
  put32(e, 0x1E614000u | ((src & 31u) << 5) | (dst & 31u));
}

void x86p_a64_emit_fcmp_d(X86pA64Emit *e, unsigned a, unsigned b) {
  put32(e, 0x1E602000u | ((b & 31u) << 16) | ((a & 31u) << 5));
}

void x86p_a64_emit_fmov_d_x(X86pA64Emit *e, unsigned dst, X86pA64Reg src) {
  put32(e, 0x9E670000u | ((uint32_t)src << 5) | (dst & 31u));
}

void x86p_a64_emit_fmov_x_d(X86pA64Emit *e, X86pA64Reg dst, unsigned src) {
  put32(e, 0x9E660000u | ((src & 31u) << 5) | (uint32_t)dst);
}

void x86p_a64_emit_fmov_d_d(X86pA64Emit *e, unsigned dst, unsigned src) {
  put32(e, 0x1E604000u | ((src & 31u) << 5) | (dst & 31u));
}

void x86p_a64_emit_fmov_d_zero(X86pA64Emit *e, unsigned dst) {
  /* FMOV Dd, XZR: register 31 in a general-register source is XZR here. */
  put32(e, 0x9E670000u | (31u << 5) | (dst & 31u));
}

void x86p_a64_emit_fmov_s_w(X86pA64Emit *e, unsigned dst, X86pA64Reg src) {
  put32(e, 0x1E270000u | ((uint32_t)src << 5) | (dst & 31u));
}

void x86p_a64_emit_fmov_w_s(X86pA64Emit *e, X86pA64Reg dst, unsigned src) {
  put32(e, 0x1E260000u | ((src & 31u) << 5) | (uint32_t)dst);
}

void x86p_a64_emit_fcvt_d_s(X86pA64Emit *e, unsigned dst, unsigned src) {
  put32(e, 0x1E22C000u | ((src & 31u) << 5) | (dst & 31u));
}

void x86p_a64_emit_fcvt_s_d(X86pA64Emit *e, unsigned dst, unsigned src) {
  put32(e, 0x1E624000u | ((src & 31u) << 5) | (dst & 31u));
}

void x86p_a64_emit_fabs_d(X86pA64Emit *e, unsigned dst, unsigned src) {
  put32(e, 0x1E60C000u | ((src & 31u) << 5) | (dst & 31u));
}
void x86p_a64_emit_fsqrt_d(X86pA64Emit *e, unsigned dst, unsigned src) {
  put32(e, 0x1E61C000u | ((src & 31u) << 5) | (dst & 31u));
}
void x86p_a64_emit_scvtf_d_w(X86pA64Emit *e, unsigned dst, X86pA64Reg src) {
  put32(e, 0x1E620000u | ((uint32_t)src << 5) | (dst & 31u));
}
void x86p_a64_emit_ucvtf_d_x(X86pA64Emit *e, unsigned dst, X86pA64Reg src) {
  put32(e, 0x9E630000u | ((uint32_t)src << 5) | (dst & 31u));
}

/* ---- bit fields ------------------------------------------------------------------
 * UBFM Wd (0x53000000) and UBFM Xd (sf=1, N=1: 0xD3400000), which UBFX and LSL
 * alias. A field that does not fit the register overflows the emitter rather
 * than encoding a different field. */

static void ubfm(X86pA64Emit *e, int sf, X86pA64Reg dst, X86pA64Reg src, unsigned immr, unsigned imms) {
  const uint32_t base = sf ? 0xD3400000u : 0x53000000u;
  put32(e, base | (immr << 16) | (imms << 10) | ((uint32_t)src << 5) | (uint32_t)dst);
}

void x86p_a64_emit_bfi_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned lsb, unsigned width) {
  /* BFI == BFM Wd, Wn, #(-lsb mod 32), #(width-1). */
  if (width == 0 || lsb + width > 32u) {
    e->overflow = 1;
    return;
  }
  bitfield(e, 1u /* BFM */, dst, src, (32u - lsb) & 31u, width - 1u);
}

void x86p_a64_emit_ubfx_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned lsb, unsigned width) {
  if (width == 0 || lsb + width > 32u) {
    e->overflow = 1;
    return;
  }
  ubfm(e, 0, dst, src, lsb, lsb + width - 1u);
}

void x86p_a64_emit_sbfx_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned lsb, unsigned width) {
  if (width == 0 || lsb + width > 32u) {
    e->overflow = 1;
    return;
  }
  bitfield(e, 0u /* SBFM */, dst, src, lsb, lsb + width - 1u);
}

void x86p_a64_emit_ubfx_x(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned lsb, unsigned width) {
  if (width == 0 || lsb + width > 64u) {
    e->overflow = 1;
    return;
  }
  ubfm(e, 1, dst, src, lsb, lsb + width - 1u);
}

void x86p_a64_emit_lsl_x_imm(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned count) {
  if (count == 0 || count > 63u) {
    e->overflow = 1;
    return;
  }
  ubfm(e, 1, dst, src, 64u - count, 63u - count);
}

void x86p_a64_emit_lsl_w_w_imm(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned count) {
  if (count == 0 || count > 31u) {
    e->overflow = 1;
    return;
  }
  ubfm(e, 0, dst, src, 32u - count, 31u - count);
}

/* ADD (0x0B000000) and ORR (0x2A000000) shifted register, LSL, sf in bit 31. */
static void alu_lsl(X86pA64Emit *e, int sf, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b, unsigned shift) {
  uint32_t base;
  if ((op != kA64Add && op != kA64Orr) || shift > (sf ? 63u : 31u)) {
    e->overflow = 1;
    return;
  }
  base = op == kA64Add ? 0x0B000000u : 0x2A000000u;
  put32(e, ((uint32_t)sf << 31) | base | ((uint32_t)b << 16) | (shift << 10) | ((uint32_t)a << 5) | (uint32_t)dst);
}

void x86p_a64_emit_alu_x_x_lsl(
    X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b, unsigned shift) {
  alu_lsl(e, 1, op, dst, a, b, shift);
}

void x86p_a64_emit_alu_w_w_lsl(
    X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b, unsigned shift) {
  alu_lsl(e, 0, op, dst, a, b, shift);
}

void x86p_a64_emit_eor_w_w_lsr(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b, unsigned shift) {
  /* EOR (shifted register), 32-bit, shift type LSR (01 in bits 23:22). */
  if (shift > 31u) {
    e->overflow = 1;
    return;
  }
  put32(e, 0x4A400000u | ((uint32_t)b << 16) | (shift << 10) | ((uint32_t)a << 5) | (uint32_t)dst);
}

void x86p_a64_emit_tst_w_bit0(X86pA64Emit *e, X86pA64Reg a) {
  /* ANDS (immediate), 32-bit: N=0, immr=0, imms=0 is the mask 1. */
  put32(e, 0x7200001Fu | ((uint32_t)a << 5));
}

void x86p_a64_emit_orr_x_bit(X86pA64Emit *e, X86pA64Reg dst, unsigned bit) {
  /* ORR (immediate), 64-bit element: N=1, imms=0 is a run of one set bit,
     rotated right by immr -- so bit `b` is immr = (64 - b) mod 64. */
  if (bit > 63u) {
    e->overflow = 1;
    return;
  }
  put32(e, 0xB2400000u | (((64u - bit) & 63u) << 16) | ((uint32_t)dst << 5) | (uint32_t)dst);
}

void x86p_a64_emit_load_q_at(X86pA64Emit *e, unsigned vreg, X86pA64Reg base) {
  put32(e, 0x3DC00000u | ((uint32_t)base << 5) | (vreg & 31u));
}

void x86p_a64_emit_store_q_at(X86pA64Emit *e, X86pA64Reg base, unsigned vreg) {
  put32(e, 0x3D800000u | ((uint32_t)base << 5) | (vreg & 31u));
}

/* ---- forward branches -------------------------------------------------------- */

X86pA64EmitSite x86p_a64_emit_bcc(X86pA64Emit *e, X86pA64Cond cc) {
  X86pA64EmitSite site;
  site.at = e->len;
  /* B.cond, imm19 left as 0 until bound. base = 0x54000000 | cond. */
  put32(e, 0x54000000u | (uint32_t)cc);
  site.end = e->len;
  e->sites_made++;
  return site;
}

X86pA64EmitSite x86p_a64_emit_b(X86pA64Emit *e) {
  X86pA64EmitSite site;
  site.at = e->len;
  put32(e, 0x14000000u);
  site.end = e->len;
  e->sites_made++;
  return site;
}

static X86pA64EmitSite unbound(X86pA64Emit *e, uint32_t word) {
  X86pA64EmitSite site;
  site.at = e->len;
  put32(e, word);
  site.end = e->len;
  e->sites_made++;
  return site;
}

/* CBZ/CBNZ: sf|011010|op|imm19|Rt -- imm19 at bits 23:5, as B.cond's. */
X86pA64EmitSite x86p_a64_emit_cbz_w(X86pA64Emit *e, X86pA64Reg reg) {
  return unbound(e, 0x34000000u | (uint32_t)reg);
}
X86pA64EmitSite x86p_a64_emit_cbnz_w(X86pA64Emit *e, X86pA64Reg reg) {
  return unbound(e, 0x35000000u | (uint32_t)reg);
}
X86pA64EmitSite x86p_a64_emit_cbz_x(X86pA64Emit *e, X86pA64Reg reg) {
  return unbound(e, 0xB4000000u | (uint32_t)reg);
}
X86pA64EmitSite x86p_a64_emit_cbnz_x(X86pA64Emit *e, X86pA64Reg reg) {
  return unbound(e, 0xB5000000u | (uint32_t)reg);
}

/* TBZ/TBNZ: b5|011011|op|b40|imm14|Rt. */
static X86pA64EmitSite test_bit(X86pA64Emit *e, uint32_t base, X86pA64Reg reg, unsigned bit) {
  if (bit > 63u) {
    e->overflow = 1;
  }
  return unbound(e, base | (((bit >> 5) & 1u) << 31) | ((bit & 31u) << 19) | (uint32_t)reg);
}
X86pA64EmitSite x86p_a64_emit_tbz(X86pA64Emit *e, X86pA64Reg reg, unsigned bit) {
  return test_bit(e, 0x36000000u, reg, bit);
}
X86pA64EmitSite x86p_a64_emit_tbnz(X86pA64Emit *e, X86pA64Reg reg, unsigned bit) {
  return test_bit(e, 0x37000000u, reg, bit);
}

X86pA64EmitSite x86p_a64_emit_bl(X86pA64Emit *e) {
  return unbound(e, 0x94000000u);
}

void x86p_a64_emit_bind(X86pA64Emit *e, X86pA64EmitSite site) {
  x86p_a64_emit_bind_to(e, site, e->len);
}

size_t x86p_a64_emit_resume(X86pA64Emit *e) {
  e->fwd_at = SIZE_MAX;
  return e->len;
}

size_t x86p_a64_emit_label(X86pA64Emit *e) {
  x86p_a64_emit_forget_bases(e);
  e->fwd_at = SIZE_MAX;
  return e->len;
}

void x86p_a64_emit_bind_to(X86pA64Emit *e, X86pA64EmitSite site, size_t target) {
  int64_t delta;
  uint32_t word;
  if (target == e->fwd_at) {
    e->fwd_at = SIZE_MAX;
  }
  if (target == e->len) {
    x86p_a64_emit_forget_bases(e);
  }
  if (e->overflow || site.at + 4 > e->len || target > e->len) {
    e->overflow = 1;
    return;
  }
  memcpy(&word, e->buf + site.at, 4);
  delta = (int64_t)target - (int64_t)site.at;
  if ((delta & 3) != 0) {
    e->overflow = 1;
    return;
  }
  if ((word & 0x7C000000u) == 0x14000000u) {
    /* B and BL: imm26, +-128MB; bit 31 tells them apart and is kept. */
    int64_t off = delta / 4;
    if (off < -(1 << 25) || off >= (1 << 25)) {
      e->overflow = 1;
      return;
    }
    word = (word & 0xFC000000u) | ((uint32_t)off & 0x03FFFFFFu);
  } else if ((word & 0x7E000000u) == 0x36000000u) {
    /* TBZ/TBNZ: imm14, +-32KB, at bits 18:5; the bit number and Rt kept. */
    int64_t off = delta / 4;
    if (off < -(1 << 13) || off >= (1 << 13)) {
      e->overflow = 1;
      return;
    }
    word = (word & 0xFFF8001Fu) | (((uint32_t)off & 0x3FFFu) << 5);
  } else {
    /* B.cond, CBZ and CBNZ: imm19, +-1MB, at bits 23:5; the condition or Rt
       in bits 4:0 and the opcode above are kept. */
    int64_t off = delta / 4;
    if (off < -(1 << 18) || off >= (1 << 18)) {
      e->overflow = 1;
      return;
    }
    word = (word & 0xFF00001Fu) | (((uint32_t)off & 0x7FFFFu) << 5);
  }
  memcpy(e->buf + site.at, &word, 4);
  e->sites_bound++;
}

void x86p_a64_emit_bind_far(X86pA64Emit *e, X86pA64EmitSite site, const uint8_t *target) {
  uint32_t word;
  int64_t delta;
  if (e->overflow || site.at + 4 > e->len) {
    e->overflow = 1;
    return;
  }
  memcpy(&word, e->buf + site.at, 4);
  delta = (int64_t)((uintptr_t)target - (uintptr_t)(e->buf + site.at));
  if ((word & 0x7C000000u) != 0x14000000u || (delta & 3) != 0 || delta < -(1 << 27) || delta >= (1 << 27)) {
    e->overflow = 1;
    return;
  }
  word = (word & 0xFC000000u) | ((uint32_t)(delta / 4) & 0x03FFFFFFu);
  memcpy(e->buf + site.at, &word, 4);
  e->sites_bound++;
}

void x86p_a64_emit_adr(X86pA64Emit *e, X86pA64Reg dst, int32_t disp) {
  if (disp < -(1 << 20) || disp >= (1 << 20)) {
    e->overflow = 1;
    return;
  }
  put32(e, 0x10000000u | (((uint32_t)disp & 3u) << 29) | ((((uint32_t)disp >> 2) & 0x7FFFFu) << 5) | (uint32_t)dst);
}

int x86p_a64_emit_sites_bound(const X86pA64Emit *e) {
  return e->sites_made == e->sites_bound;
}

/* ---- structure --------------------------------------------------------------- */

void x86p_a64_emit_push_pair(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b) {
  /* STP Xa, Xb, [SP, #-16]! -- base 0xA9800000, imm7 = -16/8 = -2. */
  uint32_t imm7 = (uint32_t)(-2) & 0x7Fu;
  put32(e, 0xA9800000u | (imm7 << 15) | ((uint32_t)b << 10) | (31u << 5) | (uint32_t)a);
}

void x86p_a64_emit_push_pair_d(X86pA64Emit *e, unsigned a, unsigned b) {
  /* STP Da, Db, [SP, #-16]! -- the same displacement, in the SIMD&FP class. */
  put32(e, 0x6D800000u | (((uint32_t)(-2) & 0x7Fu) << 15) | ((b & 31u) << 10) | (31u << 5) | (a & 31u));
}
void x86p_a64_emit_pop_pair_d(X86pA64Emit *e, unsigned a, unsigned b) {
  put32(e, 0x6CC00000u | (2u << 15) | ((b & 31u) << 10) | (31u << 5) | (a & 31u));
}
void x86p_a64_emit_pop_pair(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b) {
  /* LDP Xa, Xb, [SP], #16 -- base 0xA8C00000, imm7 = 16/8 = 2. */
  uint32_t imm7 = 2u & 0x7Fu;
  put32(e, 0xA8C00000u | (imm7 << 15) | ((uint32_t)b << 10) | (31u << 5) | (uint32_t)a);
}

void x86p_a64_emit_sub_sp_imm(X86pA64Emit *e, uint32_t imm) {
  add_sub_imm(e, 1, 1, kA64Sp, kA64Sp, imm, 0);
}

void x86p_a64_emit_add_sp_imm(X86pA64Emit *e, uint32_t imm) {
  add_sub_imm(e, 1, 0, kA64Sp, kA64Sp, imm, 0);
}

void x86p_a64_emit_ret(X86pA64Emit *e) {
  put32(e, 0xD65F0000u | ((uint32_t)kA64Lr << 5));
}

void x86p_a64_emit_blr(X86pA64Emit *e, X86pA64Reg target) {
  x86p_a64_emit_vectors_before_call(e);
  put32(e, 0xD63F0000u | ((uint32_t)target << 5));
  x86p_a64_emit_forget_bases(e);
  x86p_a64_emit_vectors_after_call(e);
}

void x86p_a64_emit_br(X86pA64Emit *e, X86pA64Reg target) {
  put32(e, 0xD61F0000u | ((uint32_t)target << 5));
}
