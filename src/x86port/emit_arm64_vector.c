#include "emit_arm64_vector.h"

#include <string.h>

static void put(X86pA64Emit *e, uint32_t word) {
  if (e->overflow || e->len + 4u > e->cap) {
    e->overflow = 1;
    return;
  }
  memcpy(e->buf + e->len, &word, 4u);
  e->len += 4u;
}

void x86p_a64_emit_vector(X86pA64Emit *e, uint32_t word, unsigned rd, unsigned rn, unsigned rm) {
  put(e, word | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u));
}

/* imm5 names the element size by its lowest set bit and the lane above it. */
static uint32_t lane5(unsigned size, unsigned lane) {
  return ((lane << (size + 1u)) | (1u << size)) << 16;
}

void x86p_a64_emit_insert_lane(X86pA64Emit *e, unsigned size, unsigned vd, unsigned to, unsigned vn, unsigned from) {
  x86p_a64_emit_vector(e, 0x6E000400u | lane5(size, to) | ((from << size) << 11), vd, vn, 0u);
}

void x86p_a64_emit_dup_lane(X86pA64Emit *e, unsigned size, unsigned vd, unsigned vn, unsigned from) {
  x86p_a64_emit_vector(e, 0x4E000400u | lane5(size, from), vd, vn, 0u);
}

void x86p_a64_emit_vector_shift(
    X86pA64Emit *e, X86pA64VectorShift op, unsigned size, unsigned vd, unsigned vn, unsigned count) {
  const uint32_t width = 8u << size;
  const uint32_t base = op == kA64VShl ? 0x4F005400u : op == kA64VUshr ? 0x6F000400u : 0x4F000400u;
  /* immh:immb is width + count for a left shift and 2 * width - count for a right one. */
  const uint32_t immediate = op == kA64VShl ? width + count : 2u * width - count;
  if (op == kA64VShl ? count >= width : (count == 0u || count > width)) {
    e->overflow = 1;
    return;
  }
  x86p_a64_emit_vector(e, base | (immediate << 16), vd, vn, 0u);
}

/* The scaled unsigned-offset form, else the unscaled one of 9 signed bits;
   an offset neither holds is a caller's mistake and refused. */
static void access(X86pA64Emit *e, uint32_t word, unsigned bytes, unsigned vreg, X86pA64Reg base, int32_t disp) {
  if (!x86p_a64_emit_in_window(e, base, disp, bytes) && disp >= -256 && disp <= 255 &&
      (disp < 0 || (uint32_t)disp % bytes != 0u)) {
    /* LDUR and STUR: bit 24 clear, imm9 in bits 20:12. */
    x86p_a64_emit_vector(e, (word & ~0x01000000u) | (((uint32_t)disp & 0x1FFu) << 12), vreg, (unsigned)base, 0u);
    return;
  }
  if (x86p_a64_emit_in_window(e, base, disp, bytes) || disp < 0 || (uint32_t)disp % bytes != 0u ||
      (uint32_t)disp / bytes > 4095u) {
    e->overflow = 1;
    return;
  }
  x86p_a64_emit_vector(e, word | (((uint32_t)disp / bytes) << 10), vreg, (unsigned)base, 0u);
}

/* The register holding the window's word at `disp`; one between two is refused. */
static X86pA64Reg window_word(X86pA64Emit *e, int32_t disp) {
  const uint32_t at = (uint32_t)(disp - e->window.disp);
  if (disp < e->window.disp || at % 4u != 0u) {
    e->overflow = 1;
  }
  return e->window.host[(at / 4u) & 7u];
}

void x86p_a64_emit_load_v(X86pA64Emit *e, unsigned bytes, unsigned vreg, X86pA64Reg base, int32_t disp) {
  if (bytes == 4u && x86p_a64_emit_in_window(e, base, disp, 4u)) {
    x86p_a64_emit_fmov_s_w(e, vreg, window_word(e, disp));
    return;
  }
  access(e, bytes == 4u ? 0xBD400000u : bytes == 8u ? 0xFD400000u : 0x3DC00000u, bytes, vreg, base, disp);
}

void x86p_a64_emit_store_v(X86pA64Emit *e, unsigned bytes, X86pA64Reg base, int32_t disp, unsigned vreg) {
  if (bytes == 4u && x86p_a64_emit_in_window(e, base, disp, 4u)) {
    x86p_a64_emit_fmov_w_s(e, window_word(e, disp), vreg);
    x86p_a64_emit_window_wrote(e, (unsigned)(disp - e->window.disp) / 4u);
    return;
  }
  access(e, bytes == 4u ? 0xBD000000u : bytes == 8u ? 0xFD000000u : 0x3D800000u, bytes, vreg, base, disp);
}

/* ---- the vector registers ------------------------------------------------------ */

/* STR/LDR or STP/LDP of the registers in `mask`, in pairs where two are adjacent. */
static void move_registers(X86pA64Emit *e, uint8_t mask, int load) {
  const X86pA64Vectors *v = &e->vectors;
  unsigned i;
  for (i = 0; i < 8u; i++) {
    const uint32_t at = (uint32_t)v->disp + i * 16u;
    const unsigned reg = x86p_a64_vector_register(i);
    if (!(mask & (1u << i))) {
      continue;
    }
    if (i < 7u && (mask & (2u << i)) && at % 16u == 0u && at / 16u < 64u) {
      put(e,
          (load ? 0xAD400000u : 0xAD000000u) | ((at / 16u) << 15) | ((reg + 1u) << 10) | ((uint32_t)v->base << 5) |
              reg);
      i++;
    } else if (load) {
      x86p_a64_emit_load_v(e, 16u, reg, v->base, (int32_t)at);
    } else {
      x86p_a64_emit_store_v(e, 16u, v->base, (int32_t)at, reg);
    }
  }
}

unsigned x86p_a64_emit_vector_read(X86pA64Emit *e, unsigned index) {
  const uint8_t bit = (uint8_t)(1u << (index & 7u));
  if (!(e->vectors.valid & bit)) {
    move_registers(e, bit, 1);
    e->vectors.valid |= bit;
  }
  return x86p_a64_vector_register(index);
}

void x86p_a64_emit_vector_wrote(X86pA64Emit *e, unsigned index) {
  const uint8_t bit = (uint8_t)(1u << (index & 7u));
  e->vectors.valid |= bit;
  if (e->vectors.through) {
    move_registers(e, bit, 0);
  } else {
    e->vectors.dirty |= bit;
  }
}

void x86p_a64_emit_vectors_flush(X86pA64Emit *e) {
  move_registers(e, e->vectors.dirty, 0);
  e->vectors.dirty = 0;
}

void x86p_a64_emit_x86_math_on(X86pA64Emit *e) {
  if (e->vectors.x86_math) {
    x86p_a64_emit_mov_w_imm32(e, kA64X9, 6u); /* AH | NEP */
    put(e, 0xD51B4400u | (uint32_t)kA64X9);   /* msr fpcr, x9 */
  }
}

void x86p_a64_emit_x86_math_off(X86pA64Emit *e) {
  if (e->vectors.x86_math) {
    put(e, 0xD51B441Fu); /* msr fpcr, xzr */
  }
}

void x86p_a64_emit_vectors_before_call(X86pA64Emit *e) {
  if (e->vectors.on) {
    move_registers(e, e->vectors.dirty, 0);
    x86p_a64_emit_x86_math_off(e);
  }
}

void x86p_a64_emit_vectors_after_call(X86pA64Emit *e) {
  if (e->vectors.on) {
    x86p_a64_emit_x86_math_on(e);
    move_registers(e, e->vectors.valid, 1);
  }
}
