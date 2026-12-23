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

/* The scaled unsigned-offset form; every caller's offset is a register's place
   in X86pCpu or 0, so another offset is a mistake and refused. */
static void access(X86pA64Emit *e, uint32_t word, unsigned bytes, unsigned vreg, X86pA64Reg base, int32_t disp) {
  if (disp < 0 || (uint32_t)disp % bytes != 0u || (uint32_t)disp / bytes > 4095u) {
    e->overflow = 1;
    return;
  }
  x86p_a64_emit_vector(e, word | (((uint32_t)disp / bytes) << 10), vreg, (unsigned)base, 0u);
}

void x86p_a64_emit_load_v(X86pA64Emit *e, unsigned bytes, unsigned vreg, X86pA64Reg base, int32_t disp) {
  access(e, bytes == 4u ? 0xBD400000u : bytes == 8u ? 0xFD400000u : 0x3DC00000u, bytes, vreg, base, disp);
}

void x86p_a64_emit_store_v(X86pA64Emit *e, unsigned bytes, X86pA64Reg base, int32_t disp, unsigned vreg) {
  access(e, bytes == 4u ? 0xBD000000u : bytes == 8u ? 0xFD000000u : 0x3D800000u, bytes, vreg, base, disp);
}
