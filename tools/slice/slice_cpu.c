/* slice_cpu.c -- a guest CPU to and from a slice file (slice_file.h). */
#include "slice_file.h"

#include <string.h>

static X86pMem over(uint8_t *bytes, uint32_t count) {
  X86pMem mem = {0};
  mem.host = bytes;
  mem.size = count;
  return mem;
}

int x86p_slice_cpu_save(X86pSliceCpu *out, const X86pCpu *cpu) {
  const X86pMem image = over(out->x87, sizeof out->x87);
  X86pX87 fpu = cpu->x87; /* FSAVE leaves the unit reset */
  memset(out, 0, sizeof *out);
  memcpy(out->reg, cpu->reg, sizeof out->reg);
  out->eip = cpu->eip;
  out->flags_a = cpu->flags.a;
  out->flags_b = cpu->flags.b;
  out->flags_r = cpu->flags.r;
  out->flags_kind = cpu->flags.kind;
  out->flags_width = cpu->flags.w;
  out->flags_carry_in = cpu->flags.carry_in;
  out->df = cpu->df;
  memcpy(out->seg, cpu->seg, sizeof out->seg);
  out->fs_base = cpu->fs_base;
  out->gs_base = cpu->gs_base;
  out->mxcsr = cpu->mxcsr;
  out->user_system_flags = cpu->user_system_flags;
  memcpy(out->xmm, cpu->xmm, sizeof out->xmm);
  return x86p_x87_save_state(&fpu, &image, 0u);
}

int x86p_slice_cpu_load(X86pCpu *out, const X86pSliceCpu *in) {
  uint8_t bytes[X86P_X87_STATE_BYTES];
  const X86pMem image = over(bytes, sizeof bytes);
  x86p_cpu_reset(out);
  memcpy(out->reg, in->reg, sizeof out->reg);
  out->eip = in->eip;
  out->flags.a = in->flags_a;
  out->flags.b = in->flags_b;
  out->flags.r = in->flags_r;
  out->flags.kind = in->flags_kind;
  out->flags.w = in->flags_width;
  out->flags.carry_in = in->flags_carry_in;
  out->df = in->df;
  memcpy(out->seg, in->seg, sizeof out->seg);
  out->fs_base = in->fs_base;
  out->gs_base = in->gs_base;
  out->mxcsr = in->mxcsr;
  out->user_system_flags = in->user_system_flags;
  memcpy(out->xmm, in->xmm, sizeof out->xmm);
  /* As the ports' threads are: binary64 arithmetic where the unit is software. */
  (void)x86p_x87_set_double_arith(&out->x87, x86p_x87_double_arith_available());
  memcpy(bytes, in->x87, sizeof bytes);
  return x86p_x87_restore_state(&out->x87, &image, 0u);
}
