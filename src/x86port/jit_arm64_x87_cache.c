/*
 * jit_arm64_x87_cache.c -- see jit_arm64_x87_cache.h.
 *
 * A slot is named by its position from the TOP the run opened at, which stays
 * in the unit until the run is written back: ST(i) is slot (delta + i) & 7, and
 * its physical register is (TOP + slot) & 7. D0-D2 and the inline forms' X registers are scratch inside
 * one instruction; D8-D15 are the slots' values.
 */
#include "jit_arm64_x87_cache.h"

#include "cpu.h"
#include "emit_arm64.h"
#include "jit_arm64_x87_inline.h"
#include "simd.h"
#include "x87.h"
#include "x87_double_arith.h"
#include "x87_ext80_widen.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define X87B kA64X4
#define FIRST_D 8u

#if X86P_X87_BINARY128

enum { kUnknown = 0, kOccupied, kEmpty };

/* What a refusal does to one slot, six bits each in its description. */
enum { kLeaveTag = 0, kTagValid, kTagEmpty, kActionBits = 6, kValueShift = 2, kDregShift = 3, kDeltaShift = 48 };

static unsigned slot_of(const BlockCtx *c, unsigned i) {
  return (c->x87_run.delta + i) & (X86P_X87_REGS - 1u);
}

static X87RunSlot *slot_at(BlockCtx *c, unsigned k) {
  return &c->x87_run.slot[k];
}

/* The tag the register file needs for slot `k`: only what changed since the
   run opened, and both ways for one whose tag was never read. */
static unsigned tag_action(const X87RunSlot *s) {
  if (s->now == kOccupied && s->dirty && s->entry != kOccupied) {
    return kTagValid;
  }
  return s->now == kEmpty && s->entry != kEmpty ? kTagEmpty : kLeaveTag;
}

static uint64_t describe(const BlockCtx *c) {
  uint64_t bits = (uint64_t)c->x87_run.delta << kDeltaShift;
  unsigned k;
  for (k = 0; k < X86P_X87_REGS; k++) {
    const X87RunSlot *s = &c->x87_run.slot[k];
    uint64_t action = tag_action(s);
    if (s->now == kOccupied && s->dirty) {
      action |= 1u << kValueShift | (uint64_t)s->dreg << kDregShift;
    }
    bits |= action << (k * kActionBits);
  }
  return bits;
}

/* The refusals' half of the write-back, which runs rarely enough to be C.
   `d` is D8-D15 in order. */
static void write_back(X86pX87 *f, uint64_t description, const double *d) {
  const unsigned entry_top = f->top;
  unsigned k;
  for (k = 0; k < X86P_X87_REGS; k++) {
    const unsigned action = (unsigned)(description >> (k * kActionBits)) & ((1u << kActionBits) - 1u);
    const unsigned phys = (entry_top + k) & (X86P_X87_REGS - 1u);
    const unsigned tag = action & 3u;
    if (action & (1u << kValueShift)) {
      X86pExt80 wide;
      if (x86p_ext80_of_double(d[action >> kDregShift], &wide)) {
        memset(&f->reg[phys], 0, sizeof f->reg[phys]);
        f->reg[phys].signif = wide.signif;
        f->reg[phys].sign_exp = wide.sign_exp;
      }
    }
    if (tag != kLeaveTag) {
      f->tag[phys] = (uint8_t)(tag == kTagValid ? kX86pX87TagValid : kX86pX87TagEmpty);
    }
  }
  f->top = (uint8_t)((entry_top + (unsigned)(description >> kDeltaShift)) & (X86P_X87_REGS - 1u));
}

/* ---- host registers ---------------------------------------------------------- */

static int take_dreg(BlockCtx *c) {
  unsigned r;
  for (r = 0; r < X86P_X87_REGS; r++) {
    if (!(c->x87_run.dregs & (1u << r))) {
      c->x87_run.dregs |= (uint8_t)(1u << r);
      return (int)r;
    }
  }
  return -1;
}

static void drop_dreg(BlockCtx *c, X87RunSlot *s) {
  if (s->cached) {
    c->x87_run.dregs &= (uint8_t)~(1u << s->dreg);
    s->cached = 0;
  }
}

static unsigned host_d(const X87RunSlot *s) {
  return FIRST_D + s->dreg;
}

/* ---- guards --------------------------------------------------------------------- */

static void load_entry_top(X86pA64Emit *e, X86pA64Reg to) {
  x86p_a64_emit_load8_zx(e, to, CPU_REG, (int32_t)(offsetof(X86pCpu, x87) + offsetof(X86pX87, top)));
}

static void x87_base(BlockCtx *c) {
  x86p_a64_emit_lea64(c->e, X87B, CPU_REG, (int32_t)offsetof(X86pCpu, x87));
}

static void call_routine(BlockCtx *c, X86pA64EmitSite *sites, unsigned *count, unsigned limit) {
  if (*count >= limit) {
    c->e->overflow = 1;
    return;
  }
  sites[(*count)++] = x86p_a64_emit_bl(c->e);
}

/*
 * Slot `k`'s value in a host register, read from the register file the first
 * time. `exact` asks for a value the narrowing did not round, which copying,
 * comparing and changing the sign of a value need.
 */
static X87RunSlot *value(BlockCtx *c, X87Slow *refusals, unsigned k, int exact) {
  X86pA64Emit *e = c->e;
  X87RunSlot *s = slot_at(c, k);
  if (s->cached && (s->exact || !exact)) {
    return s;
  }
  x86p_a64_emit_mov_w_imm32(e, kA64X3, k);
  call_routine(
      c, c->x87_run.fetch, &c->x87_run.nfetch, (unsigned)(sizeof c->x87_run.fetch / sizeof c->x87_run.fetch[0]));
  x87_refuse(c, refusals, x86p_a64_emit_cbnz_w(e, kA64X0));
  if (exact) {
    /* The routine leaves the significand in X1. */
    x86p_a64_emit_lsl_x_imm(e, kA64X1, kA64X1, 53);
    x87_refuse(c, refusals, x86p_a64_emit_cbnz_x(e, kA64X1));
    s->exact = 1;
  }
  if (!s->cached) {
    const int r = take_dreg(c);
    if (r < 0) {
      e->overflow = 1;
      return s;
    }
    s->cached = 1;
    s->dreg = (uint8_t)r;
    x86p_a64_emit_fmov_d_d(e, host_d(s), 0);
  }
  if (s->now == kUnknown) {
    s->entry = kOccupied;
    s->now = kOccupied;
  }
  return s;
}

/* Slot `k` is free for a push. */
static void require_free(BlockCtx *c, X87Slow *refusals, unsigned k) {
  X86pA64Emit *e = c->e;
  X87RunSlot *s = slot_at(c, k);
  if (s->now == kEmpty) {
    return;
  }
  x87_base(c);
  load_entry_top(e, kA64X7);
  x86p_a64_emit_alu_w_imm(e, kA64Add, kA64X7, k);
  x86p_a64_emit_alu_w_imm(e, kA64And, kA64X7, X86P_X87_REGS - 1u);
  x86p_a64_emit_alu_x_x_lsl(e, kA64Add, kA64X7, X87B, kA64X7, 0);
  x86p_a64_emit_load8_zx(e, kA64X0, kA64X7, (int32_t)offsetof(X86pX87, tag));
  x87_refuse(c, refusals, x86p_a64_emit_tbz(e, kA64X0, 0));
  s->entry = kEmpty;
  s->now = kEmpty;
}

/* D(d) is a zero or a normal. */
static void require_plain(BlockCtx *c, X87Slow *refusals, unsigned d) {
  X86pA64Emit *e = c->e;
  X86pA64EmitSite normal;
  x86p_a64_emit_fmov_x_d(e, kA64X0, d);
  x86p_a64_emit_ubfx_x(e, kA64X1, kA64X0, 52, 11);
  x86p_a64_emit_alu_w_imm(e, kA64Sub, kA64X1, 1u);
  x86p_a64_emit_cmp_w_imm(e, kA64X1, 0x7FDu);
  normal = x86p_a64_emit_bcc(e, kA64CondLs);
  x86p_a64_emit_lsl_x_imm(e, kA64X0, kA64X0, 1);
  x87_refuse(c, refusals, x86p_a64_emit_cbnz_x(e, kA64X0));
  x86p_a64_emit_bind(e, normal);
}

/* ---- stack moves, all known while translating --------------------------------- */

static void set_value(BlockCtx *c, unsigned k, unsigned dreg, int single) {
  X87RunSlot *s = slot_at(c, k);
  if (!s->cached || s->dreg != dreg) {
    drop_dreg(c, s);
  }
  s->cached = 1;
  s->dreg = (uint8_t)dreg;
  s->dirty = 1;
  s->exact = 1;
  s->single = (uint8_t)single;
  s->now = kOccupied;
}

static void push_value(BlockCtx *c, unsigned dreg, int single) {
  c->x87_run.delta = (uint8_t)slot_of(c, X86P_X87_REGS - 1u);
  set_value(c, slot_of(c, 0), dreg, single);
}

static void pops(BlockCtx *c, unsigned n) {
  while (n--) {
    X87RunSlot *s = slot_at(c, slot_of(c, 0));
    drop_dreg(c, s);
    s->dirty = 0;
    s->exact = 0;
    s->single = 0;
    s->now = kEmpty;
    c->x87_run.delta = (uint8_t)slot_of(c, 1);
  }
}

/* The host register a new value goes to: a free one, so the slot it replaces
   keeps its own until the guards have passed; -1 when all eight are held. */
static int result_dreg(BlockCtx *c) {
  return take_dreg(c);
}

/* ---- the forms ------------------------------------------------------------------- */

/* The operand of a memory form in X87_BITS_REG; an access outside the mapping
   is one more refusal. */
static void load_operand(BlockCtx *c, X87Slow *refusals, const X86pOperand *o, uint32_t eip) {
  const unsigned before = c->nfaults;
  const X86pA64HostAt at = emit_host_operand(c, o, eip, o->size);
  while (c->nfaults > before) {
    x87_refuse(c, refusals, c->faults[--c->nfaults]);
  }
  if (o->size == 8) {
    x86p_a64_emit_load64(c->e, X87_BITS_REG, at.base, at.disp);
  } else {
    emit_load_w(c->e, X87_BITS_REG, at.base, at.disp, o->size);
  }
}

/* D(d) = the 16- or 32-bit integer in X87_BITS_REG, exactly. */
static void integer_to_d(BlockCtx *c, unsigned d, int width) {
  X86pA64Emit *e = c->e;
  if (width == 2) {
    x86p_a64_emit_shl_w_imm(e, X87_BITS_REG, 16);
    x86p_a64_emit_sar_w_imm(e, X87_BITS_REG, 16);
  }
  x86p_a64_emit_scvtf_d_w(e, d, X87_BITS_REG);
}

static void form_load(BlockCtx *c, const X86pInsn *insn, uint32_t eip, X87Slow *r) {
  X86pA64Emit *e = c->e;
  const X86pOperand *o = &insn->operand[0];
  const unsigned into = slot_of(c, X86P_X87_REGS - 1u);
  int single = 0;
  int d;
  if (o->kind == kX86pOperandSt) {
    const X87RunSlot *from = value(c, r, slot_of(c, (unsigned)o->reg), 1);
    require_free(c, r, into);
    d = result_dreg(c);
    if (d < 0) {
      e->overflow = 1;
      return;
    }
    x86p_a64_emit_fmov_d_d(e, FIRST_D + (unsigned)d, host_d(from));
    push_value(c, (unsigned)d, from->single);
    return;
  }
  load_operand(c, r, o, eip);
  require_free(c, r, into);
  d = result_dreg(c);
  if (d < 0) {
    e->overflow = 1;
    return;
  }
  if (insn->x87 == kX86pX87InsnLoadInt) {
    integer_to_d(c, FIRST_D + (unsigned)d, o->size);
  } else if (o->size == 4) {
    /* Exact, a binary32 subnormal included: it is a binary64 normal. */
    x86p_a64_emit_ubfx_w(e, kA64X0, X87_BITS_REG, 23, 8);
    x86p_a64_emit_cmp_w_imm(e, kA64X0, 0xFFu);
    x87_refuse(c, r, x86p_a64_emit_bcc(e, kA64CondEq));
    x86p_a64_emit_fmov_s_w(e, FIRST_D + (unsigned)d, X87_BITS_REG);
    x86p_a64_emit_fcvt_d_s(e, FIRST_D + (unsigned)d, FIRST_D + (unsigned)d);
    single = 1;
  } else {
    x86p_a64_emit_fmov_d_x(e, FIRST_D + (unsigned)d, X87_BITS_REG);
    require_plain(c, r, FIRST_D + (unsigned)d);
  }
  push_value(c, (unsigned)d, single);
}

static void form_constant(BlockCtx *c, const X86pInsn *insn, X87Slow *r) {
  int d;
  require_free(c, r, slot_of(c, X86P_X87_REGS - 1u));
  d = result_dreg(c);
  if (d < 0) {
    c->e->overflow = 1;
    return;
  }
  if (insn->x87 == kX86pX87InsnConstZero) {
    x86p_a64_emit_fmov_d_zero(c->e, FIRST_D + (unsigned)d);
  } else {
    x86p_a64_emit_mov_x_imm64(c->e, kA64X0, 0x3FF0000000000000ull);
    x86p_a64_emit_fmov_d_x(c->e, FIRST_D + (unsigned)d, kA64X0);
  }
  push_value(c, (unsigned)d, 1);
}

static void form_arith(BlockCtx *c, const X86pInsn *insn, uint32_t eip, X87Slow *r) {
  X86pA64Emit *e = c->e;
  const X86pOperand *o0 = &insn->operand[0];
  const unsigned dst = slot_of(c, insn->operands == 2 ? (unsigned)o0->reg : 0u);
  unsigned a;
  unsigned b;
  int d;
  if (o0->kind == kX86pOperandMem) {
    load_operand(c, r, o0, eip);
    if (insn->x87_mem_int) {
      integer_to_d(c, 1, o0->size);
    } else {
      x87_operand_to_d1(c, r, o0->size);
    }
    /* The routine that reads a slot writes D0 and D2 only. */
    a = host_d(value(c, r, dst, 0));
    b = 1;
  } else {
    const unsigned src = slot_of(c, insn->operands == 2 ? (unsigned)insn->operand[1].reg : (unsigned)o0->reg);
    b = host_d(value(c, r, src, 0));
    a = host_d(value(c, r, dst, 0));
  }
  d = result_dreg(c);
  {
    const unsigned out = d < 0 ? 0u : FIRST_D + (unsigned)d;
    x86p_a64_emit_fop_d(e, (X86pA64FpOp)insn->x87_op, out, insn->x87_reverse ? b : a, insn->x87_reverse ? a : b);
    require_plain(c, r, out);
    if (d < 0) {
      x86p_a64_emit_fmov_d_d(e, a, 0);
      d = (int)(a - FIRST_D);
    }
  }
  set_value(c, dst, (unsigned)d, 0);
  pops(c, insn->x87_pops);
}

static void form_store_mem(BlockCtx *c, const X86pInsn *insn, uint32_t eip, X87Slow *r) {
  X86pA64Emit *e = c->e;
  const X86pOperand *o = &insn->operand[0];
  const X87RunSlot *s = value(c, r, slot_of(c, 0), 0);
  const unsigned before = c->nfaults;
  if (o->size == 8) {
    x86p_a64_emit_fmov_x_d(e, CARRY_REG, host_d(s));
  } else if (s->single) {
    x86p_a64_emit_fcvt_s_d(e, 0, host_d(s));
    x86p_a64_emit_fmov_w_s(e, CARRY_REG, 0);
  } else {
    x87_double_to_single_bits(c, r, host_d(s), s->exact);
  }
  const X86pA64HostAt at = emit_host_operand(c, o, eip, o->size);
  while (c->nfaults > before) {
    x87_refuse(c, r, c->faults[--c->nfaults]);
  }
  if (o->size == 8) {
    x86p_a64_emit_store64(e, at.base, at.disp, CARRY_REG);
  } else {
    x86p_a64_emit_store32(e, at.base, at.disp, CARRY_REG);
  }
  pops(c, insn->x87_pops);
}

static void form_store_reg(BlockCtx *c, const X86pInsn *insn, X87Slow *r) {
  const unsigned index = (unsigned)insn->operand[0].reg;
  const unsigned to = slot_of(c, index);
  const X87RunSlot *from = value(c, r, slot_of(c, 0), 1);
  if (index) {
    X87RunSlot *dst = slot_at(c, to);
    const unsigned d = from->dreg;
    if (insn->x87_pops) {
      /* The popped register's value moves; nothing is copied. */
      const int single = from->single;
      slot_at(c, slot_of(c, 0))->cached = 0;
      set_value(c, to, d, single);
    } else {
      const int fresh = dst->cached ? (int)dst->dreg : result_dreg(c);
      if (fresh < 0) {
        c->e->overflow = 1;
        return;
      }
      x86p_a64_emit_fmov_d_d(c->e, FIRST_D + (unsigned)fresh, FIRST_D + d);
      set_value(c, to, (unsigned)fresh, from->single);
    }
  }
  pops(c, insn->x87_pops);
}

static void form_compare(BlockCtx *c, const X86pInsn *insn, uint32_t eip, X87Slow *r) {
  const X86pOperand *o0 = &insn->operand[0];
  unsigned a;
  unsigned b;
  if (insn->operands && o0->kind == kX86pOperandMem) {
    load_operand(c, r, o0, eip);
    if (insn->x87_mem_int) {
      integer_to_d(c, 1, o0->size);
    } else {
      x87_operand_to_d1(c, r, o0->size);
    }
    b = 1;
  } else {
    b = host_d(value(c, r, slot_of(c, insn->operands ? (unsigned)o0->reg : 1u), 1));
  }
  a = host_d(value(c, r, slot_of(c, 0), 1));
  x87_base(c);
  x87_compare_status(c, a, b);
  pops(c, insn->x87_pops);
}

/* The register FCOMI and FUCOMI compare ST(0) with, in either spelling. */
static unsigned compare_flags_index(const X86pInsn *insn) {
  return (unsigned)insn->operand[insn->operands == 2 ? 1 : 0].reg;
}

/* FCOMI and FUCOMI(P): the answer in EFLAGS, and C1 cleared. A NaN never
   enters a run, so neither operand is one. */
static void form_compare_flags(BlockCtx *c, const X86pInsn *insn, X87Slow *r) {
  X86pA64Emit *e = c->e;
  const int32_t status = (int32_t)(offsetof(X86pCpu, x87) + offsetof(X86pX87, status));
  const unsigned b = host_d(value(c, r, slot_of(c, compare_flags_index(insn)), 1));
  const unsigned a = host_d(value(c, r, slot_of(c, 0), 1));
  x86p_a64_emit_load16_zx(e, kA64X0, CPU_REG, status);
  x86p_a64_emit_alu_w_imm(e, kA64And, kA64X0, (uint16_t)~X86P_X87_C1);
  x86p_a64_emit_store16_reg(e, CPU_REG, status, kA64X0);
  x86p_a64_emit_fcmp_d(e, a, b);
  emit_record_compare(c);
  pops(c, insn->x87_pops);
}

static void form_exchange(BlockCtx *c, const X86pInsn *insn, X87Slow *r) {
  X87RunSlot *a = value(c, r, slot_of(c, 0), 1);
  X87RunSlot *b = value(c, r, slot_of(c, insn->operands ? (unsigned)insn->operand[0].reg : 1u), 1);
  const uint8_t dreg = a->dreg;
  const uint8_t single = a->single;
  a->dreg = b->dreg;
  a->single = b->single;
  b->dreg = dreg;
  b->single = single;
  a->dirty = 1;
  b->dirty = 1;
}

static void form_sign(BlockCtx *c, const X86pInsn *insn, X87Slow *r) {
  X87RunSlot *s = value(c, r, slot_of(c, 0), 1);
  if (insn->x87 == kX86pX87InsnAbs) {
    x86p_a64_emit_fabs_d(c->e, host_d(s), host_d(s));
  } else {
    x86p_a64_emit_fneg_d(c->e, host_d(s), host_d(s));
  }
  s->dirty = 1;
}

/* FSQRT, as x86p_x87_double_fn answers it: C1 cleared, and the root of a
   positive normal is a normal. A negative operand and -0 keep the helper. */
static void form_sqrt(BlockCtx *c, X87Slow *r) {
  X86pA64Emit *e = c->e;
  const int32_t status = (int32_t)(offsetof(X86pCpu, x87) + offsetof(X86pX87, status));
  X87RunSlot *s = value(c, r, slot_of(c, 0), 0);
  x86p_a64_emit_fmov_x_d(e, kA64X0, host_d(s));
  x87_refuse(c, r, x86p_a64_emit_tbnz(e, kA64X0, 63));
  x86p_a64_emit_fsqrt_d(e, host_d(s), host_d(s));
  x86p_a64_emit_load16_zx(e, kA64X0, CPU_REG, status);
  x86p_a64_emit_alu_w_imm(e, kA64And, kA64X0, (uint16_t)~X86P_X87_C1);
  x86p_a64_emit_store16_reg(e, CPU_REG, status, kA64X0);
  s->dirty = 1;
  s->exact = 1;
  s->single = 0;
}

/* FNSTSW AX with the TOP the run has reached. */
static void form_status_ax(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  x86p_a64_emit_load16_zx(e, kA64X0, CPU_REG, (int32_t)(offsetof(X86pCpu, x87) + offsetof(X86pX87, status)));
  load_entry_top(e, kA64X1);
  if (c->x87_run.delta) {
    x86p_a64_emit_alu_w_imm(e, kA64Add, kA64X1, c->x87_run.delta);
  }
  x86p_a64_emit_bfi_w(e, kA64X0, kA64X1, X86P_X87_TOP_SHIFT, 3u);
  x86p_a64_emit_store16_reg(e, CPU_REG, (int32_t)offsetof(X86pCpu, reg[kX86pEax]), kA64X0);
}

/* ---- the run ----------------------------------------------------------------------- */

static int takes(const X86pInsn *insn) {
  const X86pOperand *o = &insn->operand[0];
  switch (insn->x87) {
  case kX86pX87InsnLoad:
    /* FLD ST(7) reads the very register it pushes to: always a stack fault. */
    return o->kind == kX86pOperandSt ? (unsigned)o->reg != X86P_X87_REGS - 1u : o->size != 10;
  case kX86pX87InsnStore:
    /* The ten-byte forms copy an ext80 value; the run holds binary64. */
    return o->kind == kX86pOperandSt || o->size != 10;
  case kX86pX87InsnArith:
  case kX86pX87InsnCompare:
    return insn->x87 != kX86pX87InsnArith || insn->x87_op <= (uint8_t)kX86pX87Div;
  case kX86pX87InsnLoadInt:
    return o->size == 2 || o->size == 4;
  case kX86pX87InsnCompareInt:
  case kX86pX87InsnExchange:
  case kX86pX87InsnChangeSign:
  case kX86pX87InsnAbs:
  case kX86pX87InsnConstZero:
  case kX86pX87InsnConstOne:
    return 1;
  case kX86pX87InsnFn:
    return insn->x87_fn == kX86pX87FnSqrt;
  case kX86pX87InsnStoreStatus:
    return o->kind == kX86pOperandReg;
  default:
    return 0;
  }
}

/* Whether the run already knows `insn` finds a register empty that it reads,
   or full that it pushes to: its answer is the helper's. */
static int plainly_refused(const BlockCtx *c, const X86pInsn *insn) {
  const X86pOperand *o0 = &insn->operand[0];
  const X87RunSlot *slot = c->x87_run.slot;
  const int st0 = o0->kind == kX86pOperandSt ? o0->reg : 0;
  const unsigned other = insn->operands == 2 ? (unsigned)insn->operand[1].reg : 0u;
  switch (insn->x87) {
  case kX86pX87InsnLoadInt:
  case kX86pX87InsnConstZero:
  case kX86pX87InsnConstOne:
    return slot[slot_of(c, X86P_X87_REGS - 1u)].now == kOccupied;
  case kX86pX87InsnLoad:
    return slot[slot_of(c, X86P_X87_REGS - 1u)].now == kOccupied ||
           (o0->kind == kX86pOperandSt && slot[slot_of(c, (unsigned)st0)].now == kEmpty);
  case kX86pX87InsnStoreStatus:
    return 0;
  case kX86pX87InsnStore:
    return slot[slot_of(c, 0)].now == kEmpty;
  case kX86pX87InsnCompareInt:
    return slot[slot_of(c, 0)].now == kEmpty || slot[slot_of(c, compare_flags_index(insn))].now == kEmpty;
  case kX86pX87InsnCompare:
  case kX86pX87InsnExchange:
    return slot[slot_of(c, 0)].now == kEmpty || slot[slot_of(c, insn->operands ? (unsigned)st0 : 1u)].now == kEmpty;
  default:
    return slot[slot_of(c, other)].now == kEmpty || slot[slot_of(c, (unsigned)st0)].now == kEmpty;
  }
}

/* One more instruction's worth of every site list. */
static int has_room(const BlockCtx *c) {
  const X87Run *r = &c->x87_run;
  return r->nexits < MAX_INSNS && r->nsites + X87_REFUSALS <= sizeof r->sites / sizeof r->sites[0] &&
         r->nfetch + 2u <= sizeof r->fetch / sizeof r->fetch[0] &&
         r->nstore + 2u * X86P_X87_REGS <= sizeof r->store / sizeof r->store[0];
}

/* Keep `refusals`, all of which leave with the state `description` names. */
static void keep_exits(BlockCtx *c, const X87Slow *refusals, uint64_t description, uint32_t eip) {
  X87Run *r = &c->x87_run;
  X87RunExit *x;
  if (!refusals->refusal_count) {
    return;
  }
  if (!has_room(c)) {
    c->e->overflow = 1;
    return;
  }
  x = &r->exits[r->nexits++];
  x->description = description;
  x->eip = eip;
  x->first = r->nsites;
  x->count = refusals->refusal_count;
  memcpy(&r->sites[r->nsites], refusals->refusals, x->count * sizeof r->sites[0]);
  r->nsites += x->count;
  c->tail_reserve += X86P_A64_X87_EXIT_BYTES;
}

static int open_run(BlockCtx *c, X87Slow *refusals) {
  X86pA64Emit *e = c->e;
  const size_t need = X86P_JIT_WORST_CASE_INSN_BYTES + X86P_JIT_EPILOGUE_BYTES + c->tail_reserve +
                      X86P_A64_X87_CACHE_BYTES + X86P_A64_X87_EXIT_BYTES;
  if (!c->x87_run.reserved) {
    if (e->len + need > e->cap) {
      return 0;
    }
    c->x87_run.reserved = 1;
    c->tail_reserve += X86P_A64_X87_CACHE_BYTES;
  }
  memset(c->x87_run.slot, 0, sizeof c->x87_run.slot);
  c->x87_run.delta = 0;
  c->x87_run.dregs = 0;
  c->x87_run.open = 1;
  x87_base(c);
  if (!c->x87_run.mode_proven) {
    x87_require_double_mode(c, refusals);
    c->x87_run.mode_proven = 1;
  }
  return 1;
}

int emit_x87_cached(BlockCtx *c, const X86pInsn *insn, uint32_t eip, uint32_t count) {
  X87Slow refusals = {0};
  uint64_t description = 0;
  if (!c->x87_double || count == 0 || !takes(insn) || !has_room(c)) {
    return 0;
  }
  if (c->x87_run.open) {
    if (plainly_refused(c, insn)) {
      return 0;
    }
    description = describe(c);
  } else if (!open_run(c, &refusals)) {
    return 0;
  }
  switch (insn->x87) {
  case kX86pX87InsnLoad:
  case kX86pX87InsnLoadInt:
    form_load(c, insn, eip, &refusals);
    break;
  case kX86pX87InsnStore:
    if (insn->operand[0].kind == kX86pOperandMem) {
      form_store_mem(c, insn, eip, &refusals);
    } else {
      form_store_reg(c, insn, &refusals);
    }
    break;
  case kX86pX87InsnArith:
    form_arith(c, insn, eip, &refusals);
    break;
  case kX86pX87InsnCompare:
    form_compare(c, insn, eip, &refusals);
    break;
  case kX86pX87InsnCompareInt:
    form_compare_flags(c, insn, &refusals);
    break;
  case kX86pX87InsnExchange:
    form_exchange(c, insn, &refusals);
    break;
  case kX86pX87InsnFn:
    form_sqrt(c, &refusals);
    break;
  case kX86pX87InsnStoreStatus:
    form_status_ax(c);
    break;
  case kX86pX87InsnConstZero:
  case kX86pX87InsnConstOne:
    form_constant(c, insn, &refusals);
    break;
  default:
    form_sign(c, insn, &refusals);
    break;
  }
  keep_exits(c, &refusals, description, eip);
  return 1;
}

/* A form that neither names an MMX register nor empties that file, which is
   the x87 one. A helper it calls keeps D8-D15, as every callee must. */
static int leaves_x87_alone(const X86pInsn *insn) {
  int i;
  for (i = 0; i < insn->operands; i++) {
    if (insn->operand[i].kind == kX86pOperandMmx) {
      return 0;
    }
  }
  return insn->simd != (uint8_t)kX86pSimdEmms && insn->simd != (uint8_t)kX86pSimdPf;
}

int x87_cache_spans(const BlockCtx *c, const X86pInsn *insn) {
  if (!has_room(c)) {
    return 0;
  }
  switch (insn->op) {
  case kX86pInsnNop:
  case kX86pInsnMov:
  case kX86pInsnMovzx:
  case kX86pInsnMovsx:
  case kX86pInsnXchg:
  case kX86pInsnSetcc:
  case kX86pInsnLea:
  case kX86pInsnCdq:
  case kX86pInsnCwde:
  case kX86pInsnBswap:
  case kX86pInsnAlu:
  case kX86pInsnAluUnary:
  case kX86pInsnImul:
  case kX86pInsnPush:
  case kX86pInsnPop:
    return 1;
  case kX86pInsnSimd:
    return leaves_x87_alone(insn);
  case kX86pInsnX87:
    return insn->x87 == (uint8_t)kX86pX87InsnWait;
  default:
    return 0;
  }
}

void x87_cache_span_begin(BlockCtx *c) {
  c->x87_run.faults_before = c->nfaults;
}

void x87_cache_span_end(BlockCtx *c, uint32_t insn_eip) {
  X87Slow refusals = {0};
  if (!c->x87_run.open) {
    return;
  }
  while (c->nfaults > c->x87_run.faults_before) {
    x87_refuse(c, &refusals, c->faults[--c->nfaults]);
  }
  keep_exits(c, &refusals, describe(c), insn_eip);
}

void emit_x87_cache_flush(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  int based = 0;
  unsigned k;
  if (!c->x87_run.open) {
    return;
  }
  for (k = 0; k < X86P_X87_REGS; k++) {
    const X87RunSlot *s = slot_at(c, k);
    if (s->now == kOccupied && s->dirty) {
      x86p_a64_emit_fmov_x_d(e, kA64X5, host_d(s));
      x86p_a64_emit_mov_w_imm32(e, kA64X3, k);
      call_routine(
          c, c->x87_run.store, &c->x87_run.nstore, (unsigned)(sizeof c->x87_run.store / sizeof c->x87_run.store[0]));
      based = 1; /* the routine leaves X87B set */
    }
  }
  for (k = 0; k < X86P_X87_REGS; k++) {
    if (tag_action(slot_at(c, k)) == kTagEmpty) {
      if (!based) {
        x87_base(c);
        based = 1;
      }
      load_entry_top(e, kA64X7);
      x86p_a64_emit_alu_w_imm(e, kA64Add, kA64X7, k);
      x86p_a64_emit_alu_w_imm(e, kA64And, kA64X7, X86P_X87_REGS - 1u);
      x86p_a64_emit_alu_x_x_lsl(e, kA64Add, kA64X7, X87B, kA64X7, 0);
      x86p_a64_emit_mov_w_imm32(e, kA64X6, (uint32_t)kX86pX87TagEmpty);
      x86p_a64_emit_store8_reg(e, kA64X7, (int32_t)offsetof(X86pX87, tag), kA64X6);
    }
  }
  if (c->x87_run.delta) {
    load_entry_top(e, kA64X6);
    x86p_a64_emit_alu_w_imm(e, kA64Add, kA64X6, c->x87_run.delta);
    x86p_a64_emit_alu_w_imm(e, kA64And, kA64X6, X86P_X87_REGS - 1u);
    x86p_a64_emit_store8_reg(e, CPU_REG, (int32_t)(offsetof(X86pCpu, x87) + offsetof(X86pX87, top)), kA64X6);
  }
  c->x87_run.open = 0;
}

/* ---- the tail ------------------------------------------------------------------------- */

/* X4 = the unit, X3 = the address of slot W3's register, X7 = X4 + its number. */
static void locate_slot(X86pA64Emit *e) {
  x86p_a64_emit_lea64(e, X87B, CPU_REG, (int32_t)offsetof(X86pCpu, x87));
  load_entry_top(e, kA64X7);
  x86p_a64_emit_alu_w_w(e, kA64Add, kA64X3, kA64X7);
  x86p_a64_emit_alu_w_imm(e, kA64And, kA64X3, X86P_X87_REGS - 1u);
  x86p_a64_emit_alu_x_x_lsl(e, kA64Add, kA64X7, X87B, kA64X3, 0);
  x86p_a64_emit_alu_x_x_lsl(e, kA64Add, kA64X3, X87B, kA64X3, 4);
}

/* Slot W3 = the binary64 bits in X5, a zero or a normal, and its tag valid. */
static void emit_store_routine(X86pA64Emit *e) {
  X86pA64EmitSite zero;
  locate_slot(e);
  x86p_a64_emit_ubfx_x(e, kA64X6, kA64X5, 52, 11);
  x86p_a64_emit_lsl_x_imm(e, EA_REG, kA64X5, 11);
  zero = x86p_a64_emit_cbz_w(e, kA64X6);
  x86p_a64_emit_orr_x_bit(e, EA_REG, 63);
  x86p_a64_emit_alu_w_imm(e, kA64Add, kA64X6, (uint32_t)(X86P_EXT80_BIAS - 1023));
  x86p_a64_emit_bind(e, zero);
  x86p_a64_emit_lsr_x_imm(e, kA64X5, kA64X5, 63);
  x86p_a64_emit_alu_w_w_lsl(e, kA64Orr, kA64X6, kA64X6, kA64X5, 15);
  x86p_a64_emit_store64(e, kA64X3, 0, EA_REG);
  x86p_a64_emit_store64(e, kA64X3, 8, kA64X6);
  x86p_a64_emit_mov_w_imm32(e, kA64X6, (uint32_t)kX86pX87TagValid);
  x86p_a64_emit_store8_reg(e, kA64X7, (int32_t)offsetof(X86pX87, tag), kA64X6);
  x86p_a64_emit_ret(e);
}

/* D0 = slot W3's value rounded to binary64, X1 its significand; W0 = 1 when it
   is empty or the narrowing refuses it. */
static void emit_fetch_routine(X86pA64Emit *e) {
  X86pA64EmitSite occupied;
  locate_slot(e);
  x86p_a64_emit_load8_zx(e, kA64X0, kA64X7, (int32_t)offsetof(X86pX87, tag));
  occupied = x86p_a64_emit_tbz(e, kA64X0, 0);
  x86p_a64_emit_mov_w_imm32(e, kA64X0, 1u);
  x86p_a64_emit_ret(e);
  x86p_a64_emit_bind(e, occupied);
  x87_emit_narrow_routine(e);
}

static void emit_exits(BlockCtx *c) {
  X86pA64Emit *e = c->e;
  X86pA64EmitSite common[MAX_INSNS];
  const unsigned n = c->x87_run.nexits;
  unsigned i;
  unsigned k;
  for (i = 0; i < n; i++) {
    const X87RunExit *x = &c->x87_run.exits[i];
    for (k = 0; k < x->count; k++) {
      x86p_a64_emit_bind(e, c->x87_run.sites[x->first + k]);
    }
    x86p_a64_emit_mov_x_imm64(e, kA64X1, x->description);
    x86p_a64_emit_mov_w_imm32(e, kA64X3, x->eip);
    common[i] = x86p_a64_emit_b(e);
  }
  if (!n) {
    return;
  }
  for (i = 0; i < n; i++) {
    x86p_a64_emit_bind(e, common[i]);
  }
  x86p_a64_emit_store32(e, CPU_REG, (int32_t)offsetof(X86pCpu, eip), kA64X3);
  x86p_a64_emit_lea64(e, kA64X0, CPU_REG, (int32_t)offsetof(X86pCpu, x87));
  for (i = X86P_X87_REGS; i >= 2; i -= 2) {
    x86p_a64_emit_push_pair_d(e, FIRST_D + i - 2, FIRST_D + i - 1);
  }
  x86p_a64_emit_lea64(e, kA64X2, kA64Sp, 0);
  emit_call(e, (void *)&write_back);
  x86p_a64_emit_add_sp_imm(e, X86P_X87_REGS * 8u);
  x86p_a64_emit_mov_w_imm32(e, kA64X0, (uint32_t)kX86pJitExitBlockEnd);
  emit_frame_return(c);
}

void emit_x87_cache_tail(BlockCtx *c) {
  unsigned i;
  emit_exits(c);
  if (c->x87_run.nfetch) {
    for (i = 0; i < c->x87_run.nfetch; i++) {
      x86p_a64_emit_bind(c->e, c->x87_run.fetch[i]);
    }
    emit_fetch_routine(c->e);
  }
  if (c->x87_run.nstore) {
    for (i = 0; i < c->x87_run.nstore; i++) {
      x86p_a64_emit_bind(c->e, c->x87_run.store[i]);
    }
    emit_store_routine(c->e);
  }
}

#else

/* No ext80 register file: the inline forms have nothing to cache either. */
int emit_x87_cached(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, uint32_t count) {
  (void)c;
  (void)insn;
  (void)insn_eip;
  (void)count;
  return 0;
}
int x87_cache_spans(const BlockCtx *c, const X86pInsn *insn) {
  (void)c;
  (void)insn;
  return 1;
}
void x87_cache_span_begin(BlockCtx *c) {
  (void)c;
}
void x87_cache_span_end(BlockCtx *c, uint32_t insn_eip) {
  (void)c;
  (void)insn_eip;
}
void emit_x87_cache_flush(BlockCtx *c) {
  (void)c;
}
void emit_x87_cache_tail(BlockCtx *c) {
  (void)c;
}

#endif
