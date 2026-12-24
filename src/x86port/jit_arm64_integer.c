/* AArch64 integer arithmetic emission. The shared ALU semantic owner handles
 * operations that require a helper; this module owns emitted operand access,
 * lazy-flag updates, carry preservation, and arithmetic-fault registration. */
#include "jit_arm64_integer.h"
#include "alu.h"
#include "multiply.h"

/* "cmp DST, [base+disp]" has no single AArch64 instruction: load the operand
   into the encoder's other scratch (X8) and compare. Only ever the second of
   a two-instruction sequence with nothing live in X8 across it. */
static void emit_cmp_w_mem(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg base, int32_t disp) {
  x86p_a64_emit_load32(e, kA64X8, base, disp);
  x86p_a64_emit_cmp_w_w(e, a, kA64X8);
}

static void note_divide_fault(BlockCtx *c, X86pA64EmitSite site) {
  if (c->ndivide_faults < sizeof c->divide_faults / sizeof c->divide_faults[0]) {
    c->divide_faults[c->ndivide_faults++] = site;
    return;
  }
  c->e->overflow = 1;
}

/* Which host ALU opcode computes a guest ALU op, and which flag kind it
   records -- identical mapping to jit_x64.c's inline_alu_shape, targeting
   X86pA64Alu. CMP maps to a plain Sub with writes_dest=0, exactly as x64
   maps it to Sub rather than exposing a distinct "compare" opcode: the guest
   destination is simply never written back. */
int inline_alu_shape(uint8_t alu, X86pA64Alu *host, X86pFlagKind *kind, int *writes_dest) {
  *writes_dest = 1;
  switch (alu) {
  case kX86pAluAdd:
    *host = kA64Add;
    *kind = kX86pFlagsAdd;
    return 1;
  case kX86pAluSub:
    *host = kA64Sub;
    *kind = kX86pFlagsSub;
    return 1;
  case kX86pAluCmp:
    *host = kA64Sub;
    *kind = kX86pFlagsSub;
    *writes_dest = 0;
    return 1;
  case kX86pAluOr:
    *host = kA64Orr;
    *kind = kX86pFlagsLogic;
    return 1;
  case kX86pAluAnd:
    *host = kA64And;
    *kind = kX86pFlagsLogic;
    return 1;
  case kX86pAluTest:
    *host = kA64And;
    *kind = kX86pFlagsLogic;
    *writes_dest = 0;
    return 1;
  case kX86pAluXor:
    *host = kA64Eor;
    *kind = kX86pFlagsLogic;
    return 1;
  default:
    return 0;
  }
}

_Static_assert(offsetof(X86pFlags, b) == offsetof(X86pFlags, a) + 4u, "a and b form one pair store");
_Static_assert(offsetof(X86pFlags, w) == offsetof(X86pFlags, kind) + 1u, "kind and w form one halfword");

static void store_flags(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b, X86pA64Reg r, int kind, int w) {
  x86p_a64_emit_store_pair32(e, CPU_REG, FLAG_A, a, b);
  x86p_a64_emit_store32(e, CPU_REG, FLAG_R, r);
  x86p_a64_emit_store16_imm(e, CPU_REG, FLAG_KIND, (uint16_t)((unsigned)kind | ((unsigned)w << 8)));
}

/* NZCV holds FCMP a, b, and keeps it: X0 = the EFLAGS word x86p_sse_compare_flags and
   x86p_x87_compare_flags record, X1 = 0, and the carry stored. */
static void emit_compare_word(X86pA64Emit *e) {
  x86p_a64_emit_mov_w_imm32(e, kA64X0, X86P_EFLAGS_FIXED);
  x86p_a64_emit_mov_w_imm32(e, kA64X1, X86P_EFLAGS_FIXED | X86P_CF);
  x86p_a64_emit_csel_w(e, kA64CondMi, kA64X0, kA64X1, kA64X0);
  x86p_a64_emit_mov_w_imm32(e, kA64X1, X86P_EFLAGS_FIXED | X86P_ZF);
  x86p_a64_emit_csel_w(e, kA64CondEq, kA64X0, kA64X1, kA64X0);
  x86p_a64_emit_mov_w_imm32(e, kA64X1, X86P_EFLAGS_FIXED | X86P_ZF | X86P_PF | X86P_CF);
  x86p_a64_emit_csel_w(e, kA64CondVs, kA64X0, kA64X1, kA64X0);
  x86p_a64_emit_mov_w_w(e, kA64X2, kA64X0);
  x86p_a64_emit_alu_w_imm(e, kA64And, kA64X2, X86P_CF);
  x86p_a64_emit_store8_reg(e, CPU_REG, FLAG_CARRY_IN, kA64X2);
  x86p_a64_emit_mov_w_imm32(e, kA64X1, 0u);
}

void emit_sunk_flags(BlockCtx *c) {
  const X86pA64SunkFlags *f = &c->sunk;
  if (f->on) {
    if (f->compare) {
      emit_compare_word(c->e);
      store_flags(c->e, kA64X0, kA64X1, kA64X1, (int)kX86pFlagsExplicit, 4);
    } else {
      store_flags(c->e, f->a, f->b, f->r, f->kind, f->w);
    }
    c->sunk.on = 0;
  }
}

void emit_record_flags(BlockCtx *c, X86pA64Reg a, X86pA64Reg b, X86pA64Reg r, int kind, int w) {
  if (c->sink_flags) {
    c->sunk = (X86pA64SunkFlags){.on = 1, .a = a, .b = b, .r = r, .kind = kind, .w = w};
  } else {
    store_flags(c->e, a, b, r, kind, w);
  }
  c->flag_regs_out.a = (int)a;
  c->flag_regs_out.b = (int)b;
  c->flag_regs_out.r = (int)r;
}

void emit_record_compare(BlockCtx *c) {
  emit_compare_word(c->e);
  emit_record_flags(c, kA64X0, kA64X1, kA64X1, (int)kX86pFlagsExplicit, 4);
}

void emit_sink_compare(BlockCtx *c) {
  c->sunk = (X86pA64SunkFlags){.on = 1, .compare = 1};
  c->flag_regs_out = x86p_a64_flags_in_memory();
  c->flag_regs_out.compare = 1;
}

/*
 * Store `carry_in`: the CF the flag state held BEFORE this operation
 * overwrites it -- see jit_x64.c's emit_compute_carry_in for the full
 * rationale. The derivations mirror x86p_flag_cf exactly, at w == 4.
 */
static int emit_compute_carry_in(X86pA64Emit *e, int last_kind) {
  switch (last_kind) {
  case kX86pFlagsNone:
  case kX86pFlagsLogic:
    x86p_a64_emit_mov_w_imm32(e, CARRY_REG, 0u);
    return 0;
  case kX86pFlagsAdd:
    /* CF = r < a, unsigned */
    x86p_a64_emit_load32(e, CARRY_REG, CPU_REG, FLAG_R);
    emit_cmp_w_mem(e, CARRY_REG, CPU_REG, FLAG_A);
    x86p_a64_emit_cset_w(e, kA64CondCc, CARRY_REG);
    return 0;
  case kX86pFlagsExplicit:
    /* A real EFLAGS word, which ADC and SBB leave behind: CF is bit 0. */
    x86p_a64_emit_load32(e, CARRY_REG, CPU_REG, FLAG_A);
    x86p_a64_emit_alu_w_imm(e, kA64And, CARRY_REG, X86P_CF);
    return 0;
  case kX86pFlagsInc:
  case kX86pFlagsDec:
    /* PRESERVED: the carry the state already holds IS the carry. */
    x86p_a64_emit_load8_zx(e, CARRY_REG, CPU_REG, FLAG_CARRY_IN);
    return 0;
  case kX86pFlagsSub:
    /* CF = a < b, unsigned */
    x86p_a64_emit_load32(e, CARRY_REG, CPU_REG, FLAG_A);
    emit_cmp_w_mem(e, CARRY_REG, CPU_REG, FLAG_B);
    x86p_a64_emit_cset_w(e, kA64CondCc, CARRY_REG);
    return 0;
  default:
    /* Unknown predecessor: ask the one authority. Once per block. */
    x86p_a64_emit_lea64(e, kA64X0, CPU_REG, flags_off());
    emit_call(e, (void *)&x86p_flag_cf);
    x86p_a64_emit_mov_w_w(e, CARRY_REG, kA64X0);
    return 1;
  }
}

static uint32_t width_mask(int w) {
  return (w == 1) ? 0xFFu : ((w == 2) ? 0xFFFFu : 0xFFFFFFFFu);
}

/* dst = a <host> b, or a <host> imm when there is no `b` in a register. */
static void emit_alu_result(X86pA64Emit *e, X86pA64Alu host, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b, uint32_t imm) {
  if (b != kA64RegCount) {
    x86p_a64_emit_alu_w_w_w(e, host, dst, a, b);
    return;
  }
  if (host == kA64Add || host == kA64Sub ? x86p_a64_emit_add_sub_w_imm(e, host == kA64Sub, dst, a, imm)
                                         : x86p_a64_emit_logic_w_imm(e, host, dst, a, imm)) {
    return;
  }
  x86p_a64_emit_mov_w_imm32(e, kA64X1, imm);
  x86p_a64_emit_alu_w_w_w(e, host, dst, a, kA64X1);
}

/*
 * The inlined ALU form: native host arithmetic plus the lazy tuple written
 * directly, with no call at all. A dword register operand is read in its own
 * host register; X0 and X1 hold any other, and X2 a result that cannot go
 * straight to its destination.
 *
 * A binary ALU operation records Add, Sub or Logic, and
 * x86p_flags_carry_in_is_live says none of those ever reads carry_in again,
 * so none is derived or stored; only INC and DEC below pay for it.
 */
void emit_alu_inline(BlockCtx *c,
                     const X86pInsn *insn,
                     X86pA64Alu host,
                     X86pFlagKind kind,
                     int writes_dest,
                     int flags_dead,
                     uint32_t insn_eip) {
  X86pA64Emit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  const int w = dst->size;
  const int mem_dst = dst->kind == kX86pOperandMem;
  const uint32_t imm = src->imm & width_mask(w);
  /* A dword register destination, which a dead tuple lets the result reach
     directly. */
  const int to_reg = writes_dest && !mem_dst && w == 4;
  X86pA64Reg a = kA64X0;
  X86pA64Reg b = kA64X1;
  X86pA64Reg r = to_reg && flags_dead ? guest_reg(dst->reg) : kA64X2;

  if (mem_dst && writes_dest) {
    emit_mem_prepare_w(c, dst, insn_eip, w);
    emit_host_load(c, a, dst, w);
  } else if (mem_dst) {
    emit_guest_load(c, a, dst, insn_eip, w);
  }
  if (src->kind == kX86pOperandMem) {
    emit_guest_load(c, b, src, insn_eip, w);
  } else if (src->kind == kX86pOperandReg) {
    b = emit_reg_value(e, src, w, kA64X1);
  } else if (flags_dead) {
    b = kA64RegCount;
  } else if (imm == 0u) {
    b = (X86pA64Reg)31; /* WZR in every place `b` is read */
  } else {
    x86p_a64_emit_mov_w_imm32(e, b, imm);
  }
  if (!mem_dst) {
    a = emit_reg_value(e, dst, w, kA64X0);
    if (to_reg && !flags_dead && (kind != kX86pFlagsLogic || c->sink_flags)) {
      /* The tuple is read after the result replaces the operand. */
      x86p_a64_emit_mov_w_w(e, kA64X0, a);
      b = b == a ? kA64X0 : b;
      a = kA64X0;
    }
  }

  if (a == b && (host == kA64Sub || host == kA64Eor)) {
    x86p_a64_emit_mov_w_imm32(e, r, 0u);
  } else if (a == b && flags_dead == 0 && w == 4 && !to_reg && (host == kA64And || host == kA64Orr)) {
    r = a; /* TEST reg, reg */
  } else {
    emit_alu_result(e, host, r, a, b, imm);
    if (w != 4) {
      x86p_a64_emit_alu_w_imm(e, kA64And, r, width_mask(w));
    }
  }

  if (!flags_dead) {
    emit_record_flags(c, a, b, r, kind, w);
  }
  if (!writes_dest) {
    return;
  }
  if (mem_dst) {
    emit_host_store(c, dst, r, w);
    return;
  }
  if (r == guest_reg(dst->reg)) {
    emit_wrote_reg(e, dst->reg);
    return;
  }
  emit_store_w(e, CPU_REG, reg_off_w(dst->reg, w), r, w);
  if (w == 4 && kind == kX86pFlagsLogic && !c->sink_flags) {
    /* The operands' registers may be the one just written. */
    c->flag_regs_out.a = X86P_A64_FLAG_IN_MEMORY;
    c->flag_regs_out.b = X86P_A64_FLAG_IN_MEMORY;
  }
}

/*
 * SHL, SHR and SAR on the host, recording the tuple x86p_alu records: the
 * masked operand, the masked count, the result and the kind -- see
 * jit_x64_alu.c's emit_shift_inline, which this mirrors. Every flag is still
 * derived from that tuple by flags.c; only the arithmetic moved. Before this,
 * every shift was a call to x86p_alu through emit_alu_helper.
 *
 * A count of zero (after the architectural five-bit mask) writes no flags and
 * leaves the destination alone, so it keeps only a memory operand's bounds
 * check: known at translation for an immediate, tested at run time for CL.
 *
 * The narrow widths come out of the 32-bit host shift unchanged: the operand
 * is loaded zero-extended, so LSR cannot pull in stray bits and LSL's are
 * masked off; ASR sign-extends first, so a count past the width fills with the
 * sign as x86p_alu's does. The count is at most 31, inside the 32-bit
 * register's range, so the hardware's modulo-32 never applies.
 *
 * carry_in is not stored: x86p_flags_carry_in_is_live says a shift kind never
 * reads it, exactly as for the binary operations in emit_alu_inline.
 */
int emit_shift_inline(BlockCtx *c, const X86pInsn *insn, int flags_dead, uint32_t insn_eip) {
  X86pA64Emit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  const int w = dst->size;
  const int by_cl = src->kind != kX86pOperandImm;
  const uint32_t count = src->imm & 0x1Fu;
  const X86pA64Shift op = insn->alu == (uint8_t)kX86pAluShl   ? kA64Lsl
                          : insn->alu == (uint8_t)kX86pAluShr ? kA64Lsr
                                                              : kA64Asr;
  const X86pFlagKind kind = op == kA64Lsl ? kX86pFlagsShl : op == kA64Lsr ? kX86pFlagsShr : kX86pFlagsSar;
  X86pA64EmitSite zero = {0};

  if (by_cl) {
    c->sink_flags = 0; /* recorded on one of two paths */
  }

  if (dst->kind == kX86pOperandMem) {
    /* Even at a zero count: the access still happens, and faults. */
    emit_mem_prepare_w(c, dst, insn_eip, w);
  }
  if (!by_cl && count == 0u) {
    return SHIFT_FLAGS_UNCHANGED;
  }
  if (flags_dead && w == 4 && dst->kind == kX86pOperandReg) {
    /* The host takes a register count modulo 32 too, and a count of zero
       leaves the value: nothing to test. */
    const X86pA64Reg reg = guest_reg(dst->reg);
    if (by_cl) {
      x86p_a64_emit_shift_w_w(e, op, reg, reg, guest_reg(kX86pEcx));
    } else if (op == kA64Lsl) {
      x86p_a64_emit_shl_w_imm(e, reg, (uint8_t)count);
    } else if (op == kA64Lsr) {
      x86p_a64_emit_lsr_w_imm(e, reg, (uint8_t)count);
    } else {
      x86p_a64_emit_sar_w_imm(e, reg, (uint8_t)count);
    }
    emit_wrote_reg(e, dst->reg);
    return by_cl ? SHIFT_FLAGS_UNKNOWN : (int)kind;
  }
  if (dst->kind == kX86pOperandMem) {
    emit_host_load(c, kA64X0, dst, w);
  } else {
    emit_load_w(e, kA64X0, CPU_REG, reg_off_w(dst->reg, w), w);
  }
  if (by_cl) {
    emit_load_w(e, kA64X1, CPU_REG, reg_off_w(src->reg, src->size), src->size);
    x86p_a64_emit_alu_w_imm(e, kA64And, kA64X1, 0x1Fu);
    zero = x86p_a64_emit_cbz_w(e, kA64X1);
  } else {
    x86p_a64_emit_mov_w_imm32(e, kA64X1, count);
  }

  x86p_a64_emit_mov_w_w(e, kA64X2, kA64X0);
  if (op == kA64Asr && w != 4) {
    x86p_a64_emit_shl_w_imm(e, kA64X2, (uint8_t)(32 - 8 * w));
    x86p_a64_emit_sar_w_imm(e, kA64X2, (uint8_t)(32 - 8 * w));
  }
  x86p_a64_emit_shift_w_w(e, op, kA64X2, kA64X2, kA64X1);
  if (op != kA64Lsr && w != 4) {
    x86p_a64_emit_alu_w_imm(e, kA64And, kA64X2, width_mask(w));
  }

  if (!flags_dead) {
    emit_record_flags(c, kA64X0, kA64X1, kA64X2, kind, w);
  }
  if (dst->kind == kX86pOperandMem) {
    emit_host_store(c, dst, kA64X2, w);
  } else {
    emit_store_w(e, CPU_REG, reg_off_w(dst->reg, w), kA64X2, w);
  }
  if (by_cl) {
    /* A zero count skips here with the tuple unwritten, so the registers
       describe it on one path only. */
    x86p_a64_emit_bind(e, zero);
    c->flag_regs_out = x86p_a64_flags_in_memory();
    return SHIFT_FLAGS_UNKNOWN;
  }
  return (int)kind;
}

void emit_cdq(X86pA64Emit *e) {
  x86p_a64_emit_sbfx_w(e, guest_reg(kX86pEdx), guest_reg(kX86pEax), 31u, 1u);
  emit_wrote_reg(e, kX86pEdx);
}

void emit_cwde(X86pA64Emit *e) {
  x86p_a64_emit_sbfx_w(e, guest_reg(kX86pEax), guest_reg(kX86pEax), 0u, 16u);
  emit_wrote_reg(e, kX86pEax);
}

void emit_bswap(X86pA64Emit *e, int reg) {
  x86p_a64_emit_rev_w(e, guest_reg(reg));
  emit_wrote_reg(e, reg);
}

/* This helper owns only one already-decoded operation's value semantics --
   identical to jit_x64.c's jit_div32. */
static int jit_div32(X86pCpu *cpu, uint32_t divisor, uint32_t signed_divide) {
  uint32_t quotient = 0u;
  uint32_t remainder = 0u;

  int ok = signed_divide
               ? x86p_alu_idiv(cpu->reg[kX86pEdx], cpu->reg[kX86pEax], divisor, 4, &quotient, &remainder, &cpu->flags)
               : x86p_alu_div(cpu->reg[kX86pEdx], cpu->reg[kX86pEax], divisor, 4, &quotient, &remainder, &cpu->flags);
  if (!ok) {
    return 0;
  }
  cpu->reg[kX86pEax] = quotient;
  cpu->reg[kX86pEdx] = remainder;
  return 1;
}

void emit_div32(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int signed_divide) {
  const X86pOperand *divisor = &insn->operand[0];
  X86pA64EmitSite failed;

  if (divisor->kind == kX86pOperandMem) {
    emit_guest_load(c, kA64X1, divisor, insn_eip, 4);
  } else {
    x86p_a64_emit_load32(c->e, kA64X1, CPU_REG, reg_off(divisor->reg));
  }
  x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X2, (uint32_t)signed_divide);
  emit_cpu_call(c->e, (void *)&jit_div32);
  x86p_a64_emit_tst_w_w(c->e, kA64X0, kA64X0);
  x86p_a64_emit_mov_w_imm32(c->e, FAULTPC_REG, insn_eip);
  failed = x86p_a64_emit_bcc(c->e, kA64CondEq);
  note_divide_fault(c, failed);
}

/* IMUL r, r/m[, imm] at 16 or 32 bits; see jit_x64.c's emit_imul_to_register
   for why the r/m operand is read first. With its flags dead the product is
   one MUL: the destination keeps only the low half, which does not depend on
   signedness, and only the flags (CF and OF: whether it fit) need
   x86p_imul_to_register. */
void emit_imul_to_register(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int flags_dead) {
  const X86pOperand *destination = &insn->operand[0];
  const X86pOperand *source = &insn->operand[1];
  const int width = destination->size;
  const X86pA64Reg source_arg = insn->operands == 2 ? kA64X2 : kA64X1;

  if (flags_dead) {
    X86pA64Reg a = kA64X1;
    X86pA64Reg b = kA64X2;
    if (source->kind == kX86pOperandMem) {
      emit_guest_load(c, kA64X1, source, insn_eip, width);
    } else {
      a = emit_reg_value(c->e, source, width, kA64X1);
    }
    if (insn->operands == 2) {
      b = emit_reg_value(c->e, destination, width, kA64X2);
    } else {
      x86p_a64_emit_mov_w_imm32(c->e, kA64X2, insn->operand[2].imm);
    }
    if (width == 4) {
      x86p_a64_emit_mul_w(c->e, guest_reg(destination->reg), a, b);
      emit_wrote_reg(c->e, destination->reg);
      return;
    }
    x86p_a64_emit_mul_w(c->e, kA64X0, a, b);
    emit_store_w(c->e, CPU_REG, reg_off_w(destination->reg, width), kA64X0, width);
    return;
  }

  if (source->kind == kX86pOperandMem) {
    emit_guest_load(c, source_arg, source, insn_eip, width);
  } else {
    emit_load_w(c->e, source_arg, CPU_REG, reg_off_w(source->reg, width), width);
  }
  if (insn->operands == 2) {
    emit_load_w(c->e, kA64X1, CPU_REG, reg_off_w(destination->reg, width), width);
  } else {
    x86p_a64_emit_mov_w_imm32(c->e, kA64X2, insn->operand[2].imm);
  }
  x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X3, (uint32_t)destination->reg);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X4, (uint32_t)width);
  emit_cpu_call(c->e, (void *)&x86p_imul_to_register);
}

/* INC, DEC, NEG and NOT -- see jit_x64.c's emit_alu_unary_inline for the CF
   preservation rationale. Returns the flag kind recorded, or -1 for NOT. */
int emit_alu_unary_inline(BlockCtx *c, const X86pInsn *insn, int last_kind, int flags_dead, uint32_t insn_eip) {
  const X86pOperand *o = &insn->operand[0];
  const int w = o->size;
  const int is_mem = (o->kind == kX86pOperandMem);
  X86pFlagKind kind;

  if (!is_mem && w == 4 && (flags_dead || insn->alu == (uint8_t)kX86pAluNot)) {
    const X86pA64Reg reg = guest_reg(o->reg);
    int recorded = -1;
    if (insn->alu == (uint8_t)kX86pAluNot) {
      x86p_a64_emit_alu_w_imm(c->e, kA64Eor, reg, 0xFFFFFFFFu);
    } else if (insn->alu == (uint8_t)kX86pAluNeg) {
      x86p_a64_emit_alu_w_w_w(c->e, kA64Sub, reg, (X86pA64Reg)31, reg); /* Rn = 31 is WZR */
      recorded = (int)kX86pFlagsSub;
    } else {
      recorded = insn->alu == (uint8_t)kX86pAluInc ? (int)kX86pFlagsInc : (int)kX86pFlagsDec;
      x86p_a64_emit_alu_w_imm(c->e, recorded == (int)kX86pFlagsInc ? kA64Add : kA64Sub, reg, 1u);
    }
    emit_wrote_reg(c->e, o->reg);
    return recorded;
  }
  if (insn->alu == (uint8_t)kX86pAluNot) {
    if (is_mem) {
      emit_mem_prepare_w(c, o, insn_eip, w);
      emit_host_load(c, kA64X0, o, w);
    } else {
      emit_load_w(c->e, kA64X0, CPU_REG, reg_off_w(o->reg, w), w);
    }
    x86p_a64_emit_alu_w_imm(c->e, kA64Eor, kA64X0, 0xFFFFFFFFu);
    if (w != 4) {
      x86p_a64_emit_alu_w_imm(c->e, kA64And, kA64X0, width_mask(w));
    }
    if (is_mem) {
      emit_host_store(c, o, kA64X0, w);
    } else {
      emit_store_w(c->e, CPU_REG, reg_off_w(o->reg, w), kA64X0, w);
    }
    return -1;
  }

  /* NEG records the Sub kind, which never reads carry_in again
     (x86p_flags_carry_in_is_live); only INC and DEC preserve CF through it. */
  const int carry_live = insn->alu != (uint8_t)kX86pAluNeg && !c->carry_unread;
  if (!flags_dead && carry_live) {
    c->flag_helper_calls += (unsigned)emit_compute_carry_in(c->e, last_kind);
  }

  if (is_mem) {
    emit_mem_prepare_w(c, o, insn_eip, w);
    if (!flags_dead && carry_live) {
      x86p_a64_emit_store8_reg(c->e, CPU_REG, FLAG_CARRY_IN, CARRY_REG);
    }
    emit_host_load(c, kA64X0, o, w);
  } else {
    if (!flags_dead && carry_live) {
      x86p_a64_emit_store8_reg(c->e, CPU_REG, FLAG_CARRY_IN, CARRY_REG);
    }
    emit_load_w(c->e, kA64X0, CPU_REG, reg_off_w(o->reg, w), w);
  }

  if (insn->alu == (uint8_t)kX86pAluNeg) {
    /* 0 - a, recorded as the SUB it is, so CF falls out of the borrow. */
    x86p_a64_emit_mov_w_imm32(c->e, kA64X1, 0u);
    x86p_a64_emit_alu_w_w(c->e, kA64Sub, kA64X1, kA64X0);
    kind = kX86pFlagsSub;
  } else {
    const int is_dec = insn->alu != (uint8_t)kX86pAluInc;
    (void)x86p_a64_emit_add_sub_w_imm(c->e, is_dec, kA64X1, kA64X0, 1u); /* 1 always encodes */
    kind = is_dec ? kX86pFlagsDec : kX86pFlagsInc;
  }
  if (w != 4) {
    x86p_a64_emit_alu_w_imm(c->e, kA64And, kA64X1, width_mask(w));
  }

  /* NEG's operands are (0, a); INC and DEC's are (a, 1). X0 holds the operand
     `a` throughout -- reused below whichever branch ran -- and X1 holds the
     result. */
  if (!flags_dead) {
    /* The constant operand goes through X2, which neither branch uses. */
    if (kind == kX86pFlagsSub) {
      x86p_a64_emit_mov_w_imm32(c->e, kA64X2, 0u);
      emit_record_flags(c, kA64X2, kA64X0, kA64X1, (int)kind, w);
    } else {
      x86p_a64_emit_mov_w_imm32(c->e, kA64X2, 1u);
      emit_record_flags(c, kA64X0, kA64X2, kA64X1, (int)kind, w);
    }
  }

  if (is_mem) {
    emit_host_store(c, o, kA64X1, w);
  } else {
    emit_store_w(c->e, CPU_REG, reg_off_w(o->reg, w), kA64X1, w);
  }
  return (int)kind;
}
