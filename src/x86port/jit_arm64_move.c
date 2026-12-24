/* jit_arm64_move.c -- guest memory operands, and the forms that only move data:
 * MOV, MOVZX, MOVSX, XCHG, LEA and the stack. A dword register is its host
 * register (guest_reg), so a load, a store or a copy is one instruction once
 * the address is formed. */
#include "jit_arm64_internal.h"

/* ---- addresses -------------------------------------------------------------- */

static unsigned scale_shift(uint8_t scale) {
  switch (scale) {
  case 2:
    return 1u;
  case 4:
    return 2u;
  case 8:
    return 3u;
  default:
    return 0u;
  }
}

static X86pA64Reg index_value(X86pA64Emit *e, const X86pOperand *o) {
  if (o->index_low_byte) {
    x86p_a64_emit_load8_zx(e, ADDR_TMP, CPU_REG, reg_off(o->index));
    return ADDR_TMP;
  }
  return guest_reg(o->index);
}

/* The register holding base + index * scale + disp, WITHOUT the segment base --
   what LEA computes: `into`, or a guest register that already is the address. */
static X86pA64Reg address_parts(X86pA64Emit *e, const X86pOperand *o, X86pA64Reg into) {
  const unsigned shift = scale_shift(o->scale);
  X86pA64Reg at = into;
  if (o->base >= 0) {
    at = guest_reg(o->base);
    if (o->index >= 0) {
      x86p_a64_emit_alu_w_w_lsl(e, kA64Add, into, at, index_value(e, o), shift);
      at = into;
    }
  } else if (o->index >= 0) {
    at = index_value(e, o);
    if (shift) {
      x86p_a64_emit_shl_w_w_imm(e, into, at, (uint8_t)shift);
      at = into;
    }
  } else {
    /* An absolute address is the displacement alone. */
    x86p_a64_emit_mov_w_imm32(e, into, (uint32_t)o->disp);
    return into;
  }
  if (o->disp != 0) {
    if (!x86p_a64_emit_add_sub_w_imm(e, 0, into, at, (uint32_t)o->disp)) {
      x86p_a64_emit_mov_w_imm32(e, kA64X9, (uint32_t)o->disp);
      x86p_a64_emit_alu_w_w_w(e, kA64Add, into, at, kA64X9);
    }
    at = into;
  }
  return at;
}

/* The linear address an ACCESS uses: the offset plus the segment base (FS/GS
   only -- see cpu.h on why the flat model is a contract). */
static X86pA64Reg linear_address(X86pA64Emit *e, const X86pOperand *o) {
  X86pA64Reg at = address_parts(e, o, EA_REG);
  if (o->seg == (uint8_t)kX86pSegFs || o->seg == (uint8_t)kX86pSegGs) {
    x86p_a64_emit_load32(e,
                         kA64X9,
                         CPU_REG,
                         o->seg == (uint8_t)kX86pSegFs ? (int32_t)offsetof(X86pCpu, fs_base)
                                                       : (int32_t)offsetof(X86pCpu, gs_base));
    x86p_a64_emit_alu_w_w_w(e, kA64Add, EA_REG, at, kA64X9);
    at = EA_REG;
  }
  return at;
}

void emit_effective_address(X86pA64Emit *e, const X86pOperand *o) {
  const X86pA64Reg at = linear_address(e, o);
  if (at != EA_REG) {
    x86p_a64_emit_mov_w_w(e, EA_REG, at);
  }
}

/* ---- the mapping --------------------------------------------------------------- */

/*
 * A span covering the whole space from guest 0 with a guard above it needs no
 * check for an access the guard is wide enough to catch -- jit_x64_mem.c's
 * plan_is_guarded, the same rule: no address lies outside the span, and the
 * only overrun lands on the guard, which the host VM faults as it faults every
 * unmapped page inside the span.
 */
static int plan_is_guarded(const MemPlan *plan, int w) {
  return plan->lo == 0u && plan->size == UINT32_MAX && (uint32_t)w <= plan->guard_above;
}

void note_fault(BlockCtx *c, X86pA64EmitSite site) {
  if (c->nfaults < sizeof c->faults / sizeof c->faults[0]) {
    c->faults[c->nfaults++] = site;
    return;
  }
  c->e->overflow = 1;
}

/*
 * The register holding the offset into the mapping of the `w` bytes at the
 * address in `at`: bounds-checked, unless the plan is guarded and the host
 * faults the overrun itself. Every guest access goes through here. The offset
 * is `at` itself when the mapping starts at 0, else ADDR_TMP.
 *
 * ONE unsigned compare covers both ends, exactly as jit_x64.c's -- CondHi
 * ("unsigned greater than", the AArch64 name for the same condition x64's
 * `ja` tests here) catches underflow and overflow together.
 */
static X86pA64Reg checked_offset(BlockCtx *c, X86pA64Reg at, uint32_t insn_eip, int w) {
  X86pA64Emit *e = c->e;
  const MemPlan *plan = &c->plan;
  if (plan_is_guarded(plan, w)) {
    return at;
  }
  x86p_a64_emit_mov_w_imm32(e, FAULTPC_REG, insn_eip);
  if (plan->lo != 0u) {
    x86p_a64_emit_mov_w_w(e, ADDR_TMP, at);
    x86p_a64_emit_alu_w_imm(e, kA64Sub, ADDR_TMP, plan->lo);
    at = ADDR_TMP;
  }
  if (plan->size < (uint32_t)w) {
    note_fault(c, x86p_a64_emit_b(e));
    return at;
  }
  x86p_a64_emit_cmp_w_imm(e, at, plan->size - (uint32_t)w);
  note_fault(c, x86p_a64_emit_bcc(e, kA64CondHi));
  return at;
}

/* HOSTPTR_REG = host + offset, from the base the prologue put in MEM_BASE_REG
   and the offset zero-extended by the add itself. */
void emit_checked_host_pointer(BlockCtx *c, uint32_t insn_eip, int w) {
  x86p_a64_emit_add_x_x_x(c->e, HOSTPTR_REG, MEM_BASE_REG, checked_offset(c, EA_REG, insn_eip, w));
}

void emit_mem_prepare_w(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip, int w) {
  x86p_a64_emit_add_x_x_x(c->e, HOSTPTR_REG, MEM_BASE_REG, checked_offset(c, linear_address(c->e, o), insn_eip, w));
}

int ebp_frame_after(int frame, const X86pInsn *insn) {
  const X86pOperand *const to = &insn->operand[0], *const from = &insn->operand[1];
  if (insn->op == (uint8_t)kX86pInsnLeave || insn->op == (uint8_t)kX86pInsnPopad) {
    return 0;
  }
  if (insn->op == (uint8_t)kX86pInsnXchg && from->kind == kX86pOperandReg && from->reg == (int)kX86pEbp) {
    return 0;
  }
  if (insn->op == (uint8_t)kX86pInsnPush || to->kind != kX86pOperandReg || to->size == 1u || to->reg != (int)kX86pEbp) {
    return frame;
  }
  if (insn->op == (uint8_t)kX86pInsnLea) {
    return from->base == (int)kX86pEsp || (frame && from->base == (int)kX86pEbp);
  }
  return insn->op == (uint8_t)kX86pInsnMov && from->kind == kX86pOperandReg && from->reg == (int)kX86pEsp;
}

/* Whether an access to `o` is ordered: guest threads run in parallel, and the
   operand is not in the thread's own stack or environment block. */
static int is_ordered(const BlockCtx *c, const X86pOperand *o) {
  return c->parallel && o->base != (int)kX86pEsp && !(c->ebp_frame && o->base == (int)kX86pEbp) &&
         o->seg != (uint8_t)kX86pSegFs && o->seg != (uint8_t)kX86pSegGs;
}

/* The host address of the operand, less the displacement the access itself is to
   add. That stays apart only where the edges of the space are guarded
   (X86pMem.edge_guard): a sum that wraps there faults either way. In `into`, or
   among the emitter's bases where the address is one register's; not ESP's,
   which every push moves. */
static X86pA64HostAt
emit_split_address(BlockCtx *c, X86pA64Reg into, const X86pOperand *o, uint32_t pc, int w, int fits) {
  X86pOperand at = *o;
  int32_t disp = 0;
  if (fits && (o->base >= 0 || o->index >= 0) && plan_is_guarded(&c->plan, w)) {
    disp = o->disp;
    at.disp = 0;
  }
  if (plan_is_guarded(&c->plan, w) && at.disp == 0 && at.base >= 0 && at.index < 0 && at.base != (int)kX86pEsp &&
      at.seg != (uint8_t)kX86pSegFs && at.seg != (uint8_t)kX86pSegGs) {
    int held = 0;
    const X86pA64Reg base = x86p_a64_emit_base(c->e, (unsigned)at.base, &held);
    if (!held) {
      x86p_a64_emit_add_x_x_x(c->e, base, MEM_BASE_REG, guest_reg(at.base));
    }
    return (X86pA64HostAt){base, disp};
  }
  x86p_a64_emit_add_x_x_x(c->e, into, MEM_BASE_REG, checked_offset(c, linear_address(c->e, &at), pc, w));
  return (X86pA64HostAt){into, disp};
}

/* For an ordered access, whose displacement is a signed byte offset. */
static X86pA64HostAt emit_ordered_address(BlockCtx *c, const X86pOperand *o, uint32_t pc, int w) {
  return emit_split_address(c, EA_REG, o, pc, w, x86p_a64_ordered_takes(o->disp) && c->plan.edge_guard >= 256u + 4u);
}

X86pA64HostAt emit_host_operand(BlockCtx *c, const X86pOperand *o, uint32_t pc, int w) {
  const int32_t limit = 4096 - 16;
  return emit_split_address(c,
                            HOSTPTR_REG,
                            o,
                            pc,
                            w,
                            o->disp >= -256 && o->disp <= limit && (o->disp <= 255 || o->disp % w == 0) &&
                                c->plan.edge_guard >= 4096u);
}

void emit_host_load(BlockCtx *c, X86pA64Reg dst, const X86pOperand *o, int w) {
  if (is_ordered(c, o)) {
    x86p_a64_emit_load_ordered(c->e, w, dst, HOSTPTR_REG, 0);
    return;
  }
  emit_load_w(c->e, dst, HOSTPTR_REG, 0, w);
}

void emit_host_store(BlockCtx *c, const X86pOperand *o, X86pA64Reg src, int w) {
  if (is_ordered(c, o)) {
    x86p_a64_emit_store_ordered(c->e, w, HOSTPTR_REG, 0, src);
    return;
  }
  emit_store_w(c->e, HOSTPTR_REG, 0, src, w);
}

void emit_guest_load(BlockCtx *c, X86pA64Reg dst, const X86pOperand *o, uint32_t pc, int w) {
  if (is_ordered(c, o)) {
    const X86pA64HostAt at = emit_ordered_address(c, o, pc, w);
    x86p_a64_emit_load_ordered(c->e, w, dst, at.base, at.disp);
    return;
  }
  x86p_a64_emit_load_at(c->e, w, dst, MEM_BASE_REG, checked_offset(c, linear_address(c->e, o), pc, w));
}

void emit_guest_store(BlockCtx *c, const X86pOperand *o, X86pA64Reg src, uint32_t pc, int w) {
  if (is_ordered(c, o)) {
    const X86pA64HostAt at = emit_ordered_address(c, o, pc, w);
    x86p_a64_emit_store_ordered(c->e, w, at.base, at.disp, src);
    return;
  }
  x86p_a64_emit_store_at(c->e, w, MEM_BASE_REG, checked_offset(c, linear_address(c->e, o), pc, w), src);
}

/* ---- the stack --------------------------------------------------------------------
 * Ordinary guest memory. A push or pop that faults leaves ESP alone, so where a
 * fault can reach the guest ESP moves only after the access; where none can,
 * it moves first and the push is two instructions. */

void emit_push_from(BlockCtx *c, X86pA64Reg src, uint32_t insn_eip) {
  X86pA64Emit *e = c->e;
  const X86pA64Reg esp = guest_reg(kX86pEsp);
  if (c->unobserved && src != esp) {
    x86p_a64_emit_alu_w_imm(e, kA64Sub, esp, 4u);
    x86p_a64_emit_store_at(e, 4, MEM_BASE_REG, checked_offset(c, esp, insn_eip, 4), src);
    return;
  }
  (void)x86p_a64_emit_add_sub_w_imm(e, 1, EA_REG, esp, 4u);
  x86p_a64_emit_store_at(e, 4, MEM_BASE_REG, checked_offset(c, EA_REG, insn_eip, 4), src);
  x86p_a64_emit_mov_w_w(e, esp, EA_REG);
  emit_wrote_reg(e, kX86pEsp);
}

/* ESP goes past the value and `release` more bytes: RET imm16's count, which
   is of the bytes ABOVE the return address. */
void emit_pop_to(BlockCtx *c, X86pA64Reg dst, uint32_t release, uint32_t insn_eip) {
  const X86pA64Reg esp = guest_reg(kX86pEsp);
  x86p_a64_emit_load_at(c->e, 4, dst, MEM_BASE_REG, checked_offset(c, esp, insn_eip, 4));
  x86p_a64_emit_alu_w_imm(c->e, kA64Add, esp, 4u + release);
  emit_wrote_reg(c->e, kX86pEsp);
}

void emit_push(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  const X86pOperand *o = &insn->operand[0];
  X86pA64Reg src = kA64X0;
  if (o->kind == kX86pOperandImm) {
    x86p_a64_emit_mov_w_imm32(c->e, kA64X0, x86p_sign_extend(o->imm, o->size));
  } else if (o->kind == kX86pOperandMem) {
    emit_guest_load(c, kA64X0, o, insn_eip, 4);
  } else {
    src = guest_reg(o->reg);
  }
  emit_push_from(c, src, insn_eip);
}

void emit_pop(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  const X86pOperand *o = &insn->operand[0];
  /* POP ESP keeps the value popped; a memory operand's address uses ESP as the
     pop left it. */
  if (o->kind == kX86pOperandReg && o->reg != (int)kX86pEsp) {
    emit_pop_to(c, guest_reg(o->reg), 0u, insn_eip);
    emit_wrote_reg(c->e, o->reg);
    return;
  }
  emit_pop_to(c, kA64X0, 0u, insn_eip);
  if (o->kind == kX86pOperandMem) {
    emit_guest_store(c, o, kA64X0, insn_eip, 4);
    return;
  }
  x86p_a64_emit_store32(c->e, CPU_REG, reg_off(o->reg), kA64X0);
}

void emit_leave(BlockCtx *c, uint32_t insn_eip) {
  X86pA64Emit *e = c->e;
  const X86pA64Reg esp = guest_reg(kX86pEsp);
  const X86pA64Reg ebp = guest_reg(kX86pEbp);
  x86p_a64_emit_mov_w_w(e, esp, ebp);
  emit_wrote_reg(e, kX86pEsp);
  emit_pop_to(c, ebp, 0u, insn_eip);
  emit_wrote_reg(e, kX86pEbp);
}

/* ---- moves -------------------------------------------------------------------------- */

void emit_lea(BlockCtx *c, const X86pInsn *insn) {
  const int to = insn->operand[0].reg;
  x86p_a64_emit_store32(c->e, CPU_REG, reg_off(to), address_parts(c->e, &insn->operand[1], guest_reg(to)));
}

void emit_mov(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pA64Emit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  const int w = dst->size;

  if (dst->kind == kX86pOperandMem) {
    X86pA64Reg value = (X86pA64Reg)31; /* Rt = 31 is WZR */
    if (src->kind == kX86pOperandReg) {
      value = emit_reg_value(e, src, w, kA64X0);
    } else if (src->imm != 0u) {
      x86p_a64_emit_mov_w_imm32(e, kA64X0, src->imm);
      value = kA64X0;
    }
    emit_guest_store(c, dst, value, insn_eip, w);
    return;
  }
  if (w == 4) {
    const X86pA64Reg to = guest_reg(dst->reg);
    if (src->kind == kX86pOperandImm) {
      x86p_a64_emit_mov_w_imm32(e, to, src->imm);
    } else if (src->kind == kX86pOperandMem) {
      emit_guest_load(c, to, src, insn_eip, w);
    } else if (src->reg != dst->reg) {
      x86p_a64_emit_mov_w_w(e, to, guest_reg(src->reg));
    }
    emit_wrote_reg(e, dst->reg);
    return;
  }
  if (src->kind == kX86pOperandImm) {
    x86p_a64_emit_mov_w_imm32(e, kA64X0, src->imm);
  } else if (src->kind == kX86pOperandMem) {
    emit_guest_load(c, kA64X0, src, insn_eip, w);
  } else {
    (void)emit_reg_value(e, src, w, kA64X0);
  }
  emit_store_w(e, CPU_REG, reg_off_w(dst->reg, w), kA64X0, w);
}

/* MOVZX / MOVSX. */
void emit_movx(BlockCtx *c, const X86pInsn *insn, int is_signed, uint32_t insn_eip) {
  X86pA64Emit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  const int sw = src->size; /* 1 or 2 */
  const int dw = dst->size; /* 2 or 4 */
  const X86pA64Reg to = dw == 4 ? guest_reg(dst->reg) : kA64X0;

  if (src->kind == kX86pOperandMem) {
    emit_guest_load(c, to, src, insn_eip, sw);
  } else {
    (void)emit_reg_value(e, src, sw, to);
  }
  if (is_signed) {
    x86p_a64_emit_sbfx_w(e, to, to, 0u, (unsigned)sw * 8u);
  }
  if (dw == 4) {
    emit_wrote_reg(e, dst->reg);
  } else {
    emit_store_w(e, CPU_REG, reg_off_w(dst->reg, dw), kA64X0, dw);
  }
}

void emit_xchg32(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pA64Emit *e = c->e;
  const X86pOperand *first = &insn->operand[0];
  const X86pOperand *second = &insn->operand[1];
  const X86pOperand *memory = first->kind == kX86pOperandMem ? first : second;
  const X86pOperand *reg = first->kind == kX86pOperandReg ? first : second;

  if (memory->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, memory, insn_eip, 4);
    x86p_a64_emit_load32(e, kA64X0, HOSTPTR_REG, 0);
    x86p_a64_emit_store32(e, HOSTPTR_REG, 0, guest_reg(reg->reg));
    x86p_a64_emit_store32(e, CPU_REG, reg_off(reg->reg), kA64X0);
    return;
  }
  x86p_a64_emit_mov_w_w(e, kA64X0, guest_reg(first->reg));
  x86p_a64_emit_store32(e, CPU_REG, reg_off(first->reg), guest_reg(second->reg));
  x86p_a64_emit_store32(e, CPU_REG, reg_off(second->reg), kA64X0);
}
