#include "alu.h"
#include "bit_ops.h"
#include "flags.h"
#include "jit_x64_gpr.h"
#include "jit_x64_internal.h"
#include "jit_x64_x87_inline.h"
#include "multiply.h"
#include <stddef.h>

/* Record the kind word of the tuple just stored. The only inline writer of
   the kind: every other writer is a helper call, which ends the proof. */
static void store_flag_kind(BlockCtx *c, X86pFlagKind kind, int w) {
  const uint16_t word = flag_kind_word((unsigned)kind, (unsigned)w);
  x86p_emit_store16_imm(c->e, CPU_REG, flag_kind_off(), word);
  c->flag_word_known = 1;
  c->flag_word = word;
  c->flag_word_epoch = block_flow_epoch(c->e);
}

void emit_flags_explicit(BlockCtx *c, X86pHostReg eflags) {
  X86pEmit *e = c->e;
  x86p_emit_store32(e, CPU_REG, FLAG_A, eflags);
  x86p_emit_store32_imm(e, CPU_REG, FLAG_B, 0u);
  x86p_emit_store32_imm(e, CPU_REG, FLAG_R, 0u);
  /* carry_in is not stored: x86p_flags_carry_in_is_live says an Explicit state never reads it. */
  store_flag_kind(c, kX86pFlagsExplicit, 4);
}

static int alu_writes_dest(uint8_t op) {
  return op != (uint8_t)kX86pAluCmp && op != (uint8_t)kX86pAluTest;
}

/*
 * Which host ALU opcode computes a guest ALU op, and which flag kind it
 * records. Returns 0 for the ops that are not inlined.
 *
 * ADC and SBB are deliberately absent. They do not use the lazy tuple at all --
 * x86p_alu computes a real EFLAGS word for them and stores it as Explicit,
 * because the triple cannot carry a carry-in. Reproducing that inline would be
 * a second implementation of the eager derivation, which is exactly what this
 * backend does not do; they keep calling x86p_alu.
 */
int inline_alu_shape(uint8_t alu, X86pHostAlu *host, X86pFlagKind *kind, int *writes_dest) {
  *writes_dest = 1;
  switch (alu) {
  case kX86pAluAdd:
    *host = kX64Add;
    *kind = kX86pFlagsAdd;
    return 1;
  case kX86pAluSub:
    *host = kX64Sub;
    *kind = kX86pFlagsSub;
    return 1;
  case kX86pAluCmp:
    *host = kX64Sub;
    *kind = kX86pFlagsSub;
    *writes_dest = 0;
    return 1;
  case kX86pAluOr:
    *host = kX64Or;
    *kind = kX86pFlagsLogic;
    return 1;
  case kX86pAluAnd:
    *host = kX64And;
    *kind = kX86pFlagsLogic;
    return 1;
  case kX86pAluTest:
    *host = kX64And;
    *kind = kX86pFlagsLogic;
    *writes_dest = 0;
    return 1;
  case kX86pAluXor:
    *host = kX64Xor;
    *kind = kX86pFlagsLogic;
    return 1;
  default:
    return 0;
  }
}

int carry_in_is_inline(int last_kind) {
  switch (last_kind) {
  case kX86pFlagsNone:
  case kX86pFlagsLogic:
  case kX86pFlagsAdd:
  case kX86pFlagsExplicit:
  case kX86pFlagsInc:
  case kX86pFlagsDec:
  case kX86pFlagsSub:
    return 1;
  default:
    return 0;
  }
}

/*
 * Store `carry_in`: the CF the flag state held BEFORE this operation overwrites
 * it. x86p_flags_set records it because INC and DEC preserve CF, and guest code
 * really does put an INC between an ADD and an ADC.
 *
 * WHY THIS CAN BE INLINED AT ALL. CF's derivation depends on the PREVIOUS
 * operation's kind, which is runtime data in general -- but inside a block it
 * is known at translation time, because this file emitted the previous
 * operation and knows what kind it recorded. Only the first flag write in a
 * block faces an unknown predecessor, and that one calls x86p_flag_cf. So the
 * call happens once per block instead of once per instruction.
 *
 * The derivations mirror x86p_flag_cf exactly, at w == 4 where the width mask
 * is the identity. A shift predecessor takes the default arm and asks the real
 * function: its CF depends on the count and the width.
 */
static int emit_compute_carry_in(BlockCtx *c, int last_kind) {
  X86pEmit *e = c->e;
  switch (last_kind) {
  case kX86pFlagsNone:
  case kX86pFlagsLogic:
    /* Both give CF == 0 with no computation at all. */
    x86p_emit_mov_r32_imm32(e, CARRY_REG, 0u);
    return 0;
  case kX86pFlagsAdd:
    /* CF = r < a, unsigned */
    x86p_emit_load32(e, CARRY_REG, CPU_REG, FLAG_R);
    x86p_emit_alu_r32_mem(e, kX64Cmp, CARRY_REG, CPU_REG, FLAG_A);
    x86p_emit_setcc_r8(e, (unsigned)kX86pCondB, CARRY_REG);
    return 0;
  case kX86pFlagsExplicit:
    /* A real EFLAGS word, which ADC and SBB leave behind: CF is bit 0 of `a`,
       so masking it IS the 0-or-1 the field wants. Known at translation time
       like any other kind -- x86p_alu always records Explicit for those two --
       so it needs no more of a helper call than an ADD does. */
    x86p_emit_load32(e, CARRY_REG, CPU_REG, FLAG_A);
    x86p_emit_alu_r32_imm32(e, kX64And, CARRY_REG, X86P_CF);
    return 0;
  case kX86pFlagsInc:
  case kX86pFlagsDec:
    /* PRESERVED. INC and DEC do not write CF, so the carry the state already
       holds IS the carry, and x86p_flag_cf returns exactly this byte. */
    x86p_emit_load8_zx(e, CARRY_REG, CPU_REG, FLAG_CARRY_IN);
    return 0;
  case kX86pFlagsSub:
    /* CF = a < b, unsigned */
    x86p_emit_load32(e, CARRY_REG, CPU_REG, FLAG_A);
    x86p_emit_alu_r32_mem(e, kX64Cmp, CARRY_REG, CPU_REG, FLAG_B);
    x86p_emit_setcc_r8(e, (unsigned)kX86pCondB, CARRY_REG);
    return 0;
  default:
    /* Unknown predecessor: ask the one authority. Once per block. A call
       finds the host x87 stack empty, as the ABI requires. */
    x87_cache_flush(c);
    x86p_emit_lea64(e, X86P_JIT_HOST_ARG0, CPU_REG, flags_off());
    x86p_emit_mov_r64_imm64(e, kX64Rax, (uint64_t)(uintptr_t)&x86p_flag_cf);
    x86p_emit_call_r64(e, kX64Rax);
    x86p_emit_mov_r32_r32(e, CARRY_REG, kX64Rax);
    return 1;
  }
}

/* The non-memory side of an ALU operand, at width `w`. An immediate is masked
   HERE, at translation time, because x86p_alu masks its `b` and the tuple has
   to match: `83 /r` sign-extends an imm8 to a dword that the operation then
   narrows again. */
static void emit_read_alu_src(BlockCtx *c, X86pHostReg dst, const X86pOperand *o, int w) {
  if (o->kind == kX86pOperandImm) {
    x86p_emit_mov_r32_imm32(c->e, dst, o->imm & x86p_width_mask(w));
    return;
  }
  gpr_load(c, dst, o->reg, w);
}

/* host ALU `op` with the non-memory operand `o`, or with `reg` for the rest. */
static void emit_alu_with(BlockCtx *c, X86pHostAlu op, X86pHostReg dst, const X86pOperand *o, X86pHostReg reg) {
  if (o->kind == kX86pOperandImm) {
    x86p_emit_alu_r32_imm32(c->e, op, dst, o->imm);
  } else {
    x86p_emit_alu_r32_r32(c->e, op, dst, reg);
  }
}

/* The inlined form of a dword register destination, computed in the register's
   cache register: the host's flags at its end are the recorded ones. */
static void emit_alu_reg32(BlockCtx *c,
                           const X86pInsn *insn,
                           X86pHostAlu host,
                           X86pFlagKind kind,
                           int writes_dest,
                           int flags_dead,
                           uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  X86pHostReg b = kX64Rdx;
  if (src->kind == kX86pOperandMem) {
    x86p_emit_load32_m(e, kX64Rdx, emit_mem_operand_w(c, src, insn_eip, 4));
  } else if (src->kind != kX86pOperandImm) {
    b = gpr_source(c, src->reg, kX64Rdx);
  }
  if (flags_dead && !writes_dest) {
    return;
  }
  const X86pHostReg a = gpr_source(c, dst->reg, kX64Rsi);
  if (flags_dead) {
    emit_alu_with(c, host, a, src, b);
    gpr_store(c, dst->reg, a, 4);
    return;
  }
  x86p_emit_store32(e, CPU_REG, FLAG_A, a);
  if (src->kind == kX86pOperandImm) {
    x86p_emit_store32_imm(e, CPU_REG, FLAG_B, src->imm);
  } else {
    x86p_emit_store32(e, CPU_REG, FLAG_B, b);
  }
  X86pHostReg r = a;
  if (!writes_dest) {
    r = kX64Rax;
    x86p_emit_mov_r32_r32(e, r, a);
  }
  emit_alu_with(c, host, r, src, b);
  x86p_emit_store32(e, CPU_REG, FLAG_R, r);
  store_flag_kind(c, kind, 4);
  if (writes_dest) {
    gpr_store(c, dst->reg, r, 4);
  }
  host_flags_hold(c);
}

/*
 * The inlined form: native host arithmetic plus the lazy tuple written
 * directly, with no call at all.
 *
 * This is the same computation x86p_alu performs, not a second opinion about
 * it: the host ALU op is chosen to compute exactly what the guest op computes
 * at 32 bits, and the tuple stored is field for field what x86p_flags_set
 * stores. What it does NOT duplicate is any policy -- ADC/SBB, the
 * rotates and the flag DERIVATIONS all still live in one place and still go
 * through it. The differential is what keeps that claim honest.
 */
void emit_alu_inline(BlockCtx *c,
                     const X86pInsn *insn,
                     X86pHostAlu host,
                     X86pFlagKind kind,
                     int writes_dest,
                     int last_kind,
                     int flags_dead,
                     uint32_t insn_eip) {
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];

  /*
   * COMPUTED first, while the old flag state is still intact -- and STORED only
   * after the memory operand's bounds check, because a refused access must
   * leave every flag field exactly as it was. Writing carry_in before the check
   * left the flags half-updated on a fault: a divergence that only appears
   * three instructions later, when something finally reads CF.
   *
   * `flags_dead` (from flag_write_is_dead) means a later instruction rewrites
   * every EFLAGS bit before anything reads them: the whole tuple, carry_in
   * included, is skipped. The native arithmetic and its write-back stay.
   */
  /*
   * A binary ALU operation records Add, Sub or Logic, and
   * x86p_flags_carry_in_is_live says none of those ever reads carry_in again.
   * So the derivation AND the store are dead here -- only the unary INC/DEC
   * path below, which records a kind that does preserve CF, still pays for
   * them. Measured on the arm64 Android build, the derivation's
   * unknown-predecessor arm alone (one call to x86p_flag_cf per block, paid on
   * every entry to that block) was 5.07% of the port library's samples.
   */
  const int carry_live = x86p_flags_carry_in_is_live(kind);

  if (dst->kind == kX86pOperandReg && dst->size == 4 && !carry_live) {
    emit_alu_reg32(c, insn, host, kind, writes_dest, flags_dead, insn_eip);
    return;
  }
  if (!flags_dead && carry_live) {
    c->flag_helper_calls += (unsigned)emit_compute_carry_in(c, last_kind);
  }

  /*
   * The memory operand, whichever side it is on, is prepared ONCE and its
   * pointer reused for both the read and the write-back. Recomputing the
   * address for the store would double the cost and, worse, would recompute it
   * from registers the operation may have just modified -- `ADD [EAX+4], EAX`
   * must store where it loaded.
   */
  const int w = dst->size;
  /* A write-back follows the result computed in EAX, which a host operand
     may name: a destination written back goes through HOSTPTR_REG. */
  X86pHostMem dst_mem = x86p_host_mem(HOSTPTR_REG, 0);

  if (dst->kind == kX86pOperandMem) {
    if (writes_dest) {
      emit_mem_prepare_w(c, dst, insn_eip, w);
    } else {
      dst_mem = emit_mem_operand_w(c, dst, insn_eip, w);
    }
    if (!flags_dead && carry_live) {
      x86p_emit_store8_reg(c->e, CPU_REG, FLAG_CARRY_IN, CARRY_REG);
    }
    emit_load_w_m(c->e, kX64Rsi, dst_mem, w);
    emit_read_alu_src(c, kX64Rdx, src, w);
  } else if (src->kind == kX86pOperandMem) {
    const X86pHostMem src_mem = emit_mem_operand_w(c, src, insn_eip, w);
    if (!flags_dead && carry_live) {
      x86p_emit_store8_reg(c->e, CPU_REG, FLAG_CARRY_IN, CARRY_REG);
    }
    emit_load_w_m(c->e, kX64Rdx, src_mem, w);
    gpr_load(c, kX64Rsi, dst->reg, w);
  } else {
    if (!flags_dead && carry_live) {
      x86p_emit_store8_reg(c->e, CPU_REG, FLAG_CARRY_IN, CARRY_REG);
    }
    emit_read_alu_src(c, kX64Rdx, src, w);
    gpr_load(c, kX64Rsi, dst->reg, w);
  }

  x86p_emit_mov_r32_r32(c->e, kX64Rax, kX64Rsi);
  x86p_emit_alu_r32_r32(c->e, host, kX64Rax, kX64Rdx); /* r */
  if (w != 4) {
    /*
     * The tuple must hold the values x86p_alu would have stored, and it masks
     * a, b and r to the operand width. `a` and `b` arrive masked because they
     * were loaded zero-extended; `r` is the 32-bit result of a 32-bit host
     * operation and is not. Every DERIVED flag masks by w and would agree
     * either way -- it is the raw tuple that would differ, which is exactly
     * the field a caller inspecting flag state reads.
     */
    x86p_emit_alu_r32_imm32(c->e, kX64And, kX64Rax, x86p_width_mask(w));
  }

  if (!flags_dead) {
    x86p_emit_store32(c->e, CPU_REG, FLAG_A, kX64Rsi);
    x86p_emit_store32(c->e, CPU_REG, FLAG_B, kX64Rdx);
    x86p_emit_store32(c->e, CPU_REG, FLAG_R, kX64Rax);
    store_flag_kind(c, kind, w);
  }

  if (writes_dest) {
    if (dst->kind == kX86pOperandMem) {
      emit_store_w_m(c->e, dst_mem, kX64Rax, w);
    } else {
      gpr_store(c, dst->reg, kX64Rax, w);
    }
  }
  if (w == 4 && !flags_dead) {
    host_flags_hold(c); /* stores alone since the operation */
  }
}

/*
 * INC, DEC, NEG and NOT.
 *
 * NOT writes NO FLAGS AT ALL, which is why it is a separate case rather than
 * `XOR a, -1`: the XOR would clear CF and OF. It therefore leaves last_kind
 * alone as well -- an instruction that writes no flags does not become the
 * predecessor of the next one.
 *
 * INC and DEC PRESERVE CF, which is the entire reason `carry_in` exists: guest
 * code really does put an INC between an ADD and an ADC.
 *
 * Returns the flag kind recorded, or -1 for NOT, which records none.
 */
int emit_alu_unary_inline(BlockCtx *c, const X86pInsn *insn, int last_kind, int flags_dead, uint32_t insn_eip) {
  const X86pOperand *o = &insn->operand[0];
  const int w = o->size;
  const int is_mem = (o->kind == kX86pOperandMem);
  X86pFlagKind kind;

  if (!is_mem && w == 4 && (insn->alu == (uint8_t)kX86pAluNot || (flags_dead && insn->alu != (uint8_t)kX86pAluNeg))) {
    const X86pHostReg r = gpr_source(c, o->reg, kX64Rax);
    if (insn->alu == (uint8_t)kX86pAluNot) {
      x86p_emit_alu_r32_imm32(c->e, kX64Xor, r, 0xFFFFFFFFu);
    } else {
      x86p_emit_alu_r32_imm32(c->e, insn->alu == (uint8_t)kX86pAluInc ? kX64Add : kX64Sub, r, 1u);
    }
    gpr_store(c, o->reg, r, 4);
    return insn->alu == (uint8_t)kX86pAluNot   ? -1
           : insn->alu == (uint8_t)kX86pAluInc ? (int)kX86pFlagsInc
                                               : (int)kX86pFlagsDec;
  }

  if (insn->alu == (uint8_t)kX86pAluNot) {
    if (is_mem) {
      emit_mem_prepare_w(c, o, insn_eip, w);
      emit_load_w(c->e, kX64Rax, HOSTPTR_REG, 0, w);
    } else {
      gpr_load(c, kX64Rax, o->reg, w);
    }
    /* XOR with all ones is the host's NOT; the guest's flag rule is honoured by
       storing nothing, not by choosing a different host opcode. */
    x86p_emit_alu_r32_imm32(c->e, kX64Xor, kX64Rax, 0xFFFFFFFFu);
    if (w != 4) {
      x86p_emit_alu_r32_imm32(c->e, kX64And, kX64Rax, x86p_width_mask(w));
    }
    if (is_mem) {
      emit_store_w(c->e, HOSTPTR_REG, 0, kX64Rax, w);
    } else {
      gpr_store(c, o->reg, kX64Rax, w);
    }
    return -1;
  }

  /* NEG records the Sub kind, which never reads carry_in again
     (x86p_flags_carry_in_is_live); only INC and DEC preserve CF through it. */
  const int carry_live = insn->alu != (uint8_t)kX86pAluNeg;
  if (!flags_dead && carry_live) {
    c->flag_helper_calls += (unsigned)emit_compute_carry_in(c, last_kind);
  }

  if (is_mem) {
    emit_mem_prepare_w(c, o, insn_eip, w);
    if (!flags_dead && carry_live) {
      x86p_emit_store8_reg(c->e, CPU_REG, FLAG_CARRY_IN, CARRY_REG);
    }
    emit_load_w(c->e, kX64Rsi, HOSTPTR_REG, 0, w);
  } else {
    if (!flags_dead && carry_live) {
      x86p_emit_store8_reg(c->e, CPU_REG, FLAG_CARRY_IN, CARRY_REG);
    }
    gpr_load(c, kX64Rsi, o->reg, w);
  }

  if (insn->alu == (uint8_t)kX86pAluNeg) {
    /* 0 - a, recorded as the SUB it is, so CF falls out of the borrow rather
       than being special-cased as "a was nonzero". */
    x86p_emit_mov_r32_imm32(c->e, kX64Rax, 0u);
    x86p_emit_alu_r32_r32(c->e, kX64Sub, kX64Rax, kX64Rsi);
    kind = kX86pFlagsSub;
  } else {
    x86p_emit_mov_r32_r32(c->e, kX64Rax, kX64Rsi);
    if (insn->alu == (uint8_t)kX86pAluInc) {
      x86p_emit_alu_r32_imm32(c->e, kX64Add, kX64Rax, 1u);
      kind = kX86pFlagsInc;
    } else {
      x86p_emit_alu_r32_imm32(c->e, kX64Sub, kX64Rax, 1u);
      kind = kX86pFlagsDec;
    }
  }
  if (w != 4) {
    x86p_emit_alu_r32_imm32(c->e, kX64And, kX64Rax, x86p_width_mask(w));
  }

  /* NEG's operands are (0, a); INC and DEC's are (a, 1). The tuple must be
     what x86p_alu_unary would have stored, because every derived flag reads it
     and so does the next instruction's carry-in. */
  if (!flags_dead) {
    if (kind == kX86pFlagsSub) {
      x86p_emit_store32_imm(c->e, CPU_REG, FLAG_A, 0u);
      x86p_emit_store32(c->e, CPU_REG, FLAG_B, kX64Rsi);
    } else {
      x86p_emit_store32(c->e, CPU_REG, FLAG_A, kX64Rsi);
      x86p_emit_store32_imm(c->e, CPU_REG, FLAG_B, 1u);
    }
    x86p_emit_store32(c->e, CPU_REG, FLAG_R, kX64Rax);
    store_flag_kind(c, kind, w);
  }

  if (is_mem) {
    emit_store_w(c->e, HOSTPTR_REG, 0, kX64Rax, w);
  } else {
    gpr_store(c, o->reg, kX64Rax, w);
  }
  if (w == 4 && !flags_dead) {
    host_flags_hold(c); /* stores alone since the operation */
  }
  return (int)kind;
}

/* x86p_alu(op, a, b, w, &cpu->flags) -> result in EAX. Argument placement is
 * owned by jit_x64_abi.h. The operand loads run first because they read through
 * CPU_REG; the later argument setup writes registers they would otherwise have
 * to avoid. Preserve the caller's nonvolatile registers and 16-byte stack
 * alignment. Bounds checks precede the local save, so fault exits need no extra
 * unwind. The operands are read from memory, not the guest register cache
 * (jit_x64_gpr.h): a memory destination holds its host pointer in R12, which
 * is one of the cache's registers, and memory is always current. */
void emit_alu_helper(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  const int w = dst->size;
  const int mem_dst = dst->kind == kX86pOperandMem;

  if (src->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, src, insn_eip, w);
  }
  if (mem_dst) {
    emit_mem_prepare_w(c, dst, insn_eip, w);
    /* Keep the helper's shadow/argument area below the saved register. */
    x86p_emit_push_r64(e, kX64R12);
    x86p_emit_alu_r64_imm8(e, kX64Sub, kX64Rsp, 8 + X86P_JIT_HOST_CALL_FRAME_BYTES);
    x86p_emit_mov_r64_r64(e, kX64R12, HOSTPTR_REG);
    emit_load_w(e, X86P_JIT_HOST_ARG1, kX64R12, 0, w); /* a */
  } else {
    emit_load_w(e, X86P_JIT_HOST_ARG1, CPU_REG, reg_off_w(dst->reg, w), w); /* a */
  }
  if (src->kind == kX86pOperandMem) {
    emit_load_w(e, X86P_JIT_HOST_ARG2, HOSTPTR_REG, 0, w);
  } else if (src->kind == kX86pOperandImm) {
    /* Masked by the DESTINATION width, which is what x86p_alu does to `b`.
       Not by the immediate's own size: `83 /r` reports size 1 and carries an
       already sign-extended dword, so masking it to a byte would turn
       ADD EAX, -1 into ADD EAX, 255. */
    x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG2, src->imm & x86p_width_mask(w)); /* b */
  } else {
    /* At the SOURCE's own width. For the binary operations that is the
       destination's width, but a shift's count is CL -- one byte -- and
       loading four would pass the whole of ECX as the count. */
    emit_load_w(e, X86P_JIT_HOST_ARG2, CPU_REG, reg_off_w(src->reg, src->size), src->size);
  }
  x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG0, (uint32_t)insn->alu);
  x86p_emit_mov_r32_imm32(e, X86P_JIT_HOST_ARG3, (uint32_t)w);
  x86p_emit_lea64(e, kX64Rax, CPU_REG, flags_off());
  x86p_jit_abi_emit_arg64_reg(e, X86P_JIT_HOST_ABI, 4, kX64Rax);
  x86p_emit_mov_r64_imm64(e, kX64Rax, (uint64_t)(uintptr_t)&x86p_alu);
  x86p_emit_call_r64(e, kX64Rax);
  if (alu_writes_dest(insn->alu)) {
    if (mem_dst) {
      emit_store_w(e, kX64R12, 0, kX64Rax, w);
    } else {
      gpr_store(c, dst->reg, kX64Rax, w);
    }
  }
  if (mem_dst) {
    x86p_emit_alu_r64_imm8(e, kX64Add, kX64Rsp, 8 + X86P_JIT_HOST_CALL_FRAME_BYTES);
    x86p_emit_pop_r64(e, kX64R12);
  }
}

/*
 * SHL, SHR and SAR on the host, recording the tuple x86p_alu records: the
 * masked operand, the masked count, the result and the kind. Every flag is
 * then derived from that tuple by flags.c exactly as before; only the
 * arithmetic moved. On the Dead Zone route shifts were nearly every call to
 * x86p_alu, and with its x86p_flags_set and x86p_flag_cf about 5% of cycles.
 *
 * A count of zero (after the architectural five-bit mask) writes no flags and
 * leaves the destination alone, so it skips everything but a memory operand's
 * bounds check: known at translation for an immediate, tested at run time for
 * CL.
 *
 * The narrow widths come out of the 32-bit host shift unchanged: the operand
 * is loaded zero-extended, so SHR cannot pull in stray bits and SHL's are
 * masked off; SAR sign-extends first, so a count past the width fills with the
 * sign as x86p_alu's does.
 */
int emit_shift_inline(BlockCtx *c, const X86pInsn *insn, int flags_dead, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  const int w = dst->size;
  const int by_cl = src->kind != kX86pOperandImm;
  const uint32_t count = src->imm & 0x1Fu;
  const X86pHostShift op = insn->alu == (uint8_t)kX86pAluShl   ? kX64Shl
                           : insn->alu == (uint8_t)kX86pAluShr ? kX64Shr
                                                               : kX64Sar;
  const X86pFlagKind kind = op == kX64Shl ? kX86pFlagsShl : op == kX64Shr ? kX86pFlagsShr : kX86pFlagsSar;
  X86pEmitSite zero = {0};

  if (dst->kind == kX86pOperandReg && w == 4 && (by_cl ? flags_dead : count != 0u)) {
    /* In the register's cache register. With the flags dead the host's rule for
       a count in CL, masked to five bits and nothing done at zero, is the
       guest's. */
    if (by_cl) {
      gpr_load(c, kX64Rcx, src->reg, src->size);
    }
    const X86pHostReg r = gpr_source(c, dst->reg, kX64Rax);
    if (!flags_dead) {
      x86p_emit_store32(e, CPU_REG, FLAG_A, r);
      x86p_emit_store32_imm(e, CPU_REG, FLAG_B, count);
    }
    if (by_cl) {
      x86p_emit_shift_r32_cl(e, op, r);
    } else {
      x86p_emit_shift_r32_imm8(e, op, r, (uint8_t)count);
    }
    if (!flags_dead) {
      x86p_emit_store32(e, CPU_REG, FLAG_R, r);
      store_flag_kind(c, kind, 4);
    }
    gpr_store(c, dst->reg, r, 4);
    if (flags_dead) {
      return SHIFT_FLAGS_UNCHANGED;
    }
    host_flags_hold(c);
    return (int)kind;
  }
  if (dst->kind == kX86pOperandMem) {
    /* Even at a zero count: the access still happens, and faults. */
    emit_mem_prepare_w(c, dst, insn_eip, w);
  }
  if (!by_cl && count == 0u) {
    return SHIFT_FLAGS_UNCHANGED;
  }
  if (dst->kind == kX86pOperandMem) {
    emit_load_w(e, kX64Rsi, HOSTPTR_REG, 0, w);
  } else {
    gpr_load(c, kX64Rsi, dst->reg, w);
  }
  if (by_cl) {
    gpr_load(c, kX64Rcx, src->reg, src->size);
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rcx, 0x1Fu);
    zero = x86p_emit_jcc_rel32(e, (unsigned)kX86pCondZ);
  }

  x86p_emit_mov_r32_r32(e, kX64Rax, kX64Rsi);
  if (op == kX64Sar && w != 4) {
    x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rax, (uint8_t)(32 - 8 * w));
    x86p_emit_shift_r32_imm8(e, kX64Sar, kX64Rax, (uint8_t)(32 - 8 * w));
  }
  if (by_cl) {
    x86p_emit_shift_r32_cl(e, op, kX64Rax);
  } else {
    x86p_emit_shift_r32_imm8(e, op, kX64Rax, (uint8_t)count);
  }
  if (op != kX64Shr && w != 4) {
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, x86p_width_mask(w));
  }

  if (!flags_dead) {
    x86p_emit_store32(e, CPU_REG, FLAG_A, kX64Rsi);
    if (by_cl) {
      x86p_emit_store32(e, CPU_REG, FLAG_B, kX64Rcx);
    } else {
      x86p_emit_store32_imm(e, CPU_REG, FLAG_B, count);
    }
    x86p_emit_store32(e, CPU_REG, FLAG_R, kX64Rax);
    store_flag_kind(c, kind, w);
  }
  if (dst->kind == kX86pOperandMem) {
    emit_store_w(e, HOSTPTR_REG, 0, kX64Rax, w);
  } else {
    gpr_store(c, dst->reg, kX64Rax, w);
  }
  if (by_cl) {
    x86p_emit_bind(e, zero);
    return SHIFT_FLAGS_UNKNOWN;
  }
  return (int)kind;
}

/*
 * A 32-bit ROL or ROR whose flags no later instruction reads, as the host
 * instruction. A rotate writes only CF and OF; a dead write means a later
 * instruction overwrites every flag before anything reads one, so the flags it
 * would have kept are as dead as the two it writes. What remains is the value,
 * and the host rotate computes the guest's: both mask the count to five bits,
 * and a zero count leaves the operand as it was. Nothing is recorded, so the
 * tuple in memory is still the previous writer's, as for any elided store.
 */
int rotate_is_inline(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  return (insn->alu == (uint8_t)kX86pAluRol || insn->alu == (uint8_t)kX86pAluRor) && insn->operands == 2 &&
         dst->size == 4 && (dst->kind == kX86pOperandReg || (dst->kind == kX86pOperandMem && !dst->addr16)) &&
         (src->kind == kX86pOperandImm || (src->kind == kX86pOperandReg && src->reg == kX86pEcx));
}

void emit_rotate_flags_dead(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  const X86pHostShift op = insn->alu == (uint8_t)kX86pAluRol ? kX64Rol : kX64Ror;
  if (dst->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, dst, insn_eip, 4);
    emit_load_w(e, kX64Rax, HOSTPTR_REG, 0, 4);
  } else {
    gpr_load(c, kX64Rax, dst->reg, 4);
  }
  if (src->kind == kX86pOperandImm) {
    x86p_emit_shift_r32_imm8(e, op, kX64Rax, (uint8_t)(src->imm & 0x1Fu));
  } else {
    gpr_load(c, kX64Rcx, kX86pEcx, 1);
    x86p_emit_shift_r32_cl(e, op, kX64Rax);
  }
  if (dst->kind == kX86pOperandMem) {
    emit_store_w(e, HOSTPTR_REG, 0, kX64Rax, 4);
  } else {
    gpr_store(c, dst->reg, kX64Rax, 4);
  }
}

/*
 * A 32-bit ADC or SBB on the host. They go through x86p_alu for their eager
 * EFLAGS word, and the host is the x86 the guest was written for: with the
 * host's CF set to the guest's carry, the host's own ADC or SBB computes the
 * guest's value AND its flags, so the word is read from the host (LAHF for
 * SF ZF AF PF CF, SETO for OF) rather than derived a second time. With the
 * flags dead only the value is left: a + b + CF or a - b - CF.
 *
 * CF comes from the in-block carry-in derivation the inline ALU uses, which
 * mirrors x86p_flag_cf and asks it outright for an unknown predecessor.
 */
int carry_alu_is_inline(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  return (insn->alu == (uint8_t)kX86pAluAdc || insn->alu == (uint8_t)kX86pAluSbb) && insn->operands == 2 &&
         dst->size == 4 && (dst->kind == kX86pOperandReg || (dst->kind == kX86pOperandMem && !dst->addr16)) &&
         (src->kind == kX86pOperandImm || src->kind == kX86pOperandReg ||
          (src->kind == kX86pOperandMem && !src->addr16 && dst->kind == kX86pOperandReg));
}

void emit_carry_alu(BlockCtx *c, const X86pInsn *insn, int last_kind, int flags_dead, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const X86pOperand *src = &insn->operand[1];
  const int adc = insn->alu == (uint8_t)kX86pAluAdc;
  /* First, while the predecessor's tuple is intact; CARRY_REG survives the
     memory operand's preparation, as in emit_alu_inline. */
  c->flag_helper_calls += (unsigned)emit_compute_carry_in(c, last_kind);
  /* The derivation writes only CARRY_REG's low byte on some arms (its own use
     is a byte store); the arithmetic wants the whole register to be the bit. */
  x86p_emit_alu_r32_imm32(e, kX64And, CARRY_REG, 1u);
  if (dst->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, dst, insn_eip, 4);
    emit_load_w(e, kX64Rsi, HOSTPTR_REG, 0, 4);
    emit_read_alu_src(c, kX64Rdx, src, 4);
  } else if (src->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, src, insn_eip, 4);
    emit_load_w(e, kX64Rdx, HOSTPTR_REG, 0, 4);
    gpr_load(c, kX64Rsi, dst->reg, 4);
  } else {
    emit_read_alu_src(c, kX64Rdx, src, 4);
    gpr_load(c, kX64Rsi, dst->reg, 4);
  }
  if (flags_dead) {
    x86p_emit_alu_r32_r32(e, adc ? kX64Add : kX64Sub, kX64Rsi, kX64Rdx);
    x86p_emit_alu_r32_r32(e, adc ? kX64Add : kX64Sub, kX64Rsi, CARRY_REG);
  } else {
    x86p_emit_alu_r32_imm32(e, kX64Add, CARRY_REG, 0xFFFFFFFFu); /* host CF = the carry bit */
    x86p_emit_alu_r32_r32(e, adc ? kX64Adc : kX64Sbb, kX64Rsi, kX64Rdx);
    x86p_emit_mov_r32_imm32(e, kX64Rdx, 0u); /* MOV, which keeps the flags */
    x86p_emit_setcc_r8(e, (unsigned)kX86pCondO, kX64Rdx);
    x86p_emit_byte(e, 0x9Fu); /* LAHF: SF ZF AF PF CF into AH */
    x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rax, 8u);
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, X86P_SF | X86P_ZF | X86P_AF | X86P_PF | X86P_CF);
    x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rdx, 11u);
    x86p_emit_alu_r32_r32(e, kX64Or, kX64Rax, kX64Rdx);
    x86p_emit_alu_r32_imm32(e, kX64Or, kX64Rax, X86P_EFLAGS_FIXED);
    emit_flags_explicit(c, kX64Rax);
  }
  if (dst->kind == kX86pOperandMem) {
    emit_store_w(e, HOSTPTR_REG, 0, kX64Rsi, 4);
  } else {
    gpr_store(c, dst->reg, kX64Rsi, 4);
  }
}

/*
 * A 32-bit ROL or ROR by a constant whose flags are live. It writes CF and OF
 * and keeps SF, ZF, AF and PF, which is why x86p_alu materialises the whole
 * word (set_cf_of_only) and records it as Explicit. When the previous flag
 * writer was emitted in this block, its tuple is in memory and its kind is
 * known: replaying it on the host (ADD, CMP for SUB, TEST of the result for a
 * logical op, whose AF the model clears) gives exactly the word x86p_eflags
 * derives, and an Explicit predecessor is its own word. CF and OF are then the
 * model's (alu.c): CF the bit rotated into place, OF the sign bit XOR CF for
 * ROL and the top two bits' XOR for ROR, at every count.
 */
int rotate_flags_live_is_inline(const X86pInsn *insn, int last_kind, int last_w) {
  if (!rotate_is_inline(insn) || insn->operand[1].kind != kX86pOperandImm) {
    return 0;
  }
  return last_kind == (int)kX86pFlagsExplicit ||
         (last_w == 4 &&
          (last_kind == (int)kX86pFlagsAdd || last_kind == (int)kX86pFlagsSub || last_kind == (int)kX86pFlagsLogic));
}

int emit_rotate_flags_live(BlockCtx *c, const X86pInsn *insn, int last_kind, uint32_t insn_eip) {
  X86pEmit *e = c->e;
  const X86pOperand *dst = &insn->operand[0];
  const int rol = insn->alu == (uint8_t)kX86pAluRol;
  const uint8_t count = (uint8_t)(insn->operand[1].imm & 0x1Fu);
  if (count == 0u) {
    /* No flags written and the value kept: what the dead form emits. */
    emit_rotate_flags_dead(c, insn, insn_eip);
    return 0;
  }
  /* The access first: a refused one leaves every flag field as it was. */
  if (dst->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, dst, insn_eip, 4);
    emit_load_w(e, kX64Rsi, HOSTPTR_REG, 0, 4);
  } else {
    gpr_load(c, kX64Rsi, dst->reg, 4);
  }
  /* The kept flags, into RAX. */
  if (last_kind == (int)kX86pFlagsExplicit) {
    x86p_emit_load32(e, kX64Rax, CPU_REG, FLAG_A);
  } else {
    if (last_kind == (int)kX86pFlagsLogic) {
      x86p_emit_load32(e, kX64Rax, CPU_REG, FLAG_R);
      x86p_emit_test_r32_r32(e, kX64Rax, kX64Rax);
    } else {
      x86p_emit_load32(e, kX64Rax, CPU_REG, FLAG_A);
      x86p_emit_alu_r32_mem(e, last_kind == (int)kX86pFlagsAdd ? kX64Add : kX64Cmp, kX64Rax, CPU_REG, FLAG_B);
    }
    x86p_emit_byte(e, 0x9Fu); /* LAHF */
    x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rax, 8u);
  }
  x86p_emit_alu_r32_imm32(
      e, kX64And, kX64Rax, X86P_SF | X86P_ZF | X86P_PF | (last_kind == (int)kX86pFlagsLogic ? 0u : X86P_AF));
  x86p_emit_shift_r32_imm8(e, rol ? kX64Rol : kX64Ror, kX64Rsi, count);
  /* CF into RDX, OF into RCX. */
  x86p_emit_mov_r32_r32(e, kX64Rdx, kX64Rsi);
  x86p_emit_mov_r32_r32(e, kX64Rcx, kX64Rsi);
  if (rol) {
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rdx, 1u);
    x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rcx, 31u);
    x86p_emit_alu_r32_r32(e, kX64Xor, kX64Rcx, kX64Rdx);
  } else {
    x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rdx, 31u);
    x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rcx, 30u);
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rcx, 1u);
    x86p_emit_alu_r32_r32(e, kX64Xor, kX64Rcx, kX64Rdx);
  }
  x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rcx, 11u);
  x86p_emit_alu_r32_r32(e, kX64Or, kX64Rax, kX64Rdx);
  x86p_emit_alu_r32_r32(e, kX64Or, kX64Rax, kX64Rcx);
  x86p_emit_alu_r32_imm32(e, kX64Or, kX64Rax, X86P_EFLAGS_FIXED);
  emit_flags_explicit(c, kX64Rax);
  if (dst->kind == kX86pOperandMem) {
    emit_store_w(e, HOSTPTR_REG, 0, kX64Rsi, 4);
  } else {
    gpr_store(c, dst->reg, kX64Rsi, 4);
  }
  return 1;
}

void emit_cpu_transfer(BlockCtx *c, uint8_t op) {
  void (*fn)(X86pCpu *) = op == kX86pInsnSahf    ? x86p_cpu_sahf
                          : op == kX86pInsnLahf  ? x86p_cpu_lahf
                          : op == kX86pInsnRdtsc ? x86p_cpu_rdtsc
                                                 : x86p_cpu_cpuid;
  if (op == kX86pInsnCld || op == kX86pInsnStd) {
    x86p_emit_store8_imm(c->e, CPU_REG, (int32_t)offsetof(X86pCpu, df), op == kX86pInsnStd);
    return;
  }
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)fn);
  x86p_emit_call_r64(c->e, kX64Rax);
}

/* This helper owns only one already-decoded operation's value semantics. It
   cannot fetch, decode, dispatch, or fall back to the test-only interpreter. */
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
  X86pEmitSite failed;

  if (divisor->kind == kX86pOperandMem) {
    x86p_emit_load32_m(c->e, X86P_JIT_HOST_ARG1, emit_mem_operand_w(c, divisor, insn_eip, 4));
  } else {
    gpr_load(c, X86P_JIT_HOST_ARG1, divisor->reg, 4);
  }
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG2, (uint32_t)signed_divide);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)&jit_div32);
  x86p_emit_call_r64(c->e, kX64Rax);
  x86p_emit_test_r32_r32(c->e, kX64Rax, kX64Rax);
  x86p_emit_mov_r32_imm32(c->e, FAULTPC_REG, insn_eip);
  c->membase_live = 0; /* FAULTPC_REG is MEMBASE_REG */
  failed = x86p_emit_jcc_rel32(c->e, (unsigned)kX86pCondZ);
  note_divide_fault(c, failed);
}

/* IMUL r, r/m[, imm] at 16 or 32 bits. The r/m operand is read before the
   register one because preparing a memory operand uses the scratch registers
   a register load would otherwise have filled. */
void emit_imul_to_register(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, int flags_dead) {
  const X86pOperand *destination = &insn->operand[0];
  const X86pOperand *source = &insn->operand[1];
  const int width = destination->size;
  const X86pHostReg source_arg = insn->operands == 2 ? X86P_JIT_HOST_ARG2 : X86P_JIT_HOST_ARG1;

  /* With its flags dead the product is one host IMUL, as on arm64: the
     destination keeps only the low half, the same for either signedness and
     however the operands were widened, and only CF/OF need the helper. */
  if (flags_dead) {
    if (source->kind == kX86pOperandMem) {
      emit_load_w_m(c->e, kX64Rax, emit_mem_operand_w(c, source, insn_eip, width), width);
    } else {
      gpr_load(c, kX64Rax, source->reg, width);
    }
    if (insn->operands == 2) {
      gpr_load(c, kX64Rdx, destination->reg, width);
    } else {
      x86p_emit_mov_r32_imm32(c->e, kX64Rdx, insn->operand[2].imm);
    }
    x86p_emit_imul_r64_r64(c->e, kX64Rax, kX64Rdx);
    gpr_store(c, destination->reg, kX64Rax, width);
    return;
  }

  if (source->kind == kX86pOperandMem) {
    emit_load_w_m(c->e, source_arg, emit_mem_operand_w(c, source, insn_eip, width), width);
  } else {
    gpr_load(c, source_arg, source->reg, width);
  }
  if (insn->operands == 2) {
    gpr_load(c, X86P_JIT_HOST_ARG1, destination->reg, width);
  } else {
    x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG2, insn->operand[2].imm);
  }
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG3, (uint32_t)destination->reg);
  x86p_jit_abi_emit_arg32_imm(c->e, X86P_JIT_HOST_ABI, 4u, (uint32_t)width);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)&x86p_imul_to_register);
  x86p_emit_call_r64(c->e, kX64Rax);
}

void emit_mul32(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  const X86pOperand *operand = &insn->operand[0];
  const int width = operand->size;

  if (operand->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, operand, insn_eip, width);
    emit_load_w(c->e, X86P_JIT_HOST_ARG1, HOSTPTR_REG, 0, width);
  } else {
    gpr_load(c, X86P_JIT_HOST_ARG1, operand->reg, width);
  }
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG2, insn->op == kX86pInsnImul);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG3, (uint32_t)width);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)&x86p_multiply_accumulator);
  x86p_emit_call_r64(c->e, kX64Rax);
}

int double_shift_is_emittable(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1], *count = &insn->operand[2];
  return insn->operands == 3 && dst->size == 4 &&
         ((dst->kind == kX86pOperandReg && dst->reg >= 0 && dst->reg < 8) ||
          (dst->kind == kX86pOperandMem && !dst->addr16)) &&
         src->kind == kX86pOperandReg && src->size == 4 && src->reg >= 0 && src->reg < 8 &&
         (count->kind == kX86pOperandImm ||
          (count->kind == kX86pOperandReg && count->reg == kX86pEcx && count->size == 1));
}
/* A register bit offset into memory addresses a signed bit string beyond the
   operand (exec.c): emitted at 32 bits, where the offset is the whole register. */
int bit_is_emittable(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0], *index = &insn->operand[1];
  return insn->operands == 2 && insn->bit < (uint8_t)kX86pBitOpCount && (dst->size == 2 || dst->size == 4) &&
         ((dst->kind == kX86pOperandReg && dst->reg >= 0 && dst->reg < 8) ||
          (dst->kind == kX86pOperandMem && !dst->addr16)) &&
         (index->kind == kX86pOperandImm || (index->kind == kX86pOperandReg && index->reg >= 0 && index->reg < 8 &&
                                             (dst->kind == kX86pOperandReg || dst->size == 4)));
}

/* The operand a signed bit offset lands in: whole dwords from the computed address. */
static void emit_bit_string_prepare(BlockCtx *c, const X86pOperand *dst, const X86pOperand *index, uint32_t pc) {
  emit_effective_address(c, dst);
  gpr_load(c, ADDR_TMP, index->reg, 4);
  x86p_emit_shift_r32_imm8(c->e, kX64Sar, ADDR_TMP, 5u);
  x86p_emit_shift_r32_imm8(c->e, kX64Shl, ADDR_TMP, 2u);
  x86p_emit_alu_r32_r32(c->e, kX64Add, EA_REG, ADDR_TMP);
  emit_bounds_check(c, 4, pc);
  emit_host_pointer(c);
}

void emit_bit(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *dst = &insn->operand[0], *index = &insn->operand[1];
  if (dst->kind == kX86pOperandMem && index->kind == kX86pOperandReg) {
    emit_bit_string_prepare(c, dst, index, pc);
  } else if (dst->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, dst, pc, dst->size);
  } else {
    x86p_emit_lea64(c->e, HOSTPTR_REG, CPU_REG, reg_off(dst->reg));
  }
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG1, HOSTPTR_REG);
  if (index->kind == kX86pOperandImm) {
    x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG2, index->imm);
  } else {
    gpr_load(c, X86P_JIT_HOST_ARG2, index->reg, 4);
  }
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG3, insn->bit);
  x86p_jit_abi_emit_arg32_imm(c->e, X86P_JIT_HOST_ABI, 4, (uint32_t)dst->size);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)&x86p_cpu_bit);
  x86p_emit_call_r64(c->e, kX64Rax);
}

/* BSF and BSR: a 2- or 4-byte register destination, the source a register or memory at its width. */
int bit_scan_is_emittable(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  const int w = dst->size;
  return insn->operands == 2 && (w == 2 || w == 4) && dst->kind == kX86pOperandReg && dst->reg >= 0 && dst->reg < 8 &&
         src->size == w &&
         ((src->kind == kX86pOperandReg && src->reg >= 0 && src->reg < 8) ||
          (src->kind == kX86pOperandMem && !src->addr16));
}

void emit_bit_scan(BlockCtx *c, const X86pInsn *insn, uint32_t pc, int flags_dead) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  if (flags_dead) {
    /* The host's own scan, and for a zero source, which it leaves unspecified,
       the old destination (bit_ops.c x86p_bit_scan). */
    if (src->kind == kX86pOperandMem) {
      emit_load_w_m(c->e, kX64Rsi, emit_mem_operand_w(c, src, pc, src->size), src->size);
    } else {
      gpr_load(c, kX64Rsi, src->reg, src->size);
    }
    gpr_load(c, kX64Rdx, dst->reg, dst->size);
    x86p_emit_bit_scan_r32_r32(c->e, insn->op == (uint8_t)kX86pInsnBsr, kX64Rax, kX64Rsi);
    x86p_emit_cmovcc_r32_r32(c->e, (unsigned)kX86pCondZ, kX64Rax, kX64Rdx);
    gpr_store(c, dst->reg, kX64Rax, dst->size);
    return;
  }
  if (src->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, src, pc, src->size);
  }
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG1, (uint32_t)dst->reg);
  if (src->kind == kX86pOperandMem) {
    emit_load_w(c->e, X86P_JIT_HOST_ARG2, HOSTPTR_REG, 0, src->size);
  } else {
    gpr_load(c, X86P_JIT_HOST_ARG2, src->reg, src->size);
  }
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG3, insn->op == (uint8_t)kX86pInsnBsr);
  x86p_jit_abi_emit_arg32_imm(c->e, X86P_JIT_HOST_ABI, 4, (uint32_t)dst->size);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)&x86p_cpu_bit_scan);
  x86p_emit_call_r64(c->e, kX64Rax);
}

/* XADD and CMPXCHG. A register destination is the 2- or 4-byte register
   itself, and must not be the source: the helper writes the source last. */
int exchange_rmw_is_emittable(const X86pInsn *insn) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  const int w = dst->size;
  return insn->operands == 2 && (w == 1 || w == 2 || w == 4) && src->kind == kX86pOperandReg && src->size == w &&
         src->reg >= 0 && src->reg < 8 &&
         ((dst->kind == kX86pOperandMem && !dst->addr16) ||
          (dst->kind == kX86pOperandReg && w != 1 && dst->reg >= 0 && dst->reg < 8 && dst->reg != src->reg));
}

void emit_exchange_rmw(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1];
  void (*helper)(X86pCpu *, void *, uint32_t, uint32_t) =
      insn->op == (uint8_t)kX86pInsnXadd ? x86p_cpu_xadd : x86p_cpu_cmpxchg;
  if (dst->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, dst, pc, dst->size);
  } else {
    x86p_emit_lea64(c->e, HOSTPTR_REG, CPU_REG, reg_off(dst->reg));
  }
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG1, HOSTPTR_REG);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG2, (uint32_t)src->reg);
  x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG3, (uint32_t)dst->size);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)helper);
  x86p_emit_call_r64(c->e, kX64Rax);
}

void emit_cmpxchg8b(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  emit_mem_prepare_w(c, &insn->operand[0], pc, 8);
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG1, HOSTPTR_REG);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)&x86p_cpu_cmpxchg8b);
  x86p_emit_call_r64(c->e, kX64Rax);
}

void emit_double_shift(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *dst = &insn->operand[0], *src = &insn->operand[1], *count = &insn->operand[2];
  if (dst->kind == kX86pOperandMem) {
    emit_mem_prepare_w(c, dst, pc, 4);
  } else {
    x86p_emit_lea64(c->e, HOSTPTR_REG, CPU_REG, reg_off(dst->reg));
  }
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG0, CPU_REG);
  x86p_emit_mov_r64_r64(c->e, X86P_JIT_HOST_ARG1, HOSTPTR_REG);
  gpr_load(c, X86P_JIT_HOST_ARG2, src->reg, 4);
  if (count->kind == kX86pOperandImm) {
    x86p_emit_mov_r32_imm32(c->e, X86P_JIT_HOST_ARG3, count->imm);
  } else {
    gpr_load(c, X86P_JIT_HOST_ARG3, kX86pEcx, 1); /* CL */
  }
  x86p_jit_abi_emit_arg32_imm(c->e, X86P_JIT_HOST_ABI, 4, insn->op == kX86pInsnShld);
  x86p_emit_mov_r64_imm64(c->e, kX64Rax, (uint64_t)(uintptr_t)&x86p_cpu_double_shift32);
  x86p_emit_call_r64(c->e, kX64Rax);
}
