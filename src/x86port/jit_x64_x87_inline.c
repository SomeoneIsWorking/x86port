/*
 * jit_x64_x87_inline.c -- see jit_x64_x87_inline.h.
 *
 * Register roles inside one inline sequence. Nothing here survives the guest
 * instruction, and no call is made but the mirror's loader, so every
 * caller-saved register is free except HOSTPTR_REG while a prepared memory
 * operand is still to be read. RAX and RCX are the only ones the forms and
 * the mirror use.
 *
 * Every guard is emitted before the sequence changes the host stack or any
 * guest state, so a slow path starts from the guest state the helper expects.
 */
#include "jit_x64_x87_inline.h"
#include "jit_x64_gpr.h"

#include "cond.h"
#include "cpu.h"
#include "emit_x64.h"
#include "x87.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if X87_INLINE_HOST

#define kCcE 0x4u
#define kCcNe 0x5u
#define kCcP 0xAu

static int32_t x87_field(size_t field) {
  return (int32_t)(offsetof(X86pCpu, x87) + field);
}

static int32_t status_off(void) {
  return x87_field(offsetof(X86pX87, status));
}

static int32_t control_off(void) {
  return x87_field(offsetof(X86pX87, control));
}

static int32_t census_off(void) {
  return x87_field(offsetof(X86pX87, op_census));
}

/* A jump to the slow path from the state the sequence is in here. */
static void note_slow(BlockCtx *c, X87Inline *fast, unsigned cc) {
  if (fast->nslow >= X87_INLINE_MAX_SLOW) {
    /* A sequence with more guards than this table holds would leave one
       unbound; refuse the whole block rather than emit it. */
    c->e->overflow = 1;
    return;
  }
  fast->slow_state[fast->nslow] = x87_track_word(c);
  fast->slow[fast->nslow++] = x86p_emit_jcc_rel32(c->e, cc);
}

/* The same for a guard that proves something the code after the form relies
   on: this path leaves the block after its helper. */
static void note_leave(BlockCtx *c, X87Inline *fast, unsigned cc) {
  note_slow(c, fast, cc);
  if (fast->nslow) {
    fast->slow_leaves[fast->nslow - 1u] = 1u;
  }
  fast->leaves++;
}

/* A bit no occupancy read sets: a leaving path marks R15 with it where its
   helper sequence is shared with one that rejoins. The mark needs no undoing,
   since the next block reads R15 again. */
#define kLeavingMark (1u << 31)

/* Whether every slow path of the form leaves the block. */
static int only_leaves(const X87Inline *fast) {
  return fast->leaves == fast->nslow;
}

/* Prove ST(index) occupied, or leave through the helper. */
static void guard_occupied(BlockCtx *c, X87Inline *fast, unsigned index) {
  const unsigned bit = x87_track_unproven(c, index);
  if (bit) {
    x86p_emit_test_r32_imm32(c->e, X87_FULL_REG, bit);
    note_leave(c, fast, kCcE);
    x87_track_prove(c, index, 1);
  }
}

/* Prove ST(7), the register a push fills, empty: the helper reports the
   overflow. */
static void guard_push_slot(BlockCtx *c, X87Inline *fast) {
  const unsigned bit = x87_track_unproven(c, 7u);
  if (bit) {
    x86p_emit_test_r32_imm32(c->e, X87_FULL_REG, bit);
    note_leave(c, fast, kCcNe);
    x87_track_prove(c, 7u, 0);
  }
}

/*
 * The helpers execute the guest's operation on the host FPU without touching
 * its control word only when the two already agree; otherwise they load the
 * guest's around the instruction. The inline path does the same, around its
 * one host instruction, for a guest word whose exceptions are all masked: then
 * the word decides only rounding and precision, and the host instruction under
 * it is the helper's own. A guest word that unmasks an exception keeps the
 * helper, because a host FPU running under it would trap.
 *
 * The host word is the one this block was translated under, as an immediate:
 * x86p_jit_enter and the engine's run refuse the block under any other, and no
 * host call can change it within a run (jit_x64.h, x86p_jit_host_state).
 * Reading it here instead cost an FNSTCW and a reload through the stack at
 * every x87 operation, about 9% of translated-code samples on the Dead Zone
 * route.
 *
 * Every guard comes before the word is switched, and operand faults are taken
 * while a memory operand is prepared, also before it; so no path leaves
 * while it is switched. D3DX's dithered surface conversion runs its whole loop
 * under round toward zero, and took the helper at every operation before this.
 *
 * The form's own path only compares the two words. The instruction under a
 * different, masked word is a second copy of it, among the slow paths, which
 * comes back to the first one's end.
 */
#define kX87ExceptionMasks 0x3Fu

static void emit_host_op(X86pEmit *e, HostOp op) {
  if (op.memory) {
    x86p_emit_x87_m(e, op.opcode, op.field, HOSTPTR_REG, 0);
  } else {
    x86p_emit_x87_reg(e, op.opcode, op.field);
  }
}

static HostOp register_op(unsigned opcode, unsigned second) {
  const HostOp op = {0u, (uint8_t)opcode, (uint8_t)second};
  return op;
}

static HostOp memory_op(unsigned opcode, unsigned digit) {
  const HostOp op = {1u, (uint8_t)opcode, (uint8_t)digit};
  return op;
}

/* The one host instruction of a form, which rounds by the guest's control
   word. Clobbers RCX and the host flags. */
static void controlled_op(BlockCtx *c, X87Inline *fast, HostOp op) {
  X86pEmit *e = c->e;
  x86p_emit_load16_zx(e, kX64Rcx, CPU_REG, control_off());
  x86p_emit_alu_r32_imm32(e, kX64Cmp, kX64Rcx, c->host_state);
  fast->control = x86p_emit_jcc_rel32(e, kCcNe);
  fast->control_state = x87_track_word(c);
  emit_host_op(e, op);
  fast->control_op = op;
  fast->control_resume = x86p_emit_here(e);
  fast->controlled = 1;
}

/* Its copy, after the form's own path. */
static void emit_controlled_copy(BlockCtx *c, X87Inline *fast) {
  X86pEmit *e = c->e;
  x86p_emit_bind(e, fast->control);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rcx, kX87ExceptionMasks);
  x86p_emit_alu_r32_imm32(e, kX64Cmp, kX64Rcx, kX87ExceptionMasks);
  if (fast->nslow >= X87_INLINE_MAX_SLOW) {
    e->overflow = 1;
    return;
  }
  fast->slow_state[fast->nslow] = fast->control_state;
  fast->slow[fast->nslow++] = x86p_emit_jcc_rel32(e, kCcNe);
  x86p_emit_x87_m(e, 0xD9u, 5u, CPU_REG, control_off()); /* fldcw */
  emit_host_op(e, fast->control_op);
  x86p_emit_mov_r32_imm32(e, kX64Rcx, c->host_state);
  x86p_emit_push_r64(e, kX64Rcx);
  x86p_emit_x87_m(e, 0xD9u, 5u, kX64Rsp, 0); /* fldcw [rsp] */
  x86p_emit_pop_r64(e, kX64Rcx);
  x86p_emit_bind_to(e, x86p_emit_jmp_rel32(e), fast->control_resume);
}

/* The op census counts inside x86p_x87_arith_raw; while one is armed every
   operation goes there, or the instrument would silently under-report. Nothing
   arms one inside a run, so a block asks once. */
static void guard_census_disarmed(BlockCtx *c, X87Inline *fast) {
  X86pEmit *e = c->e;
  if (c->x87_census_off) {
    return;
  }
  x86p_emit_load32(e, kX64Rax, CPU_REG, census_off());
  x86p_emit_alu_r32_mem(e, kX64Or, kX64Rax, CPU_REG, census_off() + 4);
  note_leave(c, fast, kCcNe);
  c->x87_census_off = 1;
}

/* FLD / FILD of a prepared guest operand. Every width here widens exactly. */
static void fld_guest(X86pEmit *e, int w, int integer) {
  if (integer) {
    x86p_emit_x87_m(e, w == 4 ? 0xDBu : 0xDFu, w == 8 ? 5u : 0u, HOSTPTR_REG, 0);
  } else {
    x86p_emit_x87_m(e, w == 4 ? 0xD9u : 0xDDu, 0u, HOSTPTR_REG, 0);
  }
}

/*
 * The ModRM.reg field of a host arithmetic form. `fop st(0), src` (D8, and the
 * memory forms) names SUB/SUBR and DIV/DIVR as ST(0) - src and src - ST(0);
 * `fop st(i), st(0)` (DC, DE) swaps the two encodings, so its field for those
 * operations is the other one of the pair.
 */
static unsigned st0_field(X86pX87Op op, int reverse) {
  switch (op) {
  case kX86pX87Add:
    return 0u;
  case kX86pX87Mul:
    return 1u;
  case kX86pX87Sub:
    return reverse ? 5u : 4u;
  case kX86pX87Div:
  default:
    return reverse ? 7u : 6u;
  }
}

static unsigned sti_field(X86pX87Op op, int reverse) {
  const unsigned field = st0_field(op, reverse);
  return field >= 4u ? field ^ 1u : field;
}

/*
 * Jump to the slow path when mirrored ST(i) is a zero of either sign -- the
 * helper's `y == 0.0L` -- asked of the host FPU. FUCOMIP writes EFLAGS
 * directly and pops the zero again: equal is ZF with PF clear, and unordered
 * (a NaN) sets PF as well.
 */
static void guard_mirrored_nonzero(BlockCtx *c, X87Inline *fast, unsigned i) {
  X86pEmit *e = c->e;
  X86pEmitSite unordered;
  x86p_emit_x87_reg(e, 0xD9u, 0xEEu);                     /* fldz */
  x86p_emit_x87_reg(e, 0xDFu, (uint8_t)(0xE8u + i + 1u)); /* fucomip st(0), st(i+1) */
  unordered = x86p_emit_jcc_rel32(e, kCcP);
  note_slow(c, fast, kCcE);
  x86p_emit_bind(e, unordered);
}

/*
 * Jump to the slow path when a prepared memory divisor is a zero of either
 * sign, asked of its bits: integer zero, or a float whose exponent and
 * significand are both zero. That is exactly the condition the helper's
 * `y == 0.0L` names after the exact widening.
 */
static void guard_memory_nonzero(BlockCtx *c, X87Inline *fast, int w, int integer) {
  X86pEmit *e = c->e;
  if (integer) {
    if (w == 2) {
      x86p_emit_load16_zx(e, kX64Rcx, HOSTPTR_REG, 0);
    } else {
      x86p_emit_load32(e, kX64Rcx, HOSTPTR_REG, 0);
    }
    x86p_emit_test_r32_r32(e, kX64Rcx, kX64Rcx);
  } else if (w == 4) {
    x86p_emit_load32(e, kX64Rcx, HOSTPTR_REG, 0);
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rcx, 0x7FFFFFFFu);
  } else {
    x86p_emit_load32(e, kX64Rcx, HOSTPTR_REG, 4);
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rcx, 0x7FFFFFFFu);
    x86p_emit_alu_r32_mem(e, kX64Or, kX64Rcx, HOSTPTR_REG, 0);
  }
  note_slow(c, fast, kCcE);
}

/*
 * The condition codes of an ordered comparison, from the EFLAGS an FUCOMI just
 * wrote: C0 for below and C3 for equal, C2 clear, exactly what
 * x86p_x87_compare stores. An unordered result goes to the slow path, which
 * owns IE and the all-three answer. EAX and ECX were zeroed before the
 * comparison, since MOV does not touch EFLAGS and XOR would.
 */
static void finish_compare(BlockCtx *c, X87Inline *fast, unsigned below_cc) {
  X86pEmit *e = c->e;
  note_slow(c, fast, (unsigned)kX86pCondP);
  x86p_emit_setcc_r8(e, below_cc, kX64Rax);
  x86p_emit_setcc_r8(e, (unsigned)kX86pCondZ, kX64Rcx);
  x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rax, 8u);  /* C0 */
  x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rcx, 14u); /* C3 */
  x86p_emit_alu_r32_r32(e, kX64Or, kX64Rax, kX64Rcx);
  x86p_emit_load16_zx(e, kX64Rdx, CPU_REG, status_off());
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rdx, ~(uint32_t)(X86P_X87_C0 | X86P_X87_C1 | X86P_X87_C2 | X86P_X87_C3));
  x86p_emit_alu_r32_r32(e, kX64Or, kX64Rdx, kX64Rax);
  x86p_emit_store16_reg(e, CPU_REG, status_off(), kX64Rdx);
}

/*
 * FCOMI/FUCOMI's EFLAGS from the ones the host's own FUCOMI just wrote, as
 * x86p_x87_compare_flags records them: ZF, PF and CF, unordered included, with
 * C1 cleared in the status word.
 */
static void finish_compare_flags(BlockCtx *c) {
  X86pEmit *e = c->e;
  x86p_emit_byte(e, 0x9Fu); /* lahf: SF ZF AF PF CF in AH */
  x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rax, 8u);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, X86P_ZF | X86P_PF | X86P_CF);
  x86p_emit_alu_r32_imm32(e, kX64Or, kX64Rax, X86P_EFLAGS_FIXED);
  emit_flags_explicit(c, kX64Rax);
  x86p_emit_load16_zx(e, kX64Rdx, CPU_REG, status_off());
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rdx, ~(uint32_t)X86P_X87_C1);
  x86p_emit_store16_reg(e, CPU_REG, status_off(), kX64Rdx);
}

static void zero_compare_scratch(X86pEmit *e) {
  x86p_emit_mov_r32_imm32(e, kX64Rax, 0u);
  x86p_emit_mov_r32_imm32(e, kX64Rcx, 0u);
}

/* `pops` pops of values the mirror holds. */
static void pop_mirrored(BlockCtx *c, unsigned pops) {
  while (pops--) {
    x86p_emit_x87_reg(c->e, 0xDDu, 0xD8u); /* fstp st(0) */
    x87_mirror_popped(c);
    x87_track_pop(c);
  }
}

static void finish_fast(BlockCtx *c, X87Inline *fast) {
  fast->emitted = 1;
  c->x87_kept = 1;
  if (!fast->nslow && !fast->controlled) {
    return; /* nothing to go around */
  }
  fast->epoch = block_flow_epoch(c->e);
  fast->done = x86p_emit_jmp_rel32(c->e);
  if (fast->controlled) {
    emit_controlled_copy(c, fast);
  }
}

/* What the translator has proven for the code after a form whose slow path
   leaves the block: the path past `done` then comes from the form's own path
   alone, whatever the slow path clobbered. */
static void save_proofs(BlockCtx *c, X87Inline *fast) {
  const unsigned epoch = fast->epoch;
  fast->gpr_live = c->gpr_epoch == epoch ? c->gpr_live : 0u;
  fast->xmm_live = c->gpr_epoch == epoch ? c->xmm_live : 0u;
  fast->membase = c->membase_live && c->membase_epoch == epoch;
  fast->flag_word = c->flag_word_known && c->flag_word_epoch == epoch;
}

static void restore_proofs(BlockCtx *c, const X87Inline *fast) {
  const unsigned now = block_flow_epoch(c->e);
  c->gpr_live = fast->gpr_live;
  c->xmm_live = fast->xmm_live;
  c->gpr_epoch = now;
  c->membase_live = fast->membase;
  c->membase_epoch = now;
  if (fast->flag_word) {
    c->flag_word_epoch = now;
  }
}
#endif /* X87_INLINE_HOST */

uint32_t x87_inline_host_control(void) {
#if X87_INLINE_HOST
  uint16_t control = 0u;
  __asm__ volatile("fnstcw %0" : "=m"(control));
  return control;
#else
  return 0u;
#endif
}

uint32_t x87_inline_set_host_control(uint32_t control) {
#if X87_INLINE_HOST
  uint16_t previous = 0u;
  const uint16_t wanted = (uint16_t)control;
  __asm__ volatile("fnstcw %0\n\tfldcw %1" : "=m"(previous) : "m"(wanted));
  return previous;
#else
  (void)control;
  return 0u;
#endif
}

static void begin(X87Inline *fast) {
  memset(fast, 0, sizeof *fast);
}

int x87_inline_begin_slow(BlockCtx *c, X87Inline *fast) {
  if (!fast->emitted) {
    return 1; /* the helper sequence is the whole form */
  }
#if X87_INLINE_HOST
  {
    X86pEmit *e = c->e;
    X86pEmitSite joins[X87_INLINE_MAX_SLOW];
    unsigned njoins = 0u;
    unsigned i;
    unsigned k;
    if (!fast->nslow) {
      return 0; /* a form with a second copy has its unmasked guard */
    }
    save_proofs(c, fast);
    for (i = 0; i < fast->nslow; i++) {
      const uint32_t state = fast->slow_state[i];
      const unsigned leaving = fast->slow_leaves[i];
      for (k = 0; k < i && (fast->slow_state[k] != state || fast->slow_leaves[k] != leaving); k++) {
      }
      if (k < i) {
        continue; /* bound with that one */
      }
      if (i) {
        joins[njoins++] = x86p_emit_jmp_rel32(e);
      }
      for (k = i; k < fast->nslow; k++) {
        if (fast->slow_state[k] == state && fast->slow_leaves[k] == leaving) {
          x86p_emit_bind(e, fast->slow[k]);
        }
      }
      if (leaving && !only_leaves(fast)) {
        x86p_emit_mov_r32_imm32(e, X87_FULL_REG, kLeavingMark);
      }
      x87_settle(c, state);
    }
    for (i = 0; i < njoins; i++) {
      x86p_emit_bind(e, joins[i]);
    }
    /* The helper sequence runs with the host stack empty and memory complete:
       an access in it that faults has nothing to settle. */
    fast->after = c->x87;
    memset(&c->x87, 0, sizeof c->x87);
  }
#endif
  return 1;
}

void x87_inline_end(BlockCtx *c, X87Inline *fast) {
  if (!fast->emitted) {
    return;
  }
#if X87_INLINE_HOST
  c->x87 = fast->after;
  if (only_leaves(fast)) {
    x87_leave(c, c->next_eip, 0);
  } else {
    if (fast->leaves) {
      x86p_emit_test_r32_imm32(c->e, X87_FULL_REG, kLeavingMark);
      x87_leave(c, c->next_eip, 1);
    }
    x87_track_rejoin(c);
  }
  x86p_emit_bind(c->e, fast->done);
  if (only_leaves(fast)) {
    restore_proofs(c, fast);
  }
#endif
}

void x87_inline_load(BlockCtx *c, const X86pInsn *insn, X87Inline *fast) {
  begin(fast);
#if X87_INLINE_HOST
  {
    X86pEmit *e = c->e;
    const X86pOperand *o = &insn->operand[0];
    const unsigned src = (unsigned)o->reg;
    const int memory = o->kind == kX86pOperandMem;
    /* ST(7) is the register the push fills: empty or occupied, FLD ST(7) faults. */
    if (x87_track_is_overflow(c) || (!memory && (src == 7u || x87_track_is_empty(c, src)))) {
      x87_cache_flush(c);
      return;
    }
    x87_track_ensure(c);
    if (!memory) {
      guard_occupied(c, fast, src);
    }
    guard_push_slot(c, fast);
    x87_mirror_make_room(c);
    /* FLD ST(i): the source is read BEFORE the push renumbers the stack. */
    if (memory) {
      fld_guest(e, o->size, insn->x87 == kX86pX87InsnLoadInt);
    } else if (src < c->x87.depth) {
      x86p_emit_x87_reg(e, 0xD9u, (uint8_t)(0xC0u + src)); /* fld st(src) */
    } else {
      x87_slot(c, src);
      x86p_emit_x87_m(e, 0xDBu, 5u, kX64Rax, x87_reg_disp()); /* fld tbyte */
    }
    x87_track_push(c);
    x87_mirror_pushed(c);
    finish_fast(c, fast);
  }
#else
  (void)c;
  (void)insn;
#endif
}

void x87_inline_arith(BlockCtx *c, const X86pInsn *insn, X87Inline *fast) {
  begin(fast);
#if X87_INLINE_HOST
  {
    const X86pOperand *o0 = &insn->operand[0];
    const int two_op = insn->operands == 2;
    const unsigned dst = two_op ? (unsigned)o0->reg : 0u;
    const X86pX87Op op = (X86pX87Op)insn->x87_op;
    const int reverse = insn->x87_reverse != 0;
    const int divide = op == kX86pX87Div;
    const unsigned pops = insn->x87_pops;

    if (o0->kind != kX86pOperandMem) {
      const unsigned src = two_op ? (unsigned)insn->operand[1].reg : (unsigned)o0->reg;
      const unsigned deepest = src > dst ? src : dst;
      /* Every encoded P form is `fop st(i), st(0)` with i > 0: the pop drops
         the source and the host's own P form does the same. Anything else, and
         an operand the mirror cannot reach, keeps the helper. */
      if ((pops && (src != 0u || dst == 0u || pops > 1u)) || deepest >= X87_MIRROR_MAX || x87_track_is_empty(c, src) ||
          x87_track_is_empty(c, dst)) {
        x87_cache_flush(c);
        return;
      }
      x87_track_ensure(c);
      guard_census_disarmed(c, fast);
      guard_occupied(c, fast, src);
      guard_occupied(c, fast, dst);
      x87_mirror_ensure(c, deepest + 1u);
      if (divide) {
        guard_mirrored_nonzero(c, fast, reverse ? dst : src);
      }
      if (dst == 0u) {
        controlled_op(c, fast, register_op(0xD8u, 0xC0u | (st0_field(op, reverse) << 3) | src));
        x87_mirror_dirty(c, 0u);
      } else if (pops) {
        /* fop st(dst), st(0) and pop: the result is host ST(dst - 1) now, and
           guest ST(dst - 1) once the pop below renumbers the stack. */
        controlled_op(c, fast, register_op(0xDEu, 0xC0u | (sti_field(op, reverse) << 3) | dst));
        x87_mirror_popped(c);
        x87_track_pop(c);
        x87_mirror_dirty(c, dst - 1u);
      } else {
        controlled_op(c, fast, register_op(0xDCu, 0xC0u | (sti_field(op, reverse) << 3) | dst));
        x87_mirror_dirty(c, dst);
      }
      finish_fast(c, fast);
      return;
    }

    if (pops || x87_track_is_empty(c, 0u)) {
      x87_cache_flush(c);
      return;
    }
    x87_track_ensure(c);
    guard_census_disarmed(c, fast);
    guard_occupied(c, fast, 0u);
    if (divide && !reverse) {
      guard_memory_nonzero(c, fast, o0->size, insn->x87_mem_int);
    }
    x87_mirror_ensure(c, 1u);
    if (divide && reverse) {
      guard_mirrored_nonzero(c, fast, 0u);
    }
    /* fop st(0), m: D8 m32 and DC m64 floats, DA m32 and DE m16 integers. */
    controlled_op(c,
                  fast,
                  memory_op(insn->x87_mem_int ? (o0->size == 2 ? 0xDEu : 0xDAu) : (o0->size == 4 ? 0xD8u : 0xDCu),
                            st0_field(op, reverse)));
    x87_mirror_dirty(c, 0u);
    finish_fast(c, fast);
  }
#else
  (void)c;
  (void)insn;
#endif
}

void x87_inline_store_reg(BlockCtx *c, const X86pInsn *insn, X87Inline *fast) {
  begin(fast);
#if X87_INLINE_HOST
  {
    X86pEmit *e = c->e;
    const unsigned dst = (unsigned)insn->operand[0].reg;
    if (insn->x87_pops > 1u || x87_track_is_empty(c, 0u)) {
      x87_cache_flush(c);
      return;
    }
    x87_track_ensure(c);
    guard_occupied(c, fast, 0u);
    x87_mirror_ensure(c, 1u);
    if (dst != 0u && dst < c->x87.depth) {
      x86p_emit_x87_reg(e, 0xDDu, (uint8_t)(0xD0u + dst)); /* fst st(dst) */
      x87_mirror_dirty(c, dst);
    } else if (dst != 0u) {
      /* A register only memory holds. x87 has no non-popping ten-byte store. */
      x87_slot(c, dst);
      x86p_emit_x87_reg(e, 0xD9u, 0xC0u);                     /* fld st(0) */
      x86p_emit_x87_m(e, 0xDBu, 7u, kX64Rax, x87_reg_disp()); /* fstp tbyte */
    }
    x87_track_filled(c, dst);
    pop_mirrored(c, insn->x87_pops);
    finish_fast(c, fast);
  }
#else
  (void)c;
  (void)insn;
#endif
}

void x87_inline_store_mem(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip, X87Inline *fast) {
  begin(fast);
#if X87_INLINE_HOST
  {
    const X86pOperand *o0 = &insn->operand[0];
    const int w = o0->size;
    /* The integer stores keep the helper: their overflow answer is the
       integer indefinite with IE raised, which is not one host instruction. */
    if (insn->x87 != kX86pX87InsnStore || (w != 4 && w != 8) || insn->x87_pops > 1u || x87_track_is_empty(c, 0u)) {
      x87_cache_flush(c);
      return;
    }
    x87_track_ensure(c);
    guard_occupied(c, fast, 0u);
    x87_mirror_ensure(c, 1u);
    /* Only now may the access fault: ST(0) holds a value to store. */
    emit_mem_prepare_w(c, o0, insn_eip, w);
    /* fst / fstp m32 (D9 /2, /3) or m64 (DD /2, /3). */
    controlled_op(c, fast, memory_op(w == 4 ? 0xD9u : 0xDDu, insn->x87_pops ? 3u : 2u));
    if (insn->x87_pops) {
      x87_mirror_popped(c);
      x87_track_pop(c);
    }
    finish_fast(c, fast);
  }
#else
  (void)c;
  (void)insn;
  (void)insn_eip;
#endif
}

void x87_inline_register(BlockCtx *c, const X86pInsn *insn, X87Inline *fast) {
  begin(fast);
#if X87_INLINE_HOST
  {
    X86pEmit *e = c->e;
    const int to_flags = insn->x87 == kX86pX87InsnCompareInt;
    const unsigned index = insn->operands ? (unsigned)insn->operand[insn->operands - 1u].reg : 1u;
    const unsigned pops = insn->x87_pops;
    const int unary = insn->x87 == kX86pX87InsnChangeSign || insn->x87 == kX86pX87InsnAbs;
    const int exchange = insn->x87 == kX86pX87InsnExchange;
    if (!(unary || exchange || to_flags || insn->x87 == kX86pX87InsnCompare) || index >= X87_MIRROR_MAX ||
        pops > (exchange || unary ? 0u : 2u) || (pops == 2u && index != 1u) || x87_track_is_empty(c, 0u) ||
        (!unary && x87_track_is_empty(c, index))) {
      x87_cache_flush(c);
      return;
    }
    x87_track_ensure(c);
    guard_occupied(c, fast, 0u);
    if (unary) {
      x87_mirror_ensure(c, 1u);
      x86p_emit_x87_reg(e, 0xD9u, insn->x87 == kX86pX87InsnAbs ? 0xE1u : 0xE0u); /* fabs / fchs */
      x87_mirror_dirty(c, 0u);
      finish_fast(c, fast);
      return;
    }
    guard_occupied(c, fast, index);
    x87_mirror_ensure(c, index + 1u);
    if (exchange) {
      x86p_emit_x87_reg(e, 0xD9u, (uint8_t)(0xC8u + index)); /* fxch st(i) */
      x87_mirror_dirty(c, 0u);
      x87_mirror_dirty(c, index);
      finish_fast(c, fast);
      return;
    }
    zero_compare_scratch(e);
    x86p_emit_x87_reg(e, 0xDBu, (uint8_t)(0xE8u + index)); /* fucomi st(0), st(i) */
    if (to_flags) {
      finish_compare_flags(c);
    } else {
      finish_compare(c, fast, (unsigned)kX86pCondB);
    }
    pop_mirrored(c, pops);
    finish_fast(c, fast);
  }
#else
  (void)c;
  (void)insn;
#endif
}

/* FSQRT on the host stack under the guest's control word: the helper's own
   host instruction, without its mirror spill and call. It leaves the status
   word x86p_x87_apply_fn does -- the host's C1, the rounding direction, and
   C0/C2/C3, which FSQRT leaves undefined, as they were. */
void x87_inline_fn(BlockCtx *c, const X86pInsn *insn, X87Inline *fast) {
  begin(fast);
#if X87_INLINE_HOST
  {
    X86pEmit *e = c->e;
    if (insn->x87_fn != kX86pX87FnSqrt || x87_track_is_empty(c, 0u)) {
      x87_cache_flush(c);
      return;
    }
    x87_track_ensure(c);
    guard_occupied(c, fast, 0u);
    x87_mirror_ensure(c, 1u);
    controlled_op(c, fast, register_op(0xD9u, 0xFAu)); /* fsqrt */
    x87_mirror_dirty(c, 0u);
    x86p_emit_x87_reg(e, 0xDFu, 0xE0u); /* fnstsw ax */
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, X86P_X87_C1);
    x86p_emit_load16_zx(e, kX64Rdx, CPU_REG, status_off());
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rdx, ~(uint32_t)X86P_X87_C1);
    x86p_emit_alu_r32_r32(e, kX64Or, kX64Rdx, kX64Rax);
    x86p_emit_store16_reg(e, CPU_REG, status_off(), kX64Rdx);
    finish_fast(c, fast);
  }
#else
  (void)c;
  (void)insn;
#endif
}

void x87_inline_compare_mem(BlockCtx *c, const X86pInsn *insn, X87Inline *fast) {
  begin(fast);
#if X87_INLINE_HOST
  {
    X86pEmit *e = c->e;
    const X86pOperand *o0 = &insn->operand[0];
    if (insn->x87_pops > 1u || x87_track_is_empty(c, 0u)) {
      x87_cache_flush(c);
      return;
    }
    x87_track_ensure(c);
    guard_occupied(c, fast, 0u);
    x87_mirror_ensure(c, 1u);
    zero_compare_scratch(e);
    /* The operand goes on top and FUCOMIP drops it again, so the flags compare
       the operand with ST(0): ST(0) is below it when the operand is ABOVE. */
    fld_guest(e, o0->size, insn->x87_mem_int);
    x86p_emit_x87_reg(e, 0xDFu, 0xE9u); /* fucomip st(0), st(1) */
    finish_compare(c, fast, (unsigned)kX86pCondA);
    pop_mirrored(c, insn->x87_pops);
    finish_fast(c, fast);
  }
#else
  (void)c;
  (void)insn;
#endif
}

void x87_inline_constant(BlockCtx *c, const X86pInsn *insn, X87Inline *fast) {
  begin(fast);
#if X87_INLINE_HOST
  {
    X86pEmit *e = c->e;
    if ((insn->x87 != kX86pX87InsnConstZero && insn->x87 != kX86pX87InsnConstOne) || x87_track_is_overflow(c)) {
      x87_cache_flush(c);
      return;
    }
    x87_track_ensure(c);
    guard_push_slot(c, fast);
    x87_mirror_make_room(c);
    x86p_emit_x87_reg(e, 0xD9u, insn->x87 == kX86pX87InsnConstZero ? 0xEEu : 0xE8u); /* fldz / fld1 */
    x87_track_push(c);
    x87_mirror_pushed(c);
    finish_fast(c, fast);
  }
#else
  (void)c;
  (void)insn;
#endif
}
