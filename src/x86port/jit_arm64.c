/*
 * jit_arm64.c -- x86-32 guest basic block to AArch64 host code.
 *
 * The AArch64 counterpart of jit_x64.c: same translatable set, same shared
 * semantic authorities (x86p_alu, x86p_cond, x86p_flag_cf, ...), same named
 * refusal discipline -- see jit_x64.h for why arithmetic is called rather
 * than inlined, and jit_x64_internal.h/jit_arm64_internal.h for the register
 * role rationale. This file differs from jit_x64.c only in WHICH host
 * instructions each guest instruction becomes; the guest-facing contract
 * (X86pJitBlock, X86pJitExit, can-emit predicates) is identical by
 * construction, because both files implement the one public header,
 * jit_x64.h.
 *
 * REGISTER ROLES, AND WHY THEY DIFFER FROM jit_x64.c'S CHOICES. The x64
 * backend reuses two of its SysV argument registers (RDI, RCX) as role
 * registers (ADDR_TMP, CARRY_REG) during narrow windows, then reuses them as
 * plain call arguments elsewhere -- safe there because the file states each
 * window precisely. This backend does not need that trade: AAPCS64 gives it
 * eight argument/scratch registers (X0..X7) it never assigns a role to, so
 * argument setup does not itself overwrite role registers. X10..X15 remain
 * caller-saved under AAPCS64 and must be dead or recomputed across a helper
 * call; CPU_REG, MEM_BASE_REG and the guest's registers are callee-saved. See
 * jit_arm64_internal.h.
 */
#include "jit_x64.h"

#include "alu.h"
#include "cond.h"
#include "decode.h"
#include "emit_arm64.h"
#include "emit_arm64_vector.h"
#include "flags.h"
#include "jit_arm64_cond.h"
#include "jit_arm64_integer.h"
#include "jit_arm64_internal.h"
#include "jit_arm64_x87.h"
#include "jit_arm64_x87_cache.h"
#include "jit_arm64_x87_inline.h"
#include "jit_call_forms.h"
#include "jit_flag_liveness.h"
#include "simd.h"
#include "string_ops.h"
#include "three_dnow.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* The host register roles (CPU_REG, HOSTPTR_REG, ...) and MAX_INSNS live in
   jit_arm64_internal.h -- the x87 emission unit needs the same definitions. */

#define WORST_CASE_INSN_BYTES X86P_JIT_WORST_CASE_INSN_BYTES
#define EPILOGUE_BYTES X86P_JIT_EPILOGUE_BYTES

int x86p_jit_available(void) {
#if defined(__aarch64__)
  return 1;
#else
  return 0;
#endif
}

uint32_t x86p_jit_host_state(void) {
  return 0u;
}

uint32_t x86p_jit_host_state_set(uint32_t state) {
  (void)state;
  return 0u;
}

static void say(char *buf, unsigned len, const char *fmt, ...) {
  va_list ap;
  if (!buf || len == 0) {
    return;
  }
  va_start(ap, fmt);
  vsnprintf(buf, len, fmt, ap);
  va_end(ap);
}

/* ---- where things live in X86pCpu ---------------------------------------
 * Identical to jit_x64.c: offsets are taken from the real struct, never
 * written down as constants. */
static int32_t eip_off(void) {
  return (int32_t)offsetof(X86pCpu, eip);
}

/* ---- can this instruction be emitted? ------------------------------------
 * Every predicate below is a pure shape check over X86pInsn/X86pOperand, with
 * no host-register content at all -- identical to jit_x64.c by necessity,
 * since the translatable SET must be the same set on every backend. */

static int operand_is_reg32(const X86pOperand *o) {
  return o->kind == kX86pOperandReg && o->size == 4;
}

static int operand_is_imm(const X86pOperand *o) {
  return o->kind == kX86pOperandImm;
}

static int operand_is_mem32(const X86pOperand *o) {
  return o->kind == kX86pOperandMem && o->size == 4;
}

static int operand_writable(const X86pOperand *o) {
  return operand_is_reg32(o) || operand_is_mem32(o);
}

static int is_relative_branch(const X86pInsn *insn) {
  if (insn->op != (uint8_t)kX86pInsnJmp && insn->op != (uint8_t)kX86pInsnJcc && insn->op != kX86pInsnLoop &&
      insn->op != kX86pInsnLoope && insn->op != kX86pInsnLoopne) {
    return 0;
  }
  return insn->operands >= 1 && insn->operand[0].kind == kX86pOperandImm && insn->operand[0].relative;
}

static int is_indirect_branch(const X86pInsn *insn) {
  if (insn->op != (uint8_t)kX86pInsnJmp) {
    return 0;
  }
  return insn->operands == 1 && insn->operand[0].kind != kX86pOperandImm;
}

static int mov_operand_ok(const X86pOperand *o, int w, int for_write) {
  if (o->kind == kX86pOperandImm) {
    return !for_write;
  }
  if (o->kind == kX86pOperandMem) {
    return o->size == w;
  }
  if (o->kind != kX86pOperandReg) {
    return 0;
  }
  if (o->size != w) {
    return 0;
  }
  return w != 1 || (o->reg >= 0 && o->reg < 8);
}

static int mov_is_emittable(const X86pInsn *insn) {
  int w;
  if (insn->operands != 2) {
    return 0;
  }
  w = insn->operand[0].size;
  if (w != 1 && w != 2 && w != 4) {
    return 0;
  }
  if (insn->operand[0].kind == kX86pOperandMem && insn->operand[1].kind == kX86pOperandMem) {
    return 0;
  }
  return mov_operand_ok(&insn->operand[0], w, 1) && mov_operand_ok(&insn->operand[1], w, 0);
}

static int movx_is_emittable(const X86pInsn *insn) {
  const X86pOperand *dst;
  const X86pOperand *src;
  if (insn->operands != 2) {
    return 0;
  }
  dst = &insn->operand[0];
  src = &insn->operand[1];
  if (dst->kind != kX86pOperandReg || (dst->size != 2 && dst->size != 4)) {
    return 0;
  }
  if (src->size != 1 && src->size != 2) {
    return 0;
  }
  if (src->size >= dst->size) {
    return 0;
  }
  if (src->kind == kX86pOperandReg) {
    return src->size != 1 || (src->reg >= 0 && src->reg < 8);
  }
  return src->kind == kX86pOperandMem;
}

/* The common x87 shape/precision predicates live in jit_x87_predicates.c. */

static int can_emit(const X86pInsn *insn) {
  int i;
  for (i = 0; i < insn->operands && i < X86P_MAX_OPERANDS; i++) {
    if (insn->operand[i].kind == kX86pOperandMem && insn->operand[i].addr16) {
      return 0;
    }
  }
  if (is_relative_branch(insn)) {
    return 1;
  }
  if (is_indirect_branch(insn)) {
    return operand_is_reg32(&insn->operand[0]) || operand_is_mem32(&insn->operand[0]);
  }
  switch (insn->op) {
  case kX86pInsnNop:
    return 1;
  case kX86pInsnShld:
  case kX86pInsnShrd:
    return double_shift_is_emittable(insn);
  case kX86pInsnBit:
    return x86p_jit_bit_is_callable(insn);
  case kX86pInsnBsf:
  case kX86pInsnBsr:
    return x86p_jit_bit_scan_is_callable(insn);
  case kX86pInsnCmovcc:
    return x86p_jit_cmovcc_is_callable(insn);
  case kX86pInsnXadd:
  case kX86pInsnCmpxchg:
    return x86p_jit_exchange_rmw_is_callable(insn);
  case kX86pInsnCmpxchg8b:
    return x86p_jit_cmpxchg8b_is_callable(insn);
  case kX86pInsnPushad:
  case kX86pInsnPopad:
    return insn->operands == 0;
  case kX86pInsnSimd:
    return x86p_jit_simd_is_callable(insn);
  case kX86pInsnMov:
    return mov_is_emittable(insn);
  case kX86pInsnMovzx:
  case kX86pInsnMovsx:
    return movx_is_emittable(insn);
  case kX86pInsnXchg:
    return insn->operands == 2 && insn->operand[0].size == 4 && insn->operand[1].size == 4 &&
           ((operand_is_reg32(&insn->operand[0]) &&
             (operand_is_reg32(&insn->operand[1]) || operand_is_mem32(&insn->operand[1]))) ||
            (operand_is_mem32(&insn->operand[0]) && operand_is_reg32(&insn->operand[1])));
  case kX86pInsnSetcc:
    return insn->cond < (uint8_t)kX86pCondCount && insn->operands == 1 && mov_operand_ok(&insn->operand[0], 1, 1);
  case kX86pInsnAlu:
    if (insn->alu >= (uint8_t)kX86pAluShl && insn->alu <= (uint8_t)kX86pAluRcr) {
      return insn->operands == 2 && mov_operand_ok(&insn->operand[0], insn->operand[0].size, 1) &&
             (insn->operand[1].kind == kX86pOperandImm ||
              (insn->operand[1].kind == kX86pOperandReg && insn->operand[1].reg == kX86pEcx &&
               insn->operand[1].size == 1));
    }
    if (insn->alu > (uint8_t)kX86pAluTest) {
      return 0;
    }
    if (insn->alu == (uint8_t)kX86pAluAdc || insn->alu == (uint8_t)kX86pAluSbb) {
      return insn->operands == 2 && mov_operand_ok(&insn->operand[0], insn->operand[0].size, 1) &&
             (insn->operand[0].kind != kX86pOperandMem || insn->operand[1].kind != kX86pOperandMem) &&
             mov_operand_ok(&insn->operand[1], insn->operand[0].size, 0);
    }
    return mov_is_emittable(insn);
  case kX86pInsnPush:
    return insn->operands == 1 && (operand_is_reg32(&insn->operand[0]) || operand_is_mem32(&insn->operand[0]) ||
                                   operand_is_imm(&insn->operand[0]));
  case kX86pInsnPop:
    return insn->operands == 1 && operand_writable(&insn->operand[0]);
  case kX86pInsnRdtsc:
  case kX86pInsnCpuid:
  case kX86pInsnCld:
  case kX86pInsnStd:
  case kX86pInsnSahf:
  case kX86pInsnLahf:
  case kX86pInsnPushfd:
  case kX86pInsnPopfd:
    return insn->operands == 0;
  case kX86pInsnCall:
    return insn->operands == 1 && (operand_is_imm(&insn->operand[0]) || operand_is_reg32(&insn->operand[0]) ||
                                   operand_is_mem32(&insn->operand[0]));
  case kX86pInsnRet:
    return insn->operands == 0 || (insn->operands == 1 && operand_is_imm(&insn->operand[0]));
  case kX86pInsnLeave:
    return insn->operands == 0;
  case kX86pInsnCdq:
  case kX86pInsnCwde:
    return insn->operands == 0;
  case kX86pInsnBswap:
    return operand_is_reg32(&insn->operand[0]);
  case kX86pInsnDiv:
  case kX86pInsnIdiv:
    return insn->operands == 1 && (operand_is_reg32(&insn->operand[0]) || operand_is_mem32(&insn->operand[0]));
  case kX86pInsnMul:
    return insn->operands == 1 && mov_operand_ok(&insn->operand[0], insn->operand[0].size, 1);
  case kX86pInsnImul:
    if (insn->operands == 1) {
      return mov_operand_ok(&insn->operand[0], insn->operand[0].size, 1);
    }
    return (insn->operands == 2 || (insn->operands == 3 && operand_is_imm(&insn->operand[2]))) &&
           (insn->operand[0].size == 2 || insn->operand[0].size == 4) && insn->operand[0].kind == kX86pOperandReg &&
           mov_operand_ok(&insn->operand[0], insn->operand[0].size, 1) && !operand_is_imm(&insn->operand[1]) &&
           mov_operand_ok(&insn->operand[1], insn->operand[0].size, 0);
  case kX86pInsnString:
    return x86p_string_is_supported((X86pStringOp)insn->str, (X86pRepKind)insn->rep, insn->str_width);
  case kX86pInsnAluUnary:
    if (insn->alu > (uint8_t)kX86pAluDec) {
      return 0;
    }
    return insn->operands == 1 && insn->operand[0].kind != kX86pOperandImm &&
           mov_operand_ok(&insn->operand[0], insn->operand[0].size, 1);
  case kX86pInsnLea:
    return insn->operands == 2 && operand_is_reg32(&insn->operand[0]) && insn->operand[1].kind == kX86pOperandMem;
  case kX86pInsnX87:
    return x87_register_is_emittable(insn) || x87_fn_is_emittable(insn) || x87_control_is_emittable(insn) ||
           (insn->x87 == kX86pX87InsnWait && insn->operands == 0) || x87_load_is_emittable(insn) ||
           x87_arith_is_emittable(insn) || x87_store_reg_is_emittable(insn) || x87_store_mem_is_emittable(insn) ||
           x87_compare_mem_is_emittable(insn) || x87_constant_is_emittable(insn) || x87_status_ax_is_emittable(insn) ||
           x87_clear_exceptions_is_emittable(insn) || x87_compare_flags_is_emittable(insn) ||
           x87_m80_is_emittable(insn);
  default:
    return 0;
  }
}

/* ---- control transfers and the flags word on the stack ---------------------- */

static void emit_pushfd(BlockCtx *c, uint32_t insn_eip) {
  x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
  emit_call(c->e, (void *)&x86p_cpu_eflags);
  emit_push_from(c, kA64X0, insn_eip);
}

static void emit_popfd(BlockCtx *c, uint32_t insn_eip) {
  emit_pop_to(c, kA64X1, 0u, insn_eip);
  x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
  emit_call(c->e, (void *)&x86p_cpu_set_eflags);
}

/* CALL and RET -- see jit_x64.c's emit_call_rel for why these END the block
   with a plain successor EIP rather than refusing it. */
static void emit_call_rel(BlockCtx *c, uint32_t return_eip, uint32_t target, uint32_t insn_eip) {
  x86p_a64_emit_mov_w_imm32(c->e, kA64X0, return_eip);
  emit_push_from(c, kA64X0, insn_eip);
  emit_call_exit(c, return_eip, target);
}

/* The indirect forms. TARGET_REG is read before anything else touches
   memory, because CALL [ESP+4] must take its target from the stack as it
   stands and not from the stack after the return address has been pushed. */
static void emit_read_branch_target(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip) {
  if (o->kind == kX86pOperandMem) {
    emit_guest_load(c, TARGET_REG, o, insn_eip, 4);
    return;
  }
  x86p_a64_emit_load32(c->e, TARGET_REG, CPU_REG, reg_off(o->reg));
}

static void emit_jmp_indirect(BlockCtx *c, const X86pInsn *insn, uint32_t insn_eip) {
  emit_read_branch_target(c, &insn->operand[0], insn_eip);
  emit_exit_from(c, TARGET_REG);
}

static void emit_call_indirect(BlockCtx *c, const X86pInsn *insn, uint32_t return_eip, uint32_t insn_eip) {
  emit_read_branch_target(c, &insn->operand[0], insn_eip);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X0, return_eip);
  emit_push_from(c, kA64X0, insn_eip);
  emit_call_indirect_exit(c, return_eip);
}

/* `release` is RET imm16's argument count, applied AFTER the pop because the
   immediate counts bytes ABOVE the return address. */
static void emit_ret(BlockCtx *c, uint32_t release, uint32_t insn_eip) {
  emit_pop_to(c, kA64X0, release, insn_eip);
  emit_exit_from(c, kA64X0);
}

/* ---- what comes next -------------------------------------------------------- */

int decode_at(const X86pMem *mem, uint32_t pc, X86pInsn *insn, uint32_t *avail) {
  uint8_t bytes[X86P_MAX_INSN_LEN];
  uint32_t i;
  for (i = 0; i < (uint32_t)X86P_MAX_INSN_LEN; i++) {
    uint32_t byte;
    if (!x86p_mem_read(mem, pc + i, 1, &byte)) {
      break;
    }
    bytes[i] = (uint8_t)byte;
  }
  *avail = i;
  return i != 0u && x86p_decode(bytes, i, insn);
}

/* Whether the instruction at `pc` is a Jcc, so that a flag writer before it may
   leave its flags in registers: what becomes of the Jcc settles whether and
   where they are stored. */
static int jcc_follows(const BlockCtx *c, uint32_t pc, X86pInsn *jcc) {
  uint32_t avail;
  return c->unobserved && decode_at(c->mem, pc, jcc, &avail) && jcc->op == (uint8_t)kX86pInsnJcc;
}

/* Whether the flags left at the block's end are overwritten unread from `pc` on. */
static int flags_dead_after_block(const X86pJitFlagScan *scan, uint32_t pc) {
  return scan->flow && x86p_jit_flag_write_is_dead(scan, pc);
}

/* For the INC or DEC the translator is at: BlockCtx.carry_unread. The four
   conditions are the ones read off its result inline. */
static int leaves_carry_unread(const X86pJitFlagScan *scan, const X86pInsn *jcc, uint32_t pc) {
  const uint32_t next = pc + jcc->length;
  switch (jcc->cond) {
  case kX86pCondZ:
  case kX86pCondNZ:
  case kX86pCondS:
  case kX86pCondNS:
    return flags_dead_after_block(scan, next) && flags_dead_after_block(scan, next + jcc->operand[0].imm);
  default:
    return 0;
  }
}

/* Whether the instruction can end the block, or leave it from its middle: a
   transfer, a divide error, an x87 run's refusal. */
static int may_leave_block(const X86pInsn *insn) {
  return insn->op == (uint8_t)kX86pInsnCall || insn->op == (uint8_t)kX86pInsnRet || is_indirect_branch(insn) ||
         is_relative_branch(insn) || insn->op == (uint8_t)kX86pInsnDiv || insn->op == (uint8_t)kX86pInsnIdiv ||
         insn->op == (uint8_t)kX86pInsnX87;
}

/* ---- translation ----------------------------------------------------------
 * Identical control flow to jit_x64.c's translator -- see there for the full
 * rationale behind each decision. This is the same function with every emit
 * call retargeted to the AArch64 encoder. */

/* The block budget reserves WORST_CASE_INSN_BYTES per instruction and
   EPILOGUE_BYTES for the tail, so emitting more could overrun a buffer the
   budget said had room. Measured, not assumed: an excess is refused as an
   internal defect, naming what overran. */
static int within_bound(size_t used, size_t bound, const char *what, uint32_t pc, char *reason, unsigned reason_len) {
  if (used <= bound) {
    return 1;
  }
  say(reason, reason_len, "internal: %s at %08X emitted %zu bytes, past the %zu-byte bound", what, pc, used, bound);
  return 0;
}

X86pJitStatus x86p_jit_translate(const X86pMem *mem,
                                 uint32_t eip,
                                 void *code,
                                 size_t code_cap,
                                 X86pJitBlock *out,
                                 char *reason,
                                 unsigned reason_len) {
  return x86p_jit_translate_bounded(mem, eip, code, code_cap, NULL, out, reason, reason_len);
}

X86pJitStatus x86p_jit_translate_bounded(const X86pMem *mem,
                                         uint32_t eip,
                                         void *code,
                                         size_t code_cap,
                                         const X86pJitTranslateEnv *env,
                                         X86pJitBlock *out,
                                         char *reason,
                                         unsigned reason_len) {
  const X86pJitBoundaryFn boundary = env ? env->boundary : NULL;
  void *const boundary_user = env ? env->boundary_user : NULL;
  X86pA64Emit e;
  BlockCtx ctx;
  uint32_t pc = eip;
  uint32_t count = 0;
  X86pJitExit exit = kX86pJitExitBlockEnd;
  const char *stopper = NULL;
  int terminated = 0;
  int last_kind = -1;
  /* The operand width that produced last_kind, in bytes, or -1 when unknown.
     Tracked with the kind because a derivation is only reusable when BOTH are
     known: the flags of a byte operation are not the flags of a 32-bit one. */
  int last_w = -1;
  /* The same for the tuple X86pCpu holds while a newer one is sunk. */
  int stored_kind = -1;
  int stored_w = -1;
  size_t insn_start;
  size_t tail_start;

  if (!mem || !out || !code || mem->sparse) {
    say(reason, reason_len, mem && mem->sparse ? "sparse memory requires the WASM backend" : "null argument");
    return mem && mem->sparse ? kX86pJitUnsupportedAtEntry : kX86pJitOutOfSpace;
  }
  memset(out, 0, sizeof *out);

  if (!x86p_jit_available()) {
    say(reason, reason_len, "no ARM64 backend in this build; host is not ARM64");
    return kX86pJitOutOfSpace;
  }

  const X86pJitShared *const shared = env ? env->shared : NULL;
  if (!shared) {
    code_cap = code_cap > X86P_JIT_SHARED_BYTES ? code_cap - X86P_JIT_SHARED_BYTES : 0u;
  }
  x86p_a64_emit_init(&e, code, code_cap);
  memset(&ctx, 0, sizeof ctx);
  ctx.e = &e;
  ctx.mem = mem;
  ctx.flag_regs_out = x86p_a64_flags_in_memory();
  ctx.plan.host = (uint64_t)(uintptr_t)mem->host;
  ctx.plan.lo = mem->lo;
  ctx.plan.size = mem->size;
  ctx.plan.guard_above = mem->guard_above;
  ctx.plan.edge_guard = mem->edge_guard;
  ctx.x87_double = env ? env->x87_double : 0;
  ctx.parallel = env ? env->parallel : 0;
  int ebp_frame = env ? env->ebp_in_stack : 0;
  ctx.chain = env ? env->chain : NULL;
  /* A leaf returns into the block through a chained exit. */
  if (ctx.chain && env->leaf) {
    ctx.leaf = env->leaf;
    ctx.leaf_user = env->leaf_user;
    ctx.leaf_sites = env->leaf_sites;
  }
  ctx.unobserved = mem->lo == 0u && mem->size == UINT32_MAX && mem->guard_above >= 16u;
  ctx.shared = shared;
  e.routines = shared;
  emit_block_head(&ctx, !ctx.unobserved);
  ctx.eip = eip;
  e.vectors.x86_math = block_wants_x86_math(&ctx);
  x86p_a64_emit_x86_math_on(&e);
  ctx.loop_head = x86p_a64_emit_label(&e);
  insn_start = e.len;

  for (;;) {
    X86pInsn insn;
    uint32_t avail;

    if (!within_bound(e.len - insn_start, WORST_CASE_INSN_BYTES, "the instruction before", pc, reason, reason_len)) {
      return kX86pJitOutOfSpace;
    }
    insn_start = e.len;
    ctx.flag_regs_in = ctx.flag_regs_out;
    ctx.flag_regs_out = x86p_a64_flags_in_memory();

    ctx.sink_flags = 0;
    if (count >= MAX_INSNS || e.len > MAX_BLOCK_BYTES) {
      break;
    }
    /* An instruction inside a run may add an exit. None is open at the first,
       which must fit the advertised minimum. */
    const size_t run_exit = ctx.x87_run.open ? X86P_A64_X87_EXIT_BYTES : 0u;
    const size_t reserved = e.len + WORST_CASE_INSN_BYTES + EPILOGUE_BYTES + ctx.tail_reserve + run_exit;
    if (reserved > code_cap) {
      break;
    }

    const int decoded = decode_at(mem, pc, &insn, &avail);
    if (avail == 0) {
      if (count == 0) {
        say(reason, reason_len, "guest EIP %08X is not mapped", pc);
        return kX86pJitFetchFault;
      }
      break;
    }

    if (!decoded) {
      if (count == 0) {
        say(reason, reason_len, "the bytes at %08X are not an instruction", pc);
        return kX86pJitDecodeFailed;
      }
      break;
    }

    if (pc != eip && boundary && boundary(pc, boundary_user)) {
      stopper = "consumer interception point";
      break;
    }

    const int emittable = can_emit(&insn);
    const uint32_t locked = ctx.parallel ? x86p_jit_locked_operation(&insn) : 0u;
    if (locked != 0u) {
      insn.op = (uint8_t)kX86pInsnLockedRmw;
    }
    if (!emittable) {
      if (count == 0) {
        say(reason, reason_len, "%s at %08X has no JIT emitter in this build", insn.mnemonic, pc);
        return kX86pJitUnsupportedAtEntry;
      }
      exit = kX86pJitExitUnsupported;
      stopper = insn.mnemonic;
      break;
    }

    ctx.ebp_frame = ebp_frame;
    ebp_frame = ebp_frame_after(ebp_frame, &insn);

    if (is_followed_jump(&ctx, &insn)) {
      emit_sunk_flags(&ctx);
      pc += insn.length + insn.operand[0].imm;
      count++;
      continue;
    }

    const int side_exit = is_side_exit(&ctx, &insn, code_cap - reserved);
    if (insn.op != (uint8_t)kX86pInsnJcc) {
      emit_sunk_flags(&ctx); /* a Jcc decides for itself */
    }
    if (may_leave_block(&insn) && !side_exit) {
      x86p_a64_emit_vectors_flush(&e);
    }

    if (insn.op == (uint8_t)kX86pInsnX87 && emit_x87_cached(&ctx, &insn, pc, count)) {
      if (insn.x87 == (uint8_t)kX86pX87InsnCompareInt) {
        last_kind = (int)kX86pFlagsExplicit;
        last_w = 4;
      }
      pc += insn.length;
      count++;
      continue;
    }
    if (!x87_cache_spans(&ctx, &insn)) {
      emit_x87_cache_flush(&ctx);
      insn_start = e.len;
    }
    x87_cache_span_begin(&ctx);

    /* What the dead-flag scan needs, as the emit loop stands at this instruction. */
    const X86pJitFlagScan flag_scan = {mem,
                                       eip,
                                       boundary,
                                       boundary_user,
                                       count,
                                       MAX_INSNS,
                                       /* No x87 form on the way, so only what this run may still add: an
                                          exit an instruction, and one write-back. */
                                       e.len + ctx.tail_reserve + X86P_A64_X87_FLUSH_BYTES +
                                           18u * X86P_A64_X87_EXIT_BYTES,
                                       code_cap,
                                       can_emit,
                                       ctx.unobserved,
                                       ctx.unobserved && ctx.chain && env->flag_flow.readable ? &env->flag_flow : NULL};

    if (insn.op == (uint8_t)kX86pInsnCall || insn.op == (uint8_t)kX86pInsnRet || is_indirect_branch(&insn)) {
      uint32_t next = pc + insn.length;
      if (is_indirect_branch(&insn)) {
        emit_jmp_indirect(&ctx, &insn, pc);
      } else if (insn.op != (uint8_t)kX86pInsnCall) {
        emit_ret(&ctx, insn.operands == 1 ? insn.operand[0].imm : 0u, pc);
      } else if (insn.operand[0].kind == kX86pOperandImm) {
        emit_call_rel(&ctx, next, next + insn.operand[0].imm, pc);
      } else {
        emit_call_indirect(&ctx, &insn, next, pc);
      }
      pc = next;
      count++;
      terminated = 1;
      break;
    }

    if (is_relative_branch(&insn)) {
      const int loops = !side_exit && is_loop_back(&ctx, &insn, pc, code_cap - reserved);
      uint32_t next = pc + insn.length;
      uint32_t target = next + insn.operand[0].imm;
      if (side_exit) {
        const int dead = ctx.sunk.on && x86p_jit_flag_write_is_dead(&flag_scan, next);
        const int exit_dead = dead && flags_dead_after_block(&flag_scan, target);
        if (emit_jcc_side(&ctx, insn.cond, target, last_kind, last_w, dead, exit_dead)) {
          /* X86pCpu still holds the tuple from before the one that was sunk. */
          last_kind = stored_kind;
          last_w = stored_w;
        }
        pc = next;
        count++;
        continue;
      }
      if (!loops) {
        x86p_a64_emit_x86_math_off(&e);
      }
      if (loops) {
        if (insn.op == (uint8_t)kX86pInsnJcc) {
          const int dead = ctx.sunk.on && flags_dead_after_block(&flag_scan, target);
          const int exit_dead = dead && flags_dead_after_block(&flag_scan, next);
          (void)emit_jcc_side(&ctx, insn.cond ^ 1u, next, last_kind, last_w, dead, exit_dead);
        }
        emit_loop_back(&ctx);
        out->loops = 1u;
      } else if (insn.op == (uint8_t)kX86pInsnJmp) {
        emit_exit(&ctx, target);
      } else if (insn.op != kX86pInsnJcc) {
        emit_loop(&ctx, &insn, target, next);
      } else {
        const int dead =
            ctx.sunk.on && flags_dead_after_block(&flag_scan, target) && flags_dead_after_block(&flag_scan, next);
        emit_jcc(&ctx, insn.cond, target, next, last_kind, last_w, dead);
      }
      pc = next;
      count++;
      terminated = 1;
      break;
    }

    ctx.carry_unread = 0;
    if (insn.op == (uint8_t)kX86pInsnAlu || insn.op == (uint8_t)kX86pInsnAluUnary ||
        (insn.op == (uint8_t)kX86pInsnSimd && x86p_simd_writes_flags((X86pSimdOp)insn.simd))) {
      X86pInsn jcc;
      ctx.sink_flags = jcc_follows(&ctx, pc + insn.length, &jcc);
      ctx.sink_cond = ctx.sink_flags ? jcc.cond : 0u;
      ctx.carry_unread = ctx.sink_flags && insn.op == (uint8_t)kX86pInsnAluUnary &&
                         leaves_carry_unread(&flag_scan, &jcc, pc + insn.length);
      stored_kind = last_kind;
      stored_w = last_w;
    }

    switch (insn.op) {
    case kX86pInsnNop:
      break;
    case kX86pInsnLockedRmw:
      emit_locked(&ctx, &insn, locked, pc);
      last_kind = -1;
      last_w = -1;
      break;
    case kX86pInsnShld:
    case kX86pInsnShrd:
      emit_double_shift(&ctx, &insn, pc);
      last_kind = -1;
      last_w = -1;
      break;
    case kX86pInsnBit:
      emit_bit(&ctx, &insn, pc);
      last_kind = -1;
      last_w = -1;
      break;
    case kX86pInsnBsf:
    case kX86pInsnBsr:
      emit_bit_scan(&ctx, &insn, pc);
      last_kind = -1;
      last_w = -1;
      break;
    case kX86pInsnXadd:
    case kX86pInsnCmpxchg:
      /* x86p_alu records the ADD or CMP tuple for every outcome. */
      emit_exchange_rmw(&ctx, &insn, pc);
      last_kind = insn.op == (uint8_t)kX86pInsnXadd ? (int)kX86pFlagsAdd : (int)kX86pFlagsSub;
      last_w = insn.operand[0].size;
      break;
    case kX86pInsnCmpxchg8b:
      emit_cmpxchg8b(&ctx, &insn, pc);
      last_kind = -1;
      last_w = -1;
      break;
    case kX86pInsnCmovcc:
      emit_cmovcc(&ctx, &insn, pc, last_kind, last_w);
      break;
    case kX86pInsnPushad:
    case kX86pInsnPopad:
      emit_stack_all(&ctx, insn.op, pc);
      break;
    case kX86pInsnSimd:
      if (!emit_sse(&ctx, &insn, pc)) {
        emit_simd_call(&ctx, &insn, pc);
      }
      if (x86p_simd_writes_flags((X86pSimdOp)insn.simd)) {
        last_kind = (int)kX86pFlagsExplicit;
        last_w = 4;
      }
      break;
    case kX86pInsnMov:
      emit_mov(&ctx, &insn, pc);
      break;
    case kX86pInsnMovzx:
      emit_movx(&ctx, &insn, 0, pc);
      break;
    case kX86pInsnMovsx:
      emit_movx(&ctx, &insn, 1, pc);
      break;
    case kX86pInsnXchg:
      emit_xchg32(&ctx, &insn, pc);
      break;
    case kX86pInsnSetcc:
      emit_setcc(&ctx, &insn, pc, last_kind, last_w);
      break;
    case kX86pInsnAluUnary: {
      int dead = x86p_jit_flag_write_is_dead(&flag_scan, pc + insn.length);
      int k = emit_alu_unary_inline(&ctx, &insn, last_kind, dead, pc);
      if (k >= 0 && !dead) {
        last_kind = k;
        last_w = insn.operand[0].size;
      }
      break;
    }
    case kX86pInsnLea:
      emit_lea(&ctx, &insn);
      break;
    case kX86pInsnLeave:
      emit_leave(&ctx, pc);
      break;
    case kX86pInsnCdq:
      emit_cdq(&e);
      break;
    case kX86pInsnCwde:
      emit_cwde(&e);
      break;
    case kX86pInsnBswap:
      emit_bswap(&e, insn.operand[0].reg);
      break;
    case kX86pInsnDiv:
      emit_div32(&ctx, &insn, pc, 0);
      break;
    case kX86pInsnIdiv:
      emit_div32(&ctx, &insn, pc, 1);
      break;
    case kX86pInsnMul:
      emit_mul32(&ctx, &insn, pc);
      last_kind = -1;
      last_w = -1;
      break;
    case kX86pInsnImul:
      if (insn.operands == 1) {
        emit_mul32(&ctx, &insn, pc);
      } else {
        emit_imul_to_register(&ctx, &insn, pc, x86p_jit_flag_write_is_dead(&flag_scan, pc + insn.length));
      }
      last_kind = -1;
      last_w = -1;
      break;
    case kX86pInsnString:
      emit_string(&ctx, &insn, pc);
      if (insn.str == (uint8_t)kX86pStringScas || insn.str == (uint8_t)kX86pStringCmps) {
        last_kind = -1;
        last_w = -1;
      }
      break;
    case kX86pInsnX87:
      /* The synchronous, masked-exception x87 model has no pending work. */
      if (insn.x87 == kX86pX87InsnWait) {
        break;
      }
      if (x87_register_is_emittable(&insn)) {
        emit_x87_register(&ctx, &insn);
      } else if (x87_fn_is_emittable(&insn)) {
        emit_x87_fn(&ctx, &insn);
      } else if (x87_control_is_emittable(&insn)) {
        emit_x87_control(&ctx, &insn, pc);
        ctx.x87_run.mode_proven = 0;
      } else if (x87_arith_is_emittable(&insn)) {
        emit_x87_arith(&ctx, &insn, pc);
      } else if (x87_compare_mem_is_emittable(&insn)) {
        emit_x87_compare_mem(&ctx, &insn, pc);
      } else if (x87_store_reg_is_emittable(&insn)) {
        emit_x87_store_reg(&ctx, &insn);
      } else if (x87_store_mem_is_emittable(&insn)) {
        emit_x87_store_mem(&ctx, &insn, pc);
      } else if (x87_constant_is_emittable(&insn)) {
        emit_x87_constant(&ctx, &insn);
      } else if (x87_status_ax_is_emittable(&insn)) {
        emit_x87_status_ax(&ctx);
      } else if (x87_clear_exceptions_is_emittable(&insn)) {
        emit_x87_clear_exceptions(&ctx);
      } else if (x87_compare_flags_is_emittable(&insn)) {
        emit_x87_compare_flags(&ctx, &insn);
        last_kind = (int)kX86pFlagsExplicit;
        last_w = -1;
      } else if (x87_m80_is_emittable(&insn)) {
        emit_x87_m80(&ctx, &insn, pc);
      } else {
        emit_x87_load(&ctx, &insn, pc);
      }
      break;
    case kX86pInsnPush:
      emit_push(&ctx, &insn, pc);
      break;
    case kX86pInsnPop:
      emit_pop(&ctx, &insn, pc);
      break;
    case kX86pInsnRdtsc:
    case kX86pInsnCpuid:
    case kX86pInsnCld:
    case kX86pInsnStd:
    case kX86pInsnSahf:
    case kX86pInsnLahf:
      emit_cpu_transfer(&ctx, insn.op);
      if (insn.op == kX86pInsnSahf) {
        last_kind = (int)kX86pFlagsExplicit;
        last_w = -1;
      }
      break;
    case kX86pInsnPushfd:
      emit_pushfd(&ctx, pc);
      break;
    case kX86pInsnPopfd:
      emit_popfd(&ctx, pc);
      /* x86p_flags_set_explicit unconditionally records Explicit, exactly
         like ADC/SBB below -- the next carry-in is statically known rather
         than worth a helper call to ask. */
      last_kind = (int)kX86pFlagsExplicit;
      last_w = -1;
      break;
    case kX86pInsnAlu: {
      X86pA64Alu host;
      X86pFlagKind kind;
      int writes_dest;
      if (inline_alu_shape(insn.alu, &host, &kind, &writes_dest)) {
        int dead = x86p_jit_flag_write_is_dead(&flag_scan, pc + insn.length);
        emit_alu_inline(&ctx, &insn, host, kind, writes_dest, dead, pc);
        if (!dead) {
          last_kind = (int)kind;
          last_w = insn.operand[0].size;
        }
      } else if (x86p_alu_is_shift(insn.alu)) {
        int dead = x86p_jit_flag_write_is_dead(&flag_scan, pc + insn.length);
        int k = emit_shift_inline(&ctx, &insn, dead, pc);
        if (k == SHIFT_FLAGS_UNKNOWN) {
          last_kind = -1;
          last_w = -1;
        } else if (k != SHIFT_FLAGS_UNCHANGED && !dead) {
          last_kind = k;
          last_w = insn.operand[0].size;
        }
      } else {
        emit_alu_helper(&ctx, &insn, pc);
        if (insn.alu >= (uint8_t)kX86pAluShl && insn.alu <= (uint8_t)kX86pAluRcr) {
          last_kind = -1;
          last_w = -1;
        } else {
          last_kind = (int)kX86pFlagsExplicit;
          last_w = -1;
        }
      }
      break;
    }
    default:
      say(reason, reason_len, "internal: %s passed can_emit but has no emitter", insn.mnemonic);
      return kX86pJitOutOfSpace;
    }
    x87_cache_span_end(&ctx, pc);

    pc += insn.length;
    count++;
  }

  if (!within_bound(e.len - insn_start, WORST_CASE_INSN_BYTES, "the instruction ending", pc, reason, reason_len)) {
    return kX86pJitOutOfSpace;
  }
  emit_x87_cache_flush(&ctx);
  emit_sunk_flags(&ctx);
  x86p_a64_emit_vectors_flush(&e); /* nothing, after a transfer */
  e.vectors.valid = 0;             /* the tail's calls are other paths' */
  tail_start = e.len;
  if (!terminated) {
    x86p_a64_emit_x86_math_off(&e);
    emit_block_end(&ctx, pc, exit);
  }

  /*
   * The shared fault stub, AFTER the normal return so it is never fallen
   * into. FAULTPC_REG holds the guest EIP of whichever access failed, set
   * immediately before each bounds check.
   */
  if (ctx.nfaults) {
    unsigned f;
    for (f = 0; f < ctx.nfaults; f++) {
      x86p_a64_emit_bind(&e, ctx.faults[f]);
    }
    x86p_a64_emit_store32(&e, CPU_REG, eip_off(), FAULTPC_REG);
    x86p_a64_emit_mov_w_imm32(&e, kA64X0, (uint32_t)kX86pJitExitMemoryFault);
    emit_frame_return(&ctx);
  }

  if (ctx.ndivide_faults) {
    unsigned f;
    for (f = 0; f < ctx.ndivide_faults; f++) {
      x86p_a64_emit_bind(&e, ctx.divide_faults[f]);
    }
    x86p_a64_emit_store32(&e, CPU_REG, eip_off(), FAULTPC_REG);
    x86p_a64_emit_mov_w_imm32(&e, kA64X0, (uint32_t)kX86pJitExitDivideError);
    emit_frame_return(&ctx);
  }

  emit_side_exits(&ctx);
  emit_tail_routines(&ctx);
  emit_sse_tail(&ctx);
  emit_x87_routines(&ctx);
  emit_x87_cache_tail(&ctx);
  const size_t tail_end = e.len;
  emit_shared_ways(&ctx);
  if (!within_bound(
          tail_end - tail_start, EPILOGUE_BYTES + ctx.tail_reserve, "the tail of the block", eip, reason, reason_len)) {
    return kX86pJitOutOfSpace;
  }

  if (!x86p_a64_emit_sites_bound(&e)) {
    say(reason, reason_len, "internal: %u jump site(s) left unbound at %08X", e.sites_made - e.sites_bound, eip);
    return kX86pJitOutOfSpace;
  }

  if (!x86p_a64_emit_ok(&e)) {
    say(reason, reason_len, "code buffer of %zu byte(s) too small for the block at %08X", code_cap, eip);
    return kX86pJitOutOfSpace;
  }
  if (count == 0) {
    say(reason, reason_len, "translated 0 instructions at %08X", eip);
    return kX86pJitUnsupportedAtEntry;
  }

  out->entry = code;
  out->guest_eip = eip;
  out->guest_len = pc - eip;
  out->insns = count;
  out->host_bytes = e.len;
  out->stopper = stopper;
  out->flag_helper_calls = ctx.flag_helper_calls;
  out->conds = ctx.conds;
  out->cond_helper_calls = ctx.cond_helper_calls;
  out->cond_inline = ctx.cond_inline;
  out->cond_unknown_kind = ctx.cond_unknown_kind;
  out->ends_in_branch = terminated;
  out->chain_exits = ctx.chain_exits;
  out->chain_exits_unslotted = ctx.chain_exits_unslotted;
  out->leaf_calls = ctx.leaf_calls;
  out->leaf_sites = ctx.leaf_site_count;
  return kX86pJitOk;
}

X86pJitExit x86p_jit_enter(const X86pJitBlock *b, X86pCpu *cpu) {
  uint32_t (*fn)(X86pCpu *);
  if (!b || !b->entry || !cpu) {
    return kX86pJitExitUnsupported;
  }
  *(void **)&fn = b->entry;
  return (X86pJitExit)fn(cpu);
}

int x86p_jit_can_translate(const X86pInsn *insn) {
  return can_emit(insn);
}
