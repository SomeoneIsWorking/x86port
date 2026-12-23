/*
 * jit_arm64_sse.c -- SSE and SSE2 on XMM registers as Advanced SIMD.
 *
 * An XMM register is loaded from X86pCpu, computed on in V0..V7 and stored
 * back, always as a whole Q register, so that a load finds the last store and
 * the core can forward it. Host memory comes from HOSTPTR_REG.
 *
 * Where the two instruction sets give different answers:
 *   - A NaN result. x86 returns the first operand's NaN, else the second's,
 *     else a negative quiet one; ARM's rule and its default NaN differ. The
 *     inline path tests the result, and a block's cold tail runs the
 *     instruction's semantics owner (jit_call_forms.h) instead.
 *   - MIN and MAX return the second operand on equality or a NaN: a compare
 *     and a select, not FMIN.
 *   - An integer conversion out of range gives 0x80000000 on x86 and
 *     saturates on ARM.
 * A form not emitted here is refused by emit_sse and goes to the helper.
 */
#include "emit_arm64_vector.h"
#include "jit_arm64_internal.h"
#include "jit_call_forms.h"
#include "simd.h"

/* V0: the destination's old value. V1: the source. V2: the result. */
enum { A = 0, B = 1, R = 2, T = 3, U = 4, W = 5 };

/* One cold call: site, five constants and two moves, and the branch back. */
#define COLD_BYTES 64u

static int32_t xmm_off(const X86pOperand *o) {
  return (int32_t)offsetof(X86pCpu, xmm) + o->reg * 16;
}

static int is_xmm(const X86pOperand *o) {
  return o->kind == kX86pOperandXmm && o->reg >= 0 && o->reg < 8;
}

static int is_memory(const X86pOperand *o) {
  return o->kind == kX86pOperandMem && !o->addr16;
}

static int is_gpr(const X86pOperand *o) {
  return o->kind == kX86pOperandReg && o->reg >= 0 && o->reg < 8 && o->size == 4;
}

static void op3(BlockCtx *c, uint32_t word, unsigned rd, unsigned rn, unsigned rm) {
  x86p_a64_emit_vector(c->e, word, rd, rn, rm);
}

static void load_xmm(BlockCtx *c, unsigned v, const X86pOperand *o) {
  x86p_a64_emit_load_v(c->e, 16u, v, CPU_REG, xmm_off(o));
}

static void store_xmm(BlockCtx *c, const X86pOperand *o, unsigned v) {
  x86p_a64_emit_store_v(c->e, 16u, CPU_REG, xmm_off(o), v);
}

/* `v` = the source: a whole register, or the bytes the instruction reads. */
static void load_source(BlockCtx *c, unsigned v, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *s = &insn->operand[1];
  if (s->kind == kX86pOperandMem) {
    const unsigned bytes = x86p_simd_memory_bytes(insn);
    emit_mem_prepare_w(c, s, pc, (int)bytes);
    x86p_a64_emit_load_v(c->e, bytes, v, HOSTPTR_REG, 0);
  } else if (s->kind == kX86pOperandReg) {
    x86p_a64_emit_load_v(c->e, 4u, v, CPU_REG, reg_off(s->reg));
  } else {
    load_xmm(c, v, s);
  }
}

/* `site` leaves for the instruction's helper, which returns to here. */
static void cold_call(BlockCtx *c, const X86pInsn *insn, X86pA64EmitSite site) {
  const X86pSimdCallShape call = x86p_jit_simd_call_shape(insn);
  X86pA64ColdSimd *cold = &c->cold_simd[c->ncold_simd++];
  cold->site = site;
  cold->resume = x86p_a64_emit_label(c->e);
  cold->shape = call.shape;
  cold->immediate = call.immediate;
  cold->memory = call.memory != NULL;
  c->tail_reserve += COLD_BYTES;
}

static int cold_call_fits(const BlockCtx *c) {
  return c->e->len + X86P_JIT_WORST_CASE_INSN_BYTES + X86P_JIT_EPILOGUE_BYTES + c->tail_reserve + COLD_BYTES <=
         c->e->cap;
}

void emit_sse_tail(BlockCtx *c) {
  for (unsigned i = 0; i < c->ncold_simd; i++) {
    const X86pA64ColdSimd *cold = &c->cold_simd[i];
    x86p_a64_emit_bind(c->e, cold->site);
    if (cold->memory) {
      x86p_a64_emit_mov_x_x(c->e, kA64X1, HOSTPTR_REG);
    } else {
      x86p_a64_emit_mov_x_imm64(c->e, kA64X1, 0u);
    }
    x86p_a64_emit_mov_w_imm32(c->e, kA64X2, cold->shape);
    x86p_a64_emit_mov_w_imm32(c->e, kA64X3, cold->immediate);
    x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
    emit_call(c->e, (void *)&x86p_jit_simd_call);
    x86p_a64_emit_bind_to(c->e, x86p_a64_emit_b(c->e), cold->resume);
  }
}

/* ---- arithmetic ------------------------------------------------------------ */

typedef enum Shape { kPs, kPd, kSs, kSd } Shape;

typedef struct Arithmetic {
  uint32_t word;
  Shape shape;
  int unary; /* SQRT reads only the source */
} Arithmetic;

static int arithmetic_of(X86pSimdOp op, Arithmetic *out) {
#define FAMILY(name, vector, unary)                                                                                    \
  case kX86pSimd##name##ps:                                                                                            \
    *out = (Arithmetic){kA64V##vector##4s, kPs, unary};                                                                \
    return 1;                                                                                                          \
  case kX86pSimd##name##pd:                                                                                            \
    *out = (Arithmetic){kA64V##vector##2d, kPd, unary};                                                                \
    return 1;                                                                                                          \
  case kX86pSimd##name##ss:                                                                                            \
    *out = (Arithmetic){kA64V##vector##S, kSs, unary};                                                                 \
    return 1;                                                                                                          \
  case kX86pSimd##name##sd:                                                                                            \
    *out = (Arithmetic){kA64V##vector##D, kSd, unary};                                                                 \
    return 1
  switch (op) {
    FAMILY(Add, Fadd, 0);
    FAMILY(Sub, Fsub, 0);
    FAMILY(Mul, Fmul, 0);
    FAMILY(Div, Fdiv, 0);
    FAMILY(Sqrt, Fsqrt, 1);
  default:
    return 0;
  }
#undef FAMILY
}

/* A branch taken when a lane of R is a NaN. */
static X86pA64EmitSite branch_on_nan(BlockCtx *c, Shape shape) {
  if (shape == kSs || shape == kSd) {
    op3(c, shape == kSs ? kA64VFcmpS : kA64VFcmpD, 0u, R, R);
    return x86p_a64_emit_bcc(c->e, kA64CondVs);
  }
  op3(c, shape == kPs ? kA64VFcmeq4s : kA64VFcmeq2d, T, R, R);
  op3(c, kA64VUminvS4s, T, T, 0u);
  x86p_a64_emit_fmov_w_s(c->e, kA64X0, T);
  return x86p_a64_emit_cbz_w(c->e, kA64X0);
}

/* R into the destination: all of it, or its low lane over A's others. */
static void store_result(BlockCtx *c, const X86pInsn *insn, Shape shape) {
  if (shape == kSs || shape == kSd) {
    x86p_a64_emit_insert_lane(c->e, shape == kSs ? 2u : 3u, A, 0u, R, 0u);
    store_xmm(c, &insn->operand[0], A);
  } else {
    store_xmm(c, &insn->operand[0], R);
  }
}

static void emit_arithmetic(BlockCtx *c, const X86pInsn *insn, const Arithmetic *how, uint32_t pc) {
  load_source(c, B, insn, pc);
  if (!how->unary || how->shape == kSs || how->shape == kSd) {
    load_xmm(c, A, &insn->operand[0]);
  }
  if (how->unary) {
    op3(c, how->word, R, B, 0u);
  } else {
    op3(c, how->word, R, A, B);
  }
  const X86pA64EmitSite nan = branch_on_nan(c, how->shape);
  store_result(c, insn, how->shape);
  cold_call(c, insn, nan);
}

/* a < b ? a : b, and a > b ? a : b. */
static int emit_min_max(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  Shape shape;
  int max = 0;
  switch ((X86pSimdOp)insn->simd) {
  case kX86pSimdMaxps:
    max = 1; /* fall through */
  case kX86pSimdMinps:
    shape = kPs;
    break;
  case kX86pSimdMaxpd:
    max = 1; /* fall through */
  case kX86pSimdMinpd:
    shape = kPd;
    break;
  case kX86pSimdMaxss:
    max = 1; /* fall through */
  case kX86pSimdMinss:
    shape = kSs;
    break;
  case kX86pSimdMaxsd:
    max = 1; /* fall through */
  case kX86pSimdMinsd:
    shape = kSd;
    break;
  default:
    return 0;
  }
  load_source(c, B, insn, pc);
  load_xmm(c, A, &insn->operand[0]);
  op3(c, shape == kPs || shape == kSs ? kA64VFcmgt4s : kA64VFcmgt2d, R, max ? A : B, max ? B : A);
  op3(c, kA64VBsl, R, A, B);
  store_result(c, insn, shape);
  return 1;
}

static int emit_compare(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  Shape shape;
  switch ((X86pSimdOp)insn->simd) {
  case kX86pSimdCmpps:
    shape = kPs;
    break;
  case kX86pSimdCmppd:
    shape = kPd;
    break;
  case kX86pSimdCmpss:
    shape = kSs;
    break;
  case kX86pSimdCmpsd:
    shape = kSd;
    break;
  default:
    return 0;
  }
  const int single = shape == kPs || shape == kSs;
  const uint32_t equal = single ? kA64VFcmeq4s : kA64VFcmeq2d;
  const unsigned predicate = insn->operand[2].imm & 7u;
  load_source(c, B, insn, pc);
  load_xmm(c, A, &insn->operand[0]);
  switch (predicate & 3u) {
  case 0: /* EQ, NEQ */
    op3(c, equal, R, A, B);
    break;
  case 1: /* LT, NLT */
    op3(c, single ? kA64VFcmgt4s : kA64VFcmgt2d, R, B, A);
    break;
  case 2: /* LE, NLE */
    op3(c, single ? kA64VFcmge4s : kA64VFcmge2d, R, B, A);
    break;
  default: /* UNORD, ORD: both operands equal themselves */
    op3(c, equal, R, A, A);
    op3(c, equal, T, B, B);
    op3(c, kA64VAnd, R, R, T);
    break;
  }
  if (predicate == 3u || (predicate > 3u && predicate != 7u)) {
    op3(c, kA64VMvn, R, R, 0u);
  }
  store_result(c, insn, shape);
  return 1;
}

/* COMISS and its three relatives: an explicit EFLAGS word (flags.h). */
static void emit_compare_flags(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const int single = insn->simd == kX86pSimdComiss || insn->simd == kX86pSimdUcomiss;
  X86pA64Emit *e = c->e;
  load_source(c, B, insn, pc);
  load_xmm(c, A, &insn->operand[0]);
  x86p_a64_emit_mov_w_imm32(e, kA64X0, X86P_EFLAGS_FIXED);
  x86p_a64_emit_mov_w_imm32(e, kA64X2, X86P_EFLAGS_FIXED | X86P_CF);
  x86p_a64_emit_mov_w_imm32(e, kA64X3, X86P_EFLAGS_FIXED | X86P_ZF);
  x86p_a64_emit_mov_w_imm32(e, kA64X4, X86P_EFLAGS_FIXED | X86P_ZF | X86P_PF | X86P_CF);
  x86p_a64_emit_mov_w_imm32(e, kA64X1, 0u);
  op3(c, single ? kA64VFcmpS : kA64VFcmpD, 0u, A, B);
  x86p_a64_emit_csel_w(e, kA64CondMi, kA64X0, kA64X2, kA64X0);
  x86p_a64_emit_csel_w(e, kA64CondEq, kA64X0, kA64X3, kA64X0);
  x86p_a64_emit_csel_w(e, kA64CondVs, kA64X0, kA64X4, kA64X0);
  x86p_a64_emit_mov_w_w(e, kA64X2, kA64X0);
  x86p_a64_emit_alu_w_imm(e, kA64And, kA64X2, X86P_CF);
  x86p_a64_emit_store8_reg(e, CPU_REG, FLAG_CARRY_IN, kA64X2);
  emit_record_flags(c, kA64X0, kA64X1, kA64X1, (int)kX86pFlagsExplicit, 4);
}

/* ---- reciprocal estimates --------------------------------------------------- */

/* `v`'s denormal lanes become the zero of their sign, with the sign mask in U
   and the least normal in W. */
static void drop_denormals(BlockCtx *c, unsigned v) {
  op3(c, kA64VFacgt4s, T, W, v); /* false for a NaN, which stays */
  op3(c, kA64VBic, T, T, U);
  op3(c, kA64VBic, v, v, T);
}

/* The exact quotient, as simd_approx.c computes it. */
static void emit_reciprocal(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pSimdOp op = (X86pSimdOp)insn->simd;
  const Shape shape = op == kX86pSimdRcpss || op == kX86pSimdRsqrtss ? kSs : kPs;
  const int root = op == kX86pSimdRsqrtps || op == kX86pSimdRsqrtss;
  load_source(c, B, insn, pc);
  if (shape == kSs) {
    load_xmm(c, A, &insn->operand[0]);
  }
  op3(c, kA64VMovi4sSign, U, 0u, 0u);
  op3(c, kA64VMovi4sLeastNormal, W, 0u, 0u);
  drop_denormals(c, B);
  if (root) {
    op3(c, shape == kSs ? kA64VFsqrtS : kA64VFsqrt4s, B, B, 0u);
  }
  op3(c, kA64VFmov4sOne, T, 0u, 0u);
  op3(c, shape == kSs ? kA64VFdivS : kA64VFdiv4s, R, T, B);
  const X86pA64EmitSite nan = branch_on_nan(c, shape);
  if (!root) {
    drop_denormals(c, R);
  }
  store_result(c, insn, shape);
  cold_call(c, insn, nan);
}

/* ---- conversions ------------------------------------------------------------ */

/* W0 = X0 when it is an int32 and the source was no NaN, else 0x80000000. */
static void emit_to_gpr(BlockCtx *c, const X86pInsn *insn, uint32_t word, int single, uint32_t pc) {
  load_source(c, B, insn, pc);
  op3(c, word, kA64X0, B, 0u);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X1, UINT32_C(0x80000000));
  op3(c, (uint32_t)kA64VCmpXWsxtw, 31u, kA64X0, kA64X0);
  x86p_a64_emit_csel_w(c->e, kA64CondEq, kA64X0, kA64X0, kA64X1);
  op3(c, single ? kA64VFcmpS : kA64VFcmpD, 0u, B, B);
  x86p_a64_emit_csel_w(c->e, kA64CondVc, kA64X0, kA64X0, kA64X1);
  x86p_a64_emit_store32(c->e, CPU_REG, reg_off(insn->operand[0].reg), kA64X0);
}

static int emit_conversion(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0];
  uint32_t word;
  Shape shape = kPs;
  switch ((X86pSimdOp)insn->simd) {
  case kX86pSimdCvtss2si:
  case kX86pSimdCvttss2si:
  case kX86pSimdCvtsd2si:
  case kX86pSimdCvttsd2si: {
    const int single = insn->simd == kX86pSimdCvtss2si || insn->simd == kX86pSimdCvttss2si;
    const int truncate = insn->simd == kX86pSimdCvttss2si || insn->simd == kX86pSimdCvttsd2si;
    if (!is_gpr(d)) {
      return 0;
    }
    emit_to_gpr(c,
                insn,
                (uint32_t)(single     ? truncate ? kA64VFcvtzsXS : kA64VFcvtnsXS
                           : truncate ? kA64VFcvtzsXD
                                      : kA64VFcvtnsXD),
                single,
                pc);
    return 1;
  }
  case kX86pSimdCvtps2dq:
  case kX86pSimdCvttps2dq:
    /* A lane at 2^31 or above, or a NaN, fails the compare. Below -2^31 the
       saturated value is 0x80000000 already. */
    load_source(c, B, insn, pc);
    op3(c, insn->simd == kX86pSimdCvttps2dq ? kA64VFcvtzs4s : kA64VFcvtns4s, T, B, 0u);
    op3(c, kA64VMovi4s2Pow31, R, 0u, 0u);
    op3(c, kA64VFcmgt4s, R, R, B);
    op3(c, kA64VMovi4sSign, U, 0u, 0u);
    op3(c, kA64VBsl, R, T, U);
    store_xmm(c, d, R);
    return 1;
  case kX86pSimdCvtpd2dq:
  case kX86pSimdCvttpd2dq:
    /* A 64-bit integer that is its own low half sign-extended, of a lane that
       is no NaN, is the answer; the last narrowing clears the upper half. */
    load_source(c, B, insn, pc);
    op3(c, insn->simd == kX86pSimdCvttpd2dq ? kA64VFcvtzs2d : kA64VFcvtns2d, T, B, 0u);
    op3(c, kA64VXtn2s, R, T, 0u);
    op3(c, kA64VSxtl2d, R, R, 0u);
    op3(c, x86p_a64_vector_size(kA64VCmeq, 3u), R, R, T);
    op3(c, kA64VFcmeq2d, W, B, B);
    op3(c, kA64VAnd, R, R, W);
    op3(c, kA64VMovi4sSign, U, 0u, 0u);
    op3(c, kA64VBsl, R, T, U);
    op3(c, kA64VXtn2s, R, R, 0u);
    store_xmm(c, d, R);
    return 1;
  case kX86pSimdCvtsi2ss:
  case kX86pSimdCvtsi2sd: {
    const X86pOperand *s = &insn->operand[1];
    const int single = insn->simd == kX86pSimdCvtsi2ss;
    if (s->kind == kX86pOperandMem) {
      emit_mem_prepare_w(c, s, pc, 4);
      x86p_a64_emit_load32(c->e, kA64X0, HOSTPTR_REG, 0);
    } else {
      x86p_a64_emit_load32(c->e, kA64X0, CPU_REG, reg_off(s->reg));
    }
    op3(c, single ? kA64VScvtfSW : kA64VScvtfDW, R, kA64X0, 0u);
    load_xmm(c, A, d);
    store_result(c, insn, single ? kSs : kSd);
    return 1;
  }
  case kX86pSimdCvtdq2ps:
    word = kA64VScvtf4s;
    break;
  case kX86pSimdCvtps2pd:
    word = kA64VFcvtl2d;
    break;
  case kX86pSimdCvtpd2ps:
    word = kA64VFcvtn2s;
    break;
  case kX86pSimdCvtdq2pd:
    load_source(c, B, insn, pc);
    op3(c, kA64VSxtl2d, B, B, 0u);
    op3(c, kA64VScvtf2d, R, B, 0u);
    store_xmm(c, d, R);
    return 1;
  case kX86pSimdCvtss2sd:
    word = kA64VFcvtDS;
    shape = kSd;
    break;
  case kX86pSimdCvtsd2ss:
    word = kA64VFcvtSD;
    shape = kSs;
    break;
  default:
    return 0;
  }
  /* A NaN keeps its payload and is quieted, as on x86. */
  load_source(c, B, insn, pc);
  op3(c, word, R, B, 0u);
  if (shape != kPs) {
    load_xmm(c, A, d);
  }
  store_result(c, insn, shape);
  return 1;
}

/* ---- movement --------------------------------------------------------------- */

static int emit_move(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0], *s = &insn->operand[1];
  const X86pSimdOp op = (X86pSimdOp)insn->simd;
  unsigned bytes;
  switch (op) {
  case kX86pSimdMovaps:
    bytes = 16u;
    break;
  case kX86pSimdMovss:
  case kX86pSimdMovd:
    bytes = 4u;
    break;
  case kX86pSimdMovsd:
  case kX86pSimdMovq:
    bytes = 8u;
    break;
  case kX86pSimdMovlps:
  case kX86pSimdMovhps: {
    const unsigned half = op == kX86pSimdMovhps;
    if (is_memory(d) && is_xmm(s)) {
      emit_mem_prepare_w(c, d, pc, 8);
      load_xmm(c, B, s);
      if (half) {
        x86p_a64_emit_dup_lane(c->e, 3u, B, B, 1u);
      }
      x86p_a64_emit_store_v(c->e, 8u, HOSTPTR_REG, 0, B);
      return 1;
    }
    if (!is_xmm(d) || !is_memory(s)) {
      return 0;
    }
    load_source(c, B, insn, pc);
    load_xmm(c, A, d);
    x86p_a64_emit_insert_lane(c->e, 3u, A, half, B, 0u);
    store_xmm(c, d, A);
    return 1;
  }
  case kX86pSimdMovhlps:
  case kX86pSimdMovlhps: {
    const unsigned high = op == kX86pSimdMovlhps;
    if (!is_xmm(d) || !is_xmm(s)) {
      return 0;
    }
    load_xmm(c, B, s);
    load_xmm(c, A, d);
    x86p_a64_emit_insert_lane(c->e, 3u, A, high, B, !high);
    store_xmm(c, d, A);
    return 1;
  }
  default:
    return 0;
  }
  if (is_xmm(s) && (is_memory(d) || (op == kX86pSimdMovd && is_gpr(d)))) {
    if (is_memory(d)) {
      emit_mem_prepare_w(c, d, pc, (int)bytes);
    }
    load_xmm(c, B, s);
    if (is_memory(d)) {
      x86p_a64_emit_store_v(c->e, bytes, HOSTPTR_REG, 0, B);
    } else {
      x86p_a64_emit_store_v(c->e, 4u, CPU_REG, reg_off(d->reg), B);
    }
    return 1;
  }
  if (!is_xmm(d)) {
    return 0;
  }
  if (is_memory(s) || (op == kX86pSimdMovd && is_gpr(s))) {
    load_source(c, B, insn, pc); /* the rest of the register is cleared */
    store_xmm(c, d, B);
    return 1;
  }
  if (!is_xmm(s)) {
    return 0;
  }
  if (op == kX86pSimdMovaps) {
    load_xmm(c, B, s);
    store_xmm(c, d, B);
    return 1;
  }
  if (op == kX86pSimdMovq) {
    x86p_a64_emit_load_v(c->e, 8u, B, CPU_REG, xmm_off(s));
    store_xmm(c, d, B);
    return 1;
  }
  if (op == kX86pSimdMovd) {
    return 0;
  }
  load_xmm(c, R, s);
  load_xmm(c, A, d);
  store_result(c, insn, op == kX86pSimdMovss ? kSs : kSd);
  return 1;
}

/* The sign bits, gathered to the low end of each half and joined. */
static int emit_sign_mask(BlockCtx *c, const X86pInsn *insn) {
  const X86pOperand *d = &insn->operand[0], *s = &insn->operand[1];
  if ((insn->simd != kX86pSimdMovmskps && insn->simd != kX86pSimdMovmskpd) || !is_gpr(d) || !is_xmm(s)) {
    return 0;
  }
  const int single = insn->simd == kX86pSimdMovmskps;
  load_xmm(c, B, s);
  if (single) {
    op3(c, kA64VUshr4sBy31, B, B, 0u);
    op3(c, kA64VUsra2dBy31, B, B, 0u);
  } else {
    op3(c, kA64VUshr2dBy63, B, B, 0u);
  }
  x86p_a64_emit_fmov_w_s(c->e, kA64X0, B);
  op3(c, kA64VUmovWS2, kA64X1, B, 0u);
  x86p_a64_emit_alu_w_w_lsl(c->e, kA64Orr, kA64X0, kA64X0, kA64X1, single ? 2u : 1u);
  x86p_a64_emit_store32(c->e, CPU_REG, reg_off(d->reg), kA64X0);
  return 1;
}

/* Two lanes of A and two of B, by a two-bit selector each. */
static void emit_select_lanes(BlockCtx *c, unsigned low, unsigned high, unsigned selector) {
  if (low == high && selector == (selector & 3u) * 0x55u) {
    x86p_a64_emit_dup_lane(c->e, 2u, R, low, selector & 3u);
    return;
  }
  x86p_a64_emit_dup_lane(c->e, 2u, R, low, selector & 3u);
  for (unsigned lane = 1; lane < 4u; lane++) {
    x86p_a64_emit_insert_lane(c->e, 2u, R, lane, lane < 2u ? low : high, (selector >> (2u * lane)) & 3u);
  }
}

static int emit_shuffle(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0];
  const unsigned selector = insn->operand[2].imm & 0xFFu;
  switch ((X86pSimdOp)insn->simd) {
  case kX86pSimdShufps: {
    const int same = is_xmm(&insn->operand[1]) && insn->operand[1].reg == d->reg;
    load_source(c, B, insn, pc);
    if (!same) {
      load_xmm(c, A, d);
    }
    emit_select_lanes(c, same ? B : A, B, selector);
    break;
  }
  case kX86pSimdPshufd:
    load_source(c, B, insn, pc);
    emit_select_lanes(c, B, B, selector);
    break;
  case kX86pSimdShufpd:
    load_source(c, B, insn, pc);
    load_xmm(c, A, d);
    x86p_a64_emit_dup_lane(c->e, 3u, R, A, selector & 1u);
    x86p_a64_emit_insert_lane(c->e, 3u, R, 1u, B, (selector >> 1) & 1u);
    break;
  case kX86pSimdPshuflw:
  case kX86pSimdPshufhw: {
    const unsigned first = insn->simd == kX86pSimdPshufhw ? 4u : 0u;
    load_source(c, B, insn, pc);
    x86p_a64_emit_mov_q_q(c->e, R, B);
    for (unsigned lane = 0; lane < 4u; lane++) {
      x86p_a64_emit_insert_lane(c->e, 1u, R, first + lane, B, first + ((selector >> (2u * lane)) & 3u));
    }
    break;
  }
  default:
    return 0;
  }
  store_xmm(c, d, R);
  return 1;
}

/* ---- lanes and bits: R = op(A, B) in one or two instructions ----------------- */

typedef struct Lanes {
  uint32_t word;
  uint32_t second; /* a narrowing's upper half, taken from B */
  uint8_t swapped; /* op(B, A) */
} Lanes;

static int lanes_of(X86pSimdOp op, Lanes *out) {
#define ONE(name, ...)                                                                                                 \
  case kX86pSimd##name:                                                                                                \
    *out = (Lanes){__VA_ARGS__};                                                                                       \
    return 1
#define SIZED(name, vector, size) ONE(name, x86p_a64_vector_size(kA64V##vector, size), 0u, 0u)
  switch (op) {
    ONE(Andps, kA64VAnd, 0u, 0u);
    ONE(Pand, kA64VAnd, 0u, 0u);
    ONE(Orps, kA64VOrr, 0u, 0u);
    ONE(Por, kA64VOrr, 0u, 0u);
    ONE(Xorps, kA64VEor, 0u, 0u);
    ONE(Pxor, kA64VEor, 0u, 0u);
    ONE(Andnps, kA64VBic, 0u, 1u); /* ~a & b */
    ONE(Pandn, kA64VBic, 0u, 1u);
    SIZED(Unpcklps, Zip1, 2u);
    SIZED(Unpckhps, Zip2, 2u);
    SIZED(Punpcklbw, Zip1, 0u);
    SIZED(Punpcklwd, Zip1, 1u);
    SIZED(Punpckldq, Zip1, 2u);
    SIZED(Punpcklqdq, Zip1, 3u);
    SIZED(Punpckhbw, Zip2, 0u);
    SIZED(Punpckhwd, Zip2, 1u);
    SIZED(Punpckhdq, Zip2, 2u);
    SIZED(Punpckhqdq, Zip2, 3u);
    SIZED(Paddb, Add, 0u);
    SIZED(Paddw, Add, 1u);
    SIZED(Paddd, Add, 2u);
    SIZED(Paddq, Add, 3u);
    SIZED(Psubb, Sub, 0u);
    SIZED(Psubw, Sub, 1u);
    SIZED(Psubd, Sub, 2u);
    SIZED(Psubq, Sub, 3u);
    SIZED(Paddsb, Sqadd, 0u);
    SIZED(Paddsw, Sqadd, 1u);
    SIZED(Paddusb, Uqadd, 0u);
    SIZED(Paddusw, Uqadd, 1u);
    SIZED(Psubsb, Sqsub, 0u);
    SIZED(Psubsw, Sqsub, 1u);
    SIZED(Psubusb, Uqsub, 0u);
    SIZED(Psubusw, Uqsub, 1u);
    SIZED(Pcmpeqb, Cmeq, 0u);
    SIZED(Pcmpeqw, Cmeq, 1u);
    SIZED(Pcmpeqd, Cmeq, 2u);
    SIZED(Pcmpgtb, Cmgt, 0u);
    SIZED(Pcmpgtw, Cmgt, 1u);
    SIZED(Pcmpgtd, Cmgt, 2u);
    SIZED(Pavgb, Urhadd, 0u);
    SIZED(Pavgw, Urhadd, 1u);
    ONE(Pmullw, kA64VMul8h, 0u, 0u);
    ONE(Pminub, kA64VUmin16b, 0u, 0u);
    ONE(Pmaxub, kA64VUmax16b, 0u, 0u);
    ONE(Pminsw, kA64VSmin8h, 0u, 0u);
    ONE(Pmaxsw, kA64VSmax8h, 0u, 0u);
    ONE(Packssdw, kA64VSqxtn4h, kA64VSqxtn8h, 0u);
    ONE(Packsswb, kA64VSqxtn8b, kA64VSqxtn16b, 0u);
    ONE(Packuswb, kA64VSqxtun8b, kA64VSqxtun16b, 0u);
  default:
    return 0;
  }
#undef SIZED
#undef ONE
}

static int emit_lanes(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0], *s = &insn->operand[1];
  Lanes how;
  if (insn->simd == kX86pSimdPmaddwd) {
    load_source(c, B, insn, pc);
    load_xmm(c, A, d);
    op3(c, kA64VSmull4s, R, A, B);
    op3(c, kA64VSmull24s, T, A, B);
    op3(c, kA64VAddp4s, R, R, T);
    store_xmm(c, d, R);
    return 1;
  }
  if (!lanes_of((X86pSimdOp)insn->simd, &how)) {
    return 0;
  }
  if ((insn->simd == kX86pSimdXorps || insn->simd == kX86pSimdPxor) && is_xmm(s) && s->reg == d->reg) {
    op3(c, kA64VMoviZero, R, 0u, 0u);
    store_xmm(c, d, R);
    return 1;
  }
  load_source(c, B, insn, pc);
  load_xmm(c, A, d);
  if (how.second) {
    op3(c, how.word, R, A, 0u);
    op3(c, how.second, R, B, 0u);
  } else {
    op3(c, how.word, R, how.swapped ? B : A, how.swapped ? A : B);
  }
  store_xmm(c, d, R);
  return 1;
}

/* The shifts whose count is an immediate. */
static int emit_shift(BlockCtx *c, const X86pInsn *insn) {
  const X86pOperand *d = &insn->operand[0];
  const uint32_t count = insn->operand[1].imm & 0xFFu;
  X86pA64VectorShift op;
  unsigned size;
  switch ((X86pSimdOp)insn->simd) {
  case kX86pSimdPslldq:
  case kX86pSimdPsrldq:
    load_xmm(c, A, d);
    op3(c, kA64VMoviZero, B, 0u, 0u);
    if (count >= 16u) {
      store_xmm(c, d, B);
    } else if (count != 0u) {
      const int left = insn->simd == kX86pSimdPslldq;
      const uint32_t from = left ? 16u - count : count;
      op3(c, (uint32_t)kA64VExt | (from << 11), R, left ? B : A, left ? A : B);
      store_xmm(c, d, R);
    }
    return 1;
  case kX86pSimdPsllw:
  case kX86pSimdPslld:
  case kX86pSimdPsllq:
    op = kA64VShl;
    size = insn->simd == kX86pSimdPsllw ? 1u : insn->simd == kX86pSimdPslld ? 2u : 3u;
    break;
  case kX86pSimdPsrlw:
  case kX86pSimdPsrld:
  case kX86pSimdPsrlq:
    op = kA64VUshr;
    size = insn->simd == kX86pSimdPsrlw ? 1u : insn->simd == kX86pSimdPsrld ? 2u : 3u;
    break;
  case kX86pSimdPsraw:
  case kX86pSimdPsrad:
    op = kA64VSshr;
    size = insn->simd == kX86pSimdPsraw ? 1u : 2u;
    break;
  default:
    return 0;
  }
  const uint32_t width = 8u << size;
  if (count == 0u) {
    return 1;
  }
  if (count >= width && op != kA64VSshr) {
    op3(c, kA64VMoviZero, R, 0u, 0u);
  } else {
    load_xmm(c, A, d);
    x86p_a64_emit_vector_shift(c->e, op, size, R, A, count > width ? width : count);
  }
  store_xmm(c, d, R);
  return 1;
}

int emit_sse(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0], *s = &insn->operand[1];
  const X86pSimdOp op = (X86pSimdOp)insn->simd;
  Arithmetic how;
  if (insn->operands < 2) {
    return 0;
  }
  if (insn->operands == 2 && (emit_move(c, insn, pc) || emit_sign_mask(c, insn))) {
    return 1;
  }
  if (insn->operands == 2 && is_xmm(d) && s->kind == kX86pOperandImm) {
    return emit_shift(c, insn);
  }
  if (!is_xmm(s) && !is_memory(s) && !is_gpr(s)) {
    return 0;
  }
  if (insn->operands == 2 && emit_conversion(c, insn, pc)) {
    return 1;
  }
  if (!is_xmm(d) || is_gpr(s)) {
    return 0;
  }
  if (insn->operands == 3) {
    return insn->operand[2].kind == kX86pOperandImm && (emit_compare(c, insn, pc) || emit_shuffle(c, insn, pc));
  }
  if (x86p_simd_writes_flags(op)) {
    emit_compare_flags(c, insn, pc);
    return 1;
  }
  if (cold_call_fits(c)) {
    if (arithmetic_of(op, &how)) {
      emit_arithmetic(c, insn, &how, pc);
      return 1;
    }
    if (op == kX86pSimdRcpps || op == kX86pSimdRcpss || op == kX86pSimdRsqrtps || op == kX86pSimdRsqrtss) {
      emit_reciprocal(c, insn, pc);
      return 1;
    }
  }
  return emit_min_max(c, insn, pc) || emit_lanes(c, insn, pc);
}
