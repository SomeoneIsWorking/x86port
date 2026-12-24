/*
 * jit_arm64_sse.c -- SSE and SSE2 on XMM registers as Advanced SIMD.
 *
 * XMM0..XMM7 are V16..V23 inside a block (X86pA64Vectors), V0..V5 scratch.
 * Host memory comes from HOSTPTR_REG.
 *
 * Where the two instruction sets give different answers:
 *   - A NaN result. x86 returns the first operand's NaN, else the second's,
 *     else a negative quiet one; ARM's rule and its default NaN differ.
 *   - MIN and MAX return the second operand on equality or a NaN.
 *   - A scalar operation keeps the destination's other lanes; ARM clears them.
 *   - An integer conversion out of range gives 0x80000000 on x86 and
 *     saturates on ARM.
 * A host with FEAT_AFP answers the first three as x86 does (X86pA64Vectors.
 * x86_math), and one instruction is then one instruction. On another the
 * inline path tests the result for a NaN, and a block's cold tail runs the
 * instruction's semantics owner (jit_call_forms.h) instead.
 * A form not emitted here is refused by emit_sse and goes to the helper.
 */
#include "emit_arm64_vector.h"
#include "jit_arm64_internal.h"
#include "jit_call_forms.h"
#include "simd.h"

#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#elif defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#endif

/* Scratch: a source from memory, a result, and three more. */
enum { B = 1, R = 2, T = 3, U = 4, W = 5 };

/* One cold call at its widest: the XMM registers stored and loaded around it,
   the operand's address, two words of constants, the CPU, the guest's
   registers stored and loaded, and the branch back. */
#define COLD_BYTES 144u

static X86pA64MathUse math_use = kA64MathInLoops;

void x86p_a64_use_x86_math(X86pA64MathUse use) {
  math_use = use;
}

X86pA64MathUse x86p_a64_x86_math_use(void) {
  return x86p_a64_x86_math_available() ? math_use : kA64MathNever;
}

int x86p_a64_x86_math_available(void) {
#if defined(__aarch64__) && defined(__linux__)
  return (getauxval(AT_HWCAP2) >> 20) & 1u; /* HWCAP2_AFP */
#elif defined(__aarch64__) && defined(__APPLE__)
  int has = 0;
  size_t size = sizeof has;
  return sysctlbyname("hw.optional.arm.FEAT_AFP", &has, &size, NULL, 0) == 0 && has;
#else
  return 0;
#endif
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

/* The V register holding a guest register's value. */
static unsigned held(BlockCtx *c, const X86pOperand *o) {
  return x86p_a64_emit_vector_read(c->e, (unsigned)o->reg);
}

/* The V register to write a guest register's new value to, once everything
   that reads the old one is emitted; then `wrote`. */
static unsigned target(const X86pOperand *o) {
  return x86p_a64_vector_register((unsigned)o->reg);
}

static void wrote(BlockCtx *c, const X86pOperand *o) {
  x86p_a64_emit_vector_wrote(c->e, (unsigned)o->reg);
}

static void set_xmm(BlockCtx *c, const X86pOperand *o, unsigned v) {
  x86p_a64_emit_mov_q_q(c->e, target(o), v);
  wrote(c, o);
}

/* The V register holding the source, which is not to be written: the guest
   register's own, or `scratch` with the bytes the instruction reads. */
static unsigned source(BlockCtx *c, unsigned scratch, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *s = &insn->operand[1];
  if (s->kind == kX86pOperandMem) {
    const unsigned bytes = x86p_simd_memory_bytes(insn);
    c->host_at = emit_host_operand(c, s, pc, (int)bytes);
    x86p_a64_emit_load_v(c->e, bytes, scratch, c->host_at.base, c->host_at.disp);
    return scratch;
  }
  if (s->kind == kX86pOperandReg) {
    x86p_a64_emit_load_v(c->e, 4u, scratch, CPU_REG, reg_off(s->reg));
    return scratch;
  }
  return held(c, s);
}

/* `site` leaves for the instruction's helper, which returns to here; `dirty` is
   X86pA64Vectors.dirty at the branch. */
static void cold_call(BlockCtx *c, const X86pInsn *insn, X86pA64EmitSite site, uint8_t dirty) {
  const X86pSimdCallShape call = x86p_jit_simd_call_shape(insn);
  X86pA64ColdSimd *cold = &c->cold_simd[c->ncold_simd++];
  cold->site = site;
  cold->shape = call.shape;
  cold->immediate = call.immediate;
  cold->memory = call.memory != NULL;
  cold->at = c->host_at;
  cold->bases = x86p_a64_emit_bases_held(c->e);
  cold->resume = x86p_a64_emit_resume(c->e);
  cold->dirty = dirty;
  cold->valid = c->e->vectors.valid;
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
      x86p_a64_emit_lea64(c->e, kA64X1, cold->at.base, cold->at.disp);
    } else {
      x86p_a64_emit_mov_x_imm64(c->e, kA64X1, 0u);
    }
    x86p_a64_emit_mov_w_imm32(c->e, kA64X2, cold->shape);
    x86p_a64_emit_mov_w_imm32(c->e, kA64X3, cold->immediate);
    c->e->vectors.dirty = cold->dirty;
    c->e->vectors.valid = cold->valid;
    if (cold->bases) {
      x86p_a64_emit_push_pair(c->e, kA64X16, kA64X17); /* the way back goes on using them */
    }
    if (c->shared) {
      emit_shared_call(c->e, c->shared->simd_call);
    } else {
      x86p_a64_emit_mov_x_x(c->e, kA64X0, CPU_REG);
      emit_cpu_call(c->e, (void *)&x86p_jit_simd_call);
    }
    if (cold->bases) {
      x86p_a64_emit_pop_pair(c->e, kA64X16, kA64X17);
    }
    x86p_a64_emit_bind_to(c->e, x86p_a64_emit_b(c->e), cold->resume);
  }
  c->e->vectors.dirty = 0;
  c->e->vectors.valid = 0;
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

int sse_is_arithmetic(X86pSimdOp op) {
  Arithmetic how;
  return arithmetic_of(op, &how);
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

/* R into the destination: all of it, or its low lane. */
static void store_result(BlockCtx *c, const X86pInsn *insn, Shape shape) {
  const X86pOperand *d = &insn->operand[0];
  if (shape == kSs || shape == kSd) {
    x86p_a64_emit_insert_lane(c->e, shape == kSs ? 2u : 3u, held(c, d), 0u, R, 0u);
    wrote(c, d);
  } else {
    set_xmm(c, d, R);
  }
}

static void emit_arithmetic(BlockCtx *c, const X86pInsn *insn, const Arithmetic *how, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0];
  const int scalar = how->shape == kSs || how->shape == kSd;
  const unsigned b = source(c, B, insn, pc);
  const unsigned a = !how->unary || scalar ? held(c, d) : 0u;
  const unsigned rn = how->unary ? b : a, rm = how->unary ? 0u : b;
  if (c->e->vectors.x86_math) {
    op3(c, how->word, target(d), rn, rm);
    wrote(c, d);
    return;
  }
  op3(c, how->word, R, rn, rm);
  const X86pA64EmitSite nan = branch_on_nan(c, how->shape);
  const uint8_t dirty = c->e->vectors.dirty;
  store_result(c, insn, how->shape);
  cold_call(c, insn, nan, dirty);
}

/* a < b ? a : b, and a > b ? a : b. */
static int emit_min_max(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0];
  Shape shape;
  uint32_t word;
  int max = 0;
  switch ((X86pSimdOp)insn->simd) {
  case kX86pSimdMaxps:
    max = 1; /* fall through */
  case kX86pSimdMinps:
    shape = kPs;
    word = max ? kA64VFmax4s : kA64VFmin4s;
    break;
  case kX86pSimdMaxpd:
    max = 1; /* fall through */
  case kX86pSimdMinpd:
    shape = kPd;
    word = max ? kA64VFmax2d : kA64VFmin2d;
    break;
  case kX86pSimdMaxss:
    max = 1; /* fall through */
  case kX86pSimdMinss:
    shape = kSs;
    word = max ? kA64VFmaxS : kA64VFminS;
    break;
  case kX86pSimdMaxsd:
    max = 1; /* fall through */
  case kX86pSimdMinsd:
    shape = kSd;
    word = max ? kA64VFmaxD : kA64VFminD;
    break;
  default:
    return 0;
  }
  const unsigned b = source(c, B, insn, pc);
  const unsigned a = held(c, d);
  if (c->e->vectors.x86_math) {
    op3(c, word, target(d), a, b);
    wrote(c, d);
    return 1;
  }
  op3(c, shape == kPs || shape == kSs ? kA64VFcmgt4s : kA64VFcmgt2d, R, max ? a : b, max ? b : a);
  op3(c, kA64VBsl, R, a, b);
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
  const unsigned b = source(c, B, insn, pc);
  const unsigned a = held(c, &insn->operand[0]);
  switch (predicate & 3u) {
  case 0: /* EQ, NEQ */
    op3(c, equal, R, a, b);
    break;
  case 1: /* LT, NLT */
    op3(c, single ? kA64VFcmgt4s : kA64VFcmgt2d, R, b, a);
    break;
  case 2: /* LE, NLE */
    op3(c, single ? kA64VFcmge4s : kA64VFcmge2d, R, b, a);
    break;
  default: /* UNORD, ORD: both operands equal themselves */
    op3(c, equal, R, a, a);
    op3(c, equal, T, b, b);
    op3(c, kA64VAnd, R, R, T);
    break;
  }
  if (predicate == 3u || (predicate > 3u && predicate != 7u)) {
    op3(c, kA64VMvn, R, R, 0u);
  }
  store_result(c, insn, shape);
  return 1;
}

/* COMISS and its three relatives. */
static void emit_compare_flags(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const int single = insn->simd == kX86pSimdComiss || insn->simd == kX86pSimdUcomiss;
  const unsigned b = source(c, B, insn, pc);
  const unsigned a = held(c, &insn->operand[0]);
  X86pA64Cond cc;
  op3(c, single ? kA64VFcmpS : kA64VFcmpD, 0u, a, b);
  /* An x87 run writes itself back before the Jcc, which NZCV need not survive. */
  if (c->sink_flags && !c->x87_run.open && x86p_a64_condition_after_fcmp(c->sink_cond, &cc)) {
    emit_sink_compare(c);
  } else {
    emit_record_compare(c);
  }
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
  const unsigned from = source(c, B, insn, pc);
  if (from != B) {
    x86p_a64_emit_mov_q_q(c->e, B, from);
  }
  if (shape == kSs) {
    (void)held(c, &insn->operand[0]);
  }
  op3(c, kA64VMovi4sSign, U, 0u, 0u);
  op3(c, kA64VMovi4sLeastNormal, W, 0u, 0u);
  drop_denormals(c, B);
  if (root) {
    op3(c, shape == kSs ? kA64VFsqrtS : kA64VFsqrt4s, B, B, 0u);
  }
  op3(c, kA64VFmov4sOne, T, 0u, 0u);
  op3(c, shape == kSs ? kA64VFdivS : kA64VFdiv4s, R, T, B);
  if (c->e->vectors.x86_math) {
    if (!root) {
      drop_denormals(c, R);
    }
    store_result(c, insn, shape);
    return;
  }
  const X86pA64EmitSite nan = branch_on_nan(c, shape);
  const uint8_t dirty = c->e->vectors.dirty;
  if (!root) {
    drop_denormals(c, R);
  }
  store_result(c, insn, shape);
  cold_call(c, insn, nan, dirty);
}

/* ---- conversions ------------------------------------------------------------ */

/* W0 = X0 when it is an int32 and the source was no NaN, else 0x80000000. */
static void emit_to_gpr(BlockCtx *c, const X86pInsn *insn, uint32_t word, int single, uint32_t pc) {
  const unsigned b = source(c, B, insn, pc);
  op3(c, word, kA64X0, b, 0u);
  x86p_a64_emit_mov_w_imm32(c->e, kA64X1, UINT32_C(0x80000000));
  op3(c, (uint32_t)kA64VCmpXWsxtw, 31u, kA64X0, kA64X0);
  x86p_a64_emit_csel_w(c->e, kA64CondEq, kA64X0, kA64X0, kA64X1);
  op3(c, single ? kA64VFcmpS : kA64VFcmpD, 0u, b, b);
  x86p_a64_emit_csel_w(c->e, kA64CondVc, kA64X0, kA64X0, kA64X1);
  x86p_a64_emit_store32(c->e, CPU_REG, reg_off(insn->operand[0].reg), kA64X0);
}

static int emit_conversion(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0];
  uint32_t word;
  unsigned b;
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
    b = source(c, B, insn, pc);
    op3(c, insn->simd == kX86pSimdCvttps2dq ? kA64VFcvtzs4s : kA64VFcvtns4s, T, b, 0u);
    op3(c, kA64VMovi4s2Pow31, R, 0u, 0u);
    op3(c, kA64VFcmgt4s, R, R, b);
    op3(c, kA64VMovi4sSign, U, 0u, 0u);
    op3(c, kA64VBsl, R, T, U);
    set_xmm(c, d, R);
    return 1;
  case kX86pSimdCvtpd2dq:
  case kX86pSimdCvttpd2dq:
    /* A 64-bit integer that is its own low half sign-extended, of a lane that
       is no NaN, is the answer; the last narrowing clears the upper half. */
    b = source(c, B, insn, pc);
    op3(c, insn->simd == kX86pSimdCvttpd2dq ? kA64VFcvtzs2d : kA64VFcvtns2d, T, b, 0u);
    op3(c, kA64VXtn2s, R, T, 0u);
    op3(c, kA64VSxtl2d, R, R, 0u);
    op3(c, x86p_a64_vector_size(kA64VCmeq, 3u), R, R, T);
    op3(c, kA64VFcmeq2d, W, b, b);
    op3(c, kA64VAnd, R, R, W);
    op3(c, kA64VMovi4sSign, U, 0u, 0u);
    op3(c, kA64VBsl, R, T, U);
    op3(c, kA64VXtn2s, target(d), R, 0u);
    wrote(c, d);
    return 1;
  case kX86pSimdCvtsi2ss:
  case kX86pSimdCvtsi2sd: {
    const X86pOperand *s = &insn->operand[1];
    const int single = insn->simd == kX86pSimdCvtsi2ss;
    if (s->kind == kX86pOperandMem) {
      const X86pA64HostAt at = emit_host_operand(c, s, pc, 4);
      x86p_a64_emit_load32(c->e, kA64X0, at.base, at.disp);
    } else {
      x86p_a64_emit_load32(c->e, kA64X0, CPU_REG, reg_off(s->reg));
    }
    if (c->e->vectors.x86_math) {
      op3(c, single ? kA64VScvtfSW : kA64VScvtfDW, held(c, d), kA64X0, 0u);
      wrote(c, d);
      return 1;
    }
    op3(c, single ? kA64VScvtfSW : kA64VScvtfDW, R, kA64X0, 0u);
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
    op3(c, kA64VSxtl2d, T, source(c, B, insn, pc), 0u);
    op3(c, kA64VScvtf2d, target(d), T, 0u);
    wrote(c, d);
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
  b = source(c, B, insn, pc);
  if (shape == kPs || c->e->vectors.x86_math) {
    if (shape != kPs) {
      (void)held(c, d);
    }
    op3(c, word, target(d), b, 0u);
    wrote(c, d);
    return 1;
  }
  op3(c, word, R, b, 0u);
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
      const X86pA64HostAt at = emit_host_operand(c, d, pc, 8);
      unsigned from = held(c, s);
      if (half) {
        x86p_a64_emit_dup_lane(c->e, 3u, B, from, 1u);
        from = B;
      }
      x86p_a64_emit_store_v(c->e, 8u, at.base, at.disp, from);
      return 1;
    }
    if (!is_xmm(d) || !is_memory(s)) {
      return 0;
    }
    const unsigned from = source(c, B, insn, pc);
    x86p_a64_emit_insert_lane(c->e, 3u, held(c, d), half, from, 0u);
    wrote(c, d);
    return 1;
  }
  case kX86pSimdMovhlps:
  case kX86pSimdMovlhps: {
    const unsigned high = op == kX86pSimdMovlhps;
    if (!is_xmm(d) || !is_xmm(s)) {
      return 0;
    }
    const unsigned from = held(c, s);
    x86p_a64_emit_insert_lane(c->e, 3u, held(c, d), high, from, !high);
    wrote(c, d);
    return 1;
  }
  default:
    return 0;
  }
  if (is_xmm(s) && (is_memory(d) || (op == kX86pSimdMovd && is_gpr(d)))) {
    const X86pA64HostAt at = is_memory(d) ? emit_host_operand(c, d, pc, (int)bytes) : (X86pA64HostAt){HOSTPTR_REG, 0};
    const unsigned from = held(c, s);
    if (is_memory(d)) {
      x86p_a64_emit_store_v(c->e, bytes, at.base, at.disp, from);
    } else {
      x86p_a64_emit_store_v(c->e, 4u, CPU_REG, reg_off(d->reg), from);
    }
    return 1;
  }
  if (!is_xmm(d)) {
    return 0;
  }
  if (is_memory(s) || (op == kX86pSimdMovd && is_gpr(s))) {
    (void)source(c, target(d), insn, pc); /* the rest of the register is cleared */
    wrote(c, d);
    return 1;
  }
  if (!is_xmm(s) || op == kX86pSimdMovd) {
    return 0;
  }
  const unsigned from = held(c, s);
  if (op == kX86pSimdMovaps) {
    set_xmm(c, d, from);
    return 1;
  }
  if (op == kX86pSimdMovq) {
    op3(c, kA64VMovLow, target(d), from, from);
    wrote(c, d);
    return 1;
  }
  x86p_a64_emit_insert_lane(c->e, op == kX86pSimdMovss ? 2u : 3u, held(c, d), 0u, from, 0u);
  wrote(c, d);
  return 1;
}

/* The sign bits, gathered to the low end of each half and joined. */
static int emit_sign_mask(BlockCtx *c, const X86pInsn *insn) {
  const X86pOperand *d = &insn->operand[0], *s = &insn->operand[1];
  if ((insn->simd != kX86pSimdMovmskps && insn->simd != kX86pSimdMovmskpd) || !is_gpr(d) || !is_xmm(s)) {
    return 0;
  }
  const int single = insn->simd == kX86pSimdMovmskps;
  op3(c, single ? kA64VUshr4sBy31 : kA64VUshr2dBy63, T, held(c, s), 0u);
  if (single) {
    op3(c, kA64VUsra2dBy31, T, T, 0u);
  }
  x86p_a64_emit_fmov_w_s(c->e, kA64X0, T);
  op3(c, kA64VUmovWS2, kA64X1, T, 0u);
  x86p_a64_emit_alu_w_w_lsl(c->e, kA64Orr, kA64X0, kA64X0, kA64X1, single ? 2u : 1u);
  x86p_a64_emit_store32(c->e, CPU_REG, reg_off(d->reg), kA64X0);
  return 1;
}

/* D = two lanes of `low` and two of `high`, by a two-bit selector each. */
static void emit_select_lanes(BlockCtx *c, const X86pOperand *d, unsigned low, unsigned high, unsigned selector) {
  const unsigned to = target(d);
  uint32_t word = 0u;
  switch (selector) {
  case 0x44:
    word = x86p_a64_vector_size(kA64VZip1, 3u);
    break;
  case 0xEE:
    word = x86p_a64_vector_size(kA64VZip2, 3u);
    break;
  case 0x88:
    word = x86p_a64_vector_size(kA64VUzp1, 2u);
    break;
  case 0xDD:
    word = x86p_a64_vector_size(kA64VUzp2, 2u);
    break;
  case 0x4E: /* the upper half of one and the lower half of the other */
    word = (uint32_t)kA64VExt | (8u << 11);
    break;
  default:
    break;
  }
  if (!word && low == high) {
    if (selector == (selector & 3u) * 0x55u) {
      x86p_a64_emit_dup_lane(c->e, 2u, to, low, selector & 3u);
      wrote(c, d);
      return;
    }
    word = selector == 0xA0u   ? x86p_a64_vector_size(kA64VTrn1, 2u)
           : selector == 0xF5u ? x86p_a64_vector_size(kA64VTrn2, 2u)
           : selector == 0x50u ? x86p_a64_vector_size(kA64VZip1, 2u)
           : selector == 0xFAu ? x86p_a64_vector_size(kA64VZip2, 2u)
                               : 0u;
    if (selector == 0xB1u) {
      op3(c, kA64VRev644s, to, low, 0u);
      wrote(c, d);
      return;
    }
  }
  if (word) {
    op3(c, word, to, low, high);
    wrote(c, d);
    return;
  }
  x86p_a64_emit_dup_lane(c->e, 2u, R, low, selector & 3u);
  for (unsigned lane = 1; lane < 4u; lane++) {
    x86p_a64_emit_insert_lane(c->e, 2u, R, lane, lane < 2u ? low : high, (selector >> (2u * lane)) & 3u);
  }
  set_xmm(c, d, R);
}

static int emit_shuffle(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0];
  const unsigned selector = insn->operand[2].imm & 0xFFu;
  unsigned b;
  switch ((X86pSimdOp)insn->simd) {
  case kX86pSimdShufps:
    b = source(c, B, insn, pc);
    emit_select_lanes(c, d, held(c, d), b, selector);
    return 1;
  case kX86pSimdPshufd:
    b = source(c, B, insn, pc);
    emit_select_lanes(c, d, b, b, selector);
    return 1;
  case kX86pSimdShufpd:
    b = source(c, B, insn, pc);
    x86p_a64_emit_dup_lane(c->e, 3u, R, held(c, d), selector & 1u);
    x86p_a64_emit_insert_lane(c->e, 3u, R, 1u, b, (selector >> 1) & 1u);
    break;
  case kX86pSimdPshuflw:
  case kX86pSimdPshufhw: {
    const unsigned first = insn->simd == kX86pSimdPshufhw ? 4u : 0u;
    b = source(c, B, insn, pc);
    x86p_a64_emit_mov_q_q(c->e, R, b);
    for (unsigned lane = 0; lane < 4u; lane++) {
      x86p_a64_emit_insert_lane(c->e, 1u, R, first + lane, b, first + ((selector >> (2u * lane)) & 3u));
    }
    break;
  }
  default:
    return 0;
  }
  set_xmm(c, d, R);
  return 1;
}

/* ---- lanes and bits: d = op(d, s) in one or two instructions ----------------- */

typedef struct Lanes {
  uint32_t word;
  uint32_t second; /* a narrowing's upper half, taken from s */
  uint8_t swapped; /* op(s, d) */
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
    const unsigned by = source(c, B, insn, pc);
    const unsigned from = held(c, d);
    op3(c, kA64VSmull4s, R, from, by);
    op3(c, kA64VSmull24s, T, from, by);
    op3(c, kA64VAddp4s, target(d), R, T);
    wrote(c, d);
    return 1;
  }
  if (!lanes_of((X86pSimdOp)insn->simd, &how)) {
    return 0;
  }
  if ((insn->simd == kX86pSimdXorps || insn->simd == kX86pSimdPxor) && is_xmm(s) && s->reg == d->reg) {
    op3(c, kA64VMoviZero, target(d), 0u, 0u);
    wrote(c, d);
    return 1;
  }
  const unsigned b = source(c, B, insn, pc);
  const unsigned a = held(c, d);
  if (how.second) {
    op3(c, how.word, R, a, 0u);
    op3(c, how.second, R, b, 0u);
    set_xmm(c, d, R);
    return 1;
  }
  op3(c, how.word, target(d), how.swapped ? b : a, how.swapped ? a : b);
  wrote(c, d);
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
    if (count >= 16u) {
      op3(c, kA64VMoviZero, target(d), 0u, 0u);
      wrote(c, d);
    } else if (count != 0u) {
      const int left = insn->simd == kX86pSimdPslldq;
      const uint32_t from = left ? 16u - count : count;
      const unsigned a = held(c, d);
      op3(c, kA64VMoviZero, B, 0u, 0u);
      op3(c, (uint32_t)kA64VExt | (from << 11), target(d), left ? B : a, left ? a : B);
      wrote(c, d);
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
    op3(c, kA64VMoviZero, target(d), 0u, 0u);
  } else {
    x86p_a64_emit_vector_shift(c->e, op, size, target(d), held(c, d), count > width ? width : count);
  }
  wrote(c, d);
  return 1;
}

int emit_sse(BlockCtx *c, const X86pInsn *insn, uint32_t pc) {
  const X86pOperand *d = &insn->operand[0], *s = &insn->operand[1];
  const X86pSimdOp op = (X86pSimdOp)insn->simd;
  Arithmetic how;
  if (op == kX86pSimdPrefetch) {
    return 1; /* a hint: no result, no fault, nothing to emit */
  }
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
