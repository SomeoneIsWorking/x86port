/*
 * emit_arm64_vector.h -- the Advanced SIMD and scalar floating-point
 * instructions the inline SSE forms use (jit_arm64_sse.c).
 *
 * They all share one operand layout -- Rd in bits 4:0, Rn in 9:5, Rm in 20:16
 * -- so an instruction is a base word plus registers, and one emitter serves
 * them. The words are an assembler's (llvm-mc), as tests/test_emit_arm64.c
 * checks. A two-operand form takes 0 for Rm.
 */
#ifndef X86PORT_EMIT_ARM64_VECTOR_H
#define X86PORT_EMIT_ARM64_VECTOR_H

#include "emit_arm64.h"

typedef enum X86pA64Vector {
  /* Rd.4S or Rd.2D; the scalar forms name S or D. */
  kA64VFadd4s = 0x4E20D400,
  kA64VFsub4s = 0x4EA0D400,
  kA64VFmul4s = 0x6E20DC00,
  kA64VFdiv4s = 0x6E20FC00,
  kA64VFsqrt4s = 0x6EA1F800,
  kA64VFcmeq4s = 0x4E20E400,
  kA64VFcmge4s = 0x6E20E400,
  kA64VFcmgt4s = 0x6EA0E400,
  kA64VFacgt4s = 0x6EA0EC00,
  kA64VFadd2d = 0x4E60D400,
  kA64VFsub2d = 0x4EE0D400,
  kA64VFmul2d = 0x6E60DC00,
  kA64VFdiv2d = 0x6E60FC00,
  kA64VFsqrt2d = 0x6EE1F800,
  kA64VFcmeq2d = 0x4E60E400,
  kA64VFcmge2d = 0x6E60E400,
  kA64VFcmgt2d = 0x6EE0E400,
  kA64VFaddS = 0x1E202800,
  kA64VFsubS = 0x1E203800,
  kA64VFmulS = 0x1E200800,
  kA64VFdivS = 0x1E201800,
  kA64VFsqrtS = 0x1E21C000,
  kA64VFcmpS = 0x1E202000,
  kA64VFaddD = 0x1E602800,
  kA64VFsubD = 0x1E603800,
  kA64VFmulD = 0x1E600800,
  kA64VFdivD = 0x1E601800,
  kA64VFsqrtD = 0x1E61C000,
  kA64VFcmpD = 0x1E602000,
  kA64VFmax4s = 0x4E20F400,
  kA64VFmin4s = 0x4EA0F400,
  kA64VFmax2d = 0x4E60F400,
  kA64VFmin2d = 0x4EE0F400,
  kA64VFmaxS = 0x1E204800,
  kA64VFminS = 0x1E205800,
  kA64VFmaxD = 0x1E604800,
  kA64VFminD = 0x1E605800,
  /* Conversions. X/W destinations and sources are general registers. */
  kA64VScvtfSW = 0x1E220000,
  kA64VScvtfDW = 0x1E620000,
  kA64VScvtf4s = 0x4E21D800,
  kA64VScvtf2d = 0x4E61D800,
  kA64VSxtl2d = 0x0F20A400,
  kA64VFcvtl2d = 0x0E617800,
  kA64VFcvtn2s = 0x0E616800,
  kA64VFcvtDS = 0x1E22C000,
  kA64VFcvtSD = 0x1E624000,
  kA64VFcvtzsXS = (int)0x9E380000,
  kA64VFcvtzsXD = (int)0x9E780000,
  kA64VFcvtnsXS = (int)0x9E200000,
  kA64VFcvtnsXD = (int)0x9E600000,
  kA64VFcvtzs4s = 0x4EA1B800,
  kA64VFcvtns4s = 0x4E21A800,
  kA64VFcvtzs2d = 0x4EE1B800,
  kA64VFcvtns2d = 0x4E61A800,
  kA64VXtn2s = 0x0EA12800,
  kA64VCmpXWsxtw = (int)0xEB20C01F, /* cmp Xn, Wm, sxtw */
  /* Bits. */
  kA64VAnd = 0x4E201C00,
  kA64VBic = 0x4E601C00, /* Rn & ~Rm */
  kA64VOrr = 0x4EA01C00,
  kA64VEor = 0x6E201C00,
  kA64VBsl = 0x6E601C00, /* Rd = Rd ? Rn : Rm, by bit */
  kA64VMvn = 0x6E205800,
  /* Constants. */
  kA64VMoviZero = 0x4F00E400,
  kA64VMovi4s2Pow31 = 0x4F0265E0,      /* 0x4F000000: 2^31 as a single */
  kA64VMovi4sSign = 0x4F046400,        /* 0x80000000 */
  kA64VMovi4sLeastNormal = 0x4F044400, /* 0x00800000 */
  kA64VFmov4sOne = 0x4F03F600,
  /* Lanes. */
  kA64VUminvS4s = 0x6EB1A800,
  kA64VUmovWS2 = 0x0E143C00, /* Wd = Vn.S[2] */
  kA64VExt = 0x6E000000,     /* bytes of Rm:Rn from byte (bits 14:11) */
  kA64VZip1 = 0x4E003800,    /* element size in bits 23:22 */
  kA64VZip2 = 0x4E007800,
  kA64VUzp1 = 0x4E001800,
  kA64VUzp2 = 0x4E005800,
  kA64VTrn1 = 0x4E002800,
  kA64VTrn2 = 0x4E006800,
  kA64VRev644s = 0x4EA00800,
  kA64VMovLow = 0x0EA01C00, /* Rn = Rm: its low half, the upper cleared */
  kA64VUshr4sBy31 = 0x6F210400,
  kA64VUsra2dBy31 = 0x6F611400,
  kA64VUshr2dBy63 = 0x6F410400,
  /* Integers; the element size in bits 23:22 where the form has several. */
  kA64VAdd = 0x4E208400,
  kA64VSub = 0x6E208400,
  kA64VCmeq = 0x6E208C00,
  kA64VCmgt = 0x4E203400,
  kA64VMul8h = 0x4E609C00,
  kA64VSqadd = 0x4E200C00,
  kA64VUqadd = 0x6E200C00,
  kA64VSqsub = 0x4E202C00,
  kA64VUqsub = 0x6E202C00,
  kA64VSmax8h = 0x4E606400,
  kA64VSmin8h = 0x4E606C00,
  kA64VUmax16b = 0x6E206400,
  kA64VUmin16b = 0x6E206C00,
  kA64VUrhadd = 0x6E201400,
  kA64VSqxtn4h = 0x0E614800,
  kA64VSqxtn8h = 0x4E614800, /* the "2" form: the upper half */
  kA64VSqxtn8b = 0x0E214800,
  kA64VSqxtn16b = 0x4E214800,
  kA64VSqxtun8b = 0x2E212800,
  kA64VSqxtun16b = 0x6E212800,
  kA64VSmull4s = 0x0E60C000,
  kA64VSmull24s = 0x4E60C000,
  kA64VAddp4s = 0x4EA0BC00
} X86pA64Vector;

/* `size` for the forms with an element size: log2 of its bytes. */
static inline uint32_t x86p_a64_vector_size(X86pA64Vector op, unsigned size) {
  return (uint32_t)op | ((size & 3u) << 22);
}

void x86p_a64_emit_vector(X86pA64Emit *e, uint32_t word, unsigned rd, unsigned rn, unsigned rm);

/* mov Vd.T[to], Vn.T[from], and dup Vd.T, Vn.T[from]; T holds 2^size bytes. */
void x86p_a64_emit_insert_lane(X86pA64Emit *e, unsigned size, unsigned vd, unsigned to, unsigned vn, unsigned from);
void x86p_a64_emit_dup_lane(X86pA64Emit *e, unsigned size, unsigned vd, unsigned vn, unsigned from);

/* The shifts by an immediate, over elements of 2^size bytes (1 to 3). Left
   takes 0 to width-1, the right shifts 1 to width. */
typedef enum X86pA64VectorShift { kA64VShl, kA64VUshr, kA64VSshr } X86pA64VectorShift;
void x86p_a64_emit_vector_shift(
    X86pA64Emit *e, X86pA64VectorShift op, unsigned size, unsigned vd, unsigned vn, unsigned count);

/* ldr/str of 4, 8 or 16 bytes; a load clears the rest of the register. */
void x86p_a64_emit_load_v(X86pA64Emit *e, unsigned bytes, unsigned vreg, X86pA64Reg base, int32_t disp);
void x86p_a64_emit_store_v(X86pA64Emit *e, unsigned bytes, X86pA64Reg base, int32_t disp, unsigned vreg);

/* The vector registers (X86pA64Vectors). `read` loads register `index` unless
   it is held, and returns the V register; the code that changes one names
   x86p_a64_vector_register(index) as its destination and then calls `wrote`. A read that
   loads must not be on a path that is only sometimes taken. */
static inline unsigned x86p_a64_vector_register(unsigned index) {
  return X86P_A64_FIRST_VECTOR + (index & 7u);
}
unsigned x86p_a64_emit_vector_read(X86pA64Emit *e, unsigned index);
void x86p_a64_emit_vector_wrote(X86pA64Emit *e, unsigned index);
/* Memory holds them all; they stay held. */
void x86p_a64_emit_vectors_flush(X86pA64Emit *e);
/* The halves of what x86p_a64_emit_blr does around a call. */
void x86p_a64_emit_vectors_before_call(X86pA64Emit *e);
void x86p_a64_emit_vectors_after_call(X86pA64Emit *e);
/* FPCR for `x86_math`, or the ordinary one. The first clobbers X9. */
void x86p_a64_emit_x86_math_on(X86pA64Emit *e);
void x86p_a64_emit_x86_math_off(X86pA64Emit *e);

#endif /* X86PORT_EMIT_ARM64_VECTOR_H */
