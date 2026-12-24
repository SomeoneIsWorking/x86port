/*
 * emit_arm64.h -- writing AArch64 machine code, instruction by instruction.
 *
 * The ARM64 counterpart of emit_x64.h: this file knows nothing about the
 * guest, only how to encode host instructions. jit_arm64.c is the guest
 * meaning; this is the alphabet.
 *
 * REGISTERS ARE FIXED-WIDTH 32-BIT INSTRUCTIONS, NOT VARIABLE-LENGTH BYTES.
 * Unlike x86, there is no REX/ModRM/SIB puzzle -- every AArch64 instruction is
 * four bytes, and the traps here are different: an immediate that does not fit
 * the field width, a PC-relative branch that must be four-byte aligned and
 * within its signed range, and SP's dual identity (SP in a load/store base but
 * the zero register XZR/WZR everywhere else a register field this width can
 * name it).
 *
 * THE SAME OVERFLOW DISCIPLINE AS emit_x64.h: every emit checks capacity
 * first, a failed emit sets a sticky flag, and the caller checks once at the
 * end. A block that overflowed is discarded, not truncated and run.
 */
#ifndef X86PORT_EMIT_ARM64_H
#define X86PORT_EMIT_ARM64_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * General registers, numbered as AArch64 encodes them (0-30), plus the two
 * special encodings the ISA overloads onto number 31: SP in a load/store
 * base or an ADD/SUB immediate, XZR/WZR (hard-wired zero) everywhere else.
 * This encoder only ever uses 31 as SP (kA64Sp) for the host stack, and never
 * needs XZR as an explicit operand -- CMP/TST are emitted as their own
 * instructions rather than as ANDS/SUBS-with-XZR aliases, so the ambiguity
 * never has to be resolved by a caller.
 */
typedef enum X86pA64Reg {
  kA64X0 = 0,
  kA64X1 = 1,
  kA64X2 = 2,
  kA64X3 = 3,
  kA64X4 = 4,
  kA64X5 = 5,
  kA64X6 = 6,
  kA64X7 = 7,
  kA64X8 = 8,
  kA64X9 = 9,
  kA64X10 = 10,
  kA64X11 = 11,
  kA64X12 = 12,
  kA64X13 = 13,
  kA64X14 = 14,
  kA64X15 = 15,
  /* X16/X17, the platform's IP0/IP1, hold bases (X86pA64Bases): emitted code
     calls through no veneer, and a callee may change them. */
  kA64X16 = 16,
  kA64X17 = 17,
  kA64X18 = 18, /* platform-reserved on Darwin; avoided, listed for completeness */
  kA64X19 = 19, /* callee-saved: this backend's CPU_REG */
  kA64X20 = 20,
  kA64X21 = 21,
  kA64X22 = 22,
  kA64X23 = 23,
  kA64X24 = 24,
  kA64X25 = 25,
  kA64X26 = 26,
  kA64X27 = 27,
  kA64X28 = 28,
  kA64Fp = 29, /* X29, frame pointer */
  kA64Lr = 30, /* X30, link register */
  kA64Sp = 31, /* valid only as a load/store base or ADD/SUB(imm) operand */
  kA64RegCount
} X86pA64Reg;

/*
 * The host ALU operations this backend needs, by their AArch64 mnemonic
 * family. Unlike x86's single opcode-extension numbering, AArch64 ADD/SUB and
 * AND/ORR/EOR are genuinely different instruction encodings, so this is a
 * dispatch tag for the emitter rather than a wire-format number.
 */
typedef enum X86pA64Alu { kA64Add = 0, kA64Sub = 1, kA64And = 2, kA64Orr = 3, kA64Eor = 4, kA64AluCount } X86pA64Alu;

/*
 * AArch64 condition codes, numbered as the instruction set encodes them
 * (AArch64 ARM, C1.2.4). X86pCond's own numbering is unrelated; jit_arm64.c
 * is the one place that translates between them, the same seam
 * x86p_emit_cmovcc_r32_r32's `cc` parameter is for the x64 backend.
 */
typedef enum X86pA64Cond {
  kA64CondEq = 0x0,
  kA64CondNe = 0x1,
  kA64CondCs = 0x2, /* HS/CS: unsigned >= */
  kA64CondCc = 0x3, /* LO/CC: unsigned < */
  kA64CondMi = 0x4,
  kA64CondPl = 0x5,
  kA64CondVs = 0x6,
  kA64CondVc = 0x7,
  kA64CondHi = 0x8,
  kA64CondLs = 0x9,
  kA64CondGe = 0xA,
  kA64CondLt = 0xB,
  kA64CondGt = 0xC,
  kA64CondLe = 0xD,
  kA64CondAl = 0xE
} X86pA64Cond;

/*
 * THE REGISTER WINDOW: eight words of memory that live in host registers. While
 * `on`, an access through an emitter below to a word, halfword or byte of
 * [base + disp, base + disp + 32) reads or writes host[word] instead; one of
 * another size or shape overflows the emitter rather than reach memory that is
 * out of date. With `through`, every write goes to memory as well.
 */
typedef struct X86pA64Window {
  int on;
  int through;
  X86pA64Reg base;
  int32_t disp;
  X86pA64Reg host[8];
} X86pA64Window;

/*
 * THE VECTOR REGISTERS: eight 16-byte registers of memory that a block holds in
 * V16..V23 as it uses them. `valid` ones hold the register's value; `dirty`
 * ones hold a value memory does not, and are stored before anything else may
 * look. A call clobbers V16..V23, so x86p_a64_emit_blr stores the dirty ones
 * before it and loads the valid ones after it: `valid` and `dirty` are then as
 * they were, on a path that is only sometimes taken too. With `through`, every
 * write goes to memory at once.
 *
 * With `x86_math`, the code runs with FPCR.AH and FPCR.NEP set (FEAT_AFP): a
 * NaN result, FMIN, FMAX and what a scalar operation leaves in the upper lanes
 * are x86's. x86p_a64_emit_blr gives the callee the ordinary FPCR.
 */
typedef struct X86pA64Vectors {
  int on;
  int through;
  int x86_math;
  X86pA64Reg base;
  int32_t disp;
  uint8_t valid;
  uint8_t dirty;
} X86pA64Vectors;
#define X86P_A64_FIRST_VECTOR 16u

/*
 * BASES. X16 and X17 each hold a host address formed from one window register:
 * the next access through that register uses it as it is. One is dropped where
 * its register is written, and both where a call or a join may have changed
 * them.
 */
typedef struct X86pA64Bases {
  int8_t word[2]; /* the window word it is formed from, or -1 */
  uint8_t oldest;
} X86pA64Bases;

/* The output buffer. Same shape and discipline as X86pEmit in emit_x64.h. */
typedef struct X86pA64Emit {
  uint8_t *buf;
  size_t cap;
  size_t len;
  int overflow;
  unsigned sites_made;
  unsigned sites_bound;
  /* Store-to-load forwarding (x86p_a64_emit_load32): the word the last
     32-bit STR wrote to [fwd_base + fwd_disp] is still in fwd_src while
     nothing has been emitted since and no branch lands there. `fwd_at` is
     `len` just after that store, or SIZE_MAX when there is none. */
  size_t fwd_at;
  /* The shared code a block calls into, or NULL (jit_arm64_shared.c). */
  const struct X86pJitShared *routines;
  int32_t fwd_disp;
  X86pA64Reg fwd_base;
  X86pA64Reg fwd_src;
  X86pA64Window window;
  X86pA64Vectors vectors;
  X86pA64Bases bases;
} X86pA64Emit;

void x86p_a64_emit_init(X86pA64Emit *e, void *buf, size_t cap);
int x86p_a64_emit_ok(const X86pA64Emit *e);

/* Write all eight window registers to their memory, or read them from it. */
void x86p_a64_emit_window_store(X86pA64Emit *e);
void x86p_a64_emit_window_load(X86pA64Emit *e);
/* An instruction wrote host[word] itself: its store, when writes go through. */
void x86p_a64_emit_window_wrote(X86pA64Emit *e, unsigned word);
/* The register that holds the base formed from host[word], with `*held` 1, or
   the one to form it in now. */
X86pA64Reg x86p_a64_emit_base(X86pA64Emit *e, unsigned word, int *held);
void x86p_a64_emit_forget_bases(X86pA64Emit *e);
int x86p_a64_emit_bases_held(const X86pA64Emit *e);
/* Whether an access of `size` bytes at [base + disp] touches the window. */
int x86p_a64_emit_in_window(const X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint32_t size);

/* ---- moves --------------------------------------------------------------- */

/* mov w(dst), #imm -- exact for any 32-bit pattern via up to two MOVZ/MOVK. */
void x86p_a64_emit_mov_w_imm32(X86pA64Emit *e, X86pA64Reg dst, uint32_t imm);

/* mov x(dst), #imm -- exact for any 64-bit pattern via up to four MOVZ/MOVK.
   How the address of a helper function or a code-cache constant reaches the
   emitted code. */
void x86p_a64_emit_mov_x_imm64(X86pA64Emit *e, X86pA64Reg dst, uint64_t imm);
/* The same value in exactly four instructions (MOVZ and three MOVK) whatever
   it is, for code whose length must not depend on it: a prologue that the
   chain enters past. */
void x86p_a64_emit_mov_x_imm64_fixed(X86pA64Emit *e, X86pA64Reg dst, uint64_t imm);

/* mov x(dst), x(src) -- the full 64-bit register (ORR alias, XZR is never an
   operand here so mov-from-XZR is never how this encodes a zero). */
void x86p_a64_emit_mov_x_x(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src);

/* mov w(dst), w(src) -- the 32-bit form; also zeroes the upper 32 bits of the
   64-bit register, as every AArch64 32-bit write does. */
void x86p_a64_emit_mov_w_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src);

/* ldr w(dst), [x(base), #disp]. Straight after a 32-bit store to the same
   address it is a register move from the stored register instead, or
   nothing when that is `dst` -- see X86pA64Emit's forwarding fields. */
void x86p_a64_emit_load32(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp);
/* str w(src), [x(base), #disp] */
void x86p_a64_emit_store32(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src);
/* stp w(a), w(b), [x(base), #disp] -- two adjacent words in one store; a
   displacement STP cannot encode falls back to two STRs. */
void x86p_a64_emit_store_pair32(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg a, X86pA64Reg b);
/* ldr x(dst), [x(base), #disp] */
void x86p_a64_emit_load64(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp);
/* str x(src), [x(base), #disp] */
void x86p_a64_emit_store64(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src);

/* ldrb w(dst), [x(base), #disp] -- zero-extended. */
void x86p_a64_emit_load8_zx(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp);
/* strb w(src), [x(base), #disp] */
void x86p_a64_emit_store8_reg(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src);
/* strb w(zr-built-from-imm), [x(base), #disp] -- materialises imm in a
   scratch register first; there is no store-immediate on AArch64. */
void x86p_a64_emit_store8_imm(X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint8_t imm);

/* ldrh w(dst), [x(base), #disp] -- zero-extended. */
void x86p_a64_emit_load16_zx(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp);
/* strh w(src), [x(base), #disp] */
void x86p_a64_emit_store16_reg(X86pA64Emit *e, X86pA64Reg base, int32_t disp, X86pA64Reg src);
void x86p_a64_emit_store16_imm(X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint16_t imm);
void x86p_a64_emit_store32_imm(X86pA64Emit *e, X86pA64Reg base, int32_t disp, uint32_t imm);

/* The `size`-byte (1, 2 or 4) load, zero-extended, and store at
   [x(base), w(offset), uxtw]: a guest offset into a host mapping. */
void x86p_a64_emit_load_at(X86pA64Emit *e, int size, X86pA64Reg dst, X86pA64Reg base, X86pA64Reg offset);
void x86p_a64_emit_store_at(X86pA64Emit *e, int size, X86pA64Reg base, X86pA64Reg offset, X86pA64Reg src);

/* The same at [x(at), #disp] under x86's memory order: a load after which every later
   access happens, LDAPR where the host has it and LDAR elsewhere, and a store
   before which every earlier one did, STLR. An address whose bytes cross a
   16-byte line, or on an older host any misaligned one, raises SIGBUS. */
void x86p_a64_emit_load_ordered(X86pA64Emit *e, int size, X86pA64Reg dst, X86pA64Reg at, int32_t disp);
void x86p_a64_emit_store_ordered(X86pA64Emit *e, int size, X86pA64Reg at, int32_t disp, X86pA64Reg src);
/* Whether they take `disp`: 0 always, and -256 to 255 where the host has LDAPUR and STLUR. */
int x86p_a64_ordered_takes(int32_t disp);
/* The plain access that does what the ordered one `word` does, or 0 when it is
   not one: for an access too misaligned to be ordered. */
uint32_t x86p_a64_plain_access(uint32_t word);

/* add x(dst), x(base), #disp -- an ADDRESS inside the guest CPU struct, for a
   helper that takes a pointer to part of it. `disp` is folded through one or
   two ADD/MOVK-style immediate emits when it does not fit a single 12-bit
   (optionally shifted) field. */
void x86p_a64_emit_lea64(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, int32_t disp);

/* ---- arithmetic ------------------------------------------------------------ */

/* <alu> w(dst), w(dst), w(src) -- 32-bit, flags NOT set (plain ADD/SUB/AND/
   ORR/EOR, never the S-suffixed form). */
void x86p_a64_emit_alu_w_w(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg src);
/* mul w(dst), w(a), w(b) -- MADD with WZR: the low 32 bits of the product,
   which are the same whether the operands are read signed or unsigned. */
void x86p_a64_emit_mul_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b);
/* <op> w(dst), w(a), w(b): the three-operand form, so a result need not be
   copied into place first. */
void x86p_a64_emit_alu_w_w_w(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b);
/* add/sub w(dst), w(src), #imm when one instruction can: imm12, imm12 << 12,
   or the negation of either with the operation flipped. Returns 0 having
   emitted nothing otherwise. */
int x86p_a64_emit_add_sub_w_imm(X86pA64Emit *e, int is_sub, X86pA64Reg dst, X86pA64Reg src, uint32_t imm);
/* and/orr/eor w(dst), w(src), #imm when the immediate is a bitmask one
   instruction can hold. Returns 0 having emitted nothing otherwise. */
int x86p_a64_emit_logic_w_imm(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg src, uint32_t imm);
/* <alu> w(dst), w(dst), #imm */
void x86p_a64_emit_alu_w_imm(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, uint32_t imm);
/* <alu> x(dst), x(dst), x(src) -- 64-bit, for host pointer arithmetic only. */
void x86p_a64_emit_alu_x_x(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg src);
/* add/sub x(dst), x(dst), #imm (0..4095) -- host pointer/stack adjustment. */
void x86p_a64_emit_alu_x_imm(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, uint32_t imm);

/* rev w(dst), w(dst) */
void x86p_a64_emit_rev_w(X86pA64Emit *e, X86pA64Reg dst);
/* lsl w(dst), w(dst), #count */
void x86p_a64_emit_shl_w_imm(X86pA64Emit *e, X86pA64Reg dst, uint8_t count);
/* lsl w(dst), w(src), #count; a count of 0 is a plain move, or nothing when
   dst is src. */
void x86p_a64_emit_shl_w_w_imm(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, uint8_t count);
/* asr w(dst), w(dst), #count -- arithmetic (sign-propagating) right shift. */
void x86p_a64_emit_sar_w_imm(X86pA64Emit *e, X86pA64Reg dst, uint8_t count);
/* lsr w(dst), w(dst), #count */
void x86p_a64_emit_lsr_w_imm(X86pA64Emit *e, X86pA64Reg dst, uint8_t count);
/* add x(dst), x(base), x(offset): a guest offset into a host mapping. Every
   write of a W register clears the upper half, so an offset worked out in one is
   already 64 bits wide; the UXTW form costs a second cycle on Cortex-A7xx. */
void x86p_a64_emit_add_x_x_x(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg base, X86pA64Reg offset);
/* lsl/lsr/asr w(dst), w(src), w(count) -- LSLV/LSRV/ASRV: the count is taken
   modulo 32 by the hardware. */
typedef enum X86pA64Shift { kA64Lsl = 0, kA64Lsr = 1, kA64Asr = 2 } X86pA64Shift;
void x86p_a64_emit_shift_w_w(X86pA64Emit *e, X86pA64Shift op, X86pA64Reg dst, X86pA64Reg src, X86pA64Reg count);
/* dst = src >> count, 64-bit logical. */
void x86p_a64_emit_lsr_x_imm(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, uint8_t count);

/* cmp w(a), w(b) -- SUBS with the result discarded; sets NZCV. */
void x86p_a64_emit_cmp_w_w(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b);
void x86p_a64_emit_cmn_w_w(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b);
/* cmp w(a), #imm */
void x86p_a64_emit_cmp_w_imm(X86pA64Emit *e, X86pA64Reg a, uint32_t imm);
/* cmp x(a), x(b) -- SUBS XZR, Xa, Xb: the 64-bit compare. */
void x86p_a64_emit_cmp_x_x(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b);
/* subs x(dst), x(dst), #imm (imm <= 4095): a decrement that sets NZCV. */
void x86p_a64_emit_subs_x_imm(X86pA64Emit *e, X86pA64Reg dst, uint32_t imm);
/* tst w(a), w(b) -- ANDS with the result discarded; sets NZCV (V and C to 0). */
void x86p_a64_emit_tst_w_w(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b);

/* csel w(dst), w(a), w(b), cc -- dst = cc ? a : b. The AArch64 analogue of
   x86p_emit_cmovcc_r32_r32: select without a branch, using NZCV a preceding
   CMP/TST already set. */
void x86p_a64_emit_csel_w(X86pA64Emit *e, X86pA64Cond cc, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b);

/* cset w(dst), cc -- materialise a condition as 0 or 1. */
void x86p_a64_emit_cset_w(X86pA64Emit *e, X86pA64Cond cc, X86pA64Reg dst);

/* <alu> w(dst), w(dst), w([base, #disp]) -- load then ALU; there is no
   memory operand on AArch64 data-processing instructions. */
void x86p_a64_emit_alu_w_mem(X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg base, int32_t disp);

/* ---- floating point (for the x87 helper-call marshaling only) ------------ */

/* ldr q(dst 0..7), [x(base), #disp] -- the 128-bit `long double` slot AAPCS64
   passes in a V register. Only V0 and V1 are ever used by this backend. */
void x86p_a64_emit_load_q(X86pA64Emit *e, unsigned vreg, X86pA64Reg base, int32_t disp);
void x86p_a64_emit_store_q(X86pA64Emit *e, X86pA64Reg base, int32_t disp, unsigned vreg);
/* mov v(dst).16b, v(src).16b -- move a 128-bit value between V registers. */
void x86p_a64_emit_mov_q_q(X86pA64Emit *e, unsigned vdst, unsigned vsrc);

/* ---- scalar double arithmetic (the x87 inline paths) ------------------------ */

/* The four binary64 operations, d(dst) = d(a) <op> d(b), in the host's
   current FPCR rounding mode (round-to-nearest-even; nothing here changes it). */
typedef enum X86pA64FpOp { kA64FAdd = 0, kA64FSub = 1, kA64FMul = 2, kA64FDiv = 3 } X86pA64FpOp;
void x86p_a64_emit_fop_d(X86pA64Emit *e, X86pA64FpOp op, unsigned dst, unsigned a, unsigned b);
/* fneg d(dst), d(src) -- flips the sign bit only. */
void x86p_a64_emit_fneg_d(X86pA64Emit *e, unsigned dst, unsigned src);
/* fabs d(dst), d(src) -- clears the sign bit only. */
void x86p_a64_emit_fabs_d(X86pA64Emit *e, unsigned dst, unsigned src);
/* fsqrt d(dst), d(src) -- rounded per FPCR. */
void x86p_a64_emit_fsqrt_d(X86pA64Emit *e, unsigned dst, unsigned src);
/* fcmp d(a), d(b) -- NZCV from an ordered compare: EQ equal, MI less than. */
void x86p_a64_emit_fcmp_d(X86pA64Emit *e, unsigned a, unsigned b);
/* fmov d(dst), x(src) / fmov x(dst), d(src) -- the 64 bits, unconverted. */
void x86p_a64_emit_fmov_d_x(X86pA64Emit *e, unsigned dst, X86pA64Reg src);
void x86p_a64_emit_fmov_x_d(X86pA64Emit *e, X86pA64Reg dst, unsigned src);
/* fmov d(dst), d(src) -- a register copy. */
void x86p_a64_emit_fmov_d_d(X86pA64Emit *e, unsigned dst, unsigned src);
/* fmov d(dst), xzr -- +0.0. */
void x86p_a64_emit_fmov_d_zero(X86pA64Emit *e, unsigned dst);
/* fmov s(dst), w(src) / fmov w(dst), s(src) -- the 32 bits, unconverted. */
void x86p_a64_emit_fmov_s_w(X86pA64Emit *e, unsigned dst, X86pA64Reg src);
void x86p_a64_emit_fmov_w_s(X86pA64Emit *e, X86pA64Reg dst, unsigned src);
/* fcvt d(dst), s(src) (exact) and fcvt s(dst), d(src) (rounds per FPCR). */
void x86p_a64_emit_fcvt_d_s(X86pA64Emit *e, unsigned dst, unsigned src);
void x86p_a64_emit_fcvt_s_d(X86pA64Emit *e, unsigned dst, unsigned src);
/* scvtf d(dst), w(src) -- the signed 32-bit integer, exactly. */
void x86p_a64_emit_scvtf_d_w(X86pA64Emit *e, unsigned dst, X86pA64Reg src);
/* ucvtf d(dst), x(src) -- the unsigned 64-bit integer, rounded per FPCR. */
void x86p_a64_emit_ucvtf_d_x(X86pA64Emit *e, unsigned dst, X86pA64Reg src);

/* ---- bit fields ---------------------------------------------------------------- */

/* bfi w(dst), w(src), #lsb, #width: src's low `width` bits replace dst's
   bits lsb..lsb+width-1; the rest of dst is kept. */
void x86p_a64_emit_bfi_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned lsb, unsigned width);
/* ubfx w(dst), w(src), #lsb, #width / the 64-bit form: the field, zero-extended. */
void x86p_a64_emit_ubfx_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned lsb, unsigned width);
/* sbfx w(dst), w(src), #lsb, #width: the field, sign-extended. */
void x86p_a64_emit_sbfx_w(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned lsb, unsigned width);
void x86p_a64_emit_ubfx_x(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned lsb, unsigned width);
/* lsl x(dst), x(src), #count (count 1..63). */
void x86p_a64_emit_lsl_x_imm(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned count);
/* lsl w(dst), w(src), #count (count 1..31), source and destination apart. */
void x86p_a64_emit_lsl_w_w_imm(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg src, unsigned count);
/* <add|orr> x(dst), x(a), x(b), lsl #shift and the 32-bit forms. Only kA64Add
   and kA64Orr are accepted; anything else overflows the emitter. */
void x86p_a64_emit_alu_x_x_lsl(
    X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b, unsigned shift);
void x86p_a64_emit_alu_w_w_lsl(
    X86pA64Emit *e, X86pA64Alu op, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b, unsigned shift);
/* eor w(dst), w(a), w(b), lsr #shift (shift 0..31). */
void x86p_a64_emit_eor_w_w_lsr(X86pA64Emit *e, X86pA64Reg dst, X86pA64Reg a, X86pA64Reg b, unsigned shift);
/* tst w(a), #1 -- ANDS WZR, Wa, #1: Z is set when bit 0 is clear. */
void x86p_a64_emit_tst_w_bit0(X86pA64Emit *e, X86pA64Reg a);
/* orr x(dst), x(dst), #(1 << bit) -- one set bit, bit 0..63. */
void x86p_a64_emit_orr_x_bit(X86pA64Emit *e, X86pA64Reg dst, unsigned bit);

/* ---- loads and stores of the 128-bit x87 slot ------------------------------------ */

/* ldr q(t), [x(base)] / str q(t), [x(base)] with no displacement, for a slot
   whose address was computed into a register. */
void x86p_a64_emit_load_q_at(X86pA64Emit *e, unsigned vreg, X86pA64Reg base);
void x86p_a64_emit_store_q_at(X86pA64Emit *e, X86pA64Reg base, unsigned vreg);

/* ---- forward branches ------------------------------------------------------ */

typedef struct X86pA64EmitSite {
  size_t at;  /* offset of the instruction whose immediate is unresolved */
  size_t end; /* == at + 4; kept for the same shape as X86pEmitSite */
} X86pA64EmitSite;

/* The current offset as a branch target that a LATER instruction will bind
   to (x86p_a64_emit_bind_to). Every position a branch lands on must come
   from here or from x86p_a64_emit_bind, because both end store-to-load
   forwarding there: a path arriving by branch has not run the store. */
/* The same for a path that comes back having kept what the emitter tracks. */
size_t x86p_a64_emit_resume(X86pA64Emit *e);
size_t x86p_a64_emit_label(X86pA64Emit *e);

/* b.cc <unbound> */
X86pA64EmitSite x86p_a64_emit_bcc(X86pA64Emit *e, X86pA64Cond cc);
/* b <unbound> */
X86pA64EmitSite x86p_a64_emit_b(X86pA64Emit *e);
/* cbz/cbnz w(reg) and x(reg) <unbound>: to the site when the register is (not)
   zero. */
X86pA64EmitSite x86p_a64_emit_cbz_w(X86pA64Emit *e, X86pA64Reg reg);
X86pA64EmitSite x86p_a64_emit_cbnz_w(X86pA64Emit *e, X86pA64Reg reg);
X86pA64EmitSite x86p_a64_emit_cbz_x(X86pA64Emit *e, X86pA64Reg reg);
X86pA64EmitSite x86p_a64_emit_cbnz_x(X86pA64Emit *e, X86pA64Reg reg);
/* tbz/tbnz x(reg), #bit <unbound> (bit 0..63): to the site when the bit is
   clear (tbz) or set (tbnz). Reach is +-32KB. */
X86pA64EmitSite x86p_a64_emit_tbz(X86pA64Emit *e, X86pA64Reg reg, unsigned bit);
X86pA64EmitSite x86p_a64_emit_tbnz(X86pA64Emit *e, X86pA64Reg reg, unsigned bit);
/* bl <unbound> -- a direct call to code in the same buffer: a routine the
   block emits once and its instructions share. LR is overwritten. */
X86pA64EmitSite x86p_a64_emit_bl(X86pA64Emit *e);
void x86p_a64_emit_bind(X86pA64Emit *e, X86pA64EmitSite site);
/* Bind `site` to the code at offset `target` (<= the current length), which
   may lie before it: a backward branch. */
void x86p_a64_emit_bind_to(X86pA64Emit *e, X86pA64EmitSite site, size_t target);
/* A B or BL to `target`, code outside the buffer: the two keep their distance
   wherever they run. */
void x86p_a64_emit_bind_far(X86pA64Emit *e, X86pA64EmitSite site, const uint8_t *target);
/* dst = this instruction's address + disp, within a megabyte. */
void x86p_a64_emit_adr(X86pA64Emit *e, X86pA64Reg dst, int32_t disp);
int x86p_a64_emit_sites_bound(const X86pA64Emit *e);

/* ---- structure -------------------------------------------------------------- */

/* stp x(a), x(b), [sp, #-16]! -- push a pair, pre-indexed; keeps SP 16-byte
   aligned, which AArch64 requires at every load/store through SP. */
void x86p_a64_emit_push_pair(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b);
/* ldp x(a), x(b), [sp], #16 -- pop a pair, post-indexed. */
void x86p_a64_emit_pop_pair(X86pA64Emit *e, X86pA64Reg a, X86pA64Reg b);
/* The same two for a pair of D registers. */
void x86p_a64_emit_push_pair_d(X86pA64Emit *e, unsigned a, unsigned b);
void x86p_a64_emit_pop_pair_d(X86pA64Emit *e, unsigned a, unsigned b);
/* sub sp, sp, #imm (16-byte aligned) */
void x86p_a64_emit_sub_sp_imm(X86pA64Emit *e, uint32_t imm);
/* add sp, sp, #imm */
void x86p_a64_emit_add_sp_imm(X86pA64Emit *e, uint32_t imm);

/* ret (via LR) */
void x86p_a64_emit_ret(X86pA64Emit *e);

/* blr x(target) -- indirect call-with-link. Every helper call in this
   backend goes through a register, exactly as x86p_emit_call_r64 documents:
   the target is not guaranteed to be within a direct branch's reach. */
void x86p_a64_emit_blr(X86pA64Emit *e, X86pA64Reg target);

/* br x(target) -- indirect jump, LR untouched: a chained block transfer
   enters its successor in the frame the dispatcher's call opened. */
void x86p_a64_emit_br(X86pA64Emit *e, X86pA64Reg target);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* X86PORT_EMIT_ARM64_H */
