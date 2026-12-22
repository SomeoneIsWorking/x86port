/*
 * emit_x64.h -- writing x86-64 machine code, byte by byte.
 *
 * The bottom half of the first JIT backend. This file knows nothing about the
 * guest: it encodes host instructions and that is all. Guest meaning lives in
 * jit_x64.c, so the encoder can be tested against a disassembler without a
 * guest program existing.
 *
 * WHY AN ENCODER AT ALL, WHEN THE GUEST IS ALSO x86. Because x86-32 guest code
 * cannot simply be run on an x86-64 host: the guest's registers live in an
 * X86pCpu struct rather than in host registers, its memory is an offset into a
 * host mapping rather than a flat address space, and its flags are the lazy
 * (kind, a, b, r) form this framework's interpreter defines rather than host
 * EFLAGS. Every guest instruction therefore becomes several host ones. The
 * family similarity buys correctness of ARITHMETIC -- a host ADD computes what
 * a guest ADD computes -- and nothing else.
 *
 * OVERFLOW IS RECORDED, NEVER TRUNCATED. An encoder that quietly stops writing
 * when the buffer fills produces a block that ends mid-instruction, and the CPU
 * will happily execute whatever follows. That is unbounded, silent, and lands
 * far from the cause. So every emit checks capacity first, and a failed emit
 * sets a sticky flag that the caller must ask about before publishing anything.
 * The caller checks ONCE, at the end, rather than after each byte -- checking
 * per-emit is what makes people stop checking.
 *
 * THE THREE ENCODING TRAPS, all of which produce valid-looking wrong code:
 *
 *   - RSP and R12 have rm == 100, which the ModRM byte spells "a SIB follows".
 *     `[rsp+8]` written without a SIB decodes as something else entirely.
 *   - RBP and R13 have rm == 101, which at mod == 00 spells "RIP-relative".
 *     `[rbp]` with no displacement is not encodable; it needs an explicit
 *     zero disp8.
 *   - REX.B extends the base register, REX.R the reg field. Swapping them is
 *     an off-by-eight in which register is touched: still executes, still
 *     plausible, corrupts a different register than intended.
 *
 * None of these are caught by reading the bytes back and agreeing with
 * yourself, which is why the test decodes this module's output with Zydis --
 * the same decoder the guest side uses -- and compares against the intent.
 */
#ifndef X86PORT_EMIT_X64_H
#define X86PORT_EMIT_X64_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Host registers, numbered as the encoding numbers them. The low three bits go
 * in ModRM; the fourth bit goes in REX. Do not reorder.
 */
typedef enum X86pHostReg {
  kX64Rax = 0,
  kX64Rcx = 1,
  kX64Rdx = 2,
  kX64Rbx = 3,
  kX64Rsp = 4,
  kX64Rbp = 5,
  kX64Rsi = 6,
  kX64Rdi = 7,
  kX64R8 = 8,
  kX64R9 = 9,
  kX64R10 = 10,
  kX64R11 = 11,
  kX64R12 = 12,
  kX64R13 = 13,
  kX64R14 = 14,
  kX64R15 = 15,
  kX64RegCount /* MUST stay last */
} X86pHostReg;

/*
 * The host ALU operations, by their /r opcode-extension number, which is also
 * the order the one-byte opcodes run in. The number IS the encoding, so this
 * cannot drift from the manual.
 */
typedef enum X86pHostAlu {
  kX64Add = 0,
  kX64Or = 1,
  kX64Adc = 2,
  kX64Sbb = 3,
  kX64And = 4,
  kX64Sub = 5,
  kX64Xor = 6,
  kX64Cmp = 7,
  kX64AluCount /* MUST stay last */
} X86pHostAlu;

/*
 * The output buffer.
 *
 * `overflow` is sticky: once set it stays set, so a caller that emits fifty
 * instructions and checks once at the end cannot miss a failure in the middle.
 */
typedef struct X86pEmit {
  uint8_t *buf;
  size_t cap;
  size_t len;
  int overflow;
  unsigned sites_made;  /* forward jumps created */
  unsigned sites_bound; /* ... and given a destination */
  unsigned calls;       /* calls emitted, to a helper or a block routine */
} X86pEmit;

void x86p_emit_init(X86pEmit *e, void *buf, size_t cap);

/* Did every emit fit? Ask this before publishing code. A block that overflowed
   must be DISCARDED, not truncated and run. */
int x86p_emit_ok(const X86pEmit *e);

/*
 * A memory operand: [base + index << scale + disp]. An operand with neither a
 * base nor an index is the absolute [disp32]. The index may not be RSP, which
 * no encoding names as one: an emitter given it refuses the block (as an
 * overflow) rather than misencoding. Every `_m` form below takes one, and its
 * plain form is the `_m` form of x86p_host_mem(base, disp), byte for byte.
 */
typedef struct X86pHostMem {
  X86pHostReg base;
  X86pHostReg index;
  uint8_t based;
  uint8_t indexed;
  uint8_t scale; /* the index's shift, 0 to 3 */
  int32_t disp;
} X86pHostMem;

static inline X86pHostMem x86p_host_mem(X86pHostReg base, int32_t disp) {
  X86pHostMem m = {base, kX64Rax, 1u, 0u, 0u, disp};
  return m;
}

static inline X86pHostMem x86p_host_mem_index(X86pHostReg base, X86pHostReg index, int32_t disp) {
  X86pHostMem m = {base, index, 1u, 1u, 0u, disp};
  return m;
}

/* `m`, `d` bytes further on. */
static inline X86pHostMem x86p_host_mem_offset(X86pHostMem m, int32_t d) {
  m.disp += d;
  return m;
}

/* ---- moves ------------------------------------------------------------- */

/* mov r32, imm32 */
void x86p_emit_mov_r32_imm32(X86pEmit *e, X86pHostReg dst, uint32_t imm);

/* mov r64, r64 */
void x86p_emit_mov_r64_r64(X86pEmit *e, X86pHostReg dst, X86pHostReg src);

/* mov r32, r32 */
void x86p_emit_mov_r32_r32(X86pEmit *e, X86pHostReg dst, X86pHostReg src);

/* mov r32, [base + disp] */
void x86p_emit_load32(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp);
void x86p_emit_load32_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m);

/* mov r64, [base + disp] -- eight bytes of host state at once. */
void x86p_emit_load64(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp);

/* imul r64, r64 -- the low 64 bits of the product. */
void x86p_emit_imul_r64_r64(X86pEmit *e, X86pHostReg dst, X86pHostReg src);

/* mov [base + disp], r32 */
void x86p_emit_store32(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src);
void x86p_emit_store32_m(X86pEmit *e, X86pHostMem m, X86pHostReg src);

/* mov [base + disp], r64 */
void x86p_emit_store64(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src);
void x86p_emit_store64_m(X86pEmit *e, X86pHostMem m, X86pHostReg src);

/* mov r64, imm64 -- how the address of a helper function reaches the code. */
void x86p_emit_mov_r64_imm64(X86pEmit *e, X86pHostReg dst, uint64_t imm);

/* lea r64, [base + disp] -- an ADDRESS inside the guest CPU struct, for a
   helper that takes a pointer to part of it. */
void x86p_emit_lea64(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp);
void x86p_emit_lea64_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m);

/* lea r32, m -- a guest address: the sum wraps at 4 GB, as the guest's does,
   whatever the registers' upper halves hold. */
void x86p_emit_lea32_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m);

/* lea r64, [base + index] -- a guest access's host address, from the
   mapping's base and the zero-extended 32-bit offset into it. `index` may
   not be RSP, which the encoding cannot name as an index. */
void x86p_emit_lea64_index(X86pEmit *e, X86pHostReg dst, X86pHostReg base, X86pHostReg index);

/*
 * lea r64, [rip + disp32] -- the address of something else in THIS buffer.
 *
 * `target_off` is an offset from the start of the buffer, and the
 * displacement is computed from the end of the emitted instruction, which is
 * what RIP means at that point. Taking an offset rather than a displacement
 * puts that -1-instruction-length subtraction in one place instead of at every
 * call site.
 *
 * RIP-relative rather than an absolute immediate BECAUSE OF W^X: on a host
 * that maps the code arena twice, the address the translator writes to and the
 * address the block runs at are different, and only the caller knows both. A
 * baked absolute pointer would be the write address, correct on Linux and
 * wrong on Android. A RIP-relative reference resolves against wherever the
 * block actually runs, so it is right in both.
 */
void x86p_emit_lea_rip(X86pEmit *e, X86pHostReg dst, size_t target_off);

/*
 * Raw bytes, for DATA placed in the instruction stream. The caller is
 * responsible for jumping over them: bytes emitted here are not instructions
 * and executing them is undefined.
 */
void x86p_emit_data(X86pEmit *e, const void *p, size_t n);

/* Pad with single-byte NOPs until the buffer length is a multiple of `align`.
   Data emitted after it is then correctly aligned for its type. */
void x86p_emit_align(X86pEmit *e, size_t align);

/* Where the next byte will land, as an offset from the start of the buffer. */
size_t x86p_emit_here(const X86pEmit *e);

/* mov dword [base + disp], imm32 */
void x86p_emit_store32_imm(X86pEmit *e, X86pHostReg base, int32_t disp, uint32_t imm);
void x86p_emit_store32_imm_m(X86pEmit *e, X86pHostMem m, uint32_t imm);

/* mov byte [base + disp], imm8 -- for the one-byte fields of X86pFlags. */
void x86p_emit_store8_imm(X86pEmit *e, X86pHostReg base, int32_t disp, uint8_t imm);
void x86p_emit_store8_imm_m(X86pEmit *e, X86pHostMem m, uint8_t imm);

/* ---- arithmetic -------------------------------------------------------- */

/* <alu> r32, r32 */
void x86p_emit_alu_r32_r32(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, X86pHostReg src);

/* <alu> r32, imm32 -- as 83 /digit ib when the value is a sign-extended
   byte, which computes the same result and flags in half the bytes. */
void x86p_emit_alu_r32_imm32(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, uint32_t imm);

/* <alu> r64, r64 -- 64-bit, for host pointer arithmetic. Guest values are
   never 64-bit; this is only ever used on addresses. */
void x86p_emit_alu_r64_r64(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, X86pHostReg src);

/* The C1 / D3 group's ModRM.reg digit for each shift, so the enum IS the
   encoding. */
typedef enum X86pHostShift { kX64Rol = 0, kX64Ror = 1, kX64Shl = 4, kX64Shr = 5, kX64Sar = 7 } X86pHostShift;

/* <shift> r32, imm8 -- guest shifts, index scales, the halves of a MOVSX
   synthesised from shifts, and the sign fill of CDQ/CWDE. */
void x86p_emit_shift_r32_imm8(X86pEmit *e, X86pHostShift op, X86pHostReg dst, uint8_t count);

/* <shift> r64, imm8 -- a 64-bit value's high byte brought down. */
void x86p_emit_shift_r64_imm8(X86pEmit *e, X86pHostShift op, X86pHostReg dst, uint8_t count);

/* <shift> r32, cl -- the count is whatever CL holds, masked to five bits by
   the host exactly as the guest masks it. */
void x86p_emit_shift_r32_cl(X86pEmit *e, X86pHostShift op, X86pHostReg dst);

/* The host XMM registers the backend uses, numbered as the encoding numbers
   them. XMM0 and XMM1 are scratch; XMM2 to XMM9 hold guest XMM registers
   (jit_x64_gpr.h). All are caller-saved under System V; Win64 preserves XMM6
   and up, so the cache uses only XMM2 to XMM5 there. */
typedef enum X86pHostXmm {
  kX64Xmm0 = 0,
  kX64Xmm1 = 1,
  kX64Xmm2 = 2,
  kX64Xmm3 = 3,
  kX64Xmm4 = 4,
  kX64Xmm5 = 5,
  kX64Xmm6 = 6,
  kX64Xmm7 = 7,
  kX64Xmm8 = 8,
  kX64Xmm9 = 9
} X86pHostXmm;

/* The packed single-precision register forms, as their 0F-map opcode: the
   arithmetic, the bitwise operations, the two half moves and the register copy. */
typedef enum X86pHostPacked {
  kX64Movhlps = 0x12,
  kX64Movaps = 0x28, /* the whole register copied */
  kX64Movlhps = 0x16,
  kX64Andps = 0x54,
  kX64Andnps = 0x55,
  kX64Orps = 0x56,
  kX64Xorps = 0x57,
  kX64Addps = 0x58,
  kX64Mulps = 0x59,
  kX64Subps = 0x5C,
  kX64Divps = 0x5E
} X86pHostPacked;

/* The half loads, which replace one half of the register from memory and keep
   the other: the memory forms of MOVHLPS and MOVLHPS's opcodes. */
typedef enum X86pHostHalfLoad { kX64Movlps = 0x12, kX64Movhps = 0x16 } X86pHostHalfLoad;

/* movups xmm, [base+disp] and movups [base+disp], xmm -- unaligned, so a
   guest vector at any address can be moved. */
void x86p_emit_movups_load(X86pEmit *e, X86pHostXmm dst, X86pHostReg base, int32_t disp);
void x86p_emit_movups_store(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostXmm src);
void x86p_emit_movups_load_m(X86pEmit *e, X86pHostXmm dst, X86pHostMem m);
void x86p_emit_movups_store_m(X86pEmit *e, X86pHostMem m, X86pHostXmm src);

/* <op>ps xmm, xmm -- dst = dst op src, lane by lane. */
void x86p_emit_packed_ps(X86pEmit *e, X86pHostPacked op, X86pHostXmm dst, X86pHostXmm src);

/* movlps / movhps xmm, [base+disp]: eight bytes into one half. */
void x86p_emit_half_load(X86pEmit *e, X86pHostHalfLoad op, X86pHostXmm dst, X86pHostReg base, int32_t disp);
void x86p_emit_half_load_m(X86pEmit *e, X86pHostHalfLoad op, X86pHostXmm dst, X86pHostMem m);

/* movss xmm, [base+disp] (lane 0 loaded, the rest zeroed) and movss xmm, xmm
   (lane 0 copied, the rest kept). */
void x86p_emit_movss_load(X86pEmit *e, X86pHostXmm dst, X86pHostReg base, int32_t disp);
void x86p_emit_movss_load_m(X86pEmit *e, X86pHostXmm dst, X86pHostMem m);
void x86p_emit_movss_rr(X86pEmit *e, X86pHostXmm dst, X86pHostXmm src);

/* shufps xmm, xmm, imm8. */
void x86p_emit_shufps(X86pEmit *e, X86pHostXmm dst, X86pHostXmm src, uint8_t imm);

/* [prefix] 0F op /r, imm8 when has_imm: the SSE2 packed-integer forms, whose ModRM reg field is a
   register or an opcode extension (`reg`) and whose rm is an XMM register. A zero prefix emits none. */
void x86p_emit_sse_rr(X86pEmit *e, uint8_t prefix, uint8_t op, uint8_t reg, X86pHostXmm rm, int has_imm, uint8_t imm);
/* The same encodings with a memory operand: [prefix] [REX] 0F op /reg. */
void x86p_emit_sse_m(X86pEmit *e, uint8_t prefix, uint8_t op, X86pHostXmm reg, X86pHostMem m);

/* movd xmm, r32: the register's 32 bits into lane 0, the rest zeroed. */
void x86p_emit_movd_xmm_r32(X86pEmit *e, X86pHostXmm dst, X86pHostReg src);

/* test r32, r32 -- sets flags, writes no result. The idiom for "is this
   register zero", which is how a helper's int return is branched on. */
void x86p_emit_test_r32_r32(X86pEmit *e, X86pHostReg a, X86pHostReg b);

/* test r32, imm32 -- flags from a mask, the register unchanged. */
void x86p_emit_test_r32_imm32(X86pEmit *e, X86pHostReg a, uint32_t imm);

/*
 * cmovcc r32, r32 -- conditional move, using the HOST's condition codes.
 *
 * This is how a guest conditional branch is emitted without a forward jump and
 * therefore without any label patching: compute both candidate addresses, then
 * select. A patched jump needs a fixup list, and a fixup list that is not
 * applied leaves a branch pointing at whatever followed it -- a whole class of
 * bug this avoids rather than manages. `cc` is the host encoding's condition
 * number, which is the same numbering X86pCond uses.
 */
/* bsf or bsr dst, src: ZF where src is zero, and dst then unspecified. */
void x86p_emit_bit_scan_r32_r32(X86pEmit *e, int reverse, X86pHostReg dst, X86pHostReg src);
void x86p_emit_cmovcc_r32_r32(X86pEmit *e, unsigned cc, X86pHostReg dst, X86pHostReg src);

/* <alu> r32, [base + disp] */
void x86p_emit_alu_r32_mem(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, X86pHostReg base, int32_t disp);
/* The same with REX.W: op r64, qword [base + disp]. */
void x86p_emit_alu_r64_mem(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, X86pHostReg base, int32_t disp);

/*
 * setcc r8 -- materialise a condition as 0 or 1.
 *
 * RESTRICTED TO RAX..RBX by contract, and the restriction is real rather than
 * cautious: without REX, byte-register numbers 4-7 mean AH, CH, DH, BH rather
 * than SPL, BPL, SIL, DIL. Emitting this for RSP would write AH and look
 * entirely plausible in a disassembly. Callers use AL or CL.
 */
void x86p_emit_setcc_r8(X86pEmit *e, unsigned cc, X86pHostReg dst);
/* BSWAP r32 -- 0F C8+r. */
void x86p_emit_bswap_r32(X86pEmit *e, X86pHostReg dst);

/* mov byte [base + disp], r8 -- same RAX..RBX restriction as setcc. */
void x86p_emit_store8_reg(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src);
void x86p_emit_store8_reg_m(X86pEmit *e, X86pHostMem m, X86pHostReg src);

/* movzx r32, byte [base + disp] -- a one-byte guest field widened without
   carrying whatever happened to be in the upper bits of the destination. */
void x86p_emit_load8_zx(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp);
void x86p_emit_load8_zx_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m);

/*
 * The 16-bit forms, for guest operands of width 2.
 *
 * All three carry the 0x66 operand-size prefix, which must be emitted BEFORE
 * any REX byte: REX has to be the last prefix before the opcode, and a 0x66
 * after it is not a prefix at all. Both orders assemble.
 */
void x86p_emit_load16_zx(X86pEmit *e, X86pHostReg dst, X86pHostReg base, int32_t disp);
void x86p_emit_store16_reg(X86pEmit *e, X86pHostReg base, int32_t disp, X86pHostReg src);
void x86p_emit_store16_imm(X86pEmit *e, X86pHostReg base, int32_t disp, uint16_t imm);
void x86p_emit_load16_zx_m(X86pEmit *e, X86pHostReg dst, X86pHostMem m);
void x86p_emit_store16_reg_m(X86pEmit *e, X86pHostMem m, X86pHostReg src);
void x86p_emit_store16_imm_m(X86pEmit *e, X86pHostMem m, uint16_t imm);

/* <alu> r64, imm8 (sign-extended) -- REX.W 83 /op ib. Only ever an address or
   stack-pointer adjustment; guest values are never 64-bit. */
void x86p_emit_alu_r64_imm8(X86pEmit *e, X86pHostAlu op, X86pHostReg dst, int8_t imm);

/* or word [base + disp], imm16 -- set bits in a 16-bit memory field in place,
   for the x87 status word's stack-fault flags. */
void x86p_emit_or_m16_imm16(X86pEmit *e, X86pHostReg base, int32_t disp, uint16_t imm);

/*
 * x87 instructions, the two shapes the JIT emits them in.
 *
 * `x87_m` is an escape opcode (D8..DF) plus a memory operand whose ModRM.reg
 * field carries the opcode-extension digit -- FLD m32 is D9 /0, FSTP m80 is
 * DB /7. `x87_reg` is a fixed opcode and a fixed second byte for the
 * register forms (FLD ST(i) is D9, C0+i). The caller holds the encoding from
 * the manual; this only lays the bytes down with the right REX for the base.
 */
void x86p_emit_x87_m(X86pEmit *e, uint8_t opcode, unsigned digit, X86pHostReg base, int32_t disp);
void x86p_emit_x87_reg(X86pEmit *e, uint8_t opcode, uint8_t modrm);

/*
 * FORWARD JUMPS, with the destination filled in later.
 *
 * CMOVcc covers selecting between two values, which is why conditional
 * BRANCHES needed no jumps. It cannot cover a guest memory access: a bounds
 * check that fails must not perform the load, and a conditional move performs
 * both sides. So this is the first place a real jump is unavoidable.
 *
 * A site is returned by value and bound by x86p_emit_bind, which computes the
 * displacement from where the jump ends to where the label landed. An UNBOUND
 * site is the failure this interface is shaped to prevent: the emitted jump
 * would carry whatever displacement was left in the buffer, which is a branch
 * into the middle of an unrelated instruction. x86p_emit_sites_bound() reports
 * whether every site created has been bound, and the translator asks before
 * publishing.
 */
typedef struct X86pEmitSite {
  size_t at;  /* offset of the 4-byte displacement */
  size_t end; /* offset just past the jump, which the displacement is relative to */
} X86pEmitSite;

/* jcc rel32, destination unbound. */
X86pEmitSite x86p_emit_jcc_rel32(X86pEmit *e, unsigned cc);

/* jmp rel32, destination unbound. */
X86pEmitSite x86p_emit_jmp_rel32(X86pEmit *e);

/* call rel32, destination unbound: a subroutine inside the same block. */
X86pEmitSite x86p_emit_call_rel32(X86pEmit *e);

/* Point a site at the current end of the buffer. */
void x86p_emit_bind(X86pEmit *e, X86pEmitSite site);

/* Point a site at an offset already emitted, from x86p_emit_here(): the jump
   back from an out-of-line path to the instruction after the one it serves. */
void x86p_emit_bind_to(X86pEmit *e, X86pEmitSite site, size_t target);

/* Were all sites bound? Ask before publishing; an unbound jump is a branch to
   an arbitrary offset. */
int x86p_emit_sites_bound(const X86pEmit *e);

/* ---- structure --------------------------------------------------------- */

void x86p_emit_push_r64(X86pEmit *e, X86pHostReg r);
void x86p_emit_pop_r64(X86pEmit *e, X86pHostReg r);
void x86p_emit_ret(X86pEmit *e);

/* call r64. Indirect through a register because a direct CALL is a 32-bit
   relative displacement, and translated code is not guaranteed to land within
   2 GB of the helper it calls -- a limit that holds on a developer's machine
   and fails once the code arena moves. */
void x86p_emit_call_r64(X86pEmit *e, X86pHostReg target);

/* dec and inc qword [base + disp]: a counter in memory, stepped without a register. */
void x86p_emit_dec_m64(X86pEmit *e, X86pHostReg base, int32_t disp);
void x86p_emit_inc_m64(X86pEmit *e, X86pHostReg base, int32_t disp);

/* cmp dword [base + disp], imm32 */
void x86p_emit_cmp_m32_imm32(X86pEmit *e, X86pHostReg base, int32_t disp, uint32_t imm);

/* jmp qword [base + disp]: to a host address held in memory. */
void x86p_emit_jmp_m64(X86pEmit *e, X86pHostReg base, int32_t disp);

/* jmp r64: to a host address computed into a register. */
void x86p_emit_jmp_r64(X86pEmit *e, X86pHostReg target);

/* A single-byte raw opcode, for the handful of forms with no operands. */
void x86p_emit_byte(X86pEmit *e, uint8_t b);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* X86PORT_EMIT_X64_H */
