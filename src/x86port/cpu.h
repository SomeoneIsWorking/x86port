/*
 * cpu.h -- the guest machine state, and the two things every instruction does
 * to it: touch a register, touch memory.
 *
 * REGISTERS ARE AN ARRAY, INDEXED THE WAY THE ENCODING INDEXES THEM. The
 * decoder resolves a register at runtime from three bits of a ModRM byte. The
 * order here IS the encoding order, so a decoded register number is an index
 * and never a lookup table that can drift from the manual.
 *
 * THE TWO TRAPS THIS FILE EXISTS TO GET RIGHT:
 *
 *  - A PARTIAL WRITE PRESERVES THE REST. `MOV AL, 0` leaves the top 24 bits of
 *    EAX alone, and `MOV AX, 0` leaves the top 16 alone. Writing the whole
 *    register is the single most natural mistake to make here, it looks right
 *    at every call site, and it corrupts a value the guest is still using.
 *  - BYTE REGISTERS 4-7 ARE HIGH BYTES, not registers 4-7. Byte index 4 is AH,
 *    the second byte of EAX -- NOT ESP. An interpreter that treats the byte and
 *    dword register files as the same eight things will read a stack pointer
 *    where the guest asked for a character.
 */
#ifndef X86PORT_CPU_H
#define X86PORT_CPU_H

#include "decode.h"
#include "flags.h"
#include "x87.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Register numbers, in the order the ModRM and opcode encodings use them. Do
   not reorder: a decoded field indexes this directly. */
typedef enum X86pReg {
  kX86pEax = 0,
  kX86pEcx = 1,
  kX86pEdx = 2,
  kX86pEbx = 3,
  kX86pEsp = 4,
  kX86pEbp = 5,
  kX86pEsi = 6,
  kX86pEdi = 7,
  kX86pRegCount /* MUST stay last */
} X86pReg;

/*
 * CACHE-LINE ALIGNED, and this is a measured requirement rather than tidiness.
 *
 * Translated code reads or writes this struct on nearly every emitted
 * instruction -- guest registers live here, and so does the flag state each
 * arithmetic operation records. An instance straddling a cache-line boundary
 * was measured to halve translated throughput, so the alignment belongs on the
 * type rather than in one caller.
 *
 * The interpreter is indifferent (its cost is dominated by decode), which is
 * exactly why this went unnoticed until there was a translator, and why the
 * alignment belongs on the type rather than in one caller.
 */
typedef struct X86pCpu {
  /* The alignment specifier sits on the first member, which propagates to the
     whole struct -- C11 does not accept one on the struct tag itself. */
  _Alignas(64) uint32_t reg[kX86pRegCount];
  uint32_t eip;
  X86pFlags flags;
  /* The FPU is part of the guest's architectural state, not a separate
     machine: FNSTSW writes AX, and a guest that saves context saves both. It
     lives here so there is one thing to snapshot when two engines are compared
     against each other. */
  X86pX87 x87;
  /*
   * The direction flag, held apart from the lazy flag model.
   *
   * DF is not derived from an arithmetic result: nothing computes it, CLD and
   * STD set it outright, and it survives every operation that writes the six
   * arithmetic flags. Putting it in X86pFlags would mean every x86p_flags_set
   * had to preserve a field it knows nothing about. PUSHFD and POPFD are the
   * two places the two representations meet, and they say so.
   */
  uint8_t df;
  /*
   * The segment registers, as SELECTORS. Guest code loads and stores these
   * (MOV Sreg, r/m16), pushes them, and compares them; nothing here interprets
   * a selector, because in a flat user-mode process nothing needs to.
   */
  uint16_t seg[kX86pSegRegCount];
  /*
   * The two segments that have a base.
   *
   * ES, CS, SS and DS are flat in every 32-bit Win32 process, so they have no
   * base to store and no address here adds one. FS points at the thread
   * environment block and GS is used by some runtimes; the HOST sets these,
   * because which address the TEB lives at is a property of the process the
   * port builds, not of the CPU.
   *
   * Two named fields rather than an array of six: an array would invite an
   * engine to set a base this framework does not honour everywhere, and the
   * disagreement would surface as one address in a million being wrong.
   */
  uint32_t fs_base;
  uint32_t gs_base;
  /*
   * The SSE register file: eight 128-bit registers, as raw bytes.
   *
   * Raw bytes rather than a union of float/double/integer views, because SSE
   * reinterprets the same 128 bits differently in almost every instruction and
   * a union in the STATE would make one of those views look privileged. The
   * views belong at the point of use, in simd.c.
   *
   * Unlike MMX -- which is the x87 register file seen a different way, and
   * lives there -- XMM is a genuinely separate file with no aliasing, so this
   * is where it lives.
   */
  _Alignas(16) uint8_t xmm[8][16];
  /* The SSE control and status word. Held because guests read and write it
     (LDMXCSR/STMXCSR) and because its rounding-control field is architectural
     state a context switch saves; nothing here interprets it yet, and an
     instruction whose result would depend on it says so rather than assuming
     the default. */
  uint32_t mxcsr;
  /* The local descriptor table selector SLDT reports. A flat Win32 process has
     no LDT of its own, so this is zero unless something sets it -- stated as a
     field rather than as a constant in exec.c because it is machine state, and
     a reader looking for what SLDT returns should find it here. */
  uint16_t ldtr;
  /* The vector of the last software interrupt or trap. Written only alongside
     kX86pStepInterrupt; kept on the CPU rather than returned, so the JIT's
     helper path reports the same fact as the interpreter's. */
  uint8_t trap_vector;
  /* EFLAGS.AC and EFLAGS.ID as the last POPFD or IRETD left them, in their
     EFLAGS bit positions. */
  uint32_t user_system_flags;
  /* The timestamp counter RDTSC reports. On the CPU rather than in a static,
     so two engines running two guests do not share one clock -- and so a reset
     genuinely resets it. */
  uint64_t tsc;
} X86pCpu;

typedef enum X86pMemAccess { kX86pMemRead = 1u, kX86pMemWrite = 2u } X86pMemAccess;

/* Guest memory uses either one contiguous borrowed host span, or an optional
 * exact sparse mapping owner (memory_sparse.h). Zero-initialize the structure
 * before assignment. A sparse owner ignores host/lo/size. Neither mode owns
 * backing storage. Mapping lifetimes and mutations must be serialized against
 * execution; consumers invalidate translated ranges before remapping them. */
typedef struct X86pSparseMem X86pSparseMem;
typedef struct X86pMem {
  uint8_t *host; /* host pointer for guest address `lo`; NULL permits identity */
  uint32_t lo;
  uint32_t size;
  X86pSparseMem *sparse; /* NULL selects the contiguous desktop fast path */
  /*
   * Optional exact permissions for the CONTIGUOUS mode: one byte per page,
   * indexed from `lo`, holding kX86pMemRead|kX86pMemWrite. Zero means the page
   * is not mapped at all, so "unmapped" and "no permission" are one check.
   *
   * It exists for a host with no VM of its own to enforce them. On a desktop
   * the arena is mprotected and this stays NULL, which is the historical
   * behaviour: permissions are the host's business. In WebAssembly there is no
   * mprotect, and without this a contiguous window would answer yes to every
   * access -- so the choice would be between exact permissions and the sparse
   * mode's per-access binary search. This is how a consumer gets both.
   *
   * `page_shift` is read only when `perms` is non-NULL and must be at least 1.
   * The table must cover ceil(size / 2^page_shift) bytes. Its ADDRESS is baked
   * into translated blocks, so it must not move while any block is live; its
   * CONTENTS are read on every access and may change freely, which is why a
   * permission change needs no invalidation.
   */
  const uint8_t *perms;
  uint32_t page_shift;
  /*
   * Bytes from host + 2^32 that the consumer guarantees fault on any access:
   * a no-access guard it maps and keeps for the memory's lifetime. It matters
   * only to a span from guest 0 covering every address (lo 0, size
   * UINT32_MAX), whose one out-of-range access is the last few bytes of the
   * space overrunning its end by less than the access's width. The x64 JIT
   * then drops the per-access bounds check for every access no wider than the
   * guard and lets the host VM fault, as it already does for any unmapped page
   * inside the span. 0 keeps the check.
   *
   * Setting it also says a host fault is not delivered to the guest, and that
   * nothing reads or writes guest state from inside a running block (a fault
   * handler, another thread). With a guard of 16 bytes or more the x64 JIT
   * then keeps a block's register writes in host registers until the next
   * block exit or helper call (jit_x64_internal.h, DEFERRED WRITE-BACK), so
   * X86pCpu is exact there and nowhere between. A mapping with no guard
   * delivers every fault to the guest with exact state.
   */
  uint32_t guard_above;
  /*
   * With guard_above on such a whole-space mapping, also: no access ever
   * succeeds within this many bytes of either end of the space, on either side
   * of it. The guest's own first and last bytes are never made accessible, and
   * the host's before `host` and past host + 2^32 are guards like guard_above's.
   * An address whose 32-bit sum wraps by less than this then faults whether it
   * wraps or not, so the x64 JIT leaves `[reg + disp]` to the host's own 64-bit
   * addressing. 0 promises nothing and wraps every sum exactly.
   */
  uint32_t edge_guard;
} X86pMem;

/* Resolve an entire nonempty guest span to contiguous host bytes, or return 0
 * without changing out. Sparse spans must fit one registered allocation.
 * Holes, address wrap and allocation crossings refuse; use read/write_bytes
 * to cross adjacent guest mappings without assuming native contiguity. A writable
 * pointer bypasses the write observer: caller owns invalidation before mutation. */
/* All bytes must satisfy access (READ/WRITE or their combination); zero asks
 * whether backing is mapped regardless of permission. Native contiguous
 * permissions remain enforced by the host VM; sparse permissions are exact. */
int x86p_mem_accessible(const X86pMem *m, uint32_t addr, uint32_t n, unsigned access);

int x86p_mem_resolve(const X86pMem *m, uint32_t addr, uint32_t n, uint8_t **out);

/*
 * Read/write `w` bytes (1, 2 or 4) at a guest address, little-endian.
 *
 * Return 1 on success. Return 0, touching nothing, when the access is not
 * wholly inside the mapping -- INCLUDING an access that would wrap the 32-bit
 * address space. A guest fault is a fact the engine must be able to deliver,
 * so it is reported rather than aborted, and it must never be a truncated or
 * wrapped access that appears to have worked.
 *
 * Byte order is assembled explicitly rather than by casting a host pointer:
 * the guest is little-endian by definition and the host is whatever it is, and
 * a memcpy that happens to be right on x86 is a bug waiting for the ARM64 host
 * that S042 already plans for.
 */
int x86p_mem_read(const X86pMem *m, uint32_t addr, int w, uint32_t *out);
int x86p_mem_write(const X86pMem *m, uint32_t addr, int w, uint32_t value);

/*
 * Whole-span access, for operands that are not integers: an x87 double is 8
 * bytes and the extended format is 10, and neither is a value that fits the
 * uint32_t interface above. The bytes are copied as they lie -- these formats
 * are already little-endian in guest memory and interpreting them is x87.c's
 * job, not this module's.
 */
int x86p_mem_read_bytes(const X86pMem *m, uint32_t addr, void *dst, uint32_t n);

/* How many of the `max` bytes starting at `addr` are inside the mapping: `max`
   when the whole span is, fewer at the end of it, 0 when `addr` itself is not.
   The instruction fetch asks this ONCE instead of probing byte by byte -- a
   perfectly good instruction can end one byte before the end of a mapping, so
   the fetch may not demand all fifteen bytes, and asking fifteen times cost
   more than the decode it fed. */
uint32_t x86p_mem_readable_span(const X86pMem *m, uint32_t addr, uint32_t max);
int x86p_mem_write_bytes(const X86pMem *m, uint32_t addr, const void *src, uint32_t n);

/* Bulk-copy admission for repeated guest moves. Copies only nonempty, wholly
   mapped, disjoint spans with no write observer installed. Returns 0 without
   effects otherwise; callers must retain element-wise execution for partial
   faults, overlap propagation, and exact observer ordering. As with the scalar
   memory APIs, the caller supplies valid host backing; span validation checks
   guest bounds/wrap, not host page protections. It does not invalidate JIT code. */
int x86p_mem_copy_disjoint(const X86pMem *m, uint32_t dst, uint32_t src, uint32_t n);

/* Bulk-fill admission for repeated guest stores: writes `count` copies of the
   `w`-byte little-endian `unit` starting at `addr`. Same admission rule as the
   bulk copy -- nonempty, wholly mapped, no write observer, no sparse mapping --
   and the same obligation on the caller to keep element-wise execution for
   every case it refuses. It does not invalidate JIT code. */
int x86p_mem_fill(const X86pMem *m, uint32_t addr, const uint8_t *unit, uint32_t w, uint32_t count);

/* Whether an access of `w` bytes at `addr` is wholly mapped. Exposed so a
   caller can check before doing work it would have to undo. */
int x86p_mem_ok(const X86pMem *m, uint32_t addr, int w);

/*
 * An observer notified BEFORE every guest memory write x86p_mem_write /
 * x86p_mem_write_bytes is about to perform, with the address and byte count.
 *
 * One process-global hook: interpretation is already serialised by the guest
 * lock, and this exists for one caller -- the JIT engine's verify mode, which
 * records each shadow-interpreter store so it can restore memory before running
 * the block for real. Null clears it. Direct native/contiguous JIT stores bypass
 * this hook; sparse WASM stores use the checked memory API and notify it.
 * Observers must not mutate mappings, and they do not replace JIT invalidation.
 */
typedef void (*X86pMemWriteObserver)(uint32_t addr, uint32_t len, void *user);
void x86p_mem_set_write_observer(X86pMemWriteObserver fn, void *user);

/*
 * Read/write a register by ENCODED NUMBER at a width.
 *
 * For w == 1 the index is a BYTE register: 0-3 are AL, CL, DL, BL and 4-7 are
 * AH, CH, DH, BH -- the high bytes of EAX..EBX, not registers 4-7. For w == 2
 * and 4 the index is the plain register number.
 *
 * A write of width 1 or 2 preserves every bit outside it.
 */
/*
 * Which 32-bit register a BYTE register index names, and how far up it sits.
 *
 * Indices 0-3 are AL/CL/DL/BL, the low byte of EAX..EBX; 4-7 are AH/CH/DH/BH,
 * the SECOND byte of those same four registers -- not SPL/BPL/SIL/DIL, which
 * need a REX prefix the 32-bit guest never has. Exported because a translator
 * has to reach the same byte the interpreter does, and two copies of this
 * mapping would disagree on exactly the four indices that matter.
 */
int x86p_byte_reg(int index, int *shift);

uint32_t x86p_reg_read(const X86pCpu *cpu, int index, int w);
void x86p_reg_write(X86pCpu *cpu, int index, int w, uint32_t value);

/* The register's name at a width -- "AL", "AH", "AX", "EAX" -- for divergence
   reports and traces. Never null, including for an out-of-range index. */
const char *x86p_reg_name(int index, int w);

/* Zero the machine. Registers, EIP and flags all start defined, so a
   divergence report can never be explained away by uninitialised state. */
void x86p_cpu_reset(X86pCpu *cpu);

/* The EFLAGS word PUSHFD stores, DF, AC and ID included, and the state POPFD
   loads from one. The six arithmetic flags, DF and AC/ID are held apart, so all
   of them cross together or a restored context loses one. */
uint32_t x86p_cpu_eflags(const X86pCpu *cpu);
void x86p_cpu_set_eflags(X86pCpu *cpu, uint32_t eflags);

/* Push/pop a dword, moving ESP. Return 1 on success; on a memory fault they
   return 0 having changed NOTHING, so a faulting push does not leave ESP moved
   past a value it never stored. */
int x86p_push32(X86pCpu *cpu, const X86pMem *m, uint32_t value);
int x86p_pop32(X86pCpu *cpu, const X86pMem *m, uint32_t *out);

/* Transfer the five status flags through AH; preserve OF and other registers. */
void x86p_cpu_rdtsc(X86pCpu *cpu);

/* Commit a 32-bit double shift to a prevalidated register or memory address.
 * The host emitter owns bounds/fault exits; this owner preserves zero-count
 * destination and lazy flags and publishes changed value/flags together. */
void x86p_cpu_double_shift32(X86pCpu *cpu, void *destination, uint32_t source, uint32_t count, uint32_t left);
/* BT, BTS, BTR or BTC (`operation`, an X86pBitOp) on a prevalidated 2- or
 * 4-byte register or memory destination, the bit index taken modulo its width.
 * Only BT leaves the destination unwritten; every operation sets CF. */
void x86p_cpu_bit(X86pCpu *cpu, void *destination, uint32_t bit, uint32_t operation, uint32_t width);
/* BSF or BSR (`reverse`) of `source` into the 2- or 4-byte register `reg`. */
void x86p_cpu_bit_scan(X86pCpu *cpu, uint32_t reg, uint32_t source, uint32_t reverse, uint32_t width);
/* XADD and CMPXCHG on a prevalidated 1-, 2- or 4-byte destination, with
 * `source` a register index at that width that the destination does not alias. The destination is updated with
 * one host atomic, so the guest's LOCK holds across host threads. */
void x86p_cpu_xadd(X86pCpu *cpu, void *destination, uint32_t source, uint32_t width);
void x86p_cpu_cmpxchg(X86pCpu *cpu, void *destination, uint32_t source, uint32_t width);
/* A locked read-modify-write of a prevalidated 1-, 2- or 4-byte operand as one
 * host atomic, with the flags of the plain form. The operation is one of these
 * with its X86pAluOp, X86pAluUnOp or X86pBitOp in the low byte; `value` is the
 * other operand, the bit index, or for XCHG the register index. */
#define X86P_LOCKED_ALU 0x100u
#define X86P_LOCKED_UNARY 0x200u
#define X86P_LOCKED_BIT 0x300u
#define X86P_LOCKED_XCHG 0x400u
void x86p_cpu_locked(X86pCpu *cpu, void *destination, uint32_t value, uint32_t operation, uint32_t width);
/* CMPXCHG8B on a prevalidated quadword: only ZF changes among the flags. */
void x86p_cpu_cmpxchg8b(X86pCpu *cpu, void *destination);
void x86p_cpu_cpuid(X86pCpu *cpu);
int x86p_cpu_loop(X86pCpu *cpu, uint32_t width, int zf_condition);
void x86p_cpu_sahf(X86pCpu *cpu);
void x86p_cpu_lahf(X86pCpu *cpu);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* X86PORT_CPU_H */
