/*
 * jit_x64_x87_mirror.h -- where a block keeps the guest x87 stack between the
 * inline forms (jit_x64_x87_inline.h): the values on the host x87 stack, TOP
 * and the occupancy in the translator.
 *
 * THE MIRROR. Consecutive inline forms keep their values on the host x87
 * stack: host ST(k) holds a copy of guest ST(k) for every k below
 * X87Track.depth. A result stays there, marked in X87Track.dirty, and reaches
 * the register file only when something needs it there. A popped value is
 * dropped: an empty register's value is unspecified (X86pX87 in x87.h).
 * The host stack holds the mirror and nothing else, at most X87_MIRROR_MAX
 * deep: one host register always stays free, because storing a register the
 * mirror does not pop duplicates it first and the divisor guard pushes a zero.
 *
 * TOP AND THE TAGS ARE TRACKED, NOT STORED. The block's first x87 form reads
 * them once: R14 is the guest TOP at that moment (the BASE), and bit k of R15
 * says whether the register at base + k was occupied. Neither changes until
 * the next read. From there a push, a pop or a store only moves the
 * translator's record: `top` is TOP relative to the base, and `known`/`full`
 * say which registers' occupancy is proven and what it is. A register is
 * tested against R15 the first time a form needs it and never again, and a
 * block whose pushes and pops balance writes neither TOP nor a tag.
 *
 * SETTLING. The register file, TOP and the tags are made complete
 * (x87_cache_flush, or the block's settle routine) wherever something other
 * than the block's own code reads them: before an instruction that calls out
 * or ends the block, on a guard's way to its helper, and on a memory fault's
 * way to the shared stub. The state at each of those points is a constant
 * (x87_track_word) the site hands the routine. `mem_top`, `mem_known` and
 * `mem_full` record what memory holds, so that only what differs is written.
 *
 * WHAT A GUARD PROVES HOLDS ONLY ON THE FAST PATH. A guard on occupancy (or
 * on the op census) that fails runs its instruction's helper and LEAVES the
 * block at the next instruction, so everything emitted after it may rely on
 * what it proved. A guard on a value (a zero divisor, an unordered compare)
 * or on an unmasked guest control word proves nothing later code uses: its
 * helper ends in the very state the fast path ends in, and the path rejoins.
 */
#ifndef X86PORT_JIT_X64_X87_MIRROR_H
#define X86PORT_JIT_X64_X87_MIRROR_H

#include "jit_x64_internal.h"
#include "x87.h"

#include <stdint.h>

#if (defined(__x86_64__) || defined(_M_X64)) && X86P_EXACT_LONG_DOUBLE
/* The host executes x87 itself and the register file holds its ten-byte
   objects at a sixteen-byte stride, which the index scaling assumes. */
#define X87_INLINE_HOST 1
#else
#define X87_INLINE_HOST 0
#endif

#define X87_MIRROR_MAX 7u

/* The most bytes x87_cache_flush emits. */
#define X87_FLUSH_BYTES 160u

/*
 * Whether an instruction leaves the host-stack x87 mirror in place.
 *
 * The mirror must be empty wherever the block calls out or exits, since a call
 * finds the host x87 stack empty under both ABIs and the next block starts
 * with none. It need not be empty anywhere else: nothing but an x87 form reads
 * the register file between two instructions, and a memory fault settles the
 * state its site recorded on the way to the shared stub. So the instructions whose
 * emitters never call keep it, and the integer work between two x87 forms no
 * longer costs the second one a reload. INC and DEC are among them because
 * their one possible call, the carry-in after an unknown predecessor, empties
 * the mirror itself before it calls.
 */
int x87_insn_keeps_mirror(const X86pInsn *insn);

/* Before each instruction: the record is stale after an x87 instruction whose
   inline form did not run and after one that may write the tags (MMX), and it
   is settled before one that does not keep the mirror (it calls out or ends
   the block). */
void x87_cache_before(BlockCtx *c, const X86pInsn *insn, int keeps_mirror);

/* Make the register file, TOP and the tags complete and empty the host stack.
   Clobbers RAX, RCX, RDX, RSI and the host flags. */
void x87_cache_flush(BlockCtx *c);

/* The state a site hands the settle routine: zero when memory is complete and
   the host stack empty. */
uint32_t x87_track_word(const BlockCtx *c);

/* Call the settle routine for `word`, when it is not zero. Clobbers as
   x87_cache_flush does; R10 and R11 survive. */
void x87_settle(BlockCtx *c, uint32_t word);
/* The bytes that emits. */
#define X87_SETTLE_BYTES 10u

/* EAX = TOP, wherever it is. */
void x87_load_top(BlockCtx *c);

/* The block's settle, loader and leave routines: after the exits and the
   fault stubs, and only those that were used. */
void x87_cache_emit_routines(BlockCtx *c);

#if X87_INLINE_HOST

/* The record made current: the first inline form after anything that made it
   stale. Clobbers RAX, RCX, XMM0 and the host flags. */
void x87_track_ensure(BlockCtx *c);

/* Whether ST(index) is proven empty, or the register a push fills proven
   occupied: the form is a certain stack fault, and the helper's. */
int x87_track_is_empty(const BlockCtx *c, unsigned index);
int x87_track_is_overflow(const BlockCtx *c);

/* The bit of R15 to test for ST(index)'s occupancy, or 0 when it is proven
   already; and what a test that passed proved. */
unsigned x87_track_unproven(const BlockCtx *c, unsigned index);
void x87_track_prove(BlockCtx *c, unsigned index, int full);

/* ST(index) now holds a value. */
void x87_track_filled(BlockCtx *c, unsigned index);
void x87_track_push(BlockCtx *c);
void x87_track_pop(BlockCtx *c);

/* RAX = CPU + ST(index)'s physical number * 16: x87_reg_disp() from there is
   its value. */
void x87_slot(BlockCtx *c, unsigned index);
int32_t x87_reg_disp(void);

/* Host ST(i) now holds guest ST(i)'s value and the register file does not. */
void x87_mirror_dirty(BlockCtx *c, unsigned i);
/* The host push just made mirrors guest ST(0), a new value. */
void x87_mirror_pushed(BlockCtx *c);
/* The host's own pop dropped host ST(0). */
void x87_mirror_popped(BlockCtx *c);
/* Room for one host push: a full mirror lets go of its deepest value. */
void x87_mirror_make_room(BlockCtx *c);
/* Guest ST(0..depth-1) mirrored. */
void x87_mirror_ensure(BlockCtx *c, unsigned depth);

/* A slow path that rejoins, after its helper: the host stack is empty and
   memory holds the state c->x87 names. Puts back in memory what c->x87
   records it to hold, and reloads the mirror. */
void x87_track_rejoin(BlockCtx *c);
/* A slow path that does not: to the block's leave routine, at `eip`; where
   `marked`, only when the host's last test found its bit set. */
void x87_leave(BlockCtx *c, uint32_t eip, int marked);

#endif /* X87_INLINE_HOST */

#endif /* X86PORT_JIT_X64_X87_MIRROR_H */
