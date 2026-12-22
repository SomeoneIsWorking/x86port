/*
 * jit_x64_x87_mirror.c -- see jit_x64_x87_mirror.h.
 */
#include "jit_x64_x87_mirror.h"

#include "cond.h"
#include "cpu.h"
#include "emit_x64.h"
#include "simd.h"

#include <stddef.h>
#include <string.h>

#if X87_INLINE_HOST

_Static_assert(sizeof(X86pX87Reg) == 16, "x87 register slots are addressed as index << 4");
_Static_assert((kX86pX87TagEmpty & 1) == 1 && (kX86pX87TagValid & 1) == 0,
               "the occupancy read takes bit 0 of each stored tag");

/* x87_track_word: the mirror's dirty bits under a stop bit at its depth (0 for
   an empty mirror), TOP, the tags to write and what to write in them. The
   marker keeps a word whose other fields are all zero from meaning nothing. */
#define WORD_MIRROR_MASK 0xFFu
#define WORD_TOP_SHIFT 8u
#define WORD_CHANGED_SHIFT 11u
#define WORD_FULL_SHIFT 19u
#define WORD_PRESENT (1u << 27)

static int32_t x87_field(size_t field) {
  return (int32_t)(offsetof(X86pCpu, x87) + field);
}

int32_t x87_reg_disp(void) {
  return x87_field(offsetof(X86pX87, reg));
}

static int32_t tag0_off(void) {
  return x87_field(offsetof(X86pX87, tag));
}

static int32_t top_off(void) {
  return x87_field(offsetof(X86pX87, top));
}

/* ---- the record -------------------------------------------------------- */

/* ST(index)'s bit in the record and in R15. */
static unsigned bit_of(const X87Track *t, unsigned index) {
  return 1u << ((t->top + index) & 7u);
}

/* The registers whose tag in memory is not the one the record has. */
static unsigned changed_tags(const X87Track *t) {
  return t->known & ~(t->mem_known & ~(t->full ^ t->mem_full));
}

static uint32_t pack(unsigned mirror, unsigned top, unsigned changed, unsigned full) {
  return WORD_PRESENT | mirror | top << WORD_TOP_SHIFT | changed << WORD_CHANGED_SHIFT |
         (full & changed) << WORD_FULL_SHIFT;
}

static unsigned mirror_bits(const X87Track *t) {
  return t->depth ? t->dirty | 1u << t->depth : 0u;
}

uint32_t x87_track_word(const BlockCtx *c) {
  const X87Track *t = &c->x87;
  if (!t->live || (!t->depth && t->top == t->mem_top && !changed_tags(t))) {
    return 0u;
  }
  return pack(mirror_bits(t), t->top, changed_tags(t), t->full);
}

/* Memory holds TOP and every proven tag. */
static void record_settled(X87Track *t) {
  t->mem_top = t->top;
  t->mem_full = (t->mem_full & ~t->known) | (t->full & t->known);
  t->mem_known |= t->known;
}

int x87_track_is_empty(const BlockCtx *c, unsigned index) {
  const unsigned bit = bit_of(&c->x87, index);
  return c->x87.live && (c->x87.known & bit) && !(c->x87.full & bit);
}

int x87_track_is_overflow(const BlockCtx *c) {
  const unsigned bit = bit_of(&c->x87, 7u);
  return c->x87.live && (c->x87.known & bit) && (c->x87.full & bit);
}

unsigned x87_track_unproven(const BlockCtx *c, unsigned index) {
  return bit_of(&c->x87, index) & ~c->x87.known;
}

void x87_track_prove(BlockCtx *c, unsigned index, int full) {
  X87Track *t = &c->x87;
  const unsigned bit = bit_of(t, index);
  /* R15 was read from memory, and an unproven register was not written since. */
  t->known |= bit;
  t->mem_known |= bit;
  if (full) {
    t->full |= bit;
    t->mem_full |= bit;
  } else {
    t->full &= ~bit;
    t->mem_full &= ~bit;
  }
}

void x87_track_filled(BlockCtx *c, unsigned index) {
  const unsigned bit = bit_of(&c->x87, index);
  c->x87.known |= bit;
  c->x87.full |= bit;
}

void x87_track_push(BlockCtx *c) {
  c->x87.top = (c->x87.top + 7u) & 7u;
  x87_track_filled(c, 0u);
}

void x87_track_pop(BlockCtx *c) {
  const unsigned bit = bit_of(&c->x87, 0u);
  c->x87.known |= bit;
  c->x87.full &= ~bit;
  c->x87.top = (c->x87.top + 1u) & 7u;
}

/*
 * R14 = TOP and bit k of R15 = whether the register at TOP + k is occupied.
 * The stored tags are kTagValid or kTagEmpty (x87.h), told apart by bit 0:
 * shifted to each byte's sign, PMOVMSKB gathers the eight of them, and the
 * byte doubled and shifted down by TOP is the byte rotated.
 */
void x87_track_ensure(BlockCtx *c) {
  X86pEmit *e = c->e;
  if (c->x87.live) {
    return;
  }
  x86p_emit_load8_zx(e, X87_TOP_REG, CPU_REG, top_off());
  x86p_emit_half_load(e, kX64Movlps, kX64Xmm0, CPU_REG, tag0_off());
  x86p_emit_sse_rr(e, 0x66u, 0x71u, 6u, kX64Xmm0, 1, 7u);      /* psllw xmm0, 7 */
  x86p_emit_sse_rr(e, 0x66u, 0xD7u, kX64Rax, kX64Xmm0, 0, 0u); /* pmovmskb eax, xmm0 */
  x86p_emit_alu_r32_imm32(e, kX64Xor, kX64Rax, 0xFFu);         /* empty -> occupied */
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, 0xFFu);
  x86p_emit_mov_r32_r32(e, X87_FULL_REG, kX64Rax);
  x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rax, 8u);
  x86p_emit_alu_r32_r32(e, kX64Or, X87_FULL_REG, kX64Rax);
  x86p_emit_mov_r32_r32(e, kX64Rcx, X87_TOP_REG);
  x86p_emit_shift_r32_cl(e, kX64Shr, X87_FULL_REG);
  memset(&c->x87, 0, sizeof c->x87);
  c->x87.live = 1;
}

/* ---- addressing -------------------------------------------------------- */

/* EAX = the physical number of the register at base + offset. */
static void emit_phys(X86pEmit *e, unsigned offset) {
  x86p_emit_mov_r32_r32(e, kX64Rax, X87_TOP_REG);
  if (offset & 7u) {
    x86p_emit_alu_r32_imm32(e, kX64Add, kX64Rax, offset & 7u);
    x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, 7u);
  }
}

void x87_slot(BlockCtx *c, unsigned index) {
  emit_phys(c->e, c->x87.top + index);
  x86p_emit_shift_r32_imm8(c->e, kX64Shl, kX64Rax, 4u);
  x86p_emit_alu_r64_r64(c->e, kX64Add, kX64Rax, CPU_REG);
}

void x87_load_top(BlockCtx *c) {
  if (c->x87.live) {
    emit_phys(c->e, c->x87.top);
  } else {
    x86p_emit_load8_zx(c->e, kX64Rax, CPU_REG, top_off());
    x86p_emit_alu_r32_imm32(c->e, kX64And, kX64Rax, 7u);
  }
}

static void fstp_ext80(X86pEmit *e, X86pHostReg slot) {
  x86p_emit_x87_m(e, 0xDBu, 7u, slot, x87_reg_disp());
}

static void host_pop(X86pEmit *e) {
  x86p_emit_x87_reg(e, 0xDDu, 0xD8u); /* fstp st(0) */
}

/* ---- the mirror -------------------------------------------------------- */

void x87_mirror_dirty(BlockCtx *c, unsigned i) {
  c->x87.dirty |= 1u << i;
}

void x87_mirror_pushed(BlockCtx *c) {
  c->x87.depth++;
  c->x87.dirty = (c->x87.dirty << 1) | 1u;
}

void x87_mirror_popped(BlockCtx *c) {
  c->x87.depth--;
  c->x87.dirty >>= 1;
}

void x87_mirror_make_room(BlockCtx *c) {
  const unsigned deepest = X87_MIRROR_MAX - 1u;
  if (c->x87.depth != X87_MIRROR_MAX) {
    return;
  }
  if (c->x87.dirty & (1u << deepest)) {
    x87_slot(c, deepest);
    x86p_emit_x87_reg(c->e, 0xD9u, (uint8_t)(0xC0u + deepest)); /* fld st(6) */
    fstp_ext80(c->e, kX64Rax);
  }
  x86p_emit_x87_reg(c->e, 0xDDu, (uint8_t)(0xC0u + deepest)); /* ffree st(6) */
  c->x87.dirty &= ~(1u << deepest);
  c->x87.depth--;
}

/* Host ST(0..depth-1) = guest ST(0..depth-1), read from the register file into
   an empty host stack by the block's loader: EAX is the register past the
   deepest, relative to the base, and ECX how many. */
static void mirror_load(BlockCtx *c, unsigned depth) {
  c->x87.depth = depth;
  c->x87.dirty = 0u;
  if (depth == 0u) {
    return;
  }
  if (c->nx87_loads >= sizeof c->x87_loads / sizeof c->x87_loads[0]) {
    c->e->overflow = 1; /* an unbound call would jump anywhere; refuse the block */
    return;
  }
  x86p_emit_mov_r32_imm32(c->e, kX64Rax, c->x87.top + depth);
  x86p_emit_mov_r32_imm32(c->e, kX64Rcx, depth);
  c->x87_loads[c->nx87_loads++] = x86p_emit_call_rel32(c->e);
}

/* More dirty values, or more tags, than this go through the settle routine,
   which bounds the sequence to one call. */
#define INLINE_STORES 2

/* The mirror's dirty values stored and the host stack emptied; TOP and the
   tags stay in the record. */
static void write_values(BlockCtx *c) {
  while (c->x87.depth) {
    const unsigned index = 0u;
    if (c->x87.dirty & 1u) {
      x87_slot(c, index);
      fstp_ext80(c->e, kX64Rax);
    } else {
      host_pop(c->e);
    }
    /* The rest of the mirror is addressed from the register below. */
    x87_mirror_popped(c);
    c->x87.top = (c->x87.top + 1u) & 7u;
  }
}

static void empty_mirror(BlockCtx *c) {
  const unsigned top = c->x87.top;
  if (__builtin_popcount(c->x87.dirty) > INLINE_STORES) {
    x87_cache_flush(c);
    return;
  }
  write_values(c);
  c->x87.top = top;
}

/* The host stack can only grow at its top, so a deeper mirror is rebuilt from
   the register file. */
void x87_mirror_ensure(BlockCtx *c, unsigned depth) {
  if (c->x87.depth >= depth) {
    return;
  }
  empty_mirror(c);
  mirror_load(c, depth);
}

/* ---- settling ---------------------------------------------------------- */

void x87_settle(BlockCtx *c, uint32_t word) {
  if (!word) {
    return;
  }
  if (c->nx87_settles >= sizeof c->x87_settles / sizeof c->x87_settles[0]) {
    c->e->overflow = 1; /* an unbound call would jump anywhere; refuse the block */
    return;
  }
  x86p_emit_mov_r32_imm32(c->e, kX64Rcx, word);
  c->x87_settles[c->nx87_settles++] = x86p_emit_call_rel32(c->e);
}

/* `value` into the tag of the register at base + offset. */
static void emit_tag(X86pEmit *e, unsigned offset, int full) {
  emit_phys(e, offset);
  x86p_emit_store8_imm_m(e,
                         x86p_host_mem_index(CPU_REG, kX64Rax, tag0_off()),
                         full ? (uint8_t)kX86pX87TagValid : (uint8_t)kX86pX87TagEmpty);
}

void x87_track_rejoin(BlockCtx *c) {
  X87Track *t = &c->x87;
  /* The helper left the tags and TOP of the fast path's end; what the record
     says memory holds is older. A tag the record does not vouch for stays. */
  const unsigned stale = t->mem_known & t->known & (t->full ^ t->mem_full);
  const unsigned depth = t->depth;
  const unsigned dirty = t->dirty;
  if (stale || t->top != t->mem_top) {
    x87_settle(c, pack(0u, t->mem_top, stale, t->mem_full));
  }
  mirror_load(c, depth);
  /* After the slow path those registers are clean, and storing a clean value
     again is exact. */
  t->dirty = dirty;
}

void x87_leave(BlockCtx *c, uint32_t eip, int marked) {
  if (c->nx87_leaves >= sizeof c->x87_leaves / sizeof c->x87_leaves[0]) {
    c->e->overflow = 1;
    return;
  }
  x86p_emit_mov_r32_imm32(c->e, FAULTPC_REG, eip);
  c->x87_leaves[c->nx87_leaves++] =
      marked ? x86p_emit_jcc_rel32(c->e, (unsigned)kX86pCondNZ) : x86p_emit_jmp_rel32(c->e); /* MOV keeps the flags */
}

/*
 * settle: ECX is an x87_track_word. The mirror's values first, guest ST(0)
 * upward: each host ST(0) is stored when its bit is set and popped when it is
 * not, until only the stop bit is left. Then TOP, then the marked tags.
 * Clobbers RAX, RCX, RDX, RSI and the flags.
 */
static size_t emit_settle(X86pEmit *e) {
  const size_t entry = x86p_emit_here(e);
  X86pEmitSite done;
  X86pEmitSite clean;
  X86pEmitSite next;
  X86pEmitSite same;
  X86pEmitSite full;
  X86pEmitSite stored;
  size_t loop;

  x86p_emit_mov_r32_r32(e, kX64Rdx, kX64Rcx);
  x86p_emit_mov_r32_r32(e, kX64Rsi, kX64Rcx);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rsi, WORD_MIRROR_MASK);
  x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rcx, WORD_TOP_SHIFT);
  loop = x86p_emit_here(e);
  x86p_emit_alu_r32_imm32(e, kX64Cmp, kX64Rsi, 1u);
  done = x86p_emit_jcc_rel32(e, (unsigned)kX86pCondBE);
  x86p_emit_test_r32_imm32(e, kX64Rsi, 1u);
  clean = x86p_emit_jcc_rel32(e, (unsigned)kX86pCondZ);
  x86p_emit_mov_r32_r32(e, kX64Rax, X87_TOP_REG);
  x86p_emit_alu_r32_r32(e, kX64Add, kX64Rax, kX64Rcx);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, 7u);
  x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rax, 4u);
  x86p_emit_alu_r64_r64(e, kX64Add, kX64Rax, CPU_REG);
  fstp_ext80(e, kX64Rax);
  next = x86p_emit_jmp_rel32(e);
  x86p_emit_bind(e, clean);
  host_pop(e);
  x86p_emit_bind(e, next);
  x86p_emit_alu_r32_imm32(e, kX64Add, kX64Rcx, 1u);
  x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rsi, 1u);
  x86p_emit_bind_to(e, x86p_emit_jmp_rel32(e), loop);
  x86p_emit_bind(e, done);

  x86p_emit_mov_r32_r32(e, kX64Rax, kX64Rdx);
  x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rax, WORD_TOP_SHIFT);
  x86p_emit_alu_r32_r32(e, kX64Add, kX64Rax, X87_TOP_REG);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, 7u);
  x86p_emit_store8_reg(e, CPU_REG, top_off(), kX64Rax);

  /* ECX walks the registers from the base, EDX the two masks with it. */
  x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rdx, WORD_CHANGED_SHIFT);
  x86p_emit_mov_r32_r32(e, kX64Rcx, X87_TOP_REG);
  x86p_emit_mov_r32_imm32(e, kX64Rsi, X86P_X87_REGS);
  loop = x86p_emit_here(e);
  x86p_emit_test_r32_imm32(e, kX64Rdx, 1u);
  same = x86p_emit_jcc_rel32(e, (unsigned)kX86pCondZ);
  x86p_emit_mov_r32_r32(e, kX64Rax, kX64Rcx);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, 7u);
  x86p_emit_alu_r64_r64(e, kX64Add, kX64Rax, CPU_REG);
  x86p_emit_test_r32_imm32(e, kX64Rdx, 1u << (WORD_FULL_SHIFT - WORD_CHANGED_SHIFT));
  full = x86p_emit_jcc_rel32(e, (unsigned)kX86pCondNZ);
  x86p_emit_store8_imm(e, kX64Rax, tag0_off(), (uint8_t)kX86pX87TagEmpty);
  stored = x86p_emit_jmp_rel32(e);
  x86p_emit_bind(e, full);
  x86p_emit_store8_imm(e, kX64Rax, tag0_off(), (uint8_t)kX86pX87TagValid);
  x86p_emit_bind(e, stored);
  x86p_emit_bind(e, same);
  x86p_emit_alu_r32_imm32(e, kX64Add, kX64Rcx, 1u);
  x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rdx, 1u);
  x86p_emit_alu_r32_imm32(e, kX64Sub, kX64Rsi, 1u);
  x86p_emit_bind_to(e, x86p_emit_jcc_rel32(e, (unsigned)kX86pCondNZ), loop);
  x86p_emit_ret(e);
  return entry;
}

/* The loader: the registers below base + EAX pushed, the highest first, ECX of
   them, so that the last is host ST(0). Clobbers EAX, ECX and the flags. */
static size_t emit_loader(X86pEmit *e) {
  const size_t entry = x86p_emit_here(e);
  size_t loop;
  x86p_emit_alu_r32_r32(e, kX64Add, kX64Rax, X87_TOP_REG);
  loop = x86p_emit_here(e);
  x86p_emit_alu_r32_imm32(e, kX64Sub, kX64Rax, 1u);
  x86p_emit_alu_r32_imm32(e, kX64And, kX64Rax, 7u);
  x86p_emit_shift_r32_imm8(e, kX64Shl, kX64Rax, 4u);
  x86p_emit_alu_r64_r64(e, kX64Add, kX64Rax, CPU_REG);
  x86p_emit_x87_m(e, 0xDBu, 5u, kX64Rax, x87_reg_disp()); /* fld tbyte */
  x86p_emit_alu_r64_r64(e, kX64Sub, kX64Rax, CPU_REG);
  x86p_emit_shift_r32_imm8(e, kX64Shr, kX64Rax, 4u);
  x86p_emit_alu_r32_imm32(e, kX64Sub, kX64Rcx, 1u);
  x86p_emit_bind_to(e, x86p_emit_jcc_rel32(e, (unsigned)kX86pCondNZ), loop);
  x86p_emit_ret(e);
  return entry;
}

static void bind_all(X86pEmit *e, const X86pEmitSite *sites, unsigned count, size_t target) {
  unsigned i;
  for (i = 0; i < count; i++) {
    x86p_emit_bind_to(e, sites[i], target);
  }
}
#endif /* X87_INLINE_HOST */

#if !X87_INLINE_HOST
uint32_t x87_track_word(const BlockCtx *c) {
  (void)c;
  return 0u;
}

void x87_settle(BlockCtx *c, uint32_t word) {
  (void)c;
  (void)word;
}

void x87_load_top(BlockCtx *c) {
  x86p_emit_load8_zx(c->e, kX64Rax, CPU_REG, (int32_t)(offsetof(X86pCpu, x87) + offsetof(X86pX87, top)));
  x86p_emit_alu_r32_imm32(c->e, kX64And, kX64Rax, 7u);
}
#endif

void x87_cache_flush(BlockCtx *c) {
#if X87_INLINE_HOST
  X87Track *t = &c->x87;
  const uint32_t word = x87_track_word(c);
  const unsigned changed = changed_tags(t);
  unsigned k;
  if (!word) {
    return;
  }
  if (__builtin_popcount(t->dirty) > INLINE_STORES || __builtin_popcount(changed) > INLINE_STORES) {
    x87_settle(c, word);
    t->depth = 0u;
    t->dirty = 0u;
  } else {
    const unsigned top = t->top;
    write_values(c);
    t->top = top;
    if (t->top != t->mem_top) {
      emit_phys(c->e, t->top);
      x86p_emit_store8_reg(c->e, CPU_REG, top_off(), kX64Rax);
    }
    for (k = 0; k < X86P_X87_REGS; k++) {
      if (changed & (1u << k)) {
        emit_tag(c->e, k, (t->full >> k) & 1u);
      }
    }
  }
  record_settled(t);
#else
  (void)c;
#endif
}

int x87_insn_keeps_mirror(const X86pInsn *insn) {
  X86pHostAlu host;
  X86pFlagKind kind;
  int writes_dest;
  switch (insn->op) {
  case kX86pInsnX87:
  case kX86pInsnMov:
  case kX86pInsnMovzx:
  case kX86pInsnMovsx:
  case kX86pInsnLea:
  case kX86pInsnNop:
  case kX86pInsnPush:
  case kX86pInsnPop:
  case kX86pInsnXchg:
  case kX86pInsnCdq:
  case kX86pInsnCwde:
  case kX86pInsnBswap:
  case kX86pInsnLeave:
  case kX86pInsnAluUnary:
    return 1;
  case kX86pInsnAlu:
    return inline_alu_shape(insn->alu, &host, &kind, &writes_dest) || x86p_alu_is_shift(insn->alu);
  case kX86pInsnSimd:
    /* MMX registers are the x87 registers, and EMMS empties them. */
    return simd_bits_is_emittable(insn) && insn->simd != kX86pSimdEmms && insn->operand[0].kind != kX86pOperandMmx &&
           insn->operand[1].kind != kX86pOperandMmx;
  default:
    return 0;
  }
}

void x87_cache_before(BlockCtx *c, const X86pInsn *insn, int keeps_mirror) {
  if (c->x87_open && !c->x87_kept) {
    c->x87.live = 0; /* an x87 instruction's helper ran */
  }
  c->x87_open = insn->op == (uint8_t)kX86pInsnX87;
  c->x87_kept = 0;
  if (!keeps_mirror) {
    const size_t start = c->e->len;
    x87_cache_flush(c);
    if (c->e->len - start > X87_FLUSH_BYTES) {
      c->e->overflow = 1; /* past what the translator reserved: refuse the block */
    }
    if (insn->op == (uint8_t)kX86pInsnSimd) {
      c->x87.live = 0; /* MMX and EMMS write the tags and TOP */
    }
  }
}

void x87_cache_emit_routines(BlockCtx *c) {
#if X87_INLINE_HOST
  X86pEmit *e = c->e;
  if (c->nx87_leaves) {
    bind_all(e, c->x87_leaves, c->nx87_leaves, x86p_emit_here(e));
    emit_epilogue_from(e, FAULTPC_REG, kX86pJitExitBlockEnd);
  }
  if (c->nx87_loads) {
    bind_all(e, c->x87_loads, c->nx87_loads, emit_loader(e));
  }
  if (c->nx87_settles) {
    bind_all(e, c->x87_settles, c->nx87_settles, emit_settle(e));
  }
#else
  (void)c;
#endif
}
