/*
 * jit_x64_mem.c -- guest memory operands in emitted code: the address the guest
 * computes, the bounds check against the block's mapping, the host pointer,
 * and the fault sites that check leaves for the block's stubs.
 */
#include "jit_x64_gpr.h"
#include "jit_x64_internal.h"
#include "jit_x64_x87_mirror.h"

#include "cond.h"

#include <stddef.h>
#include <stdint.h>

/*
 * THE MAPPING IS BAKED IN AS CONSTANTS, and that is a contract, not an
 * oversight.
 *
 * A block embeds the host base, guest low address, and size of the X86pMem it
 * was translated against, so an access is a bounds check and an add rather than
 * a call. The cost is that a block is only valid for the
 * mapping it was translated against: if the guest memory is remapped, moved, or
 * resized, every block must be discarded. The block cache's flush is that
 * mechanism. A caller that remaps without flushing gets a block reading freed
 * host memory, so this is stated here and in the header rather than left to be
 * discovered.
 */

/*
 * Emit: EA_REG = base + index*scale + disp, as the guest computes it.
 *
 * 32-bit throughout, so the wrap at 4 GB is the guest's wrap. Widening any part
 * of this to 64 bits would make an address that the guest wraps address
 * something real instead.
 */
/*
 * base + index*scale + disp, WITHOUT the segment base.
 *
 * Separate from emit_effective_address because LEA computes exactly this and
 * no more: it produces the OFFSET, not the linear address, so a LEA that added
 * the FS base would hand the guest a pointer it never asked for. Two named
 * functions rather than a flag, because a flag at a call site is a thing to
 * get the wrong way round.
 */
static unsigned scale_shift(uint8_t scale) {
  switch (scale) {
  case 2:
    return 1u;
  case 4:
    return 2u;
  case 8:
    return 3u;
  default:
    return 0u;
  }
}

/* A low-byte index register (index_low_byte) is masked to eight bits before
   it is scaled, which no host addressing form does: it is summed in steps. */
static void emit_address_steps(BlockCtx *c, const X86pOperand *o) {
  X86pEmit *e = c->e;
  if (o->base >= 0) {
    gpr_load(c, EA_REG, o->base, 4);
  } else {
    x86p_emit_mov_r32_imm32(e, EA_REG, 0u);
  }
  const unsigned shift = scale_shift(o->scale);
  gpr_load(c, ADDR_TMP, o->index, 4);
  x86p_emit_alu_r32_imm32(e, kX64And, ADDR_TMP, 0xFFu);
  if (shift) {
    x86p_emit_shift_r32_imm8(e, kX64Shl, ADDR_TMP, (uint8_t)shift);
  }
  x86p_emit_alu_r32_r32(e, kX64Add, EA_REG, ADDR_TMP);
  if (o->disp != 0) {
    x86p_emit_alu_r32_imm32(e, kX64Add, EA_REG, (uint32_t)o->disp);
  }
}

/* One 32-bit lea from the registers where they are -- cached, or loaded into
   EA_REG and ADDR_TMP -- which sums, scales and wraps as the guest does. */
static void emit_address_into(BlockCtx *c, const X86pOperand *o, X86pHostReg to) {
  X86pEmit *e = c->e;
  if (o->index >= 0 && o->index_low_byte) {
    emit_address_steps(c, o);
    if (to != EA_REG) {
      x86p_emit_mov_r32_r32(e, to, EA_REG);
    }
    return;
  }
  X86pHostMem m = x86p_host_mem(EA_REG, (int32_t)o->disp);
  m.based = 0u;
  if (o->base >= 0) {
    m.base = gpr_source(c, o->base, EA_REG);
    m.based = 1u;
  }
  if (o->index >= 0) {
    m.index = gpr_source(c, o->index, ADDR_TMP);
    m.indexed = 1u;
    m.scale = (uint8_t)scale_shift(o->scale);
  }
  if (!m.based && !m.indexed) {
    x86p_emit_mov_r32_imm32(e, to, (uint32_t)o->disp);
  } else if (m.based && !m.indexed && m.disp == 0) {
    if (m.base != to) {
      x86p_emit_mov_r32_r32(e, to, m.base);
    }
  } else {
    x86p_emit_lea32_m(e, to, m);
  }
}

void emit_address_parts(BlockCtx *c, const X86pOperand *o) {
  emit_address_into(c, o, EA_REG);
}

void emit_address_to_gpr(BlockCtx *c, const X86pOperand *o, int reg) {
  const X86pHostReg to = gpr_target(c, reg, EA_REG);
  emit_address_into(c, o, to);
  gpr_store(c, reg, to, 4);
}

/*
 * The linear address an ACCESS uses: the offset plus the segment base.
 *
 * Only FS and GS have one -- see cpu.h on why the flat model is a contract --
 * and which segment an operand uses is resolved by the decoder, so this costs
 * nothing at all for the other four rather than a load and an add on every
 * memory access in the program.
 */
void emit_effective_address(BlockCtx *c, const X86pOperand *o) {
  X86pEmit *e = c->e;
  emit_address_parts(c, o);
  if (o->seg == (uint8_t)kX86pSegFs) {
    x86p_emit_alu_r32_mem(e, kX64Add, EA_REG, CPU_REG, (int32_t)offsetof(X86pCpu, fs_base));
  } else if (o->seg == (uint8_t)kX86pSegGs) {
    x86p_emit_alu_r32_mem(e, kX64Add, EA_REG, CPU_REG, (int32_t)offsetof(X86pCpu, gs_base));
  }
}

/* The guest address is the host address: no offset to subtract, no base to
   add. */
static int plan_is_identity(const MemPlan *plan) {
  return plan->lo == 0u && plan->host == 0u;
}

/* The register holding the offset into the mapping, EA - lo. With lo 0 that
   is the address itself, zero-extended by the 32-bit write that formed it,
   so no copy is made. */
static X86pHostReg plan_offset_reg(const MemPlan *plan) {
  return plan->lo == 0u ? EA_REG : ADDR_TMP;
}

/*
 * Bounds-check EA_REG and leave the host address in HOSTPTR_REG.
 *
 * ONE unsigned compare covers both ends: (addr - lo) as unsigned is huge when
 * addr is below lo, so `ja` catches underflow and overflow together. Writing
 * two signed comparisons instead is the classic way to let a negative offset
 * through.
 *
 * The check is against size - w, so an access that STARTS inside the mapping
 * and runs off the end is refused rather than truncated -- the same rule
 * x86p_mem_read enforces.
 *
 * An identity mapping (lo 0, host 0) compares EA_REG itself: the offset is
 * the address, and emit_host_pointer reads it from there.
 *
 * A span covering the whole space with a guard above it (X86pMem.guard_above)
 * needs no check for an access the guard is wide enough to catch: no address
 * lies outside the span, and the only overrun lands on the guard. The host VM
 * faults it, as it faults every unmapped page inside the span.
 *
 * The failing branch is bound to the fault stub with `insn_eip`.
 */
int plan_is_guarded(const MemPlan *plan, int w) {
  return plan->lo == 0u && plan->size == UINT32_MAX && (uint32_t)w <= plan->guard_above;
}

int plan_defers_writes(const MemPlan *plan) {
  /* Sixteen bytes: the widest access any lowering makes. */
  return plan->lo == 0u && plan->size == UINT32_MAX && plan->guard_above >= 16u;
}

static X86pEmitSite emit_bounds_compare(X86pEmit *e, const MemPlan *plan, int w) {
  const X86pHostReg offset = plan_offset_reg(plan);
  if (offset == ADDR_TMP) {
    x86p_emit_mov_r32_r32(e, ADDR_TMP, EA_REG);
    x86p_emit_alu_r32_imm32(e, kX64Sub, ADDR_TMP, plan->lo);
  }
  /*
   * A mapping narrower than the access has NO in-bounds address, so the check
   * becomes unconditional rather than arithmetic. Subtracting w from a smaller
   * size underflows to about four billion and would admit every address --
   * and w reaches 16 for an SSE access, so refusing to translate against a
   * mapping under one dword did not prevent it, it only moved it.
   */
  if (plan->size < (uint32_t)w) {
    return x86p_emit_jmp_rel32(e);
  }
  x86p_emit_alu_r32_imm32(e, kX64Cmp, offset, plan->size - (uint32_t)w);
  return x86p_emit_jcc_rel32(e, (unsigned)kX86pCondA);
}

void emit_bounds_check(BlockCtx *c, int w, uint32_t insn_eip) {
  if (plan_is_guarded(&c->plan, w)) {
    return;
  }
  note_fault(c, emit_bounds_compare(c->e, &c->plan, w), insn_eip);
}

void emit_membase(BlockCtx *c) {
  if (plan_is_identity(&c->plan) || c->plan.host <= (uint64_t)INT32_MAX) {
    return;
  }
  if (!c->membase_live || c->membase_epoch != block_flow_epoch(c->e)) {
    x86p_emit_mov_r64_imm64(c->e, MEMBASE_REG, c->plan.host);
    c->membase_live = 1;
    c->membase_epoch = block_flow_epoch(c->e);
  }
}

/* The host operand for the offset into the mapping in `offset` (EA - lo, a
   zero-extended 32-bit value). An identity mapping's offset IS the host
   address. A base below 2 GB is a sign-extended disp32. A base above that is
   held in MEMBASE_REG (jit_x64_internal.h, THE MAPPING BASE REGISTER), loaded
   when the block's flow has not loaded it since the last call or bound jump. */
static X86pHostMem host_operand(BlockCtx *c, X86pHostReg offset) {
  const MemPlan *plan = &c->plan;
  if (plan_is_identity(plan)) {
    return x86p_host_mem(offset, 0);
  }
  if (plan->host <= (uint64_t)INT32_MAX) {
    return x86p_host_mem(offset, (int32_t)plan->host);
  }
  emit_membase(c);
  return x86p_host_mem_index(MEMBASE_REG, offset, 0);
}

/* HOSTPTR_REG = host + (EA - lo), for a form that needs the address in a
   register: one lea of the host operand, or for an identity mapping a 32-bit
   move, which zero-extends. */
void emit_host_pointer(BlockCtx *c) {
  if (plan_is_identity(&c->plan)) {
    x86p_emit_mov_r32_r32(c->e, HOSTPTR_REG, EA_REG);
    return;
  }
  x86p_emit_lea64_m(c->e, HOSTPTR_REG, host_operand(c, plan_offset_reg(&c->plan)));
}

X86pHostMem emit_guarded_operand(BlockCtx *c, X86pHostReg address) {
  return host_operand(c, address);
}

X86pHostMem emit_host_operand(BlockCtx *c) {
  return host_operand(c, plan_offset_reg(&c->plan));
}

void note_fault(BlockCtx *c, X86pEmitSite site, uint32_t eip) {
  if (c->nfaults < sizeof c->faults / sizeof c->faults[0]) {
    const uint32_t x87 = x87_track_word(c);
    if (c->nfaults == 0u || c->fault_eips[c->nfaults - 1u] != eip || c->fault_x87[c->nfaults - 1u] != x87) {
      c->fault_tail_bytes += FAULT_TRAMPOLINE_BYTES + (x87 ? X87_SETTLE_BYTES : 0u);
    }
    c->fault_x87[c->nfaults] = x87;
    c->fault_eips[c->nfaults] = eip;
    c->faults[c->nfaults++] = site;
    return;
  }
  /* More fault sites than the block can hold. The site is real and now cannot
     be bound, so the buffer is poisoned and the block discarded -- never left
     with a jump to an arbitrary offset. */
  c->e->overflow = 1;
}

void note_divide_fault(BlockCtx *c, X86pEmitSite site) {
  if (c->ndivide_faults < sizeof c->divide_faults / sizeof c->divide_faults[0]) {
    c->divide_faults[c->ndivide_faults++] = site;
    return;
  }
  c->e->overflow = 1;
}

/* The operand as the host's own addressing, forming no address first: one
   guest register and a displacement the edge guard covers, or a constant
   address. Only where no access is checked; a mapping based below 2 GB adds
   its base to the displacement, which must still fit. */
static int emit_direct_operand(BlockCtx *c, const X86pOperand *o, int w, X86pHostMem *m) {
  const MemPlan *plan = &c->plan;
  const int64_t disp = (int32_t)o->disp;
  if (!plan_is_guarded(plan, w) || o->index >= 0 || o->seg == (uint8_t)kX86pSegFs || o->seg == (uint8_t)kX86pSegGs) {
    return 0;
  }
  if (o->base < 0) {
    if (plan->host <= (uint64_t)INT32_MAX || disp < 0) {
      return 0;
    }
    /* The base register alone, and the address its displacement. */
    *m = host_operand(c, EA_REG);
    m->indexed = 0u;
    m->disp = (int32_t)disp;
    return 1;
  }
  if (disp != 0 && ((disp < 0 ? -disp : disp) + w > (int64_t)plan->edge_guard ||
                    (plan->host <= (uint64_t)INT32_MAX && (int64_t)plan->host + disp > INT32_MAX))) {
    return 0;
  }
  *m = x86p_host_mem_offset(host_operand(c, gpr_source(c, o->base, EA_REG)), (int32_t)disp);
  return 1;
}

X86pHostMem emit_mem_operand_w(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip, int w) {
  X86pHostMem direct;
  if (emit_direct_operand(c, o, w, &direct)) {
    return direct;
  }
  emit_effective_address(c, o);
  emit_bounds_check(c, w, insn_eip);
  return host_operand(c, plan_offset_reg(&c->plan));
}

/* Leave HOSTPTR_REG pointing at the guest operand, or jump to the fault stub. */
/* The width is the ACCESS width, not a constant: a two-byte access ending one
   byte past the mapping must be refused, and a check hard-coded to 4 would
   refuse a legal one-byte access at the last address instead. */
void emit_mem_prepare_w(BlockCtx *c, const X86pOperand *o, uint32_t insn_eip, int w) {
  X86pHostMem direct;
  if (emit_direct_operand(c, o, w, &direct)) {
    x86p_emit_lea64_m(c->e, HOSTPTR_REG, direct);
    return;
  }
  emit_effective_address(c, o);
  emit_bounds_check(c, w, insn_eip);
  emit_host_pointer(c);
}
