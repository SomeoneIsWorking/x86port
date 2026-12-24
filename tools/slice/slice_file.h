/*
 * slice_file.h -- a recorded slice of one guest thread: what slice_recorder
 * writes and slice_replay runs without the game.
 *
 * The file is these parts in order, in the host's byte order:
 *
 *   X86pSliceHeader
 *   X86pSliceCpu                 the thread as the slice begins
 *   pages x X86pSlicePage        every page the slice touches, as it was then
 *   calls x X86pSliceCall        each host call it makes, with
 *     writes x X86pSliceWrite    and `bytes` rounded up to 4
 *   X86pSliceCpu                 the thread as the slice ends
 *   finals x X86pSlicePage       every page it changed, as the slice ends
 *
 * It ends on entering the host call at the end state's EIP, which is not among
 * the calls. A file holds a game's code and data: it never enters a repository.
 */
#ifndef X86PORT_SLICE_FILE_H
#define X86PORT_SLICE_FILE_H

#include "cpu.h"
#include "x87_state.h"

#include <stdint.h>

#define X86P_SLICE_MAGIC 0x6c733678u /* "x6sl" */
#define X86P_SLICE_VERSION 2u
#define X86P_SLICE_PAGE 4096u

typedef struct X86pSliceHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t thread;
  uint32_t pages;
  uint32_t calls;
  uint32_t finals;
  uint32_t reserved[2];
} X86pSliceHeader;

/* X86pCpu without what differs between hosts: its layout follows the host's long double. */
typedef struct X86pSliceCpu {
  uint32_t reg[kX86pRegCount];
  uint32_t eip;
  uint32_t flags_a;
  uint32_t flags_b;
  uint32_t flags_r;
  uint8_t flags_kind;
  uint8_t flags_width;
  uint8_t flags_carry_in;
  uint8_t df;
  uint16_t seg[kX86pSegRegCount];
  uint32_t fs_base;
  uint32_t gs_base;
  uint32_t mxcsr;
  uint32_t user_system_flags;
  uint8_t xmm[8][16];
  uint8_t x87[X86P_X87_STATE_BYTES]; /* as FSAVE writes it */
} X86pSliceCpu;

/* 0 when the x87 state cannot be written. */
int x86p_slice_cpu_save(X86pSliceCpu *out, const X86pCpu *cpu);
int x86p_slice_cpu_load(X86pCpu *out, const X86pSliceCpu *in);

typedef struct X86pSlicePage {
  uint32_t address;
  uint8_t bytes[X86P_SLICE_PAGE];
} X86pSlicePage;

typedef struct X86pSliceCall {
  uint32_t eip;                /* the host function, a thunk or an overridden guest one */
  uint32_t leaf;               /* the port calls it in place (X86pJitLeafFn) */
  uint32_t reg[kX86pRegCount]; /* as it returned */
  uint32_t return_eip;
  uint32_t writes;
} X86pSliceCall;

typedef struct X86pSliceWrite {
  uint32_t address;
  uint32_t bytes;
} X86pSliceWrite;

#endif /* X86PORT_SLICE_FILE_H */
