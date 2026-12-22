/*
 * jit_x64_harness -- the executable scaffolding x64 JIT differential tests
 * share: a guest mapping that ends on an unreadable page, and one code region
 * translated into and published from.
 *
 * Test-only. Each test keeps its own programs, oracles and comparisons.
 */
#ifndef X86PORT_TESTS_JIT_X64_HARNESS_H
#define X86PORT_TESTS_JIT_X64_HARNESS_H

#include "cpu.h"
#include "jit_x64.h"

#include <stddef.h>
#include <stdint.h>

#define GUEST_BASE 0x00010000u
#define GUEST_SIZE 4096u

/* GUEST_SIZE bytes whose last byte is followed by an unreadable page. Exits
   the process with a FATAL line if the platform cannot provide one. */
uint8_t *jit_x64_harness_guest_init(void);
X86pMem jit_x64_harness_mem(uint8_t *guest);

/* One page whose host address is below 4 GiB and is followed by an unreadable
   page, so guest memory can be mapped with host 0 and lo 0 -- the identity
   mapping a product that places guest memory at its own addresses uses. NULL
   (with a SKIP line naming why) on a host that reserves the low 4 GiB. */
uint8_t *jit_x64_harness_identity_page(size_t *page_size);

/* One writable code region at a time; NULL (with a REFUSED line) if the host
   refuses executable memory. */
void *jit_x64_harness_code_alloc(size_t n);
void jit_x64_harness_code_free(void *code, size_t n);

/* What later translations are told of the unit's arithmetic mode
   (X86pJitTranslateEnv.x87_double); 0 until set. */
void jit_x64_harness_set_x87_double(int on);

/* Translate at `eip` into the active region and publish it executable. */
X86pJitStatus jit_x64_harness_translate(const X86pMem *mem,
                                        uint32_t eip,
                                        void *code,
                                        size_t code_cap,
                                        X86pJitBlock *block,
                                        char *reason,
                                        unsigned reason_len);

/* The same with the engine's chain, as an engine translates; NULL is the form above. */
X86pJitStatus jit_x64_harness_translate_chained(const X86pMem *mem,
                                                uint32_t eip,
                                                void *code,
                                                size_t code_cap,
                                                X86pJitChain *chain,
                                                X86pJitBlock *block,
                                                char *reason,
                                                unsigned reason_len);

/*
 * `exit`, what the block `first` translated at `start` returned with, or what
 * the rest of it does. A guard on the x87 stack that fails runs its
 * instruction's helper and leaves the block at the next one
 * (jit_x64_x87_mirror.h), so a comparison with `oracle`, which ran the whole
 * block, first runs what is left of it, translated into the active region. A
 * block that ran to its end is recognised by its state, unless the oracle
 * stopped at an instruction the block has yet to reach (`oracle_stopped`).
 */
X86pJitExit jit_x64_harness_finish(const X86pMem *mem,
                                   uint32_t start,
                                   const X86pJitBlock *first,
                                   const X86pCpu *oracle,
                                   int oracle_stopped,
                                   X86pCpu *cpu,
                                   void *code,
                                   size_t code_cap,
                                   X86pJitExit exit);

#endif /* X86PORT_TESTS_JIT_X64_HARNESS_H */
