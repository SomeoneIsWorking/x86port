/*
 * slice_replay.h -- the replay of recorded slices (slice_file.h) as a library,
 * so that a port can run it with its own native functions in place of guest
 * ones and see each slice end as the guest's own code ended it.
 */
#ifndef X86PORT_SLICE_REPLAY_H
#define X86PORT_SLICE_REPLAY_H

#include "cpu.h"
#include "jit_x64.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A port's native functions; `-g` replays without them. */
typedef struct X86pSliceNatives {
  /* The function in place of the guest one at `target`, or NULL (X86pJitLeafResolveFn). */
  X86pJitLeafResolveFn leaf;
  /* Before anything runs: guest address 0 lies at `memory`, and `host_leaf` answers a call to the host function at
     EIP from the recording, for a native function that makes one. */
  void (*begin)(uint8_t *memory, X86pJitLeafFn host_leaf, void *user);
  /* Each time a slice's memory was put back: what the port changes in the guest's code. May be NULL. */
  void (*patch)(uint8_t *memory, void *user);
  void *user;
} X86pSliceNatives;

/* An interpreter for `-i`: one guest instruction, 0 with a reason when it cannot. */
typedef int (*X86pSliceStepFn)(X86pCpu *cpu, const X86pMem *mem, char *reason, uint32_t reason_bytes);

/* The command line of slice_replay.c; `natives` and `step` may be NULL. Returns the exit code. */
int x86p_slice_replay(int argc, char **argv, const X86pSliceNatives *natives, X86pSliceStepFn step);

#ifdef __cplusplus
}
#endif

#endif /* X86PORT_SLICE_REPLAY_H */
