/*
 * slice_recorder.h -- records a slice of a running game's thread, to be
 * replayed without the game (slice_file.h). A maintainer's tool: a consumer
 * links it into a diagnostic build path, and nothing in x86port uses it.
 *
 * x86p_slice_begin forks. The parent goes on unharmed. In the child the calling
 * thread is alone with a frozen copy of the game: it goes on running guest code
 * through the same JIT while every guest page is inaccessible until touched, so
 * the recorder keeps each one as it was and nothing else. The consumer brackets
 * every host call the thread makes; the recorder notes the registers it returned
 * and the guest memory it changed.
 *
 * The child cannot do everything the game does: other threads and the GPU are
 * gone. A host call that hangs or crashes ends the slice as it was before that
 * call, which is a good slice, only shorter. The consumer answers the calls that
 * would surely fail (drawing) itself.
 *
 * Linux and Android with 4 KiB pages.
 */
#ifndef X86PORT_SLICE_RECORDER_H
#define X86PORT_SLICE_RECORDER_H

#include "cpu.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct X86pSliceRequest {
  const X86pMem *mem; /* contiguous, from guest 0 */
  const char *path;   /* the file the child writes */
  uint32_t thread;    /* noted in the file */
  uint32_t calls;     /* host calls after which the slice ends */
  /* Whether the guest page at `address` can be accessed. */
  int (*accessible)(uint32_t address, void *user);
  void *user;
} X86pSliceRequest;

/* 1 in the child, which records from here on; 0 in the parent; -1, with errno,
 * when there is no child. Called between blocks; the child's caller then goes on
 * in a new engine, because the old one's code memory is shared with the game and
 * the code the slice runs must be read again to be kept. */
int x86p_slice_begin(const X86pSliceRequest *request, const X86pCpu *cpu);

/* The thread is about to make the host call at cpu->eip. Does not return when
   the slice has its number of calls. */
void x86p_slice_call_begin(const X86pCpu *cpu);
/* It returned to the guest; `leaf` as in X86pSliceCall. */
void x86p_slice_call_end(const X86pCpu *cpu, int leaf);
/* The call just begun cannot be recorded: ends the slice before it. */
_Noreturn void x86p_slice_stop(void);

#ifdef __cplusplus
}
#endif

#endif /* X86PORT_SLICE_RECORDER_H */
