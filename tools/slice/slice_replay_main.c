/* slice_replay_main.c -- the replay (slice_replay.c) of the guest's own code, with the test oracle for `-i`. */
#include "exec.h"
#include "slice_replay.h"

#include <stdio.h>

static X86pDecodeCache cache;

static int step(X86pCpu *cpu, const X86pMem *mem, char *reason, uint32_t reason_bytes) {
  X86pStepReport report;
  if (x86p_step_cached(cpu, mem, &cache, &report) == kX86pStepOk) {
    return 1;
  }
  (void)snprintf(
      reason, reason_bytes, "%s (%s)", x86p_step_status_name((X86pStepStatus)report.status), report.mnemonic);
  return 0;
}

int main(int argc, char **argv) {
  x86p_decode_cache_reset(&cache);
  return x86p_slice_replay(argc, argv, NULL, step);
}
