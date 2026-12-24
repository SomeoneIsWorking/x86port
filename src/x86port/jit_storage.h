#ifndef X86PORT_JIT_STORAGE_H
#define X86PORT_JIT_STORAGE_H

#include "jit_x64.h"

/* Published block lifetime, independent of whether publication protects code
 * pages or instantiates a WebAssembly module. The engine must remove cache
 * references before resetting or invalidating this owner. */
typedef struct X86pJitStorage X86pJitStorage;

const char *x86p_jit_storage_mechanism(void);
size_t x86p_jit_storage_min_capacity(void);
/*
 * `capacity` bounds the BYTES of live translated code; `max_blocks` bounds how
 * many translations may be live at once. On a machine-code host the second is
 * implied by the first, because blocks share one region and are reclaimed in
 * bulk. On the WebAssembly host they are separate resources -- each block is
 * its own module with its own fixed cost in the engine -- and leaving the
 * block cap implicit is what let a caller's cache be eight times larger than
 * the storage behind it.
 */
X86pJitStorage *x86p_jit_storage_create(size_t capacity, size_t max_blocks, char *reason, unsigned reason_len);
void x86p_jit_storage_destroy(X86pJitStorage *storage);
/*
 * Whether another block fits, and when it does not, WHICH limit said so.
 *
 * One boolean cannot answer the question a stalled run actually asks. A run
 * evicting steadily while holding 21 MB of a 512 MB budget with 262,144 free
 * block records was refused by something, and with only a yes/no there is no
 * way to find out which of the three limits it was.
 */
typedef enum X86pJitStorageRoom {
  kX86pJitStorageRoom = 0,     /* another block fits */
  kX86pJitStorageOutOfBytes,   /* the byte budget */
  kX86pJitStorageOutOfSlots,   /* every BLOCK RECORD this storage owns is live */
  kX86pJitStorageAtEngineLimit /* the live-module ceiling the engine has shown */
} X86pJitStorageRoom;
X86pJitStorageRoom x86p_jit_storage_room(const X86pJitStorage *storage);
int x86p_jit_storage_has_room(const X86pJitStorage *storage);
size_t x86p_jit_storage_used(const X86pJitStorage *storage);
/* The two limits this storage was created with, so a report of what it HOLDS
   has the denominators that say which one an eviction hit. */
size_t x86p_jit_storage_capacity(const X86pJitStorage *storage);
unsigned x86p_jit_storage_block_records(const X86pJitStorage *storage);
/* Told for each block an eviction drops, before its exec address can be
   handed out again, so the caller can forget its own record of that block. */
typedef void (*X86pJitStorageDropFn)(void *user, uint32_t lo, uint32_t hi);
/*
 * Free space for another block, in whatever unit this storage actually frees.
 *
 * That unit is NOT always one block: a storage that puts several blocks in one
 * engine module frees nothing until the last of them goes, so dropping one
 * block at a time and giving up when the used figure did not move rewinds the
 * whole cache over and over -- measured in a browser run as 94 full flushes
 * and a working set that collapsed to two blocks. The storage therefore owns
 * the choice of what to drop, and reports how many blocks that cost.
 *
 * Returns 0 when it has nothing left to drop, which means the caller has to
 * rewind the whole cache instead.
 */
unsigned x86p_jit_storage_evict(X86pJitStorage *storage, X86pJitStorageDropFn drop, void *user);
/*
 * How many batches of singly-published blocks this storage has rebuilt as one
 * module, and how many it left alone.
 *
 * Published because the whole point is a number that cannot be seen any other
 * way: a run whose compactions stay at zero is holding one engine module per
 * translated block, which is the shape that hits a browser's module limit, and
 * it looks identical from the outside to a run that is compacting perfectly.
 */
unsigned x86p_jit_storage_compactions(const X86pJitStorage *storage);
unsigned x86p_jit_storage_compaction_refusals(const X86pJitStorage *storage);
/* Exits of compacted blocks that call a block of their own module directly
   (jit_wasm_chain.h, SIBLING CALLS), summed as batches are rebuilt; zero on a
   native storage. */
uint64_t x86p_jit_storage_direct_exits(const X86pJitStorage *storage);
/*
 * How many published blocks are waiting for a batch to fill, and whether this
 * storage has stopped compacting altogether.
 *
 * Both exist because a compaction count that stops rising says only that; it
 * does not say whether the batches stopped filling or the storage gave up, and
 * those are different defects.
 */
unsigned x86p_jit_storage_compaction_pending(const X86pJitStorage *storage);
/* What the last refused gathering said, or "" when none has been refused.
   A refusal counted but never read is a reason nobody ever sees. */
const char *x86p_jit_storage_compaction_refusal_reason(const X86pJitStorage *storage);
int x86p_jit_storage_compaction_stopped(const X86pJitStorage *storage);

/*
 * How many times the WebAssembly engine's refusal put a live-module ceiling in
 * force, and how many of those the storage backed off below and retired.
 *
 * A ceiling is a hypothesis about a limit that cannot be asked for directly,
 * and these two say which kind of host is underneath: equal and rising means
 * refusals that do not survive the back-off, so the arena is paying one
 * refused instantiation for each and carrying on; learned without retiring
 * means a limit that really holds. Zero on a native storage, which has no
 * modules. */
unsigned x86p_jit_storage_ceilings_learned(const X86pJitStorage *storage);
unsigned x86p_jit_storage_ceilings_retired(const X86pJitStorage *storage);
/* Code memory chunks made so far, or 0 where blocks are not machine code. */
size_t x86p_jit_storage_chunks(const X86pJitStorage *storage);

void x86p_jit_storage_reset(X86pJitStorage *storage);
void x86p_jit_storage_invalidate(X86pJitStorage *storage, uint32_t lo, uint32_t hi);
/* Rewrite the instruction word at the executable address `host`: `plain` gives
   the new word, or 0 to refuse. Returns whether it was rewritten. */
int x86p_jit_storage_rewrite(X86pJitStorage *storage, const void *host, uint32_t (*plain)(uint32_t word));
X86pJitStatus x86p_jit_storage_translate(X86pJitStorage *storage,
                                         const X86pMem *mem,
                                         uint32_t eip,
                                         const X86pJitTranslateEnv *env,
                                         X86pJitBlock *block,
                                         char *reason,
                                         unsigned reason_len);

#endif
