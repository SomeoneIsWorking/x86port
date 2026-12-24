/*
 * slice_replay.c -- runs recorded slices of a game's threads through the JIT
 * without the game (slice_file.h), counts what they cost, and checks that each
 * ends exactly as it did in the game.
 *
 *   slice_replay [-n ROUNDS] [-i] [-g] [-b COUNT] SLICE...
 *
 * Every slice runs once in each round, in order, so all of them share the code
 * and the processor's caches as they do in the game; the first round, which
 * translates, is not counted. -i runs the interpreter instead, whose end states
 * say whether a difference is the translation's or the recording's. -b prints
 * the COUNT hottest blocks by host code bytes run; it stops blocks from chaining, so
 * its counts are not the ordinary cost. -g leaves out a port's native functions
 * (slice_replay.h) and runs the guest's own.
 *
 * On Linux it counts the thread's user instructions and cycles with perf
 * events, on macOS the process's with proc_pid_rusage.
 */
#define _GNU_SOURCE
#include "slice_replay.h"

#include "jit_engine.h"
#include "slice_file.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <libproc.h>
#include <sys/resource.h>
#endif
#include <signal.h>
#if defined(__aarch64__) && !defined(__APPLE__)
#include <ucontext.h>
#endif

#define SPAN ((size_t)1 << 32)
#define GUARD ((size_t)0x10000)
#define CODE_BYTES ((size_t)256 << 20)
#define CACHE_BLOCKS ((size_t)1 << 19)
/* A Windows thread's x87 control word: 53-bit precision, every exception masked. */
#define WINDOWS_X87_CONTROL 0x027fu
/* How far below its pointer a stack holds what calls left behind. */
#define STACK_REACH 0x10000u

#define ARGUMENTS 12u
#define POINTED 4u

/* What a call popped, as the guest's own code pushed it: natives must make the call with the same. Of one that points
   to the stack, where a native keeps its own variables, the words there count. */
typedef struct Arguments {
  uint32_t count;
  uint32_t word[ARGUMENTS];
  uint32_t pointed[ARGUMENTS][POINTED];
} Arguments;

typedef struct Call {
  const X86pSliceCall *entry;
  const uint8_t *writes;
  Arguments arguments;
} Call;

typedef struct Slice {
  const char *path;
  uint8_t *file;
  const X86pSliceHeader *header;
  X86pCpu start;
  const X86pSlicePage *pages;
  Call *calls;
  X86pCpu end;
  const X86pSlicePage *finals;
  /* What the counted rounds took. */
  double instructions;
  double cycles;
  double nanoseconds;
} Slice;

typedef struct Counts {
  double instructions;
  double cycles;
  double nanoseconds;
} Counts;

/* Leaves are given only the CPU, so what they answer from is here. */
static struct {
  const Slice *slice;
  uint32_t next;
  uint8_t *guest;
  uint8_t *present;   /* a byte for each guest page some slice holds */
  uint8_t *host_call; /* a byte for each guest address: 1 a host call, 2 a leaf */
  int failed;
  const X86pCpu *cpu;
  const X86pSliceNatives *natives;
  enum { kIgnore, kLearn, kCompare } arguments; /* kLearn runs the guest's own code */
} replay;

_Noreturn static void die(const char *path, const char *why) {
  (void)fprintf(stderr, "slice_replay: %s: %s\n", path, why);
  exit(2);
}

static const uint8_t *take(const uint8_t **at, const uint8_t *end, size_t count, const char *path) {
  const uint8_t *const part = *at;
  if ((size_t)(end - part) < count) {
    die(path, "the file is cut short");
  }
  *at += count;
  return part;
}

static void load(Slice *slice, const char *path) {
  FILE *const file = fopen(path, "rb");
  const uint8_t *at;
  const uint8_t *end;
  long bytes;
  uint32_t i;
  if (!file || fseek(file, 0, SEEK_END) != 0 || (bytes = ftell(file)) < 0 || fseek(file, 0, SEEK_SET) != 0) {
    die(path, "cannot read it");
  }
  slice->path = path;
  slice->file = (uint8_t *)aligned_alloc(64u, ((size_t)bytes + 63u) & ~(size_t)63u);
  if (!slice->file || fread(slice->file, 1u, (size_t)bytes, file) != (size_t)bytes) {
    die(path, "cannot read it");
  }
  (void)fclose(file);
  at = slice->file;
  end = at + bytes;
  slice->header = (const X86pSliceHeader *)take(&at, end, sizeof *slice->header, path);
  if (slice->header->magic != X86P_SLICE_MAGIC || slice->header->version != X86P_SLICE_VERSION) {
    die(path, "not a slice this build can run");
  }
  if (!x86p_slice_cpu_load(&slice->start, (const X86pSliceCpu *)take(&at, end, sizeof(X86pSliceCpu), path))) {
    die(path, "no CPU state");
  }
  slice->pages = (const X86pSlicePage *)take(&at, end, slice->header->pages * sizeof *slice->pages, path);
  slice->calls = (Call *)calloc((size_t)slice->header->calls + 1u, sizeof *slice->calls);
  if (!slice->calls) {
    die(path, "no memory");
  }
  for (i = 0; i < slice->header->calls; i++) {
    uint32_t write;
    slice->calls[i].entry = (const X86pSliceCall *)take(&at, end, sizeof(X86pSliceCall), path);
    slice->calls[i].writes = at;
    replay.host_call[slice->calls[i].entry->eip] = slice->calls[i].entry->leaf ? 2u : 1u;
    for (write = 0; write < slice->calls[i].entry->writes; write++) {
      const X86pSliceWrite *const entry = (const X86pSliceWrite *)take(&at, end, sizeof *entry, path);
      (void)take(&at, end, (entry->bytes + 3u) & ~3u, path);
    }
  }
  if (!x86p_slice_cpu_load(&slice->end, (const X86pSliceCpu *)take(&at, end, sizeof(X86pSliceCpu), path))) {
    die(path, "no CPU state");
  }
  slice->finals = (const X86pSlicePage *)take(&at, end, slice->header->finals * sizeof *slice->finals, path);
  if (!replay.host_call[slice->end.eip]) {
    replay.host_call[slice->end.eip] = 1u;
  }
  for (i = 0; i < slice->header->pages; i++) {
    replay.present[slice->pages[i].address / X86P_SLICE_PAGE] = 1u;
  }
}

static int on_stack(uint32_t address, uint32_t stack) {
  return address - (stack - STACK_REACH) < 2u * STACK_REACH;
}

static Arguments arguments_of(const X86pCpu *cpu, uint32_t count) {
  const uint32_t stack = cpu->reg[kX86pEsp];
  Arguments arguments = {0};
  uint32_t i;
  arguments.count = count;
  memcpy(arguments.word, replay.guest + stack + 4u, arguments.count * sizeof *arguments.word);
  for (i = 0; i < arguments.count; i++) {
    if (on_stack(arguments.word[i], stack)) {
      memcpy(arguments.pointed[i], replay.guest + arguments.word[i], sizeof arguments.pointed[i]);
      arguments.word[i] = 0u;
    }
  }
  return arguments;
}

/* Does the next recorded call; 0 at the slice's end, or when the guest makes another call. */
static int answer(X86pCpu *cpu, int leaf) {
  Call *call;
  const uint8_t *at;
  uint32_t write;
  if (replay.next == replay.slice->header->calls) {
    return 0;
  }
  call = &replay.slice->calls[replay.next];
  if (call->entry->eip != cpu->eip) {
    replay.failed = 1;
    return 0;
  }
  if (replay.arguments == kLearn) {
    /* A call pops its return address and its arguments. */
    const uint32_t popped = (call->entry->reg[kX86pEsp] - cpu->reg[kX86pEsp]) / 4u;
    call->arguments = arguments_of(cpu, popped && popped <= ARGUMENTS + 1u ? popped - 1u : 0u);
  } else if (replay.arguments == kCompare) {
    const Arguments arguments = arguments_of(cpu, call->arguments.count);
    if (memcmp(&arguments, &call->arguments, sizeof arguments) != 0) {
      (void)printf("%s: call %u, to %08x, has other arguments\n", replay.slice->path, replay.next, cpu->eip);
      replay.failed = 1;
    }
  }
  replay.next++;
  memcpy(cpu->reg, call->entry->reg, sizeof cpu->reg);
  at = call->writes;
  for (write = 0; write < call->entry->writes; write++) {
    const X86pSliceWrite *const entry = (const X86pSliceWrite *)at;
    memcpy(replay.guest + entry->address, at + sizeof *entry, entry->bytes);
    at += sizeof *entry + ((entry->bytes + 3u) & ~3u);
  }
  if (!leaf) {
    cpu->eip = call->entry->return_eip;
  }
  return 1;
}

static int answer_leaf(X86pCpu *cpu) {
  return answer(cpu, 1);
}

static X86pJitLeafFn leaf_for(uint32_t target, void *user) {
  (void)user;
  if (replay.natives && replay.arguments != kLearn && !replay.host_call[target]) {
    return replay.natives->leaf(target, replay.natives->user);
  }
  return replay.host_call[target] == 2u ? answer_leaf : NULL;
}

static int stops_at(uint32_t eip, void *user) {
  (void)user;
  return replay.host_call[eip] != 0u;
}

static int intercept(const X86pCpu *cpu, void *user, void *run_user) {
  (void)run_user;
  return stops_at(cpu->eip, user);
}

static X86pJitDispatchResult dispatch(X86pCpu *cpu, void *user, void *run_user) {
  (void)user;
  (void)run_user;
  return answer(cpu, 0) ? kX86pDispatchContinue : kX86pDispatchUnwind;
}

/* No run returns to an address of its own: it ends at a host call. */
static uint32_t run_stop(void *run_user) {
  (void)run_user;
  return UINT32_MAX;
}

static int readable(uint32_t eip, uint32_t bytes, void *user) {
  (void)user;
  return bytes && eip <= UINT32_MAX - bytes && replay.present[eip / X86P_SLICE_PAGE] &&
         replay.present[(eip + bytes - 1u) / X86P_SLICE_PAGE];
}

#if defined(__linux__)
static int open_counter(uint64_t event) {
  struct perf_event_attr attributes;
  memset(&attributes, 0, sizeof attributes);
  attributes.type = PERF_TYPE_HARDWARE;
  attributes.size = sizeof attributes;
  attributes.config = event;
  attributes.exclude_kernel = 1;
  attributes.exclude_hv = 1;
  return (int)syscall(SYS_perf_event_open, &attributes, 0, -1, -1, 0);
}

static double read_counter(int file) {
  uint64_t value = 0;
  return file >= 0 && read(file, &value, sizeof value) == (ssize_t)sizeof value ? (double)value : 0.0;
}
#endif

static Counts now(void) {
  Counts counts = {0};
  struct timespec clock;
#if defined(__linux__)
  static int instructions = -2;
  static int cycles = -2;
  if (instructions == -2) {
    instructions = open_counter(PERF_COUNT_HW_INSTRUCTIONS);
    cycles = open_counter(PERF_COUNT_HW_CPU_CYCLES);
  }
  counts.instructions = read_counter(instructions);
  counts.cycles = read_counter(cycles);
#elif defined(__APPLE__)
  struct rusage_info_v4 usage;
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage) == 0) {
    counts.instructions = (double)usage.ri_instructions;
    counts.cycles = (double)usage.ri_cycles;
  }
#endif
  (void)clock_gettime(CLOCK_MONOTONIC, &clock);
  counts.nanoseconds = (double)clock.tv_sec * 1e9 + (double)clock.tv_nsec;
  return counts;
}

static X86pJitEngine *make_engine(const X86pMem *mem, int blocks) {
  const X86pJitFlagFlow flow = {.readable = readable, .user = NULL};
  char reason[256] = "";
  X86pJitEngine *const engine = x86p_jit_engine_create(mem, CODE_BYTES, CACHE_BLOCKS, reason, sizeof reason);
  if (!engine) {
    die("engine", reason);
  }
  x86p_jit_engine_set_intercept(engine, intercept, NULL);
  x86p_jit_engine_set_boundary(engine, stops_at, NULL);
  x86p_jit_engine_set_dispatch(engine, dispatch, NULL);
  if (!x86p_jit_engine_set_parallel(engine, 1, reason, sizeof reason) ||
      !x86p_jit_engine_set_flag_flow(engine, &flow, reason, sizeof reason) ||
      !x86p_jit_engine_set_host_state(engine, WINDOWS_X87_CONTROL, reason, sizeof reason) ||
      !x86p_jit_engine_set_leaves(engine, leaf_for, NULL, reason, sizeof reason) ||
      !x86p_jit_engine_set_run_stop(engine, run_stop, reason, sizeof reason) ||
      (blocks && !x86p_jit_engine_set_profile(engine, 1, 1u << 18, reason, sizeof reason))) {
    die("engine", reason);
  }
  return engine;
}

/* The guest left the recorded run, or the translation is wrong: where, and end. */
static void on_crash(int number, siginfo_t *info, void *context) {
  const X86pCpu *const cpu = replay.cpu;
  (void)context;
  (void)printf("%s: FAIL, signal %d at guest %08zx, about %08x, after %u of %u calls, the last to %08x\n",
               replay.slice->path,
               number,
               (size_t)((uintptr_t)info->si_addr - (uintptr_t)replay.guest),
               cpu->eip,
               replay.next,
               replay.slice->header->calls,
               replay.next ? replay.slice->calls[replay.next - 1u].entry->eip : 0u);
  (void)fflush(stdout);
  _exit(1);
}

#if defined(__aarch64__) && !defined(__APPLE__)
static X86pJitEngine *running_engine;

/* An ordered access across a 16-byte line, which the engine makes plain. */
static void on_bus_error(int number, siginfo_t *info, void *context) {
  (void)info;
  if (!x86p_jit_engine_fix_misaligned(running_engine,
                                      (const void *)(uintptr_t)((ucontext_t *)context)->uc_mcontext.pc)) {
    (void)signal(number, SIG_DFL);
  }
}
#endif

/* Where the bytes a block runs are counted, by its address. */
static uint32_t *block_bytes;

static void translated(void *user, uint32_t guest_eip, const void *host, size_t host_bytes) {
  (void)user;
  (void)host;
  block_bytes[guest_eip] = (uint32_t)host_bytes;
}

static void run_translated(X86pJitEngine *engine, X86pCpu *cpu) {
  char reason[256] = "";
  X86pJitRunStatus status;
  do {
    status = x86p_jit_engine_run(engine, cpu, NULL, 1u << 16, reason, sizeof reason);
  } while (status == kX86pRunBudget);
  if (status != kX86pRunIntercept) {
    (void)printf(
        "%s: stopped at %08x: %s %s\n", replay.slice->path, cpu->eip, x86p_jit_run_status_name(status), reason);
    replay.failed = 1;
  }
}

static uint64_t run_interpreted(const X86pMem *mem, X86pSliceStepFn step, X86pCpu *cpu) {
  char reason[256] = "";
  uint64_t steps = 0;
  for (;;) {
    if (replay.host_call[cpu->eip]) {
      if (!answer(cpu, 0)) {
        return steps;
      }
      continue;
    }
    if (!step(cpu, mem, reason, sizeof reason)) {
      (void)printf("%s: stopped at %08x: %s\n", replay.slice->path, cpu->eip, reason);
      replay.failed = 1;
      return steps;
    }
    steps++;
  }
}

/* Words that far apart are the same float rounded another way: a slice recorded on another processor's unit. */
#define ROUNDING 16

/* The end state against the recorded one. The lazy flags may be left out where nothing reads them, and a host call
   may use the x87 and vector registers, so only the general registers count; memory shows the rest. Below the
   stack pointer is what calls left behind. Above it a frame may hold such words too, where it has not written its own
   yet: a port's native function leaves others there than the guest's, so with natives those are only counted. What a
   native function wrote wrongly on the stack for its caller shows in what the caller did with it. */
static int check(const Slice *slice, const X86pCpu *cpu) {
  const uint32_t stack = cpu->reg[kX86pEsp];
  unsigned different = 0;
  unsigned rounded = 0;
  unsigned on_stack = 0;
  uint32_t i;
  int reg;
  if (replay.failed || replay.next != slice->header->calls || memcmp(cpu->reg, slice->end.reg, sizeof cpu->reg) != 0 ||
      cpu->eip != slice->end.eip) {
    (void)printf("%s: FAIL after %u of %u calls at %08x, the end is %08x\n",
                 slice->path,
                 replay.next,
                 slice->header->calls,
                 cpu->eip,
                 slice->end.eip);
    for (reg = 0; reg < kX86pRegCount; reg++) {
      if (cpu->reg[reg] != slice->end.reg[reg]) {
        (void)printf("  register %d is %08x, was %08x\n", reg, cpu->reg[reg], slice->end.reg[reg]);
      }
    }
    return 0;
  }
  for (i = 0; i < slice->header->finals; i++) {
    const uint32_t page = slice->finals[i].address;
    uint32_t at;
    for (at = 0; at < X86P_SLICE_PAGE; at += 4u) {
      int32_t is;
      int32_t was;
      int64_t apart;
      memcpy(&is, replay.guest + page + at, sizeof is);
      memcpy(&was, slice->finals[i].bytes + at, sizeof was);
      if (is == was || (page + at < stack && stack - (page + at) < STACK_REACH)) {
        continue;
      }
      apart = (int64_t)is - was;
      if (apart >= -ROUNDING && apart <= ROUNDING) {
        rounded++;
      } else if (replay.natives && page + at >= stack && page + at - stack < STACK_REACH) {
        on_stack++;
      } else if (different++ < 5u) {
        (void)printf("  memory differs at %08x: %08x, was %08x\n", page + at, (uint32_t)is, (uint32_t)was);
      }
    }
  }
  if (rounded || on_stack || different) {
    (void)printf("%s: %u words rounded otherwise, %u on the stack and %u elsewhere differ\n",
                 slice->path,
                 rounded,
                 on_stack,
                 different);
  }
  return different == 0u;
}

static uint8_t *map_guest(X86pMem *mem) {
  uint8_t *const whole =
      (uint8_t *)mmap(NULL, SPAN + 2u * GUARD, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (whole == MAP_FAILED || mprotect(whole + 2u * GUARD, SPAN - 2u * GUARD, PROT_READ | PROT_WRITE) != 0) {
    die("guest memory", "cannot map 4 GiB");
  }
  mem->host = whole + GUARD;
  mem->size = UINT32_MAX;
  mem->guard_above = (uint32_t)GUARD;
  mem->edge_guard = (uint32_t)GUARD;
  return whole + GUARD;
}

static void print_blocks(const X86pJitEngine *engine, uint32_t count) {
  const X86pJitProfile *const profile = x86p_jit_engine_profile(engine);
  const uint32_t distinct = x86p_jit_profile_distinct(profile);
  X86pJitProfileEntry *const all = (X86pJitProfileEntry *)calloc((size_t)distinct + 1u, sizeof *all);
  double total = 0.0;
  uint32_t shown;
  uint32_t i;
  if (!all) {
    die("blocks", "no memory");
  }
  (void)x86p_jit_profile_top(profile, all, distinct);
  for (i = 0; i < distinct; i++) {
    total += (double)all[i].entries * block_bytes[all[i].guest_eip];
  }
  (void)printf("%u blocks, %llu entries, %.0f host bytes an entry\n",
               distinct,
               (unsigned long long)x86p_jit_profile_total_hits(profile),
               total / (double)x86p_jit_profile_total_hits(profile));
  for (shown = 0; shown < count && shown < distinct; shown++) {
    uint32_t best = shown;
    X86pJitProfileEntry swap;
    for (i = shown; i < distinct; i++) {
      if ((double)all[i].entries * block_bytes[all[i].guest_eip] >
          (double)all[best].entries * block_bytes[all[best].guest_eip]) {
        best = i;
      }
    }
    swap = all[shown];
    all[shown] = all[best];
    all[best] = swap;
    (void)printf("%6.2f%%  %08x  %6u bytes  %llu entries\n",
                 100.0 * (double)all[shown].entries * block_bytes[all[shown].guest_eip] / total,
                 all[shown].guest_eip,
                 block_bytes[all[shown].guest_eip],
                 (unsigned long long)all[shown].entries);
  }
  free(all);
}

/* Puts the guest and `cpu` where `slice` begins. */
static void start(const Slice *slice, X86pCpu *cpu) {
  uint32_t page;
  *cpu = slice->start;
  for (page = 0; page < slice->header->pages; page++) {
    memcpy(replay.guest + slice->pages[page].address, slice->pages[page].bytes, X86P_SLICE_PAGE);
  }
  if (replay.natives && replay.natives->patch && replay.arguments != kLearn) {
    replay.natives->patch(replay.guest, replay.natives->user);
  }
  replay.cpu = cpu;
  replay.slice = slice;
  replay.next = 0u;
  replay.failed = 0;
}

static void run_translated_in(X86pJitEngine *engine, X86pCpu *cpu) {
#if defined(__aarch64__) && !defined(__APPLE__)
  running_engine = engine;
#endif
  run_translated(engine, cpu);
}

/* Runs the guest's own code once, for the arguments its calls have. */
static void learn_arguments(const X86pMem *mem, const Slice *slices, int count) {
  X86pJitEngine *engine;
  int i;
  replay.arguments = kLearn;
  engine = make_engine(mem, 0);
  for (i = 0; i < count; i++) {
    X86pCpu cpu;
    start(&slices[i], &cpu);
    run_translated_in(engine, &cpu);
  }
  x86p_jit_engine_destroy(engine);
}

int x86p_slice_replay(int argc, char **argv, const X86pSliceNatives *natives, X86pSliceStepFn step) {
  X86pMem mem = {0};
  X86pJitEngine *engine = NULL;
  Slice *slices;
  Counts total = {0};
  uint64_t steps = 0;
  int rounds = 20;
  int interpret = 0;
  int blocks = 0;
  int failures = 0;
  int count;
  int option;
  int round;
  int i;
  while ((option = getopt(argc, argv, "n:igb:")) != -1) {
    if (option == 'n') {
      rounds = atoi(optarg);
    } else if (option == 'i') {
      interpret = 1;
    } else if (option == 'g') {
      natives = NULL;
    } else if (option == 'b') {
      blocks = atoi(optarg);
    } else {
      return 2;
    }
  }
  count = argc - optind;
  if (count < 1 || rounds < 1 || (interpret && !step)) {
    (void)fprintf(stderr, "usage: slice_replay [-n ROUNDS] [-i] [-g] [-b COUNT] SLICE...\n");
    return 2;
  }
  replay.guest = map_guest(&mem);
  replay.present = (uint8_t *)calloc(SPAN / X86P_SLICE_PAGE, 1u);
  replay.host_call =
      (uint8_t *)mmap(NULL, SPAN, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  slices = (Slice *)calloc((size_t)count, sizeof *slices);
  if (!replay.present || replay.host_call == MAP_FAILED || !slices) {
    die("start", "no memory");
  }
  {
    struct sigaction crash = {0};
    crash.sa_sigaction = on_crash;
    crash.sa_flags = SA_SIGINFO;
    (void)sigaction(SIGSEGV, &crash, NULL);
    (void)sigaction(SIGFPE, &crash, NULL);
  }
  for (i = 0; i < count; i++) {
    load(&slices[i], argv[optind + i]);
  }
  if (interpret) {
    rounds = 1;
  } else {
#if defined(__aarch64__) && !defined(__APPLE__)
    struct sigaction action = {0};
    action.sa_sigaction = on_bus_error;
    action.sa_flags = SA_SIGINFO;
    (void)sigaction(SIGBUS, &action, NULL);
#endif
    replay.natives = natives;
    if (natives) {
      learn_arguments(&mem, slices, count);
      natives->begin(replay.guest, answer_leaf, natives->user);
    }
    replay.arguments = natives ? kCompare : kIgnore;
    engine = make_engine(&mem, blocks);
    if (blocks) {
      block_bytes = (uint32_t *)mmap(
          NULL, SPAN * sizeof *block_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (block_bytes == MAP_FAILED) {
        die("start", "no memory");
      }
      x86p_jit_engine_set_translate_watch(engine, translated, NULL);
    }
  }
  for (round = interpret ? 1 : 0; round <= rounds; round++) {
    for (i = 0; i < count; i++) {
      Slice *const slice = &slices[i];
      X86pCpu cpu;
      Counts before;
      Counts after;
      start(slice, &cpu);
      before = now();
      if (interpret) {
        steps += run_interpreted(&mem, step, &cpu);
      } else {
        run_translated_in(engine, &cpu);
      }
      after = now();
      if (round > 0) {
        slice->instructions += after.instructions - before.instructions;
        slice->cycles += after.cycles - before.cycles;
        slice->nanoseconds += after.nanoseconds - before.nanoseconds;
      }
      if ((round == 0 || round == rounds) && !check(slice, &cpu)) {
        failures++;
      }
    }
    replay.arguments = kIgnore; /* the counted rounds do without */
  }
  for (i = 0; i < count; i++) {
    (void)printf("%s: %u calls, %u pages, %.3f M instructions, %.3f M cycles, %.3f ms\n",
                 slices[i].path,
                 slices[i].header->calls,
                 slices[i].header->pages,
                 slices[i].instructions / rounds / 1e6,
                 slices[i].cycles / rounds / 1e6,
                 slices[i].nanoseconds / rounds / 1e6);
    total.instructions += slices[i].instructions / rounds / 1e6;
    total.cycles += slices[i].cycles / rounds / 1e6;
    total.nanoseconds += slices[i].nanoseconds / rounds / 1e6;
  }
  (void)printf(
      "all: %.3f M instructions, %.3f M cycles, %.3f ms\n", total.instructions, total.cycles, total.nanoseconds);
  if (interpret) {
    (void)printf("%.3f M guest instructions\n", (double)steps / 1e6);
  }
  if (blocks) {
    print_blocks(engine, (uint32_t)blocks);
  }
  (void)printf("%s\n", failures ? "FAIL" : "ok: every slice ends as it was recorded");
  return failures ? 1 : 0;
}
