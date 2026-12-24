/* Guest threads in parallel, each host thread with an engine of its own on one
   guest memory (x86p_jit_engine_set_parallel): locked forms are atomic and do
   what the interpreter does, and plain accesses keep x86's memory order. */
#include "cpu_compare.h"
#include "emit_arm64.h"
#include "exec.h"
#include "jit_engine.h"
#include "jit_x64.h"

#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

enum {
  kBase = 0x00010000u,
  kBytes = 0x4000u,
  kData = 0x2000u, /* offset of the shared data */
  kStack = 0x3800u,
  kThreads = 4,
};

static _Alignas(4096) uint8_t g_small[kBytes];
static uint8_t *g_guest = g_small; /* guest kBase */
static X86pMem g_mem = {.host = g_small, .lo = kBase, .size = kBytes};
static unsigned g_checks, g_failures;

#define CHECK(condition, ...)                                                                                          \
  do {                                                                                                                 \
    g_checks++;                                                                                                        \
    if (!(condition)) {                                                                                                \
      g_failures++;                                                                                                    \
      printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                      \
      printf(__VA_ARGS__);                                                                                             \
      printf("\n");                                                                                                    \
    }                                                                                                                  \
  } while (0)

/* The same memory in a mapping of the whole guest space with guards around it,
   which a translation addresses without checks. */
static int use_whole_space(void) {
  const size_t guard = 0x10000u, space = (size_t)1 << 32;
  uint8_t *at = mmap(NULL, space + 2u * guard, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (at == MAP_FAILED || mprotect(at + guard + kBase, kBytes, PROT_READ | PROT_WRITE) != 0) {
    return 0;
  }
  g_guest = at + guard + kBase;
  g_mem = (X86pMem){.host = at + guard, .lo = 0u, .size = UINT32_MAX, .guard_above = guard, .edge_guard = guard};
  return 1;
}

/* ---- an engine that handles its misaligned accesses ---------------------------- */

static _Thread_local X86pJitEngine *t_engine;
static _Thread_local unsigned t_fixed;

static void on_bus_error(int number, siginfo_t *info, void *context) {
#if defined(__aarch64__) && defined(__linux__)
  /* NOLINTNEXTLINE(performance-no-int-to-ptr) */
  const void *at = (const void *)(uintptr_t)((const ucontext_t *)context)->uc_mcontext.pc;
#else
  const void *at = context;
#endif
  (void)info;
  if (x86p_jit_engine_fix_misaligned(t_engine, at)) {
    t_fixed++;
    return;
  }
  signal(number, SIG_DFL); /* the access runs again and ends the test */
}

static X86pJitEngine *make_engine(void) {
  char reason[256] = {0};
  X86pJitEngine *engine = x86p_jit_engine_create(&g_mem, (size_t)4 << 20, 1024u, reason, sizeof reason);
  if (engine == NULL || !x86p_jit_engine_set_parallel(engine, 1, reason, sizeof reason)) {
    printf("no engine: %s\n", reason);
    x86p_jit_engine_destroy(engine);
    return NULL;
  }
  t_engine = engine;
  return engine;
}

/* Run from `cpu->eip` until the JMP to itself at `stop`. */
static int run_to(X86pJitEngine *engine, X86pCpu *cpu, uint32_t stop) {
  char reason[256] = {0};
  do {
    const X86pJitRunStatus status = x86p_jit_engine_run(engine, cpu, NULL, 4096u, reason, sizeof reason);
    if (status != kX86pRunBudget) {
      printf("run: %s %s at %08x\n", x86p_jit_run_status_name(status), reason, cpu->eip);
      return 0;
    }
  } while (cpu->eip != stop);
  return 1;
}

static void reset(X86pCpu *cpu, uint32_t offset, unsigned index) {
  x86p_cpu_reset(cpu);
  cpu->eip = kBase + offset;
  cpu->reg[kX86pEsp] = kBase + kStack + index * 0x100u;
}

/* ---- one form at a time, against the interpreter ----------------------------------- */

/* EBX is the operand's address, ECX a source, bit index or CL. */
static const struct {
  const char *name;
  uint8_t bytes[8];
  uint8_t length;
} kForms[] = {
    {"lock add [ebx], ecx", {0xF0, 0x01, 0x0B}, 3},
    {"lock add [ebx], cx", {0x66, 0xF0, 0x01, 0x0B}, 4},
    {"lock add [ebx], ch", {0xF0, 0x00, 0x2B}, 3},
    {"lock or [ebx], ecx", {0xF0, 0x09, 0x0B}, 3},
    {"lock adc [ebx], ecx", {0xF0, 0x11, 0x0B}, 3},
    {"lock sbb [ebx], ecx", {0xF0, 0x19, 0x0B}, 3},
    {"lock and [ebx], ecx", {0xF0, 0x21, 0x0B}, 3},
    {"lock sub [ebx], cl", {0xF0, 0x28, 0x0B}, 3},
    {"lock xor [ebx], cx", {0x66, 0xF0, 0x31, 0x0B}, 4},
    {"lock add dword [ebx], -5", {0xF0, 0x83, 0x03, 0xFB}, 4},
    {"lock sub byte [ebx], 0x81", {0xF0, 0x80, 0x2B, 0x81}, 4},
    {"lock and dword [ebx], imm32", {0xF0, 0x81, 0x23, 0x0F, 0xF0, 0xFF, 0x00}, 7},
    {"lock inc dword [ebx]", {0xF0, 0xFF, 0x03}, 3},
    {"lock dec word [ebx]", {0x66, 0xF0, 0xFF, 0x0B}, 4},
    {"lock inc byte [ebx]", {0xF0, 0xFE, 0x03}, 3},
    {"lock not dword [ebx]", {0xF0, 0xF7, 0x13}, 3},
    {"lock neg word [ebx]", {0x66, 0xF0, 0xF7, 0x1B}, 4},
    {"lock bts dword [ebx], 33", {0xF0, 0x0F, 0xBA, 0x2B, 0x21}, 5},
    {"lock btr dword [ebx], 7", {0xF0, 0x0F, 0xBA, 0x33, 0x07}, 5},
    {"lock btc [ebx], ecx", {0xF0, 0x0F, 0xBB, 0x0B}, 4},
    {"xchg [ebx], ecx", {0x87, 0x0B}, 2},
    {"xchg [ebx], ebx", {0x87, 0x1B}, 2},
    {"lock xadd [ebx], ecx", {0xF0, 0x0F, 0xC1, 0x0B}, 4},
    {"lock cmpxchg [ebx], ecx", {0xF0, 0x0F, 0xB1, 0x0B}, 4},
    {"mov [ebx-100], ecx", {0x89, 0x4B, 0x9C}, 3},
    {"mov [ebx+esi+9], cl", {0x88, 0x4C, 0x33, 0x09}, 4},
    {"mov edx, [ebx+5]", {0x8B, 0x53, 0x05}, 3},
    {"movzx edx, byte [ebx-256]", {0x0F, 0xB6, 0x93, 0x00, 0xFF, 0xFF, 0xFF}, 7},
    {"mov edx, [ebx+256]", {0x8B, 0x93, 0x00, 0x01, 0x00, 0x00}, 6},
    {"cmp ecx, [ebx-8]", {0x3B, 0x4B, 0xF8}, 3},
    {"mov [ebx], ecx", {0x89, 0x0B}, 2},
    {"mov [ebx], cx", {0x66, 0x89, 0x0B}, 3},
    {"mov edx, [ebx]", {0x8B, 0x13}, 2},
    {"movsx edx, word [ebx]", {0x0F, 0xBF, 0x13}, 3},
    {"add [ebx], ecx", {0x01, 0x0B}, 2},
    {"sub ecx, [ebx]", {0x2B, 0x0B}, 2},
    {"shl dword [ebx], 3", {0xC1, 0x23, 0x03}, 3},
    {"dec word [ebx]", {0x66, 0xFF, 0x0B}, 3},
};

static void test_forms_match_the_interpreter(void) {
  static const uint32_t values[] = {0u, 1u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 0x00FF8001u, 0x12345678u};
  static const uint32_t sources[] = {0u, 1u, 0xFFFFFFFFu, 0x80007F80u, 0xFFFFFFE3u};
  static uint8_t before[kBytes], expected[kBytes];
  X86pJitEngine *engine = make_engine();
  size_t f, v, s;
  unsigned at, carry;
  CHECK(engine != NULL, "an engine");
  if (engine == NULL) {
    return;
  }
  for (f = 0; f < sizeof kForms / sizeof kForms[0]; f++) {
    const uint32_t code = 0x100u + (uint32_t)f * 0x20u;
    memset(g_guest + code, 0x90, 0x20u);
    memcpy(g_guest + code, kForms[f].bytes, kForms[f].length);
    g_guest[code + kForms[f].length] = 0xEBu; /* JMP $ */
    g_guest[code + kForms[f].length + 1u] = 0xFEu;
    for (v = 0; v < sizeof values / sizeof values[0]; v++) {
      for (s = 0; s < sizeof sources / sizeof sources[0]; s++) {
        for (at = 0; at < 18u; at++) {
          for (carry = 0; carry < 2u; carry++) {
            X86pCpu oracle, jit;
            reset(&oracle, code, 0u);
            memset(g_guest + kData - 16u, 0xA5, 64u);
            memcpy(g_guest + kData + at, &values[v], 4u);
            oracle.reg[kX86pEax] = values[(v + s) % 3u];
            oracle.reg[kX86pEbx] = kBase + kData + at;
            /* A register bit index reaches any distance from the operand. */
            oracle.reg[kX86pEcx] = kForms[f].bytes[2] == 0xBBu ? sources[s] & 0x3Fu : sources[s];
            x86p_cpu_set_eflags(&oracle, X86P_EFLAGS_FIXED | (carry ? X86P_CF | X86P_OF : X86P_ZF));
            jit = oracle;
            memcpy(before, g_guest, sizeof before);
            CHECK(x86p_step(&oracle, &g_mem, NULL) == kX86pStepOk, "%s: the interpreter refused it", kForms[f].name);
            memcpy(expected, g_guest, sizeof expected);
            memcpy(g_guest, before, sizeof before);
            if (!run_to(engine, &jit, kBase + code + kForms[f].length)) {
              CHECK(0, "%s: did not run", kForms[f].name);
              continue;
            }
            CHECK(x86p_cpu_eflags(&oracle) == x86p_cpu_eflags(&jit) &&
                      memcmp(oracle.reg, jit.reg, sizeof oracle.reg) == 0,
                  "%s of %08x and %08x at +%u: the CPU differs",
                  kForms[f].name,
                  values[v],
                  sources[s],
                  at);
            CHECK(memcmp(expected, g_guest, sizeof expected) == 0,
                  "%s of %08x and %08x at +%u: memory differs",
                  kForms[f].name,
                  values[v],
                  sources[s],
                  at);
          }
        }
      }
    }
  }
  printf("    %u misaligned access(es) rewritten\n", t_fixed);
#if defined(__aarch64__)
  CHECK(t_fixed != 0u, "no access crossed a 16-byte line");
#endif
  x86p_jit_engine_destroy(engine);
  t_engine = NULL;
}

/* ---- threads -------------------------------------------------------------------------- */

typedef struct Worker {
  pthread_t thread;
  unsigned index;
  uint32_t code;   /* offsets of its first instruction */
  uint32_t length; /* and, from it, of the JMP to itself */
  uint32_t rounds;
  int ok;
  X86pCpu cpu;
} Worker;

static void *work(void *argument) {
  Worker *w = (Worker *)argument;
  X86pJitEngine *engine = make_engine();
  if (engine != NULL) {
    reset(&w->cpu, w->code, w->index);
    w->cpu.reg[kX86pEcx] = w->rounds;
    w->ok = run_to(engine, &w->cpu, kBase + w->code + w->length);
    x86p_jit_engine_destroy(engine);
  }
  t_engine = NULL;
  return NULL;
}

static void run_workers(Worker *workers, unsigned count) {
  unsigned i;
  for (i = 0; i < count; i++) {
    workers[i].index = i;
    CHECK(pthread_create(&workers[i].thread, NULL, work, &workers[i]) == 0, "a thread");
  }
  for (i = 0; i < count; i++) {
    (void)pthread_join(workers[i].thread, NULL);
    CHECK(workers[i].ok, "worker %u did not finish", i);
  }
}

static uint32_t word_at(uint32_t offset) {
  uint32_t value;
  memcpy(&value, g_guest + offset, sizeof value);
  return value;
}

/* Every round: four locked updates, and one plain one under a lock taken by
   XCHG and released by a plain MOV. */
static void test_no_update_is_lost(void) {
  static const uint8_t code[] = {
      0xF0, 0xFF, 0x05, 0x00, 0x20, 0x01, 0x00,             /* lock inc dword [data] */
      0xF0, 0x83, 0x05, 0x40, 0x20, 0x01, 0x00, 0x03,       /* lock add dword [data+40], 3 */
      0xF0, 0x66, 0xFF, 0x0D, 0x7D, 0x20, 0x01, 0x00,       /* lock dec word [data+7D] */
      0xF0, 0x83, 0x05, 0x8D, 0x20, 0x01, 0x00, 0x01,       /* lock add dword [data+8D], 1 */
      0xB8, 0x01, 0x00, 0x00, 0x00,                         /* take: mov eax, 1 */
      0x87, 0x05, 0xC0, 0x20, 0x01, 0x00,                   /* xchg [lock], eax */
      0x85, 0xC0,                                           /* test eax, eax */
      0x75, 0xF1,                                           /* jnz take */
      0x8B, 0x15, 0x00, 0x21, 0x01, 0x00,                   /* mov edx, [count] */
      0x42,                                                 /* inc edx */
      0x89, 0x15, 0x00, 0x21, 0x01, 0x00,                   /* mov [count], edx */
      0xC7, 0x05, 0xC0, 0x20, 0x01, 0x00, 0x00, 0x00, 0x00, /* mov dword [lock], 0 */
      0x00, 0x49,                                           /* dec ecx */
      0x75, 0xB8,                                           /* jnz the first instruction */
      0xEB, 0xFE,
  };
  const uint32_t rounds = 200000u;
  Worker workers[kThreads];
  unsigned i;
  uint16_t down;
  memset(workers, 0, sizeof workers);
  memset(g_guest + kData, 0, 0x200u);
  memcpy(g_guest + 0x1000u, code, sizeof code);
  for (i = 0; i < kThreads; i++) {
    workers[i].code = 0x1000u;
    workers[i].length = (uint32_t)sizeof code - 2u;
    workers[i].rounds = rounds;
  }
  run_workers(workers, kThreads);
  memcpy(&down, g_guest + kData + 0x7Du, sizeof down);
  CHECK(word_at(kData) == kThreads * rounds, "lock inc counted %u", word_at(kData));
  CHECK(word_at(kData + 0x40u) == kThreads * rounds * 3u, "lock add counted %u", word_at(kData + 0x40u));
  CHECK(down == (uint16_t)(0u - kThreads * rounds), "lock dec of a misaligned word left %u", down);
  CHECK(word_at(kData + 0x8Du) == kThreads * rounds, "lock add across a line counted %u", word_at(kData + 0x8Du));
  CHECK(word_at(kData + 0x100u) == kThreads * rounds, "under the lock counted %u", word_at(kData + 0x100u));
}

/* One thread stores a number and then a flag; another reads the flag and then
   the number, which x86 never lets it find older than the flag. */
static void test_plain_accesses_keep_their_order(void) {
  static const uint8_t writer[] = {
      0x40, /* inc eax */
      0xA3,
      0x40,
      0x22,
      0x01,
      0x00, /* mov [number], eax */
      0x89,
      0x05,
      0x00,
      0x24,
      0x01,
      0x00, /* mov [flag], eax */
      0x49, /* dec ecx */
      0x75,
      0xF1, /* jnz */
      0xEB,
      0xFE,
  };
  static const uint8_t reader[] = {
      0x8B, 0x35, 0x00, 0x24, 0x01, 0x00, /* mov esi, [flag] */
      0x8B, 0x3D, 0x40, 0x22, 0x01, 0x00, /* mov edi, [number] */
      0x3B, 0xFE,                         /* cmp edi, esi */
      0x73, 0x01,                         /* jae +1 */
      0x43,                               /* inc ebx */
      0x49,                               /* dec ecx */
      0x75, 0xEC,                         /* jnz */
      0xEB, 0xFE,
  };
  Worker workers[2];
  memset(workers, 0, sizeof workers);
  memset(g_guest + kData, 0, 0x600u);
  memcpy(g_guest + 0x1200u, writer, sizeof writer);
  memcpy(g_guest + 0x1300u, reader, sizeof reader);
  workers[0].code = 0x1200u;
  workers[0].length = (uint32_t)sizeof writer - 2u;
  workers[0].rounds = 20000000u;
  workers[1].code = 0x1300u;
  workers[1].length = (uint32_t)sizeof reader - 2u;
  workers[1].rounds = 20000000u;
  run_workers(workers, 2u);
  CHECK(workers[1].cpu.reg[kX86pEbx] == 0u, "%u number(s) older than their flag", workers[1].cpu.reg[kX86pEbx]);
}

/* ---- which accesses are ordered ------------------------------------------------------- */

#if defined(__aarch64__)
/* The ordered accesses in the translation of `code`, or -1. */
static int count_ordered(const uint8_t *code, size_t length, int ebp_in_stack) {
  static _Alignas(16) uint32_t out[1u << 15];
  const X86pJitTranslateEnv env = {.parallel = 1, .ebp_in_stack = ebp_in_stack};
  X86pJitBlock block;
  char reason[256] = {0};
  int count = 0;
  memcpy(g_guest + 0x1400u, code, length);
  if (x86p_jit_translate_bounded(&g_mem, kBase + 0x1400u, out, sizeof out, &env, &block, reason, sizeof reason) !=
      kX86pJitOk) {
    printf("translate: %s\n", reason);
    return -1;
  }
  for (size_t at = 0; at < block.host_bytes / 4u; ++at) {
    count += x86p_a64_plain_access(out[at]) != 0u;
  }
  return count;
}

static void test_a_frame_is_the_threads_own(void) {
  static const struct {
    const char *name;
    uint8_t code[12];
    uint8_t length;
    int elsewhere, in_stack; /* ordered accesses, by where EBP points on entry */
  } kBlocks[] = {
      {"mov [ebp-4], eax; mov ecx, [ebp+8]; ret", {0x89, 0x45, 0xFC, 0x8B, 0x4D, 0x08, 0xC3}, 7, 2, 0},
      {"mov [esi+ebp], eax; ret", {0x89, 0x44, 0x2E, 0x00, 0xC3}, 5, 1, 1},
      {"push ebp; mov ebp, esp; mov [ebp-4], eax; ret", {0x55, 0x8B, 0xEC, 0x89, 0x45, 0xFC, 0xC3}, 7, 0, 0},
      {"lea ebp, [esp-64]; mov [ebp], eax; ret", {0x8D, 0x6C, 0x24, 0xC0, 0x89, 0x45, 0x00, 0xC3}, 8, 0, 0},
      {"mov [ebp], eax; pop ebp; mov [ebp], eax; ret", {0x89, 0x45, 0x00, 0x5D, 0x89, 0x45, 0x00, 0xC3}, 8, 2, 1},
      {"mov ebp, ecx; mov [ebp], eax; ret", {0x8B, 0xE9, 0x89, 0x45, 0x00, 0xC3}, 6, 1, 1},
      {"mov ch, al; mov [ebp], eax; ret", {0x8A, 0xE8, 0x89, 0x45, 0x00, 0xC3}, 6, 1, 0},
  };
  for (size_t i = 0; i < sizeof kBlocks / sizeof kBlocks[0]; ++i) {
    const int elsewhere = count_ordered(kBlocks[i].code, kBlocks[i].length, 0);
    const int in_stack = count_ordered(kBlocks[i].code, kBlocks[i].length, 1);
    CHECK(elsewhere == kBlocks[i].elsewhere && in_stack == kBlocks[i].in_stack,
          "%s: %d and %d ordered access(es), not %d and %d",
          kBlocks[i].name,
          elsewhere,
          in_stack,
          kBlocks[i].elsewhere,
          kBlocks[i].in_stack);
  }
}
#endif

static void test_all(void) {
  t_fixed = 0u;
  test_forms_match_the_interpreter();
  test_no_update_is_lost();
  test_plain_accesses_keep_their_order();
#if defined(__aarch64__)
  test_a_frame_is_the_threads_own();
#endif
}

int main(void) {
  struct sigaction action;
  if (!x86p_jit_available()) {
    printf("no backend for this host\n");
    return 77;
  }
  memset(&action, 0, sizeof action);
  action.sa_sigaction = on_bus_error;
  action.sa_flags = SA_SIGINFO;
  (void)sigaction(SIGBUS, &action, NULL);
  test_all();
  CHECK(use_whole_space(), "a mapping of the whole guest space");
  test_all();
  printf("%u check(s), %u failure(s)\n", g_checks, g_failures);
  return g_failures != 0u;
}
