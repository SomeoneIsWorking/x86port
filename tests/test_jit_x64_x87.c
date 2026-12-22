/*
 * test_jit_x64_x87 -- the x87 inline fast paths, at their fallback edges.
 *
 * jit_x64_x87_inline.c emits the ordinary case of FLD, the arithmetic forms
 * and FST/FSTP inline, and jumps to the helper sequence for everything else.
 * test_jit_x64's generated programs reach the ordinary case constantly and the
 * edges almost never: they never load a control word, never divide by a zero
 * on purpose, never fill the stack, and never arm the op census. Each program
 * here is written to stand on one of those edges, and is run through BOTH
 * engines from the same state.
 *
 * The comparison is stricter than test_jit_x64's: the whole x87 register
 * file, including the TAG of every register (a wrong Zero/Special/Valid is
 * invisible to a value comparison), TOP, the control and status words, the
 * census counters, the data page, and the exit reason.
 *
 * Consecutive inline forms keep their values on the HOST x87 stack, so every
 * run also checks that the block left that stack empty, whichever way it
 * exited: a value left behind breaks the next host call that uses x87.
 */
#include "cpu.h"
#include "exec.h"
#include "jit_x64.h"
#include "jit_x64_harness.h"
#include "jit_x87_predicates.h"
#include "x87.h"

#include <stdio.h>
#include <string.h>

static int g_checks;
static int g_failed;
/* Whether both engines run the consumer's binary64 arithmetic mode
   (x87_double_arith.h). Every table runs both ways: the ARM64 backend's
   inline arithmetic exists only in that mode. */
static int g_double_arith;

#define DATA_OFF 0x800u
#define DATA_BYTES 0x100u

static uint8_t *g_guest;
/* The block run_case translated last. */
static X86pJitBlock g_block;

typedef struct Case {
  const char *name;
  uint8_t code[64];
  uint32_t code_len;
  uint32_t insns;
  /* Little-endian dwords at [EBX]. */
  uint32_t data[8];
  int census;
} Case;

/* The cases in which a guard sends the block out early (run_the_rest). */
static const char *const kLeavingCases[] = {
    "store from an empty stack to a bad address",
    "an unordered register compare",
    "arithmetic on an empty stack",
    "empty source register",
    "push onto a full stack",
    "a slow path inside a chain",
    "a slow path with four dirty values",
    "an empty register after pushes and a pop",
    "an empty register after the cache is read back",
    "a square root of an empty register",
    "unordered and empty flag compares",
    "compare against an empty stack",
    "armed census",
    "register moves at the stack's edges",
};
/* Whether the case run now is one; the block must then leave, and only then may. */
static int g_leaves;

static void fail(const char *name, const char *what) {
  g_failed++;
  printf("    FAIL %s: %s\n", name, what);
}

static void seed(X86pCpu *cpu) {
  x86p_cpu_reset(cpu);
  cpu->reg[kX86pEbx] = GUEST_BASE + DATA_OFF;
  /* ESI is past the mapping: an access through it faults. */
  cpu->reg[kX86pEsi] = GUEST_BASE + GUEST_SIZE + 0x100u;
  cpu->reg[kX86pEsp] = GUEST_BASE + 0x700u;
  cpu->eip = GUEST_BASE;
}

static void load_case(const Case *k) {
  memset(g_guest, 0x90, GUEST_SIZE);
  memcpy(g_guest, k->code, k->code_len);
  /* PFRCP MM0, MM0: decodable and refused by name, so the block stops here. */
  g_guest[k->code_len] = 0x0Fu;
  g_guest[k->code_len + 1u] = 0x0Fu;
  g_guest[k->code_len + 2u] = 0xC0u;
  g_guest[k->code_len + 3u] = 0x96u;
  memcpy(g_guest + DATA_OFF, k->data, sizeof k->data);
}

static int same_x87(const Case *k, const X86pCpu *a, const X86pCpu *b) {
  int ok = 1;
  int p;
  char what[160];
  if (a->x87.top != b->x87.top || a->x87.control != b->x87.control || a->x87.status != b->x87.status) {
    snprintf(what,
             sizeof what,
             "top/cw/sw interp=(%u %04X %04X) jit=(%u %04X %04X)",
             a->x87.top,
             a->x87.control,
             a->x87.status,
             b->x87.top,
             b->x87.control,
             b->x87.status);
    fail(k->name, what);
    ok = 0;
  }
  for (p = 0; p < X86P_X87_REGS; p++) {
    if (a->x87.tag[p] != b->x87.tag[p]) {
      snprintf(what, sizeof what, "physical %d tag interp=%u jit=%u", p, a->x87.tag[p], b->x87.tag[p]);
      fail(k->name, what);
      ok = 0;
    } else if (a->x87.tag[p] != kX86pX87TagEmpty && memcmp(&a->x87.reg[p], &b->x87.reg[p], 10) != 0) {
      /* An empty register's value is unspecified (X86pX87 in x87.h): the JIT
         drops a popped value the interpreter leaves behind. */
      snprintf(what, sizeof what, "physical %d value differs", p);
      fail(k->name, what);
      ok = 0;
    }
  }
  return ok;
}

/* Every host x87 register is empty: the tag word FNSTENV reports, at byte 8
   of its 32-bit layout, is all ones. FNSTENV masks exceptions, so the
   environment is loaded back; EMMS then empties the stack for the next case
   whatever the answer was. */
static int host_x87_empty(void);

#if defined(__aarch64__)
enum { kAnyCaseLeaves = 1 };
#else
enum { kAnyCaseLeaves = 0 };
#endif

/*
 * The rest of a case whose block left early. A guard on a stack fault or on an
 * armed census runs its instruction's helper and leaves the block at the next
 * one (jit_x64_x87_mirror.h), so only such a case, one of kLeavingCases, may take
 * more than one block. On ARM64 a cached x87 run leaves its block at any value
 * it does not take (jit_arm64_x87_cache.h), so every case may.
 */
static X86pJitExit run_the_rest(const Case *k,
                                const X86pMem *mem,
                                X86pCpu *cj,
                                void *code,
                                X86pJitExit exit_code,
                                X86pJitExit ok_exit,
                                uint32_t end) {
  uint32_t left = k->insns;
  int left_early = 0;
  while (exit_code == kX86pJitExitBlockEnd && cj->eip > GUEST_BASE && cj->eip < end && left--) {
    X86pJitBlock rest;
    char reason[192];
    g_checks++;
    left_early = 1;
    if (!g_leaves && !kAnyCaseLeaves) {
      fail(k->name, "the block left early");
      break;
    }
    if (jit_x64_harness_translate(mem, cj->eip, code, 65536, &rest, reason, sizeof reason) != kX86pJitOk) {
      printf("      %s\n", reason);
      fail(k->name, "the rest of the case does not translate");
      break;
    }
    exit_code = x86p_jit_enter(&rest, cj);
    g_checks++;
    if (!host_x87_empty()) {
      fail(k->name, "the rest of the case left values on the host x87 stack");
    }
  }
  if ((g_leaves || kAnyCaseLeaves) && exit_code == kX86pJitExitBlockEnd && cj->eip == end) {
    /* The last instruction's guard left: past it is where the block refused. */
    left_early = 1;
    exit_code = ok_exit;
  }
#if defined(__x86_64__)
  g_checks++;
  if (g_leaves && !left_early) {
    fail(k->name, "the block was expected to leave early");
  }
#else
  (void)left_early;
#endif
  return exit_code;
}

static int host_x87_empty(void) {
#if defined(__x86_64__)
  uint8_t env[28];
  uint16_t tags;
  __asm__ volatile("fnstenv %0\n\tfldenv %0\n\temms" : "+m"(env));
  memcpy(&tags, env + 8, sizeof tags);
  return tags == 0xFFFFu;
#else
  return 1;
#endif
}

/* `ok_exit` is how a block that completes exits: at the refused stopper, or
   at a branch of its own. */
static void run_case(const Case *k, void *code, X86pJitExit ok_exit) {
  X86pMem mem = jit_x64_harness_mem(g_guest);
  X86pCpu ci;
  X86pCpu cj;
  X86pX87OpCensus census_i;
  X86pX87OpCensus census_j;
  X86pJitBlock blk;
  char reason[192];
  uint8_t after_interp[DATA_BYTES];
  X86pStepStatus interp = kX86pStepOk;
  X86pJitExit exit_code;
  X86pJitStatus st;
  uint32_t i;

  load_case(k);
  seed(&ci);
  seed(&cj);
  memset(&census_i, 0, sizeof census_i);
  memset(&census_j, 0, sizeof census_j);
  x86p_x87_set_double_arith(&ci.x87, g_double_arith);
  x86p_x87_set_double_arith(&cj.x87, g_double_arith);
  if (k->census) {
    x86p_x87_set_op_census(&ci.x87, &census_i);
    x86p_x87_set_op_census(&cj.x87, &census_j);
  }

  g_checks++;
  st = jit_x64_harness_translate(&mem, GUEST_BASE, code, 65536, &blk, reason, sizeof reason);
  if (st != kX86pJitOk) {
    printf("      %s\n", reason);
    snprintf(reason, sizeof reason, "translate -> %s", x86p_jit_status_name(st));
    fail(k->name, reason);
    return;
  }
  g_block = blk;
  g_checks++;
  /* Every instruction must be TRANSLATED; a block that stops early has not
     run the emitter this test is about. */
  if (blk.insns != k->insns) {
    snprintf(reason, sizeof reason, "block has %u instruction(s), the case has %u", blk.insns, k->insns);
    fail(k->name, reason);
    return;
  }

  for (i = 0; i < k->insns && interp == kX86pStepOk; i++) {
    interp = x86p_step(&ci, &mem, NULL);
  }
  memcpy(after_interp, g_guest + DATA_OFF, DATA_BYTES);
  load_case(k);
  exit_code = x86p_jit_enter(&blk, &cj);
  exit_code = run_the_rest(k, &mem, &cj, code, exit_code, ok_exit, GUEST_BASE + k->code_len);
  g_checks++;
  if (!host_x87_empty()) {
    fail(k->name, "the block left values on the host x87 stack");
  }
  g_checks++;
  if (x86p_jit_host_state() != blk.host_state) {
    /* An inline form ran under the guest's control word and did not load the
       host's back; restored so the cases after this one run under the host's. */
    fail(k->name, "the block left the host x87 control word changed");
    (void)x86p_jit_host_state_set(blk.host_state);
  }

  g_checks++;
  if ((interp == kX86pStepMemoryFault) != (exit_code == kX86pJitExitMemoryFault) ||
      (interp == kX86pStepOk && exit_code != ok_exit)) {
    snprintf(reason, sizeof reason, "exit %d disagrees with the interpreter's step %d", (int)exit_code, (int)interp);
    fail(k->name, reason);
  }
  g_checks++;
  if (ci.eip != cj.eip) {
    snprintf(reason, sizeof reason, "eip interp=%08X jit=%08X", ci.eip, cj.eip);
    fail(k->name, reason);
  }
  g_checks++;
  if (memcmp(ci.reg, cj.reg, sizeof ci.reg) != 0) {
    fail(k->name, "general registers differ");
  }
  g_checks++;
  same_x87(k, &ci, &cj);
  g_checks++;
  if (memcmp(after_interp, g_guest + DATA_OFF, DATA_BYTES) != 0) {
    fail(k->name, "data page differs");
  }
  g_checks++;
  if (memcmp(&census_i, &census_j, sizeof census_i) != 0) {
    fail(k->name, "op census differs");
  }
}

/* Encodings, spelled once. [EBX+d8] operands use ModRM mod=01, rm=011. */
#define FLD_M32(d) 0xD9, 0x43, (d)            /* D9 /0 */
#define FLD_M64(d) 0xDD, 0x43, (d)            /* DD /0 */
#define FILD_M16(d) 0xDF, 0x43, (d)           /* DF /0 */
#define FILD_M32(d) 0xDB, 0x43, (d)           /* DB /0 */
#define FILD_M64(d) 0xDF, 0x6B, (d)           /* DF /5 */
#define FLDCW(d) 0xD9, 0x6B, (d)              /* D9 /5 */
#define FNSTCW(d) 0xD9, 0x7B, (d)             /* D9 /7 */
#define FWAIT 0x9B                            /* 9B */
#define FADD_M32(d) 0xD8, 0x43, (d)           /* D8 /0 */
#define FMUL_M64(d) 0xDC, 0x4B, (d)           /* DC /1 */
#define FMUL_M32(d) 0xD8, 0x4B, (d)           /* D8 /1 */
#define FADD_M64(d) 0xDC, 0x43, (d)           /* DC /0 */
#define FDIV_M32(d) 0xD8, 0x73, (d)           /* D8 /6 */
#define FDIVR_M32(d) 0xD8, 0x7B, (d)          /* D8 /7 */
#define FDIV_M64(d) 0xDC, 0x73, (d)           /* DC /6 */
#define FIDIV_M16(d) 0xDE, 0x73, (d)          /* DE /6 */
#define FIDIV_M32(d) 0xDA, 0x73, (d)          /* DA /6 */
#define FIADD_M16(d) 0xDE, 0x43, (d)          /* DE /0 */
#define FST_M32(d) 0xD9, 0x53, (d)            /* D9 /2 */
#define FSTP_M32(d) 0xD9, 0x5B, (d)           /* D9 /3 */
#define FSTP_M64(d) 0xDD, 0x5B, (d)           /* DD /3 */
#define FSTP_M32_FAULT 0xD9, 0x9E, 0, 0, 0, 0 /* D9 /3 [esi+disp32] */
#define FLD_M32_FAULT 0xD9, 0x86, 0, 0, 0, 0  /* D9 /0 [esi+disp32] */
#define FLD_M80(d) 0xDB, 0x6B, (d)            /* DB /5 */
#define FSTP_M80(d) 0xDB, 0x7B, (d)           /* DB /7 */
#define FLD_M80_FAULT 0xDB, 0xAE, 0, 0, 0, 0  /* DB /5 [esi+disp32] */
#define FSTP_M80_FAULT 0xDB, 0xBE, 0, 0, 0, 0 /* DB /7 [esi+disp32] */
#define MOV_EAX_EBX 0x89, 0xD8
#define MOV_EAX_M_FAULT 0x8B, 0x86, 0, 0, 0, 0 /* 8B /r [esi+disp32] */
#define SHL_EAX(n) 0xC1, 0xE0, (n)
#define ADD_EAX_EBX 0x01, 0xD8
#define CMP_EAX_EBX 0x39, 0xD8 /* borrows: EAX is 0 */
#define INC_EAX 0x40
#define JMP_NEXT 0xEB, 0x00
#define FSQRT 0xD9, 0xFA
#define FRNDINT 0xD9, 0xFC
#define FCHS 0xD9, 0xE0
#define FABS 0xD9, 0xE1
#define FLDZ 0xD9, 0xEE
#define FLD1 0xD9, 0xE8
#define FCOM_ST(i) 0xD8, (0xD0 + (i))
#define FCOMP_ST(i) 0xD8, (0xD8 + (i))
#define FCOMPP 0xDE, 0xD9
#define FUCOMPP 0xDA, 0xE9
#define FXAM 0xD9, 0xE5
#define FNSTSW_M(d) 0xDD, 0x7B, (d) /* DD /7 */
#define FUCOM_ST(i) 0xDD, (0xE0 + (i))
#define FUCOMP_ST(i) 0xDD, (0xE8 + (i))
#define FCOM_M32(d) 0xD8, 0x53, (d)  /* D8 /2 */
#define FCOMP_M64(d) 0xDC, 0x5B, (d) /* DC /3 */
#define FICOM_M32(d) 0xDA, 0x53, (d) /* DA /2 */
#define FNSTSW_AX 0xDF, 0xE0
#define FCOMI_ST(i) 0xDB, (0xF0 + (i))
#define FUCOMI_ST(i) 0xDB, (0xE8 + (i))
#define FCOMIP_ST(i) 0xDF, (0xF0 + (i))
#define FUCOMIP_ST(i) 0xDF, (0xE8 + (i))
/* EFLAGS to [ebx+d8], where the data-page comparison sees it. */
#define FLAGS_TO_M(d) 0x9C, 0x58, 0x89, 0x43, (d)
#define SETB_CL 0x0F, 0x92, 0xC1
#define MOV_M_EAX(d) 0x89, 0x43, (d) /* mov [ebx+d8], eax */
#define FLD_ST(i) 0xD9, (0xC0 + (i))
#define FST_ST(i) 0xDD, (0xD0 + (i))
#define FSTP_ST(i) 0xDD, (0xD8 + (i))
#define FADD_ST0_ST(i) 0xD8, (0xC0 + (i))
#define FMUL_ST0_ST(i) 0xD8, (0xC8 + (i))
#define FSUB_ST0_ST(i) 0xD8, (0xE0 + (i))
#define FSUBP_ST_ST0(i) 0xDE, (0xE8 + (i))
#define FXCH_ST(i) 0xD9, (0xC8 + (i))
#define FSUBR_ST_ST0(i) 0xDC, (0xE8 + (i))
#define FDIV_ST0_ST(i) 0xD8, (0xF0 + (i))
#define FDIVP_ST_ST0(i) 0xDE, (0xF8 + (i))
#define FDIVRP_ST_ST0(i) 0xDE, (0xF0 + (i))
#define FMULP_ST_ST0(i) 0xDE, (0xC8 + (i))
#define FADDP_ST_ST0(i) 0xDE, (0xC0 + (i))

#define F32_ONE 0x3F800000u
#define F32_THREE 0x40400000u
#define F32_ZERO 0x00000000u
#define F32_NEG_ZERO 0x80000000u
#define F32_INF 0x7F800000u
#define F32_QNAN 0x7FC00000u
#define F32_SNAN 0x7F800001u
#define F32_DENORMAL 0x00000001u
#define F32_HUGE 0x7F7FFFFFu
#define CW_TRUNCATE 0x0F7Fu
#define CW_SINGLE 0x007Fu

#define CODE(...) {__VA_ARGS__}, sizeof((uint8_t[]){__VA_ARGS__})

static const Case kCases[] = {
    /* The ordinary cases, which take the inline path. */
    {"ordinary arithmetic",
     CODE(FLD_M32(0),
          FLD_M32(4),
          FADD_ST0_ST(1),
          FSUB_ST0_ST(1),
          FDIV_ST0_ST(1),
          FSUBR_ST_ST0(1),
          FMULP_ST_ST0(1),
          FSTP_M32(8)),
     8,
     {F32_ONE, F32_THREE},
     0},
    {"memory arithmetic",
     CODE(FLD_M32(0), FADD_M32(4), FMUL_M64(16), FDIV_M32(4), FDIVR_M32(4), FSTP_M64(24)),
     6,
     {F32_ONE, F32_THREE, 0, 0, 0, 0x3FF80000u},
     0},
    {"integer operands",
     CODE(FILD_M16(0),
          FILD_M32(4),
          FILD_M64(8),
          FIADD_M16(0),
          FIDIV_M32(4),
          FIDIV_M16(0),
          FSTP_M64(16),
          FSTP_M32(24),
          FSTP_M32(28)),
     9,
     {0xFFFF8003u, 7u, 0x89ABCDEFu, 0x80000000u},
     0},
    {"register copies",
     CODE(FLD_M32(0), FLD_M32(4), FLD_ST(1), FST_ST(2), FSTP_ST(3), FSTP_ST(0), FST_M32(8)),
     7,
     {F32_ONE, F32_THREE},
     0},
    {"special values keep their tags",
     CODE(FLD_M32(0), FLD_M32(4), FLD_M32(8), FLD_M32(12), FLD_M32(16), FLD_M32(20), FADD_ST0_ST(1), FMULP_ST_ST0(2)),
     8,
     {F32_INF, F32_QNAN, F32_SNAN, F32_DENORMAL, F32_NEG_ZERO, F32_ZERO},
     0},
    /* 1e-300 squared four times is 1e-4800, and times 1e-140 is below the
       ten-byte format's smallest normal: a denormal, whose zero exponent and
       nonzero significand the tag word calls valid. */
    {"a result below the normal range is tagged valid",
     CODE(FLD_M64(0),
          FMUL_ST0_ST(0),
          FMUL_ST0_ST(0),
          FMUL_ST0_ST(0),
          FMUL_ST0_ST(0),
          FMUL_M64(8),
          FLD_M32(16),
          FMUL_ST0_ST(1)),
     8,
     {0xC2F8F359u, 0x01A56E1Fu, 0x127BD87Eu, 0x22DE7C5Fu, F32_ONE},
     0},
    {"overflow to infinity",
     CODE(FLD_M32(0), FMUL_M64(8), FMUL_M64(8), FMUL_M64(8), FSTP_M32(4)),
     5,
     {F32_HUGE, 0, 0x00000000u, 0x7FE00000u},
     0},

    /* Division by a zero: the helper owns ZE. */
    {"FDIVP by a zero register", CODE(FLD_M32(0), FLD_M32(4), FDIVP_ST_ST0(1), FSTP_M32(8)), 4, {F32_ONE, F32_ZERO}, 0},
    {"FDIVRP by a zero register",
     CODE(FLD_M32(4), FLD_M32(0), FDIVRP_ST_ST0(1), FSTP_M32(8)),
     4,
     {F32_ONE, F32_NEG_ZERO},
     0},
    {"FDIV by a zero m32", CODE(FLD_M32(0), FDIV_M32(4), FSTP_M32(8)), 3, {F32_ONE, F32_NEG_ZERO}, 0},
    {"FDIV by a zero m64", CODE(FLD_M32(0), FDIV_M64(8), FSTP_M32(4)), 3, {F32_ONE, 0, 0, 0x80000000u}, 0},
    {"FDIVR by a zero ST(0)", CODE(FLD_M32(4), FDIVR_M32(0), FSTP_M32(8)), 3, {F32_ONE, F32_ZERO}, 0},
    {"FIDIV by a zero m16", CODE(FLD_M32(0), FIDIV_M16(4), FSTP_M32(8)), 3, {F32_ONE, 0xFFFF0000u}, 0},
    {"zero over zero", CODE(FLD_M32(0), FDIV_M32(0), FSTP_M32(8)), 3, {F32_ZERO}, 0},

    /* A guest control word the host does not hold: the helper's FLDCW path. */
    {"truncating control word",
     CODE(FLDCW(16), FLD_M32(0), FDIV_M32(4), FLD_M32(0), FDIV_ST0_ST(1), FST_M32(8), FSTP_M64(24)),
     7,
     {F32_ONE, F32_THREE, 0, 0, CW_TRUNCATE},
     0},
    {"single precision control word",
     CODE(FLDCW(16), FLD_M32(0), FDIV_M32(4), FADD_M32(4), FSTP_M64(24)),
     5,
     {F32_ONE, F32_THREE, 0, 0, CW_SINGLE},
     0},
    /* The multiply, add and pop forms a truncating loop uses (D3DX's dithered
       surface conversion), each rounding under the guest's word. */
    {"products and sums under a truncating control word",
     CODE(FLDCW(16),
          FLD_M32(0),
          FDIV_M32(4),
          FLD_M32(4),
          FMUL_ST0_ST(1),
          FADDP_ST_ST0(1),
          FMUL_M32(4),
          FADD_M32(0),
          FSTP_M64(24)),
     9,
     {F32_ONE, F32_THREE, 0, 0, CW_TRUNCATE},
     0},
    /* Back to the initial word within the block: the second quotient rounds to
       nearest only if the host's word was restored after the first. */
    {"a truncating control word and back",
     CODE(FLDCW(16), FLD_M32(0), FDIV_M32(4), FSTP_M32(8), FLDCW(20), FLD_M32(0), FDIV_M32(4), FSTP_M32(12)),
     8,
     {0x40000000u, F32_THREE, 0, 0, CW_TRUNCATE, X86P_X87_CW_INIT},
     0},

    /* Control-word moves and FWAIT call nothing: the value they leave cached is still flushed. */
    {"FNSTCW, FLDCW and FWAIT over a cached value",
     CODE(FLD_M32(0), FMUL_M64(8), FNSTCW(20), FLDCW(16), FWAIT, SETB_CL, FSTP_M32(4)),
     7,
     {F32_THREE, 0, 0, 0x40000000u, CW_TRUNCATE},
     0},

    /* Stack faults. */
    {"arithmetic on an empty stack", CODE(FADD_ST0_ST(1), FADD_M32(0), FDIVP_ST_ST0(1)), 3, {F32_ONE}, 0},
    {"empty source register", CODE(FLD_M32(0), FADD_ST0_ST(3), FLD_ST(5), FST_ST(4)), 4, {F32_ONE}, 0},
    {"push onto a full stack",
     CODE(FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(4),
          FLD_ST(3),
          FILD_M32(4)),
     11,
     {F32_ONE, F32_THREE},
     0},
    {"store from an empty stack to a bad address", CODE(FSTP_M32_FAULT, FSTP_M32(0)), 2, {F32_ONE}, 0},
    {"store from a full stack to a bad address", CODE(FLD_M32(0), FSTP_M32_FAULT), 2, {F32_ONE}, 0},

    /* Ten-byte operands: 1.5 at [EBX], three at +12, out at +16. */
    {"ten-byte load, arithmetic and store",
     CODE(FLD_M80(0), FLD_M32(12), FMULP_ST_ST0(1), FSTP_M80(16), FLD_M80(16), FSTP_M80(0)),
     6,
     {0, 0xC0000000u, 0x3FFFu, F32_THREE},
     0},
    /* A signalling NaN and an unnormal (integer bit clear) are copied, not
       converted, by the load and the store. */
    {"ten-byte special encodings",
     CODE(FLD_M80(0), FLD_M80(12), FSTP_M80(0), FSTP_M80(12)),
     4,
     {1u, 0x80000000u, 0x7FFFu, 0, 0x40000000u, 0x4000u},
     0},
    {"ten-byte store from an empty stack to a bad address", CODE(FSTP_M80_FAULT, FSTP_M80(0)), 2, {F32_ONE}, 0},
    {"ten-byte store from a full stack to a bad address", CODE(FLD_M32(0), FSTP_M80_FAULT), 2, {F32_ONE}, 0},
    {"ten-byte load fault with the mirror live",
     CODE(FLD_M32(0), FLD_M32(4), FMUL_ST0_ST(1), FLD_M80_FAULT),
     4,
     {F32_ONE, F32_THREE},
     0},

    /* The host-stack mirror: its depth limit, its reloads and its exits. */
    {"a chain deeper than the mirror",
     CODE(FLD_M32(0),
          FLD_M32(4),
          FLD_M32(0),
          FLD_M32(4),
          FLD_M32(0),
          FLD_M32(4),
          FLD_M32(0),
          FADD_ST0_ST(6),
          FLD_M32(4),
          FMUL_ST0_ST(6),
          FSUBR_ST_ST0(5),
          FDIVP_ST_ST0(6),
          FST_ST(5),
          FADD_ST0_ST(7),
          FSUBP_ST_ST0(4),
          FSTP_M32(8),
          FSTP_M64(16)),
     17,
     {F32_ONE, F32_THREE},
     0},
    {"a slow path inside a chain",
     CODE(
         FLD_M32(0), FLD_M32(4), FADD_ST0_ST(3), FMUL_ST0_ST(1), FXCH_ST(1), FSUB_ST0_ST(1), FSTP_M32(8), FSTP_M32(12)),
     8,
     {F32_ONE, F32_THREE},
     0},
    {"an integer instruction inside a chain",
     CODE(FLD_M32(0), FLD_M32(4), MOV_EAX_EBX, FADDP_ST_ST0(1), FLD_ST(0), FMULP_ST_ST0(1), FSTP_M32(8)),
     7,
     {F32_ONE, F32_THREE},
     0},
    {"integer arithmetic inside a chain",
     CODE(FLD_M32(0), FLD_M32(4), SHL_EAX(3), ADD_EAX_EBX, FADDP_ST_ST0(1), FLD_ST(0), FSTP_M32(8), FSTP_M32(12)),
     8,
     {F32_ONE, F32_THREE},
     0},
    /* The block's first flag writer has an unknown predecessor, so INC's
       carry-in calls out while the mirror holds two values. */
    {"a carry-in call inside a chain",
     CODE(FLD_M32(0), FLD_M32(4), INC_EAX, FMULP_ST_ST0(1), FSTP_M32(8)),
     5,
     {F32_ONE, F32_THREE},
     0},
    /* Lazy write-back: dirty values reach the register file at a flush, a
       pop, an eviction and the block's end. More than two dirty values at a
       flush go through the spill routine. */
    {"four dirty values at a carry-in call",
     CODE(FLD_M32(0), FLD_M32(4), FLD_M32(0), FMUL_ST0_ST(1), FLD_M32(4), INC_EAX, FADDP_ST_ST0(1), FSTP_M32(8)),
     8,
     {F32_ONE, F32_THREE},
     0},
    {"four dirty values at the end of the block",
     CODE(FLD_M32(0), FLD_M32(4), FLD_M32(0), FLD_M32(4), FADD_ST0_ST(3)),
     5,
     {F32_ONE, F32_THREE},
     0},
    {"a slow path with four dirty values",
     CODE(FLD_M32(0), FLD_M32(4), FLD_M32(0), FLD_M32(4), FADD_ST0_ST(5), FSTP_M32(8), FSTP_M32(12)),
     7,
     {F32_ONE, F32_THREE},
     0},
    /* The occupancy cache (THE CACHE) rotates on every push and pop. A wrong
       direction reports an empty ST(5) as occupied here, and the multiply
       would read it instead of faulting. */
    {"an empty register after pushes and a pop",
     CODE(FLD_M32(0), FLD_M32(4), FSTP_M32(8), FLD_M32(4), FMUL_ST0_ST(5), FSTP_M32(12)),
     6,
     {F32_ONE, F32_THREE},
     0},
    /* FRNDINT runs its helper, so the cache is read back from memory with TOP
       at 3 and ST(0..4) occupied: a rotate the wrong way reports ST(6)
       occupied. */
    {"an empty register after the cache is read back",
     CODE(FLD_M32(0), FLD_M32(4), FLD_M32(0), FLD_M32(4), FLD_M32(0), FRNDINT, FMUL_ST0_ST(6), FSTP_M32(8)),
     8,
     {F32_ONE, F32_THREE},
     0},
    /* INC's carry-in empties the mirror, so FDIV's early guards leave with an
       empty host stack and its divisor guard, after the reload, with two
       values: the slow path cannot know which statically. */
    {"a zero divisor after the mirror was emptied",
     CODE(FLD_M32(0), FLD_M32(4), INC_EAX, FDIV_ST0_ST(1), FSTP_M32(8), FSTP_M32(12)),
     6,
     {F32_ZERO, F32_ONE},
     0},
    {"a dirty ST(0) popped into a register",
     CODE(FLD_M32(0), FLD_M32(4), FMUL_ST0_ST(1), FSTP_ST(1), FLD_ST(0), FADDP_ST_ST0(1), FSTP_M32(8)),
     7,
     {F32_ONE, F32_THREE},
     0},
    {"a store to a register the mirror does not hold",
     CODE(FLD_M32(0),
          FLD_M32(4),
          FLD_M32(0),
          FLD_M32(4),
          FLD_M32(0),
          FLD_M32(4),
          FLD_M32(0),
          FLD_M32(4),
          FADD_ST0_ST(1),
          FST_ST(7),
          FSTP_M32(8),
          FSTP_M32(12)),
     12,
     {F32_ONE, F32_THREE},
     0},
    {"an integer fault with the mirror live",
     CODE(FLD_M32(0), FLD_M32(4), FMUL_ST0_ST(1), MOV_EAX_M_FAULT, FSTP_M32(8)),
     5,
     {F32_ONE, F32_THREE},
     0},
    {"a zero divisor the mirror holds",
     CODE(FLD_M32(4), FLD_M32(0), FDIV_ST0_ST(1), FDIVRP_ST_ST0(1), FSTP_M32(8)),
     5,
     {F32_ONE, F32_ZERO},
     0},
    {"a store fault with the mirror full",
     CODE(FLD_M32(0), FLD_M32(4), FLD_M32(0), FADD_ST0_ST(2), FSTP_M32_FAULT),
     5,
     {F32_ONE, F32_THREE},
     0},
    {"a load fault with the mirror full",
     CODE(FLD_M32(0), FLD_M32(4), FMUL_ST0_ST(1), FLD_M32_FAULT),
     4,
     {F32_ONE, F32_THREE},
     0},
    {"exchange and sign inside a chain",
     CODE(FLD_M32(0), FLD_M32(4), FXCH_ST(1), FCHS, FSUB_ST0_ST(1), FABS, FXCH_ST(1), FSTP_M32(8), FSTP_M32(12)),
     9,
     {F32_ONE, F32_THREE},
     0},
    /* FSQRT is inline: the host instruction on the mirror, C1 its rounding
       direction. The status word is stored after each root, and the roots of
       2, 3, 5, 6 and 7 round both ways at 64 bits. */
    {"the rounding direction of five roots",
     CODE(FLD_M32(0),
          FSQRT,
          FNSTSW_AX,
          MOV_M_EAX(20),
          FLD_M32(4),
          FSQRT,
          FNSTSW_AX,
          MOV_M_EAX(24),
          FLD_M32(8),
          FSQRT,
          FNSTSW_AX,
          MOV_M_EAX(28),
          FLD_M32(12),
          FSQRT,
          FNSTSW_AX,
          MOV_M_EAX(32),
          FLD_M32(16),
          FSQRT,
          FNSTSW_AX,
          MOV_M_EAX(36)),
     20,
     {0x40000000u, F32_THREE, 0x40A00000u, 0x40C00000u, 0x40E00000u},
     0},
    {"square roots inside a chain",
     CODE(FLD_M32(0),
          FLD_M32(4),
          FSQRT,
          FMUL_ST0_ST(1),
          FSQRT,
          FNSTSW_AX,
          MOV_M_EAX(32),
          FSTP_M32(8),
          FSQRT,
          FSTP_M64(24)),
     10,
     {0x40000000u, F32_THREE},
     0},
    {"square roots of a negative, a negative zero and an infinity",
     CODE(FLD_M32(0), FSQRT, FSTP_M32(12), FLD_M32(4), FSQRT, FSTP_M32(16), FLD_M32(8), FSQRT, FSTP_M32(20)),
     9,
     {0xBF800000u, F32_NEG_ZERO, F32_INF},
     0},
    /* A ninth push overflows and sets C1; the root replaces it with its own
       rounding direction. */
    {"a square root after an overflow set C1",
     CODE(FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FSQRT,
          FNSTSW_AX,
          MOV_M_EAX(32)),
     12,
     {F32_THREE},
     0},
    /* A ninth push sets C1; a register compare clears it. */
    {"a compare after an overflow set C1",
     CODE(FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FLD_M32(0),
          FCOM_ST(1),
          FNSTSW_AX,
          MOV_M_EAX(32)),
     12,
     {F32_THREE},
     0},
    {"a square root of an empty register", CODE(FSQRT, FNSTSW_AX, MOV_M_EAX(32)), 3, {0}, 0},
    {"a square root under a truncating control word",
     CODE(FLDCW(16), FLD_M32(0), FSQRT, FSTP_M64(24)),
     4,
     {F32_THREE, 0, 0, 0, CW_TRUNCATE},
     0},
    {"sign of a NaN and a zero",
     CODE(FLD_M32(0), FABS, FLD_M32(4), FCHS, FLD_M32(8), FABS, FSTP_M32(12), FSTP_M32(16), FSTP_M32(20)),
     9,
     {0xFFC00000u, F32_ZERO, F32_NEG_ZERO},
     0},
    {"register compares",
     CODE(FLD_M32(0),
          FLD_M32(4),
          FCOM_ST(1),
          FNSTSW_AX,
          MOV_M_EAX(32),
          FXCH_ST(1),
          FCOM_ST(1),
          FNSTSW_AX,
          MOV_M_EAX(36),
          FLD_ST(0),
          FCOMP_ST(1),
          FNSTSW_AX,
          MOV_M_EAX(40),
          FCOMPP,
          FNSTSW_AX),
     15,
     {F32_ONE, F32_THREE},
     0},
    {"examine", CODE(FXAM, FNSTSW_AX, MOV_M_EAX(32), FLD_M32(0), FXAM, FNSTSW_AX), 6, {F32_ONE}, 0},
    {"status to memory",
     CODE(FLD_M32(0), FLD_M32(4), FCOM_ST(1), FNSTSW_M(32), FLD_ST(0), FNSTSW_M(36)),
     6,
     {F32_ONE, F32_THREE},
     0},
    {"unordered register compares",
     CODE(FLD_M32(0),
          FLD_M32(4),
          FLD_ST(0),
          FUCOM_ST(2),
          FNSTSW_AX,
          MOV_M_EAX(32),
          FUCOMP_ST(2),
          FNSTSW_AX,
          MOV_M_EAX(36),
          FUCOMP_ST(1),
          FNSTSW_AX),
     11,
     {F32_ONE, F32_THREE},
     0},
    {"flag compares",
     CODE(FLD_M32(0),
          FLD_M32(4),
          FCOMI_ST(1),
          FLAGS_TO_M(32),
          FXCH_ST(1),
          ADD_EAX_EBX, /* CF clear, so a condition read from its flags is wrong */
          FUCOMI_ST(1),
          SETB_CL,
          FLAGS_TO_M(36),
          FLD_ST(0),
          FCOMIP_ST(1),
          FLAGS_TO_M(40),
          FUCOMIP_ST(1),
          FLAGS_TO_M(44),
          FSTP_M32(48)),
     23,
     {F32_ONE, F32_THREE},
     0},
    {"unordered and empty flag compares",
     CODE(FLD_M32(0), FLD_M32(4), FUCOMIP_ST(1), FLAGS_TO_M(32), FCOMI_ST(3), FLAGS_TO_M(36)),
     10,
     {F32_ONE, F32_QNAN},
     0},
    {"an unordered register compare",
     CODE(FLD_M32(0), FLD_M32(4), FUCOMPP, FNSTSW_AX, MOV_M_EAX(32), FLD_M32(4), FCOM_ST(3)),
     7,
     {F32_ONE, F32_QNAN},
     0},
    {"memory compares",
     CODE(FLD_M32(0),
          FLD_M32(0),
          FCOM_M32(4),
          FNSTSW_AX,
          MOV_M_EAX(32),
          FCOM_M32(0),
          FNSTSW_AX,
          MOV_M_EAX(36),
          FICOM_M32(8),
          FNSTSW_AX,
          MOV_M_EAX(40),
          FCOMP_M64(16),
          FNSTSW_AX),
     13,
     {F32_THREE, F32_ONE, 3u, 0, 0, 0x7FF80000u},
     0},
    {"compare below a memory operand",
     CODE(FLD_M32(4), FLD_M32(4), FCOM_M32(0), FNSTSW_AX),
     4,
     {F32_THREE, F32_ONE},
     0},
    {"an exchange that stays on the stack",
     CODE(FLD_M32(0), FLD_M32(4), FLD_M32(0), FXCH_ST(2), FXCH_ST(1)),
     5,
     {F32_ONE, F32_THREE},
     0},
    {"compare against an empty stack", CODE(FCOM_M32(0), FNSTSW_AX, FCOMPP, FNSTSW_AX), 4, {F32_ONE}, 0},
    {"constants", CODE(FLDZ, FLD1, FADD_ST0_ST(1), FLD1, FLDZ, FLDZ, FLDZ, FLDZ, FLDZ, FLD1, FSTP_M64(16)), 11, {0}, 0},
    {"a chain that runs to the end of the block",
     CODE(FLD_M32(0), FLD_M32(4), FADD_ST0_ST(1)),
     3,
     {F32_ONE, F32_THREE},
     0},

    /* The census counts inside the helper, so an armed census takes it. */
    {"armed census",
     CODE(FLD_M32(0), FLD_M32(4), FMULP_ST_ST0(1), FADD_M32(4), FSTP_M32(8)),
     5,
     {F32_ONE, F32_THREE},
     1},
};

#define F64_HI_ONE 0x3FF00000u
#define F64_HI_INF 0x7FF00000u
#define F64_HI_QNAN 0x7FF80000u
#define F32_SMALLEST_NORMAL 0x00800000u
#define F32_TENTH 0x3DCCCCCDu

/*
 * The ARM64 inline forms' guards (jit_arm64_x87_inline.h), each on both sides:
 * a value its fast path answers next to one it must refuse to the helper.
 */
static const Case kInlineEdgeCases[] = {
    /* Operands the binary64 mode refuses. */
    {"arithmetic with an infinite, a NaN and a subnormal m64",
     CODE(FLD_M32(0),
          FMUL_M64(8),
          FSTP_M64(32),
          FLD_M32(0),
          FADD_M64(16),
          FSTP_M64(40),
          FLD_M32(0),
          FMUL_M64(24),
          FSTP_M64(48)),
     9,
     {F32_THREE, 0, 0, F64_HI_INF, 0, F64_HI_QNAN, 1u, 0},
     0},
    {"arithmetic with an infinite, a NaN and a subnormal m32",
     CODE(FLD_M32(0),
          FMUL_M32(4),
          FSTP_M64(32),
          FLD_M32(0),
          FADD_M32(8),
          FSTP_M64(40),
          FLD_M32(0),
          FMUL_M32(12),
          FSTP_M64(48),
          FLD_M32(0),
          FMUL_M32(16),
          FSTP_M32(56)),
     12,
     {F32_THREE, F32_INF, F32_QNAN, F32_DENORMAL, F32_SMALLEST_NORMAL},
     0},
    /* A register value with 64 significant bits (a third, from the helper's
       integer division) is narrowed: its compare needs exactness and refuses. */
    {"compare and store of a value binary64 cannot hold",
     CODE(FILD_M32(0),
          FIDIV_M32(4),
          FLD_ST(0),
          FCOM_M32(8),
          FNSTSW_AX,
          MOV_M_EAX(32),
          FCOMP_ST(1),
          FNSTSW_AX,
          MOV_M_EAX(36),
          FST_M32(40),
          FSTP_M64(44)),
     11,
     {1u, 3u, F32_TENTH},
     0},
    /* Ordered compares both ways and equal, memory and register. */
    {"compare results",
     CODE(FLD_M32(0),
          FCOM_M32(4),
          FNSTSW_AX,
          MOV_M_EAX(32),
          FCOM_M32(0),
          FNSTSW_AX,
          MOV_M_EAX(36),
          FLD_M32(4),
          FCOM_ST(1),
          FNSTSW_AX,
          MOV_M_EAX(40),
          FCOMPP,
          FNSTSW_AX,
          MOV_M_EAX(44)),
     14,
     {F32_THREE, F32_TENTH},
     0},
    /* Results outside binary64's normal range keep the helper. */
    {"a product that overflows binary64 and one that underflows",
     CODE(FLD_M64(0), FMUL_M64(0), FSTP_M64(32), FLD_M64(8), FMUL_M64(8), FSTP_M64(40)),
     6,
     {0, 0x7FE00000u, 0, 0x00200000u},
     0},
    /* Rounding to binary32 at an exact tie of the binary64 value. */
    {"stores that round at a binary32 tie",
     CODE(FLD_M64(0), FST_M32(32), FLD_M64(8), FST_M32(36), FLD_M64(16), FSTP_M32(40), FSTP_M32(44), FSTP_M32(48)),
     8,
     /* 1 + 2^-24 (a tie, even below), 1 + 3*2^-24 (a tie, even above), and
        binary32's largest normal. */
     {0x10000000u, F64_HI_ONE, 0x30000000u, F64_HI_ONE, 0xE0000000u, 0x47EFFFFFu},
     0},
    /* 2^60 + 2^36 + 1 is just above a binary32 tie. Rounded to binary64
       first it lands ON the tie and would then round down: the store must
       refuse it, the one value a two-step rounding gets wrong. */
    {"a store just above a binary32 tie",
     CODE(FILD_M64(0), FST_M32(32), FCHS, FSTP_M32(36)),
     4,
     {0x00000001u, 0x10000010u},
     0},
    {"stores past binary32's largest normal",
     CODE(FLD_M64(0), FSTP_M32(32), FLD_M64(8), FSTP_M32(36)),
     4,
     {0xF8000000u, 0x47EFFFFFu, 0, 0x7FE00000u},
     0},
    /* Two thirds rounds up to nearest and down toward zero, at both widths. */
    {"stores under a truncating control word",
     CODE(FLDCW(16), FLD_M32(0), FDIV_M32(4), FST_M32(8), FSTP_M64(24)),
     5,
     {0x40000000u, F32_THREE, 0, 0, CW_TRUNCATE},
     0},
    /* (2^62 + 2^39 + 1) * 2^-189 is 2^-127 + 2^-150 + 2^-189: just above a
       tie between two binary32 subnormals, where the rounding position is
       above the tie test's. Through binary64 it lands on the tie. */
    {"a store just above a binary32 subnormal tie",
     CODE(FILD_M64(0), FMUL_M64(8), FSTP_M32(32)),
     3,
     {0x00000001u, 0x40000080u, 0, 0x34200000u},
     0},
    {"a store below binary32's normal range",
     CODE(FLD_M64(0), FSTP_M32(32), FLD_M64(8), FSTP_M32(36)),
     4,
     {0, 0x38000000u, 0, 0x37F00000u},
     0},
    /* Push and pop edges: FLD ST(i) onto a full stack, FST to an empty
       register, FXCH with an empty register, FCHS/FABS of an empty stack. */
    {"register moves at the stack's edges",
     CODE(FCHS,
          FABS,
          FXCH_ST(1),
          FLD_M32(0),
          FXCH_ST(3),
          FST_ST(5),
          FSTP_ST(2),
          FLD_M32(0),
          FLD_ST(0),
          FXCH_ST(1),
          FCHS,
          FABS,
          FSTP_M32(32)),
     13,
     {F32_THREE},
     0},
    {"a full stack pushed from a register",
     CODE(FLD_M32(0),
          FLD_ST(0),
          FLD_ST(0),
          FLD_ST(0),
          FLD_ST(0),
          FLD_ST(0),
          FLD_ST(0),
          FLD_ST(0),
          FLD_ST(3),
          FXCH_ST(7),
          FSTP_M32(32)),
     11,
     {F32_THREE},
     0},
    /* Exchange and sign of values the helper's long double round trip may
       change: they keep the helper. */
    {"exchange and sign of an infinity and a NaN",
     CODE(FLD_M32(0), FLD_M32(4), FXCH_ST(1), FCHS, FXCH_ST(1), FABS, FSTP_M32(32), FSTP_M32(36)),
     8,
     {F32_INF, F32_SNAN},
     0},
    /* Precision control: double mode applies under PC=double (0x027F) and
       extended, not single. */
    {"double precision control word",
     CODE(FLDCW(16), FLD_M32(0), FDIV_M32(4), FADD_M32(4), FSTP_M64(24)),
     5,
     {F32_ONE, F32_THREE, 0, 0, 0x027Fu},
     0},
};

/* Blocks that end at their own branch, whose exit leaves through the chained
   exit path rather than the block end. */
static const Case kBranchCases[] = {
    {"a chain that ends in a branch",
     CODE(FLD_M32(0), FLD_M32(4), FADD_ST0_ST(1), JMP_NEXT),
     4,
     {F32_ONE, F32_THREE},
     0},
};

static void run_table(const Case *cases, size_t count, void *code, X86pJitExit ok_exit) {
  size_t i;
  for (i = 0; i < count; i++) {
    int before = g_failed;
    size_t n;
    g_leaves = 0;
    for (n = 0; n < sizeof kLeavingCases / sizeof kLeavingCases[0]; n++) {
      g_leaves |= strcmp(cases[i].name, kLeavingCases[n]) == 0;
    }
    run_case(&cases[i], code, ok_exit);
    printf("%s %s%s\n", g_failed == before ? "PASS" : "FAIL", cases[i].name, g_double_arith ? " (binary64 mode)" : "");
  }
}

/*
 * Every condition read from FCOMI's flags, as a SETcc and as the Jcc that ends
 * a block, for each order of the operands and for an empty register, which
 * leaves the flags of the CMP before it. The INC keeps the carry FCOMI left.
 */
static void run_flag_conditions(void *code) {
  static const uint32_t kOperands[][2] = {
      {F32_ONE, F32_THREE}, {F32_THREE, F32_ONE}, {F32_ONE, F32_ONE}, {F32_ONE, F32_QNAN}};
  static const char *const kOrder[] = {"above", "below", "equal", "unordered", "empty"};
  const int before = g_failed;
  unsigned order, cond;
  for (order = 0; order < 5u; order++) {
    g_leaves = order == 4u;
    for (cond = 0; cond < 16u; cond++) {
      const uint8_t source = order == 4u ? 5u : 1u;
      const uint8_t program[] = {FLD_M32(0),
                                 FLD_M32(4),
                                 CMP_EAX_EBX,
                                 FCOMIP_ST(source),
                                 0x0F,
                                 (uint8_t)(0x90u + cond),
                                 0xC1,
                                 INC_EAX,
                                 FLAGS_TO_M(32)};
      const uint8_t branch[] = {FLD_M32(0), FLD_M32(4), CMP_EAX_EBX, FCOMIP_ST(source), (uint8_t)(0x70u + cond), 0x02};
      const uint32_t *operands = kOperands[order == 4u ? 0u : order];
      char name[64];
      Case k;
      memset(&k, 0, sizeof k);
      snprintf(name, sizeof name, "condition %X after an %s FCOMIP", cond, kOrder[order]);
      k.name = name;
      memcpy(k.data, operands, 2u * sizeof *operands);
      memcpy(k.code, program, sizeof program);
      k.code_len = sizeof program;
      k.insns = 9u;
      run_case(&k, code, kX86pJitExitUnsupported);
      memset(k.code, 0, sizeof k.code);
      memcpy(k.code, branch, sizeof branch);
      k.code_len = sizeof branch;
      k.insns = 5u;
      run_case(&k, code, kX86pJitExitBlockEnd);
#if defined(__x86_64__)
      /* Only a condition that reads OF asks the authority. */
      g_checks++;
      if (g_block.cond_helper_calls != (cond < 2u || cond >= 12u ? 1u : 0u)) {
        fail(name, "the condition was not lowered as expected");
      }
#endif
    }
  }
  printf(
      "%s conditions after FCOMIP%s\n", g_failed == before ? "PASS" : "FAIL", g_double_arith ? " (binary64 mode)" : "");
}

/* A fixed sequence, so a failure is the same one every run. */
static uint32_t g_random = 0x2C9277B5u;
static uint32_t next_random(uint32_t below) {
  g_random ^= g_random << 13;
  g_random ^= g_random >> 17;
  g_random ^= g_random << 5;
  return g_random % below;
}

/*
 * Random programs of the inline forms, with integer and SSE moves between
 * them, from a random TOP, occupancy and control word, over operands that
 * include zeroes of both signs, a NaN, an infinity and a denormal, and now and
 * then an address that faults. What the translator proves about the stack
 * (jit_x64_x87_mirror.h) is the interplay of all the forms before, which no
 * table of single edges covers. The program runs to its end through as many
 * blocks as its guards make of it.
 */
#define RANDOM_PROGRAMS 60000u
static void run_random(void *code) {
  static const uint32_t kValues[] = {
      F32_ONE, F32_THREE, F32_ZERO, F32_NEG_ZERO, F32_QNAN, 0x7F800000u, 1u, 0xC2280000u};
  /* All masked: under a word that unmasks an exception the host itself traps,
     in either engine, once these values have raised it. */
  static const uint16_t kControls[] = {0x037Fu, 0x037Fu, 0x037Fu, 0x027Fu, 0x0C7Fu, 0x007Fu, 0x033Fu, 0x0F7Fu};
  /* Each form's bytes; `i` marks a second byte that takes a register number,
     `m` a displacement in the operands. */
  static const struct {
    uint8_t len;
    uint8_t bytes[4];
    char arg;
  } kForms[] = {
      {3, {0xD9, 0x43}, 'm'},
      {3, {0xD9, 0x43}, 'm'},
      {3, {0xDD, 0x43}, 'm'},
      {3, {0xDB, 0x43}, 'm'},
      {2, {0xD9, 0xC0}, 'i'},
      {2, {0xD9, 0xC8}, 'i'},
      {2, {0xD9, 0xE8}, 0},
      {2, {0xD9, 0xEE}, 0},
      {2, {0xD9, 0xE0}, 0},
      {2, {0xD9, 0xE1}, 0},
      {2, {0xD9, 0xFA}, 0},
      {3, {0xD8, 0x43}, 'm'},
      {3, {0xD8, 0x4B}, 'm'},
      {3, {0xD8, 0x73}, 'm'},
      {3, {0xD8, 0x7B}, 'm'},
      {3, {0xDC, 0x4B}, 'm'},
      {2, {0xD8, 0xC0}, 'i'},
      {2, {0xD8, 0xF0}, 'i'},
      {2, {0xDC, 0xE8}, 'i'},
      {2, {0xDE, 0xC0}, 'i'},
      {2, {0xDE, 0xC8}, 'i'},
      {2, {0xDE, 0xF8}, 'i'},
      {2, {0xDD, 0xD0}, 'i'},
      {2, {0xDD, 0xD8}, 'i'},
      {2, {0xDD, 0xD8}, 0},
      {3, {0xD9, 0x53}, 'm'},
      {3, {0xD9, 0x5B}, 'm'},
      {3, {0xD9, 0x5B}, 'm'},
      {3, {0xDD, 0x5B}, 'm'},
      {3, {0xDB, 0x5B}, 'm'},
      {2, {0xDB, 0xE8}, 'i'},
      {2, {0xDF, 0xF0}, 'i'},
      {2, {0xD8, 0xD0}, 'i'},
      {2, {0xDE, 0xD9}, 0},
      {3, {0xD8, 0x5B}, 'm'},
      {2, {0xDF, 0xE0}, 0},
      {3, {0xD9, 0x6B, 28}, 0},
      {1, {0x40}, 0},
      {3, {0x89, 0x43}, 'm'},
      {3, {0x8B, 0x4B}, 'm'},
      {4, {0xF3, 0x0F, 0x10, 0x03}, 0},
      {4, {0xF3, 0x0F, 0x11, 0x03}, 0},
      {2, {0xD9, 0xFE}, 0},
      {2, {0x0F, 0x77}, 0},
      {2, {0x0F, 0x77}, 0},
      {2, {0xD9, 0x06}, 0},
      {2, {0xD9, 0x1E}, 0},
      {2, {0x8B, 0x06}, 0},
  };
  const int before = g_failed;
  unsigned n;
  unsigned blocks = 0u;
  for (n = 0; n < RANDOM_PROGRAMS && g_failed == before; n++) {
    X86pMem mem = jit_x64_harness_mem(g_guest);
    X86pCpu start;
    X86pCpu ci;
    X86pCpu cj;
    Case k;
    char name[192];
    uint8_t after_interp[DATA_BYTES];
    X86pStepStatus interp = kX86pStepOk;
    X86pJitExit exit_code = kX86pJitExitBlockEnd;
    uint32_t end;
    unsigned i;
    unsigned at = 0u;
    memset(&k, 0, sizeof k);
    k.insns = 1u + next_random(18u);
    for (i = 0; i < k.insns; i++) {
      /* The last few forms fault or change what the registers are. */
      const unsigned form = next_random((uint32_t)(sizeof kForms / sizeof kForms[0]) - (next_random(8u) ? 6u : 0u));
      memcpy(k.code + at, kForms[form].bytes, kForms[form].len);
      if (kForms[form].arg == 'm') {
        k.code[at + 2u] = (uint8_t)(4u * next_random(6u));
      } else if (kForms[form].arg == 'i') {
        k.code[at + 1u] = (uint8_t)(kForms[form].bytes[1] + next_random(next_random(4u) ? 3u : 8u));
      }
      at += kForms[form].len;
      if (at > sizeof k.code - 4u) {
        k.insns = i + 1u;
        break;
      }
    }
    k.code_len = at;
    end = GUEST_BASE + at;
    for (i = 0; i < 8u; i++) {
      k.data[i] = kValues[next_random((uint32_t)(sizeof kValues / sizeof kValues[0]))];
    }
    /* What the FLDCW loads, which no store reaches. */
    k.data[7] = kControls[next_random(8u)];
    snprintf(name, sizeof name, "random program %u", n);
    k.name = name;

    seed(&start);
    x86p_x87_set_double_arith(&start.x87, g_double_arith);
    start.x87.control = kControls[next_random(8u)];
    start.x87.top = (uint8_t)next_random(8u);
    {
      const unsigned held = next_random(9u);
      const unsigned scattered = next_random(4u) == 0u;
      for (i = 0; i < X86P_X87_REGS; i++) {
        const unsigned p = (start.x87.top + i) & 7u;
        if (scattered ? next_random(2u) : i < held) {
          start.x87.tag[p] = kX86pX87TagValid;
          start.x87.reg[p] = x86p_x87_reg_from_long_double((long double)next_random(5u) - 1.0L);
        }
      }
    }
    ci = start;
    cj = start;
    load_case(&k);
    while (interp == kX86pStepOk && ci.eip != end) {
      interp = x86p_step(&ci, &mem, NULL);
    }
    memcpy(after_interp, g_guest + DATA_OFF, DATA_BYTES);
    load_case(&k);
    for (i = 0; i <= k.insns && exit_code == kX86pJitExitBlockEnd && cj.eip != end; i++) {
      X86pJitBlock blk;
      char reason[192];
      if (jit_x64_harness_translate(&mem, cj.eip, code, 65536, &blk, reason, sizeof reason) != kX86pJitOk) {
        printf("      %s\n", reason);
        fail(name, "does not translate");
        break;
      }
      exit_code = x86p_jit_enter(&blk, &cj);
      blocks++;
      if (!host_x87_empty()) {
        fail(name, "values were left on the host x87 stack");
      }
      if (x86p_jit_host_state() != blk.host_state) {
        fail(name, "the host x87 control word was left changed");
        (void)x86p_jit_host_state_set(blk.host_state);
      }
    }
    if ((interp == kX86pStepMemoryFault) != (exit_code == kX86pJitExitMemoryFault)) {
      fail(name, "one engine faulted and the other did not");
    }
    if (ci.eip != cj.eip || memcmp(ci.reg, cj.reg, sizeof ci.reg) != 0 || memcmp(ci.xmm, cj.xmm, sizeof ci.xmm) != 0) {
      fail(name, "EIP or a general or XMM register differs");
    }
    if (x86p_eflags(&ci.flags) != x86p_eflags(&cj.flags)) {
      fail(name, "EFLAGS differ");
    }
    same_x87(&k, &ci, &cj);
    if (memcmp(after_interp, g_guest + DATA_OFF, DATA_BYTES) != 0) {
      fail(name, "data page differs");
    }
    g_checks++;
    if (g_failed != before) {
      printf("      TOP %u, control %04X, tags", start.x87.top, start.x87.control);
      for (i = 0; i < X86P_X87_REGS; i++) {
        printf(" %u", start.x87.tag[i]);
      }
      printf("\n      code");
      for (i = 0; i < k.code_len; i++) {
        printf(" %02X", k.code[i]);
      }
      printf("\n      data");
      for (i = 0; i < 8u; i++) {
        printf(" %08X", k.data[i]);
      }
      printf("\n");
    }
  }
  printf("%s %u random programs in %u blocks%s\n",
         g_failed == before ? "PASS" : "FAIL",
         n,
         blocks,
         g_double_arith ? " (binary64 mode)" : "");
}

int main(void) {
  void *code;
  if (!x86p_jit_available()) {
    printf("SKIP: no x86-64 JIT backend on this host\n");
    return 77;
  }
  if (!x87_values_are_emittable()) {
    /* Every case here starts with an x87 value, which a host without an
       admitted value representation (an MSVC long double is binary64)
       refuses at entry: the emitters are not in this build to test. */
    printf("SKIP: this build admits no x87 values to the JIT\n");
    return 77;
  }
  g_guest = jit_x64_harness_guest_init();
  code = jit_x64_harness_code_alloc(65536);
  if (!code) {
    return 1;
  }
  for (g_double_arith = 0; g_double_arith < 2; g_double_arith++) {
    if (g_double_arith && !x86p_x87_double_arith_available()) {
      printf("binary64 mode: not available on this host, its pass skipped\n");
      break;
    }
    jit_x64_harness_set_x87_double(g_double_arith);
    run_table(kCases, sizeof kCases / sizeof kCases[0], code, kX86pJitExitUnsupported);
    run_table(kInlineEdgeCases, sizeof kInlineEdgeCases / sizeof kInlineEdgeCases[0], code, kX86pJitExitUnsupported);
    run_table(kBranchCases, sizeof kBranchCases / sizeof kBranchCases[0], code, kX86pJitExitBlockEnd);
    run_flag_conditions(code);
    run_random(code);
  }
  jit_x64_harness_code_free(code, 65536);
  printf("\n%d check(s), %d failure(s) over %zu x87 edge case(s)\n",
         g_checks,
         g_failed,
         sizeof kCases / sizeof kCases[0] + sizeof kInlineEdgeCases / sizeof kInlineEdgeCases[0] +
             sizeof kBranchCases / sizeof kBranchCases[0]);
  return g_failed ? 1 : 0;
}
