/*
 * test_emit_arm64_vector -- emit_arm64_vector.h's words against an assembler.
 *
 * Each expected word is what `llvm-mc --triple=aarch64 -show-encoding` gives
 * for the text beside it, an assembler written independently of the emitter.
 */
#include "emit_arm64_vector.h"

#include <stdio.h>
#include <string.h>

static int g_checks;
static int g_failed;

static void check_word(const char *text, uint32_t want, const X86pA64Emit *e) {
  uint32_t got = 0u;
  memcpy(&got, e->buf, sizeof got);
  g_checks++;
  if (!x86p_a64_emit_ok(e) || e->len != 4u || got != want) {
    g_failed++;
    printf("    FAIL %s: emitted %08X, the assembler says %08X\n", text, got, want);
  }
}

#define CHECK_WORD(text, want, emission)                                                                               \
  do {                                                                                                                 \
    uint8_t buf[8] = {0};                                                                                              \
    X86pA64Emit e;                                                                                                     \
    x86p_a64_emit_init(&e, buf, sizeof buf);                                                                           \
    emission;                                                                                                          \
    check_word(text, want, &e);                                                                                        \
  } while (0)

#define CHECK_REFUSED(emission)                                                                                        \
  do {                                                                                                                 \
    uint8_t buf[8] = {0};                                                                                              \
    X86pA64Emit e;                                                                                                     \
    x86p_a64_emit_init(&e, buf, sizeof buf);                                                                           \
    emission;                                                                                                          \
    g_checks++;                                                                                                        \
    if (x86p_a64_emit_ok(&e)) {                                                                                        \
      g_failed++;                                                                                                      \
      printf("    FAIL accepted: %s\n", #emission);                                                                    \
    }                                                                                                                  \
  } while (0)

static void test_words_match_the_assembler(void) {
  CHECK_WORD("fadd v1.4s, v2.4s, v3.4s", 0x4E23D441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFadd4s, 1u, 2u, 3u));
  CHECK_WORD("fadd v1.2d, v2.2d, v3.2d", 0x4E63D441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFadd2d, 1u, 2u, 3u));
  CHECK_WORD("fsub v1.4s, v2.4s, v3.4s", 0x4EA3D441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFsub4s, 1u, 2u, 3u));
  CHECK_WORD("fsub v1.2d, v2.2d, v3.2d", 0x4EE3D441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFsub2d, 1u, 2u, 3u));
  CHECK_WORD("fmul v1.4s, v2.4s, v3.4s", 0x6E23DC41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmul4s, 1u, 2u, 3u));
  CHECK_WORD("fmul v1.2d, v2.2d, v3.2d", 0x6E63DC41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmul2d, 1u, 2u, 3u));
  CHECK_WORD("fdiv v1.4s, v2.4s, v3.4s", 0x6E23FC41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFdiv4s, 1u, 2u, 3u));
  CHECK_WORD("fdiv v1.2d, v2.2d, v3.2d", 0x6E63FC41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFdiv2d, 1u, 2u, 3u));
  CHECK_WORD("fcmeq v1.4s, v2.4s, v3.4s", 0x4E23E441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcmeq4s, 1u, 2u, 3u));
  CHECK_WORD("fcmeq v1.2d, v2.2d, v3.2d", 0x4E63E441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcmeq2d, 1u, 2u, 3u));
  CHECK_WORD("fcmge v1.4s, v2.4s, v3.4s", 0x6E23E441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcmge4s, 1u, 2u, 3u));
  CHECK_WORD("fcmge v1.2d, v2.2d, v3.2d", 0x6E63E441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcmge2d, 1u, 2u, 3u));
  CHECK_WORD("fcmgt v1.4s, v2.4s, v3.4s", 0x6EA3E441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcmgt4s, 1u, 2u, 3u));
  CHECK_WORD("fcmgt v1.2d, v2.2d, v3.2d", 0x6EE3E441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcmgt2d, 1u, 2u, 3u));
  CHECK_WORD("facgt v1.4s, v2.4s, v3.4s", 0x6EA3EC41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFacgt4s, 1u, 2u, 3u));
  CHECK_WORD("fsqrt v1.4s, v2.4s", 0x6EA1F841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFsqrt4s, 1u, 2u, 0u));
  CHECK_WORD("fsqrt v1.2d, v2.2d", 0x6EE1F841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFsqrt2d, 1u, 2u, 0u));
  CHECK_WORD("fadd s1, s2, s3", 0x1E232841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFaddS, 1u, 2u, 3u));
  CHECK_WORD("fadd d1, d2, d3", 0x1E632841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFaddD, 1u, 2u, 3u));
  CHECK_WORD("fsub s1, s2, s3", 0x1E233841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFsubS, 1u, 2u, 3u));
  CHECK_WORD("fsub d1, d2, d3", 0x1E633841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFsubD, 1u, 2u, 3u));
  CHECK_WORD("fmul s1, s2, s3", 0x1E230841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmulS, 1u, 2u, 3u));
  CHECK_WORD("fmul d1, d2, d3", 0x1E630841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmulD, 1u, 2u, 3u));
  CHECK_WORD("fdiv s1, s2, s3", 0x1E231841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFdivS, 1u, 2u, 3u));
  CHECK_WORD("fdiv d1, d2, d3", 0x1E631841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFdivD, 1u, 2u, 3u));
  CHECK_WORD("fsqrt s1, s2", 0x1E21C041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFsqrtS, 1u, 2u, 0u));
  CHECK_WORD("fsqrt d1, d2", 0x1E61C041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFsqrtD, 1u, 2u, 0u));
  CHECK_WORD("fcmp s2, s3", 0x1E232040u, x86p_a64_emit_vector(&e, kA64VFcmpS, 0u, 2u, 3u));
  CHECK_WORD("fcmp d2, d3", 0x1E632040u, x86p_a64_emit_vector(&e, kA64VFcmpD, 0u, 2u, 3u));
  CHECK_WORD("cmp x2, w3, sxtw", 0xEB23C05Fu, x86p_a64_emit_vector(&e, (uint32_t)kA64VCmpXWsxtw, 31u, 2u, 3u));
  CHECK_WORD("scvtf s1, w2", 0x1E220041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VScvtfSW, 1u, 2u, 0u));
  CHECK_WORD("scvtf d1, w2", 0x1E620041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VScvtfDW, 1u, 2u, 0u));
  CHECK_WORD("scvtf v1.4s, v2.4s", 0x4E21D841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VScvtf4s, 1u, 2u, 0u));
  CHECK_WORD("scvtf v1.2d, v2.2d", 0x4E61D841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VScvtf2d, 1u, 2u, 0u));
  CHECK_WORD("sshll v1.2d, v2.2s, #0", 0x0F20A441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSxtl2d, 1u, 2u, 0u));
  CHECK_WORD("fcvtl v1.2d, v2.2s", 0x0E617841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtl2d, 1u, 2u, 0u));
  CHECK_WORD("fcvtn v1.2s, v2.2d", 0x0E616841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtn2s, 1u, 2u, 0u));
  CHECK_WORD("fcvt d1, s2", 0x1E22C041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtDS, 1u, 2u, 0u));
  CHECK_WORD("fcvt s1, d2", 0x1E624041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtSD, 1u, 2u, 0u));
  CHECK_WORD("fcvtzs x1, s2", 0x9E380041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtzsXS, 1u, 2u, 0u));
  CHECK_WORD("fcvtzs x1, d2", 0x9E780041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtzsXD, 1u, 2u, 0u));
  CHECK_WORD("fcvtns x1, s2", 0x9E200041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtnsXS, 1u, 2u, 0u));
  CHECK_WORD("fcvtns x1, d2", 0x9E600041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtnsXD, 1u, 2u, 0u));
  CHECK_WORD("fcvtzs v1.4s, v2.4s", 0x4EA1B841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtzs4s, 1u, 2u, 0u));
  CHECK_WORD("fcvtns v1.4s, v2.4s", 0x4E21A841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtns4s, 1u, 2u, 0u));
  CHECK_WORD("fcvtzs v1.2d, v2.2d", 0x4EE1B841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtzs2d, 1u, 2u, 0u));
  CHECK_WORD("fcvtns v1.2d, v2.2d", 0x4E61A841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFcvtns2d, 1u, 2u, 0u));
  CHECK_WORD("xtn v1.2s, v2.2d", 0x0EA12841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VXtn2s, 1u, 2u, 0u));
  CHECK_WORD("and v1.16b, v2.16b, v3.16b", 0x4E231C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VAnd, 1u, 2u, 3u));
  CHECK_WORD("bic v1.16b, v2.16b, v3.16b", 0x4E631C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VBic, 1u, 2u, 3u));
  CHECK_WORD("orr v1.16b, v2.16b, v3.16b", 0x4EA31C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VOrr, 1u, 2u, 3u));
  CHECK_WORD("eor v1.16b, v2.16b, v3.16b", 0x6E231C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VEor, 1u, 2u, 3u));
  CHECK_WORD("bsl v1.16b, v2.16b, v3.16b", 0x6E631C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VBsl, 1u, 2u, 3u));
  CHECK_WORD("mvn v1.16b, v2.16b", 0x6E205841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VMvn, 1u, 2u, 0u));
  CHECK_WORD("uminv s1, v2.4s", 0x6EB1A841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VUminvS4s, 1u, 2u, 0u));
  CHECK_WORD("mov w1, v2.s[2]", 0x0E143C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VUmovWS2, 1u, 2u, 0u));
  CHECK_WORD("ushr v1.4s, v2.4s, #31", 0x6F210441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VUshr4sBy31, 1u, 2u, 0u));
  CHECK_WORD("usra v1.2d, v2.2d, #31", 0x6F611441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VUsra2dBy31, 1u, 2u, 0u));
  CHECK_WORD("ushr v1.2d, v2.2d, #63", 0x6F410441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VUshr2dBy63, 1u, 2u, 0u));
  CHECK_WORD("mul v1.8h, v2.8h, v3.8h", 0x4E639C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VMul8h, 1u, 2u, 3u));
  CHECK_WORD("smax v1.8h, v2.8h, v3.8h", 0x4E636441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSmax8h, 1u, 2u, 3u));
  CHECK_WORD("smin v1.8h, v2.8h, v3.8h", 0x4E636C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSmin8h, 1u, 2u, 3u));
  CHECK_WORD("umax v1.16b, v2.16b, v3.16b", 0x6E236441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VUmax16b, 1u, 2u, 3u));
  CHECK_WORD("umin v1.16b, v2.16b, v3.16b", 0x6E236C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VUmin16b, 1u, 2u, 3u));
  CHECK_WORD("sqxtn v1.4h, v2.4s", 0x0E614841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSqxtn4h, 1u, 2u, 0u));
  CHECK_WORD("sqxtn2 v1.8h, v2.4s", 0x4E614841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSqxtn8h, 1u, 2u, 0u));
  CHECK_WORD("sqxtn v1.8b, v2.8h", 0x0E214841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSqxtn8b, 1u, 2u, 0u));
  CHECK_WORD("sqxtn2 v1.16b, v2.8h", 0x4E214841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSqxtn16b, 1u, 2u, 0u));
  CHECK_WORD("sqxtun v1.8b, v2.8h", 0x2E212841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSqxtun8b, 1u, 2u, 0u));
  CHECK_WORD("sqxtun2 v1.16b, v2.8h", 0x6E212841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSqxtun16b, 1u, 2u, 0u));
  CHECK_WORD("smull v1.4s, v2.4h, v3.4h", 0x0E63C041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSmull4s, 1u, 2u, 3u));
  CHECK_WORD("smull2 v1.4s, v2.8h, v3.8h", 0x4E63C041u, x86p_a64_emit_vector(&e, (uint32_t)kA64VSmull24s, 1u, 2u, 3u));
  CHECK_WORD("addp v1.4s, v2.4s, v3.4s", 0x4EA3BC41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VAddp4s, 1u, 2u, 3u));
  CHECK_WORD("movi v1.16b, #0", 0x4F00E401u, x86p_a64_emit_vector(&e, kA64VMoviZero, 1u, 0u, 0u));
  CHECK_WORD("movi v1.4s, #0x4f, lsl #24", 0x4F0265E1u, x86p_a64_emit_vector(&e, kA64VMovi4s2Pow31, 1u, 0u, 0u));
  CHECK_WORD("movi v1.4s, #0x80, lsl #24", 0x4F046401u, x86p_a64_emit_vector(&e, kA64VMovi4sSign, 1u, 0u, 0u));
  CHECK_WORD("movi v1.4s, #0x80, lsl #16", 0x4F044401u, x86p_a64_emit_vector(&e, kA64VMovi4sLeastNormal, 1u, 0u, 0u));
  CHECK_WORD("fmov v1.4s, #1.0", 0x4F03F601u, x86p_a64_emit_vector(&e, kA64VFmov4sOne, 1u, 0u, 0u));
  CHECK_WORD("ext v1.16b, v2.16b, v3.16b, #5",
             0x6E032841u,
             x86p_a64_emit_vector(&e, (uint32_t)kA64VExt | (5u << 11), 1u, 2u, 3u));
  CHECK_WORD("zip1 v1.16b, v2.16b, v3.16b",
             0x4E033841u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VZip1, 0u), 1u, 2u, 3u));
  CHECK_WORD("zip1 v1.8h, v2.8h, v3.8h",
             0x4E433841u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VZip1, 1u), 1u, 2u, 3u));
  CHECK_WORD("zip1 v1.4s, v2.4s, v3.4s",
             0x4E833841u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VZip1, 2u), 1u, 2u, 3u));
  CHECK_WORD("zip1 v1.2d, v2.2d, v3.2d",
             0x4EC33841u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VZip1, 3u), 1u, 2u, 3u));
  CHECK_WORD("zip2 v1.16b, v2.16b, v3.16b",
             0x4E037841u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VZip2, 0u), 1u, 2u, 3u));
  CHECK_WORD("zip2 v1.8h, v2.8h, v3.8h",
             0x4E437841u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VZip2, 1u), 1u, 2u, 3u));
  CHECK_WORD("zip2 v1.4s, v2.4s, v3.4s",
             0x4E837841u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VZip2, 2u), 1u, 2u, 3u));
  CHECK_WORD("zip2 v1.2d, v2.2d, v3.2d",
             0x4EC37841u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VZip2, 3u), 1u, 2u, 3u));
  CHECK_WORD("add v1.16b, v2.16b, v3.16b",
             0x4E238441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VAdd, 0u), 1u, 2u, 3u));
  CHECK_WORD("add v1.8h, v2.8h, v3.8h",
             0x4E638441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VAdd, 1u), 1u, 2u, 3u));
  CHECK_WORD("add v1.4s, v2.4s, v3.4s",
             0x4EA38441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VAdd, 2u), 1u, 2u, 3u));
  CHECK_WORD("add v1.2d, v2.2d, v3.2d",
             0x4EE38441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VAdd, 3u), 1u, 2u, 3u));
  CHECK_WORD("sub v1.16b, v2.16b, v3.16b",
             0x6E238441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VSub, 0u), 1u, 2u, 3u));
  CHECK_WORD("sub v1.8h, v2.8h, v3.8h",
             0x6E638441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VSub, 1u), 1u, 2u, 3u));
  CHECK_WORD("sub v1.4s, v2.4s, v3.4s",
             0x6EA38441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VSub, 2u), 1u, 2u, 3u));
  CHECK_WORD("sub v1.2d, v2.2d, v3.2d",
             0x6EE38441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VSub, 3u), 1u, 2u, 3u));
  CHECK_WORD("cmeq v1.16b, v2.16b, v3.16b",
             0x6E238C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VCmeq, 0u), 1u, 2u, 3u));
  CHECK_WORD("cmeq v1.8h, v2.8h, v3.8h",
             0x6E638C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VCmeq, 1u), 1u, 2u, 3u));
  CHECK_WORD("cmeq v1.4s, v2.4s, v3.4s",
             0x6EA38C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VCmeq, 2u), 1u, 2u, 3u));
  CHECK_WORD("cmgt v1.16b, v2.16b, v3.16b",
             0x4E233441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VCmgt, 0u), 1u, 2u, 3u));
  CHECK_WORD("cmgt v1.8h, v2.8h, v3.8h",
             0x4E633441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VCmgt, 1u), 1u, 2u, 3u));
  CHECK_WORD("cmgt v1.4s, v2.4s, v3.4s",
             0x4EA33441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VCmgt, 2u), 1u, 2u, 3u));
  CHECK_WORD("sqadd v1.16b, v2.16b, v3.16b",
             0x4E230C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VSqadd, 0u), 1u, 2u, 3u));
  CHECK_WORD("sqadd v1.8h, v2.8h, v3.8h",
             0x4E630C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VSqadd, 1u), 1u, 2u, 3u));
  CHECK_WORD("uqadd v1.16b, v2.16b, v3.16b",
             0x6E230C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VUqadd, 0u), 1u, 2u, 3u));
  CHECK_WORD("uqadd v1.8h, v2.8h, v3.8h",
             0x6E630C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VUqadd, 1u), 1u, 2u, 3u));
  CHECK_WORD("sqsub v1.16b, v2.16b, v3.16b",
             0x4E232C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VSqsub, 0u), 1u, 2u, 3u));
  CHECK_WORD("sqsub v1.8h, v2.8h, v3.8h",
             0x4E632C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VSqsub, 1u), 1u, 2u, 3u));
  CHECK_WORD("uqsub v1.16b, v2.16b, v3.16b",
             0x6E232C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VUqsub, 0u), 1u, 2u, 3u));
  CHECK_WORD("uqsub v1.8h, v2.8h, v3.8h",
             0x6E632C41u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VUqsub, 1u), 1u, 2u, 3u));
  CHECK_WORD("urhadd v1.16b, v2.16b, v3.16b",
             0x6E231441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VUrhadd, 0u), 1u, 2u, 3u));
  CHECK_WORD("urhadd v1.8h, v2.8h, v3.8h",
             0x6E631441u,
             x86p_a64_emit_vector(&e, (uint32_t)x86p_a64_vector_size(kA64VUrhadd, 1u), 1u, 2u, 3u));
  CHECK_WORD("mov v1.h[7], v2.h[3]", 0x6E1E3441u, x86p_a64_emit_insert_lane(&e, 1u, 1u, 7u, 2u, 3u));
  CHECK_WORD("mov v1.s[3], v2.s[2]", 0x6E1C4441u, x86p_a64_emit_insert_lane(&e, 2u, 1u, 3u, 2u, 2u));
  CHECK_WORD("mov v1.s[1], v2.s[0]", 0x6E0C0441u, x86p_a64_emit_insert_lane(&e, 2u, 1u, 1u, 2u, 0u));
  CHECK_WORD("mov v1.d[1], v2.d[0]", 0x6E180441u, x86p_a64_emit_insert_lane(&e, 3u, 1u, 1u, 2u, 0u));
  CHECK_WORD("mov v1.d[0], v2.d[1]", 0x6E084441u, x86p_a64_emit_insert_lane(&e, 3u, 1u, 0u, 2u, 1u));
  CHECK_WORD("dup v1.4s, v2.s[3]", 0x4E1C0441u, x86p_a64_emit_dup_lane(&e, 2u, 1u, 2u, 3u));
  CHECK_WORD("dup v1.2d, v2.d[1]", 0x4E180441u, x86p_a64_emit_dup_lane(&e, 3u, 1u, 2u, 1u));
  CHECK_WORD("shl v1.8h, v2.8h, #0", 0x4F105441u, x86p_a64_emit_vector_shift(&e, kA64VShl, 1u, 1u, 2u, 0u));
  CHECK_WORD("shl v1.8h, v2.8h, #15", 0x4F1F5441u, x86p_a64_emit_vector_shift(&e, kA64VShl, 1u, 1u, 2u, 15u));
  CHECK_WORD("shl v1.4s, v2.4s, #0", 0x4F205441u, x86p_a64_emit_vector_shift(&e, kA64VShl, 2u, 1u, 2u, 0u));
  CHECK_WORD("shl v1.4s, v2.4s, #31", 0x4F3F5441u, x86p_a64_emit_vector_shift(&e, kA64VShl, 2u, 1u, 2u, 31u));
  CHECK_WORD("shl v1.2d, v2.2d, #0", 0x4F405441u, x86p_a64_emit_vector_shift(&e, kA64VShl, 3u, 1u, 2u, 0u));
  CHECK_WORD("shl v1.2d, v2.2d, #63", 0x4F7F5441u, x86p_a64_emit_vector_shift(&e, kA64VShl, 3u, 1u, 2u, 63u));
  CHECK_WORD("ushr v1.8h, v2.8h, #1", 0x6F1F0441u, x86p_a64_emit_vector_shift(&e, kA64VUshr, 1u, 1u, 2u, 1u));
  CHECK_WORD("ushr v1.8h, v2.8h, #16", 0x6F100441u, x86p_a64_emit_vector_shift(&e, kA64VUshr, 1u, 1u, 2u, 16u));
  CHECK_WORD("ushr v1.4s, v2.4s, #1", 0x6F3F0441u, x86p_a64_emit_vector_shift(&e, kA64VUshr, 2u, 1u, 2u, 1u));
  CHECK_WORD("ushr v1.4s, v2.4s, #32", 0x6F200441u, x86p_a64_emit_vector_shift(&e, kA64VUshr, 2u, 1u, 2u, 32u));
  CHECK_WORD("ushr v1.2d, v2.2d, #1", 0x6F7F0441u, x86p_a64_emit_vector_shift(&e, kA64VUshr, 3u, 1u, 2u, 1u));
  CHECK_WORD("ushr v1.2d, v2.2d, #64", 0x6F400441u, x86p_a64_emit_vector_shift(&e, kA64VUshr, 3u, 1u, 2u, 64u));
  CHECK_WORD("sshr v1.8h, v2.8h, #1", 0x4F1F0441u, x86p_a64_emit_vector_shift(&e, kA64VSshr, 1u, 1u, 2u, 1u));
  CHECK_WORD("sshr v1.8h, v2.8h, #16", 0x4F100441u, x86p_a64_emit_vector_shift(&e, kA64VSshr, 1u, 1u, 2u, 16u));
  CHECK_WORD("sshr v1.4s, v2.4s, #1", 0x4F3F0441u, x86p_a64_emit_vector_shift(&e, kA64VSshr, 2u, 1u, 2u, 1u));
  CHECK_WORD("sshr v1.4s, v2.4s, #32", 0x4F200441u, x86p_a64_emit_vector_shift(&e, kA64VSshr, 2u, 1u, 2u, 32u));
  CHECK_WORD("sshr v1.2d, v2.2d, #1", 0x4F7F0441u, x86p_a64_emit_vector_shift(&e, kA64VSshr, 3u, 1u, 2u, 1u));
  CHECK_WORD("sshr v1.2d, v2.2d, #64", 0x4F400441u, x86p_a64_emit_vector_shift(&e, kA64VSshr, 3u, 1u, 2u, 64u));
  CHECK_WORD("fmax v1.4s, v2.4s, v3.4s", 0x4E23F441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmax4s, 1u, 2u, 3u));
  CHECK_WORD("fmax v1.2d, v2.2d, v3.2d", 0x4E63F441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmax2d, 1u, 2u, 3u));
  CHECK_WORD("fmax s1, s2, s3", 0x1E234841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmaxS, 1u, 2u, 3u));
  CHECK_WORD("fmax d1, d2, d3", 0x1E634841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmaxD, 1u, 2u, 3u));
  CHECK_WORD("fmin v1.4s, v2.4s, v3.4s", 0x4EA3F441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmin4s, 1u, 2u, 3u));
  CHECK_WORD("fmin v1.2d, v2.2d, v3.2d", 0x4EE3F441u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFmin2d, 1u, 2u, 3u));
  CHECK_WORD("fmin s1, s2, s3", 0x1E235841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFminS, 1u, 2u, 3u));
  CHECK_WORD("fmin d1, d2, d3", 0x1E635841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VFminD, 1u, 2u, 3u));
  CHECK_WORD("uzp1 v1.4s, v2.4s, v3.4s",
             0x4E831841u,
             x86p_a64_emit_vector(&e, x86p_a64_vector_size(kA64VUzp1, 2u), 1u, 2u, 3u));
  CHECK_WORD("uzp2 v1.4s, v2.4s, v3.4s",
             0x4E835841u,
             x86p_a64_emit_vector(&e, x86p_a64_vector_size(kA64VUzp2, 2u), 1u, 2u, 3u));
  CHECK_WORD("trn1 v1.4s, v2.4s, v3.4s",
             0x4E832841u,
             x86p_a64_emit_vector(&e, x86p_a64_vector_size(kA64VTrn1, 2u), 1u, 2u, 3u));
  CHECK_WORD("trn2 v1.4s, v2.4s, v3.4s",
             0x4E836841u,
             x86p_a64_emit_vector(&e, x86p_a64_vector_size(kA64VTrn2, 2u), 1u, 2u, 3u));
  CHECK_WORD("rev64 v1.4s, v2.4s", 0x4EA00841u, x86p_a64_emit_vector(&e, (uint32_t)kA64VRev644s, 1u, 2u, 0u));
  CHECK_WORD("mov v1.8b, v2.8b", 0x0EA21C41u, x86p_a64_emit_vector(&e, (uint32_t)kA64VMovLow, 1u, 2u, 2u));
  CHECK_WORD("zip1 v1.2d, v2.2d, v3.2d",
             0x4EC33841u,
             x86p_a64_emit_vector(&e, x86p_a64_vector_size(kA64VZip1, 3u), 1u, 2u, 3u));
  CHECK_WORD("ldr s1, [x19, #12]", 0xBD400E61u, x86p_a64_emit_load_v(&e, 4u, 1u, kA64X19, 12));
  CHECK_WORD("str s1, [x11, #12]", 0xBD000D61u, x86p_a64_emit_store_v(&e, 4u, kA64X11, 12, 1u));
  CHECK_WORD("ldr d1, [x19, #8]", 0xFD400661u, x86p_a64_emit_load_v(&e, 8u, 1u, kA64X19, 8));
  CHECK_WORD("str d1, [x11, #8]", 0xFD000561u, x86p_a64_emit_store_v(&e, 8u, kA64X11, 8, 1u));
  CHECK_WORD("ldr q1, [x19, #432]", 0x3DC06E61u, x86p_a64_emit_load_v(&e, 16u, 1u, kA64X19, 432));
  CHECK_WORD("str q1, [x11, #432]", 0x3D806D61u, x86p_a64_emit_store_v(&e, 16u, kA64X11, 432, 1u));
  CHECK_WORD("ldur q1, [x19, #8]", 0x3CC08261u, x86p_a64_emit_load_v(&e, 16u, 1u, kA64X19, 8));
  CHECK_WORD("stur s1, [x11, #-4]", 0xBC1FC161u, x86p_a64_emit_store_v(&e, 4u, kA64X11, -4, 1u));
  CHECK_WORD("ldur d1, [x11, #-256]", 0xFC500161u, x86p_a64_emit_load_v(&e, 8u, 1u, kA64X11, -256));
}

static void test_what_cannot_be_encoded_is_refused(void) {
  CHECK_REFUSED(x86p_a64_emit_vector_shift(&e, kA64VShl, 2u, 1u, 2u, 32u));
  CHECK_REFUSED(x86p_a64_emit_vector_shift(&e, kA64VUshr, 2u, 1u, 2u, 0u));
  CHECK_REFUSED(x86p_a64_emit_vector_shift(&e, kA64VSshr, 1u, 1u, 2u, 17u));
  CHECK_REFUSED(x86p_a64_emit_load_v(&e, 16u, 1u, kA64X19, 264));
  CHECK_REFUSED(x86p_a64_emit_store_v(&e, 4u, kA64X19, -260, 1u));
  CHECK_REFUSED(x86p_a64_emit_load_v(&e, 4u, 1u, kA64X19, 4 * 4096));
}

/* The words are llvm-mc's for the text beside them. */
static void test_a_call_stores_and_loads_the_vector_registers(void) {
  static const uint32_t want[] = {
      0xAD03C670u, /* stp q16, q17, [x19, #112] */
      0x3D802A73u, /* str q19, [x19, #160] */
      0xD51B441Fu, /* msr fpcr, xzr */
      0xD63F0060u, /* blr x3 */
      0x528000C9u, /* mov w9, #6 */
      0xD51B4409u, /* msr fpcr, x9 */
      0xAD43C670u, /* ldp q16, q17, [x19, #112] */
      0xAD455273u, /* ldp q19, q20, [x19, #160] */
  };
  uint8_t buf[64];
  X86pA64Emit e;
  x86p_a64_emit_init(&e, buf, sizeof buf);
  e.vectors.on = 1;
  e.vectors.x86_math = 1;
  e.vectors.base = kA64X19;
  e.vectors.disp = 112;
  e.vectors.valid = 0x1Bu;
  e.vectors.dirty = 0x0Bu;
  x86p_a64_emit_blr(&e, kA64X3);
  g_checks++;
  if (!x86p_a64_emit_ok(&e) || e.len != sizeof want || memcmp(buf, want, sizeof want) != 0) {
    g_failed++;
    printf("    FAIL the registers around a call: %zu byte(s)\n", e.len);
  }
}

int main(void) {
  test_words_match_the_assembler();
  test_a_call_stores_and_loads_the_vector_registers();
  test_what_cannot_be_encoded_is_refused();
  printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}
