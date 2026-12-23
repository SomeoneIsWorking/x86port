#include "simd_approx.h"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>

void x86p_simd_rcpps(void *dst, const void *src) {
  _mm_storeu_ps((float *)dst, _mm_rcp_ps(_mm_loadu_ps((const float *)src)));
}

void x86p_simd_rsqrtps(void *dst, const void *src) {
  _mm_storeu_ps((float *)dst, _mm_rsqrt_ps(_mm_loadu_ps((const float *)src)));
}

float x86p_simd_rcpss(float x) {
  return _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x)));
}

float x86p_simd_rsqrtss(float x) {
  return _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));
}

#else

#include "simd_packed.h"

#include <math.h>
#include <string.h>

/* Zero for zero and for a denormal, which the instructions read as zero of its sign. */
static float without_denormal(float x) {
  return fpclassify(x) == FP_SUBNORMAL ? copysignf(0.0f, x) : x;
}

float x86p_simd_rcpss(float x) {
  return without_denormal(x86p_sse_nan_result(x, x, 1.0f / without_denormal(x)));
}

float x86p_simd_rsqrtss(float x) {
  return x86p_sse_nan_result(x, x, 1.0f / sqrtf(without_denormal(x)));
}

void x86p_simd_rcpps(void *dst, const void *src) {
  float v[4];
  memcpy(v, src, sizeof v);
  for (unsigned i = 0; i < 4u; i++) {
    v[i] = x86p_simd_rcpss(v[i]);
  }
  memcpy(dst, v, sizeof v);
}

void x86p_simd_rsqrtps(void *dst, const void *src) {
  float v[4];
  memcpy(v, src, sizeof v);
  for (unsigned i = 0; i < 4u; i++) {
    v[i] = x86p_simd_rsqrtss(v[i]);
  }
  memcpy(dst, v, sizeof v);
}

#endif
