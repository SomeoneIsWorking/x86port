/* RCPPS, RCPSS, RSQRTPS and RSQRTSS. The architecture bounds their relative error at 1.5 * 2^-12 and
 * leaves the bits to each processor's tables, which differ between vendors. An x86 host runs its own
 * instruction; any other computes the rounded quotient, which lies inside that bound. */
#ifndef X86PORT_SIMD_APPROX_H
#define X86PORT_SIMD_APPROX_H

#ifdef __cplusplus
extern "C" {
#endif

/* Four lanes of 1/x or 1/sqrt(x) from `src` into `dst`. */
void x86p_simd_rcpps(void *dst, const void *src);
void x86p_simd_rsqrtps(void *dst, const void *src);
float x86p_simd_rcpss(float x);
float x86p_simd_rsqrtss(float x);

#ifdef __cplusplus
}
#endif

#endif
