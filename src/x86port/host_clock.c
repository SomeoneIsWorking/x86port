#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L /* clock_gettime under a strict C11 */
#endif
#include "host_clock.h"

#if defined(_WIN32)
#include <windows.h>

uint64_t x86p_host_clock_ns(void) {
  LARGE_INTEGER ticks;
  LARGE_INTEGER rate;
  QueryPerformanceCounter(&ticks);
  QueryPerformanceFrequency(&rate);
  const uint64_t count = (uint64_t)ticks.QuadPart;
  const uint64_t hz = (uint64_t)rate.QuadPart;
  return count / hz * 1000000000u + count % hz * 1000000000u / hz;
}
#else
#include <time.h>

uint64_t x86p_host_clock_ns(void) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (uint64_t)now.tv_sec * 1000000000u + (uint64_t)now.tv_nsec;
}
#endif
