#pragma once

#include <stdint.h>

/* The host's monotonic clock, in nanoseconds from an arbitrary start. */
uint64_t x86p_host_clock_ns(void);
