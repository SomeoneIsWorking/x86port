/* slice_recorder.c -- see slice_recorder.h. Everything the child does after the
   fork may run in a signal handler: system calls and memory mapped beforehand. */
#define _GNU_SOURCE
#include "slice_recorder.h"

#include "slice_file.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define GUEST_PAGES ((size_t)1 << 20)
#define GUEST_SPAN (GUEST_PAGES * X86P_SLICE_PAGE)
/* What a slice may touch, change in calls, and one call may touch. */
#define MAX_PAGES ((size_t)1 << 16)
#define MAX_LOG_BYTES ((size_t)256 << 20)
#define MAX_CALL_PAGES ((size_t)1 << 14)
#define CALL_SECONDS 5u

typedef struct Recorder {
  X86pSliceRequest request;
  char path[PATH_MAX];
  X86pCpu start;
  X86pCpu before_call;
  int in_call;
  uint32_t calls;
  /* First touched, in order, as they were; `index` is a page's place plus one. */
  X86pSlicePage *pages;
  uint32_t *index;
  size_t page_count;
  /* Bumped when every page is made inaccessible again; a page is open while its mark is the epoch. */
  uint32_t *open;
  uint32_t epoch;
  /* The pages the current call touched, as they were before it. */
  X86pSlicePage *call_pages;
  size_t call_page_count;
  uint8_t *log;
  size_t log_bytes;
} Recorder;

static Recorder recorder;

static void *map_zeroed(size_t bytes) {
  void *const p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  return p == MAP_FAILED ? NULL : p;
}

_Noreturn static void give_up(const char *why) {
  static const char prefix[] = "slice recorder: ";
  (void)!write(STDERR_FILENO, prefix, sizeof prefix - 1u);
  (void)!write(STDERR_FILENO, why, strlen(why));
  (void)!write(STDERR_FILENO, "\n", 1u);
  _exit(3);
}

static uint8_t *host_page(uint32_t page) {
  return recorder.request.mem->host + (size_t)page * X86P_SLICE_PAGE;
}

/* Every guest page faults until it is touched again. */
static void close_pages(void) {
  if (mprotect(recorder.request.mem->host, GUEST_SPAN, PROT_NONE) != 0) {
    give_up("cannot close the guest's pages");
  }
  recorder.epoch++;
}

/* The first touch keeps the page and gives the child one of its own in place of any it shares with the game. */
static void keep_page(uint32_t page) {
  uint8_t *const host = host_page(page);
  X86pSlicePage *kept;
  if (recorder.page_count == MAX_PAGES) {
    give_up("the slice touches too many pages");
  }
  kept = &recorder.pages[recorder.page_count++];
  recorder.index[page] = (uint32_t)recorder.page_count;
  kept->address = page * X86P_SLICE_PAGE;
  if (mprotect(host, X86P_SLICE_PAGE, PROT_READ) != 0) {
    give_up("cannot read a guest page");
  }
  memcpy(kept->bytes, host, X86P_SLICE_PAGE);
  if (mmap(host, X86P_SLICE_PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != host) {
    give_up("cannot replace a guest page");
  }
  memcpy(host, kept->bytes, X86P_SLICE_PAGE);
}

/* 1 when the fault was a page to open. */
static int open_page(uintptr_t fault) {
  const uintptr_t base = (uintptr_t)recorder.request.mem->host;
  uint32_t page;
  if (fault < base || fault - base >= GUEST_SPAN) {
    return 0;
  }
  page = (uint32_t)((fault - base) / X86P_SLICE_PAGE);
  if (recorder.open[page] == recorder.epoch ||
      !recorder.request.accessible(page * X86P_SLICE_PAGE, recorder.request.user)) {
    return 0;
  }
  if (!recorder.index[page]) {
    keep_page(page);
  } else if (mprotect(host_page(page), X86P_SLICE_PAGE, PROT_READ | PROT_WRITE) != 0) {
    give_up("cannot open a guest page");
  }
  recorder.open[page] = recorder.epoch;
  if (recorder.in_call) {
    X86pSlicePage *before;
    if (recorder.call_page_count == MAX_CALL_PAGES) {
      give_up("a call touches too many pages");
    }
    before = &recorder.call_pages[recorder.call_page_count++];
    before->address = page * X86P_SLICE_PAGE;
    memcpy(before->bytes, host_page(page), X86P_SLICE_PAGE);
  }
  return 1;
}

static void put(int file, const void *bytes, size_t count) {
  const uint8_t *at = (const uint8_t *)bytes;
  while (count) {
    const ssize_t n = write(file, at, count);
    if (n <= 0) {
      give_up("cannot write the slice");
    }
    at += n;
    count -= (size_t)n;
  }
}

/* The slice ends with the thread in `end` and guest memory as it is. */
_Noreturn static void finish(const X86pCpu *end) {
  X86pSliceHeader header = {.magic = X86P_SLICE_MAGIC, .version = X86P_SLICE_VERSION};
  const int file = open(recorder.path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  X86pSliceCpu state;
  size_t i;
  if (file < 0) {
    give_up("cannot create the slice's file");
  }
  if (mprotect(recorder.request.mem->host, GUEST_SPAN, PROT_READ) != 0) {
    give_up("cannot read the guest's memory");
  }
  header.thread = recorder.request.thread;
  header.pages = (uint32_t)recorder.page_count;
  header.calls = recorder.calls;
  for (i = 0; i < recorder.page_count; i++) {
    const X86pSlicePage *const kept = &recorder.pages[i];
    header.finals += memcmp(kept->bytes, recorder.request.mem->host + kept->address, X86P_SLICE_PAGE) != 0;
  }
  put(file, &header, sizeof header);
  if (!x86p_slice_cpu_save(&state, &recorder.start)) {
    give_up("cannot save the CPU");
  }
  put(file, &state, sizeof state);
  put(file, recorder.pages, recorder.page_count * sizeof *recorder.pages);
  put(file, recorder.log, recorder.log_bytes);
  if (!x86p_slice_cpu_save(&state, end)) {
    give_up("cannot save the CPU");
  }
  put(file, &state, sizeof state);
  for (i = 0; i < recorder.page_count; i++) {
    const X86pSlicePage *const kept = &recorder.pages[i];
    if (memcmp(kept->bytes, recorder.request.mem->host + kept->address, X86P_SLICE_PAGE) != 0) {
      put(file, &kept->address, sizeof kept->address);
      put(file, recorder.request.mem->host + kept->address, X86P_SLICE_PAGE);
    }
  }
  (void)close(file);
  _exit(0);
}

void x86p_slice_stop(void) {
  size_t i;
  if (!recorder.in_call) {
    give_up("the slice failed outside a host call");
  }
  for (i = 0; i < recorder.call_page_count; i++) {
    memcpy(host_page(recorder.call_pages[i].address / X86P_SLICE_PAGE), recorder.call_pages[i].bytes, X86P_SLICE_PAGE);
  }
  recorder.in_call = 0;
  finish(&recorder.before_call);
}

static void on_fault(int signal, siginfo_t *info, void *context) {
  (void)signal;
  (void)context;
  if (!open_page((uintptr_t)info->si_addr)) {
    x86p_slice_stop();
  }
}

static void on_end(int signal) {
  (void)signal;
  x86p_slice_stop();
}

static int prepare(void) {
  recorder.pages = (X86pSlicePage *)map_zeroed(MAX_PAGES * sizeof *recorder.pages);
  recorder.call_pages = (X86pSlicePage *)map_zeroed(MAX_CALL_PAGES * sizeof *recorder.call_pages);
  recorder.index = (uint32_t *)map_zeroed(GUEST_PAGES * sizeof *recorder.index);
  recorder.open = (uint32_t *)map_zeroed(GUEST_PAGES * sizeof *recorder.open);
  recorder.log = (uint8_t *)map_zeroed(MAX_LOG_BYTES);
  return recorder.pages && recorder.call_pages && recorder.index && recorder.open && recorder.log;
}

static void handle_signals(void) {
  struct sigaction fault = {0};
  struct sigaction end = {0};
  fault.sa_sigaction = on_fault;
  fault.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
  end.sa_handler = on_end;
  end.sa_flags = SA_ONSTACK;
  if (sigaction(SIGSEGV, &fault, NULL) != 0 || sigaction(SIGALRM, &end, NULL) != 0 ||
      sigaction(SIGABRT, &end, NULL) != 0) {
    give_up("cannot handle signals");
  }
}

int x86p_slice_begin(const X86pSliceRequest *request, const X86pCpu *cpu) {
  const pid_t child = fork();
  if (child != 0) {
    return child < 0 ? -1 : 0;
  }
  recorder.request = *request;
  recorder.start = *cpu;
  (void)snprintf(recorder.path, sizeof recorder.path, "%s", request->path);
  if (!prepare()) {
    give_up("no memory");
  }
  handle_signals();
  close_pages();
  return 1;
}

void x86p_slice_call_begin(const X86pCpu *cpu) {
  recorder.before_call = *cpu;
  recorder.call_page_count = 0u;
  if (recorder.calls == recorder.request.calls) {
    finish(cpu);
  }
  close_pages();
  recorder.in_call = 1;
  (void)alarm(CALL_SECONDS);
}

static void log_bytes(const void *bytes, size_t count) {
  const size_t rounded = (count + 3u) & ~(size_t)3u;
  if (rounded > MAX_LOG_BYTES - recorder.log_bytes) {
    give_up("the calls write too much");
  }
  memcpy(recorder.log + recorder.log_bytes, bytes, count);
  recorder.log_bytes += rounded;
}

/* One write for each run of changed bytes, runs less than a word apart joined. */
static uint32_t log_changes(const X86pSlicePage *before) {
  const uint8_t *const now = host_page(before->address / X86P_SLICE_PAGE);
  uint32_t writes = 0u;
  uint32_t at = 0u;
  while (at < X86P_SLICE_PAGE) {
    X86pSliceWrite entry;
    uint32_t end;
    uint32_t next;
    if (now[at] == before->bytes[at]) {
      at++;
      continue;
    }
    end = at + 1u;
    for (next = end; next < X86P_SLICE_PAGE && next < end + 4u; next++) {
      if (now[next] != before->bytes[next]) {
        end = next + 1u;
      }
    }
    entry.address = before->address + at;
    entry.bytes = end - at;
    log_bytes(&entry, sizeof entry);
    log_bytes(now + at, entry.bytes);
    writes++;
    at = end;
  }
  return writes;
}

void x86p_slice_call_end(const X86pCpu *cpu, int leaf) {
  const size_t entry_at = recorder.log_bytes;
  X86pSliceCall call;
  size_t i;
  (void)alarm(0u);
  recorder.in_call = 0;
  memset(&call, 0, sizeof call);
  call.eip = recorder.before_call.eip;
  call.leaf = leaf ? 1u : 0u;
  memcpy(call.reg, cpu->reg, sizeof call.reg);
  call.return_eip = cpu->eip;
  log_bytes(&call, sizeof call);
  for (i = 0; i < recorder.call_page_count; i++) {
    call.writes += log_changes(&recorder.call_pages[i]);
  }
  memcpy(recorder.log + entry_at, &call, sizeof call);
  recorder.calls++;
}
