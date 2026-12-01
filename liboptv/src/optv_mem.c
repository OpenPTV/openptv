#include "optv_mem.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <time.h>

/* OPTV_FORCE_LINUX and the path macros below are for testing the Linux code
   on other systems. */
#if defined(__APPLE__) && !defined(OPTV_FORCE_LINUX)
  #define OPTV_MACOS
#endif

#if defined(_WIN32)
  #include <windows.h>
#elif defined(OPTV_MACOS)
  #include <sys/types.h>
  #include <sys/sysctl.h>
  #include <mach/mach.h>
#else
  #include <unistd.h>
#endif

#define OPTV_ERR_LEN 2048

/* The user limit lives in the process environment, not in a static variable:
   every Python extension module carries its own copy of this library, and the
   environment is the one place they all share. */
#define LIMIT_ENV "OPTV_MEMORY_LIMIT_BYTES"
static size_t reserved = 0;
static char last_error[OPTV_ERR_LEN] = "";
static int error_is_memory = 0;
static char last_warning[OPTV_ERR_LEN] = "";

#define MEGABYTE ((size_t) 1024 * 1024)

/* The automatic limit never goes below this (or 25% of physical memory, if that
   is less): small problems may always run. */
#define MIN_AUTO_LIMIT (256 * MEGABYTE)

/* Asking the system for available memory is too slow to do on each of the 
   many small reservations, so the automatic limit is kept until this much was
   reserved since, or it is over a second old. */
#define SNAPSHOT_BYTES (64 * MEGABYTE)
static size_t snap_limit = 0, snap_reserved = 0;
static time_t snap_time = 0;

#if !defined(_WIN32) && !defined(OPTV_MACOS)
#ifndef OPTV_MEMINFO
  #define OPTV_MEMINFO "/proc/meminfo"
#endif
#ifndef OPTV_CGROUP
  #define OPTV_CGROUP "/sys/fs/cgroup"
#endif

/* Reads the number following `key` at the beginning of a line, or the number
   that begins the file if key is NULL. Returns 0 if it isn't there (note that
   an unlimited cgroup holds the word "max" instead of a number). */
static int read_number(const char *path, const char *key, double *out) {
    char line[256];
    size_t len = key ? strlen(key) : 0;
    int found = 0;
    FILE *f = fopen(path, "r");
    
    if (f == NULL) return 0;
    while (!found && fgets(line, sizeof(line), f) != NULL) {
        if (key == NULL || strncmp(line, key, len) == 0)
            found = (sscanf(line + len, " %lf", out) == 1);
        if (key == NULL) break;
    }
    fclose(f);
    return found;
}

/* Room left in a container's memory allowance. Page cache is reclaimable. */
static int cgroup_room(const char *max_path, const char *used_path, 
    const char *stat_path, const char *cache_key, double *out)
{
    double max, used, cache = 0;
    
    if (!read_number(max_path, NULL, &max) || 
        !read_number(used_path, NULL, &used)) return 0;
    read_number(stat_path, cache_key, &cache);
    *out = max - used + cache;
    if (*out > max) *out = max;
    if (*out < 0) *out = 0;
    return 1;
}
#endif

size_t optv_physical_memory(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (size_t) st.ullTotalPhys;
    return 0;
#elif defined(OPTV_MACOS)
    unsigned long long mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0)
        return (size_t) mem;
    return 0;
#else
    long pages = sysconf(_SC_PHYS_PAGES), psize = sysconf(_SC_PAGE_SIZE);
    double total = 0, allowed;
    
    if (pages > 0 && psize > 0) total = (double) pages * (double) psize;
    
    /* In a container only the allowance counts (cgroup v2, or else v1). */
    if ((read_number(OPTV_CGROUP "/memory.max", NULL, &allowed) ||
         read_number(OPTV_CGROUP "/memory/memory.limit_in_bytes", NULL, 
             &allowed)) && (total == 0 || allowed < total)) total = allowed;
    return (size_t) total;
#endif
}

void optv_set_memory_limit(size_t bytes) { 
    char buf[32];
    
    if (bytes == 0) {
#if defined(_WIN32)
        _putenv_s(LIMIT_ENV, "");
#else
        unsetenv(LIMIT_ENV);
#endif
        return;
    }
    snprintf(buf, sizeof(buf), "%zu", bytes);
#if defined(_WIN32)
    _putenv_s(LIMIT_ENV, buf);
#else
    setenv(LIMIT_ENV, buf, 1);
#endif
}

size_t optv_available_memory(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (size_t) st.ullAvailPhys;
    return (size_t) -1;
#elif defined(OPTV_MACOS)
    /* Free pages, and those that can be dropped without swapping or 
       compressing. Speculative pages are both free and file-backed. */
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    kern_return_t err;
    unsigned long long pages;
    
    err = host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &vm, &count);
    if (err == KERN_SUCCESS) err = host_page_size(host, &page);
    mach_port_deallocate(mach_task_self(), host);
    if (err != KERN_SUCCESS) return (size_t) -1;
    
    pages = (unsigned long long) vm.free_count + vm.external_page_count 
        + vm.purgeable_count;
    pages -= (vm.speculative_count < pages) ? vm.speculative_count : pages;
    return (size_t) (pages * page);
#else
    double avail, room;
    int known;
    
    known = read_number(OPTV_MEMINFO, "MemAvailable:", &avail);
    avail = known ? avail * 1024.0 : 0;
    
    /* In a container the allowance (cgroup v2, or else v1) may be smaller. */
    if (cgroup_room(OPTV_CGROUP "/memory.max", OPTV_CGROUP "/memory.current",
            OPTV_CGROUP "/memory.stat", "inactive_file", &room) ||
        cgroup_room(OPTV_CGROUP "/memory/memory.limit_in_bytes", 
            OPTV_CGROUP "/memory/memory.usage_in_bytes",
            OPTV_CGROUP "/memory/memory.stat", "total_inactive_file", &room))
    {
        if (!known || room < avail) avail = room;
        known = 1;
    }
    return known ? (size_t) avail : (size_t) -1;
#endif
}

/* optv_auto_limit() is the budget used when the user didn't set one. 
   
   Arguments:
   size_t physical - the machine's memory, 0 if unknown.
   size_t available - memory now available, (size_t)-1 if unknown.
   size_t reserved - what the library already took (so not in `available`).
   
   Returns: limit on the total of reservations, (size_t)-1 for no limit.
*/
size_t optv_auto_limit(size_t physical, size_t available, size_t reserved) {
    double limit, by_avail, margin, least = (double) MIN_AUTO_LIMIT;
    
    if (physical == 0 && available == (size_t) -1) 
        return (size_t) -1;  /* unknown machine: do not guess */
    
    /* The margin must not depend on what is available, which shrinks as we
       allocate: the limit is updated while memory fills up, and a part of the
       remainder would be granted each time until nothing is left. (It only 
       does when there's nothing better to go by.) */
    margin = 0.1 * (double) (physical > 0 ? physical : available);
    by_avail = (double) reserved;
    if ((double) available > margin) by_avail += (double) available - margin;
    
    if (physical == 0) limit = by_avail;
    else {
        limit = 0.75 * (double) physical;
        if (available != (size_t) -1 && by_avail < limit) limit = by_avail;
        if (least > 0.25 * (double) physical) least = 0.25 * (double) physical;
    }
    if (limit < least) limit = least;
    if (limit >= (double) (size_t) -1) return (size_t) -1;
    return (size_t) limit;
}

/* The limit set by the user, 0 if none. */
static size_t user_limit(void) {
    const char *env;
    
    env = getenv(LIMIT_ENV);
    if (env != NULL && strtod(env, NULL) > 0) return (size_t) strtod(env, NULL);
    
    env = getenv("OPTV_MEMORY_LIMIT_MB");
    if (env != NULL && atof(env) > 0) 
        return (size_t) (atof(env) * (double) MEGABYTE);
    return 0;
}

static size_t fresh_auto_limit(void) {
    snap_limit = optv_auto_limit(optv_physical_memory(), 
        optv_available_memory(), reserved);
    snap_reserved = reserved;
    snap_time = time(NULL);
    return snap_limit;
}

size_t optv_get_memory_limit(void) {
    size_t limit = user_limit();
    return (limit > 0) ? limit : fresh_auto_limit();
}

static int fits(size_t bytes, size_t limit) {
    return limit == (size_t) -1 || (bytes <= limit && reserved <= limit - bytes);
}

const char *optv_last_warning(void) { return last_warning; }
void optv_clear_warning(void) { last_warning[0] = '\0'; }

void optv_set_warning(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(last_warning, OPTV_ERR_LEN, fmt, ap);
    va_end(ap);
}

const char *optv_last_error(void) { return last_error; }
int optv_error_is_memory(void) { return error_is_memory; }
void optv_clear_error(void) { 
    last_error[0] = '\0'; 
    error_is_memory = 0;
}

void optv_set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(last_error, OPTV_ERR_LEN, fmt, ap);
    va_end(ap);
    error_is_memory = 0;
}

/* Adds what the user's computer has to offer to the error message. */
static void explain_memory_error(void) {
    const double GB = 1024.0 * (double) MEGABYTE;
    size_t total = optv_physical_memory(), avail = optv_available_memory();
    size_t len = strlen(last_error);
    
    if (total > 0) {
        snprintf(last_error + len, OPTV_ERR_LEN - len, 
            " This computer (or container) has %.1f GB of memory", total / GB);
        len = strlen(last_error);
        if (avail != (size_t) -1) {
            snprintf(last_error + len, OPTV_ERR_LEN - len, 
                ", of which %.1f GB are available now", avail / GB);
            len = strlen(last_error);
        }
        snprintf(last_error + len, OPTV_ERR_LEN - len, ".");
        len = strlen(last_error);
    }
    snprintf(last_error + len, OPTV_ERR_LEN - len, " How much is needed depends "
        "on the data and the parameters, there is no fixed limit in the "
        "library: a computer with more memory can process more.");
    error_is_memory = 1;
}

void optv_set_memory_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(last_error, OPTV_ERR_LEN, fmt, ap);
    va_end(ap);
    explain_memory_error();
}

size_t optv_mem_reserved(void) { return reserved; }
void optv_mem_release(size_t bytes) { 
    reserved = (bytes > reserved) ? 0 : reserved - bytes; 
}

int optv_mem_check(size_t bytes, const char *what, const char *hint) {
    size_t limit = user_limit();
    int automatic = (limit == 0);
    const double MB = (double) MEGABYTE;
    
    if (automatic) {
        /* A recent enough limit will do for a small request. Never refuse
           one before asking how much memory is available right now. */
        if (snap_limit > 0 && 
            (bytes < MEGABYTE || bytes < snap_limit / 64) && 
            reserved < snap_reserved + SNAPSHOT_BYTES && 
            time(NULL) - snap_time <= 1 && fits(bytes, snap_limit)) 
            return 1;
        limit = fresh_auto_limit();
    }
    if (fits(bytes, limit)) return 1;

    optv_set_error(
        "The memory budget of %.0f MB ran out while allocating %s "
        "(%.0f MB were already in use, %.1f MB more were needed). %s %s",
        limit / MB, what, reserved / MB, bytes / MB, hint ? hint : "",
        automatic ?
        "The budget follows the memory that is free now, so closing other "
        "programs raises it. It can be overridden by set_memory_limit() in "
        "Python, optv_set_memory_limit() in C or the OPTV_MEMORY_LIMIT_MB "
        "environment variable, at the risk of swapping." :
        "The budget was set by set_memory_limit(), optv_set_memory_limit() or "
        "the OPTV_MEMORY_LIMIT_MB environment variable: raise it if the "
        "machine has more memory available.");
    explain_memory_error();
    return 0;
}

int optv_mem_reserve(size_t bytes, const char *what, const char *hint) {
    if (!optv_mem_check(bytes, what, hint)) return 0;
    reserved += bytes;
    return 1;
}
