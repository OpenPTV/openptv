#include "optv_mem.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>

#if defined(_WIN32)
  #include <windows.h>
#elif defined(__APPLE__)
  #include <sys/types.h>
  #include <sys/sysctl.h>
#else
  #include <unistd.h>
#endif

#define OPTV_ERR_LEN 1024

/* The user limit lives in the process environment, not in a static variable:
   every Python extension module carries its own copy of this library, and the
   environment is the one place they all share. */
#define LIMIT_ENV "OPTV_MEMORY_LIMIT_BYTES"
static size_t reserved = 0;
static char last_error[OPTV_ERR_LEN] = "";

size_t optv_physical_memory(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (size_t) st.ullTotalPhys;
    return 0;
#elif defined(__APPLE__)
    unsigned long long mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0)
        return (size_t) mem;
    return 0;
#else
    long pages = sysconf(_SC_PHYS_PAGES), psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) return (size_t) pages * (size_t) psize;
    return 0;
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

size_t optv_get_memory_limit(void) {
    const char *env;
    size_t phys;

    env = getenv(LIMIT_ENV);
    if (env != NULL && strtod(env, NULL) > 0) return (size_t) strtod(env, NULL);
    
    env = getenv("OPTV_MEMORY_LIMIT_MB");
    if (env != NULL && atof(env) > 0) 
        return (size_t) (atof(env) * 1024.0 * 1024.0);
    
    phys = optv_physical_memory();
    if (phys == 0) return (size_t) -1;  /* unknown machine: do not guess */
    return (size_t) ((double) phys * 0.75);
}

const char *optv_last_error(void) { return last_error; }
void optv_clear_error(void) { last_error[0] = '\0'; }

void optv_set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(last_error, OPTV_ERR_LEN, fmt, ap);
    va_end(ap);
}

size_t optv_mem_reserved(void) { return reserved; }
void optv_mem_release(size_t bytes) { 
    reserved = (bytes > reserved) ? 0 : reserved - bytes; 
}

int optv_mem_check(size_t bytes, const char *what, const char *hint) {
    size_t limit = optv_get_memory_limit();
    const double MB = 1024.0 * 1024.0;

    if (limit == (size_t) -1 || (bytes <= limit && reserved <= limit - bytes))
        return 1;

    optv_set_error(
        "The memory budget of %.0f MB ran out while allocating %s "
        "(%.0f MB were already in use, %.1f MB more were needed). %s "
        "Alternatively raise the budget (set_memory_limit() in Python, "
        "optv_set_memory_limit() in C, or the OPTV_MEMORY_LIMIT_MB "
        "environment variable) if the machine has more memory available.",
        limit / MB, what, reserved / MB, bytes / MB, hint ? hint : "");
    return 0;
}

int optv_mem_reserve(size_t bytes, const char *what, const char *hint) {
    if (!optv_mem_check(bytes, what, hint)) return 0;
    reserved += bytes;
    return 1;
}
