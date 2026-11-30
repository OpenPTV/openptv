/* Memory budget and error reporting for liboptv.

   liboptv sizes its big buffers from the data (number of targets, candidate
   matches, image size) instead of compile-time constants. To avoid an
   oversized problem exhausting the machine (swapping, or the OS killing the
   process), the large allocations first ask this module whether they fit in
   a budget. When they do not, the operation fails cleanly and
   optv_last_error() holds a human readable message that says what to reduce.

   The budget defaults to 75% of physical memory. Override it with
   optv_set_memory_limit() or the OPTV_MEMORY_LIMIT_MB environment variable.

   Not thread-safe: the error message and the reservation counter are global.
*/
#ifndef OPTV_MEM_H
#define OPTV_MEM_H

#include <stddef.h>

size_t optv_physical_memory(void);        /* bytes, 0 if unknown */
void   optv_set_memory_limit(size_t bytes); /* 0 restores the automatic limit */
size_t optv_get_memory_limit(void);       /* effective limit in bytes;
                                             (size_t)-1 if there is none */

/* Reserve bytes against the budget. Returns 1 on success. On failure returns
   0 and sets the error message, naming `what` and suggesting `hint`. Every
   successful reservation must be given back with optv_mem_release(). */
int    optv_mem_reserve(size_t bytes, const char *what, const char *hint);
void   optv_mem_release(size_t bytes);
size_t optv_mem_reserved(void);

/* Check that bytes would fit, without reserving them. */
int    optv_mem_check(size_t bytes, const char *what, const char *hint);

/* Error message of the last failed operation ("" if none). */
const char *optv_last_error(void);
void   optv_set_error(const char *fmt, ...);
void   optv_clear_error(void);

#endif
