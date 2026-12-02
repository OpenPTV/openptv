/* Memory budget and error reporting for liboptv.

   liboptv sizes its big buffers from the data (number of targets, candidate
   matches, image size) instead of compile-time constants. To avoid an
   oversized problem exhausting the machine (swapping, or the OS killing the
   process), the large allocations first ask this module whether they fit in
   a budget. When they do not, the operation fails cleanly and
   optv_last_error() holds a human readable message that says what to reduce.

   By default the budget follows the memory that is free at the moment: what
   the library already reserved plus the available memory, except for 10% of
   physical memory that is left free, and no more than 75% of physical memory
   (in a Linux container: of the memory allowed to it). Override it with optv_set_memory_limit() or the
   OPTV_MEMORY_LIMIT_MB environment variable; free memory is then ignored.

   Not thread-safe: the error message and the reservation counter are global.
*/
#ifndef OPTV_MEM_H
#define OPTV_MEM_H

#include <stddef.h>

size_t optv_physical_memory(void);        /* bytes, 0 if unknown. In a
                                             container, what is allowed */
size_t optv_available_memory(void);       /* bytes that can be allocated without
                                             swapping, (size_t)-1 if unknown */
size_t optv_auto_limit(size_t physical, size_t available, size_t reserved);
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

/* For errors of memory, adds what the computer has to the message. 
   optv_error_is_memory() tells whether the last error is of that kind. */
void   optv_set_memory_error(const char *fmt, ...);
int    optv_error_is_memory(void);

/* Something the user should know about the last operation although it 
   succeeded ("" if none), e.g. that match candidates were dropped. */
const char *optv_last_warning(void);
void   optv_set_warning(const char *fmt, ...);
void   optv_clear_warning(void);

#endif
