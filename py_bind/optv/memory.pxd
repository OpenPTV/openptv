# cython: language_level=3
# Declarations of liboptv's memory budget and error reporting (optv_mem.h).

cdef extern from "optv/optv_mem.h":
    size_t optv_physical_memory()
    size_t optv_available_memory()
    void optv_set_memory_limit(size_t nbytes)
    size_t optv_get_memory_limit()
    size_t optv_mem_reserved()
    int optv_mem_check(size_t nbytes, const char *what, const char *hint)
    const char *optv_last_error()
    void optv_clear_error()
    int optv_error_is_memory()
    const char *optv_last_warning()

# Inline, because every extension module has the error of its own copy of liboptv.
cdef inline int raise_last_error() except -1:
    msg = optv_last_error().decode('utf-8', 'replace')
    if optv_error_is_memory():
        raise MemoryError(msg)
    raise IOError(msg)
