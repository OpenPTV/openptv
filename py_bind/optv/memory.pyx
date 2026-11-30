# cython: language_level=3
# distutils: language = c
"""
Memory budget of the OpenPTV library.

liboptv sizes its buffers from the data (number of targets, candidate
matches, image size), so there is no fixed maximum number of targets. To keep
a too large problem from exhausting the machine, big allocations are checked
against a memory budget first. When a step does not fit, it raises
``MemoryError`` with a message saying what to reduce (e.g. the number of
detected targets or the epipolar search zone), rather than swapping or being
killed by the operating system.

By default the budget is 75% of the physical memory. Change it with
``set_memory_limit`` or the ``OPTV_MEMORY_LIMIT_MB`` environment variable.
"""

from optv.memory cimport (optv_physical_memory, optv_set_memory_limit,
    optv_get_memory_limit)

def set_memory_limit(limit_bytes=None):
    """
    Sets the memory budget of the library.

    Arguments:
    limit_bytes - the budget in bytes. None or 0 restores the automatic budget
        (75% of the physical memory).
    """
    if limit_bytes is None:
        optv_set_memory_limit(0)
        return
    if limit_bytes < 0:
        raise ValueError("The memory limit cannot be negative.")
    optv_set_memory_limit(<size_t> limit_bytes)

def get_memory_limit():
    """
    Returns the memory budget in bytes now in effect, or None if the machine's
    memory is unknown and so no limit is enforced.
    """
    cdef size_t limit = optv_get_memory_limit()
    if limit == <size_t> -1:
        return None
    return limit

def physical_memory():
    """Returns the physical memory of the machine in bytes (0 if unknown)."""
    return optv_physical_memory()

