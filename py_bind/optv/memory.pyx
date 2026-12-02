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

By default the budget follows the memory that is free at the moment, leaving
10% of the physical memory free, and is no more than 75% of the physical memory. Override this with
``set_memory_limit`` or the ``OPTV_MEMORY_LIMIT_MB`` environment variable; free
memory is then ignored.
"""

from optv.memory cimport (optv_physical_memory, optv_set_memory_limit,
    optv_get_memory_limit, optv_available_memory)

def set_memory_limit(limit_bytes=None):
    """
    Sets the memory budget of the library.

    Arguments:
    limit_bytes - the budget in bytes. None or 0 restores the automatic budget
        (see the module's description).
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
    """Returns the physical memory of the machine, or of the container, in bytes
    (0 if unknown)."""
    return optv_physical_memory()

def available_memory():
    """Returns the bytes that can be allocated now without swapping, or None if
    unknown."""
    cdef size_t avail = optv_available_memory()
    if avail == <size_t> -1:
        return None
    return avail
