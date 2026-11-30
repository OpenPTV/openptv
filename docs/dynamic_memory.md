# Memory use and limits

liboptv and the `optv` Python bindings have **no fixed maximum number of
targets**. Buffers are sized from the data, and big allocations are checked
against a memory budget so that an oversized problem fails early, with advice,
instead of swapping or being killed by the operating system.

## What is dynamic

| Step | Before | Now |
|---|---|---|
| `target_recognition` / `targ_rec_alloc` / `peak_fit_alloc` | output buffer of 20480 targets (Python), peaks array of 4096, labels in a `short` (32767 peaks) | output, peaks and labels grow as needed |
| `read_targets`, `Frame.read`, `read_frame` | buffers of `MAX_TARGETS` = 20000 | sized from the file header, `frame_ensure_capacity()` grows frames |
| `correspondences` | 200 candidates per target (`MAXCAND`), 20240-target scratch (`nmax`) | candidates stored per target exactly as found; scratch grows |
| Tracker (`tr_new`, `Tracker`) | `max_targets` fixed | `max_targets` is only the initial capacity; reading frames and `add_particle()` grow it |

`INITIAL_TARGETS` (Python) and `max_targets` (C) are starting sizes, not caps.
`MIN_SCRATCH_TARGETS` is a floor for the match scratch buffer, not a cap.

## The memory budget

* Default: 75% of physical memory.
* Python: `optv.memory.set_memory_limit(nbytes)`; `None` restores the default;
  `get_memory_limit()` and `physical_memory()` report the values.
* C: `optv_set_memory_limit(bytes)` (see `optv_mem.h`).
* Environment: `OPTV_MEMORY_LIMIT_MB` (the C/Python setters take precedence).

When a step does not fit, it fails and says what to reduce:

* Python raises `MemoryError` with the message. After that a `Tracker` refuses
  to step or finalize until `restart()`. Steps completed earlier stay on disk.
* C returns `NULL` (`correspondences`) or `-1` (`targ_rec_alloc`,
  `peak_fit_alloc`) or `0` (`read_frame`, `frame_ensure_capacity`, `track_forward_start`,
  `trackcorr_c_loop`, `track3d_loop`), or negative (`add_particle`,
  `trackback_c`), and
  `optv_last_error()` holds the message.

The budget counts the library's own large buffers (target arrays, frame
buffers, correspondence lists and candidates, segmentation image buffers). It
does not count Python/NumPy memory held by your own arrays. The limit is a
safeguard, not an exact cap on the process size.

## What costs memory

Roughly, for 4 cameras and `N` targets per camera:

* tracker frame buffers: about 3.6 KB x N (4 buffered frames)
* correspondences: the candidate lists, about 20 bytes per candidate. Dense
  images have many candidates per target, so this dominates. The number of
  candidates is set by particle density and the epipolar search zone, not by
  `N` alone.

If you hit the budget in `correspondences`, reduce, in this order of
effect: the epipolar search zone (`eps0` and the observed volume size in the
volume parameters), the candidate similarity limits (`cn`, `cnx`, `cny`,
`csumg`; larger values keep fewer candidates), or the number of detected
targets (grey value threshold, minimal target sum of grey values).

## Known issues

Open on this branch; resolve before merging.

* A frame with no particles keeps the targets of the frame that previously
  occupied its buffer slot, because `read_frame()` returns before reading
  targets. Tracking can then search stale targets. Same on `master`.
* `trackback_c()` never adds particles: it compares against `Ymin = Ymax = 0`.
  Same on `master`.
* The initial allocation in `frame_init()` / `tr_new()` is neither checked
  against the budget nor checked for NULL.
* The budget compares against total physical memory, not free memory, and does
  not count allocator overhead (three small allocations per target and camera
  pair) or memory held by earlier results.
* There is no bound on run time: each growth of the clique buffer restarts the
  search, and very dense scenes can run for a long time within budget.

## Limits that remain

Limits that are properties of the algorithm or file format, not of data size:

* at most 4 cameras (`TR_MAX_CAMS`, `correspond *list[4][4]`),
* `POSI` = 80 link candidates per particle (the best 80 are kept) and `MAX_CANDS` = 4 nearest
  neighbours in tracking,
* file names up to `STR_MAX_LEN` = 255 characters,
* image coordinates in segmentation are `short`: images up to 32767 pixels
  per side,
* counts and indices are `int`: under about 2 billion targets.

The Cython extension modules each carry their own copy of the library. The
memory limit is therefore stored in the process environment so that all of
them share it, while the error message and the reservation counter are
per-module.
