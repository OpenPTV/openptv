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

* Default: what the library already reserved plus the memory that is available
  now (free, or reclaimable without swapping), leaving 10% of physical memory
  free, and no more than 75% of physical memory. In a Linux container, physical
  means allowed to the container (cgroup v1 or v2). Never below 256 MB or 25%
  of physical memory, whichever is less, even if less is available.
* Python: `optv.memory.set_memory_limit(nbytes)`; `None` restores the default;
  `get_memory_limit()` and `physical_memory()` report the values.
* C: `optv_set_memory_limit(bytes)` (see `optv_mem.h`).
  `available_memory()` reports what is free.
* Environment: `OPTV_MEMORY_LIMIT_MB` (the C/Python setters take precedence).
* A limit that you set replaces the default; free memory is then ignored.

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

## Limiting match candidates

There is no limit on the candidates of a target by default. In dense scenes a
limit bounds memory and run time, at the price of possibly losing matches:

* Python: `optv.correspondences.set_candidate_limit(n)`, `None` to remove. C:
  `set_candidate_limit(n)`, 0 to remove. `n` is at least 2: a target left with
  one candidate would be taken for an unambiguous match.
* The best `n` candidates by `corr/dist` are kept (`master` kept the first 200
  in scan order).
* When candidates are dropped, Python issues `CandidateLimitWarning` and C sets
  `optv_last_warning()`.
* `candidate_stats()` (C: `get_candidate_stats()`) tells how many candidates
  the last call found, also after a `MemoryError`.

Run time grows steeply with the limit. Random scene, 4 x 20000 targets, about
1900 candidates per search: 19 s for a limit of 10 or 20, 24 s for 50. Random
points are a worst case, not a model of real data. `master` can be faster on
them, because it stopped when its clique buffer was full and dropped the rest:
4 x 1000 targets take 14 s here and 0.1 s there. 4 x 2000, with 193 candidates
per search, end here with `MemoryError` at a budget of 8 GB, after 232 s, and
there after 33 s with part of the matches.

### Measurements at scale

Simulated particles seen by 4 cameras of 1088 x 1088 pixels, exact detections
with 0.1 pixel noise, search zone of 0.5 pixel, volume depth 20 mm of 94 mm
width. Fraction of true particles found with all 4 cameras right:

| Particles/pixel | Targets per camera | `master` | Here |
|---|---|---|---|
| 0.015 | 17,756 | 0.986 | 0.986 |
| 0.020 | 23,675 | 0.803 | 0.986 |
| 0.025 | 29,594 | 0.589 | 0.982 |
| 0.040 | 47,350 | 0.322 | 0.972 |
| 0.060 | 71,025 | 0.221 | 0.961 |
| 0.090 | 106,537 | 0.136 | 0.938 |
| 0.120 | 142,049 | 0.096, 27 s, 3.3 GB | 0.914, 20 s, 0.6 GB |

`master` did not see targets after the first 20240 in its usage marks, read and
wrote out of bounds there, and gave no message up to 0.04. Results here don't
depend on the candidate limit, as no search has more than 65 candidates.

Whole chain on an Apple M-series laptop core, 20 mm deep: 142,049 targets per
camera match in 20 s (0.6 GB) and 5 steps track in 148 s (`trackcorr`) or 3.7 s
(`track3d`), 0.5 GB. 2^18 = 262,144 on 1478 x 1478 pixels match in 44 s (1.1
GB) and track in 497 s (`trackcorr`) or 6.8 s (`track3d`), 0.9 GB.

Deeper volumes and wider search zones have more candidates. 142,049 targets, 60
mm deep:

| Search zone | Candidate limit | Most candidates | Time | Memory | Found |
|---|---|---|---|---|---|
| 0.5 pixel | none | 151 | 117 s | 1.3 GB | 0.909 |
| 0.5 pixel | 50 | 151 | 102 s | 0.9 GB | 0.802 |
| 1 pixel | none | 255 | 650 s | 2.7 GB | 0.911 |
| 1 pixel | 200 | 255 | 623 s | 2.7 GB | 0.911 |
| 1 pixel | 50 | 255 | 100 s | 1.0 GB | 0.802 |

## Candidates in tracking

`trackcorr_c_loop` and `trackback_c` consider the 4 particles nearest to the
predicted position in each camera, and `track3d_loop` the 4 nearest in space.
Where the search region holds more particles than that, the right one may be
left out. `optv.tracker.set_track_candidates(n)` (C: `set_track_candidates()`)
changes the number, up to 64; `None` restores 4. More takes longer.

`track3d_loop` used to take the *first* 4 particles in the search box by
number, not the nearest. Fraction of true links found, from true
correspondences, first step, displacements up to 8 pixels:

| Particles/pixel | `trackcorr`, 4 | 8 | 16 | `track3d` before | nearest 4 |
|---|---|---|---|---|---|
| 0.005 | 1.000 | 1.000 | 1.000 | 0.962 | 0.983 |
| 0.025 | 0.935 | 1.000 | 1.000 | 0.460 | 0.916 |
| 0.040 | 0.780 | 0.986 | 1.000 | 0.294 | 0.876 |

### Run time of `track3d`

Until 0.4.0rc3, `track3d_loop` compared each particle with every particle of
the next frame, and in its second step with every particle of the current
frame, so its run time grew with the square of their number. Since 0.4.0rc4 it
sorts the particles of each frame into boxes at least as large as the search
box and looks only at the boxes around a position (C: `track3d_link_frames()`).
The results are the same: identical files in simulated scenes of up to 142,049
targets per camera, and in 4000 random cases compared with the earlier code.

5 steps, same scenes and machine as above:

| Targets per camera | 0.4.0rc3 | 0.4.0rc4 | Memory |
|---|---|---|---|
| 142,049 | 159 s | 3.7 s | 0.5 GB |
| 262,144 | not run | 6.8 s | 0.9 GB |

## Checked input

Input that used to make the library read or write out of bounds is refused: in
Python by `ValueError`, `IndexError` or `IOError`, in C by the return value.

* Numbers of cameras other than 1 to 4, and lists or arrays whose lengths don't
  agree (targets, flat coordinates, calibrations, parameters, images, points).
* File names: up to 4095 bytes. Missing, empty or truncated files.
* `pnr` out of range in `correspondences()`.
* `tnr` that refers to a particle that doesn't exist, in a targets file: taken
  as unmatched, with a message, since it may come from a filtered `rt_is` file.

A new `TargetArray(n)` has `tnr` = -1. It used to be undefined, and a tracker
reading targets written from such an array used it as an index.

Particle numbers of 10000 and more in linkage files used to be read 4 digits at
a time. Backward tracking of such files failed, and overwrote them.

## For users of earlier versions

Python code works as before. Compared to 0.3.2 (`master`, 41f8b5b):

* 5910 outputs of 500 random scenes (matching with 1-4 cameras, detection, 3D
  positions, tracking with and without adding particles) are identical, except
  for the corrections below.
* The tests of 0.3.2 pass, except one value in `test_dumbbell`, which was wrong.
  The test suite of pyptv gives the same results, file by file (240 tests).
* CPU time relative to 0.3.2, in particular for few targets: detection 0.99-1.00,
  matching 0.74-0.95, reading targets 1.02-1.06, tracking 1.02-1.04
  (`trackcorr`) and 1.00-1.01 (`track3d`). With many particles `track3d` is
  much faster, see "Run time of `track3d`".

Results that are different because they were wrong:

* `dumbbell_target_func()` used scrambled coordinates if the array was not
  contiguous, e.g. transposed.
* `correspondences()` of a single camera returned x in place of y, and for 2 and
  3 cameras the number returned was not the total.
* `match_detection_to_ref()`: targets without a match were not initialized.
* `read_targets()` in Python, see "Buffers of the caller".
* `trackback_c()` / `full_backward()` never added particles.
* `track3d` with more than 4 particles in the search box, see above.
* Whether tracking adds a particle depended on what was in memory before: the Y
  limits of the volume started from there.
* Images wider or higher than 32767 pixels: pixel numbers wrapped.
* A frame without particles kept the targets of another frame, which were then
  written over its targets file. It has its own targets now, so that particles
  may be added to it.
* `preprocess_image()` ignored `output_img`.
* `orient()` / `full_calibration()` with any of `k1`, `k2`, `k3`, `p1`, `p2`,
  `scale`, `shear`: these parameters counted twice in the fit. It mostly failed
  ("Orientation iteration failed"), and where it converged they were about
  half their size. A calibration that fits none of them and starts with none
  is unchanged. `.addpar` files made with them are worth recalibrating.

What is an error now, and was silent or a crash: see "Checked input". Also, in
tracking: results that can't be written, and files that are truncated or not in
the right format. These were taken for empty, and written over.

C code: `frame_init()`, `fb_init()` and `trackcorr_c_finish()` return whether
they succeeded, `tr_new()` may return NULL, `match_counts` of `correspondences()`
always has 4 elements. `MAX_TARGETS` and `MAXCAND` are still defined, and
`find_candidate()` still stops at `MAXCAND`; `correspondences()` uses
`find_all_candidates()`. The candidates in `correspond` are pointers, allocated
by `match_pairs()`.

## When memory runs out

Allocations of the library were made to fail in turn (alone, and with all later
ones), in matching, tracking, detection, calibration and reading files. All of
them, or where there are thousands, a sample of 56 to 400 that includes the
first 40. Each time an error is reported that says what to reduce and what memory the
computer has, and no results are written. Python raises `MemoryError`.

## Buffers of the caller

In C, a function given a pointer to a buffer can't find out how big the buffer
is. Four functions write into one as much as they find, so a buffer that is too
small is overwritten past its end: `read_targets()`, `read_path_frame()`,
`targ_rec()` and `peak_fit()`. They remain for compatibility, and are marked
deprecated, so that compilers warn where they are used. Their replacements:

| Instead of | Told the size of the buffer | Allocates the right size |
|---|---|---|
| `read_targets()` | `read_targets_n()` | `read_targets_alloc()` |
| `read_path_frame()` | `read_path_frame_n()` | `read_frame()` |
| `targ_rec()` | `targ_rec_n()` | `targ_rec_alloc()` |
| `peak_fit()` | `peak_fit_n()` | `peak_fit_alloc()` |

When there is more than room for, the `_n` functions write nothing past the end
of the buffer and return -1, with `optv_last_error()` saying so. The library uses
none of the old ones, and neither does Python.

`read_targets()` in Python used to read the number of targets first, allocate,
and then read the file again. If the file changed in between, e.g. written by
another process, the targets were written past the end of the array. It reads
the file once now.

`find_candidate()` needs room for `MAXCAND` candidates, as it always did.

## Known issues

* `tr_new()` / `Tracker()` widens `X_lay` and the Z limits of the volume
  parameters that it is given to what the cameras see, as it always did.

* The budget does not count allocator overhead or memory held by earlier results.
* **The run time of `correspondences()` is unbounded by default** and grows
  steeply with the candidates per search, see the measurements. Use
  `set_candidate_limit()` if there are many.
* The search cannot be interrupted, and each growth of the clique buffer
  restarts it.
* An empty frame counts as -1 particles in the averages printed by tracking and
  in the header of its results file, as it always did.
* If the disk fills up while a targets file is written, it is left incomplete.

## Limits that remain

Limits that are properties of the algorithm or file format, not of data size:

* at most 4 cameras (`TR_MAX_CAMS`, `correspond *list[4][4]`), checked,
* `POSI` = 80 link candidates per particle. The best 80 are kept and only the
  best one is used, so this does not change results,
* 64 link candidates per camera (`TRACK_CANDS_MAX`), 4 unless set otherwise,
* at most 3 layers of glass,
* file names up to 4095 bytes,
* images up to 2^31 - 1 pixels in all, checked,
* counts and indices are `int`: under about 2 billion targets.

The Cython extension modules each carry their own copy of the library. The
memory limit is therefore stored in the process environment so that all of
them share it, while the error message and the reservation counter are
per-module.
