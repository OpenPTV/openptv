# cython: language_level=3
# distutils: language = c

import numpy as np
cimport numpy as np
np.import_array()  # Initialize NumPy C-API

from libc.stdlib cimport free
from optv.parameters cimport ControlParams, TrackingParams, SequenceParams, \
    VolumeParams
from optv.orientation cimport cal_list2arr
from optv.tracking_framebuf cimport fb_free
from optv.memory cimport optv_last_error

# External C functions from tracking_run.h should be declared in tracker.pxd
# Initial per-frame buffer capacity; frames grow automatically when needed.
DEF INITIAL_TARGETS = 20000

from optv.tracker cimport (
    tr_new, track_forward_start, trackcorr_c_loop,
    trackcorr_c_finish, trackback_c, TR_BUFSPACE,
    track3d_loop
)

def _encode_if_needed(s):
    """Helper function to encode strings to bytes if needed"""
    if isinstance(s, str):
        return s.encode('utf-8')
    return s  # Already bytes or None

default_naming = {
    'corres': b'res/rt_is',
    'linkage': b'res/ptv_is',
    'prio': b'res/added'
}

cdef class Tracker:
    """
    Workflow: instantiate, call restart() to initialize the frame buffer, then
    call either ``step_forward()`` while it still return True, then call
    ``finalize()`` to finish the run. Alternatively, ``full_forward()`` will 
    do all this for you.
    """
    def __init__(self, ControlParams cpar, VolumeParams vpar, 
        TrackingParams tpar, SequenceParams spar, list cals,
        dict naming=None, flatten_tol=0.0001):
        """
        Arguments:
        ControlParams cpar, VolumeParams vpar, TrackingParams tpar, 
        SequenceParams spar - the usual parameter objects, as read from 
            anywhere.
        cals - a list of Calibration objects.
        dict naming - a dictionary with naming rules for the frame buffer 
            files. Keys: 'corres', 'linkage', 'prio'. Values can be either
            strings or bytes. Strings will be automatically encoded to UTF-8 bytes.
            If None, uses default_naming.
        flatten_tol - tolerance parameter for flattening operations.
        """
        # We need to keep a reference to the Python objects so that their
        # allocations are not freed.
        self._keepalive = (cpar, vpar, tpar, spar, cals)
        
        # Handle naming dictionary with automatic encoding
        if naming is None:
            naming = default_naming
        else:
            # Create new dict with encoded values
            naming = {
                k: _encode_if_needed(v)
                for k, v in naming.items()
            }
            
            # Ensure all required keys are present
            for key in default_naming:
                if key not in naming:
                    naming[key] = default_naming[key]
        
        self.run_info = tr_new(spar._sequence_par, tpar._track_par,
            vpar._volume_par, cpar._control_par, TR_BUFSPACE, INITIAL_TARGETS,
            naming['corres'], naming['linkage'], naming['prio'], 
            cal_list2arr(cals), flatten_tol)
    
    cdef int _check(self, bint ok) except -1:
        # The frame buffer is unusable after running out of memory, so also
        # remember that, and don't let a half-done step be written to disk.
        if not ok:
            self._failed = True
            raise MemoryError(optv_last_error().decode('utf-8', 'replace'))
        if self._failed:
            raise RuntimeError("Tracking ran out of memory earlier. Call "
                "restart() to start over.")
        return 0
    
    cdef int _start(self) except -1:
        self._failed = False
        return self._check(track_forward_start(self.run_info))
    
    def restart(self):
        """
        Prepare a tracking run. Sets up initial buffers and performs the
        one-time calculations used throughout the loop.
        """
        self.step = self.run_info.seq_par.first
        self._start()
    
    def step_forward(self):
        """
        Perform one tracking step for the current frame of iteration.
        """
        if self.step >= self.run_info.seq_par.last:
            return False
        
        self._check(True)
        self._check(trackcorr_c_loop(self.run_info, self.step))
        self.step += 1
        return True        
    
    def finalize(self):
        """
        Finish a tracking run.
        """
        self._check(True)
        trackcorr_c_finish(self.run_info, self.step)
    
    def full_forward(self):
        """
        Do a full tracking run from restart to finalize.
        """
        self._start()
        for step in range(
                self.run_info.seq_par.first, self.run_info.seq_par.last):
            self._check(trackcorr_c_loop(self.run_info, step))
        trackcorr_c_finish(self.run_info, self.run_info.seq_par.last)

    def step_forward_3d(self):
        """
        Perform one tracking step for the current frame of iteration.
        """
        if self.step >= self.run_info.seq_par.last:
            return False

        self._check(True)
        self._check(track3d_loop(self.run_info, self.step))
        self.step += 1
        return True 

    def full_forward_3d(self):
        """
        Do a full tracking run from restart to finalize.
        """
        self._start()
        for step in range(
                self.run_info.seq_par.first, self.run_info.seq_par.last):
            self._check(track3d_loop(self.run_info, step))
        trackcorr_c_finish(self.run_info, self.run_info.seq_par.last)

    def full_backward(self):
        """
        Does a full backward run on existing tracking results. so make sure
        results exist or it will explode in your face.
        """
        # Reads its frames anew, so an earlier failure doesn't matter.
        self._failed = False
        self._check(not (trackback_c(self.run_info) < 0))
        
    def current_step(self):
        return self.step
    
    def __dealloc__(self):
        if self.run_info is not NULL:
            fb_free(self.run_info.fb)
            free(self.run_info.cal)
            free(self.run_info)  # not using tr_free() which assumes ownership of 
                            # parameter structs.
        
