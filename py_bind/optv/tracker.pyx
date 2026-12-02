# cython: language_level=3
# distutils: language = c

import numpy as np
cimport numpy as np
np.import_array()  # Initialize NumPy C-API

from libc.stdlib cimport free
from optv.parameters cimport ControlParams, TrackingParams, SequenceParams, \
    VolumeParams, SEQ_FNAME_MAX_LEN
from optv.orientation cimport cal_list2arr
from optv.calibration cimport calibration
from optv.tracking_framebuf cimport fb_free
from optv.memory cimport optv_last_error, raise_last_error, optv_clear_error

# External C functions from tracking_run.h should be declared in tracker.pxd
# Initial per-frame buffer capacity; frames grow automatically when needed.
DEF INITIAL_TARGETS = 20000

from optv.tracker cimport (
    tr_new, track_forward_start, trackcorr_c_loop,
    trackcorr_c_finish, trackback_c, TR_BUFSPACE,
    track3d_loop, TR_MAX_CAMS, c_set_track_candidates, c_get_track_candidates, MAX_CANDS,
    TRACK_CANDS_MAX
)

def set_track_candidates(num_cands=None):
    """
    Sets how many of the particles nearest to the predicted position are 
    considered for a link, in each camera (or in space, for the 3D tracking).
    Where the search region holds more particles than that, the right one may be
    left out. Considering more takes longer. Applies to all trackers.
    
    Arguments:
    num_cands - 1 to 64. None restores the default, 4.
    """
    if not c_set_track_candidates(MAX_CANDS if num_cands is None else num_cands):
        raise ValueError("The number of candidates must be 1 to %d." 
            % TRACK_CANDS_MAX)

def get_track_candidates():
    """Returns the number set by set_track_candidates()."""
    return c_get_track_candidates()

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
        num_cams = cpar._control_par.num_cams
        if not 1 <= num_cams <= TR_MAX_CAMS:
            raise ValueError("Tracking is for 1 to %d cameras and not %d."
                % (TR_MAX_CAMS, num_cams))
        if len(cals) != num_cams:
            raise ValueError("There are %d calibrations for %d cameras."
                % (len(cals), num_cams))
        if spar._sequence_par.num_cams != num_cams:
            raise ValueError("The sequence parameters are of %d cameras and the "
                "control parameters of %d." 
                % (spar._sequence_par.num_cams, num_cams))
        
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
        
            for key, name in naming.items():
                if name is not None and len(name) >= SEQ_FNAME_MAX_LEN:
                    raise ValueError("The name for '%s' is too long." % key)
        
        # The C code refers to the names for as long as the tracker lives.
        self._keepalive = (cpar, vpar, tpar, spar, list(cals), dict(naming))
        
        cdef calibration **calib = cal_list2arr(cals)
        optv_clear_error()
        self.run_info = tr_new(spar._sequence_par, tpar._track_par,
            vpar._volume_par, cpar._control_par, TR_BUFSPACE, INITIAL_TARGETS,
            naming['corres'], naming['linkage'], naming['prio'], 
            calib, flatten_tol)
        if self.run_info is NULL:
            free(calib)
            raise_last_error()
    
    cdef int _check(self, bint ok) except -1:
        # The frame buffer is unusable after running out of memory or failing to
        # read, so also remember that, and don't let a half-done step be written
        # to disk.
        if not ok:
            self._failed = True
            raise_last_error()
        if self._failed:
            raise RuntimeError("Tracking failed earlier. Call "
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
        self._check(trackcorr_c_finish(self.run_info, self.step))
    
    def full_forward(self):
        """
        Do a full tracking run from restart to finalize.
        """
        self._start()
        for step in range(
                self.run_info.seq_par.first, self.run_info.seq_par.last):
            self._check(trackcorr_c_loop(self.run_info, step))
        self._check(trackcorr_c_finish(
            self.run_info, self.run_info.seq_par.last))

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
        self._check(trackcorr_c_finish(
            self.run_info, self.run_info.seq_par.last))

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
        
