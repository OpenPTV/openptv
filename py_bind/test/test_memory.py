"""
Tests of the dynamic memory handling: no fixed maximum number of targets, and
a clear MemoryError (not a crash or swapping) when the memory budget is too
small for the problem.
"""

import unittest
import numpy as np

import warnings
from optv.memory import set_memory_limit, get_memory_limit, \
    physical_memory, available_memory
from optv.parameters import ControlParams, TargetParams, VolumeParams
from optv.calibration import Calibration
from optv.segmentation import target_recognition
from optv.tracking_framebuf import TargetArray
from optv.correspondences import MatchedCoords, correspondences, \
    set_candidate_limit, get_candidate_limit, candidate_stats, \
    CandidateLimitWarning
from optv.imgcoord import image_coordinates
from optv.transforms import convert_arr_metric_to_pixel


class TestMemoryLimit(unittest.TestCase):
    def tearDown(self):
        set_memory_limit(None)

    def test_default_limit(self):
        """The automatic limit follows available memory, up to 75% of all."""
        phys, avail = physical_memory(), available_memory()
        limit = get_memory_limit()
        self.assertGreater(phys, 0)
        self.assertTrue(0 < avail <= phys)
        expected = max(min(0.75*phys, avail - 0.1*phys), 
            min(256*2**20, 0.25*phys))
        # Other programs allocate and free between the two readings.
        self.assertLess(abs(limit - expected), 0.05*phys)

    def test_set_and_reset(self):
        set_memory_limit(123456789)
        self.assertEqual(get_memory_limit(), 123456789)
        set_memory_limit(None)
        self.assertNotEqual(get_memory_limit(), 123456789)

    def test_negative(self):
        with self.assertRaises(ValueError):
            set_memory_limit(-1)


def dot_grid_image(size=700, step=3):
    img = np.zeros((size, size), dtype=np.uint8)
    img[3:size - 3:step, 3:size - 3:step] = 255
    return img, len(range(3, size - 3, step)) ** 2


def seg_params(size):
    cpar = ControlParams(4, image_size=(size, size))
    tpar = TargetParams(gvthresh=[250, 100, 20, 20], discont=5,
        pixel_count_bounds=(1, 10), min_sum_grey=12,
        xsize_bounds=(1, 10), ysize_bounds=(1, 10))
    return cpar, tpar


class TestManyTargets(unittest.TestCase):
    def tearDown(self):
        set_memory_limit(None)

    def test_segmentation_beyond_legacy_limit(self):
        """Over 50000 targets in an image (legacy buffer: 20480)."""
        img, expected = dot_grid_image()
        self.assertGreater(expected, 50000)
        cpar, tpar = seg_params(700)

        targs = target_recognition(img, tpar, 0, cpar)

        self.assertEqual(len(targs), expected)
        self.assertEqual(targs[expected - 1].pnr(), expected - 1)

    def test_segmentation_memory_error(self):
        """A too small budget raises a MemoryError that says what to do."""
        img, _ = dot_grid_image(200)
        cpar, tpar = seg_params(200)

        set_memory_limit(1000)
        with self.assertRaises(MemoryError) as ctx:
            target_recognition(img, tpar, 0, cpar)
        self.assertIn("memory", str(ctx.exception))
        self.assertIn("limit", str(ctx.exception))

        # and recovers once the limit is lifted.
        set_memory_limit(None)
        self.assertGreater(len(target_recognition(img, tpar, 0, cpar)), 1)


class TestCorrespMemory(unittest.TestCase):
    def tearDown(self):
        set_memory_limit(None)
        set_candidate_limit(None)

    def _scene(self):
        cpar = ControlParams(4)
        cpar.read_control_par("testing_fodder/corresp/control.par")
        vpar = VolumeParams()
        vpar.read_volume_par("testing_fodder/corresp/criteria.par")
        cpar.get_multimedia_params().set_layers([1.0001], [1.])
        cpar.get_multimedia_params().set_n3(1.0001)

        cals, img_pts, corrected = [], [], []
        for c in range(4):
            cal = Calibration()
            cal.from_file(
                "testing_fodder/calibration/sym_cam%d.tif.ori" % (c + 1),
                "testing_fodder/calibration/cam1.tif.addpar")
            cals.append(cal)

            targs = TargetArray(16)
            for row, col in np.ndindex(4, 4):
                targ_ix = row*4 + col
                if (c % 2):
                    targ_ix = 15 - targ_ix
                targ = targs[targ_ix]
                pos3d = 10*np.array([[col, row, 0]], dtype=np.float64)
                pos2d = image_coordinates(
                    pos3d, cal, cpar.get_multimedia_params())
                targ.set_pos(convert_arr_metric_to_pixel(pos2d, cpar)[0])
                targ.set_pnr(targ_ix)
                targ.set_pixel_counts(25, 5, 5)
                targ.set_sum_grey_value(10)

            img_pts.append(targs)
            corrected.append(MatchedCoords(targs, cpar, cal))
        return img_pts, corrected, cals, vpar, cpar

    def test_memory_error_then_recovery(self):
        img_pts, corrected, cals, vpar, cpar = self._scene()

        set_memory_limit(1000)
        with self.assertRaises(MemoryError) as ctx:
            correspondences(img_pts, corrected, cals, vpar, cpar)
        self.assertIn("Reduce", str(ctx.exception))

        set_memory_limit(None)
        _, _, num_targs = correspondences(
            img_pts, corrected, cals, vpar, cpar)
        self.assertEqual(num_targs, 16)

    def test_candidate_limit(self):
        """Dropping candidates is optional, and never silent."""
        self.assertIsNone(get_candidate_limit())
        for bad in (1, 0, -3):
            self.assertRaises(ValueError, set_candidate_limit, bad)
        
        # A wide search zone makes many targets candidates.
        scene = self._scene()
        scene[3].set_eps0(100.)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            correspondences(*scene)
        stats = candidate_stats()
        self.assertEqual(stats['searches'], 16*6)
        self.assertEqual(stats['truncated'], 0)
        self.assertIsNone(stats['limit'])
        self.assertGreater(stats['max_found'], 3)
        self.assertGreater(stats['mean_found'], 3)
        
        set_candidate_limit(3)
        self.assertEqual(get_candidate_limit(), 3)
        with self.assertWarns(CandidateLimitWarning) as ctx:
            correspondences(*scene)
        self.assertIn("limit of 3", str(ctx.warning))
        limited = candidate_stats()
        self.assertGreater(limited['truncated'], 0)
        self.assertEqual(limited['max_found'], stats['max_found'])
        
        # The warning doesn't stick to calls that drop nothing.
        set_candidate_limit(None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            correspondences(*scene)


if __name__ == '__main__':
    unittest.main()
