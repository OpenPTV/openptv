#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Tests for the Tracker class

Created on Mon Apr 24 10:57:01 2017

@author: yosef
"""

import unittest
import yaml
import shutil
import os
from optv.tracker import Tracker, set_track_candidates, get_track_candidates
from optv.memory import set_memory_limit
from optv.calibration import Calibration
from optv.parameters import ControlParams, VolumeParams, TrackingParams, \
    SequenceParams

framebuf_naming = {
    'corres': b'testing_fodder/track/res/particles',
    'linkage': b'testing_fodder/track/res/linkage',
    'prio': b'testing_fodder/track/res/whatever'
}


class TestTracker(unittest.TestCase):
    def setUp(self):
        with open(b"testing_fodder/track/conf.yaml") as f:
            yaml_conf = yaml.load(f, Loader=yaml.FullLoader)
        seq_cfg = yaml_conf['sequence']

        self.cals = []
        img_base = []
        print((yaml_conf['cameras']))
        for cix, cam_spec in enumerate(yaml_conf['cameras']):
            cam_spec.setdefault(b'addpar_file', None)
            cal = Calibration()
            cal.from_file(cam_spec['ori_file'].encode(),
                          cam_spec['addpar_file'].encode())
            self.cals.append(cal)
            img_base.append(seq_cfg['targets_template'].format(cam=cix + 1))

        self.cpar = ControlParams(len(yaml_conf['cameras']), **yaml_conf['scene'])
        self.vpar = VolumeParams(**yaml_conf['correspondences'])
        self.tpar = TrackingParams(**yaml_conf['tracking'])
        self.spar = SequenceParams(
            image_base=img_base,
            frame_range=(seq_cfg['first'], seq_cfg['last']))

        self.tracker = Tracker(self.cpar, self.vpar, self.tpar, self.spar, self.cals, framebuf_naming)

    def test_forward(self):
        """Manually running a full forward tracking run."""
        shutil.copytree(
            "testing_fodder/track/res_orig/", "testing_fodder/track/res/")

        self.tracker.restart()
        last_step = 10001
        while self.tracker.step_forward():
            # print(f"step is {self.tracker.current_step()}\n")
            # print(self.tracker.current_step() > last_step)
            self.assertTrue(self.tracker.current_step() > last_step)
            with open("testing_fodder/track/res/linkage.%d" % last_step) as f:
                lines = f.readlines()
                # print(last_step,lines[0])
                if last_step == 10003:
                    self.assertTrue(lines[0] == "-1\n")
                else:
                    self.assertTrue(lines[0] == "1\n")
            last_step += 1
        self.tracker.finalize()

    def test_forward_3d(self):
        """Manually running a full forward tracking run."""
        shutil.copytree(
            "testing_fodder/track/res_orig/", "testing_fodder/track/res/")

        self.tracker.restart()
        last_step = 10001
        while self.tracker.step_forward_3d():
            # print(f"step is {self.tracker.current_step()}\n")
            # print(self.tracker.current_step() > last_step)
            self.assertGreater(self.tracker.current_step(), last_step)
            with open("testing_fodder/track/res/linkage.%d" % last_step) as f:
                lines = f.readlines()
                # print(last_step,lines[0])
                if last_step == 10003:
                    self.assertTrue(lines[0] == "-1\n")
                else:
                    self.assertTrue(lines[0] == "1\n")
            last_step += 1
        self.tracker.finalize()        

    def test_full_forward(self):
        """Automatic full forward tracking run."""
        shutil.copytree(
            "testing_fodder/track/res_orig/", "testing_fodder/track/res/")
        self.tracker.full_forward()
        # if it passes without error, we assume it's ok. The actual test is in
        # the C code.

    def test_full_forward_3d(self):
        """Automatic full forward tracking run."""
        shutil.copytree(
            "testing_fodder/track/res_orig/", "testing_fodder/track/res/")
        self.tracker.full_forward_3d()
        # if it passes without error, we assume it's ok. The actual test is in
        # the C code.

    def test_track_candidates(self):
        """the number of link candidates is a run-time setting"""
        self.assertEqual(get_track_candidates(), 4)
        try:
            for bad in (0, -1, 65):
                with self.assertRaises(ValueError):
                    set_track_candidates(bad)
            self.assertEqual(get_track_candidates(), 4)
            set_track_candidates(64)
            self.assertEqual(get_track_candidates(), 64)
            shutil.copytree("testing_fodder/track/res_orig/",
                "testing_fodder/track/res/")
            self.tracker.full_forward()
        finally:
            set_track_candidates(None)
        self.assertEqual(get_track_candidates(), 4)

    def test_full_backward(self):
        """Automatic full backward correction phase."""
        shutil.copytree(
            "testing_fodder/track/res_orig/", "testing_fodder/track/res/")
        self.tracker.full_forward()
        self.tracker.full_backward()
        # if it passes without error, we assume it's ok. The actual test is in
        # the C code.

    def _enlarge_frame(self, frame, count=25000):
        """Rewrites a frame's particles file with many far-away particles."""
        with open("testing_fodder/track/res/particles.%d" % frame, "w") as f:
            f.write("%d\n" % count)
            for i in range(count):
                f.write("%d %.1f 0.0 0.0 -1 -1 -1 -1\n" % (i + 1, 5000. + 100*i))

    def test_memory_error(self):
        """Every way of running the tracker reports running out of memory."""
        shutil.copytree(
            "testing_fodder/track/res_orig/", "testing_fodder/track/res/")
        self.tracker.full_forward() # make linkage files for going backward
        
        t = self.tracker
        # Frame 10001 is read at start, 10004 at the end of the first step.
        for frame, run in [
                (10001, t.restart), (10001, t.full_forward), 
                (10001, t.full_forward_3d), (10004, t.full_forward), 
                (10004, t.full_forward_3d), (10004, t.full_backward)]:
            shutil.copy("testing_fodder/track/res/particles.%d" % frame, "keep.tmp")
            self._enlarge_frame(frame)
            set_memory_limit(1000)
            try:
                with self.assertRaises(MemoryError) as ctx:
                    run()
                self.assertIn("memory budget", str(ctx.exception))
            finally:
                set_memory_limit(None)
                shutil.move("keep.tmp", "testing_fodder/track/res/particles.%d" % frame)

    def test_memory_error_stepwise(self):
        """After failing, stepping is refused until restarted."""
        shutil.copytree(
            "testing_fodder/track/res_orig/", "testing_fodder/track/res/")
        self._enlarge_frame(10004)
        for step in (self.tracker.step_forward, self.tracker.step_forward_3d):
            self.tracker = Tracker(self.cpar, self.vpar, self.tpar, self.spar, 
                self.cals, framebuf_naming)
            step = getattr(self.tracker, step.__name__)
            self.tracker.restart()
            set_memory_limit(1000)
            try:
                self.assertRaises(MemoryError, step)
            finally:
                set_memory_limit(None)
            self.assertRaises(RuntimeError, step)
            self.assertRaises(RuntimeError, self.tracker.finalize)
            self.tracker.restart()
            self.assertTrue(step())

    def test_tracker_string_handling(self):
        """Test that Tracker handles both strings and bytes correctly"""
        # Using regular strings - will be encoded automatically
        naming_strings = {
            'corres': 'res/rt_is',
            'linkage': 'res/ptv_is',
            'prio': 'res/added'
        }
        tracker1 = Tracker(self.cpar, self.vpar, self.tpar, self.spar, self.cals, naming_strings)

        # Using bytes directly - will be passed through
        naming_bytes = {
            'corres': b'res/rt_is',
            'linkage': b'res/ptv_is',
            'prio': b'res/added'
        }
        tracker2 = Tracker(self.cpar, self.vpar, self.tpar, self.spar, self.cals, naming_bytes)

        # Using mixed - both will work
        naming_mixed = {
            'corres': 'res/rt_is',  # string
            'linkage': b'res/ptv_is',  # bytes
            'prio': 'res/added'  # string
        }
        tracker3 = Tracker(self.cpar, self.vpar, self.tpar, self.spar, self.cals, naming_mixed)

        # Using partial dict - missing keys will use defaults
        naming_partial = {
            'corres': 'res/rt_is'  # only specify what you need to change
        }
        tracker4 = Tracker(self.cpar, self.vpar, self.tpar, self.spar, self.cals, naming_partial)

    def tearDown(self):
        if os.path.exists("testing_fodder/track/res/"):
            shutil.rmtree("testing_fodder/track/res/")


if __name__ == "__main__":
    unittest.main()
